"""OpenMC photon/bremsstrahlung shielding & ICRP-116 dose-rate modeling (arXiv:2608.12963 Sec. V).

Computes effective dose rates [Sv/hr, mrem/hr, mSv/yr] at a stand-off distance (default 1 m)
around a 1 kWth alpha/beta nuclear battery shielded by depleted uranium (DU), tungsten, or lead.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import openmc
import openmc.data

from .simulation import resolve_cross_sections_path


@dataclass(frozen=True)
class BatteryPhotonSource:
    """Photon/bremsstrahlung source spectrum normalized per watt of thermal decay power."""

    name: str
    description: str
    core_radius_cm: float
    core_density_g_cm3: float
    # Photon emission rate per watt of thermal decay power [photons / (s * W_th)]
    photons_per_s_per_w: float
    # Discrete line energies [eV] and probabilities (or binned continuum midpoints)
    energies_ev: Tuple[float, ...]
    weights: Tuple[float, ...]


def _pb210_bremsstrahlung_bins() -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Approximate thick-target bremsstrahlung spectrum from 210Bi 1.16 MeV beta- in Pb/Bi."""
    # E_max = 1.161 MeV; Kramers-like spectrum dN/dE ~ (E_max/E - 1) above 50 keV + 46.5 keV gamma
    e_keV = np.array([46.5, 80.0, 130.0, 200.0, 300.0, 420.0, 560.0, 720.0, 900.0, 1050.0])
    e_max = 1161.0
    w = np.maximum(0.0, (e_max / e_keV - 1.0) * np.exp(-e_keV / 320.0))
    w[0] += 8.0  # 46.5 keV 210Pb gamma (4.25% per decay)
    w = w / np.sum(w)
    return tuple(float(e * 1.0e3) for e in e_keV), tuple(float(x) for x in w)


_PB210_E, _PB210_W = _pb210_bremsstrahlung_bins()

BATTERY_SOURCES: Dict[str, BatteryPhotonSource] = {
    "pu236_tl208": BatteryPhotonSource(
        name="pu236_tl208",
        description="Mature 236Pu/232U chain (Q_th=45 MeV) dominated by 36% 208Tl 2.614 MeV gamma.",
        core_radius_cm=3.0,
        core_density_g_cm3=11.4,
        # 1 W / (45 MeV * 1.602e-13 J/MeV) = 1.387e11 chains/s; ~0.78 gammas/chain (>0.2 MeV)
        photons_per_s_per_w=1.077e11,
        energies_ev=(2.6145e6, 0.5832e6, 0.8606e6, 0.7273e6, 0.2386e6),
        weights=(0.46, 0.39, 0.06, 0.04, 0.05),
    ),
    "pb210_brem": BatteryPhotonSource(
        name="pb210_brem",
        description="210Pb/210Bi/210Po chain (Q_th=5.8 MeV) with 210Bi beta- bremsstrahlung + 46.5 keV gamma.",
        core_radius_cm=3.0,
        core_density_g_cm3=11.3,
        # 1 W / (5.8 MeV * 1.602e-13 J/MeV) = 1.076e12 decays/s; ~3% yield >45 keV (46.5 keV + brem)
        photons_per_s_per_w=3.228e10,
        energies_ev=_PB210_E,
        weights=_PB210_W,
    ),
    "pu238_ref": BatteryPhotonSource(
        name="pu238_ref",
        description="Reference 238PuO2 RTG fuel (Q_th=5.6 MeV, soft gamma lines, low shield mass).",
        core_radius_cm=3.0,
        core_density_g_cm3=11.4,
        photons_per_s_per_w=1.063e7,
        energies_ev=(0.0999e6, 0.1527e6, 0.7664e6, 1.0010e6),
        weights=(0.68, 0.14, 0.14, 0.04),
    ),
}

SHIELD_SPECS: Dict[str, Tuple[str, float]] = {
    "du": ("U", 19.05),
    "w": ("W", 19.25),
    "pb": ("Pb", 11.34),
}


def run_battery_shielding_simulation(
    fuel_name: str,
    shield_thickness_cm: float,
    run_dir: Path,
    workspace_root: Path,
    thermal_power_w: float = 1000.0,
    shield_material: str = "du",
    dose_distance_cm: float = 100.0,
    library: str = "endfb80",
    batches: int = 20,
    particles: int = 50_000,
    threads: int | None = None,
) -> Dict[str, Any]:
    """Compute ICRP-116 photon effective dose rate at `dose_distance_cm` outside a spherical shield."""
    if fuel_name not in BATTERY_SOURCES:
        raise ValueError(f"Unknown fuel_name {fuel_name!r}; expected {sorted(BATTERY_SOURCES)}")
    if shield_material not in SHIELD_SPECS:
        raise ValueError(f"Unknown shield_material {shield_material!r}; expected {sorted(SHIELD_SPECS)}")

    openmc.reset_auto_ids()
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    xs_path = resolve_cross_sections_path(library, workspace_root)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
    openmc.config["cross_sections"] = str(xs_path)

    src_spec = BATTERY_SOURCES[fuel_name]
    elem, rho_shield = SHIELD_SPECS[shield_material]

    # Materials
    core_mat = openmc.Material(name="battery_core")
    core_mat.add_element("Pb" if fuel_name == "pb210_brem" else "U", 1.0, percent_type="ao")
    core_mat.set_density("g/cm3", src_spec.core_density_g_cm3)

    sh_mat = openmc.Material(name=f"shield_{shield_material}")
    sh_mat.add_element(elem, 1.0, percent_type="ao")
    sh_mat.set_density("g/cm3", rho_shield)

    materials = openmc.Materials([core_mat, sh_mat])
    materials.cross_sections = str(xs_path)

    # Spherical geometry: core -> shield -> void -> thin detector shell at dose_distance_cm
    r_core = src_spec.core_radius_cm
    r_shield = r_core + shield_thickness_cm
    r_det_in = max(r_shield + 1.0, dose_distance_cm - 0.5)
    r_det_out = r_det_in + 1.0

    s_core = openmc.Sphere(r=r_core)
    s_shield = openmc.Sphere(r=r_shield)
    s_det_in = openmc.Sphere(r=r_det_in)
    s_det_out = openmc.Sphere(r=r_det_out, boundary_type="vacuum")

    c_core = openmc.Cell(name="core", region=-s_core, fill=core_mat)
    c_shield = openmc.Cell(name="shield", region=+s_core & -s_shield, fill=sh_mat)
    c_gap = openmc.Cell(name="air_gap", region=+s_shield & -s_det_in)
    c_det = openmc.Cell(name="detector_shell", region=+s_det_in & -s_det_out)
    geometry = openmc.Geometry([c_core, c_shield, c_gap, c_det])

    # Volumetric isotropic photon source inside core
    src = openmc.IndependentSource()
    src.particle = "photon"
    src.space = openmc.stats.SphericalIndependent(
        r=openmc.stats.PowerLaw(0.0, r_core, 2.0),
        cos_theta=openmc.stats.Uniform(-1.0, 1.0),
        phi=openmc.stats.Uniform(0.0, 2.0 * math.pi),
    )
    src.angle = openmc.stats.Isotropic()
    src.energy = openmc.stats.Discrete(list(src_spec.energies_ev), list(src_spec.weights))

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.batches = batches
    settings.particles = particles
    settings.source = [src]
    settings.photon_transport = True

    energies, dose_coeffs = openmc.data.dose_coefficients("photon", geometry="AP", data_source="icrp116")
    t_dose = openmc.Tally(name="detector_dose")
    t_dose.filters = [
        openmc.CellFilter([c_det]),
        openmc.ParticleFilter(["photon"]),
        openmc.EnergyFunctionFilter(energies, dose_coeffs),
    ]
    t_dose.scores = ["flux"]

    model = openmc.Model(geometry=geometry, materials=materials, settings=settings, tallies=openmc.Tallies([t_dose]))
    sp_path = model.run(cwd=str(run_dir), threads=threads)

    det_vol_cm3 = (4.0 / 3.0) * math.pi * (r_det_out**3 - r_det_in**3)
    shield_vol_cm3 = (4.0 / 3.0) * math.pi * (r_shield**3 - r_core**3)
    shield_mass_kg = (shield_vol_cm3 * rho_shield) * 1.0e-3
    photon_rate_s = src_spec.photons_per_s_per_w * thermal_power_w

    with openmc.StatePoint(str(sp_path)) as sp:
        t = sp.get_tally(name="detector_dose")
        # pSv*cm^2 * (track_len [cm] / det_vol [cm^3]) * photon_rate [1/s] * 1e-12 [Sv/pSv] * 3600 [s/hr]
        conv = (photon_rate_s / det_vol_cm3) * 1.0e-12 * 3600.0
        dose_sv_hr = float(t.mean.ravel()[0]) * conv
        dose_sd_sv_hr = float(t.std_dev.ravel()[0]) * conv

    res = {
        "fuel_name": fuel_name,
        "thermal_power_w": thermal_power_w,
        "shield_material": shield_material,
        "shield_thickness_cm": shield_thickness_cm,
        "shield_mass_kg": shield_mass_kg,
        "dose_distance_cm": dose_distance_cm,
        "photon_emission_rate_per_s": photon_rate_s,
        "dose_rate_sv_per_hr": dose_sv_hr,
        "dose_rate_std_dev_sv_per_hr": dose_sd_sv_hr,
        "dose_rate_mrem_per_hr": dose_sv_hr * 1.0e5,
        "dose_rate_msv_per_yr": dose_sv_hr * 1.0e3 * 8766.0,
    }
    (run_dir / "shielding_summary.json").write_text(json.dumps(res, indent=2))
    return res
