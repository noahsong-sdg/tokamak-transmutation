"""Compact D-T beam-target & thermal research-reactor medical generator models (arXiv:2609.19166).

Reproduces Parisi & Rutkowski (Sep 2026), *Scalable Production of Lead-212 and Actinium-225
Generators with Fusion Neutrons*:
1. Compact 10 cm^2 TiT D-T disc (S = 2e14 n/s, ~564 W D-T) irradiating:
   - `th232_20cm`: 20 cm thick, 30 cm radius 232Th metal blanket (662.8 kg) -> 231Pa
   - `th230_27pct_20cm`: 20 cm thick uranium-mill-residue thorium (27 at% 230Th) -> 229Th (225Ac)
   - `np237_1kg`: 1 kg 237Np metal target -> 236Pu (-> 228Th / 212Pb) with 100 MW/m^3 heating check
2. Stage-2 thermal research-reactor irradiation (App. D, Fig. 10 & Fig. 15):
   - 0.3 cm radius x 5 cm long 10 wt% 231Pa (or 228Th) in Al cermet pin inside a 30 cm H2O sphere
     driven by Watt-spectrum neutrons, normalized to adjacent water thermal flux (< 0.625 eV).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import openmc
import openmc.deplete

from .depletion import resolve_depletion_chain_path
from .simulation import (
    AVOGADRO,
    NP237_N2N_TO_PU236_EFFECTIVE_BRANCH,
    SECONDS_PER_YEAR,
    resolve_cross_sections_path,
)

# arXiv:2609.19166 Table I constants
TH229_CI_PER_G = 0.20  # 229Th (7916 yr)
AC225_REF_DOSES_PER_YR_PER_CI = 2.4e4
TH228_CI_PER_G = 820.0
PB212_REF_DOSES_PER_YR_PER_CI = 1.4e5


def run_compact_dt_target(
    target_kind: str,
    run_dir: Path,
    workspace_root: Path,
    source_rate_n_per_s: float = 2.0e14,
    library: str = "endfb80",
    batches: int = 20,
    particles: int = 40_000,
    threads: int | None = None,
) -> Dict[str, Any]:
    """Simulate a compact 10 cm^2 D-T disc irradiating a 232Th, 230Th-residue, or 237Np target."""
    if target_kind not in ("th232_20cm", "th230_27pct_20cm", "np237_1kg"):
        raise ValueError(f"Unknown target_kind: {target_kind!r}")

    openmc.reset_auto_ids()
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    xs_path = resolve_cross_sections_path(library, workspace_root)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
    openmc.config["cross_sections"] = str(xs_path)

    # Target geometry and material
    mat = openmc.Material(name="compact_target")
    if target_kind == "th232_20cm":
        mat.add_nuclide("Th232", 1.0, percent_type="ao")
        rho = 11.72
        r_cm, h_cm = 30.0, 20.0
        nuclides = ["Th232"]
    elif target_kind == "th230_27pct_20cm":
        mat.add_nuclide("Th230", 0.27, percent_type="ao")
        mat.add_nuclide("Th232", 0.73, percent_type="ao")
        rho = 11.72
        r_cm, h_cm = 30.0, 20.0
        nuclides = ["Th230", "Th232"]
    else:  # np237_1kg
        mat.add_nuclide("Np237", 1.0, percent_type="ao")
        rho = 20.45
        # 1 kg of Np237 metal -> V = 1000 / 20.45 = 48.90 cm^3; cylinder with r = 2.5 cm -> h = 2.49 cm
        r_cm = 2.5
        h_cm = (1000.0 / rho) / (math.pi * r_cm**2)
        nuclides = ["Np237"]

    mat.set_density("g/cm3", rho)
    materials = openmc.Materials([mat])
    materials.cross_sections = str(xs_path)

    # Cylinder sitting immediately behind z = 0 (z in [0.1, 0.1 + h_cm])
    z0 = 0.1
    cyl = openmc.ZCylinder(r=r_cm)
    p_bot = openmc.ZPlane(z0=z0)
    p_top = openmc.ZPlane(z0=z0 + h_cm)
    outer = openmc.Sphere(r=max(80.0, r_cm + h_cm + 20.0), boundary_type="vacuum")

    target_region = -cyl & +p_bot & -p_top
    c_target = openmc.Cell(name="target", region=target_region, fill=mat)
    c_void = openmc.Cell(name="void", region=-outer & ~target_region)
    geometry = openmc.Geometry([c_target, c_void])

    # 10 cm^2 TiT disc at z = 0 emitting 14.1 MeV D-T neutrons isotropically
    r_disc = math.sqrt(10.0 / math.pi)
    src = openmc.IndependentSource()
    src.space = openmc.stats.CylindricalIndependent(
        r=openmc.stats.PowerLaw(0.0, r_disc, 1.0),
        phi=openmc.stats.Uniform(0.0, 2.0 * math.pi),
        z=openmc.stats.Discrete([0.0], [1.0]),
    )
    src.angle = openmc.stats.Isotropic()
    src.energy = openmc.stats.Discrete([14.08e6], [1.0])

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.batches = batches
    settings.particles = particles
    settings.source = [src]

    t_rxn = openmc.Tally(name="target_rxns")
    t_rxn.filters = [openmc.CellFilter([c_target])]
    t_rxn.nuclides = nuclides
    t_rxn.scores = ["(n,2n)", "(n,gamma)", "fission"]

    t_heat = openmc.Tally(name="target_heating")
    t_heat.filters = [openmc.CellFilter([c_target])]
    t_heat.scores = ["heating"]

    model = openmc.Model(
        geometry=geometry,
        materials=materials,
        settings=settings,
        tallies=openmc.Tallies([t_rxn, t_heat]),
    )
    sp_path = model.run(cwd=str(run_dir), threads=threads)

    vol_cm3 = math.pi * r_cm**2 * h_cm
    mass_kg = vol_cm3 * rho * 1.0e-3
    ev_j = 1.602176634e-19
    eq_dt_mw = source_rate_n_per_s * 17.586e6 * ev_j * 1.0e-6

    with openmc.StatePoint(str(sp_path)) as sp:
        df = sp.get_tally(name="target_rxns").get_pandas_dataframe()
        heat_ev_n = float(sp.get_tally(name="target_heating").mean.ravel()[0])

        def _get(nuc: str, sc: str) -> tuple[float, float]:
            sub = df[(df["nuclide"] == nuc) & (df["score"] == sc)]
            if sub.empty:
                return 0.0, 0.0
            return float(sub["mean"].iloc[0]), float(sub["std. dev."].iloc[0])

        heat_kw = heat_ev_n * ev_j * source_rate_n_per_s * 1.0e-3
        q_mw_m3 = (heat_kw * 1.0e-3) / (vol_cm3 * 1.0e-6)

        yields: Dict[str, Any] = {}
        if target_kind == "th232_20cm":
            n2n, n2n_sd = _get("Th232", "(n,2n)")
            fis, _ = _get("Th232", "fission")
            pa_g_yr = (n2n * source_rate_n_per_s * SECONDS_PER_YEAR / AVOGADRO) * 231.0359
            pa_kg_mw_yr = (pa_g_yr * 1.0e-3) / eq_dt_mw
            yields = {
                "product": "Pa231",
                "atoms_per_source_n": {"mean": n2n, "std_dev": n2n_sd},
                "fissions_per_source_n": fis,
                "pa231_g_per_year_at_source_rate": pa_g_yr,
                "pa231_kg_per_MW_yr_DT": pa_kg_mw_yr,
            }
        elif target_kind == "th230_27pct_20cm":
            th230_n2n, th230_sd = _get("Th230", "(n,2n)")
            th232_n2n, _ = _get("Th232", "(n,2n)")
            th229_g_yr = (th230_n2n * source_rate_n_per_s * SECONDS_PER_YEAR / AVOGADRO) * 229.0318
            th229_ci_yr = th229_g_yr * TH229_CI_PER_G
            # Scale to 10 MW D-T for 6 months (0.5 yr)
            ci_10mw_6mo = th229_ci_yr * (10.0 / eq_dt_mw) * 0.5
            yields = {
                "product": "Th229 (225Ac generator parent)",
                "th230_n2n_per_source_n": {"mean": th230_n2n, "std_dev": th230_sd},
                "th232_n2n_per_source_n": th232_n2n,
                "th229_g_per_year_at_source_rate": th229_g_yr,
                "th229_ci_per_year_at_source_rate": th229_ci_yr,
                "th229_ci_10MW_6mo_scaled": ci_10mw_6mo,
                "ac225_ref_doses_per_yr_from_10MW_6mo": ci_10mw_6mo * AC225_REF_DOSES_PER_YR_PER_CI,
            }
        else:
            np_n2n, np_sd = _get("Np237", "(n,2n)")
            np_fis, _ = _get("Np237", "fission")
            pu236_g_yr = (
                np_n2n
                * NP237_N2N_TO_PU236_EFFECTIVE_BRANCH
                * source_rate_n_per_s
                * SECONDS_PER_YEAR
                / AVOGADRO
            ) * 236.0461
            yields = {
                "product": "Pu236 (-> 228Th / 212Pb generator)",
                "np237_n2n_per_source_n": {"mean": np_n2n, "std_dev": np_sd},
                "np237_fission_per_source_n": np_fis,
                "pu236_g_per_year_at_source_rate": pu236_g_yr,
                "exceeds_100MW_m3_cooling_limit": bool(q_mw_m3 > 100.0),
            }

    res = {
        "target_kind": target_kind,
        "source_rate_n_per_s": source_rate_n_per_s,
        "equivalent_dt_fusion_power_mw": eq_dt_mw,
        "target_mass_kg": mass_kg,
        "target_volume_cm3": vol_cm3,
        "nuclear_heating_kw": heat_kw,
        "volumetric_heating_mw_per_m3": q_mw_m3,
        "yields": yields,
    }
    (run_dir / "compact_target_summary.json").write_text(json.dumps(res, indent=2))
    return res


def run_reactor_pin_depletion(
    pin_nuclide: str,
    run_dir: Path,
    workspace_root: Path,
    thermal_flux_n_cm2_s: float = 1.0e14,
    total_years: float = 3.0,
    n_steps: int = 10,
    library: str = "endfb80",
    batches: int = 20,
    particles: int = 20_000,
    threads: int | None = None,
) -> Dict[str, Any]:
    """Reproduce arXiv:2609.19166 App. D thermal research-reactor cermet pin depletion.

    - `pin_nuclide="Pa231"`: 10 wt% 231Pa in Al pin -> peaks near 0.41 g 232U / g 231Pa at ~2 yr
    - `pin_nuclide="Th228"`: 10 wt% 228Th in Al pin -> peaks near 0.244 g 229Th / g 228Th at ~2 yr
    """
    if pin_nuclide not in ("Pa231", "Th228"):
        raise ValueError("pin_nuclide must be 'Pa231' or 'Th228'")

    openmc.reset_auto_ids()
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    xs_path = resolve_cross_sections_path(library, workspace_root)
    chain_path = resolve_depletion_chain_path(library, workspace_root)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
    openmc.config["cross_sections"] = str(xs_path)

    # 0.3 cm radius x 5 cm long pin of 10 wt% actinide in aluminum (~2.94 g/cm^3 -> 0.416 g actinide)
    r_pin, h_pin = 0.3, 5.0
    pin_vol = math.pi * r_pin**2 * h_pin
    pin_mat = openmc.Material(name=f"cermet_{pin_nuclide}")
    pin_mat.add_nuclide(pin_nuclide, 10.0, percent_type="wo")
    pin_mat.add_element("Al", 90.0, percent_type="wo")
    pin_mat.set_density("g/cm3", 2.94)
    pin_mat.volume = pin_vol
    pin_mat.depletable = True

    water = openmc.Material(name="light_water")
    water.add_nuclide("H1", 2.0, percent_type="ao")
    water.add_nuclide("O16", 1.0, percent_type="ao")
    water.set_density("g/cm3", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")

    materials = openmc.Materials([pin_mat, water])
    materials.cross_sections = str(xs_path)

    # Pin + adjacent water annulus (r=0.3..0.6 cm) for thermal-flux normalization + 30 cm water sphere
    c_in = openmc.ZCylinder(r=r_pin)
    c_ann = openmc.ZCylinder(r=0.6)
    z_bot = openmc.ZPlane(z0=-0.5 * h_pin)
    z_top = openmc.ZPlane(z0=0.5 * h_pin)
    s_water = openmc.Sphere(r=30.0, boundary_type="vacuum")

    r_pin_reg = -c_in & +z_bot & -z_top
    r_ann_reg = +c_in & -c_ann & +z_bot & -z_top
    cell_pin = openmc.Cell(name="cermet_pin", region=r_pin_reg, fill=pin_mat)
    cell_ann = openmc.Cell(name="water_annulus", region=r_ann_reg, fill=water)
    cell_mod = openmc.Cell(name="water_moderator", region=-s_water & ~r_pin_reg & ~r_ann_reg, fill=water)
    geometry = openmc.Geometry([cell_pin, cell_ann, cell_mod])

    # Watt fission spectrum volumetric source in outer water shell (r = 8..20 cm) so neutrons thermalize
    src = openmc.IndependentSource()
    src.space = openmc.stats.SphericalIndependent(
        r=openmc.stats.PowerLaw(8.0, 20.0, 2.0),
        cos_theta=openmc.stats.Uniform(-1.0, 1.0),
        phi=openmc.stats.Uniform(0.0, 2.0 * math.pi),
    )
    src.angle = openmc.stats.Isotropic()
    src.energy = openmc.stats.Watt()

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.batches = batches
    settings.particles = particles
    settings.source = [src]

    # Step 1: Calibration transport run to find source_rate giving exact thermal_flux_n_cm2_s (< 0.625 eV)
    t_th = openmc.Tally(name="annulus_thermal_flux")
    t_th.filters = [openmc.CellFilter([cell_ann]), openmc.EnergyFilter([0.0, 0.625])]
    t_th.scores = ["flux"]

    cal_dir = run_dir / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_model = openmc.Model(
        geometry=geometry, materials=materials, settings=settings, tallies=openmc.Tallies([t_th])
    )
    sp_cal = cal_model.run(cwd=str(cal_dir), threads=threads)
    ann_vol = math.pi * (0.6**2 - r_pin**2) * h_pin
    with openmc.StatePoint(str(sp_cal)) as sp:
        phi_per_src = float(sp.get_tally(name="annulus_thermal_flux").mean.ravel()[0]) / ann_vol
    source_rate = thermal_flux_n_cm2_s / phi_per_src

    # Step 2: Coupled depletion at fixed calibrated source_rate
    dt_days = (total_years * 365.25) / n_steps
    model = openmc.Model(geometry=geometry, materials=materials, settings=settings)

    prev_cwd = Path.cwd()
    os.chdir(run_dir)
    try:
        operator = openmc.deplete.CoupledOperator(
            model,
            chain_file=str(chain_path),
            normalization_mode="source-rate",
            reduce_chain_level=3,
        )
        integrator = openmc.deplete.PredictorIntegrator(
            operator,
            timesteps=[dt_days] * n_steps,
            source_rates=[source_rate] * n_steps,
            timestep_units="d",
        )
        integrator.integrate()
    finally:
        os.chdir(prev_cwd)

    res_h5 = openmc.deplete.Results(str(run_dir / "depletion_results.h5"))
    times_yr = np.asarray(res_h5.get_times(time_units="a"), dtype=float)
    pid = str(pin_mat.id)
    target_prod = "U232" if pin_nuclide == "Pa231" else "Th229"
    _, init_arr = res_h5.get_mass(pid, pin_nuclide)
    _, prod_arr = res_h5.get_mass(pid, target_prod)
    init_g = float(init_arr[0])
    prod_g = np.asarray(prod_arr, dtype=float)
    yield_g_per_g = prod_g / init_g
    i_peak = int(np.argmax(yield_g_per_g))

    res = {
        "pin_nuclide": pin_nuclide,
        "target_product": target_prod,
        "thermal_flux_n_cm2_s": thermal_flux_n_cm2_s,
        "calibrated_source_rate_n_per_s": source_rate,
        "initial_g": init_g,
        "peak_g_per_g": float(yield_g_per_g[i_peak]),
        "peak_time_years": float(times_yr[i_peak]),
        "times_years": [float(t) for t in times_yr],
        "product_g_per_g": [float(v) for v in yield_g_per_g],
    }
    (run_dir / "reactor_pin_summary.json").write_text(json.dumps(res, indent=2))
    return res
