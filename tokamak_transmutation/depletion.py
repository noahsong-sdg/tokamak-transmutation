"""Coupled neutron-transport + depletion with continuous online extraction (TransferRates).

Reproduces:
- arXiv:2507.13461 Sec. 4.1.1: 1-yr chrysopoeia CF4 burnup + 30-yr Au cooldown (Au-195, Tl-204)
- arXiv:2605.20260 App. A: 148Nd blanket depletion with continuous online Pm + Sm extraction
- arXiv:2608.12963 App. G & H: actinide blanket depletion + safeguards (236Pu/Pu, 232U/U > 100 ppm)

Important nuclear-data finding handled here:
Stock OpenMC fast depletion chains (`chain_endfb80_fast.xml`, `chain_jendl5_fast.xml`, etc.)
route 100% of `Np237(n,2n)` to the 154-kyr ground state `Np236` and 0% to the 22.5-hr isomer
`Np236_m1` (which beta-decays 52.5% to `Pu236`), silently underpredicting `Pu236` by ~250x.
`patch_chain_for_actinide_isomers()` writes a documented chain variant applying the evaluated
14 MeV isomer branching ratio (0.74 -> Np236_m1, 0.26 -> Np236; arXiv:2608.12963 Table VI).
"""

from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import openmc
import openmc.deplete

from .materials import build_materials
from .presets import TokamakTransmutationConfig
from .simulation import (
    AVOGADRO,
    SECONDS_PER_YEAR,
    _load_or_build_geometry,
    resolve_cross_sections_path,
)
from .source import build_plasma_source

SECONDS_PER_DAY = 86400.0

# Half-lives [s] for exact post-irradiation cooldown specific-activity projections
AU195_HALF_LIFE_S = 186.01 * SECONDS_PER_DAY
TL204_HALF_LIFE_S = 3.783 * SECONDS_PER_YEAR
PM147_HALF_LIFE_S = 2.6234 * SECONDS_PER_YEAR
PM147_MOLAR_MASS_G = 146.91514
AU195_MOLAR_MASS_G = 194.96503
AU197_MOLAR_MASS_G = 196.96657
TL204_MOLAR_MASS_G = 203.97386


def resolve_depletion_chain_path(library: str, workspace_root: Path) -> Path:
    """Resolve the fast-spectrum depletion chain XML matching `library`."""
    chains = workspace_root / "nuclear-data" / "chains"
    mapping = {
        "jendl5": chains / "chain_jendl5_fast.xml",
        "fendl32_jendl5": chains / "chain_jendl5_fast.xml",
        "endfb80": chains / "chain_endfb80_fast.xml",
        "endfb81": chains / "chain_endfb81_fast.xml",
        "jeff40": chains / "chain_jeff40_fast.xml",
        "fendl32": chains / "chain_endfb80_fast.xml",
    }
    path = mapping.get(library, Path(library))
    if not path.is_file():
        raise FileNotFoundError(f"Depletion chain not found: {path}")
    return path


def patch_chain_for_actinide_isomers(
    chain_path: Path,
    out_dir: Path,
    np237_n2n_isomer_frac: float = 0.74,
) -> Path:
    """Write a copy of `chain_path` with evaluated 14 MeV Np237(n,2n) -> Np236_m1 branching."""
    if not (0.0 < np237_n2n_isomer_frac < 1.0):
        raise ValueError(f"np237_n2n_isomer_frac must be in (0, 1), got {np237_n2n_isomer_frac}")

    tree = ET.parse(chain_path)
    root = tree.getroot()
    np237 = root.find("nuclide[@name='Np237']")
    if np237 is not None:
        n2n_elems = [r for r in np237.findall("reaction") if r.attrib.get("type") == "(n,2n)"]
        has_m1 = any(r.attrib.get("target") == "Np236_m1" for r in n2n_elems)
        if not has_m1 and len(n2n_elems) == 1:
            g_elem = n2n_elems[0]
            g_elem.attrib["branching"] = f"{1.0 - np237_n2n_isomer_frac:.4f}"
            m1_attrib = dict(g_elem.attrib)
            m1_attrib["target"] = "Np236_m1"
            m1_attrib["branching"] = f"{np237_n2n_isomer_frac:.4f}"
            ET.SubElement(np237, "reaction", m1_attrib)
            # Update reactions count attribute if present
            if "reactions" in np237.attrib:
                np237.attrib["reactions"] = str(len(np237.findall("reaction")))

    out_path = out_dir / "chain_isomer_patched.xml"
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def _build_depletion_geometry(
    dagmc_h5m_path: Path,
    cfg: TokamakTransmutationConfig,
    sink_material: openmc.Material | None = None,
) -> openmc.Geometry:
    """Build the 90-deg reflective DAGMC geometry plus an optional isolated zero-flux sink cell."""
    dag_univ = openmc.DAGMCUniverse(filename=str(dagmc_h5m_path), auto_geom_ids=True)
    outer_r = (
        cfg.major_radius_cm
        + cfg.minor_radius_cm
        + cfg.plasma_gap_cm
        + cfg.first_wall_w_cm
        + cfg.inner_structure_v_cm
        + cfg.total_outboard_channel_plus_flibe_cm
        + cfg.outer_structure_v_cm
        + cfg.blanket_tank_eurofer_cm
        + 250.0
    )
    outer_sphere = openmc.Sphere(r=outer_r, boundary_type="vacuum")
    plane_phi0 = openmc.YPlane(y0=0.0, boundary_type="reflective")
    plane_phi90 = openmc.XPlane(x0=0.0, boundary_type="reflective")
    sector_region = -outer_sphere & +plane_phi0 & +plane_phi90
    root_cell = openmc.Cell(name="tokamak_sector_root", region=sector_region, fill=dag_univ)

    cells = [root_cell]
    if sink_material is not None:
        # Place isolated sink sphere outside the vacuum boundary so no neutrons enter it,
        # while OpenMC still decays every extracted radionuclide in lockstep with the blanket.
        sink_sphere = openmc.Sphere(
            x0=outer_r + 300.0, y0=0.0, z0=0.0, r=50.0, boundary_type="vacuum"
        )
        sink_cell = openmc.Cell(name="extracted_stream_sink", region=-sink_sphere, fill=sink_material)
        cells.append(sink_cell)

    return openmc.Geometry(cells)


def _nuclide_mass_kg(
    results: openmc.deplete.Results,
    mat_id: str,
    nuclide: str,
    torus_scale: float,
) -> np.ndarray:
    """Return full-torus mass trajectory [kg] for `nuclide` in `mat_id`."""
    try:
        _, mass_g = results.get_mass(mat_id, nuclide)
        return np.asarray(mass_g, dtype=float) * 1.0e-3 * torus_scale
    except Exception:
        n_steps = len(results.get_times())
        return np.zeros(n_steps, dtype=float)


def _cooldown_years_for_gold_exemption(
    au197_kg: float,
    au195_g: float,
    target_bq_per_g: float,
) -> float:
    """Solve for cooldown time [yr] of chemically separated gold (Au-195, t1/2=186 d) to reach target Bq/g.

    Matches arXiv:2507.13461 Sec. 4.1.1: chemical separation removes Hg/Tl, leaving Au-195
    as the dominant long-lived radionuclide inside the gold product (~17 yr to 1 Bq/g).
    """
    if au197_kg <= 0.0 or au195_g <= 0.0:
        return 0.0
    au197_g = au197_kg * 1.0e3
    lam_au195 = math.log(2.0) / AU195_HALF_LIFE_S
    a0_au195 = lam_au195 * (au195_g / AU195_MOLAR_MASS_G) * AVOGADRO
    spec0 = a0_au195 / au197_g
    if spec0 <= target_bq_per_g:
        return 0.0
    t_s = math.log(spec0 / target_bq_per_g) / lam_au195
    return t_s / SECONDS_PER_YEAR


def run_coupled_depletion(
    cfg: TokamakTransmutationConfig,
    run_dir: Path,
    workspace_root: Path,
    irradiation_years: float = 1.0,
    irradiation_steps: int = 4,
    cooling_years: Sequence[float] = (1.0, 5.0, 15.0, 30.0),
    extract_elements: Sequence[str] | None = None,
    extraction_rate_per_day: float = 0.01,
    patch_actinide_isomers: bool = True,
    threads: int | None = None,
    reuse_dagmc: Path | None = None,
) -> Dict[str, Any]:
    """Run coupled OpenMC transport + CF4 depletion with optional continuous online extraction."""
    openmc.reset_auto_ids()
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    xs_path = resolve_cross_sections_path(cfg.nuclear_data_library, workspace_root)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
    openmc.config["cross_sections"] = str(xs_path)

    raw_chain = resolve_depletion_chain_path(cfg.nuclear_data_library, workspace_root)
    if patch_actinide_isomers and cfg.channel_kind in ("np237_metal", "npo2", "npf4_salt"):
        chain_path = patch_chain_for_actinide_isomers(raw_chain, run_dir)
    else:
        chain_path = raw_chain

    geom_info = _load_or_build_geometry(cfg, run_dir, export_step=False, reuse_dagmc=reuse_dagmc)
    materials, mat_map = build_materials(cfg)
    if "transmutation_channel" not in mat_map:
        raise ValueError("Depletion requires a non-empty transmutation_channel material.")

    sector_scale = cfg.sector_angle_deg / 360.0
    torus_scale = 360.0 / cfg.sector_angle_deg
    ch_mat = mat_map["transmutation_channel"]
    ch_sector_vol = geom_info.full_torus_volumes_cm3["transmutation_channel"] * sector_scale
    ch_mat.volume = ch_sector_vol
    ch_mat.depletable = True

    sink_mat: openmc.Material | None = None
    if extract_elements:
        sink_mat = openmc.Material(name="extracted_stream")
        sink_mat.add_nuclide("He4", 1.0, percent_type="ao")
        sink_mat.set_density("g/cm3", 1.0e-12)
        sink_mat.volume = ch_sector_vol
        sink_mat.depletable = True
        materials.append(sink_mat)

    materials.cross_sections = str(xs_path)
    geometry = _build_depletion_geometry(geom_info.dagmc_h5m_path, cfg, sink_material=sink_mat)
    sources = build_plasma_source(cfg)

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.batches = cfg.batches
    settings.particles = cfg.particles_per_batch
    settings.source = sources
    settings.temperature = {
        "method": "interpolation",
        "default": cfg.temperature_k,
        "tolerance": 700.0,
    }
    settings.photon_transport = False

    model = openmc.Model(geometry=geometry, materials=materials, settings=settings)

    # Timesteps [days]: uniform irradiation steps + incremental cooling milestones
    irrad_dt_days = (irradiation_years * 365.25) / irradiation_steps
    timesteps_days: List[float] = [irrad_dt_days] * irradiation_steps
    sector_source_rate = cfg.dt_neutron_rate_per_s * sector_scale
    source_rates: List[float] = [sector_source_rate] * irradiation_steps

    prev_cool = 0.0
    for cy in cooling_years:
        dt_cool = (cy - prev_cool) * 365.25
        if dt_cool > 0.0:
            timesteps_days.append(dt_cool)
            source_rates.append(0.0)
            prev_cool = cy

    prev_cwd = Path.cwd()
    os.chdir(run_dir)
    try:
        operator = openmc.deplete.CoupledOperator(
            model,
            chain_file=str(chain_path),
            normalization_mode="source-rate",
            reduce_chain_level=3,
        )
        integrator = openmc.deplete.CF4Integrator(
            operator,
            timesteps=timesteps_days,
            source_rates=source_rates,
            timestep_units="d",
        )
        if extract_elements and sink_mat is not None:
            integrator.add_transfer_rate(
                ch_mat,
                list(extract_elements),
                extraction_rate_per_day,
                transfer_rate_units="1/d",
                timesteps=list(range(irradiation_steps)),
                destination_material=sink_mat,
            )
        if threads is not None:
            openmc.run_args = {"threads": threads}
        integrator.integrate()
    finally:
        os.chdir(prev_cwd)

    res_h5 = openmc.deplete.Results(str(run_dir / "depletion_results.h5"))
    times_years = np.asarray(res_h5.get_times(time_units="a"), dtype=float)
    eoi_idx = irradiation_steps
    ch_id = str(ch_mat.id)
    sink_id = str(sink_mat.id) if sink_mat is not None else None

    def _pair_traj(nuc: str) -> Dict[str, List[float]]:
        bl = _nuclide_mass_kg(res_h5, ch_id, nuc, torus_scale)
        ex = _nuclide_mass_kg(res_h5, sink_id, nuc, torus_scale) if sink_id else np.zeros_like(bl)
        return {
            "blanket_kg": [float(x) for x in bl],
            "extracted_kg": [float(x) for x in ex],
            "total_kg": [float(x) for x in (bl + ex)],
        }

    summary: Dict[str, Any] = {
        "preset": cfg.name,
        "channel_kind": cfg.channel_kind,
        "nuclear_data_library": cfg.nuclear_data_library,
        "chain_file": str(chain_path),
        "isomer_patched": bool(chain_path != raw_chain),
        "extract_elements": list(extract_elements) if extract_elements else [],
        "extraction_rate_per_day": extraction_rate_per_day if extract_elements else 0.0,
        "times_years": [float(t) for t in times_years],
        "eoi_index": eoi_idx,
        "eoi_years": float(times_years[eoi_idx]),
        "final_years": float(times_years[-1]),
        "trajectories": {},
    }

    if cfg.channel_kind == "lihg":
        for nuc in ("Hg198", "Au197", "Au195", "Tl204"):
            summary["trajectories"][nuc] = _pair_traj(nuc)
        hg198_0 = summary["trajectories"]["Hg198"]["blanket_kg"][0]
        hg198_eoi = summary["trajectories"]["Hg198"]["blanket_kg"][eoi_idx]
        au197_bl = summary["trajectories"]["Au197"]["blanket_kg"][eoi_idx]
        au197_ex = summary["trajectories"]["Au197"]["extracted_kg"][eoi_idx]
        au197_tot = au197_bl + au197_ex
        au195_g = summary["trajectories"]["Au195"]["total_kg"][eoi_idx] * 1.0e3
        tl204_g = summary["trajectories"]["Tl204"]["total_kg"][eoi_idx] * 1.0e3
        summary["chrysopoeia"] = {
            "au197_in_blanket_eoi_kg": au197_bl,
            "au197_extracted_cumulative_kg": au197_ex,
            "au197_total_produced_kg": au197_tot,
            "au195_in_blanket_eoi_g": au195_g,
            "tl204_in_blanket_eoi_g": tl204_g,
            "hg198_depleted_fraction": (hg198_0 - hg198_eoi) / hg198_0 if hg198_0 > 0 else 0.0,
            "au_cooldown_to_100_bq_per_g_years": _cooldown_years_for_gold_exemption(
                au197_tot, au195_g, 100.0
            ),
            "au_cooldown_to_10_bq_per_g_years": _cooldown_years_for_gold_exemption(
                au197_tot, au195_g, 10.0
            ),
            "au_cooldown_to_1_bq_per_g_years": _cooldown_years_for_gold_exemption(
                au197_tot, au195_g, 1.0
            ),
        }

    elif cfg.channel_kind == "ndli":
        for nuc in ("Nd148", "Pm147", "Sm147", "Sm151"):
            summary["trajectories"][nuc] = _pair_traj(nuc)
        pm_bl = summary["trajectories"]["Pm147"]["blanket_kg"][eoi_idx]
        pm_ex = summary["trajectories"]["Pm147"]["extracted_kg"][eoi_idx]
        pm_tot = pm_bl + pm_ex
        lam_pm = math.log(2.0) / PM147_HALF_LIFE_S
        pm_mci = (lam_pm * (pm_tot * 1.0e3 / PM147_MOLAR_MASS_G) * AVOGADRO) / 3.7e16
        summary["beta_battery"] = {
            "pm147_in_blanket_eoi_kg": pm_bl,
            "pm147_extracted_cumulative_kg": pm_ex,
            "pm147_total_kg": pm_tot,
            "pm147_activity_eoi_MCi": pm_mci,
            "sm151_impurity_total_kg": summary["trajectories"]["Sm151"]["total_kg"][eoi_idx],
        }

    elif cfg.channel_kind in ("np237_metal", "npo2", "npf4_salt", "th232", "pa231", "u238"):
        for nuc in ("Np237", "Np236", "Np236_m1", "Pu236", "Pu238", "Pu239", "U232", "U233", "U234", "U236", "Pa231", "Th232"):
            summary["trajectories"][nuc] = _pair_traj(nuc)
        pu236 = summary["trajectories"]["Pu236"]["total_kg"][eoi_idx]
        pu238 = summary["trajectories"]["Pu238"]["total_kg"][eoi_idx]
        pu239 = summary["trajectories"]["Pu239"]["total_kg"][eoi_idx]
        pu_tot = pu236 + pu238 + pu239
        u232 = summary["trajectories"]["U232"]["total_kg"][eoi_idx]
        u233 = summary["trajectories"]["U233"]["total_kg"][eoi_idx]
        u234 = summary["trajectories"]["U234"]["total_kg"][eoi_idx]
        u236 = summary["trajectories"]["U236"]["total_kg"][eoi_idx]
        u_tot = u232 + u233 + u234 + u236
        summary["actinide_safeguards"] = {
            "u232_total_kg": u232,
            "u233_total_kg": u233,
            "u232_fraction_of_bred_u": u232 / u_tot if u_tot > 0 else 0.0,
            "u_self_protecting_gt_100ppm": bool(u_tot > 0 and (u232 / u_tot) > 1.0e-4),
            "pu236_total_kg": pu236,
            "pu238_total_kg": pu238,
            "pu239_total_kg": pu239,
            "pu236_fraction_of_bred_pu": pu236 / pu_tot if pu_tot > 0 else 0.0,
            "pu_self_protecting_gt_100ppm": bool(pu_tot > 0 and (pu236 / pu_tot) > 1.0e-4),
            "pa231_total_kg": summary["trajectories"]["Pa231"]["total_kg"][eoi_idx],
        }

    (run_dir / "depletion_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
