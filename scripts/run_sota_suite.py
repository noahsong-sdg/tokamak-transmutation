#!/usr/bin/env python3
"""Run the full 6-track SOTA neutronics campaign and export figures + report to docs/."""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokamak_transmutation.compact_target import run_compact_dt_target, run_reactor_pin_depletion
from tokamak_transmutation.depletion import run_coupled_depletion
from tokamak_transmutation.dose import run_battery_shielding_simulation
from tokamak_transmutation.plotting import (
    plot_criticality_curve,
    plot_depletion_summary,
    plot_rz_maps,
    plot_sota_tbr_au_comparison,
)
from tokamak_transmutation.presets import PRESETS
from tokamak_transmutation.simulation import run_keff_simulation, run_transport_simulation


def main() -> int:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    runs = root / "runs"
    fig_dir = root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    threads = 10

    report: Dict[str, Any] = {}

    def _load_or_run_transport(cfg, rdir: Path, reuse_dagmc: Path | None = None):
        sfile = rdir / "summary.json"
        if sfile.is_file():
            return json.loads(sfile.read_text())
        return run_transport_simulation(cfg, rdir, root, threads=threads, reuse_dagmc=reuse_dagmc)

    # -------------------------------------------------------------------------
    # Track 1: Multi-library Nuclear Data UQ (JENDL-5 vs ENDF/B-VIII.0 vs FENDL-3.2/JENDL-5)
    # -------------------------------------------------------------------------
    ref_dagmc = runs / "chrysopoeia_ref_jendl5" / "dagmc.h5m"
    ch_j5 = _load_or_run_transport(
        dataclasses.replace(PRESETS["chrysopoeia_ref"], batches=20, particles_per_batch=20_000),
        runs / "sota_v2_chrysopoeia_jendl5",
        reuse_dagmc=ref_dagmc if ref_dagmc.is_file() else None,
    )
    ch_dagmc = Path(ch_j5["statepoint"]).parent / "dagmc.h5m"
    if not ch_dagmc.is_file():
        ch_dagmc = ref_dagmc
    ch_e80 = _load_or_run_transport(
        dataclasses.replace(
            PRESETS["chrysopoeia_ref"], nuclear_data_library="endfb80", batches=20, particles_per_batch=20_000
        ),
        runs / "sota_v2_chrysopoeia_endfb80",
        reuse_dagmc=ch_dagmc,
    )
    ch_f32 = _load_or_run_transport(
        dataclasses.replace(
            PRESETS["chrysopoeia_ref"], nuclear_data_library="fendl32_jendl5", batches=20, particles_per_batch=20_000
        ),
        runs / "sota_v2_chrysopoeia_fendl32_jendl5",
        reuse_dagmc=ch_dagmc,
    )
    report["track1_multilibrary_uq"] = {
        "chrysopoeia_jendl5": {
            "tbr": ch_j5["tbr"]["total"],
            "au197_kg_yr": ch_j5["transmutation"]["au197_kg_per_year"],
            "structural_damage": ch_j5["structural_damage"],
        },
        "chrysopoeia_endfb80": {
            "tbr": ch_e80["tbr"]["total"],
            "au197_kg_yr": ch_e80["transmutation"]["au197_kg_per_year"],
        },
        "chrysopoeia_fendl32_jendl5": {
            "tbr": ch_f32["tbr"]["total"],
            "au197_kg_yr": ch_f32["transmutation"]["au197_kg_per_year"],
        },
    }

    # -------------------------------------------------------------------------
    # Track 2 & 3: Realistic 3D Divertor + Equatorial Port + Spin-Polarized Anisotropy
    #              + Coupled Photon Dose + DPA / He-appm / H-appm + 2D (R,Z) Mesh Maps
    # -------------------------------------------------------------------------
    ports_dagmc = runs / "sota_v2_realistic_ports_iso" / "dagmc.h5m"
    ports_iso = _load_or_run_transport(
        dataclasses.replace(PRESETS["chrysopoeia_realistic_ports"], batches=20, particles_per_batch=20_000),
        runs / "sota_v2_realistic_ports_iso",
        reuse_dagmc=ports_dagmc if ports_dagmc.is_file() else None,
    )
    ports_par = _load_or_run_transport(
        dataclasses.replace(PRESETS["chrysopoeia_spin_parallel"], batches=20, particles_per_batch=20_000),
        runs / "sota_v2_realistic_ports_spin_parallel",
        reuse_dagmc=ports_dagmc,
    )
    ports_lon = _load_or_run_transport(
        dataclasses.replace(PRESETS["chrysopoeia_spin_longitudinal"], batches=20, particles_per_batch=20_000),
        runs / "sota_v2_realistic_ports_spin_longitudinal",
        reuse_dagmc=ports_dagmc,
    )
    report["track2_3_ports_and_spin"] = {
        "realistic_ports_iso": {
            "tbr": ports_iso["tbr"]["total"],
            "au197_kg_yr": ports_iso["transmutation"]["au197_kg_per_year"],
            "structural_damage": ports_iso["structural_damage"],
            "photon_dose": ports_iso["photon_dose"],
            "mesh_rz": ports_iso["mesh_rz"],
        },
        "realistic_ports_spin_parallel": {
            "tbr": ports_par["tbr"]["total"],
            "au197_kg_yr": ports_par["transmutation"]["au197_kg_per_year"],
            "structural_damage": ports_par["structural_damage"],
            "mesh_rz": ports_par["mesh_rz"],
        },
        "realistic_ports_spin_longitudinal": {
            "tbr": ports_lon["tbr"]["total"],
            "au197_kg_yr": ports_lon["transmutation"]["au197_kg_per_year"],
            "structural_damage": ports_lon["structural_damage"],
            "mesh_rz": ports_lon["mesh_rz"],
        },
    }

    # -------------------------------------------------------------------------
    # Track 4: Coupled CF4 Depletion + Online Extraction + Isomer-Patched NpO2 Safeguards
    # -------------------------------------------------------------------------
    def _load_or_run_depletion(rdir: Path, fn):
        sfile = rdir / "depletion_summary.json"
        if sfile.is_file():
            return json.loads(sfile.read_text())
        return fn()

    dep_au = _load_or_run_depletion(
        runs / "sota_v2_deplete_chrysopoeia_1yr",
        lambda: run_coupled_depletion(
            dataclasses.replace(PRESETS["chrysopoeia_ref"], batches=10, particles_per_batch=10_000),
            runs / "sota_v2_deplete_chrysopoeia_1yr",
            root,
            irradiation_years=1.0,
            irradiation_steps=4,
            cooling_years=(1.0, 5.0, 10.0, 15.0, 20.0, 30.0),
            threads=threads,
            reuse_dagmc=ch_dagmc,
        ),
    )
    pm_dagmc = runs / "pm147_beta_battery_endfb80" / "dagmc.h5m"
    dep_pm = _load_or_run_depletion(
        runs / "sota_v2_deplete_pm147_5yr_extraction",
        lambda: run_coupled_depletion(
            dataclasses.replace(PRESETS["pm147_beta_battery"], batches=10, particles_per_batch=10_000),
            runs / "sota_v2_deplete_pm147_5yr_extraction",
            root,
            irradiation_years=5.0,
            irradiation_steps=5,
            cooling_years=(1.0, 5.0, 10.0, 20.0),
            extract_elements=["Pm", "Sm"],
            extraction_rate_per_day=0.01,
            threads=threads,
            reuse_dagmc=pm_dagmc if pm_dagmc.is_file() else None,
        ),
    )
    th_dagmc = runs / "alpha_battery_th232_endfb80" / "dagmc.h5m"
    dep_np = _load_or_run_depletion(
        runs / "sota_v2_deplete_npo2_5yr_isomer_patched",
        lambda: run_coupled_depletion(
            dataclasses.replace(PRESETS["alpha_battery_npo2"], batches=10, particles_per_batch=10_000),
            runs / "sota_v2_deplete_npo2_5yr_isomer_patched",
            root,
            irradiation_years=5.0,
            irradiation_steps=5,
            cooling_years=(1.0, 5.0, 15.0, 30.0, 50.0),
            extract_elements=["Pu", "U"],
            extraction_rate_per_day=0.01,
            patch_actinide_isomers=True,
            threads=threads,
            reuse_dagmc=th_dagmc if th_dagmc.is_file() else None,
        ),
    )
    report["track4_depletion"] = {
        "chrysopoeia_1yr_cf4": {k: dep_au[k] for k in ("eoi_years", "final_years", "chrysopoeia")},
        "pm147_5yr_online_extraction": {k: dep_pm[k] for k in ("eoi_years", "final_years", "beta_battery")},
        "npo2_5yr_safeguards_isomer_patched": {
            k: dep_np[k] for k in ("eoi_years", "final_years", "isomer_patched", "actinide_safeguards")
        },
    }

    # -------------------------------------------------------------------------
    # Track 5: Actinide Criticality (keff) Scan & Nuclear-Battery Photon Shielding (ICRP-116)
    # -------------------------------------------------------------------------
    keff_scan = []
    for preset_name, thicknesses_cm in [
        ("alpha_battery_np237", [0.5, 1.5, 2.5, 3.0]),
        ("alpha_battery_npo2", [0.5, 2.5, 5.0]),
    ]:
        for t_cm in thicknesses_cm:
            cfg_k = dataclasses.replace(PRESETS[preset_name], channel_thickness_cm=t_cm)
            reuse = th_dagmc if (abs(t_cm - 0.5) < 1e-6 and th_dagmc.is_file()) else None
            keff_scan.append(
                run_keff_simulation(
                    cfg_k,
                    runs / f"sota_v2_keff_{cfg_k.channel_kind}_{t_cm*10:g}mm",
                    root,
                    batches=50,
                    inactive=12,
                    particles=4_000,
                    threads=threads,
                    reuse_dagmc=reuse,
                )
            )

    shield_res = {}
    for label, fuel, t_cm in [
        ("pu236_6cm_du", "pu236_tl208", 6.0),
        ("pu236_10cm_du", "pu236_tl208", 10.0),
        ("pb210_6cm_du", "pb210_brem", 6.0),
        ("pu238_1cm_du", "pu238_ref", 1.0),
    ]:
        shield_res[label] = run_battery_shielding_simulation(
            fuel_name=fuel,
            shield_thickness_cm=t_cm,
            run_dir=runs / f"sota_v2_shield_{label}",
            workspace_root=root,
            batches=20,
            particles=60_000,
            threads=threads,
        )

    report["track5_criticality_and_shielding"] = {
        "keff_scan": keff_scan,
        "battery_shielding_1kwth_1m": shield_res,
    }

    # -------------------------------------------------------------------------
    # Track 6: arXiv:2609.19166 Compact D-T Disc + Thermal Research-Reactor Pin Depletion
    # -------------------------------------------------------------------------
    compact_res = {}
    for tkind in ("th232_20cm", "th230_27pct_20cm", "np237_1kg"):
        compact_res[tkind] = run_compact_dt_target(
            tkind,
            runs / f"sota_v2_compact_{tkind}",
            root,
            batches=20,
            particles=40_000,
            threads=threads,
        )
    pin_pa = run_reactor_pin_depletion(
        "Pa231",
        runs / "sota_v2_reactor_pin_pa231_1e14",
        root,
        total_years=3.0,
        n_steps=10,
        batches=15,
        particles=15_000,
        threads=threads,
    )
    pin_th = run_reactor_pin_depletion(
        "Th228",
        runs / "sota_v2_reactor_pin_th228_1e14",
        root,
        total_years=3.0,
        n_steps=10,
        batches=15,
        particles=15_000,
        threads=threads,
    )
    report["track6_medical_2609_19166"] = {
        "compact_dt_targets": compact_res,
        "reactor_pin_pa231_to_u232_1e14": {
            "peak_g_per_g": pin_pa["peak_g_per_g"],
            "peak_time_years": pin_pa["peak_time_years"],
            "initial_g": pin_pa["initial_g"],
        },
        "reactor_pin_th228_to_th229_1e14": {
            "peak_g_per_g": pin_th["peak_g_per_g"],
            "peak_time_years": pin_th["peak_time_years"],
            "initial_g": pin_th["initial_g"],
        },
    }

    report["elapsed_seconds"] = round(time.time() - t0, 1)

    # Save reproducible benchmark summary in docs/ (lightweight JSON, git-tracked)
    out_json = root / "docs" / "sota_benchmark_report.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))

    # Generate publication-quality figures into docs/figures/
    plot_sota_tbr_au_comparison(report, fig_dir / "sota_tbr_au_comparison.png")
    plot_rz_maps(
        Path(ports_iso["mesh_rz"]["file"]),
        "3D Tokamak with Divertor Cassettes & Equatorial Port — Isotropic D-T (1.5 GWth)",
        fig_dir / "rz_maps_realistic_ports.png",
    )
    plot_rz_maps(
        Path(ports_lon["mesh_rz"]["file"]),
        "3D Tokamak with Divertor & Port — Longitudinal Spin-Polarized D-T (cos²θ)",
        fig_dir / "rz_maps_spin_longitudinal.png",
    )
    plot_criticality_curve(keff_scan, fig_dir / "criticality_np237_vs_npo2.png")
    plot_depletion_summary(dep_au, fig_dir / "depletion_chrysopoeia_1yr.png")
    plot_depletion_summary(dep_pm, fig_dir / "depletion_pm147_5yr_extraction.png")
    plot_depletion_summary(dep_np, fig_dir / "depletion_npo2_5yr_isomer_patched.png")

    print(f"SOTA 6-track campaign finished in {report['elapsed_seconds']} s.")
    print(f"Report:  {out_json}")
    print(f"Figures: {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
