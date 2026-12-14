"""Command-line entry point for tokamak blanket transmutation, depletion, criticality, and dose runs."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import List

from .compact_target import run_compact_dt_target, run_reactor_pin_depletion
from .depletion import run_coupled_depletion
from .dose import run_battery_shielding_simulation
from .presets import PRESETS
from .simulation import run_keff_simulation, run_transport_simulation


def _print_transport_summary(res: dict) -> None:
    cfg = res["config"]
    tbr = res["tbr"]
    inv = res["inventory"]
    tx = res["transmutation"]
    print("=" * 74)
    print(f"Preset:  {cfg['name']} ({cfg['paper_ref']})")
    print(
        f"Library: {cfg['nuclear_data_library']} | Source: {cfg['source_kind']} "
        f"({cfg['spin_polarization']}) | Ports: {cfg['realistic_ports']} | "
        f"Channel: {cfg['channel_thickness_cm']:.1f} cm ({cfg['channel_kind']})"
    )
    print(f"TBR total: {tbr['total']['mean']:.4f} +/- {tbr['total']['std_dev']:.4f}")
    for mname, val in tbr["by_material"].items():
        if val["mean"] > 1e-5:
            print(f"  - {mname:24s}: {val['mean']:.4f} +/- {val['std_dev']:.4f}")
    print(
        f"Nuclear heating: {res['heating_mw']['total_nuclear_mw']:.1f} MW "
        f"(M = {res['heating_mw']['energy_multiplication_M']:.3f})"
    )
    if res.get("structural_damage"):
        print("Structural radiation damage (volume-averaged):")
        for mname, d in res["structural_damage"].items():
            print(
                f"  - {mname:24s}: {d['dpa_per_fpy']:6.2f} DPA/FPY | "
                f"{d['he_appm_per_fpy']:7.1f} He appm/FPY | {d['h_appm_per_fpy']:7.1f} H appm/FPY"
            )
    if res.get("photon_dose"):
        pd = res["photon_dose"]["outer_tank_prompt_sv_per_hr"]
        print(f"Outer-tank prompt photon dose: {pd['mean']:.1f} +/- {pd['std_dev']:.1f} Sv/hr")
    if res.get("mesh_rz"):
        mr = res["mesh_rz"]
        print(
            f"2D (R,Z) mesh peak: q''' = {mr['peak_heating_mw_per_m3']:.2f} MW/m^3 | "
            f"DPA = {mr['peak_dpa_per_fpy_ref40ev']:.2f}/FPY | "
            f"fast flux = {mr['peak_fast_flux_n_cm2_s']:.2e} n/cm^2/s"
        )
    if inv:
        print(
            f"Channel volume (360 deg): {inv.get('channel_volume_m3', 0):.2f} m^3 | "
            f"rho = {inv.get('channel_density_g_cm3', 0):.3f} g/cm^3 | "
            f"total = {inv.get('channel_total_mass_tonnes', 0):.1f} t"
        )
    if tx:
        print(f"Product: {tx['product']} ({tx['primary_reaction']})")
        for key in ("au197_kg_per_year", "pm147_kg_per_year", "pa231_kg_per_year", "pu236_kg_per_year"):
            if key in tx:
                print(f"  - {key:24s}: {tx[key]['mean']:.1f} +/- {tx[key]['std_dev']:.1f} kg/yr")
        if "fission_power_mw" in tx:
            print(f"  - fast fission power      : {tx['fission_power_mw']:.1f} MW")
    print("=" * 74)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run SOTA 3D fusion blanket transmutation, depletion, criticality, and shielding models."
    )
    parser.add_argument(
        "--mode",
        choices=["transport", "keff", "deplete", "shield", "compact", "reactor-pin"],
        default="transport",
        help="Simulation mode.",
    )
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="chrysopoeia_ref")
    parser.add_argument("--library", choices=["jendl5", "endfb80", "fendl32", "fendl32_jendl5"], default=None)
    parser.add_argument("--channel-cm", type=float, default=None)
    parser.add_argument("--feedstock-at-pct", type=float, default=None)
    parser.add_argument("--source-kind", choices=["ring", "tokamak"], default=None)
    parser.add_argument("--spin", choices=["isotropic", "parallel", "longitudinal"], default=None)
    parser.add_argument("--realistic-ports", action="store_true")
    parser.add_argument("--photon-transport", action="store_true")
    parser.add_argument("--mesh-tally", action="store_true")
    parser.add_argument("--batches", type=int, default=None)
    parser.add_argument("--particles", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--export-step", action="store_true")
    parser.add_argument("--reuse-dagmc", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    # Depletion options
    parser.add_argument("--irrad-years", type=float, default=1.0)
    parser.add_argument("--irrad-steps", type=int, default=4)
    parser.add_argument("--extract-elements", nargs="*", default=None)
    parser.add_argument("--extract-rate-per-day", type=float, default=0.01)
    # Shielding & compact options
    parser.add_argument("--fuel", choices=["pu236_tl208", "pb210_brem", "pu238_ref"], default="pu236_tl208")
    parser.add_argument("--shield-cm", type=float, default=6.0)
    parser.add_argument("--shield-mat", choices=["du", "w", "pb"], default="du")
    parser.add_argument("--compact-target", choices=["th232_20cm", "th230_27pct_20cm", "np237_1kg"], default="th232_20cm")
    parser.add_argument("--pin-nuclide", choices=["Pa231", "Th228"], default="Pa231")
    parser.add_argument("--list-presets", action="store_true")
    args = parser.parse_args(argv)

    if args.list_presets:
        for name, cfg in PRESETS.items():
            print(f"{name:30s} | {cfg.paper_ref}")
            print(f"  {cfg.description}")
        return 0

    workspace_root = Path(__file__).resolve().parent.parent

    if args.mode == "shield":
        rdir = args.run_dir or (workspace_root / "runs" / f"shield_{args.fuel}_{args.shield_cm:g}cm_{args.shield_mat}")
        res = run_battery_shielding_simulation(
            fuel_name=args.fuel,
            shield_thickness_cm=args.shield_cm,
            run_dir=rdir,
            workspace_root=workspace_root,
            shield_material=args.shield_mat,
            library=args.library or "endfb80",
            batches=args.batches or 20,
            particles=args.particles or 50_000,
            threads=args.threads,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.mode == "compact":
        rdir = args.run_dir or (workspace_root / "runs" / f"compact_{args.compact_target}")
        res = run_compact_dt_target(
            target_kind=args.compact_target,
            run_dir=rdir,
            workspace_root=workspace_root,
            library=args.library or "endfb80",
            batches=args.batches or 20,
            particles=args.particles or 40_000,
            threads=args.threads,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.mode == "reactor-pin":
        rdir = args.run_dir or (workspace_root / "runs" / f"reactor_pin_{args.pin_nuclide.lower()}")
        res = run_reactor_pin_depletion(
            pin_nuclide=args.pin_nuclide,
            run_dir=rdir,
            workspace_root=workspace_root,
            library=args.library or "endfb80",
            batches=args.batches or 20,
            particles=args.particles or 20_000,
            threads=args.threads,
        )
        print(json.dumps(res, indent=2))
        return 0

    cfg = PRESETS[args.preset]
    updates = {}
    if args.library is not None:
        updates["nuclear_data_library"] = args.library
    if args.channel_cm is not None:
        updates["channel_thickness_cm"] = args.channel_cm
    if args.feedstock_at_pct is not None:
        updates["feedstock_at_pct"] = args.feedstock_at_pct
    if args.source_kind is not None:
        updates["source_kind"] = args.source_kind
    if args.spin is not None:
        updates["spin_polarization"] = args.spin
    if args.realistic_ports:
        updates["realistic_ports"] = True
    if args.photon_transport:
        updates["photon_transport"] = True
    if args.mesh_tally:
        updates["enable_mesh_tally"] = True
    if args.batches is not None:
        updates["batches"] = args.batches
    if args.particles is not None:
        updates["particles_per_batch"] = args.particles
    if updates:
        cfg = dataclasses.replace(cfg, **updates)

    if args.mode == "keff":
        rdir = args.run_dir or (workspace_root / "runs" / f"keff_{cfg.channel_kind}_{cfg.channel_thickness_cm*10:g}mm")
        res = run_keff_simulation(
            cfg=cfg,
            run_dir=rdir,
            workspace_root=workspace_root,
            batches=args.batches or 60,
            particles=args.particles or 5_000,
            threads=args.threads,
            reuse_dagmc=args.reuse_dagmc,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.mode == "deplete":
        rdir = args.run_dir or (workspace_root / "runs" / f"deplete_{cfg.name}_{args.irrad_years:g}yr")
        res = run_coupled_depletion(
            cfg=cfg,
            run_dir=rdir,
            workspace_root=workspace_root,
            irradiation_years=args.irrad_years,
            irradiation_steps=args.irrad_steps,
            extract_elements=args.extract_elements,
            extraction_rate_per_day=args.extract_rate_per_day,
            threads=args.threads,
            reuse_dagmc=args.reuse_dagmc,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "trajectories"}, indent=2))
        return 0

    run_dir = args.run_dir or (workspace_root / "runs" / f"{cfg.name}_{cfg.nuclear_data_library}")
    res = run_transport_simulation(
        cfg=cfg,
        run_dir=run_dir,
        workspace_root=workspace_root,
        threads=args.threads,
        export_step=args.export_step,
        reuse_dagmc=args.reuse_dagmc,
    )
    _print_transport_summary(res)
    print(f"Saved summary: {run_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
