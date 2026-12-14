"""Parametric 3D ARC-class tokamak CAD and DAGMC exporter (Paramak + cad-to-dagmc).

Supports both Marathon Fusion's idealized 100%-coverage concentric D-shaped shells
and realistic 3D engineering cutouts (upper/lower divertor cassettes + outboard
equatorial diagnostic/heating port duct).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cadquery as cq
import paramak
from cad_to_dagmc import CadToDagmc
from paramak import LayerType

from .presets import TokamakTransmutationConfig


@dataclass
class BuiltGeometry:
    """Outputs and volume/mass diagnostics from the Paramak -> DAGMC geometry build."""

    dagmc_h5m_path: Path
    step_path: Path | None
    layer_order: List[str]
    full_torus_volumes_cm3: Dict[str, float]
    sector_angle_deg: float
    cad_revolve_angle_deg: float


def _build_radial_spec(
    cfg: TokamakTransmutationConfig,
) -> Tuple[List[tuple], Dict[str, str]]:
    """Construct the Paramak `radial_build` sequence (r=0 -> inboard -> plasma -> outboard)."""
    layers_outward: List[Tuple[str, str, float, float]] = []
    layers_outward.append(
        ("first_wall_w", "first_wall_w", cfg.first_wall_w_cm, cfg.first_wall_w_cm)
    )

    if cfg.channel_before_inner_structure:
        if cfg.channel_kind != "none" and cfg.channel_thickness_cm > 0.0:
            layers_outward.append(
                (
                    "transmutation_channel",
                    "transmutation_channel",
                    cfg.channel_thickness_cm,
                    cfg.channel_thickness_cm,
                )
            )
        if cfg.inner_structure_v_cm > 0.0:
            layers_outward.append(
                (
                    "inner_structure_v4cr4ti",
                    "structure_v4cr4ti",
                    cfg.inner_structure_v_cm,
                    cfg.inner_structure_v_cm,
                )
            )
        if cfg.outer_structure_v_cm > 0.0:
            layers_outward.append(
                (
                    "outer_structure_v4cr4ti",
                    "structure_v4cr4ti",
                    cfg.outer_structure_v_cm,
                    cfg.outer_structure_v_cm,
                )
            )
    else:
        if cfg.inner_structure_v_cm > 0.0:
            layers_outward.append(
                (
                    "inner_structure_v4cr4ti",
                    "structure_v4cr4ti",
                    cfg.inner_structure_v_cm,
                    cfg.inner_structure_v_cm,
                )
            )
        if cfg.channel_kind != "none" and cfg.channel_thickness_cm > 0.0:
            layers_outward.append(
                (
                    "transmutation_channel",
                    "transmutation_channel",
                    cfg.channel_thickness_cm,
                    cfg.channel_thickness_cm,
                )
            )
        if cfg.outer_structure_v_cm > 0.0:
            layers_outward.append(
                (
                    "outer_structure_v4cr4ti",
                    "structure_v4cr4ti",
                    cfg.outer_structure_v_cm,
                    cfg.outer_structure_v_cm,
                )
            )

    layers_outward.append(
        ("flibe_blanket", "flibe_blanket", cfg.inboard_flibe_cm, cfg.outboard_flibe_cm)
    )
    if cfg.blanket_tank_eurofer_cm > 0.0:
        layers_outward.append(
            (
                "blanket_tank_eurofer97",
                "blanket_tank_eurofer97",
                cfg.blanket_tank_eurofer_cm,
                cfg.blanket_tank_eurofer_cm,
            )
        )

    inboard_edge_of_plasma = cfg.major_radius_cm - cfg.minor_radius_cm
    total_inboard_build = cfg.plasma_gap_cm + sum(ib for _, _, ib, _ in layers_outward)
    center_hole_cm = inboard_edge_of_plasma - total_inboard_build
    if center_hole_cm <= 1.0:
        raise ValueError(
            f"Inboard build ({total_inboard_build:.1f} cm) exceeds plasma inner edge "
            f"({inboard_edge_of_plasma:.1f} cm)."
        )

    radial_build: List[tuple] = [(LayerType.GAP, center_hole_cm)]
    for part_name, _, ib_cm, _ in reversed(layers_outward):
        radial_build.append((LayerType.SOLID, ib_cm, part_name))
    radial_build.append((LayerType.GAP, cfg.plasma_gap_cm))
    radial_build.append((LayerType.PLASMA, 2.0 * cfg.minor_radius_cm))
    radial_build.append((LayerType.GAP, cfg.plasma_gap_cm))
    for _, _, _, ob_cm in layers_outward:
        radial_build.append((LayerType.SOLID, ob_cm))

    part_to_mat = {part_name: mat_tag for part_name, mat_tag, _, _ in layers_outward}
    return radial_build, part_to_mat


def _build_divertor_cut_volume(cfg: TokamakTransmutationConfig) -> cq.Workplane:
    """Create upper + lower cylindrical bands (|z| >= divertor_z_cut_cm) for divertor cassettes."""
    r_max = cfg.major_radius_cm + cfg.minor_radius_cm + 220.0
    z_cut = cfg.divertor_z_cut_cm
    z_top = z_cut + 300.0
    upper = (
        cq.Workplane("XY")
        .workplane(offset=z_cut)
        .circle(r_max)
        .extrude(z_top - z_cut)
    )
    lower = (
        cq.Workplane("XY")
        .workplane(offset=-z_top)
        .circle(r_max)
        .extrude(z_top - z_cut)
    )
    return upper.union(lower)


def _build_equatorial_port_duct(cfg: TokamakTransmutationConfig) -> cq.Workplane:
    """Create an outboard radial port box centered at phi = 45 deg cutting all outboard shells."""
    phi_mid = math.radians(0.5 * cfg.sector_angle_deg)
    r_inner = cfg.major_radius_cm + 0.3 * cfg.minor_radius_cm
    r_outer = cfg.major_radius_cm + cfg.minor_radius_cm + 220.0
    radial_len = r_outer - r_inner
    r_mid = 0.5 * (r_inner + r_outer)

    # Tangential width chosen to subtend equatorial_port_toroidal_deg at the outboard first wall
    r_fw_ob = cfg.major_radius_cm + cfg.minor_radius_cm + cfg.plasma_gap_cm
    port_width_cm = 2.0 * r_fw_ob * math.tan(0.5 * math.radians(cfg.equatorial_port_toroidal_deg))
    port_height_cm = 2.0 * cfg.equatorial_port_half_height_cm

    box = (
        cq.Workplane("XY")
        .box(radial_len, port_width_cm, port_height_cm, centered=(True, True, True))
        .translate((r_mid, 0.0, 0.0))
        .rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), math.degrees(phi_mid))
    )
    return box


def _safe_volume(wp: cq.Workplane) -> float:
    """Return total solid volume [cm^3] of a CadQuery Workplane or Shape."""
    val = wp.val()
    if val is None:
        return 0.0
    return float(val.Volume())


def build_tokamak_dagmc(
    cfg: TokamakTransmutationConfig,
    output_dir: Path,
    export_step: bool = False,
    min_mesh_size: float = 0.5,
    max_mesh_size: float = 15.0,
) -> BuiltGeometry:
    """Build the layered 3D tokamak CAD with Paramak and export a watertight DAGMC h5m.

    To eliminate ray-tracing lost particles along OpenMC's 0-deg and 90-deg
    reflective planes (y=0, x=0), the CAD sector is revolved with a 2-deg
    overhang on both ends ([-2 deg, +92 deg]) and clipped by OpenMC's analytic
    reflective planes at phi=0 deg and phi=90 deg.

    When `cfg.realistic_ports=True`, replaces the top/bottom divertor zones
    (|z| >= divertor_z_cut_cm) with a W/CuCrZr/Eurofer97 divertor cassette and
    carves an open outboard equatorial diagnostic/RF port duct centered at phi=45 deg.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    overhang_deg = 2.0 if cfg.sector_angle_deg < 360.0 else 0.0
    revolve_start_deg = -overhang_deg
    revolve_angle_deg = cfg.sector_angle_deg + 2.0 * overhang_deg

    radial_build, part_to_mat = _build_radial_spec(cfg)
    raw_assembly = paramak.tokamak_from_plasma(
        radial_build=radial_build,
        elongation=cfg.elongation,
        triangularity=cfg.triangularity,
        rotation_start_angle=revolve_start_deg,
        rotation_angle=revolve_angle_deg,
    )

    div_cut = _build_divertor_cut_volume(cfg) if cfg.realistic_ports else None
    port_cut = _build_equatorial_port_duct(cfg) if cfg.realistic_ports else None
    divertor_parts: List[cq.Workplane] = []

    solid_assembly = cq.Assembly()
    material_tags: List[str] = []
    layer_order: List[str] = []
    full_torus_volumes_cm3: Dict[str, float] = {}
    torus_scale = 360.0 / revolve_angle_deg
    # Exact 90-deg sector volume scale for non-axisymmetric features (port cut sits strictly inside [0, 90])
    sector_clip = (
        cq.Workplane("XY")
        .moveTo(0.0, 0.0)
        .lineTo(1200.0, 0.0)
        .lineTo(1200.0, 1200.0)
        .lineTo(0.0, 1200.0)
        .close()
        .extrude(1200.0, both=True)
        if cfg.realistic_ports and abs(cfg.sector_angle_deg - 90.0) < 1e-6
        else None
    )

    def _add_workplane_solids(wp: cq.Workplane, part_name: str, mat_tag: str) -> None:
        solids = wp.solids().vals()
        for idx, solid in enumerate(solids):
            if float(solid.Volume()) <= 1.0:
                continue
            label = part_name if len(solids) == 1 else f"{part_name}_{idx}"
            solid_assembly.add(cq.Workplane(obj=solid), name=label)
            material_tags.append(mat_tag)

    for part_name, sub_asm in raw_assembly.objects.items():
        if part_name == "plasma" or sub_asm.obj is None:
            continue
        if part_name not in part_to_mat:
            continue

        part_wp: cq.Workplane = sub_asm.obj

        if cfg.realistic_ports and div_cut is not None and port_cut is not None:
            # 1. Extract the top/bottom divertor cassette region from all interior layers
            #    (keeping the outer Eurofer blanket tank intact around the divertor)
            if part_name != "blanket_tank_eurofer97":
                div_piece = part_wp.intersect(div_cut)
                if _safe_volume(div_piece) > 1.0:
                    divertor_parts.append(div_piece)
                part_wp = part_wp.cut(div_cut)
            # 2. Carve the outboard equatorial vacuum port duct through every shell
            part_wp = part_wp.cut(port_cut)

        if _safe_volume(part_wp) <= 1.0:
            continue

        _add_workplane_solids(part_wp, part_name, part_to_mat[part_name])
        layer_order.append(part_name)

        if sector_clip is not None:
            clipped_vol = _safe_volume(part_wp.intersect(sector_clip))
            full_torus_volumes_cm3[part_name] = clipped_vol * (360.0 / cfg.sector_angle_deg)
        else:
            full_torus_volumes_cm3[part_name] = _safe_volume(part_wp) * torus_scale

    if cfg.realistic_ports and divertor_parts:
        div_merged = divertor_parts[0]
        for extra in divertor_parts[1:]:
            div_merged = div_merged.union(extra)
        _add_workplane_solids(div_merged, "divertor_cassette", "divertor_cassette")
        layer_order.append("divertor_cassette")
        if sector_clip is not None:
            clipped_vol = _safe_volume(div_merged.intersect(sector_clip))
            full_torus_volumes_cm3["divertor_cassette"] = clipped_vol * (
                360.0 / cfg.sector_angle_deg
            )
        else:
            full_torus_volumes_cm3["divertor_cassette"] = _safe_volume(div_merged) * torus_scale

    step_path: Path | None = None
    if export_step:
        step_path = output_dir / "tokamak.step"
        solid_assembly.save(str(step_path))

    dagmc_path = output_dir / "dagmc.h5m"
    c2d = CadToDagmc()
    c2d.add_cadquery_object(
        cadquery_object=solid_assembly,
        material_tags=material_tags,
    )
    c2d.export_dagmc_h5m_file(
        filename=str(dagmc_path),
        imprint=True,
        meshing_backend="gmsh",
        h5m_backend="h5py",
        min_mesh_size=min_mesh_size,
        max_mesh_size=max_mesh_size,
    )

    return BuiltGeometry(
        dagmc_h5m_path=dagmc_path,
        step_path=step_path,
        layer_order=layer_order,
        full_torus_volumes_cm3=full_torus_volumes_cm3,
        sector_angle_deg=cfg.sector_angle_deg,
        cad_revolve_angle_deg=revolve_angle_deg,
    )
