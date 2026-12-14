"""OpenMC DAGMC transport simulation, criticality scans, structural damage, and mesh tallies."""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import openmc
import openmc.data

from .geometry import BuiltGeometry, build_tokamak_dagmc
from .materials import (
    NUCLIDE_ATOMIC_MASS,
    STRUCTURAL_DISPLACEMENT_ENERGY_EV,
    build_materials,
)
from .presets import TokamakTransmutationConfig
from .source import build_plasma_source

SECONDS_PER_YEAR = 365.25 * 86400.0
AVOGADRO = 6.02214076e23

# Exact Table 5 Au-197 producing reactions from arXiv:2507.13461
AU197_PATHWAYS: List[tuple[str, str]] = [
    ("Hg198", "(n,2n)"),
    ("Hg196", "(n,gamma)"),
    ("Hg198", "(n,d)"),
    ("Hg198", "(n,np)"),
    ("Hg199", "(n,t)"),
    ("Hg199", "(n,nd)"),
    ("Hg199", "(n,2np)"),
    ("Hg199", "(n,3n)"),
]

# Product molar masses [g/mol] for conversion from reactions/source-neutron to kg/yr
PRODUCT_MOLAR_MASS_G: Dict[str, float] = {
    "Au197": 196.96657,
    "Pm147": 146.91514,
    "Pa231": 231.03588,
    "U233": 233.03963,
    "U232": 232.03716,
    "Pu236": 236.04606,
    "Pu238": 238.04956,
    "Pu239": 239.05216,
    "Np237": 237.04817,
    "Pb210": 209.98419,
    "T": 3.01605,
}

# Evaluated fast-neutron branching fraction of 237Np(n,2n) -> 236mNp (22.5 h) -> 236Pu (52.5% beta-)
# From arXiv:2608.12963 Table VI (0.34 b / ~0.46 b total at 14 MeV -> f_isomer ~ 0.74, f_beta = 0.525)
NP237_N2N_TO_PU236_EFFECTIVE_BRANCH = 0.74 * 0.525


def ensure_hybrid_fendl32_jendl5_xml(data_root: Path) -> Path:
    """Create a hybrid cross_sections.xml using FENDL-3.2 where available and JENDL-5 fallback."""
    out_path = data_root / "hybrid_fendl32_jendl5_cross_sections.xml"
    fendl_xml = data_root / "fendl-3.2-hdf5" / "cross_sections.xml"
    jendl_xml = data_root / "jendl-5.0-hdf5" / "cross_sections.xml"
    if not fendl_xml.is_file() or not jendl_xml.is_file():
        raise FileNotFoundError(
            "Hybrid library requires both fendl-3.2-hdf5 and jendl-5.0-hdf5 in nuclear-data/."
        )
    if out_path.is_file():
        return out_path

    f_root = ET.parse(fendl_xml).getroot()
    j_root = ET.parse(jendl_xml).getroot()
    new_root = ET.Element("cross_sections")
    seen: set[tuple[str, str]] = set()

    for lib in f_root.findall("library"):
        key = (lib.attrib.get("type", ""), lib.attrib.get("materials", ""))
        el = ET.SubElement(new_root, "library", dict(lib.attrib))
        el.attrib["path"] = str((fendl_xml.parent / lib.attrib["path"]).resolve())
        seen.add(key)

    for lib in j_root.findall("library"):
        key = (lib.attrib.get("type", ""), lib.attrib.get("materials", ""))
        if key in seen:
            continue
        el = ET.SubElement(new_root, "library", dict(lib.attrib))
        el.attrib["path"] = str((jendl_xml.parent / lib.attrib["path"]).resolve())
        seen.add(key)

    ET.ElementTree(new_root).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def resolve_cross_sections_path(library: str, workspace_root: Path) -> Path:
    """Resolve `jendl5`, `endfb80`, `fendl32`, or `fendl32_jendl5` cross_sections.xml path."""
    data_root = workspace_root / "nuclear-data"
    if library == "fendl32_jendl5":
        return ensure_hybrid_fendl32_jendl5_xml(data_root)
    mapping = {
        "jendl5": data_root / "jendl-5.0-hdf5" / "cross_sections.xml",
        "endfb80": data_root / "endfb-viii.0-hdf5" / "cross_sections.xml",
        "fendl32": data_root / "fendl-3.2-hdf5" / "cross_sections.xml",
    }
    path = mapping.get(library, Path(library))
    if not path.is_file():
        raise FileNotFoundError(
            f"Nuclear data file not found: {path}. "
            f"Run scripts/fetch_nuclear_data.sh to download nuclear data libraries."
        )
    return path


def _build_bounded_dagmc_geometry(
    dagmc_h5m_path: Path,
    cfg: TokamakTransmutationConfig,
) -> openmc.Geometry:
    """Wrap the DAGMC universe inside a 90-deg reflective sector + outer vacuum sphere."""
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

    if abs(cfg.sector_angle_deg - 90.0) < 1e-6:
        plane_phi0 = openmc.YPlane(y0=0.0, boundary_type="reflective")
        plane_phi90 = openmc.XPlane(x0=0.0, boundary_type="reflective")
        region = -outer_sphere & +plane_phi0 & +plane_phi90
    elif abs(cfg.sector_angle_deg - 360.0) < 1e-6:
        region = -outer_sphere
    else:
        raise ValueError(
            f"Only 90-deg and 360-deg sectors are currently supported; got {cfg.sector_angle_deg}"
        )

    root_cell = openmc.Cell(name="tokamak_sector_root", region=region, fill=dag_univ)
    return openmc.Geometry([root_cell])


def _build_rz_mesh(cfg: TokamakTransmutationConfig) -> openmc.CylindricalMesh:
    """Build a 2D (R, Z) CylindricalMesh spanning the entire tokamak radial/vertical cross-section."""
    r_min = max(100.0, cfg.major_radius_cm - cfg.minor_radius_cm - cfg.total_inboard_channel_plus_flibe_cm - 40.0)
    r_max = cfg.major_radius_cm + cfg.minor_radius_cm + cfg.total_outboard_channel_plus_flibe_cm + 50.0
    z_max = cfg.elongation * cfg.minor_radius_cm + cfg.total_outboard_channel_plus_flibe_cm + 40.0

    return openmc.CylindricalMesh(
        r_grid=np.linspace(r_min, r_max, cfg.mesh_nr + 1),
        z_grid=np.linspace(-z_max, z_max, cfg.mesh_nz + 1),
        phi_grid=np.array([0.0, np.radians(cfg.sector_angle_deg)]),
    )


def _build_tallies(
    cfg: TokamakTransmutationConfig,
    mat_map: Dict[str, openmc.Material],
) -> openmc.Tallies:
    """Create TBR, transmutation, heating, structural damage, photon dose, and 2D mesh tallies."""
    tallies = openmc.Tallies()

    # 1. Total TBR across all materials
    tbr_total = openmc.Tally(name="tbr_total")
    tbr_total.scores = ["H3-production"]
    tallies.append(tbr_total)

    # 2. TBR by material
    tbr_by_mat = openmc.Tally(name="tbr_by_material")
    tbr_by_mat.filters = [openmc.MaterialFilter(list(mat_map.values()))]
    tbr_by_mat.scores = ["H3-production"]
    tallies.append(tbr_by_mat)

    # 3. Nuclear heating [eV / source-n] by material
    heating_by_mat = openmc.Tally(name="heating_by_material")
    heating_by_mat.filters = [openmc.MaterialFilter(list(mat_map.values()))]
    heating_by_mat.scores = ["heating"]
    tallies.append(heating_by_mat)

    # 4. Structural radiation damage (NRT DPA via damage-energy, He4-production, H1-production)
    if cfg.enable_damage_tallies:
        struct_mats = [
            mat_map[k]
            for k in ("first_wall_w", "structure_v4cr4ti", "blanket_tank_eurofer97", "divertor_cassette")
            if k in mat_map
        ]
        if struct_mats:
            t_dmg = openmc.Tally(name="structural_damage")
            t_dmg.filters = [openmc.MaterialFilter(struct_mats)]
            t_dmg.scores = ["damage-energy", "He4-production", "H1-production", "flux"]
            tallies.append(t_dmg)

    # 5. Outer blanket tank prompt photon dose rate [pSv*cm^2 * flux] via ICRP-116 AP coefficients
    if cfg.photon_transport and "blanket_tank_eurofer97" in mat_map:
        energies, dose_coeffs = openmc.data.dose_coefficients("photon", geometry="AP", data_source="icrp116")
        t_dose = openmc.Tally(name="outer_tank_photon_dose")
        t_dose.filters = [
            openmc.MaterialFilter([mat_map["blanket_tank_eurofer97"]]),
            openmc.ParticleFilter(["photon"]),
            openmc.EnergyFunctionFilter(energies, dose_coeffs),
        ]
        t_dose.scores = ["flux"]
        tallies.append(t_dose)

    # 6. Feedstock transmutation tallies
    if "transmutation_channel" in mat_map:
        ch_filter = [openmc.MaterialFilter([mat_map["transmutation_channel"]])]

        if cfg.channel_kind == "lihg":
            t_hg = openmc.Tally(name="hg_transmutation")
            t_hg.filters = ch_filter
            t_hg.nuclides = ["Hg196", "Hg198", "Hg199", "Hg200", "Hg202", "Hg204"]
            t_hg.scores = ["(n,2n)", "(n,gamma)", "(n,3n)", "(n,d)", "(n,np)", "(n,t)"]
            tallies.append(t_hg)

        elif cfg.channel_kind == "ndli":
            t_nd = openmc.Tally(name="nd_transmutation")
            t_nd.filters = ch_filter
            t_nd.nuclides = ["Nd148", "Nd146", "Nd150"]
            t_nd.scores = ["(n,2n)", "(n,gamma)"]
            tallies.append(t_nd)

        elif cfg.channel_kind == "th232":
            t_th = openmc.Tally(name="th_transmutation")
            t_th.filters = ch_filter
            t_th.nuclides = ["Th232"]
            t_th.scores = ["(n,2n)", "(n,gamma)", "fission"]
            tallies.append(t_th)

        elif cfg.channel_kind in ("np237_metal", "npo2", "npf4_salt"):
            t_np = openmc.Tally(name="np_transmutation")
            t_np.filters = ch_filter
            t_np.nuclides = ["Np237"]
            t_np.scores = ["(n,2n)", "(n,gamma)", "fission"]
            tallies.append(t_np)

        elif cfg.channel_kind == "pa231":
            t_pa = openmc.Tally(name="pa_transmutation")
            t_pa.filters = ch_filter
            t_pa.nuclides = ["Pa231"]
            t_pa.scores = ["(n,2n)", "(n,gamma)", "fission"]
            tallies.append(t_pa)

        elif cfg.channel_kind == "u238":
            t_u = openmc.Tally(name="u_transmutation")
            t_u.filters = ch_filter
            t_u.nuclides = ["U238"]
            t_u.scores = ["(n,2n)", "(n,gamma)", "fission"]
            tallies.append(t_u)

        # Neutron lethargy flux spectrum in channel and FLiBe
        e_bins = np.logspace(-2, np.log10(20.0e6), 101)
        t_spec = openmc.Tally(name="neutron_spectrum")
        t_spec.filters = [
            openmc.MaterialFilter([mat_map["transmutation_channel"], mat_map["flibe_blanket"]]),
            openmc.EnergyFilter(e_bins),
        ]
        t_spec.scores = ["flux"]
        tallies.append(t_spec)

    # 7. 2D (R,Z) CylindricalMesh tally for heating, damage, and fast/14 MeV flux maps
    if cfg.enable_mesh_tally:
        rz_mesh = _build_rz_mesh(cfg)
        t_mesh = openmc.Tally(name="mesh_rz_heating_damage")
        t_mesh.filters = [openmc.MeshFilter(rz_mesh)]
        t_mesh.scores = ["heating", "damage-energy"]
        tallies.append(t_mesh)

        t_mflux = openmc.Tally(name="mesh_rz_fast_flux")
        t_mflux.filters = [
            openmc.MeshFilter(rz_mesh),
            openmc.ParticleFilter(["neutron"]),
            openmc.EnergyFilter([0.1e6, 10.0e6, 20.0e6]),
        ]
        t_mflux.scores = ["flux"]
        tallies.append(t_mflux)

    return tallies


def _reactions_per_source_n_to_kg_per_year(
    rxn_per_n: float,
    product_molar_mass_g: float,
    dt_neutron_rate_per_s: float,
) -> float:
    """Convert reaction rate [reactions / source-neutron] to annual yield [kg / yr]."""
    atoms_per_year = rxn_per_n * dt_neutron_rate_per_s * SECONDS_PER_YEAR
    return (atoms_per_year / AVOGADRO) * (product_molar_mass_g * 1.0e-3)


def _compute_feedstock_inventory_tonnes(
    cfg: TokamakTransmutationConfig,
    geom: BuiltGeometry,
    mat_map: Dict[str, openmc.Material],
) -> Dict[str, float]:
    """Compute full-tokamak (360-deg) total channel mass and target-isotope mass [tonnes]."""
    if "transmutation_channel" not in mat_map:
        return {}
    ch_mat = mat_map["transmutation_channel"]
    vol_cm3 = geom.full_torus_volumes_cm3["transmutation_channel"]
    rho_g_cm3 = float(ch_mat.get_mass_density())
    total_mass_t = (vol_cm3 * rho_g_cm3) * 1.0e-6

    atom_densities = ch_mat.get_nuclide_atom_densities()
    out: Dict[str, float] = {
        "channel_volume_m3": vol_cm3 * 1.0e-6,
        "channel_density_g_cm3": rho_g_cm3,
        "channel_total_mass_tonnes": total_mass_t,
    }
    for target_nuc in ("Hg198", "Hg196", "Nd148", "Th232", "Np237", "Pa231", "U238", "Li6"):
        if target_nuc in atom_densities:
            n_atoms_per_cm3 = atom_densities[target_nuc] * 1.0e24
            m_g_per_mol = NUCLIDE_ATOMIC_MASS[target_nuc]
            mass_g = (n_atoms_per_cm3 * vol_cm3 / AVOGADRO) * m_g_per_mol
            out[f"{target_nuc}_mass_tonnes"] = mass_g * 1.0e-6
    return out


def _material_total_volume_cm3(mname: str, geom: BuiltGeometry) -> float:
    """Return full-torus volume [cm^3] corresponding to a material tag."""
    if mname == "structure_v4cr4ti":
        return geom.full_torus_volumes_cm3.get(
            "inner_structure_v4cr4ti", 0.0
        ) + geom.full_torus_volumes_cm3.get("outer_structure_v4cr4ti", 0.0)
    return geom.full_torus_volumes_cm3.get(mname, 0.0)


def _compute_structural_damage(
    sp: openmc.StatePoint,
    geom: BuiltGeometry,
    mat_map: Dict[str, openmc.Material],
    dt_neutron_rate_per_s: float,
) -> Dict[str, Dict[str, float]]:
    """Compute volume-averaged NRT DPA/FPY, He appm/FPY, and H appm/FPY for structural materials."""
    if not any(t.name == "structural_damage" for t in sp.tallies.values()):
        return {}
    t_dmg = sp.get_tally(name="structural_damage")
    df = t_dmg.get_pandas_dataframe()
    id_to_name = {m.id: name for name, m in mat_map.items()}

    out: Dict[str, Dict[str, float]] = {}
    for mat_id, group in df.groupby("material"):
        mname = id_to_name.get(int(mat_id), str(mat_id))
        mat = mat_map.get(mname)
        vol_cm3 = _material_total_volume_cm3(mname, geom)
        if mat is None or vol_cm3 <= 0.0:
            continue

        # Total atomic density [atoms / cm^3]
        n_atom_cm3 = sum(mat.get_nuclide_atom_densities().values()) * 1.0e24
        n_atoms_total = n_atom_cm3 * vol_cm3
        if n_atoms_total <= 0.0:
            continue

        scores = {row["score"]: float(row["mean"]) for _, row in group.iterrows()}
        e_d = STRUCTURAL_DISPLACEMENT_ENERGY_EV.get(mname, 40.0)

        # NRT formula: displacements = 0.8 * T_dam / (2 * E_d)
        # OpenMC `damage-energy` score is integrated over the material [eV / source-n]
        dam_ev_per_n = scores.get("damage-energy", 0.0)
        nrt_displacements_per_yr = (0.8 * dam_ev_per_n / (2.0 * e_d)) * dt_neutron_rate_per_s * SECONDS_PER_YEAR
        dpa_per_fpy = nrt_displacements_per_yr / n_atoms_total

        he_per_n = scores.get("He4-production", 0.0) or scores.get("(n,Xa)", 0.0)
        he_atoms_per_yr = he_per_n * dt_neutron_rate_per_s * SECONDS_PER_YEAR
        he_appm_per_fpy = 1.0e6 * he_atoms_per_yr / n_atoms_total

        h_per_n = scores.get("H1-production", 0.0) or scores.get("(n,Xp)", 0.0)
        h_atoms_per_yr = h_per_n * dt_neutron_rate_per_s * SECONDS_PER_YEAR
        h_appm_per_fpy = 1.0e6 * h_atoms_per_yr / n_atoms_total

        out[mname] = {
            "dpa_per_fpy": float(dpa_per_fpy),
            "he_appm_per_fpy": float(he_appm_per_fpy),
            "h_appm_per_fpy": float(h_appm_per_fpy),
            "displacement_energy_ev": float(e_d),
        }
    return out


def _save_rz_mesh_outputs(
    sp: openmc.StatePoint,
    cfg: TokamakTransmutationConfig,
    run_dir: Path,
    dt_neutron_rate_per_s: float,
) -> Dict[str, Any]:
    """Extract 2D (R,Z) heating, NRT DPA, and fast-flux maps and save to `mesh_rz.npz`."""
    if not any(t.name == "mesh_rz_heating_damage" for t in sp.tallies.values()):
        return {}
    t_hd = sp.get_tally(name="mesh_rz_heating_damage")
    t_fl = sp.get_tally(name="mesh_rz_fast_flux")
    mesh = t_hd.find_filter(openmc.MeshFilter).mesh
    r_grid = np.asarray(mesh.r_grid, dtype=float)
    z_grid = np.asarray(mesh.z_grid, dtype=float)
    nr = len(r_grid) - 1
    nz = len(z_grid) - 1

    # Full-torus voxel volume for each (R, Z) ring; note OpenMC scores are per full-torus source neutron
    # when scaled by full-torus sn, and our reflective 90-deg sector maps 1/4 of torus -> scale by 4
    # to convert sector voxel volume to full-torus ring volume!
    sector_frac = cfg.sector_angle_deg / 360.0
    dphi_full = 2.0 * np.pi
    r_areas = 0.5 * dphi_full * (r_grid[1:] ** 2 - r_grid[:-1] ** 2)  # [cm^2] full-torus ring area
    dz = z_grid[1:] - z_grid[:-1]  # [cm]
    # CylindricalMesh flattens in order (z, phi, r) -> shape (nz, 1, nr)
    vol_full_cm3 = np.outer(dz, r_areas)  # (nz, nr) [cm^3]
    # In the 90-deg sector, source rate is sn * sector_frac, and sector voxel volume is vol_full * sector_frac,
    # so ratio (sn_sector / vol_sector) == (sn_full / vol_full)!
    _ = sector_frac

    hd_mean = t_hd.mean.reshape((nz, nr, 2))
    heat_ev_per_n = hd_mean[:, :, 0]
    dam_ev_per_n = hd_mean[:, :, 1]

    ev_to_mj = 1.602176634e-19 * 1.0e-6
    # MW/m^3 = (eV/n * ev_to_mj * sn [MW]) / (vol_cm3 * 1e-6 [m^3])
    heating_mw_m3 = (heat_ev_per_n * ev_to_mj * dt_neutron_rate_per_s) / (vol_full_cm3 * 1.0e-6)

    # Reference structural DPA/FPY using iron/vanadium atomic density (7.2e22 atoms/cm^3, E_d = 40 eV)
    ref_n_atom = 7.2e22
    dpa_fpy = (0.8 * dam_ev_per_n / (2.0 * 40.0)) * dt_neutron_rate_per_s * SECONDS_PER_YEAR / (
        ref_n_atom * vol_full_cm3
    )

    # Fast flux: 2 energy bins [0.1-10 MeV, 10-20 MeV]
    fl_mean = t_fl.mean.reshape((nz, nr, 2))
    flux_01_10 = (fl_mean[:, :, 0] * dt_neutron_rate_per_s) / vol_full_cm3
    flux_gt_10 = (fl_mean[:, :, 1] * dt_neutron_rate_per_s) / vol_full_cm3
    flux_fast = flux_01_10 + flux_gt_10

    npz_path = run_dir / "mesh_rz.npz"
    np.savez_compressed(
        npz_path,
        r_grid=r_grid,
        z_grid=z_grid,
        heating_mw_m3=heating_mw_m3,
        dpa_fpy=dpa_fpy,
        flux_fast_n_cm2_s=flux_fast,
        flux_14mev_n_cm2_s=flux_gt_10,
    )
    return {
        "file": str(npz_path),
        "nr": nr,
        "nz": nz,
        "peak_heating_mw_per_m3": float(np.max(heating_mw_m3)),
        "peak_dpa_per_fpy_ref40ev": float(np.max(dpa_fpy)),
        "peak_fast_flux_n_cm2_s": float(np.max(flux_fast)),
        "peak_14mev_flux_n_cm2_s": float(np.max(flux_gt_10)),
    }


def _load_or_build_geometry(
    cfg: TokamakTransmutationConfig,
    run_dir: Path,
    export_step: bool = False,
    reuse_dagmc: Path | None = None,
) -> BuiltGeometry:
    if reuse_dagmc is not None and Path(reuse_dagmc).is_file():
        meta_path = Path(reuse_dagmc).parent / "geometry_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            return BuiltGeometry(
                dagmc_h5m_path=Path(reuse_dagmc).resolve(),
                step_path=None,
                layer_order=meta["layer_order"],
                full_torus_volumes_cm3=meta["full_torus_volumes_cm3"],
                sector_angle_deg=meta["sector_angle_deg"],
                cad_revolve_angle_deg=meta["cad_revolve_angle_deg"],
            )
    geom_info = build_tokamak_dagmc(cfg, run_dir, export_step=export_step)
    (run_dir / "geometry_meta.json").write_text(
        json.dumps(
            {
                "layer_order": geom_info.layer_order,
                "full_torus_volumes_cm3": geom_info.full_torus_volumes_cm3,
                "sector_angle_deg": geom_info.sector_angle_deg,
                "cad_revolve_angle_deg": geom_info.cad_revolve_angle_deg,
            },
            indent=2,
        )
    )
    return geom_info


def run_transport_simulation(
    cfg: TokamakTransmutationConfig,
    run_dir: Path,
    workspace_root: Path,
    threads: int | None = None,
    export_step: bool = False,
    reuse_dagmc: Path | None = None,
) -> Dict[str, Any]:
    """Execute the full Paramak -> cad-to-dagmc -> openmc-plasma-source -> OpenMC pipeline."""
    openmc.reset_auto_ids()
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    xs_path = resolve_cross_sections_path(cfg.nuclear_data_library, workspace_root)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
    openmc.config["cross_sections"] = str(xs_path)

    geom_info = _load_or_build_geometry(cfg, run_dir, export_step=export_step, reuse_dagmc=reuse_dagmc)
    materials, mat_map = build_materials(cfg)
    materials.cross_sections = str(xs_path)

    geometry = _build_bounded_dagmc_geometry(geom_info.dagmc_h5m_path, cfg)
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
    settings.photon_transport = bool(cfg.photon_transport)

    tallies = _build_tallies(cfg, mat_map)
    model = openmc.Model(
        geometry=geometry,
        materials=materials,
        settings=settings,
        tallies=tallies,
    )
    sp_path = model.run(cwd=str(run_dir), threads=threads)

    inventory = _compute_feedstock_inventory_tonnes(cfg, geom_info, mat_map)
    sn = cfg.dt_neutron_rate_per_s
    ev_to_mj = 1.602176634e-19 * 1.0e-6

    results: Dict[str, Any] = {
        "config": cfg.to_dict(),
        "cross_sections_xml": str(xs_path),
        "statepoint": str(sp_path),
        "volumes_full_torus_cm3": geom_info.full_torus_volumes_cm3,
        "inventory": inventory,
        "tbr": {},
        "heating_mw": {},
        "transmutation": {},
        "structural_damage": {},
        "photon_dose": {},
        "mesh_rz": {},
    }

    with openmc.StatePoint(str(sp_path)) as sp:
        t_tot = sp.get_tally(name="tbr_total")
        results["tbr"]["total"] = {
            "mean": float(t_tot.mean.ravel()[0]),
            "std_dev": float(t_tot.std_dev.ravel()[0]),
        }

        t_mat = sp.get_tally(name="tbr_by_material")
        df_tbr = t_mat.get_pandas_dataframe()
        id_to_name = {m.id: name for name, m in mat_map.items()}
        results["tbr"]["by_material"] = {
            id_to_name.get(int(row["material"]), str(row["material"])): {
                "mean": float(row["mean"]),
                "std_dev": float(row["std. dev."]),
            }
            for _, row in df_tbr.iterrows()
        }

        t_heat = sp.get_tally(name="heating_by_material")
        df_heat = t_heat.get_pandas_dataframe()
        heat_mats: Dict[str, float] = {}
        total_heat_mw = 0.0
        for _, row in df_heat.iterrows():
            mname = id_to_name.get(int(row["material"]), str(row["material"]))
            mw = float(row["mean"]) * ev_to_mj * sn
            heat_mats[mname] = mw
            total_heat_mw += mw
        neutron_birth_mw = 14.07e6 * ev_to_mj * sn
        results["heating_mw"] = {
            "by_material": heat_mats,
            "total_nuclear_mw": total_heat_mw,
            "energy_multiplication_M": total_heat_mw / neutron_birth_mw,
        }

        if cfg.enable_damage_tallies:
            results["structural_damage"] = _compute_structural_damage(sp, geom_info, mat_map, sn)

        if cfg.photon_transport and any(t.name == "outer_tank_photon_dose" for t in sp.tallies.values()):
            t_dose = sp.get_tally(name="outer_tank_photon_dose")
            vol_tank = geom_info.full_torus_volumes_cm3.get("blanket_tank_eurofer97", 0.0)
            if vol_tank > 0.0:
                # Tally scores sum(pSv*cm^2 * track_len [cm]) per source-n -> divide by full volume [cm^3] -> pSv/n
                # Multiply by sn [n/s] * 1e-12 [Sv/pSv] * 3600 [s/hr] -> Sv/hr
                conv = (sn / vol_tank) * 1.0e-12 * 3600.0
                results["photon_dose"] = {
                    "outer_tank_prompt_sv_per_hr": {
                        "mean": float(t_dose.mean.ravel()[0]) * conv,
                        "std_dev": float(t_dose.std_dev.ravel()[0]) * conv,
                    }
                }

        if cfg.enable_mesh_tally:
            results["mesh_rz"] = _save_rz_mesh_outputs(sp, cfg, run_dir, sn)

        def _extract_rxn(tally_name: str, nuc: str, score: str) -> tuple[float, float]:
            df_t = sp.get_tally(name=tally_name).get_pandas_dataframe()
            sub = df_t[(df_t["nuclide"] == nuc) & (df_t["score"] == score)]
            if sub.empty:
                return 0.0, 0.0
            return float(sub["mean"].iloc[0]), float(sub["std. dev."].iloc[0])

        if cfg.channel_kind == "lihg":
            hg198_n2n, hg198_n2n_sd = _extract_rxn("hg_transmutation", "Hg198", "(n,2n)")
            hg196_ng, hg196_ng_sd = _extract_rxn("hg_transmutation", "Hg196", "(n,gamma)")
            hg198_nd, _ = _extract_rxn("hg_transmutation", "Hg198", "(n,d)")
            hg198_nnp, _ = _extract_rxn("hg_transmutation", "Hg198", "(n,np)")
            hg199_n3n, _ = _extract_rxn("hg_transmutation", "Hg199", "(n,3n)")
            hg199_nt, _ = _extract_rxn("hg_transmutation", "Hg199", "(n,t)")
            hg196_n2n, hg196_n2n_sd = _extract_rxn("hg_transmutation", "Hg196", "(n,2n)")
            hg198_ng, hg198_ng_sd = _extract_rxn("hg_transmutation", "Hg198", "(n,gamma)")

            au197_per_n = hg198_n2n + hg196_ng + hg198_nd + hg198_nnp + hg199_n3n + hg199_nt
            au197_per_n_sd = float(np.hypot(hg198_n2n_sd, hg196_ng_sd))
            au197_kg_yr = _reactions_per_source_n_to_kg_per_year(au197_per_n, PRODUCT_MOLAR_MASS_G["Au197"], sn)
            au197_kg_yr_sd = _reactions_per_source_n_to_kg_per_year(au197_per_n_sd, PRODUCT_MOLAR_MASS_G["Au197"], sn)
            au195_g_yr = _reactions_per_source_n_to_kg_per_year(hg196_n2n, 194.96503, sn) * 1000.0
            hg198_t = inventory.get("Hg198_mass_tonnes", 0.0)
            results["transmutation"] = {
                "product": "Au197",
                "primary_reaction": "Hg198(n,2n)Hg197 -> Au197",
                "hg198_n2n_per_source_n": {"mean": hg198_n2n, "std_dev": hg198_n2n_sd},
                "hg198_ngamma_per_source_n": {"mean": hg198_ng, "std_dev": hg198_ng_sd},
                "hg196_ngamma_per_source_n": {"mean": hg196_ng, "std_dev": hg196_ng_sd},
                "hg196_n2n_per_source_n": {"mean": hg196_n2n, "std_dev": hg196_n2n_sd},
                "au197_total_per_source_n": {"mean": au197_per_n, "std_dev": au197_per_n_sd},
                "au197_kg_per_year": {"mean": au197_kg_yr, "std_dev": au197_kg_yr_sd},
                "au197_kg_per_gwth_year": {
                    "mean": au197_kg_yr / (cfg.fusion_power_mw / 1000.0),
                    "std_dev": au197_kg_yr_sd / (cfg.fusion_power_mw / 1000.0),
                },
                "au195_impurity_g_per_year": au195_g_yr,
                "hg198_burn_efficiency_per_year": (au197_kg_yr * 1.0e-3) / hg198_t if hg198_t > 0 else 0.0,
            }

        elif cfg.channel_kind == "ndli":
            nd148_n2n, nd148_n2n_sd = _extract_rxn("nd_transmutation", "Nd148", "(n,2n)")
            nd148_ng, nd148_ng_sd = _extract_rxn("nd_transmutation", "Nd148", "(n,gamma)")
            nd146_ng, nd146_ng_sd = _extract_rxn("nd_transmutation", "Nd146", "(n,gamma)")
            pm147_per_n = nd148_n2n + nd146_ng
            pm147_per_n_sd = float(np.hypot(nd148_n2n_sd, nd146_ng_sd))
            pm147_kg_yr = _reactions_per_source_n_to_kg_per_year(pm147_per_n, PRODUCT_MOLAR_MASS_G["Pm147"], sn)
            pm147_kg_yr_sd = _reactions_per_source_n_to_kg_per_year(pm147_per_n_sd, PRODUCT_MOLAR_MASS_G["Pm147"], sn)
            nd148_t = inventory.get("Nd148_mass_tonnes", 0.0)
            results["transmutation"] = {
                "product": "Pm147",
                "primary_reaction": "Nd148(n,2n)Nd147 -> Pm147",
                "nd148_n2n_per_source_n": {"mean": nd148_n2n, "std_dev": nd148_n2n_sd},
                "nd148_ngamma_per_source_n": {"mean": nd148_ng, "std_dev": nd148_ng_sd},
                "nd146_ngamma_per_source_n": {"mean": nd146_ng, "std_dev": nd146_ng_sd},
                "pm147_total_per_source_n": {"mean": pm147_per_n, "std_dev": pm147_per_n_sd},
                "pm147_kg_per_year": {"mean": pm147_kg_yr, "std_dev": pm147_kg_yr_sd},
                "pm147_kg_per_gwth_year": {
                    "mean": pm147_kg_yr / (cfg.fusion_power_mw / 1000.0),
                    "std_dev": pm147_kg_yr_sd / (cfg.fusion_power_mw / 1000.0),
                },
                "nd148_burn_efficiency_per_year": (pm147_kg_yr * 1.0e-3) / nd148_t if nd148_t > 0 else 0.0,
            }

        elif cfg.channel_kind == "th232":
            th_n2n, th_n2n_sd = _extract_rxn("th_transmutation", "Th232", "(n,2n)")
            th_ng, th_ng_sd = _extract_rxn("th_transmutation", "Th232", "(n,gamma)")
            th_fis, th_fis_sd = _extract_rxn("th_transmutation", "Th232", "fission")
            pa231_kg_yr = _reactions_per_source_n_to_kg_per_year(th_n2n, PRODUCT_MOLAR_MASS_G["Pa231"], sn)
            pa231_kg_yr_sd = _reactions_per_source_n_to_kg_per_year(th_n2n_sd, PRODUCT_MOLAR_MASS_G["Pa231"], sn)
            u233_kg_yr = _reactions_per_source_n_to_kg_per_year(th_ng, PRODUCT_MOLAR_MASS_G["U233"], sn)
            fission_mw = th_fis * 195.0e6 * ev_to_mj * sn
            ch_vol_m3 = inventory.get("channel_volume_m3", 0.0)
            results["transmutation"] = {
                "product": "Pa231",
                "primary_reaction": "Th232(n,2n)Th231 -> Pa231 (precursor to U232 / Ac227 / Pb210)",
                "th232_n2n_per_source_n": {"mean": th_n2n, "std_dev": th_n2n_sd},
                "th232_ngamma_per_source_n": {"mean": th_ng, "std_dev": th_ng_sd},
                "th232_fission_per_source_n": {"mean": th_fis, "std_dev": th_fis_sd},
                "pa231_kg_per_year": {"mean": pa231_kg_yr, "std_dev": pa231_kg_yr_sd},
                "pa231_kg_per_gwth_year": {
                    "mean": pa231_kg_yr / (cfg.fusion_power_mw / 1000.0),
                    "std_dev": pa231_kg_yr_sd / (cfg.fusion_power_mw / 1000.0),
                },
                "u233_coproduct_kg_per_year": u233_kg_yr,
                "fission_power_mw": fission_mw,
                "channel_power_density_mw_per_m3": (
                    heat_mats.get("transmutation_channel", 0.0) / ch_vol_m3 if ch_vol_m3 > 0 else 0.0
                ),
            }

        elif cfg.channel_kind in ("np237_metal", "npo2", "npf4_salt"):
            np_n2n, np_n2n_sd = _extract_rxn("np_transmutation", "Np237", "(n,2n)")
            np_ng, np_ng_sd = _extract_rxn("np_transmutation", "Np237", "(n,gamma)")
            np_fis, np_fis_sd = _extract_rxn("np_transmutation", "Np237", "fission")
            pu236_per_n = np_n2n * NP237_N2N_TO_PU236_EFFECTIVE_BRANCH
            pu236_per_n_sd = np_n2n_sd * NP237_N2N_TO_PU236_EFFECTIVE_BRANCH
            pu236_kg_yr = _reactions_per_source_n_to_kg_per_year(pu236_per_n, PRODUCT_MOLAR_MASS_G["Pu236"], sn)
            pu236_kg_yr_sd = _reactions_per_source_n_to_kg_per_year(pu236_per_n_sd, PRODUCT_MOLAR_MASS_G["Pu236"], sn)
            pu238_kg_yr = _reactions_per_source_n_to_kg_per_year(np_ng, PRODUCT_MOLAR_MASS_G["Pu238"], sn)
            fission_mw = np_fis * 200.0e6 * ev_to_mj * sn
            ch_vol_m3 = inventory.get("channel_volume_m3", 0.0)
            results["transmutation"] = {
                "product": "Pu236",
                "primary_reaction": "Np237(n,2n)Np236m -> Pu236 (52.5% beta-)",
                "np237_n2n_per_source_n": {"mean": np_n2n, "std_dev": np_n2n_sd},
                "np237_ngamma_per_source_n": {"mean": np_ng, "std_dev": np_ng_sd},
                "np237_fission_per_source_n": {"mean": np_fis, "std_dev": np_fis_sd},
                "pu236_kg_per_year": {"mean": pu236_kg_yr, "std_dev": pu236_kg_yr_sd},
                "pu236_kg_per_gwth_year": {
                    "mean": pu236_kg_yr / (cfg.fusion_power_mw / 1000.0),
                    "std_dev": pu236_kg_yr_sd / (cfg.fusion_power_mw / 1000.0),
                },
                "pu238_coproduct_kg_per_year": pu238_kg_yr,
                "fission_power_mw": fission_mw,
                "channel_power_density_mw_per_m3": (
                    heat_mats.get("transmutation_channel", 0.0) / ch_vol_m3 if ch_vol_m3 > 0 else 0.0
                ),
            }

        elif cfg.channel_kind == "pa231":
            pa_n2n, pa_n2n_sd = _extract_rxn("pa_transmutation", "Pa231", "(n,2n)")
            pa_ng, pa_ng_sd = _extract_rxn("pa_transmutation", "Pa231", "(n,gamma)")
            pa_fis, pa_fis_sd = _extract_rxn("pa_transmutation", "Pa231", "fission")
            # 8.4% beta- branch of 230Pa -> 230U -> 210Pb
            pb210_kg_yr = _reactions_per_source_n_to_kg_per_year(pa_n2n * 0.084, PRODUCT_MOLAR_MASS_G["Pb210"], sn)
            u232_kg_yr = _reactions_per_source_n_to_kg_per_year(pa_ng, PRODUCT_MOLAR_MASS_G["U232"], sn)
            fission_mw = pa_fis * 198.0e6 * ev_to_mj * sn
            results["transmutation"] = {
                "product": "Pb210 / U232",
                "primary_reaction": "Pa231(n,2n)Pa230 -> U230 -> Pb210 (8.4%) & Pa231(n,gamma) -> U232",
                "pa231_n2n_per_source_n": {"mean": pa_n2n, "std_dev": pa_n2n_sd},
                "pa231_ngamma_per_source_n": {"mean": pa_ng, "std_dev": pa_ng_sd},
                "pa231_fission_per_source_n": {"mean": pa_fis, "std_dev": pa_fis_sd},
                "pb210_kg_per_year": {"mean": pb210_kg_yr, "std_dev": pb210_kg_yr * (pa_n2n_sd / max(pa_n2n, 1e-12))},
                "u232_kg_per_year": u232_kg_yr,
                "fission_power_mw": fission_mw,
            }

        elif cfg.channel_kind == "u238":
            u_n2n, u_n2n_sd = _extract_rxn("u_transmutation", "U238", "(n,2n)")
            u_ng, u_ng_sd = _extract_rxn("u_transmutation", "U238", "(n,gamma)")
            u_fis, u_fis_sd = _extract_rxn("u_transmutation", "U238", "fission")
            np237_kg_yr = _reactions_per_source_n_to_kg_per_year(u_n2n, PRODUCT_MOLAR_MASS_G["Np237"], sn)
            pu239_kg_yr = _reactions_per_source_n_to_kg_per_year(u_ng, PRODUCT_MOLAR_MASS_G["Pu239"], sn)
            fission_mw = u_fis * 200.0e6 * ev_to_mj * sn
            results["transmutation"] = {
                "product": "Np237",
                "primary_reaction": "U238(n,2n)U237 -> Np237 (with Pu239 capture co-product)",
                "u238_n2n_per_source_n": {"mean": u_n2n, "std_dev": u_n2n_sd},
                "u238_ngamma_per_source_n": {"mean": u_ng, "std_dev": u_ng_sd},
                "u238_fission_per_source_n": {"mean": u_fis, "std_dev": u_fis_sd},
                "np237_kg_per_year": {"mean": np237_kg_yr, "std_dev": np237_kg_yr * (u_n2n_sd / max(u_n2n, 1e-12))},
                "pu239_coproduct_kg_per_year": pu239_kg_yr,
                "fission_power_mw": fission_mw,
            }

    (run_dir / "summary.json").write_text(json.dumps(results, indent=2))
    return results


def run_keff_simulation(
    cfg: TokamakTransmutationConfig,
    run_dir: Path,
    workspace_root: Path,
    batches: int = 60,
    inactive: int = 15,
    particles: int = 5_000,
    threads: int | None = None,
    reuse_dagmc: Path | None = None,
) -> Dict[str, Any]:
    """Run an OpenMC k-eigenvalue criticality calculation on an actinide blanket (arXiv:2608.12963)."""
    openmc.reset_auto_ids()
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    xs_path = resolve_cross_sections_path(cfg.nuclear_data_library, workspace_root)
    os.environ["OPENMC_CROSS_SECTIONS"] = str(xs_path)
    openmc.config["cross_sections"] = str(xs_path)

    geom_info = _load_or_build_geometry(cfg, run_dir, export_step=False, reuse_dagmc=reuse_dagmc)
    materials, _ = build_materials(cfg)
    materials.cross_sections = str(xs_path)
    geometry = _build_bounded_dagmc_geometry(geom_info.dagmc_h5m_path, cfg)

    # Start fission source uniformly over the bounding box of the 90-deg sector (fission sites only)
    r_max = cfg.major_radius_cm + cfg.minor_radius_cm + cfg.plasma_gap_cm + cfg.channel_thickness_cm + 50.0
    z_max = cfg.elongation * cfg.minor_radius_cm + cfg.plasma_gap_cm + cfg.channel_thickness_cm + 50.0
    box = openmc.stats.Box([0.0, 0.0, -z_max], [r_max, r_max, z_max])

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles
    settings.source = openmc.IndependentSource(space=box, constraints={"fissionable": True})
    settings.source_rejection_fraction = 1.0e-4
    settings.temperature = {
        "method": "interpolation",
        "default": cfg.temperature_k,
        "tolerance": 700.0,
    }

    model = openmc.Model(geometry=geometry, materials=materials, settings=settings)
    sp_path = model.run(cwd=str(run_dir), threads=threads)

    with openmc.StatePoint(str(sp_path)) as sp:
        k_val = sp.keff
        k_mean = float(k_val.nominal_value)
        k_sd = float(k_val.std_dev)

    res = {
        "channel_kind": cfg.channel_kind,
        "thickness_mm": cfg.channel_thickness_cm * 10.0,
        "nuclear_data_library": cfg.nuclear_data_library,
        "keff_mean": k_mean,
        "keff_std_dev": k_sd,
        "is_subcritical": bool(k_mean < 1.0),
        "subcriticality_margin_pcm": (1.0 - k_mean) * 1.0e5,
        "statepoint": str(sp_path),
    }
    (run_dir / "keff_summary.json").write_text(json.dumps(res, indent=2))
    return res
