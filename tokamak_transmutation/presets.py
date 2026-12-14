"""Published tokamak blanket presets and SOTA extensions for Marathon Fusion (2025-2026)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict


@dataclass(frozen=True)
class TokamakTransmutationConfig:
    """Geometry, material, source, and transport settings for a 90-deg tokamak sector.

    All length units are in centimeters (cm) to match OpenMC and Paramak conventions.
    """

    name: str
    paper_ref: str
    description: str

    # Plasma & magnetic geometry (Table 1 of arXiv:2507.13461; App. A of arXiv:2605.20260)
    major_radius_cm: float = 420.0
    minor_radius_cm: float = 120.0
    elongation: float = 1.6
    triangularity: float = 0.25
    shafranov_shift_cm: float = 45.0
    plasma_gap_cm: float = 15.0  # SOL gap between LCFS and tungsten first wall
    sector_angle_deg: float = 90.0

    # Radial build thicknesses (cm), plasma-facing outward
    first_wall_w_cm: float = 0.5
    inner_structure_v_cm: float = 1.0
    channel_thickness_cm: float = 21.0
    outer_structure_v_cm: float = 3.0
    # Total (channel + outer_blanket) thickness is held fixed as channel varies:
    # 2507.13461 Section 4.1:
    #   channel 0.5..35.0 cm -> inboard FLiBe 75.0..40.5 cm (sum = 75.5 cm)
    #                        -> outboard FLiBe 100.0..65.5 cm (sum = 100.5 cm)
    total_inboard_channel_plus_flibe_cm: float = 75.5
    total_outboard_channel_plus_flibe_cm: float = 100.5
    blanket_tank_eurofer_cm: float = 3.0

    # When True (2608.12963 Fig. 7), place channel directly behind 5 mm W first wall,
    # followed by a single 10 mm V-4Cr-4Ti layer and FLiBe (no second 30 mm V layer).
    channel_before_inner_structure: bool = False

    # Realistic 3D engineering penetrations (beyond Marathon's idealized 100% shell)
    realistic_ports: bool = False
    divertor_z_cut_cm: float = 185.0  # |z| > 185 cm replaced by W/CuCrZr/Eurofer divertor cassette
    equatorial_port_half_height_cm: float = 55.0  # 1.1 m tall outboard port duct
    equatorial_port_toroidal_deg: float = 16.0  # 16 deg wide per 90 deg sector (~18% outboard belt)

    # Feedstock channel material specification
    # Supported: "lihg", "ndli", "th232", "np237_metal", "npo2", "npf4_salt",
    #            "pa231", "u238", "none"
    channel_kind: str = "lihg"
    feedstock_at_pct: float = 85.0  # at% Hg (in LiHg) or Nd (in NdLi); ignored for actinides/none
    feedstock_enrichment_at_pct: float = 90.0  # 198Hg in Hg, or 148Nd in Nd
    li6_enrichment_at_pct: float = 90.0  # 6Li enrichment in channel Li and FLiBe
    temperature_k: float = 900.0

    # Fusion power & source configuration
    fusion_power_mw: float = 1500.0
    source_kind: str = "ring"  # "ring" (FusionRingSource) or "tokamak" (2D poloidal)
    # Spin-polarized D-T neutron angular distribution relative to local toroidal B:
    # - "isotropic": unpolarized, uniform in solid angle
    # - "parallel": P_D*P_T = +1 -> p(mu) = 3/4*(1 - mu^2) (sin^2 theta, shoots poloidally)
    # - "longitudinal": m=0 state -> p(mu) = 3/2*mu^2 (cos^2 theta, focuses toroidally away from divertor)
    spin_polarization: str = "isotropic"
    ion_temperature_ev: float = 20_000.0  # 20 keV D-T plasma

    # Monte Carlo transport & tallies
    batches: int = 20
    particles_per_batch: int = 25_000
    # Supported: "jendl5", "endfb80", "fendl32", "fendl32_jendl5"
    nuclear_data_library: str = "jendl5"
    photon_transport: bool = False
    enable_damage_tallies: bool = True
    enable_mesh_tally: bool = False
    mesh_nr: int = 48
    mesh_nz: int = 64

    @property
    def inboard_flibe_cm(self) -> float:
        val = self.total_inboard_channel_plus_flibe_cm - self.channel_thickness_cm
        if val <= 0.0:
            raise ValueError(
                f"channel_thickness_cm={self.channel_thickness_cm} exceeds inboard budget "
                f"{self.total_inboard_channel_plus_flibe_cm}"
            )
        return val

    @property
    def outboard_flibe_cm(self) -> float:
        val = self.total_outboard_channel_plus_flibe_cm - self.channel_thickness_cm
        if val <= 0.0:
            raise ValueError(
                f"channel_thickness_cm={self.channel_thickness_cm} exceeds outboard budget "
                f"{self.total_outboard_channel_plus_flibe_cm}"
            )
        return val

    @property
    def dt_neutron_rate_per_s(self) -> float:
        """Full-tokamak (360-deg) 14.1 MeV D-T neutron emission rate [n/s].

        Uses Q_DT = 17.586 MeV/fusion (matching Section 3.2 and Section 4.1 of arXiv:2507.13461).
        """
        ev_j = 1.602176634e-19
        e_fusion_j = 17.586e6 * ev_j
        return (self.fusion_power_mw * 1.0e6) / e_fusion_j

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["inboard_flibe_cm"] = self.inboard_flibe_cm
        d["outboard_flibe_cm"] = self.outboard_flibe_cm
        d["dt_neutron_rate_per_s"] = self.dt_neutron_rate_per_s
        return d


PRESETS: Dict[str, TokamakTransmutationConfig] = {
    "chrysopoeia_ref": TokamakTransmutationConfig(
        name="chrysopoeia_ref",
        paper_ref="arXiv:2507.13461 (Rutkowski, Harter, Parisi 2025)",
        description=(
            "Reference 1500 MWth ARC-class tokamak with 210 mm 85 at% Hg / 15 at% Li "
            "multiplier channel (90% 198Hg, 90% 6Li) and FLiBe outer blanket. "
            "Paper benchmark: TBR = 1.19 (0.694 LiHg + 0.490 FLiBe), 2953 kg/yr 197Au, 622 t 198Hg."
        ),
        channel_kind="lihg",
        channel_thickness_cm=21.0,
        feedstock_at_pct=85.0,
        feedstock_enrichment_at_pct=90.0,
        li6_enrichment_at_pct=90.0,
        nuclear_data_library="jendl5",
    ),
    "chrysopoeia_pure_hg_thin": TokamakTransmutationConfig(
        name="chrysopoeia_pure_hg_thin",
        paper_ref="arXiv:2507.13461 (Fig. 6 high-burn-efficiency case)",
        description=(
            "Thin 60 mm 100 at% Hg multiplier channel (90% 198Hg) for higher burn efficiency "
            "and lower initial 198Hg inventory without Li-Hg alloying."
        ),
        channel_kind="lihg",
        channel_thickness_cm=6.0,
        feedstock_at_pct=100.0,
        feedstock_enrichment_at_pct=90.0,
        li6_enrichment_at_pct=90.0,
        nuclear_data_library="jendl5",
    ),
    "chrysopoeia_realistic_ports": TokamakTransmutationConfig(
        name="chrysopoeia_realistic_ports",
        paper_ref="SOTA extension of arXiv:2507.13461 (3D divertor + equatorial port + photon + mesh)",
        description=(
            "210 mm LiHg chrysopoeia tokamak with upper/lower W-CuCrZr-Eurofer divertor cassettes, "
            "outboard equatorial diagnostic/RF port duct, coupled n-gamma transport, DPA/He-appm "
            "structural damage tallies, and 2D (R,Z) cylindrical mesh maps."
        ),
        channel_kind="lihg",
        channel_thickness_cm=21.0,
        feedstock_at_pct=85.0,
        feedstock_enrichment_at_pct=90.0,
        li6_enrichment_at_pct=90.0,
        realistic_ports=True,
        photon_transport=True,
        enable_damage_tallies=True,
        enable_mesh_tally=True,
        nuclear_data_library="jendl5",
    ),
    "chrysopoeia_spin_parallel": TokamakTransmutationConfig(
        name="chrysopoeia_spin_parallel",
        paper_ref="SOTA extension coupling arXiv:2507.13461 + arXiv:2512.09242 / 2610.11080",
        description=(
            "Realistic-ports chrysopoeia tokamak driven by parallel spin-polarized D-T neutrons "
            "(p(mu) = 3/4*(1-mu^2), sin^2 theta relative to toroidal B, peaked poloidally)."
        ),
        channel_kind="lihg",
        channel_thickness_cm=21.0,
        feedstock_at_pct=85.0,
        feedstock_enrichment_at_pct=90.0,
        li6_enrichment_at_pct=90.0,
        realistic_ports=True,
        spin_polarization="parallel",
        photon_transport=False,
        enable_damage_tallies=True,
        enable_mesh_tally=True,
        nuclear_data_library="jendl5",
    ),
    "chrysopoeia_spin_longitudinal": TokamakTransmutationConfig(
        name="chrysopoeia_spin_longitudinal",
        paper_ref="SOTA extension coupling arXiv:2507.13461 + arXiv:2512.09242 / 2610.11080",
        description=(
            "Realistic-ports chrysopoeia tokamak driven by longitudinal (m=0) spin-polarized D-T "
            "neutrons (p(mu) = 3/2*mu^2, cos^2 theta along toroidal B, steering away from divertor)."
        ),
        channel_kind="lihg",
        channel_thickness_cm=21.0,
        feedstock_at_pct=85.0,
        feedstock_enrichment_at_pct=90.0,
        li6_enrichment_at_pct=90.0,
        realistic_ports=True,
        spin_polarization="longitudinal",
        photon_transport=False,
        enable_damage_tallies=True,
        enable_mesh_tally=True,
        nuclear_data_library="jendl5",
    ),
    "flibe_basecase": TokamakTransmutationConfig(
        name="flibe_basecase",
        paper_ref="arXiv:2608.12963 (Sec. III pure-FLiBe reference)",
        description=(
            "Pure 90 at% 6Li FLiBe breeding blanket (no transmutation channel). "
            "Paper benchmark: TBR = 1.22."
        ),
        channel_kind="none",
        channel_thickness_cm=0.0,
        outer_structure_v_cm=0.0,
        feedstock_at_pct=0.0,
        nuclear_data_library="endfb80",
    ),
    "pm147_beta_battery": TokamakTransmutationConfig(
        name="pm147_beta_battery",
        paper_ref="arXiv:2605.20260 (Parisi, May 2026)",
        description=(
            "ARC-class 90-deg tokamak with 100 mm enriched 148Nd (90 at%) channel and FLiBe "
            "outer blanket producing 147Pm via 148Nd(n,2n)147Nd -> 147Pm (ENDF/B-VIII.0)."
        ),
        channel_kind="ndli",
        channel_thickness_cm=10.0,
        feedstock_at_pct=100.0,
        feedstock_enrichment_at_pct=90.0,
        li6_enrichment_at_pct=90.0,
        nuclear_data_library="endfb80",
    ),
    "alpha_battery_th232": TokamakTransmutationConfig(
        name="alpha_battery_th232",
        paper_ref="arXiv:2608.12963 (Parisi, Aug 2026, Fig. 7)",
        description=(
            "ARC-class FLiBe tokamak with 5 mm 232Th metal channel directly behind 5 mm W first "
            "wall (ahead of 10 mm V-4Cr-4Ti), driving 232Th(n,2n)231Th -> 231Pa."
        ),
        channel_kind="th232",
        channel_thickness_cm=0.5,
        outer_structure_v_cm=0.0,
        channel_before_inner_structure=True,
        feedstock_at_pct=100.0,
        feedstock_enrichment_at_pct=100.0,
        li6_enrichment_at_pct=90.0,
        nuclear_data_library="endfb80",
    ),
    "alpha_battery_np237": TokamakTransmutationConfig(
        name="alpha_battery_np237",
        paper_ref="arXiv:2608.12963 (Parisi, Aug 2026, Fig. 7 & 9)",
        description=(
            "ARC-class FLiBe tokamak with 5 mm 237Np metal channel directly behind 5 mm W first "
            "wall, driving 237Np(n,2n)236mNp -> 236Pu and 237Np(n,gamma) -> 238Pu. Critical at ~26.5 mm."
        ),
        channel_kind="np237_metal",
        channel_thickness_cm=0.5,
        outer_structure_v_cm=0.0,
        channel_before_inner_structure=True,
        feedstock_at_pct=100.0,
        feedstock_enrichment_at_pct=100.0,
        li6_enrichment_at_pct=90.0,
        nuclear_data_library="endfb80",
    ),
    "alpha_battery_npo2": TokamakTransmutationConfig(
        name="alpha_battery_npo2",
        paper_ref="arXiv:2608.12963 (Parisi, Aug 2026, Table I & App. H)",
        description=(
            "ARC-class FLiBe tokamak with 5 mm NpO2 oxide channel directly behind 5 mm W first "
            "wall. Stays subcritical beyond 50 mm (keff < 0.9) and breeds self-protecting 236Pu/238Pu."
        ),
        channel_kind="npo2",
        channel_thickness_cm=0.5,
        outer_structure_v_cm=0.0,
        channel_before_inner_structure=True,
        feedstock_at_pct=100.0,
        feedstock_enrichment_at_pct=100.0,
        li6_enrichment_at_pct=90.0,
        nuclear_data_library="endfb80",
    ),
    "alpha_battery_pa231": TokamakTransmutationConfig(
        name="alpha_battery_pa231",
        paper_ref="arXiv:2608.12963 (Parisi, Aug 2026, Table I & App. D)",
        description=(
            "ARC-class FLiBe tokamak with 20 mm 231Pa channel behind 5 mm W first wall, driving "
            "231Pa(n,2n)230Pa -> 230U -> 210Pb and 231Pa(n,gamma) -> 232U."
        ),
        channel_kind="pa231",
        channel_thickness_cm=2.0,
        outer_structure_v_cm=0.0,
        channel_before_inner_structure=True,
        feedstock_at_pct=100.0,
        feedstock_enrichment_at_pct=100.0,
        li6_enrichment_at_pct=90.0,
        nuclear_data_library="endfb80",
    ),
    "alpha_battery_u238": TokamakTransmutationConfig(
        name="alpha_battery_u238",
        paper_ref="arXiv:2608.12963 (Parisi, Aug 2026, App. G & H)",
        description=(
            "ARC-class FLiBe tokamak with 5 mm depleted 238U metal channel behind 5 mm W first "
            "wall, breeding 237Np via (n,2n) and co-producing 239Pu via (n,gamma)."
        ),
        channel_kind="u238",
        channel_thickness_cm=0.5,
        outer_structure_v_cm=0.0,
        channel_before_inner_structure=True,
        feedstock_at_pct=100.0,
        feedstock_enrichment_at_pct=100.0,
        li6_enrichment_at_pct=90.0,
        nuclear_data_library="endfb80",
    ),
}
