"""Material definitions for Marathon Fusion's 2025-2026 tokamak blanket and SOTA models."""

from __future__ import annotations

from typing import Dict, Tuple

import openmc

from .presets import TokamakTransmutationConfig

# Natural isotopic abundances (atomic fractions, IUPAC / Table 4 of arXiv:2507.13461)
HG_NATURAL_AT: Dict[str, float] = {
    "Hg196": 0.0015,
    "Hg198": 0.0997,
    "Hg199": 0.1687,
    "Hg200": 0.2310,
    "Hg201": 0.1318,
    "Hg202": 0.2986,
    "Hg204": 0.0687,
}

ND_NATURAL_AT: Dict[str, float] = {
    "Nd142": 0.27152,
    "Nd143": 0.12174,
    "Nd144": 0.23798,
    "Nd145": 0.08293,
    "Nd146": 0.17189,
    "Nd148": 0.05756,
    "Nd150": 0.05638,
}

NUCLIDE_ATOMIC_MASS: Dict[str, float] = {
    "Li6": 6.01512,
    "Li7": 7.01600,
    "Hg196": 195.9658,
    "Hg198": 197.9668,
    "Hg199": 198.9683,
    "Hg200": 199.9683,
    "Hg201": 200.9703,
    "Hg202": 201.9706,
    "Hg204": 203.9735,
    "Nd142": 141.9077,
    "Nd143": 142.9098,
    "Nd144": 143.9101,
    "Nd145": 144.9126,
    "Nd146": 145.9131,
    "Nd148": 147.9169,
    "Nd150": 149.9209,
    "Th230": 230.0331,
    "Th232": 232.0381,
    "Pa231": 231.0359,
    "U238": 238.0508,
    "Np237": 237.0482,
    "O16": 15.9949,
}

# Standard NRT threshold displacement energies E_d [eV] for structural materials
STRUCTURAL_DISPLACEMENT_ENERGY_EV: Dict[str, float] = {
    "first_wall_w": 90.0,
    "structure_v4cr4ti": 40.0,
    "blanket_tank_eurofer97": 40.0,
    "divertor_cassette": 60.0,
}


def enriched_isotopic_fractions(
    natural_at: Dict[str, float],
    target_nuclide: str,
    target_enrichment_frac: float,
) -> Dict[str, float]:
    """Build enriched nuclide atomic fractions matching Section 4.1 of arXiv:2507.13461.

    The target isotope is set to `target_enrichment_frac`, and the remaining
    `1 - target_enrichment_frac` is distributed proportionally across all other
    natural isotopes.
    """
    if not (0.0 <= target_enrichment_frac <= 1.0):
        raise ValueError(f"target_enrichment_frac must be in [0, 1], got {target_enrichment_frac}")
    others = {k: v for k, v in natural_at.items() if k != target_nuclide}
    other_sum = sum(others.values())
    rem = 1.0 - target_enrichment_frac
    out = {target_nuclide: target_enrichment_frac}
    for nuc, frac in others.items():
        if rem > 0.0:
            out[nuc] = rem * (frac / other_sum)
    return out


def ideal_binary_mixture_density(
    x_a: float,
    molar_mass_a: float,
    rho_a_g_cm3: float,
    molar_mass_b: float,
    rho_b_g_cm3: float,
) -> float:
    """Density [g/cm^3] of a binary atomic mixture neglecting excess mixing volume."""
    x_b = 1.0 - x_a
    v_mol_a = molar_mass_a / rho_a_g_cm3
    v_mol_b = molar_mass_b / rho_b_g_cm3
    v_mix = x_a * v_mol_a + x_b * v_mol_b
    m_mix = x_a * molar_mass_a + x_b * molar_mass_b
    return m_mix / v_mix


def liquid_hg_density_g_cm3(temp_k: float) -> float:
    """Liquid mercury density correlation [g/cm^3] (~12.06 g/cm^3 at 900 K)."""
    return max(9.0, 13.595 - 0.00245 * (temp_k - 273.15))


def liquid_li_density_g_cm3(temp_k: float) -> float:
    """Liquid lithium density correlation [g/cm^3] (~0.472 g/cm^3 at 900 K)."""
    return max(0.35, 0.515 - 1.01e-4 * (temp_k - 473.15))


def _build_divertor_cassette(temp_k: float) -> openmc.Material:
    """Homogenized W-armored CuCrZr / Eurofer97 / H2O divertor cassette (~9.25 g/cm^3)."""
    # Volume fractions: 20% W (19.25), 20% CuCrZr (8.90), 45% Eurofer97 (7.75), 15% H2O (0.90)
    # Mass fractions: W=0.416, Cu=0.192, Fe=0.336, Cr=0.034, H2O=0.015, minor=0.007
    div = openmc.Material(name="divertor_cassette")
    div.add_element("W", 41.9, percent_type="wo")
    div.add_element("Cu", 19.2, percent_type="wo")
    div.add_element("Fe", 33.7, percent_type="wo")
    div.add_element("Cr", 3.5, percent_type="wo")
    div.add_element("H", 0.19, percent_type="wo")
    div.add_element("O", 1.51, percent_type="wo")
    div.set_density("g/cm3", 9.25)
    div.temperature = temp_k
    return div


def build_materials(
    cfg: TokamakTransmutationConfig,
) -> Tuple[openmc.Materials, Dict[str, openmc.Material]]:
    """Construct all OpenMC materials keyed by DAGMC material tag name."""
    t_k = cfg.temperature_k
    li6_frac = cfg.li6_enrichment_at_pct / 100.0
    li7_frac = 1.0 - li6_frac

    # 1. Tungsten first wall (5 mm)
    tungsten = openmc.Material(name="first_wall_w")
    tungsten.add_element("W", 1.0, percent_type="ao")
    tungsten.set_density("g/cm3", 19.25)
    tungsten.temperature = t_k

    # 2. V-4Cr-4Ti structural alloy (inner 10 mm and outer 30 mm structural layers)
    v4cr4ti = openmc.Material(name="structure_v4cr4ti")
    v4cr4ti.add_element("V", 92.0, percent_type="wo")
    v4cr4ti.add_element("Cr", 4.0, percent_type="wo")
    v4cr4ti.add_element("Ti", 4.0, percent_type="wo")
    v4cr4ti.set_density("g/cm3", 6.05)
    v4cr4ti.temperature = t_k

    # 3. Enriched FLiBe (Li2BeF4, 90 at% 6Li) outer breeding blanket
    flibe = openmc.Material(name="flibe_blanket")
    flibe.add_nuclide("Li6", 2.0 * li6_frac, percent_type="ao")
    flibe.add_nuclide("Li7", 2.0 * li7_frac, percent_type="ao")
    flibe.add_element("Be", 1.0, percent_type="ao")
    flibe.add_element("F", 4.0, percent_type="ao")
    flibe.set_density("g/cm3", 1.94)
    flibe.temperature = t_k

    # 4. EUROFER97 RAFM steel outer blanket tank (30 mm)
    eurofer = openmc.Material(name="blanket_tank_eurofer97")
    eurofer.add_element("Fe", 89.07, percent_type="wo")
    eurofer.add_element("Cr", 9.00, percent_type="wo")
    eurofer.add_element("W", 1.10, percent_type="wo")
    eurofer.add_element("Mn", 0.40, percent_type="wo")
    eurofer.add_element("V", 0.20, percent_type="wo")
    eurofer.add_element("Ta", 0.12, percent_type="wo")
    eurofer.add_element("C", 0.11, percent_type="wo")
    eurofer.set_density("g/cm3", 7.75)
    eurofer.temperature = t_k

    mat_map: Dict[str, openmc.Material] = {
        "first_wall_w": tungsten,
        "structure_v4cr4ti": v4cr4ti,
        "flibe_blanket": flibe,
        "blanket_tank_eurofer97": eurofer,
    }

    if cfg.realistic_ports:
        mat_map["divertor_cassette"] = _build_divertor_cassette(t_k)

    # 5. Specialized transmutation / multiplier channel material
    if cfg.channel_kind == "lihg":
        channel = openmc.Material(name="transmutation_channel")
        x_hg = cfg.feedstock_at_pct / 100.0
        x_li = 1.0 - x_hg
        hg_iso = enriched_isotopic_fractions(
            HG_NATURAL_AT, "Hg198", cfg.feedstock_enrichment_at_pct / 100.0
        )
        m_hg = sum(f * NUCLIDE_ATOMIC_MASS[n] for n, f in hg_iso.items())
        m_li = li6_frac * NUCLIDE_ATOMIC_MASS["Li6"] + li7_frac * NUCLIDE_ATOMIC_MASS["Li7"]

        for nuc, frac in hg_iso.items():
            if x_hg * frac > 0.0:
                channel.add_nuclide(nuc, x_hg * frac, percent_type="ao")
        if x_li > 0.0:
            if li6_frac > 0.0:
                channel.add_nuclide("Li6", x_li * li6_frac, percent_type="ao")
            if li7_frac > 0.0:
                channel.add_nuclide("Li7", x_li * li7_frac, percent_type="ao")

        rho_mix = ideal_binary_mixture_density(
            x_a=x_hg,
            molar_mass_a=m_hg,
            rho_a_g_cm3=liquid_hg_density_g_cm3(t_k),
            molar_mass_b=m_li,
            rho_b_g_cm3=liquid_li_density_g_cm3(t_k),
        )
        channel.set_density("g/cm3", rho_mix)
        channel.temperature = t_k
        channel.depletable = True
        mat_map["transmutation_channel"] = channel

    elif cfg.channel_kind == "ndli":
        channel = openmc.Material(name="transmutation_channel")
        x_nd = cfg.feedstock_at_pct / 100.0
        x_li = 1.0 - x_nd
        nd_iso = enriched_isotopic_fractions(
            ND_NATURAL_AT, "Nd148", cfg.feedstock_enrichment_at_pct / 100.0
        )
        m_nd = sum(f * NUCLIDE_ATOMIC_MASS[n] for n, f in nd_iso.items())
        m_li = li6_frac * NUCLIDE_ATOMIC_MASS["Li6"] + li7_frac * NUCLIDE_ATOMIC_MASS["Li7"]

        for nuc, frac in nd_iso.items():
            if x_nd * frac > 0.0:
                channel.add_nuclide(nuc, x_nd * frac, percent_type="ao")
        if x_li > 0.0:
            if li6_frac > 0.0:
                channel.add_nuclide("Li6", x_li * li6_frac, percent_type="ao")
            if li7_frac > 0.0:
                channel.add_nuclide("Li7", x_li * li7_frac, percent_type="ao")

        rho_mix = ideal_binary_mixture_density(
            x_a=x_nd,
            molar_mass_a=m_nd,
            rho_a_g_cm3=7.01,
            molar_mass_b=m_li,
            rho_b_g_cm3=liquid_li_density_g_cm3(t_k),
        )
        channel.set_density("g/cm3", rho_mix)
        channel.temperature = t_k
        channel.depletable = True
        mat_map["transmutation_channel"] = channel

    elif cfg.channel_kind == "th232":
        channel = openmc.Material(name="transmutation_channel")
        channel.add_nuclide("Th232", 1.0, percent_type="ao")
        channel.set_density("g/cm3", 11.72)
        channel.temperature = t_k
        channel.depletable = True
        mat_map["transmutation_channel"] = channel

    elif cfg.channel_kind == "np237_metal":
        channel = openmc.Material(name="transmutation_channel")
        channel.add_nuclide("Np237", 1.0, percent_type="ao")
        channel.set_density("g/cm3", 20.45)
        channel.temperature = t_k
        channel.depletable = True
        mat_map["transmutation_channel"] = channel

    elif cfg.channel_kind == "npo2":
        channel = openmc.Material(name="transmutation_channel")
        channel.add_nuclide("Np237", 1.0, percent_type="ao")
        channel.add_nuclide("O16", 2.0, percent_type="ao")
        channel.set_density("g/cm3", 11.11)
        channel.temperature = t_k
        channel.depletable = True
        mat_map["transmutation_channel"] = channel

    elif cfg.channel_kind == "npf4_salt":
        # 15 mol% NpF4 dissolved in 85 mol% FLiBe carrier salt (~2.95 g/cm^3 at 900 K)
        channel = openmc.Material(name="transmutation_channel")
        channel.add_nuclide("Np237", 0.15, percent_type="ao")
        channel.add_nuclide("Li6", 0.85 * 2.0 * li6_frac, percent_type="ao")
        channel.add_nuclide("Li7", 0.85 * 2.0 * li7_frac, percent_type="ao")
        channel.add_element("Be", 0.85, percent_type="ao")
        channel.add_element("F", 0.15 * 4.0 + 0.85 * 4.0, percent_type="ao")
        channel.set_density("g/cm3", 2.95)
        channel.temperature = t_k
        channel.depletable = True
        mat_map["transmutation_channel"] = channel

    elif cfg.channel_kind == "pa231":
        channel = openmc.Material(name="transmutation_channel")
        channel.add_nuclide("Pa231", 1.0, percent_type="ao")
        channel.set_density("g/cm3", 15.37)
        channel.temperature = t_k
        channel.depletable = True
        mat_map["transmutation_channel"] = channel

    elif cfg.channel_kind == "u238":
        channel = openmc.Material(name="transmutation_channel")
        channel.add_nuclide("U238", 1.0, percent_type="ao")
        channel.set_density("g/cm3", 19.05)
        channel.temperature = t_k
        channel.depletable = True
        mat_map["transmutation_channel"] = channel

    elif cfg.channel_kind == "none":
        pass
    else:
        raise ValueError(f"Unknown channel_kind: {cfg.channel_kind}")

    materials = openmc.Materials(list(mat_map.values()))
    return materials, mat_map
