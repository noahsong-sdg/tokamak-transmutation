"""Unit tests for presets, enrichment, spin-polarized PDFs, isomer chain patching, and dose spectra."""

from __future__ import annotations

import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from tokamak_transmutation.depletion import (
    _cooldown_years_for_gold_exemption,
    patch_chain_for_actinide_isomers,
)
from tokamak_transmutation.dose import BATTERY_SOURCES
from tokamak_transmutation.materials import (
    HG_NATURAL_AT,
    ND_NATURAL_AT,
    NUCLIDE_ATOMIC_MASS,
    enriched_isotopic_fractions,
    ideal_binary_mixture_density,
    liquid_hg_density_g_cm3,
    liquid_li_density_g_cm3,
)
from tokamak_transmutation.presets import PRESETS
from tokamak_transmutation.source import spin_polarized_mu_distribution


class TestPresetsAndPhysics(unittest.TestCase):
    def test_chrysopoeia_ref_radial_budget(self) -> None:
        cfg = PRESETS["chrysopoeia_ref"]
        self.assertAlmostEqual(cfg.inboard_flibe_cm, 54.5, places=6)
        self.assertAlmostEqual(cfg.outboard_flibe_cm, 79.5, places=6)
        self.assertTrue(math.isclose(cfg.dt_neutron_rate_per_s, 5.3237e20, rel_tol=1e-3))

    def test_enriched_isotopic_fractions_sum_to_one(self) -> None:
        hg = enriched_isotopic_fractions(HG_NATURAL_AT, "Hg198", 0.90)
        self.assertAlmostEqual(hg["Hg198"], 0.90, places=12)
        self.assertAlmostEqual(sum(hg.values()), 1.0, places=12)
        ratio_expected = HG_NATURAL_AT["Hg202"] / HG_NATURAL_AT["Hg200"]
        self.assertAlmostEqual(hg["Hg202"] / hg["Hg200"], ratio_expected, places=12)

        nd = enriched_isotopic_fractions(ND_NATURAL_AT, "Nd148", 0.90)
        self.assertAlmostEqual(nd["Nd148"], 0.90, places=12)
        self.assertAlmostEqual(sum(nd.values()), 1.0, places=12)

    def test_lihg_mixture_density_bounds(self) -> None:
        rho_hg = liquid_hg_density_g_cm3(900.0)
        rho_li = liquid_li_density_g_cm3(900.0)
        self.assertTrue(11.5 < rho_hg < 12.5)
        self.assertTrue(0.45 < rho_li < 0.50)

        rho_mix = ideal_binary_mixture_density(
            0.85,
            NUCLIDE_ATOMIC_MASS["Hg198"],
            rho_hg,
            NUCLIDE_ATOMIC_MASS["Li6"],
            rho_li,
        )
        self.assertTrue(10.0 < rho_mix < 11.2)

    def test_all_presets_valid_flibe_budgets(self) -> None:
        for name, cfg in PRESETS.items():
            self.assertGreater(cfg.inboard_flibe_cm, 0.0, name)
            self.assertGreater(cfg.outboard_flibe_cm, 0.0, name)

    def test_spin_polarized_mu_pdfs_normalized(self) -> None:
        for mode in ("parallel", "longitudinal"):
            dist = spin_polarized_mu_distribution(mode, n_grid=201)
            integral = float(np.trapezoid(dist.p, dist.x))
            self.assertAlmostEqual(integral, 1.0, places=3)
            if mode == "parallel":
                # sin^2(theta) peaks at mu=0 and vanishes at mu=+-1
                self.assertAlmostEqual(float(dist.p[0]), 0.0, places=6)
                self.assertAlmostEqual(float(dist.p[100]), 0.75, places=6)
            else:
                # cos^2(theta) vanishes at mu=0 and peaks at mu=+-1
                self.assertAlmostEqual(float(dist.p[0]), 1.5, places=6)
                self.assertAlmostEqual(float(dist.p[100]), 0.0, places=6)

    def test_patch_chain_for_actinide_isomers(self) -> None:
        minimal_chain = (
            '<?xml version="1.0"?>'
            '<depletion_chain>'
            '<nuclide name="Np237" half_life="6.76e13" reactions="2">'
            '<reaction type="(n,2n)" target="Np236" Q="-6.6e6"/>'
            '<reaction type="(n,gamma)" target="Np238" Q="5.5e6"/>'
            '</nuclide>'
            '</depletion_chain>'
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "chain.xml"
            src.write_text(minimal_chain)
            patched = patch_chain_for_actinide_isomers(src, Path(tmp), np237_n2n_isomer_frac=0.74)
            root = ET.parse(patched).getroot()
            np237 = root.find("nuclide[@name='Np237']")
            assert np237 is not None
            n2n = {r.attrib["target"]: float(r.attrib["branching"]) for r in np237.findall("reaction") if r.attrib["type"] == "(n,2n)"}
            self.assertAlmostEqual(n2n["Np236_m1"], 0.74, places=4)
            self.assertAlmostEqual(n2n["Np236"], 0.26, places=4)
            self.assertEqual(np237.attrib["reactions"], "3")

    def test_gold_cooldown_exemption_times_monotonic(self) -> None:
        t100 = _cooldown_years_for_gold_exemption(2850.0, 285.0, 100.0)
        t10 = _cooldown_years_for_gold_exemption(2850.0, 285.0, 10.0)
        t1 = _cooldown_years_for_gold_exemption(2850.0, 285.0, 1.0)
        self.assertTrue(12.0 < t100 < t10 < t1 < 19.0)

    def test_battery_photon_spectra_normalized(self) -> None:
        for name, spec in BATTERY_SOURCES.items():
            self.assertAlmostEqual(sum(spec.weights), 1.0, places=6, msg=name)
            self.assertEqual(len(spec.energies_ev), len(spec.weights), msg=name)


if __name__ == "__main__":
    unittest.main()
