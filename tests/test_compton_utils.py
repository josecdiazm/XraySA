"""
Unit tests for utils/compton_utils.py.
Run from the repo root:  python -m unittest discover tests
xraylib-dependent tests are skipped when xraylib is not installed.
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import compton_utils as cu  # noqa: E402

Q, E = 20.0, 74.47

# (formula, expected k at Q = 20 Å⁻¹, E = 74.47 keV, n = 2, eta = 1)
K_CASES = {
    "H hydrated":  ("C25.994H61.027O24.333S1", 0.078),
    "Na hydrated": ("C25.994H60.427O24.533S1Na1", 0.080),
    "Cs hydrated": ("C25.994H57.267O22.953S1Cs1", 0.290),
    "H dry":       ("C25.994H39.627O13.633S1", 0.076),
    "Cs dry":      ("C25.994H38.627O13.633S1Cs1", 0.328),
}


class TestFitScale(unittest.TestCase):
    def test_exact_and_window(self):
        q = np.linspace(0, 20, 201)
        model = 1 + q
        target = 2.5 * model
        target[q < 5] = 99                      # outside the window: ignored
        self.assertAlmostEqual(cu.fit_scale(q, target, model, 12, 20), 2.5)
        with self.assertRaises(cu.ComptonError):
            cu.fit_scale(q, target, model, 30, 40)


class TestComposition(unittest.TestCase):
    def test_repeated_element_is_summed(self):
        self.assertEqual(cu.parse_composition("C1H1H1"), {"C": 1.0, "H": 2.0})
        self.assertEqual(cu.atomic_fractions("C1H1H1"), cu.atomic_fractions("C1H2"))

    def test_missing_count_and_decimals(self):
        self.assertEqual(cu.parse_composition("H2O"), {"H": 2.0, "O": 1.0})
        self.assertEqual(cu.parse_composition("Ba0.5S1")["Ba"], 0.5)

    def test_bad_formula(self):
        for bad in ("", "c2h4", "C2-H4", "C2(H4)"):
            with self.assertRaises(cu.ComptonError):
                cu.parse_composition(bad)

    def test_geometry(self):
        lam = cu.wavelength_A(E)
        self.assertAlmostEqual(lam, cu.HC_KEV_A / E)
        tth = cu.two_theta(Q, E)
        self.assertAlmostEqual(float(tth), 2 * np.arcsin(Q * lam / (4 * np.pi)))
        self.assertTrue(np.isnan(cu.two_theta(1e4, E)))


@unittest.skipUnless(cu.HAS_XRAYLIB, "xraylib not installed")
class TestCompton(unittest.TestCase):
    def test_k_values(self):
        for name, (formula, expected) in K_CASES.items():
            with self.subTest(name):
                k = float(cu.k_factor(Q, formula, E)[0])
                self.assertAlmostEqual(k, expected, delta=0.0015,
                                       msg=f"{name}: k = {k:.4f}, expected ≈ {expected}")

    def test_repeated_element_same_k(self):
        q = np.linspace(0.5, 20, 7)
        np.testing.assert_allclose(cu.k_factor(q, "C1H1H1", E), cu.k_factor(q, "C1H2", E))

    def test_limits(self):
        t = cu.compton_terms([0.0], "C1H2", E)
        self.assertAlmostEqual(float(t["C"][0]), 0.0)      # no Compton at Q = 0
        self.assertAlmostEqual(float(t["k"][0]), 1.0)
        self.assertAlmostEqual(float(t["BD"][0]), 1.0)
        # f(0) = Z: <f>^2 = ((6 + 2) / 3)^2, <f^2> = (36 + 2) / 3
        self.assertAlmostEqual(float(t["f_sq"][0]), (8 / 3) ** 2, places=3)
        self.assertAlmostEqual(float(t["f2"][0]), 38 / 3, places=3)

    def test_eta_and_exponent(self):
        a = cu.compton_terms([10.0], "C1H2", E, eta=1.0, n=2)
        b = cu.compton_terms([10.0], "C1H2", E, eta=0.5, n=3)
        self.assertAlmostEqual(float(b["C"][0]),
                               float(0.5 * a["S"][0] * a["BD"][0] ** 1.5), places=10)

    def test_incoherent_function_limit(self):
        # S(Z, s) -> Z at large s. Light elements are there by s = 3;
        # heavy ones (inner shells) only by s ~ 10.
        for el, s, rel in (("H", 3, 0.001), ("C", 3, 0.01), ("O", 3, 0.01),
                           ("Na", 3, 0.02), ("Cs", 10, 0.02), ("Ba", 10, 0.02)):
            with self.subTest(el):
                z = cu.xraylib.SymbolToAtomicNumber(el)
                t = cu.compton_terms([4 * np.pi * s], f"{el}1", E)
                self.assertAlmostEqual(float(t["S"][0]), z, delta=rel * z)

    def test_cfg_lines_record_n(self):
        lines = cu.cfg_lines(energy_keV=74.465, n=3, sensor="CdTe", thickness_mm=1.0,
                             polarization_factor=0.99)
        self.assertIn("compton_breit_dirac_n = 3", lines)
        self.assertIn("integration_polarization_factor = 0.99", lines)
        self.assertIn("detector_sensor = CdTe 1 mm", lines)
        self.assertTrue(any(l.startswith("detector_oblique_correction = data /") for l in lines))
        none = cu.cfg_lines(energy_keV=74.465, n=2)
        self.assertIn("integration_polarization_factor = none", none)
        self.assertIn("detector_oblique_correction = none", none)
        self.assertIn("detector_threshold_eV = unknown", none)
        thr = cu.cfg_lines(energy_keV=74.465, n=2, threshold_eV=37000)
        self.assertIn("detector_threshold_eV = 37000 (recorded, not modeled)", thr)

    def test_fit_scale_offset(self):
        q = np.linspace(0, 20, 200)
        m = 1 + np.exp(-q / 4)
        a, c = cu.fit_scale_offset(q, 3.0 * m + 0.25, m, 10, 20)
        self.assertAlmostEqual(a, 3.0, places=9)
        self.assertAlmostEqual(c, 0.25, places=9)
        with self.assertRaises(cu.ComptonError):
            cu.fit_scale_offset(q, m, np.ones_like(q), 10, 20)

    def test_fluorescence_near_threshold(self):
        f = {(l["element"], l["line"]): l for l in
             cu.fluorescence_lines("C26H57O23S1Ba0.5", 74.465, 37000)}
        self.assertEqual(f[("Ba", "Kβ1")]["status"], "partly counted")    # 36.38 keV
        self.assertEqual(f[("Ba", "Kα1")]["status"], "rejected")          # 32.19 keV
        la = {(l["element"], l["line"]): l["status"] for l in
              cu.fluorescence_lines("S1La0.333", 74.465, 37000)}
        self.assertEqual(la[("La", "Kβ2")], "partly counted")               # 38.73 keV
        note = cu.fluorescence_note("S1Cs1", 74.465, 37000)
        self.assertIn("partly counted: Cs Kβ1 34.99", note)
        self.assertNotIn("Kα", note)
        self.assertIn("all rejected", cu.fluorescence_note("C1H2O1", 74.465, 37000))
        self.assertEqual(cu.fluorescence_note("S1Cs1", 74.465, None), "")
        # no K lines when the beam is below the K edge
        self.assertFalse([l for l in cu.fluorescence_lines("Ba1", 30.0, 25000)
                          if l["line"].startswith("K")])

    def test_preset_threshold_and_note(self):
        self.assertEqual(cu.DETECTOR_PRESETS["28-ID-1 Pilatus3 X CdTe 2M"]["threshold_eV"], 37000)
        self.assertIn("all elastic and Compton", cu.threshold_note(20.0, 74.465, 37000))
        self.assertIn("cuts Compton", cu.threshold_note(20.0, 74.465, 74000))
        self.assertEqual(cu.threshold_note(20.0, 74.465, None), "")

    def test_detector_eta(self):
        q = np.array([0.0, 10.0, 20.0])
        self.assertEqual(cu.detector_eta(q, E, None, None), 1.0)
        self.assertEqual(cu.detector_eta(q, E, "CdTe", ""), 1.0)
        thin = cu.detector_eta(q, E, "Si", 0.45)
        self.assertAlmostEqual(float(thin[0]), 1.0)          # no shift at Q = 0
        self.assertGreater(float(thin[2]), float(thin[1]))   # lower E' -> absorbed better
        thick = cu.detector_eta(q, E, "CdTe", 1.0)
        self.assertLess(abs(float(thick[2]) - 1), abs(float(thin[2]) - 1))
        self.assertLess(float(cu.compton_energy(20.0, E)[()]), E)
        with self.assertRaises(cu.ComptonError):
            cu.detector_eta(q, E, "Ge", 1.0)
        # same single eps(E, 2θ) as the oblique factor: eta = eps(E', 2θ) / eps(E, 2θ)
        tth = cu.two_theta(20.0, E)
        ec = cu.compton_energy(20.0, E)
        direct = (cu.sensor_efficiency(ec, "CdTe", 1.0, tth)
                  / cu.sensor_efficiency(E, "CdTe", 1.0, tth))
        self.assertAlmostEqual(float(thick[2]), float(direct[0]), places=12)

    def test_oblique_factor(self):
        q = np.array([0.0, 3.0, 20.0])
        self.assertEqual(cu.oblique_factor(q, E, None, None), 1.0)
        f = cu.oblique_factor(q, E, "CdTe", 1.0)
        self.assertAlmostEqual(float(f[0]), 1.0)
        self.assertTrue(np.all(np.diff(f) > 0))            # longer path at higher 2θ
        mu = cu.xraylib.CS_Photo_CP("CdTe", E) * cu.SENSORS["CdTe"] * 0.1
        tth = cu.two_theta(20.0, E)
        expect = (1 - np.exp(-mu / np.cos(tth))) / (1 - np.exp(-mu))
        self.assertAlmostEqual(float(f[2]), float(expect), places=12)
        self.assertAlmostEqual(float(f[2]), 1.0443, delta=5e-4)
        # thinner sensor -> bigger angular effect
        self.assertGreater(float(cu.oblique_factor([20.0], E, "CdTe", 0.5)[0]), float(f[2]))

    def test_unknown_element(self):
        with self.assertRaises(cu.ComptonError):
            cu.k_factor(Q, "Xx1C1", E)


if __name__ == "__main__":
    unittest.main()
