"""
Unit tests for utils/explicit_pdf_utils.py.
Run from the repo root:  python -m unittest discover tests
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import compton_utils as cu  # noqa: E402
from utils import explicit_pdf_utils as ex  # noqa: E402

E = 74.47
# (formula, expected T at E = 74.47 keV, rho = 1.4 g/cm³, t = 1.2 mm)
T_CASES = {
    "H hydrated":  ("C25.994H61.027O24.333S1", 0.969),
    "Na hydrated": ("C25.994H60.427O24.533S1Na1", 0.969),
    "Cs hydrated": ("C25.994H57.267O22.953S1Cs1", 0.868),
}


@unittest.skipUnless(cu.HAS_XRAYLIB, "xraylib not installed")
class TestTransmission(unittest.TestCase):
    def test_T_values(self):
        for name, (formula, expected) in T_CASES.items():
            with self.subTest(name):
                T = ex.transmission(formula, E, 1.4, 1.2)["T"]
                self.assertAlmostEqual(T, expected, delta=0.0015,
                                       msg=f"{name}: T = {T:.4f}, expected ≈ {expected}")

    def test_mass_fractions(self):
        w = ex.mass_fractions("H2O")
        self.assertAlmostEqual(sum(w.values()), 1.0)
        self.assertAlmostEqual(w["O"], 15.999 / 18.015, places=3)
        self.assertEqual(ex.mass_fractions("C1H1H1"), ex.mass_fractions("C1H2"))

    def test_mu_t_scales(self):
        a = ex.transmission("H2O", E, 1.0, 1.0)
        b = ex.transmission("H2O", E, 2.0, 1.5)
        self.assertAlmostEqual(b["mu_t"], 3.0 * a["mu_t"])
        with self.assertRaises(cu.ComptonError):
            ex.transmission("H2O", E, 0, 1.0)


class TestAbsorption(unittest.TestCase):
    def test_limits_and_formula(self):
        mu_t = 0.14
        q = np.array([0.0, 1e-6, 5.0, 20.0])
        A = ex.absorption_factor(q, E, mu_t)
        self.assertAlmostEqual(float(A[0]), np.exp(-mu_t), places=12)     # 2θ = 0 -> T
        self.assertAlmostEqual(float(A[1]), np.exp(-mu_t), places=9)
        sec = 1 / np.cos(cu.two_theta(q[2:], E))
        direct = (np.exp(-mu_t) - np.exp(-mu_t * sec)) / (mu_t * (sec - 1))
        np.testing.assert_allclose(A[2:], direct, rtol=1e-12)
        self.assertTrue(np.all(np.diff(A) <= 0))      # longer exit path at higher 2θ
        np.testing.assert_allclose(ex.absorption_factor(q, E, 0.0), 1.0)


if __name__ == "__main__":
    unittest.main()
