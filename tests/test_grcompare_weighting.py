"""
Unit tests for the per-sulfonate electron weighting of _cx files in the
G(r) comparison (utils/grcompare_utils.py, compton_utils.formula_f_squared).
Run from the repo root:  python -m unittest discover tests
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import compton_utils as cu  # noqa: E402
from utils import grcompare_utils as g  # noqa: E402

H = "C25.994H61.027O24.333S1"
CS = "C25.994H57.267O22.953S1Cs1"


class TestNames(unittest.TestCase):
    def test_cx_names(self):
        n = "SPMA_GDMA_1_Cs_hydrated_avg_cx.gr"
        self.assertTrue(g.is_cx(n))
        self.assertFalse(g.is_cx("SPMA_GDMA_1_Cs_hydrated_avg.gr"))
        self.assertEqual(g.label(n), "SPMA_GDMA_1_Cs_hydrated (cx)")
        self.assertEqual(g.classify(n), {"ion": "Cs", "formulation": "SPMA_GDMA_1",
                                         "state": "hydrated"})


@unittest.skipUnless(cu.HAS_XRAYLIB, "xraylib not installed")
class TestWeighting(unittest.TestCase):
    def test_formula_f_squared(self):
        # Q = 0: f = Z, so N<f>² = (Σ n Z)² / N
        self.assertAlmostEqual(float(cu.formula_f_squared([0.0], "C1H2")[0]), 8 ** 2 / 3,
                               places=3)
        q = np.linspace(0.5, 20, 9)
        np.testing.assert_allclose(cu.formula_f_squared(q, "C1H1H1"),
                                   cu.formula_f_squared(q, "C1H2"))

    def _write_cx(self, folder, stem, composition):
        from utils import explicit_pdf_utils as ex
        dq = 0.0111180
        q = np.arange(30, 2400) * dq
        I_s = 1000 * (1 + 2 * np.exp(-((q - 1.2) / 0.4) ** 2) + 0.002 * q ** 2)
        res = ex.explicit_reduce(q, I_s, composition, energy_keV=74.465)
        ex.write_outputs(res, ex.format_cfg(res["info"], inputfile=stem + ".chi"), folder, stem)
        return stem + "_cx.gr", res

    def test_self_reference_and_ratio(self):
        with tempfile.TemporaryDirectory() as d:
            name, res = self._write_cx(d, "X_Cs_dry_avg", CS)
            ref, _ = self._write_cx(d, "X_H_dry_avg", H)
            # weighting a file against its own composition gives its own G(r)
            r, G, comp = g.weighted_cx_gr(d, name, CS)
            self.assertEqual(comp, CS)
            np.testing.assert_allclose(G, res["gr"][1], atol=1e-6)
            # against H: F scaled by w = N<f>²_Cs / N<f>²_H (> 1)
            qf, F = g.read_fq(os.path.join(d, "X_Cs_dry_avg_cx.fq"))
            from utils.explicit_pdf_utils import gr_from_fq
            w = cu.formula_f_squared(qf, CS) / cu.formula_f_squared(qf, H)
            self.assertTrue(np.all(w > 1))
            _r, G_expect = gr_from_fq(qf, F * w, 0.0, 30.0, 0.01)
            _r, G_w, _c = g.weighted_cx_gr(d, name, H)
            np.testing.assert_allclose(G_w, G_expect, atol=1e-12)

            curves, warnings = g.prepare_curves(d, [ref, name], normalize=False,
                                                weight_ref=ref)
            self.assertEqual(len(curves), 2)
            self.assertEqual(warnings, [])

    def test_non_cx_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            ref, _ = self._write_cx(d, "X_H_dry_avg", H)
            plain = os.path.join(d, "X_Na_dry_avg.gr")
            with open(plain, "w") as fh:
                fh.write("\n".join(f"{x} {np.sin(x)}" for x in np.arange(0, 10, 0.01)))
            curves, warnings = g.prepare_curves(d, [ref, "X_Na_dry_avg.gr"],
                                                normalize=False, weight_ref=ref)
            self.assertEqual([c["name"] for c in curves], [ref])
            self.assertIn("not an explicit-Compton", warnings[0])


if __name__ == "__main__":
    unittest.main()
