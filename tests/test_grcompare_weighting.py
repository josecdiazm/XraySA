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


def _write_pair_cx(folder, stem, composition, amp, qmax=20.0):
    """A minimal _cx set: F(Q) of one pair shell at 1.5 Å with amplitude amp."""
    from utils import explicit_pdf_utils as ex
    dq = 0.0111180
    q = np.arange(45, int(qmax / dq) + 1) * dq
    F = amp * np.sin(1.5 * q) * np.exp(-0.5 * (0.06 * q) ** 2)
    r, G = ex.gr_from_fq(q, F, 0.0, 10.0, 0.01)
    cfg = (f"[DEFAULT]\ncomposition = {composition}\nqmax = {qmax:g}\n"
           "rmin = 0\nrmax = 10\nrstep = 0.01\n")
    with open(os.path.join(folder, stem + "_cx.cfg"), "w") as fh:
        fh.write(cfg)
    for kind, x, y in (("fq", q, F), ("gr", r, G)):
        with open(os.path.join(folder, f"{stem}_cx.{kind}"), "w") as fh:
            fh.write(cfg + "\n#### start data\n#S 1\n#L x y\n")
            fh.write("\n".join(f"{a:.10g} {b:.10g}" for a, b in zip(x, y)) + "\n")
    return stem + "_cx.gr"


@unittest.skipUnless(cu.HAS_XRAYLIB, "xraylib not installed")
class TestInternalStandard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = self.tmp.name
        self.ref = _write_pair_cx(d, "SPMA_GDMA_1_H_dry_avg", H, 1.0)
        self.cs = _write_pair_cx(d, "SPMA_GDMA_1_Cs_dry_avg", CS, 0.7)
        self.n117 = _write_pair_cx(d, "N117_H_dry_avg", "C20.116F39.232O5S1H1", 1.3, qmax=18)
        self.neg = _write_pair_cx(d, "SPMA_GDMA_1_La_dry_avg", "C25.994H38.627O13.633S1La0.333",
                                  -1.0)

    def tearDown(self):
        self.tmp.cleanup()

    def _area(self, c, win=g.BOND_AREA_WINDOW):
        sel = (c["r"] >= win[0]) & (c["r"] <= win[1])
        return float(np.trapezoid(c["y"][sel] - c["offset"], c["r"][sel]))

    def test_areas_equal_reference(self):
        for win in (g.BOND_AREA_WINDOW, (1.35, 1.65)):
            with self.subTest(window=win):
                curves, warn = g.prepare_curves(self.d, [self.ref, self.cs, self.n117],
                                                weight_ref=self.ref, area_standard=True,
                                                area_window=win, normalize=True, offset=0.5)
                self.assertEqual(warn, [])
                by = {c["name"]: c for c in curves}
                self.assertAlmostEqual(by[self.ref]["s"], 1.0, places=12)
                a_ref = self._area(by[self.ref], win)
                for c in curves:
                    self.assertAlmostEqual(self._area(c, win), a_ref, delta=1e-9 * abs(a_ref))
                    self.assertAlmostEqual(c["s"], c["ref_area"] / c["area"], places=12)
                    self.assertAlmostEqual(c["scale"], 1 / c["s"], places=12)
                self.assertEqual(by[self.n117]["qmax"], 18.0)
                self.assertTrue(by[self.cs]["legend"].endswith(f"×{by[self.cs]['s']:.3f}"))

    def test_skips_and_errors(self):
        with open(os.path.join(self.d, "plain.gr"), "w") as fh:
            fh.write("1 2\n2 3\n")
        curves, warn = g.prepare_curves(self.d, [self.ref, self.neg, "plain.gr"],
                                        weight_ref=self.ref, area_standard=True)
        self.assertEqual([c["name"] for c in curves], [self.ref])
        self.assertTrue(any("≤ 0" in w for w in warn))
        self.assertTrue(any("not an explicit-Compton" in w for w in warn))
        with self.assertRaises(g.GrCompareError):
            g.prepare_curves(self.d, [self.ref], area_standard=True)          # no weighting
        with self.assertRaises(g.GrCompareError):
            g.prepare_curves(self.d, [self.ref], weight_ref=self.ref, area_standard=True,
                             area_window=(1.7, 1.3))

    def test_csv_and_family(self):
        curves, _ = g.prepare_curves(self.d, [self.ref, self.cs], weight_ref=self.ref,
                                     area_standard=True)
        text = g.curves_csv(curves)
        self.assertIn("internal standard: s (multiplied) = ", text)
        self.assertIn("at qmax 20", text)
        self.assertEqual(g.family(self.cs), "SPMA-GDMA")
        self.assertEqual(g.family(self.n117), "N117")
        # off: no internal-standard lines, unchanged layout
        off, _ = g.prepare_curves(self.d, [self.ref, self.cs], weight_ref=self.ref)
        self.assertNotIn("internal standard", g.curves_csv(off))
        self.assertTrue(all("s" not in c and "legend" not in c for c in off))
