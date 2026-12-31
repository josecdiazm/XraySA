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
                                                area_metric="raw", area_window=win,
                                                offset=0.5)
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
                                        weight_ref=self.ref, area_standard=True,
                                        area_metric="raw")
        self.assertEqual([c["name"] for c in curves], [self.ref])
        self.assertTrue(any("≤ 0" in w for w in warn))
        self.assertTrue(any("not an explicit-Compton" in w for w in warn))
        with self.assertRaises(g.GrCompareError):
            g.prepare_curves(self.d, [self.ref], area_standard=True)          # no weighting
        with self.assertRaises(g.GrCompareError):
            g.prepare_curves(self.d, [self.ref], weight_ref=self.ref, area_standard=True,
                             area_metric="raw", area_window=(1.7, 1.3))
        with self.assertRaises(g.GrCompareError):
            g.prepare_curves(self.d, [self.ref], weight_ref=self.ref, area_standard=True,
                             area_metric="peak")

    def test_csv_and_family(self):
        curves, _ = g.prepare_curves(self.d, [self.ref, self.cs], weight_ref=self.ref,
                                     area_standard=True, area_metric="raw")
        text = g.curves_csv(curves)
        self.assertIn("internal standard (raw area in 1.3-1.7 A): s (multiplied) = ", text)
        self.assertIn("at qmax 20", text)
        self.assertEqual(g.family(self.cs), "SPMA-GDMA")
        self.assertEqual(g.family(self.n117), "N117")
        # off: no internal-standard lines, unchanged layout
        off, _ = g.prepare_curves(self.d, [self.ref, self.cs], weight_ref=self.ref)
        off_text = g.curves_csv(off)
        self.assertIn("# internal standard: off", off_text)
        self.assertNotIn("s (multiplied)", off_text)
        self.assertTrue(all("s" not in c and "legend" not in c for c in off))

    def test_s_independent_of_reference_being_plotted(self):
        kw = dict(weight_ref=self.ref, area_standard=True, area_metric="raw")
        with_ref, _ = g.prepare_curves(self.d, [self.ref, self.cs], **kw)
        without, _ = g.prepare_curves(self.d, [self.cs], **kw)
        self.assertEqual([c["name"] for c in without], [self.cs])        # reference not drawn
        a = next(c for c in with_ref if c["name"] == self.cs)
        self.assertEqual(a["s"], without[0]["s"])
        np.testing.assert_array_equal(a["y"], without[0]["y"])
        self.assertTrue(a["ref_plotted"])
        self.assertFalse(without[0]["ref_plotted"])
        self.assertEqual(without[0]["weight_ref"], self.ref)
        text = g.curves_csv(without)
        self.assertIn(f"# per-sulfonate weighting reference: {self.ref} (not plotted), qmax 20 1/A", text)
        self.assertIn("# internal standard: raw area (includes -4 pi rho0 r), window 1.3-1.7 A", text)
        self.assertIn("s (multiplied) = ", text)
        self.assertNotIn("WARNING qmax", text)
        self.assertIn("(plotted)", g.curves_csv(with_ref))

    def test_reference_candidates_and_qmax_mismatch(self):
        names = sorted(os.listdir(self.d))
        gr = [n for n in names if n.endswith(".gr")]
        cands = g.reference_candidates(self.d, gr)
        self.assertTrue({self.ref, self.cs, self.n117} <= set(cands))
        self.assertTrue(all(g.is_cx(n) for n in cands))
        self.assertIsNone(g.qmax_mismatch(self.d, [self.cs], self.ref))
        msg = g.qmax_mismatch(self.d, [self.cs], self.n117)
        self.assertIn("18", msg)
        self.assertIn("[reference]", msg)
        curves, _ = g.prepare_curves(self.d, [self.cs, self.n117], weight_ref=self.ref,
                                     area_standard=True, area_metric="raw")
        self.assertIn("# WARNING qmax differs", g.curves_csv(curves))
        r_, g_, _c = g.weighted_cx_gr(self.d, self.ref, g.cx_composition(self.d, self.ref))
        sel = (r_ >= g.BOND_WINDOW[0]) & (r_ <= g.BOND_WINDOW[1])
        self.assertAlmostEqual(g.bond_peak_height(self.d, self.ref), float(g_[sel].max()), places=12)

    def test_export_csv_full_range_and_one_file_per_curve(self):
        curves, _ = g.prepare_curves(self.d, [self.ref, self.cs], weight_ref=self.ref,
                                     area_standard=True, area_metric="raw")
        with tempfile.TemporaryDirectory() as out:
            written, skipped = g.export(None, curves, out, "cmp", ["csv", "csv_each"], False)
            tags = [g.curve_file_tag(c["label"]) for c in curves]
            self.assertEqual(written, ["cmp.csv"] + [f"cmp_{t}.csv" for t in tags])
            self.assertEqual(skipped, [])
            for c, t in zip(curves, tags):
                lines = [l for l in open(os.path.join(out, f"cmp_{t}.csv"), encoding="utf-8")
                         if not l.startswith("#")]
                self.assertEqual(lines[0].strip(), f"r_A,{c['label']}")
                arr = np.array([[float(v) for v in l.split(",")] for l in lines[1:]])
                np.testing.assert_allclose(arr[:, 0], c["r"], atol=1e-5)      # full r range by default
                np.testing.assert_allclose(arr[:, 1], c["y"], rtol=1e-7, atol=1e-9)
            # existing files are skipped unless overwrite; a restricted r range is honoured
            written, skipped = g.export(None, curves, out, "cmp", ["csv_each"], False)
            self.assertEqual((written, len(skipped)), ([], len(curves)))
            g.export(None, curves, out, "cmp", ["csv"], True, csv_r_range=(0.0, 8.0))
            rows = [l for l in open(os.path.join(out, "cmp.csv"), encoding="utf-8")
                    if not l.startswith("#")][1:]
            self.assertLessEqual(float(rows[-1].split(",")[0]), 8.0)

    def test_curve_file_tag(self):
        self.assertEqual(g.curve_file_tag("SPMA_GDMA_1_H_dry (cx)"), "SPMA_GDMA_1_H_dry_cx")
        self.assertEqual(g.curve_file_tag("a/b c"), "a_b_c")
        self.assertEqual(g.curve_file_tag(" / "), "curve")


@unittest.skipUnless(cu.HAS_XRAYLIB, "xraylib not installed")
class TestReferenceChoice(unittest.TestCase):
    """No default reference on Load; 'choose a reference' while weighting is on."""

    def setUp(self):
        from callbacks import callbacks_grcompare as cb
        self.cb = cb
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = self.tmp.name
        self.ref = _write_pair_cx(d, "SPMA_GDMA_1_H_dry_avg", H, 1.0)
        self.cs = _write_pair_cx(d, "SPMA_GDMA_1_Cs_dry_avg", CS, 0.7)
        self.n117 = _write_pair_cx(d, "N117_H_dry_avg", "C20.116F39.232O5S1H1", 1.3, qmax=18)

    def tearDown(self):
        self.tmp.cleanup()

    def plot(self, files, weighting, ref, area_std=None):
        return self.cb.update_plot(files, 0, 1, 10, [], weighting, ref,
                                   area_std, 1.3, 1.7, "fit", 1.2, 1.8, None, None, self.d)

    def test_load_leaves_reference_empty(self):
        folder, names, sel, status, _out, opts, ref = self.cb.load_folder(1, self.d, None, None)
        self.assertIsNone(ref)                                   # H dry is present but not picked
        self.assertIn(self.ref, [o["value"] for o in opts])
        self.assertEqual(sel, [])
        self.assertNotIn("⚠", status)

    def test_every_load_clears_the_reference(self):
        for chosen in (self.cs, self.ref, "Other_H_dry_avg_cx.gr"):  # in the folder or not
            *_, status, _out, opts, ref = self.cb.load_folder(2, self.d, self.d, chosen)
            self.assertIsNone(ref)                               # cleared, nothing put in its place
            self.assertIn(f"reference {chosen} cleared on Load: choose a reference", status)
            self.assertIn(self.ref, [o["value"] for o in opts])  # still offered

    def test_status_asks_for_a_reference_while_weighting_is_on(self):
        for area in (None, ["on"]):
            fig, status = self.plot([self.cs], ["on"], None, area)
            self.assertIn("choose a reference", status)
            self.assertNotIn("✘", status)
            self.assertEqual(fig.layout.annotations[0].text, "Choose a reference")
        fig, status = self.plot([self.cs], [], None)             # weighting off: plots as usual
        self.assertTrue(status.startswith("✔ 1 curve(s)"))
        self.assertNotIn("choose a reference", status)
        msg = self.cb.export_plot(1, [self.cs], 0, 1, 10, [], ["on"], None,
                                  None, 1.3, 1.7, "fit", 1.2, 1.8, None, None, self.d, self.d, "x",
                                  ["csv"], [], ["full"])
        self.assertIn("choose a reference", msg)
        self.assertFalse(os.path.exists(os.path.join(self.d, "x.csv")))

    def test_legend_inside_plot_like_iq(self):
        fig, _status = self.plot([self.cs, self.n117], ["on"], self.ref, ["on"])
        leg = fig.layout.legend
        self.assertEqual((leg.x, leg.y, leg.xanchor), (0.98, 0.98, "right"))
        self.assertTrue(0 <= leg.x <= 1 and 0 <= leg.y <= 1)     # inside the axes, not beside them
        self.assertEqual(leg.bgcolor, "rgba(255,255,255,0.6)")

    def test_choice_survives_selection_changes(self):
        import dash._callback as dc
        writers = [c for c in dc.GLOBAL_CALLBACK_LIST if "grc-weight-ref.value" in str(c["output"])]
        self.assertEqual(len(writers), 1)                        # only Load sets the reference
        for files in ([self.cs], [self.cs, self.n117], [self.n117]):
            _fig, status = self.plot(files, ["on"], self.ref, ["on"])
            self.assertIn(g.label(self.ref) + " (not plotted)", status)
            self.assertNotIn("choose a reference", status)


class TestGaussLinearFit(unittest.TestCase):
    R = np.arange(0, 1001) * 0.01

    def _gauss(self, A, c, sig):
        return A / (sig * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((self.R - c) / sig) ** 2)

    CASES = ((0.8, 1.47, 0.095, 0.5, -2.0),     # GDMA-like
             (1.6, 1.38, 0.105, -1.0, 2.5),     # N117-like: near the window's low edge
             (0.4, 1.52, 0.085, 0.0, -3.3))     # narrow, on a steep negative line

    def test_recovers_gaussian_on_sloped_line(self):
        for A, c, sig, a, b in self.CASES:
            with self.subTest(A=A, c=c, b=b):
                f = g.fit_gauss_linear(self.R, self._gauss(A, c, sig) + a + b * self.R)
                self.assertAlmostEqual(f["area"] / A, 1.0, delta=0.01)
                self.assertAlmostEqual(f["centre"], c, delta=0.003)
                self.assertAlmostEqual(f["fwhm"] / (2.3548 * sig), 1.0, delta=0.01)
                self.assertAlmostEqual(f["slope"], b, delta=0.01 * abs(b) + 0.01)
                self.assertLess(f["residual"], 0.01)

    def test_unbiased_with_noise(self):
        # 0.5 % white noise on the peak height: mean recovered area within 1 %
        for A, c, sig, a, b in self.CASES:
            with self.subTest(A=A, c=c):
                h = A / (sig * np.sqrt(2 * np.pi))
                clean = self._gauss(A, c, sig) + a + b * self.R
                areas = [g.fit_gauss_linear(self.R, clean + np.random.default_rng(k).normal(
                    0, 0.005 * h, len(self.R)))["area"] / A for k in range(20)]
                self.assertAlmostEqual(float(np.mean(areas)), 1.0, delta=0.01)

    def test_residual_flags_a_poor_fit(self):
        g_ = self._gauss(0.3, 1.30, 0.03) + self._gauss(0.3, 1.70, 0.03)   # two narrow peaks
        f = g.fit_gauss_linear(self.R, g_)
        self.assertGreater(f["residual"], g.FIT_RESIDUAL_WARN)
        with self.assertRaises(g.GrCompareError):
            g.fit_gauss_linear(self.R, g_, (1.8, 1.2))


@unittest.skipUnless(cu.HAS_XRAYLIB, "xraylib not installed")
class TestInternalStandardFit(TestInternalStandard):
    def test_fit_is_default(self):
        curves, warn = g.prepare_curves(self.d, [self.ref, self.cs], weight_ref=self.ref,
                                        area_standard=True)
        self.assertEqual(warn, [])
        by = {c["name"]: c for c in curves}
        f_ref = g.fit_gauss_linear(by[self.ref]["r"], by[self.ref]["G"])
        f_cs = g.fit_gauss_linear(by[self.cs]["r"], by[self.cs]["G"])
        self.assertEqual(by[self.cs]["metric"], "fit")
        self.assertEqual(by[self.cs]["window"], g.BOND_FIT_WINDOW)
        self.assertAlmostEqual(by[self.cs]["s"], f_ref["area"] / f_cs["area"], places=9)
        self.assertAlmostEqual(by[self.cs]["fit"]["centre"], 1.5, delta=0.01)
        text = g.curves_csv(curves)
        self.assertIn("internal standard (Gaussian + linear fit in 1.2-1.8 A)", text)
        self.assertIn("fit: centre = ", text)


class MaxNormalizationRemoved(unittest.TestCase):
    def test_default_unscaled_and_normalize_true_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.gr"), "w") as fh:
                fh.write("\n".join(f"{x} {3 * np.sin(x)}" for x in np.arange(0, 10, 0.01)))
            curves, warn = g.prepare_curves(d, ["a.gr"])
            self.assertEqual(warn, [])
            self.assertEqual(curves[0]["scale"], 1.0)
            np.testing.assert_array_equal(curves[0]["y"], curves[0]["G"])
            self.assertEqual(g.prepare_curves(d, ["a.gr"], normalize=False)[0][0]["scale"], 1.0)
            with self.assertRaises(g.GrCompareError):
                g.prepare_curves(d, ["a.gr"], normalize=True)
            fig = g.build_figure(curves)
            self.assertEqual(fig.layout.yaxis.title.text, "G(r) (Å⁻²)")
            self.assertEqual(len(fig.layout.shapes), len(g.MARKERS))   # no shaded window


if __name__ == "__main__":
    unittest.main()
