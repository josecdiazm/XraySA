"""G(r) comparison, Curves table: per-curve show / s mode / factor (weighting -> s -> factor -> offset)."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import compton_utils as cu  # noqa: E402
from utils import grcompare_utils as g  # noqa: E402
from tests.test_grcompare_weighting import CS, H, _write_pair_cx  # noqa: E402

WATER = "H2O1"


class ParseFactor(unittest.TestCase):
    def test_values(self):
        for text, v in (("9.32", 9.32), ("1/12.2", 1 / 12.2), ("12.2-10.9", 12.2 - 10.9),
                        ("(12.2-10.9)/2", 0.65), ("-2", -2.0), ("", 1.0), (None, 1.0),
                        ("2×3", 6.0), ("6÷4", 1.5), ("1,5", 1.5), (" 3 ", 3.0)):
            with self.subTest(text=text):
                self.assertAlmostEqual(g.parse_factor(text), v, places=12)

    def test_refused(self):
        for text in ("abc", "2**3", "__import__('os')", "1/0", "0", "0*5", "1e400", "2(3)",
                     "lambda: 1", "[1]", "True"):
            with self.subTest(text=text):
                with self.assertRaises(g.GrCompareError):
                    g.parse_factor(text)


@unittest.skipUnless(cu.HAS_XRAYLIB, "xraylib not installed")
class CurveSettings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = self.tmp.name
        self.ref = _write_pair_cx(d, "SPMA_GDMA_1_H_dry_avg", H, 1.0)
        self.cs = _write_pair_cx(d, "SPMA_GDMA_1_Cs_dry_avg", CS, 0.7)
        self.wat = _write_pair_cx(d, "Water_in_Kapton", WATER, -1.0)   # no usable bond peak
        self.kw = dict(weight_ref=self.ref, area_standard=True, area_metric="fit",
                       fit_window=(1.2, 1.8))

    def tearDown(self):
        self.tmp.cleanup()

    def test_defaults_unchanged(self):
        a, _ = g.prepare_curves(self.d, [self.ref, self.cs], **self.kw)
        b, _ = g.prepare_curves(self.d, [self.ref, self.cs], curve_settings={}, **self.kw)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x["y"], y["y"])
            self.assertEqual(x["s_mode"], "standard")
            self.assertEqual(x["factor"], 1.0)

    def test_water_needs_fixed_s_and_takes_a_factor(self):
        c0, _w = g.prepare_curves(self.d, [self.wat], **self.kw)
        self.assertTrue(all("fit" in x for x in c0))                       # standard mode fits
        st = {self.wat: {"s_mode": "one", "factor": "9.32"}}
        c, warn = g.prepare_curves(self.d, [self.wat], curve_settings=st, **self.kw)
        self.assertEqual(warn, [])
        plain, _ = g.prepare_curves(self.d, [self.wat], weight_ref=self.ref)
        np.testing.assert_allclose(c[0]["y"], 9.32 * plain[0]["G"], rtol=0, atol=1e-12)
        self.assertEqual((c[0]["s"], c[0]["factor"], c[0]["scale"]), (1.0, 9.32, 1 / 9.32))
        self.assertEqual(c[0]["legend"], "Water_in_Kapton (cx) ×9.32")
        self.assertNotIn("fit", c[0])

    def test_order_s_then_factor_then_offset(self):
        st = {self.cs: {"factor": "1/2"}}
        base, _ = g.prepare_curves(self.d, [self.ref, self.cs], offset=0.5, **self.kw)
        c, _ = g.prepare_curves(self.d, [self.ref, self.cs], offset=0.5, curve_settings=st, **self.kw)
        s = base[1]["s"]
        np.testing.assert_allclose(c[1]["y"], base[1]["G"] * s * 0.5 + 0.5, atol=1e-12)
        self.assertEqual(c[1]["offset"], 0.5)
        self.assertTrue(c[1]["legend"].endswith(f"×{s:.3f} ×1/2"))

    def test_manual_s(self):
        st = {self.cs: {"s_mode": "manual", "s_value": 1.25, "factor": "2"}}
        c, _ = g.prepare_curves(self.d, [self.cs], curve_settings=st, **self.kw)
        np.testing.assert_allclose(c[0]["y"], c[0]["G"] * 2.5, atol=1e-12)
        self.assertEqual(c[0]["s_mode"], "manual")
        for bad in (None, "x", 0, -1):
            c, warn = g.prepare_curves(self.d, [self.cs], curve_settings={
                self.cs: {"s_mode": "manual", "s_value": bad}}, **self.kw)
            self.assertEqual(c, [])
            self.assertIn("manual s", warn[0])

    def test_bad_factor_skips_that_curve_only(self):
        c, warn = g.prepare_curves(self.d, [self.ref, self.cs],
                                   curve_settings={self.cs: {"factor": "x"}}, **self.kw)
        self.assertEqual([x["name"] for x in c], [self.ref])
        self.assertIn("factor 'x'", warn[0])

    def test_hidden_curves_no_offset_not_plotted_not_exported(self):
        st = {self.cs: {"show": False}}
        c, _ = g.prepare_curves(self.d, [self.ref, self.cs, self.wat], offset=1.0,
                                curve_settings={**st, self.wat: {"s_mode": "one"}}, **self.kw)
        self.assertEqual([x["offset"] for x in c], [0.0, 0.0, 1.0])     # water takes slot 1
        fig = g.build_figure(c)
        self.assertEqual(len(fig.data), 2)
        self.assertEqual(g.styles([x["name"] for x in c])[self.wat]["color"], fig.data[1].line.color)
        text = g.curves_csv(c)
        self.assertNotIn("SPMA_GDMA_1_Cs_dry", text)
        self.assertIn("# order: weighting -> s -> factor -> offset", text)
        self.assertIn("Water_in_Kapton (cx): s = 1 (fixed 1), factor = 1", text)
        self.assertIn("internal standard: Fitted", text)
        with tempfile.TemporaryDirectory() as out:
            written, _ = g.export(fig, c, out, "x", ["csv", "csv_each"], False)
            self.assertEqual(sorted(written), ["x.csv", "x_SPMA_GDMA_1_H_dry_cx.csv",
                                               "x_Water_in_Kapton_cx.csv"])
            with self.assertRaises(g.GrCompareError):
                g.export(fig, [dict(x, show=False) for x in c], out, "y", ["csv"], False)

    def test_csv_records_factor_expression(self):
        c, _ = g.prepare_curves(self.d, [self.wat], weight_ref=self.ref,
                                curve_settings={self.wat: {"s_mode": "one", "factor": "1/12.2"}})
        self.assertIn("factor = 1/12.2 (= 0.0819672)", g.curves_csv(c))


@unittest.skipUnless(cu.HAS_XRAYLIB, "xraylib not installed")
class CurvesTableCallbacks(unittest.TestCase):
    def setUp(self):
        from callbacks import callbacks_grcompare as cb
        self.cb = cb
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = self.tmp.name
        self.ref = _write_pair_cx(d, "SPMA_GDMA_1_H_dry_avg", H, 1.0)
        self.wat = _write_pair_cx(d, "Water_in_Kapton", WATER, -1.0)

    def tearDown(self):
        self.tmp.cleanup()

    def test_store_round_trip_and_plot(self):
        ids = [{"type": "grc-row-factor", "index": n} for n in (self.ref, self.wat)]
        store = self.cb.update_curve_store([["on"], ["on"]], ["standard", "one"], [None, None],
                                           ["1", "9.32"], ids, {"old.gr": {"show": False}})
        self.assertEqual(store[self.wat], {"show": True, "s_mode": "one", "s_value": None,
                                           "factor": "9.32"})
        self.assertIn("old.gr", store)                                  # deselected: kept
        rows = self.cb.render_curve_table([self.wat], store)
        self.assertEqual(len(rows), 1)
        fig, status = self.cb.update_plot([self.ref, self.wat], 0, 0, 10, [], ["on"], self.ref,
                                          ["on"], 1.3, 1.7, "fit", 1.2, 1.8, store, None, self.d)
        self.assertTrue(status.startswith("✔ 2 curve(s)"), status)
        self.assertIn("Water_in_Kapton (cx): s = 1 (fixed), factor 9.32", status)
        self.assertEqual([t.name for t in fig.data][1], "Water_in_Kapton (cx) ×9.32")
        store[self.wat]["show"] = False
        fig, status = self.cb.update_plot([self.ref, self.wat], 0, 0, 10, [], ["on"], self.ref,
                                          ["on"], 1.3, 1.7, "fit", 1.2, 1.8, store, None, self.d)
        self.assertIn("(1 hidden)", status)
        self.assertEqual(len(fig.data), 1)


@unittest.skipUnless(cu.HAS_XRAYLIB, "xraylib not installed")
class Differences(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = self.tmp.name
        self.ref = _write_pair_cx(d, "SPMA_GDMA_1_H_dry_avg", H, 1.0)
        self.cs = _write_pair_cx(d, "SPMA_GDMA_1_Cs_dry_avg", CS, 0.7)
        self.wat = _write_pair_cx(d, "Water_in_Kapton", WATER, -1.0)
        self.kw = dict(weight_ref=self.ref, area_standard=True, area_metric="fit",
                       fit_window=(1.2, 1.8))

    def tearDown(self):
        self.tmp.cleanup()

    def _curves(self, st=None, offset=0.0):
        return g.prepare_curves(self.d, [self.ref, self.cs, self.wat], offset=offset,
                                curve_settings=st or {self.wat: {"s_mode": "one"}}, **self.kw)[0]

    def test_a_minus_k_b_uses_prepared_curves(self):
        st = {self.wat: {"s_mode": "one", "factor": "3"}, self.cs: {"factor": "2", "show": False}}
        c = self._curves(st, offset=0.7)
        by = {x["name"]: x for x in c}
        d, warn = g.difference_curves(c, [{"id": 1, "a": self.cs, "b": self.ref, "k": "0.5"}],
                                      offset=0.7, folder=self.d)
        self.assertEqual(warn, [])
        expect = by[self.cs]["G"] * by[self.cs]["s"] * 2 - 0.5 * by[self.ref]["G"] * by[self.ref]["s"]
        self.assertEqual(d[0]["offset"], 2 * 0.7)          # after the two shown curves
        np.testing.assert_allclose(d[0]["y"] - d[0]["offset"], expect, atol=1e-12)
        self.assertEqual(d[0]["label"], "SPMA_GDMA_1_Cs_dry (cx) − 0.5×SPMA_GDMA_1_H_dry (cx)")
        self.assertAlmostEqual(d[0]["delta_lambda"], 22.953 - 24.333)   # O(Cs) - O(H) in the fixtures

    def test_overlap_only_and_warnings(self):
        r_short = _write_pair_cx(self.d, "SPMA_GDMA_1_K_dry_avg", CS, 0.5)
        c = self._curves()
        by = {x["name"]: x for x in c}
        x = dict(by[self.cs], r=by[self.cs]["r"][200:], y=by[self.cs]["y"][200:],
                 G=by[self.cs]["G"][200:])                  # starts at 2 A
        d, warn = g.difference_curves([by[self.ref], x], [{"id": 1, "a": self.ref, "b": self.cs}])
        self.assertAlmostEqual(d[0]["r"][0], 2.0)
        self.assertIn("kept only r 2–10 Å", warn[0])
        bad = [{"id": 2, "a": self.ref, "b": self.ref}, {"id": 3, "a": self.ref, "b": None},
               {"id": 4, "a": self.ref, "b": r_short}, {"id": 5, "a": self.ref, "b": self.cs, "k": "x"}]
        d, warn = g.difference_curves(c, bad)
        self.assertEqual(d, [])
        self.assertEqual(len(warn), 4)
        self.assertIn("same curve", warn[0])
        self.assertIn("choose both", warn[1])
        self.assertIn("not among the plotted curves", warn[2])
        self.assertIn("factor 'x'", warn[3])

    def test_csv_keeps_hidden_inputs_in_header(self):
        st = {self.ref: {"show": False}, self.cs: {"show": False}, self.wat: {"s_mode": "one"}}
        c = self._curves(st)
        d, _ = g.difference_curves(c, [{"id": 1, "a": self.cs, "b": self.ref, "label": "Cs - H"}])
        allc = c + d
        text = g.curves_csv(allc)
        self.assertIn("# internal standard: Fitted", text)
        self.assertIn("SPMA_GDMA_1_Cs_dry (cx) [hidden; used by a difference, not exported]: s = ", text)
        self.assertIn("# Cs - H: difference = SPMA_GDMA_1_Cs_dry (cx) - 1 x SPMA_GDMA_1_H_dry (cx)", text)
        self.assertIn("(not plotted)", text)                 # reference hidden
        self.assertIn("file,r_A,y", text.replace("r_A,Water", "file,r_A,y"))
        cols = [l for l in text.splitlines() if l and not l.startswith("#")][0]
        self.assertNotIn("SPMA_GDMA_1_Cs_dry (cx),", cols)
        fig = g.build_figure(allc)
        self.assertEqual([t.name for t in fig.data], ["Water_in_Kapton (cx)", "Cs - H"])


@unittest.skipUnless(cu.HAS_XRAYLIB, "xraylib not installed")
class DifferenceCallbacks(unittest.TestCase):
    def setUp(self):
        from callbacks import callbacks_grcompare as cb
        self.cb = cb
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = self.tmp.name
        self.ref = _write_pair_cx(d, "SPMA_GDMA_1_H_dry_avg", H, 1.0)
        self.hyd = _write_pair_cx(d, "SPMA_GDMA_1_H_hydrated_avg", "C25.994H63.027O25.833S1", 1.1)

    def tearDown(self):
        self.tmp.cleanup()

    def test_add_edit_remove_and_plot(self):
        from unittest import mock
        files = [self.ref, self.hyd]
        with mock.patch.object(self.cb, "ctx", mock.Mock(triggered_id="grc-diff-add",
                                                         triggered=[{"value": 1}])):
            store, table = self.cb.manage_diffs(1, [], files, [])
        self.assertEqual(store, [{"id": 1, "a": self.hyd, "b": self.ref, "k": "1", "show": True,
                                  "label": ""}])
        self.assertEqual(len(table), 1)
        new = self.cb.edit_diffs([self.hyd], [self.ref], ["1"], [["on"]], ["hyd - dry"],
                                 [{"type": "grc-diff-a", "index": 1}], store)
        self.assertEqual(new[0]["label"], "hyd - dry")
        fig, status = self.cb.update_plot(files, 0, 0, 10, [], ["on"], self.ref, ["on"], 1.3, 1.7,
                                          "fit", 1.2, 1.8, None, new, self.d)
        self.assertIn("+ 1 difference(s)", status)
        self.assertIn("Δλ = O(A) − O(B) = 1.5 H₂O/S", status)          # 25.833 - 24.333
        self.assertEqual(fig.data[-1].name, "hyd - dry")
        drawn = {"type": "grc-diff-remove", "index": 1}
        with mock.patch.object(self.cb, "ctx", mock.Mock(triggered_id=drawn, triggered=[{"value": 0}])):
            with self.assertRaises(self.cb.PreventUpdate):
                self.cb.manage_diffs(1, [0], files, new)         # button just drawn: ignored
        with mock.patch.object(self.cb, "ctx", mock.Mock(triggered_id=drawn, triggered=[{"value": 1}])):
            store, _t = self.cb.manage_diffs(1, [1], files, new)
        self.assertEqual(store, [])


if __name__ == "__main__":
    unittest.main()
