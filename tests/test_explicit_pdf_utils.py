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


try:
    from diffpy.pdfgetx import PDFConfig, PDFGetter
    HAS_PDFGETX = True
except ImportError:
    HAS_PDFGETX = False

COMP = "C25.994H57.267O22.953S1Cs1"


def _toy_pattern(q):
    """A smooth fake .chi: a broad peak plus a rising tail."""
    return 1000 * (1 + 2 * np.exp(-((q - 1.2) / 0.4) ** 2) + 0.002 * q ** 2)


class TestTransform(unittest.TestCase):
    def test_matches_direct_sum_on_fft_grid(self):
        dq = 0.0125
        q = np.arange(40, 1601) * dq
        F = np.sin(2.3 * q) * np.exp(-0.01 * q ** 2)
        rstep = 0.02
        r, G = ex.gr_from_fq(q, F, 0.0, 20.0, rstep)
        npad = 1 << int(np.ceil(np.log2(np.ceil(np.pi / rstep / dq))))
        r_fft = np.arange(npad) * np.pi / (npad * dq)
        pick = r_fft[(r_fft > 0) & (r_fft < 20)][:50:7]
        direct = 2 / np.pi * np.sin(np.outer(pick, q)) @ F * dq
        np.testing.assert_allclose(np.interp(pick, r, G), direct, atol=2e-3)
        # exactly on the FFT grid, the FFT equals the direct sum
        r2, G2 = ex.gr_from_fq(q, F, 0.0, r_fft[60], r_fft[1])
        np.testing.assert_allclose(G2[[10, 33, 60]], 2 / np.pi * np.sin(np.outer(
            r_fft[[10, 33, 60]], q)) @ F * dq, atol=1e-10)

    def test_rejects_off_grid(self):
        with self.assertRaises(cu.ComptonError):
            ex.gr_from_fq(np.array([0.505, 0.515, 0.525]), np.ones(3), 0, 10, 0.01)

    @unittest.skipUnless(HAS_PDFGETX, "diffpy.pdfgetx not installed")
    def test_reproduces_pdfgetx3_gr(self):
        q = np.linspace(0.38, 25.0, 2999)
        cfg = PDFConfig()
        cfg.composition, cfg.dataformat = COMP, "QA"
        cfg.qmin, cfg.qmax, cfg.qmaxinst, cfg.rpoly = 0.5, 20.0, 22.0, 1.2
        cfg.rmin, cfg.rmax, cfg.rstep = 0.0, 30.0, 0.01
        pg = PDFGetter(cfg)
        pg(q, _toy_pattern(q))
        qf, F = pg.fq
        r_ref, G_ref = pg.gr
        r, G = ex.gr_from_fq(qf, F, 0.0, 30.0, 0.01)
        np.testing.assert_allclose(r, r_ref, atol=1e-12)
        self.assertLess(np.max(np.abs(G - G_ref)), 1e-6)


@unittest.skipUnless(cu.HAS_XRAYLIB, "xraylib not installed")
class TestExplicitReduce(unittest.TestCase):
    E = 74.465

    def _synthetic(self, sensor=None, mm=None, alpha=2.5e-3, n=2):
        """Build I_s and I_bg from a known S(Q): the pipeline must return it."""
        q = np.arange(30, 2400) * 0.0111180
        t = cu.compton_terms(q, COMP, self.E, n=n, eta=cu.detector_eta(q, self.E, sensor, mm))
        s_minus_1 = 0.3 * np.sin(3.1 * q) * np.exp(-0.1 * q ** 2)    # < 1e-7 above 12 Å⁻¹
        tr = ex.transmission(COMP, self.E, 1.4, 1.2)
        Ic = (t["f_sq"] * s_minus_1 + t["f2"] + t["C"]) / alpha
        I_bg = 500 + 50 * np.exp(-((q - 1.2) / 0.05) ** 2)
        I_s = (Ic * ex.absorption_factor(q, self.E, tr["mu_t"])
               * cu.oblique_factor(q, self.E, sensor, mm) + tr["T"] * I_bg)
        return q, I_s, I_bg, s_minus_1, alpha

    def test_recovers_known_S(self):
        for sensor, mm in ((None, None), ("CdTe", 1.0)):
            with self.subTest(sensor=sensor):
                q, I_s, I_bg, sm1, alpha = self._synthetic(sensor, mm)
                res = ex.explicit_reduce(q, I_s, COMP, I_bg=I_bg, energy_keV=self.E, rpoly=None,
                                         sensor=sensor, sensor_mm=mm, qmin=0.5, qmax=20)
                qs, S = res["sq"]
                np.testing.assert_allclose(S - 1, np.interp(qs, q, sm1), atol=2e-5)
                self.assertAlmostEqual(res["info"]["alpha"], alpha, delta=alpha * 2e-5)
                self.assertTrue(res["info"]["bgscale_is_T"])
                self.assertAlmostEqual(res["info"]["bgscale"], res["info"]["T"])

    def test_flat_term(self):
        q, I_s, I_bg, sm1, alpha = self._synthetic()
        # a constant b0 (in <f2> units) added to the scattering: the flat fit
        # must return b0 and the clean S; with the term off, b stays 0
        b0 = 0.4
        tr = ex.transmission(COMP, self.E, 1.4, 1.2)
        I_s2 = I_s + b0 / alpha * ex.absorption_factor(q, self.E, tr["mu_t"])
        res = ex.explicit_reduce(q, I_s2, COMP, I_bg=I_bg, energy_keV=self.E, flat_term=True,
                                 rpoly=None)
        info = res["info"]
        self.assertAlmostEqual(info["flat_b"], b0, delta=1e-4)
        self.assertAlmostEqual(info["alpha"], alpha, delta=alpha * 1e-4)
        qs, S = res["sq"]
        np.testing.assert_allclose(S - 1, np.interp(qs, q, sm1), atol=1e-4)
        self.assertAlmostEqual(info["flat_b_rel_qmax"], b0 / float(res["model"][1][-1]))
        cfg = ex.format_cfg(info, inputfile="a.chi")
        self.assertIn("flat_term_b = 0.4", cfg)
        self.assertIn("alpha*Ic = <f2> + C + b", cfg)
        off = ex.explicit_reduce(q, I_s, COMP, I_bg=I_bg, energy_keV=self.E, rpoly=None)
        self.assertEqual(off["info"]["flat_b"], 0.0)
        self.assertIn("flat_term_b = off", ex.format_cfg(off["info"], inputfile="a.chi"))
        self.assertIn("transmission = not measured", ex.format_cfg(off["info"], inputfile="a.chi"))

    def test_grid_poly_and_errors(self):
        q, I_s, I_bg, _sm1, _a = self._synthetic()
        res = ex.explicit_reduce(q, I_s, COMP, I_bg=I_bg, energy_keV=self.E)
        qs = res["sq"][0]
        self.assertGreaterEqual(qs[0], 0.5)
        self.assertLessEqual(qs[-1], 20.0 + 1e-9)
        k = qs / (qs[1] - qs[0])
        np.testing.assert_allclose(k, np.round(k), atol=1e-6)
        r, G = res["gr"]
        self.assertEqual(len(r), 3001)
        for bad in (dict(fit_lo=25), dict(qmin=5, qmax=4), dict(qmax=20, qmaxinst=18),
                    dict(qmax=30), dict(rpoly=0.05)):
            with self.subTest(bad=bad), self.assertRaises(cu.ComptonError):
                ex.explicit_reduce(q, I_s, COMP, I_bg=I_bg, energy_keV=self.E, **bad)

    def test_exposure_normalization(self):
        q, I_s, I_bg, sm1, _a = self._synthetic()
        # sample counted 2x as long as the blank: normalizing must undo it
        res = ex.explicit_reduce(q, 2 * I_s, COMP, I_bg=I_bg, energy_keV=self.E,
                                 exposure_sample=600, exposure_bg=300, rpoly=None)
        qs, S = res["sq"]
        np.testing.assert_allclose(S - 1, np.interp(qs, q, sm1), atol=2e-5)
        self.assertTrue(res["info"]["exposure_normalized"])

    def test_cfg_and_files(self):
        import tempfile
        from utils.grcompare_utils import read_gr
        q, I_s, I_bg, _sm1, _a = self._synthetic("CdTe", 1.0)
        res = ex.explicit_reduce(q, I_s, COMP, I_bg=I_bg, energy_keV=self.E, n=2,
                                 sensor="CdTe", sensor_mm=1.0)
        cfg = ex.format_cfg(res["info"], inputfile="s_avg.chi", backgroundfile="b_avg.chi",
                            integration={"polarization_factor": 0.99})
        for key in ("mode = explicit_compton", "compton_breit_dirac_n = 2",
                    "detector_sensor = CdTe 1 mm", "integration_polarization_factor = 0.99",
                    "transmission_T = ", "mu_t = ", "alpha = ", "alpha_window = 12 20",
                    "rpoly = 1.2", "rpoly_porder = ", "qmaxinst = 20",
                    "exposure_normalized = False"):
            self.assertIn(key, cfg)
        with tempfile.TemporaryDirectory() as d:
            paths = ex.write_outputs(res, cfg, d, "s_avg")
            self.assertEqual(sorted(os.path.basename(p) for p in paths),
                             ["s_avg_cx.cfg", "s_avg_cx.fq", "s_avg_cx.gr",
                              "s_avg_cx.iq", "s_avg_cx.sq"])
            r, G = read_gr(os.path.join(d, "s_avg_cx.gr"))
            np.testing.assert_allclose(G, res["gr"][1], rtol=1e-8, atol=1e-12)


class TestRpoly(unittest.TestCase):
    def test_porder_rule(self):
        q = np.arange(45, 1980) * 0.0111180       # 0.50..21.99
        self.assertAlmostEqual(ex.rpoly_porder(q, 1.2), 1.2 * (q[-1] - q[0]) / np.pi)

    def test_removes_exact_polynomial(self):
        q = np.arange(45, 1980) * 0.0111180
        sig = 0.5 * np.sin(4.0 * q) * np.exp(-0.05 * q)    # structure at r ≈ 4 Å
        poly = 0.3 * q - 0.04 * q ** 2 + 1e-3 * q ** 4     # no constant term
        P, porder = ex.rpoly_correction(q, sig + poly, 1.2)
        self.assertGreater(porder, 8)
        P0, _ = ex.rpoly_correction(q, sig, 1.2)
        np.testing.assert_allclose(P - P0, poly, atol=1e-8)   # linear in F: poly removed exactly

    def test_preserves_pair_peak_beyond_rpoly(self):
        # one Gaussian pair shell at r0 = 2.5 Å (σ = 0.07 Å), plus a slowly varying
        # error; rpoly 1.2 must remove the error and keep the 2.5 Å peak within 1 %
        dq = 0.0111180
        q = np.arange(45, 1980) * dq                     # qmin 0.5 .. qmaxinst 22
        r0, sig = 2.5, 0.07
        peak = 2.0 * np.sin(q * r0) * np.exp(-0.5 * (sig * q) ** 2)
        slow = 0.15 * q - 0.012 * q ** 2 + 2.5e-4 * q ** 3
        P, _ = ex.rpoly_correction(q, peak + slow, 1.2)
        keep = q <= 20 + 1e-9
        r, g_ref = ex.gr_from_fq(q[keep], peak[keep], 0, 10, 0.01)
        _r, g_cor = ex.gr_from_fq(q[keep], (peak + slow - P)[keep], 0, 10, 0.01)
        _r, g_raw = ex.gr_from_fq(q[keep], (peak + slow)[keep], 0, 10, 0.01)
        win = (r >= 2.3) & (r <= 2.7)
        h_ref, h_cor = g_ref[win].max(), g_cor[win].max()
        a_ref, a_cor = np.trapezoid(g_ref[win], r[win]), np.trapezoid(g_cor[win], r[win])
        self.assertAlmostEqual(h_cor / h_ref, 1.0, delta=0.01)
        self.assertAlmostEqual(a_cor / a_ref, 1.0, delta=0.01)
        self.assertAlmostEqual(r[win][np.argmax(g_cor[win])], r0, delta=0.011)
        # and the correction did something: without it the low-r region is badly off
        low = (r > 0.2) & (r < 1.0)
        self.assertLess(np.abs(g_cor - g_ref)[low].max(), 0.2 * np.abs(g_raw - g_ref)[low].max())

    @unittest.skipUnless(cu.HAS_XRAYLIB, "xraylib not installed")
    def test_reduce_fits_to_qmaxinst_and_truncates(self):
        q = np.arange(30, 2400) * 0.0111180
        t = cu.compton_terms(q, COMP, 74.465)
        I_s = (t["f2"] + t["C"]) * (1 + 0.02 * q / 26)       # a slow error the polynomial removes
        res = ex.explicit_reduce(q, I_s, COMP, energy_keV=74.465, qmax=18, qmaxinst=22, rpoly=1.2)
        info = res["info"]
        self.assertLessEqual(res["fq"][0][-1], 18 + 1e-9)
        self.assertAlmostEqual(info["qmaxinst"], 22, delta=0.012)
        self.assertAlmostEqual(info["porder"], 1.2 * (info["qmaxinst"] - 0.5) / np.pi, delta=0.02)
        self.assertLess(np.abs(res["fq"][1]).max(), 0.05)
        off = ex.explicit_reduce(q, I_s, COMP, energy_keV=74.465, qmax=18, qmaxinst=22, rpoly=None)
        self.assertIsNone(off["info"]["porder"])
        self.assertIn("rpoly = off", ex.format_cfg(off["info"], inputfile="a.chi"))


try:
    from diffpy.pdfgetx import PDFConfig, PDFGetter
    HAS_PDFGETX = True
except ImportError:
    HAS_PDFGETX = False


@unittest.skipUnless(HAS_PDFGETX, "pdfgetx not installed")
class TestRpolyMatchesPdfgetx(unittest.TestCase):
    def test_same_corrected_S(self):
        q = np.arange(30, 2000) * 0.0111180
        I = 1e4 * (np.exp(-q / 6) + 0.3) * (1 + 0.2 * np.sin(2.9 * q) * np.exp(-0.05 * q))
        for rpoly, qmax in ((1.2, 18), (0.9, 20), (1.0, 16)):
            with self.subTest(rpoly=rpoly, qmax=qmax):
                cfg = PDFConfig()
                cfg.dataformat, cfg.mode, cfg.composition = "QA", "xray", "C2H4O1"
                cfg.qmin, cfg.qmax, cfg.qmaxinst, cfg.rpoly = 0.5, qmax, 21, rpoly
                cfg.rmin, cfg.rmax, cfg.rstep = 0, 30, 0.01
                pg = PDFGetter(cfg)
                pg(q, I)
                tr = [t for t in pg.transformations if "RPoly" in type(t).__name__][0]
                x, y = np.asarray(tr.xin), np.asarray(tr.yin)
                P, porder = ex.rpoly_correction(x, x * (y - 1), rpoly)
                self.assertAlmostEqual(porder, tr.porder, places=9)
                mine = np.interp(np.asarray(tr.xout), x, y - P / x)
                np.testing.assert_allclose(mine, np.asarray(tr.yout), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
