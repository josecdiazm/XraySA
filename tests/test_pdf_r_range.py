"""PDF tab: rmin/rmax set only the G(r) plot range; saved .gr files always run 0 to max(30, rmax)."""
import os
import tempfile
import unittest
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import app  # noqa: F401,E402  (registers the callbacks)
from callbacks import callbacks_pdf as cb  # noqa: E402
from utils.pdf_utils import HAS_PDFGETX, PDFReductionError  # noqa: E402
from utils.compton_utils import HAS_XRAYLIB  # noqa: E402

Q = np.arange(0.3, 25.0, 0.01)
CHI = "\n".join(f"{q:.4f} {1000 * (1 + 0.3 * np.sin(2.2 * q) / q) * np.exp(-0.002 * q * q) + 200:.6f}"
                for q in Q)
SAMPLE = {"name": "synth.chi", "text": CHI}
# bgscale, qmax, qmaxinst, rpoly, qmin, rmin, rmax, rstep (the _PARAM_KEYS order)
PARAMS = [1.0, 20.0, 22.0, 1.2, 0.5, 1.0, 10.0, 0.01]
CARD = [12.0, 74.465, 2, None, None, []]                       # fit_lo, energy, n, sensor, mm, flat
EXPLICIT = ["explicit", 1.4, 1.2, [], [], None, None]          # mode, rho, t, bg_t, pol, threshold, meta
PDFGETX3 = ["pdfgetx3", 1.4, 1.2, [], [], None, None]


def _last_r(path):
    with open(path, encoding="utf-8") as fh:
        rows = [l.split() for l in fh if l.strip() and l.strip()[0] in "0123456789-."]
    return float(rows[0][0]), float(rows[-1][0])


class RSplit(unittest.TestCase):
    def test_split(self):
        full, rng = cb._r_split({"rmin": 1, "rmax": 10, "rstep": 0.01})
        self.assertEqual((full["rmin"], full["rmax"]), (0.0, 30.0))
        self.assertEqual(rng, (1.0, 10.0))
        full, _ = cb._r_split({"rmin": 0, "rmax": 50})
        self.assertEqual(full["rmax"], 50.0)
        for bad in ({"rmin": 5, "rmax": 2}, {"rmin": "", "rmax": 10}):
            with self.assertRaises(PDFReductionError):
                cb._r_split(bad)


@unittest.skipUnless(HAS_PDFGETX, "diffpy.pdfgetx not installed")
class SaveKeepsWholeRange(unittest.TestCase):
    def _save(self, explicit):
        with tempfile.TemporaryDirectory() as d:
            msg = cb.save_reduction(1, SAMPLE, None, "C2H4O", "QA", d, "s", *PARAMS, *CARD, *explicit)
            self.assertTrue(msg.startswith("✔"), msg)
            gr = [f for f in os.listdir(d) if f.endswith(".gr")]
            self.assertEqual(len(gr), 1)
            self.assertEqual(_last_r(os.path.join(d, gr[0])), (0.0, 30.0))
            self.assertIn("r 0–30 Å", msg)

    def test_pdfgetx3_mode(self):
        self._save(PDFGETX3)

    @unittest.skipUnless(HAS_XRAYLIB, "xraylib not installed")
    def test_explicit_mode(self):
        self._save(EXPLICIT)

    def test_plot_shows_only_the_range(self):
        for mode in ([PDFGETX3] + ([EXPLICIT] if HAS_XRAYLIB else [])):
            out = cb.update_reduction(SAMPLE, None, "C2H4O", "QA", [], *CARD, *mode, *PARAMS)
            fig = out[3]
            x = np.asarray(fig.data[0].x)
            self.assertAlmostEqual(x.min(), 1.0, places=6)
            self.assertAlmostEqual(x.max(), 10.0, places=6)
            self.assertEqual(list(fig.layout.xaxis.range), [1.0, 10.0])


if __name__ == "__main__":
    unittest.main()
