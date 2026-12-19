"""
Unit tests for utils/chi_meta_utils.py (synthetic files; no beamline data needed).
Run from the repo root:  python -m unittest discover tests
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import chi_meta_utils as cm  # noqa: E402
from utils.compton_utils import HC_KEV_A  # noqa: E402

AVG = """# Mean of repeated passes, combined by XraySA
# sample = S_dry
# method = mean of 2
# source_file_1 = S_dry_20261207-181158_a186e9_sum.chi
# source_file_2 = S_dry_20261207-223212_ec16ac_sum.chi
# polarization_factor = 0.99
# wavelength_A = 0.1665
# scale = 1.026524
# columns = x I
1.0 2.0
"""

YAML = """Measurement_time: 1796685118.7072415
Det_1_X: !!python/object/apply:collections.OrderedDict
- - - Det_1_X
    - timestamp: 1796684802.866278
      value: 330.8
ring_current:
  ring_current:
    timestamp: 1796685117.868101
    value: 500.10968577131666
sp_computed_exposure: {exp}
sp_num_frames: {frames}
"""


def _chi(q, I):
    return "# columns = x I\n" + "\n".join(f"{a:.8e} {b:.8e}" for a, b in zip(q, I)) + "\n"


class TestHeader(unittest.TestCase):
    def setUp(self):
        self.h = cm.parse_header(AVG)

    def test_energy(self):
        self.assertAlmostEqual(cm.energy_keV(self.h), HC_KEV_A / 0.1665)
        self.assertAlmostEqual(cm.energy_keV(self.h), 74.465, places=3)
        self.assertIsNone(cm.energy_keV({}))
        self.assertIsNone(cm.energy_keV({"wavelength_A": "none"}))

    def test_polarization(self):
        p = cm.polarization(self.h)
        self.assertTrue(p["applied"])
        self.assertEqual(p["factor"], 0.99)
        for h in ({"polarization_factor": "none"}, {}):
            p = cm.polarization(h)
            self.assertFalse(p["applied"])
            self.assertIsNone(p["factor"])

    def test_sources_and_scales(self):
        self.assertEqual(cm.pass_sources(self.h), ["S_dry_20261207-181158_a186e9_sum.chi",
                                                   "S_dry_20261207-223212_ec16ac_sum.chi"])
        sc = cm.pass_scales(self.h)
        self.assertEqual(len(sc), 1)
        self.assertEqual(sc[0]["pass"], 2)
        self.assertTrue(sc[0]["warn"])          # 2.65 % > 2 %
        self.assertFalse(cm.pass_scales({"scale_pass2": "1.01", "scale_pass3": "0.99"})[0]["warn"])
        self.assertEqual([d["pass"] for d in cm.pass_scales(
            {"scale_pass3": "1", "scale_pass2": "1"})], [2, 3])

    def test_header_stops_at_data(self):
        self.assertNotIn("late", cm.parse_header("# a = 1\n1 2\n# late = 3\n"))

    def test_run_uid(self):
        self.assertEqual(cm.run_uid("S_dry_20261207-181158_a186e9_sum.chi"), "a186e9")
        self.assertEqual(cm.run_uid("SPMA_GDMA_1_Cs_hydrated_20261207-181158_a186e9.yaml"),
                         "a186e9")
        self.assertEqual(cm.run_uid("X_20261207-211532_c108fd_pilatus-1_pos0.csv"), "c108fd")
        self.assertIsNone(cm.run_uid("S_dry_avg.chi"))


class TestRatio(unittest.TestCase):
    q = np.linspace(0.3, 25, 2000)

    def test_flat(self):
        I1 = 1 + np.exp(-(self.q - 2) ** 2)
        p = cm.ratio_profile(self.q, I1, 1.025 * I1)
        self.assertAlmostEqual(p["scale"], 1.025)
        self.assertTrue(p["flat"])
        self.assertIn("flat in Q", cm.describe_ratio(p))

    def test_water_peak_change(self):
        water = np.exp(-((self.q - 2) / 0.3) ** 2)
        I1 = 1 + water
        I2 = 1.02 * (1 + 0.9 * water)          # pass 2 lost 10 % of its water peak
        p = cm.ratio_profile(self.q, I1, I2)
        self.assertFalse(p["flat"])
        self.assertLess(p["deviation"]["water peak"], -0.03)
        self.assertIn("Q-dependent", cm.describe_ratio(p))


class TestFolders(unittest.TestCase):
    def test_pass_ratios_and_exposures(self):
        q = np.linspace(0.3, 25, 500)
        I1 = 1 + np.exp(-(q - 2) ** 2)
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "I_vs_q")
            os.makedirs(sub)
            with open(os.path.join(sub, "S_dry_20261207-181158_a186e9_sum.chi"), "w") as fh:
                fh.write(_chi(q, I1))
            with open(os.path.join(sub, "S_dry_20261207-223212_ec16ac_sum.chi"), "w") as fh:
                fh.write(_chi(q, 1.02 * I1))
            h = cm.parse_header(AVG)
            r = cm.pass_ratios(h, d)
            self.assertEqual(r["missing"], [])
            self.assertEqual(len(r["profiles"]), 1)
            self.assertAlmostEqual(r["profiles"][0]["scale"], 1.02, places=6)
            self.assertTrue(r["profiles"][0]["flat"])
            self.assertEqual(cm.pass_ratios(h, None)["profiles"], [])

            meta = os.path.join(d, "Data", "S_dry", "meta")
            os.makedirs(meta)
            with open(os.path.join(meta, "S_dry_20261207-181158_a186e9.yaml"), "w") as fh:
                fh.write(YAML.format(exp=300, frames=1))
            ex = cm.exposures(cm.pass_sources(h), os.path.join(d, "Data"))
            self.assertEqual(ex["passes"][0]["counts_time"], 300)
            self.assertAlmostEqual(ex["passes"][0]["ring_current"], 500.1097, places=3)
            self.assertIsNone(ex["passes"][1]["counts_time"])   # no yaml for pass 2
            self.assertIsNone(ex["norm"])                       # incomplete -> no norm
            with open(os.path.join(meta, "S_dry_20261207-223212_ec16ac.yaml"), "w") as fh:
                fh.write(YAML.format(exp=1.0, frames=10.0))
            # no cache clearing: a missing uid triggers a rescan
            ex = cm.exposures(cm.pass_sources(h), os.path.join(d, "Data"))
            self.assertAlmostEqual(ex["norm"], (300 + 10) / 2)
            self.assertIsNone(cm.exposures(cm.pass_sources(h), None)["norm"])


if __name__ == "__main__":
    unittest.main()
