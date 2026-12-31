import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from robotcode.teach import motion as mo


def paced(n, wobble):
    """0..1 at an uneven pace, like a person who hurries and hesitates."""
    u = np.linspace(0, 1, n)
    return u + wobble * np.sin(2 * math.pi * u) / (2 * math.pi)


def circle(n, wobble=0.0, r=0.4, part=1.0):
    a = 2 * math.pi * part * paced(n, wobble)
    return {"base_x": r * np.sin(a), "base_y": r * (1 - np.cos(a)), "base_yaw": a}


class MotionTest(unittest.TestCase):
    def test_learning_keeps_the_peak_of_a_punch(self):
        rng = np.random.default_rng(1)
        demos = []
        for n, w in ((120, 0.3), (100, -0.3), (110, 0.1), (140, 0.4), (95, -0.1)):
            x = 1.5 * np.exp(-((paced(n, w) - 0.4) / 0.12) ** 2) + rng.normal(0, 0.005, n)
            demos.append(mo.from_samples("punch", np.arange(n) / 100, {"L_elbow": x}))
        m = mo.learn("punch", demos)
        self.assertAlmostEqual(m.channels["L_elbow"].max(), 1.5, delta=0.05)
        plain = np.mean([mo.speed(d, len(d) / 110).channels["L_elbow"][:108] for d in demos], axis=0).max()
        self.assertLess(abs(m.channels["L_elbow"].max() - 1.5), 0.6 * abs(plain - 1.5))    # aligning pays off
        self.assertGreater(m.spread["L_elbow"], 0.0)

    def test_circle_closes(self):
        m = mo.learn("circle", [mo.Motion("c", circle(n, w)) for n, w in ((400, 0.2), (450, -0.2), (380, 0.0))])
        x, y = m.channels["base_x"], m.channels["base_y"]
        self.assertLess(math.hypot(x[-1], y[-1]), 0.02)
        np.testing.assert_allclose(np.hypot(x, y - 0.4), 0.4, rtol=0.03)

    def test_combining(self):
        quarter = mo.Motion("q", circle(100, part=0.25))
        half = mo.sequence("half", [quarter, quarter]).at(9)
        np.testing.assert_allclose([half[k] for k in mo.BASE], [0, 0.8, math.pi], atol=1e-6)
        arm = mo.Motion("arm", {"L_elbow": np.linspace(0, 1, 50)})
        both = mo.sequence("s", [mo.together("t", [quarter, arm]), arm])
        self.assertLess(np.abs(np.diff(both.channels["L_elbow"])).max(), 0.1)      # blended, no jump
        with self.assertRaisesRegex(ValueError, "L_elbow"):
            mo.together("clash", [arm, arm])

    def test_editing(self):
        m = mo.Motion("m", {"L_elbow": np.linspace(0, 1, 101), "hand_y": np.linspace(0, 1, 101)})
        twice = mo.mirror(mo.mirror(m))
        self.assertTrue(all(np.array_equal(twice.channels[k], m.channels[k]) for k in m.channels))
        self.assertAlmostEqual(mo.shift(m, {"hand_y": 0.2}, by=0.5).at(0.5)["hand_y"], 0.7)
        slow = mo.fit_speed(m, {"L_elbow": 0.5})
        self.assertAlmostEqual(np.abs(np.gradient(slow.channels["L_elbow"])).max() * 100, 0.5, delta=0.01)

    def test_file_and_raw_samples(self):
        m = mo.Motion("c", circle(300))
        with tempfile.TemporaryDirectory() as d:
            m.to_json(Path(d) / "c.json")
            back = mo.Motion.from_json(Path(d) / "c.json")
        for k in m.channels:
            np.testing.assert_allclose(back.channels[k], m.channels[k], atol=1e-3)
        t = np.sort(np.random.default_rng(0).uniform(0, 2, 200))
        x = np.sin(t)
        x[50:55] = np.nan
        got = mo.from_samples("s", t, {"L_elbow": x})
        self.assertAlmostEqual(got.at(1.0)["L_elbow"], math.sin(t[0] + 1.0), delta=0.02)
        x[50:120] = np.nan
        with self.assertRaisesRegex(ValueError, "L_elbow"):
            mo.from_samples("s", t, {"L_elbow": x})


if __name__ == "__main__":
    unittest.main()
