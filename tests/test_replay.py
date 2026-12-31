import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from robotcode.replay import ENTER, LEFT, SPACE, Recording, ReplayControls

BALL = """<mujoco><option timestep="0.002"/><worldbody><geom type="plane" size="1 1 .1"/>
<body pos="0 0 2"><freejoint/><geom size=".1"/></body></worldbody></mujoco>"""


class FakeViewer:
    """Presses keys at given frames and remembers the replay times shown."""

    def __init__(self, data, controls, keys):
        self.data, self.controls, self.keys, self.shown = data, controls, keys, []

    def is_running(self):
        return True

    def set_texts(self, texts):
        self.texts = texts

    def sync(self):
        for code in self.keys.get(len(self.shown), ()):
            self.controls.key(code)
        self.shown.append(self.data.time)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string(BALL)
        self.data = mujoco.MjData(self.model)
        self.rec = Recording(self.model, meta={"seed": 3})
        for tick in range(301):
            self.rec.capture(self.data, f"tick {tick}")
            if tick < 300:
                mujoco.mj_step(self.model, self.data, 5)

    def test_record_and_file(self):
        self.assertAlmostEqual(len(self.rec), 180, delta=4)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sub" / "last.npz"
            self.rec.save(path)
            back = Recording.load(path, self.model)
            self.assertEqual(Recording.read_meta(path), {"seed": 3})
            with self.assertRaisesRegex(ValueError, "another model"):
                Recording.load(path, mujoco.MjModel.from_xml_string("<mujoco/>"))
        np.testing.assert_array_equal(back.times, self.rec.times)
        self.assertEqual(back.caption(5), self.rec.caption(5))

    def test_replay_and_return_to_the_live_state(self):
        clock = [0.0]
        controls = ReplayControls(lambda: clock[0], lambda s: clock.__setitem__(0, clock[0] + s))
        # Real time for 2.5 s, pause, one jump back while paused, then leave.
        viewer = FakeViewer(self.data, controls, {150: [SPACE], 160: [LEFT], 170: [ENTER]})
        live = self.data.time, self.data.qpos.copy(), self.data.qvel.copy()
        controls.play(viewer, self.model, self.data, self.rec)
        self.assertAlmostEqual(viewer.shown[150], 2.5, delta=0.05)
        self.assertEqual(viewer.shown[152], viewer.shown[159])
        self.assertAlmostEqual(viewer.shown[165], viewer.shown[155] - 2.0, delta=0.03)
        self.assertEqual(self.data.time, live[0])
        np.testing.assert_array_equal(self.data.qpos, live[1])
        np.testing.assert_array_equal(self.data.qvel, live[2])


if __name__ == "__main__":
    unittest.main()
