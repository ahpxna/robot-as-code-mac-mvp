"""The whole teaching chain without hardware: simulated hand -> bytes on the wire -> motion -> robot."""
import unittest

from robotcode.config import load_task
from robotcode.match import Match
from robotcode.runtime import Simulation
from robotcode.skills import find_object
from robotcode.teach.__main__ import _bottle_task
from robotcode.teach.follow import Playback, Pupil
from robotcode.teach.leader import LeaderConfig
from robotcode.teach.lessons import Classroom
from robotcode.teach.library import HUMANOID_LIMITS, MOTIONS_DIR
from robotcode.teach.motion import RATE_HZ, Motion, fit_speed
from robotcode.teach.rover import pick_as_taught


class TeachRobots(unittest.TestCase):
    def test_humanoid_throws_a_punch_it_was_shown(self):
        room = Classroom(LeaderConfig.load(), seed=5)
        motion = fit_speed(room.teach("cross", demos=3), HUMANOID_LIMITS)
        pupils = {}

        def brain(corner, robot, *_, log=None):
            source = Playback(motion, 1 / RATE_HZ) if corner.name == "red" else None
            pupils[corner.name] = Pupil(corner, robot, source)
            return pupils[corner.name]

        match = Match({**load_task("boxing/exhibition"), "start": {"red": [-0.32, 0, 0], "blue": [0.32, 0, 180]}},
                      seed=1, verbose=False, brains={"red": brain, "blue": brain})
        while not pupils["red"].done and not pupils["red"].fallen and match.time < 10:
            match.step()
        self.assertTrue(pupils["red"].done)
        self.assertTrue([e for e in match.referee.events if e.attacker == "red"], "the punch reached nobody")

    def test_the_way_back_is_not_a_demonstration(self):
        demos = Classroom(LeaderConfig.load(), seed=6).demonstrate("zigzag", demos=2)
        self.assertEqual(len(demos), 2)
        for d in demos:
            self.assertGreater(d.channels["base_x"][-1], 0.7)

    def test_household_robot_repeats_a_taught_grasp_on_another_table(self):
        sim = Simulation(_bottle_task("side_table"), seed=3, verbose=False)
        sim.idle(0.5)
        sim.run("find", find_object(sim.stack, "red bottle"))
        result = sim.run("pick", pick_as_taught(sim.stack, Motion.from_json(MOTIONS_DIR / "pick_bottle.json"), "red bottle"))
        self.assertTrue(result.ok, result.message)
        self.assertGreater(sim.truth.object_position("red_bottle")[2], 0.3)
        sim.close()


if __name__ == "__main__":
    unittest.main()
