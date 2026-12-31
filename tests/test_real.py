"""A real robot's motors (simulated here down to the bytes): they follow, and they let go when something is wrong."""
import math
import unittest

from robotcode.real.__main__ import Pace, follow, perform
from robotcode.real.motors import Fault, Motors, RobotConfig, setup
from robotcode.real.simulated import SimulatedMotors
from robotcode.teach.bus import GOAL_POSITION, TORQUE_ENABLE, FeetechBus
from robotcode.teach.leader import Reading
from robotcode.teach.library import load


class RealRobotTests(unittest.TestCase):
    def setUp(self):
        self.config = RobotConfig.load("desk")
        self.robot = SimulatedMotors(self.config, seed=4, drop=0.01, corrupt=0.01)
        self.bus = FeetechBus(self.robot, retries=8)
        self.calibration = setup(self.bus, self.config, self.robot.by_hand)
        self.robot.by_hand(None)
        self.robot.fastest = dict.fromkeys(self.robot.fastest, 0.0)
        self.motors = Motors(self.bus, self.config, self.calibration, clock=lambda: self.robot.time)
        self.pace = Pace(self.robot.sleep, lambda: self.robot.time)

    def assert_released(self):
        self.assertFalse(any(self.robot.torque_on(i) for i in self.config.servos.values()))

    def test_follows_a_taught_motion_within_the_speed_limits(self):
        motion, seen = load("one_two", self.config.speed), []
        with self.motors.powered():
            pace = lambda: (self.pace(), seen.append({j: self.robot.angle(j) for j in self.config.servos}))
            perform(self.motors, motion, pace)
        for joint in ("R_elbow", "L_shoulder_pitch", "waist_yaw"):
            for extreme in (min, max):
                wanted = extreme(0.0, extreme(motion.channels[joint]))
                self.assertAlmostEqual(extreme(s[joint] for s in seen), wanted, delta=math.radians(6))
        for joint, limit in self.config.speed.items():
            self.assertLess(self.robot.fastest[joint], 1.25 * limit, joint)
        self.assert_released()

    def test_stops_when_something_is_wrong(self):
        def block():
            self.robot.stops["R_elbow"] = (0.0, 0.5)

        troubles = {"R_elbow .* blocked": block, "(?s)L_elbow .* does not answer.*CUT THE POWER": lambda: self.robot.dead.add("L_elbow"),
                    "waist_yaw .* too hot": lambda: self.robot.heat("waist_yaw", 65)}
        for message, trouble in troubles.items():
            with self.subTest(message):
                self.setUp()
                start = [None]

                def pace():
                    self.pace()
                    if self.robot.angle("R_elbow") > 0.4 and start[0] is None:
                        trouble()
                        start[0] = self.robot.time
                with self.assertRaisesRegex(Fault, message):
                    with self.motors.powered():
                        perform(self.motors, load("one_two", self.config.speed), pace)
                self.assertLess(self.robot.time - start[0], 1.5)
                self.robot.dead.clear()
                self.assert_released()

    def test_ctrl_c_releases_the_motors(self):
        def pace():
            self.pace()
            if self.robot.angle("R_elbow") > 0.4:
                raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt), self.motors.powered():
            perform(self.motors, load("one_two", self.config.speed), pace)
        self.assert_released()

    def test_switching_on_does_not_move_anything(self):
        for i in self.config.servos.values():       # goals left over from yesterday
            self.robot._memory[i][GOAL_POSITION[0]:GOAL_POSITION[0] + 2] = (3000).to_bytes(2, "little")
            self.robot._memory[i][TORQUE_ENABLE[0]] = 0
        with self.motors.powered():
            self.robot.sleep(0.2)
            self.assertLess(max(abs(self.robot.angle(j)) for j in self.config.servos), math.radians(1))
        self.robot.shaft[4] += self.robot.direction["R_elbow"] * -400       # elbow bent backwards by 35 degrees
        with self.assertRaisesRegex(Fault, "by hand"), self.motors.powered():
            pass
        self.assert_released()

    def test_holds_still_while_the_puppet_is_silent(self):
        class Puppet:
            ticks = 0

            def poll(self, now):
                self.ticks += 1
                silent = self.ticks > 100
                return Reading({"R_elbow": 1.5}, 1.0 if silent else 0.0)
        puppet, seen = Puppet(), []
        pace = lambda: (self.pace(), seen.append(self.robot.angle("R_elbow")))
        with self.motors.powered():
            follow(self.motors, puppet, pace, lambda: self.robot.time, lambda: puppet.ticks >= 300)
        self.assertGreater(seen[100], 0.3)
        self.assertLess(abs(seen[298] - seen[130]), 0.01)
        self.assert_released()


if __name__ == "__main__":
    unittest.main()
