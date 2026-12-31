"""Move a real robot: python -m robotcode.real <command>

    nudge ID            first test of a single servo: 10 degrees and back, weak and slow
    setup               once after building: centre the encoders, learn how the servos are mounted
    play NAME           do a taught or combined motion (python -m robotcode.teach list)
    mirror              follow the puppet live

--sim runs the same code against simulated motors. Keep a switch that cuts the motor power within reach:
Ctrl+C releases the motors too, but only while the computer and the cable work.
"""
from __future__ import annotations

import argparse
import math
import signal
import sys
import time

from ..config import ROOT, ConfigError
from ..teach.bus import (COUNTS_PER_TURN, GOAL_POSITION, MAX_ANGLE, MIN_ANGLE, ON, OPERATING_MODE,
                         TORQUE_ENABLE, TORQUE_LIMIT, BusError, FeetechBus, SerialTransport, find_ports)
from ..teach.follow import JOIN_ACCEL, JOINED, STALE_S
from ..teach.leader import Calibration, Leader, LeaderConfig
from ..teach.lessons import LESSONS, Classroom
from ..teach.library import load
from ..teach.motion import RATE_HZ, Motion
from .motors import DT, GENTLE, GRIPPER, Fault, Motors, RobotConfig, setup, switch_off
from .simulated import SimulatedMotors

NUDGE_DEG, NUDGE_TORQUE = 10, 200               # 200 = 20 % of the stall torque
HELD = 57                                       # counts (5 deg) behind: something holds the servo
TRANSITION_MARGIN = 1.5                         # s for pacing and bus delays


class Pace:
    """Keeps the control loop at its rate. After a hiccup it goes on from now instead of catching up."""

    def __init__(self, sleep=time.sleep, clock=time.monotonic):
        self._sleep, self._clock, self._next = sleep, clock, clock()

    def __call__(self) -> None:
        self._next = max(self._next + DT, self._clock())
        self._sleep(max(0.0, self._next - self._clock()))


class Report:
    """The worst of what the servos said on the way."""

    def __init__(self, motors: Motors):
        self.motors, self.lag, self.load, self.heat = motors, 0.0, 0.0, 0

    def note(self) -> None:
        m = self.motors
        self.lag = max(self.lag, max((abs(m.goal[j] - a) for j, a in m.measured.items()), default=0.0))
        self.load = max(self.load, max((abs(s.load) for s in m.states.values()), default=0.0))
        self.heat = max(self.heat, max((s.temperature for s in m.states.values()), default=0))

    def __str__(self) -> str:
        return f"at most {math.degrees(self.lag):.0f} deg behind, load {100 * self.load:.0f} %, {self.heat} C"


def check_time(clock, deadline: float, phase: str) -> None:
    if clock() >= deadline:
        raise Fault(f"stopped: {phase} timed out")


def go_to(motors: Motors, pose: dict[str, float], pace, report: Report, *,
          clock=time.monotonic, deadline=math.inf) -> None:
    until = min(deadline, clock() + motors.gentle_time(pose) + TRANSITION_MARGIN)
    while motors.error(pose, include_gripper=True) > 0.005:
        check_time(clock, until, "pose transition")
        motors.step(pose, GENTLE)
        report.note()
        pace()
    check_time(clock, until, "pose transition")


def perform(motors: Motors, motion: Motion, pace, *, clock=time.monotonic) -> Report:
    """Gently into the first pose, the motion, and gently back to hanging arms."""
    deadline = clock() + len(motion) * DT + 3 * (motors.gentle_time() + TRANSITION_MARGIN)
    report = Report(motors)
    go_to(motors, motors.to_joint(motion.at(0.0)), pace, report, clock=clock, deadline=deadline)
    end_of_motion = min(deadline, clock() + len(motion) * DT + TRANSITION_MARGIN)
    for k in range(len(motion)):
        check_time(clock, end_of_motion, "motion playback")
        motors.step(motors.to_joint(motion.at(k / RATE_HZ)))
        report.note()
        pace()
    check_time(clock, end_of_motion, "motion playback")
    go_to(motors, motors.to_joint(motion.at(motion.duration)), pace, report, clock=clock, deadline=deadline)
    go_to(motors, dict.fromkeys(motors.goal, 0.0), pace, report, clock=clock, deadline=deadline)
    return report


def follow(motors: Motors, leader, pace, clock=time.monotonic, finished=lambda: False) -> Report:
    """Copy the puppet. Without fresh readings the robot holds still and later gets back in step gently."""
    report, speed = Report(motors), GENTLE
    while not finished():
        now = clock()
        reading = leader.poll(now)
        if reading is None or reading.age > STALE_S:
            speed = GENTLE
            motors.step(None)
        else:
            wanted = motors.to_joint(reading.channels)
            speed = math.inf if motors.error(wanted) < JOINED else speed + JOIN_ACCEL * DT
            motors.step(wanted, speed)
        report.note()
        pace()
    go_to(motors, dict.fromkeys(motors.goal, 0.0), pace, report, clock=clock)
    return report


# ---- commands -------------------------------------------------------------------------------------
def open_port(port: str | None, option: str, baud: int) -> FeetechBus:
    ports = [port] if port else find_ports()
    if len(ports) != 1:
        raise BusError(f"found {len(ports)} USB serial ports {ports}; plug in the adapter or name it with {option}")
    return FeetechBus(SerialTransport(ports[0], baud))


def open_robot(args, config: RobotConfig) -> tuple[Motors, Pace]:
    if not args.sim:
        calibration = Calibration.load(config.calibration_file, "robotcode.real setup")
        return Motors(open_port(args.port, "--port", config.baud), config, calibration), Pace()
    robot = SimulatedMotors(config, seed=args.seed, drop=0.01, corrupt=0.01)
    bus = FeetechBus(robot)
    calibration = setup(bus, config, robot.by_hand)
    robot.by_hand(None)
    return Motors(bus, config, calibration, clock=lambda: robot.time), Pace(robot.sleep, lambda: robot.time)


def nudge(args, config: RobotConfig) -> None:
    i = args.id
    if args.sim:
        robot = SimulatedMotors(config, seed=args.seed)
        if i not in robot.shaft:
            raise ValueError(f"the simulated robot has servos {sorted(robot.shaft)}")
        bus, sleep = FeetechBus(robot), robot.sleep
    else:
        bus, sleep = open_port(args.port, "--port", config.baud), time.sleep
    try:
        switch_off(bus, [i])
        if bus.read(i, *OPERATING_MODE) != 0:
            raise BusError(f"servo {i} is not in position mode (register 33 must be 0)")
        start = bus.position(i)
        low, high = bus.read(i, *MIN_ANGLE), bus.read(i, *MAX_ANGLE)
        way = round(NUDGE_DEG * COUNTS_PER_TURN / 360) * (1 if start < (low + high) / 2 else -1)
        if not 0 <= low <= min(start, start + way) <= max(start, start + way) <= high < COUNTS_PER_TURN:
            raise ValueError(f"servo {i} is at {start}, too close to the ends of its range {low}..{high}; turn it by hand")
        print(f"servo {i} is at {start} counts; it will turn {NUDGE_DEG} deg and come back")
        bus.write(i, TORQUE_LIMIT[0], NUDGE_TORQUE, 2)
        bus.write(i, GOAL_POSITION[0], start, 2)
        bus.write(i, TORQUE_ENABLE[0], ON, 1)
        for goal in (start + way, start):
            here = min(max(bus.position(i), low), high)
            for k in range(1, 101):
                now = round(here + (goal - here) * k / 100)
                bus.write(i, GOAL_POSITION[0], now, 2)
                sleep(DT)
                if abs(bus.position(i) - now) > HELD:
                    raise Fault("the servo does not keep up: is something holding it, or is the supply too weak?")
            sleep(0.5)
            reached = bus.position(i)
            print(f"  goal {goal:5d}   reached {reached:5d}   off by {abs(goal - reached) * 360 / COUNTS_PER_TURN:.1f} deg")
        h = bus.health(i)
        print(f"  {h['voltage']:.1f} V, {h['temperature']} C")
    finally:
        switch_off(bus, [i])
    print("the motor obeys")


def set_up(args, config: RobotConfig) -> None:
    def pose(joint: str | None) -> None:
        if joint is None:
            input("The motors are off. Chest facing ahead, arms hanging straight down, gripper open. Hold it and press Enter ")
        else:
            input(f"{joint}: {config.positive[joint]}. Hold it and press Enter ")

    if args.sim:
        raise ValueError("--sim does the setup by itself")
    setup(open_port(args.port, "--port", config.baud), config, pose).save(config.calibration_file)
    print(f"saved {config.calibration_file.relative_to(ROOT)}")


def play(args, config: RobotConfig) -> None:
    motion = load(args.name, config.speed)
    joints = [j for j in motion.channels if j in config.servos]
    if "hand_x" in motion.channels:
        raise ValueError(f"{args.name!r} has Cartesian hand targets; this robot plays joint angles")
    if not joints:
        raise ValueError(f"{args.name!r} moves none of this robot's joints")
    left_out = [c for c in motion.channels if c not in joints]
    if left_out:
        print(f"this robot has no {', '.join(left_out)}: left out")
    motors, pace = open_robot(args, config)
    for joint in joints:
        values = motion.channels[joint]
        low, high = motors.channel_range(joint)
        outside = (values < low) | (values > high)
        if outside.any():
            if joint == GRIPPER:
                limits = f"{low:g}..{high:g}"
            else:
                limits = f"{math.degrees(low):g}..{math.degrees(high):g} deg"
            print(f"{joint}: clipping {outside.sum()}/{len(values)} samples to {limits}", flush=True)
    with motors.powered():
        print(f"{args.name}: {motion.duration:.1f} s", flush=True)
        report = perform(motors, motion, pace)
    print(f"done: {report}")


def mirror(args, config: RobotConfig) -> None:
    puppet = LeaderConfig.load(args.puppet)
    motors, pace = open_robot(args, config)
    if args.sim:
        leader = Classroom(puppet, seed=args.seed).lead(args.sim)
        finished = lambda: leader.finished
    else:
        if not (args.port and args.puppet_port):
            raise ValueError("two adapters are plugged in: name them with --port (robot) and --puppet-port")
        leader = Leader(open_port(args.puppet_port, "--puppet-port", puppet.baud), puppet,
                        Calibration.load(puppet.calibration_file))
        finished = lambda: False
    with motors.powered():
        print("following the puppet; Ctrl+C releases the motors", flush=True)
        report = follow(motors, leader, pace, finished=finished)
    print(f"done: {report}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="robotcode.real", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", default="desk", help="robot in followers/")
    parser.add_argument("--port", help="serial port of the robot's adapter (default: the only one found)")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, run, text: str):
        p = sub.add_parser(name, help=text)
        p.set_defaults(run=run, sim=False)
        p.add_argument("--seed", type=int, default=1, help="randomness of the simulation")
        return p

    p = command("nudge", nudge, "turn one servo 10 degrees and back")
    p.add_argument("id", type=int)
    p.add_argument("--sim", action="store_true")
    command("setup", set_up, "learn how the servos are mounted (once after building)")
    p = command("play", play, "do a taught or combined motion")
    p.add_argument("name")
    p.add_argument("--sim", action="store_true")
    p = command("mirror", mirror, "follow the puppet live")
    p.add_argument("--puppet", default="puppet", help="leader device in leaders/")
    p.add_argument("--puppet-port", help="serial port of the puppet's adapter")
    p.add_argument("--sim", choices=[n for n, (_, parts) in LESSONS.items() if parts != ["feet"]],
                   help="simulated person, puppet and robot")
    args = parser.parse_args(argv)

    def interrupt(*_):
        raise KeyboardInterrupt

    for name in ("SIGINT", "SIGTERM", "SIGHUP"):    # being killed or losing the terminal must release the motors, too
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupt)
    try:
        args.run(args, RobotConfig.load(args.robot))
        return 0
    except (BusError, ConfigError, Fault, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped, motors released")
        return 0


if __name__ == "__main__":
    sys.exit(main())
