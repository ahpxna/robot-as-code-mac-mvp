"""Teach robots by hand: python -m robotcode.teach <command> (mjpython on a Mac when a window opens).

    scan, set-id, calibrate, monitor        set up the puppet
    record, grasp                           teach a motion; several demonstrations become one
    mirror                                  the robot follows the puppet live
    list, play                              what has been taught, and the robot doing it

--sim replaces the puppet and the hand that moves it with a simulation, so everything runs without hardware.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from ..config import ROOT, ConfigError, load_task
from .bus import COUNTS_PER_TURN, BusError, FeetechBus, SerialTransport, find_ports
from .follow import Live, Playback, Pupil
from .leader import ARMS, HAND, Calibration, Leader, LeaderConfig, calibrate
from .lessons import LESSONS, Classroom, teach_grasp
from .library import HUMANOID_LIMITS, MOTIONS_DIR, load, names
from .motion import BASE, RATE_HZ, Motion, learn
from .record import PARTS, Recorder, channels_of
from .rover import HandLesson, copy_hand, drive_path, learn_grasp, pick_as_taught, stand_before

DEMOS_DIR = ROOT / "build" / "teach"
ROVER_LIMITS = {"base": 0.2, "base_yaw": 1.0}
TABLES = ("coffee_table", "side_table")
SAY = {"settle": "hold still ...", "ready": "ready: move now, then hold still", "moving": "recording",
       "return": "go back to the pose you started from"}


# ---- the puppet ----------------------------------------------------------------------------------
def open_bus(args, config: LeaderConfig) -> FeetechBus:
    ports = [args.port] if args.port else find_ports()
    if len(ports) != 1:
        raise BusError(f"found {len(ports)} USB serial ports {ports}; plug in the servo adapter or name it with --port")
    return FeetechBus(SerialTransport(ports[0], config.baud))


def open_leader(args, config: LeaderConfig, needs: tuple[str, ...] = ()) -> Leader:
    missing = [c for c in needs if c not in config.provides]
    if missing:
        raise ValueError(f"this puppet has no servos yet for {', '.join(missing)}")
    calibration = Calibration.load(config.calibration_file)
    return Leader(open_bus(args, config), config, calibration)


def scan(args, config: LeaderConfig) -> None:
    bus = open_bus(args, config)
    joint = {i: j for j, i in config.servos.items()}
    found = bus.scan()
    for servo, counts in bus.positions(found).items():
        h = bus.health(servo)
        print(f"ID {servo:3d}  {joint.get(servo, 'not in the config'):18s} {counts:5d} counts = "
              f"{counts * 360 / COUNTS_PER_TURN:6.1f} deg   {h['voltage']:.1f} V   {h['temperature']} C")
    missing = [f"{j} (ID {i})" for j, i in config.servos.items() if i not in found]
    print(f"{len(found)} servos found" + (f"; missing: {', '.join(missing)}" if missing else ""))


def set_id(args, config: LeaderConfig) -> None:
    bus = open_bus(args, config)
    found = bus.scan()
    if len(found) != 1:
        raise BusError(f"connect exactly one servo to give it an ID; found {found or 'none'}")
    bus.set_id(found[0], args.id)
    joint = {i: j for j, i in config.servos.items()}.get(args.id, "not in the config")
    print(f"servo {found[0]} is now ID {args.id} ({joint}). Label it before you unplug it.")


def calibrate_puppet(args, config: LeaderConfig) -> None:
    def pose(joint: str | None) -> None:
        if joint is None:
            input("Calibration pose: chest facing ahead, both arms hanging straight down, trigger released,\n"
                  "first table link straight ahead, second link square to the left. Hold it and press Enter ")
        else:
            input(f"{joint}: {config.positive[joint]}. Hold it and press Enter ")

    calibrate(open_bus(args, config), config, pose).save(config.calibration_file)
    print(f"saved {config.calibration_file.relative_to(ROOT)}")


def monitor(args, config: LeaderConfig) -> None:
    leader = open_leader(args, config)
    asked = complete = 0
    while True:
        for _ in range(10):
            reading = leader.poll(time.monotonic())
            asked += 1
            complete += reading is not None and reading.age == 0.0
            time.sleep(0.02)
        if reading is None:
            print("no complete reading yet; try: python -m robotcode.teach scan")
            continue
        joints = "  ".join(f"{j} {np.degrees(a):4.0f}" for j, a in leader.angles().items())
        rest = "  ".join(f"{k} {v:.2f}" for k, v in reading.channels.items() if k not in ARMS)
        print(f"{joints}  | {rest}  | {100 * complete / asked:.0f} % complete", flush=True)


# ---- teaching ----------------------------------------------------------------------------------
def save(motion: Motion, demos: list[Motion]) -> None:
    raw = DEMOS_DIR / motion.name
    raw.mkdir(parents=True, exist_ok=True)
    for old in raw.glob("demo*.json"):
        old.unlink()
    for i, d in enumerate(demos, start=1):
        d.to_json(raw / f"demo{i}.json")
    MOTIONS_DIR.mkdir(exist_ok=True)
    path = MOTIONS_DIR / f"{motion.name}.json"
    motion.to_json(path)
    print(f"learned {motion.name!r} from {len(demos)} demonstrations: {motion.duration:.1f} s, "
          f"saved {path.relative_to(ROOT)}")
    unsteady = {k: v for k, v in motion.spread.items() if v > 0.15}
    if unsteady:
        print("these differed a lot between demonstrations (radians or metres): "
              + ", ".join(f"{k} {v:.2f}" for k, v in unsteady.items()))


def record(args, config: LeaderConfig) -> None:
    if args.sim:
        if args.name not in LESSONS:
            raise ValueError(f"the simulated person knows {', '.join(LESSONS)}")
        demos = Classroom(config, seed=args.seed).demonstrate(args.name, args.demos)
    else:
        keys = channels_of(args.parts)
        leader, recorder, state = open_leader(args, config, keys), Recorder(args.name, keys), None
        print(f"Show it {args.demos} times. Hold still between two demonstrations and start each one from the same pose.")
        while len(recorder.demos) < args.demos:
            now = time.monotonic()
            new = recorder.add(now, leader.poll(now))
            if new != state:
                state = new
                print(f"\a{len(recorder.demos)}/{args.demos}  {SAY[state]}", flush=True)
            time.sleep(max(0.0, 1 / RATE_HZ - (time.monotonic() - now)))
        demos = recorder.demos
    save(learn(args.name, demos), demos)


def _bottle_task(table: str) -> dict:
    return {"name": "teach_grasp", "world": "apartment", "robot": "helper_rover",
            "robot_start": {"pose": [2.7, 1.75, 0.0], "jitter": [0.08, 0.08, 0.25]},
            "objects": [{"name": "red_bottle", "type": "bottle", "color": "red", "support": table}]}


def grasp(args, config: LeaderConfig) -> None:
    """The robot drives to a bottle that stands somewhere else every time; the person does the rest."""
    from ..runtime import Simulation
    from ..skills import find_object

    demos: list[Motion] = []
    room = Classroom(config, seed=args.seed) if args.sim else None
    leader = None if args.sim else open_leader(args, config, HAND)
    for attempt in range(1, 2 * args.demos + 1):
        sim = Simulation(_bottle_task(TABLES[0]), seed=args.seed + attempt, verbose=False,
                         viewer=not args.headless, realtime=not args.headless)
        if room is not None:
            demo, held = teach_grasp(room, sim, "red bottle")
        else:
            sim.idle(0.5)
            sim.run("find", find_object(sim.stack, "red bottle"))
            sim.run("approach", stand_before(sim.stack, "red bottle"))
            print("\aYour turn: lead the gripper to the bottle, squeeze, lift, pull back, hold still.", flush=True)
            demo = sim.run("lesson", copy_hand(sim.stack, HandLesson(leader), "red bottle"))
            held = sim.stack.gripper.check().holding
        sim.close()
        if demo is None:
            return
        print(f"demonstration {attempt}: {'got it' if held else 'missed the bottle, not used'}", flush=True)
        if held:
            demos.append(demo)
        if len(demos) == args.demos:
            break
    if not demos:
        raise ValueError("no demonstration picked the bottle up")
    save(learn_grasp(args.name, demos), demos)


# ---- robots -----------------------------------------------------------------------------------------
def on_stage(args, title: str, source, *, moves_feet: bool, finished=lambda: False) -> bool:
    """The humanoid follows `source`; a sparring dummy stands in reach, or aside when the feet move."""
    from ..match import Match

    start = {"red": [-0.9, -0.4, 0], "blue": [1.4, 1.4, -135]} if moves_feet else {"red": [-0.32, 0, 0], "blue": [0.32, 0, 180]}
    pupils: dict[str, Pupil] = {}

    def brain(corner, robot, _colour, _style, _seed, log=None):
        pupils[corner.name] = Pupil(corner, robot, source if corner.name == "red" else None, log=log)
        return pupils[corner.name]

    watch = not (args.headless or args.video)
    match = Match({**load_task("boxing/exhibition"), "start": start}, seed=args.seed, viewer=watch, realtime=watch,
                  brains={"red": brain, "blue": brain}, headline=lambda: title)
    if moves_feet:
        match.watched = ["red"]
    if args.video:
        match.record(args.video, size=(1280, 720))
    red = pupils["red"]
    while not (red.done or red.fallen or source.stuck or finished()) and match.step():
        pass
    if watch:
        match.replay.linger(match.viewer, *title)
    match.close()
    print("the robot fell" if red.fallen else "the feet are stuck, gave up" if source.stuck else "done")
    return not (red.fallen or source.stuck)


def mirror(args, config: LeaderConfig) -> bool:
    if args.sim:
        lead = Classroom(config, seed=args.seed).lead(args.sim)
        return on_stage(args, ("LIVE", f"simulated person: {args.sim}"), Live(lead),
                        moves_feet=LESSONS[args.sim][1] == ["feet"], finished=lambda: lead.finished)
    return on_stage(args, ("LIVE", "following the puppet"), Live(open_leader(args, config)),
                    moves_feet=BASE[0] in config.provides)


def play(args, config: LeaderConfig) -> bool:
    is_grasp = (MOTIONS_DIR / f"{args.name}.json").exists() and "hand_x" in Motion.from_json(
        MOTIONS_DIR / f"{args.name}.json").channels
    if is_grasp or args.robot == "helper_rover":
        return play_on_rover(args, is_grasp)
    motion = load(args.name, HUMANOID_LIMITS)
    return on_stage(args, (args.name, f"{motion.duration:.0f} s, taught by hand"), Playback(motion, 1 / RATE_HZ),
                    moves_feet=BASE[0] in motion.channels)


def play_on_rover(args, is_grasp: bool) -> bool:
    from ..runtime import Simulation
    from ..skills import find_object

    if args.video:
        raise ValueError("--video works with the humanoid only")
    motion = load(args.name, ROVER_LIMITS)
    task = _bottle_task(args.table) if is_grasp else {**_bottle_task(args.table), "robot_start": {"pose": [1.0, 2.0, 0.0]}}
    sim = Simulation(task, seed=args.seed, viewer=not args.headless, realtime=not args.headless)
    sim.idle(0.5)
    if is_grasp:
        sim.run("find", find_object(sim.stack, "red bottle"))
        result = sim.run("pick", pick_as_taught(sim.stack, motion, "red bottle"))
        ok = result is not None and result.ok
        print(result.message if result is not None else "stopped")
    elif BASE[0] in motion.channels:
        worst = sim.run("drive", drive_path(sim.stack, motion))
        ok = worst is not None
        print(f"drove {args.name!r}, at most {100 * worst:.1f} cm beside the path" if ok else "something is in the way, stopped")
    else:
        raise ValueError(f"{args.name!r} moves neither the feet nor the hand; the household robot has no such arms")
    if sim.viewer is not None:
        sim.replay.linger(sim.viewer, args.name, "taught by hand")
    sim.close()
    return ok


def list_motions(args, config: LeaderConfig) -> None:
    for name in names():
        m = load(name, {})
        parts = [p for p, keys in PARTS.items() if p != "arms" and set(keys) <= set(m.channels)]
        kind = "taught" if (MOTIONS_DIR / f"{name}.json").exists() else "combined"
        print(f"{name:18s} {kind:9s} {m.duration:5.1f} s  {', '.join(parts)}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="robotcode.teach", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--puppet", default="puppet", help="leader device in leaders/")
    parser.add_argument("--port", help="serial port of the servo adapter (default: the only one found)")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, run, text: str, *, robot: bool = False):
        p = sub.add_parser(name, help=text)
        p.set_defaults(run=run)
        if robot:
            p.add_argument("--headless", action="store_true", help="no window")
            p.add_argument("--video", help="write an .mp4 instead of opening a window (humanoid)")
        p.add_argument("--seed", type=int, default=1, help="randomness of the simulation")
        return p

    command("scan", scan, "list the servos on the wire")
    command("set-id", set_id, "give the one connected servo its ID").add_argument("id", type=int)
    command("calibrate", calibrate_puppet, "learn how the servos are mounted (once after building)")
    command("monitor", monitor, "print what the puppet reports; Ctrl+C stops")
    p = command("record", record, "teach arms, waist or feet by showing it several times")
    p.add_argument("name")
    p.add_argument("--demos", type=int, default=5)
    p.add_argument("--parts", nargs="+", default=["arms"], choices=list(PARTS), help="what this motion moves")
    p.add_argument("--sim", action="store_true", help=f"let the simulated person show it ({', '.join(LESSONS)})")
    p = command("grasp", grasp, "teach the household robot to pick up a bottle", robot=True)
    p.add_argument("name")
    p.add_argument("--demos", type=int, default=5)
    p.add_argument("--sim", action="store_true", help="let the simulated person show it")
    p = command("mirror", mirror, "the humanoid follows the puppet live", robot=True)
    p.add_argument("--sim", choices=list(LESSONS), help="let the simulated person lead")
    p = command("play", play, "let the robot do a taught or combined motion", robot=True)
    p.add_argument("name")
    p.add_argument("--robot", choices=("humanoid_boxer", "helper_rover"), help="default: whichever has the limbs for it")
    p.add_argument("--table", choices=TABLES, default=TABLES[1], help="where the bottle stands (grasps)")
    command("list", list_motions, "show the motion library")

    args = parser.parse_args(argv)
    try:
        return 0 if args.run(args, LeaderConfig.load(args.puppet)) in (None, True) else 1
    except (BusError, ConfigError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
