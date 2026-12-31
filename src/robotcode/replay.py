"""Record a simulation and replay it inside MuJoCo's passive viewer: pause, jump, slow motion."""
from __future__ import annotations

import copy
import json
import math
import os
import queue
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

ENTER, SPACE, RIGHT, LEFT, DOWN, UP = 257, 32, 262, 263, 264, 265     # GLFW codes; the viewer uses the letters
REPLAY, LEAVE = -1, -2                  # Enter does both; the buttons of robotcode.panel say which one they mean
KEYS_FROM_STDIN = "ROBOTCODE_KEYS_FROM_STDIN"       # environment variable: another program presses the keys


class Recording:
    """Poses of everything that moves, at a fixed frame rate."""

    def __init__(self, model, *, fps: float = 60.0, meta: dict | None = None):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("replay frame rate must be finite and positive")
        self.fps = fps
        self.meta = meta or {}
        self._tolerance = 0.5 * model.opt.timestep
        self._next = -np.inf
        self._times: list[float] = []
        self._qpos: list[np.ndarray] = []
        self._mocap: list[np.ndarray] = []
        self._captions: list[str] = []

    def capture(self, data, caption: str = "") -> None:
        """Call every control tick; stores a frame each 1/fps of simulated time."""
        if data.time < self._next - self._tolerance:
            return
        period = 1.0 / self.fps
        self._next = self._next + period if self._next + period > data.time else data.time + period
        self._times.append(float(data.time))
        self._qpos.append(data.qpos.astype(np.float32))
        self._mocap.append(np.hstack([data.mocap_pos, data.mocap_quat]).astype(np.float32))
        self._captions.append(caption)

    def __len__(self) -> int:
        return len(self._times)

    @property
    def times(self) -> np.ndarray:
        return np.array(self._times)

    @property
    def duration(self) -> float:
        return self._times[-1] - self._times[0] if self._times else 0.0

    def caption(self, index: int) -> str:
        return self._captions[index]

    def show(self, data, model, index: int) -> None:
        """Put the recorded poses into `data`."""
        import mujoco

        data.time = self._times[index]
        data.qpos[:] = self._qpos[index]
        if model.nmocap:
            data.mocap_pos[:], data.mocap_quat[:] = self._mocap[index][:, :3], self._mocap[index][:, 3:]
        mujoco.mj_forward(model, data)

    def save(self, path: str | Path) -> None:
        if not self._times:
            raise ValueError("nothing has been recorded")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            np.savez_compressed(fh, times=self.times, qpos=np.stack(self._qpos), mocap=np.stack(self._mocap),
                                fps=self.fps, captions=json.dumps(self._captions), meta=json.dumps(self.meta))

    @staticmethod
    def read_meta(path: str | Path) -> dict:
        """What the recording was made of, to build the matching model before loading it."""
        with np.load(path, allow_pickle=False) as f:
            return json.loads(str(f["meta"]))

    @classmethod
    def load(cls, path: str | Path, model) -> Recording:
        with np.load(path, allow_pickle=False) as f:
            rec = cls(model, fps=float(f["fps"]), meta=json.loads(str(f["meta"])))
            times, qpos, mocap = f["times"], f["qpos"], f["mocap"]
            captions = json.loads(str(f["captions"]))
            if times.ndim != 1 or not times.size or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
                raise ValueError(f"{path}: invalid replay timestamps")
            n = times.size
            if qpos.shape[1:] != (model.nq,) or mocap.shape[1:] != (model.nmocap, 7):
                raise ValueError(f"{path}: recorded with another model or invalid pose dimensions")
            if qpos.shape[0] != n or mocap.shape[0] != n:
                raise ValueError(f"{path}: replay poses do not match the frame count")
            if not np.isfinite(qpos).all() or not np.isfinite(mocap).all():
                raise ValueError(f"{path}: non-finite replay poses")
            if not isinstance(captions, list) or len(captions) != n or not all(isinstance(c, str) for c in captions):
                raise ValueError(f"{path}: invalid replay captions")
            rec._times = times.tolist()
            rec._qpos, rec._mocap = list(qpos), list(mocap)
            rec._captions = captions
        return rec


class ReplayControls:
    """Keys of the viewer window. Pass `key` as the viewer's key_callback."""

    SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)

    def __init__(self, clock: Callable[[], float] = time.perf_counter, sleep: Callable[[float], None] = time.sleep):
        self._keys: queue.SimpleQueue[int] = queue.SimpleQueue()
        self._clock, self._sleep = clock, sleep
        if os.environ.get(KEYS_FROM_STDIN):
            threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        for line in sys.stdin:
            try:
                code = int(line)
            except ValueError:
                continue
            self.key(code)

    def key(self, code: int) -> None:
        self._keys.put(code)                    # the viewer calls this from its own thread

    def pressed(self) -> list[int]:
        """The keys since the last call."""
        keys = []
        while not self._keys.empty():
            keys.append(self._keys.get())
        return keys

    def play(self, viewer, model, data, recording: Recording, *, start: float | None = None,
             title: str = "REPLAY", on_frame: Callable[[], None] | None = None) -> None:
        """Show the recording until the user presses Enter or closes the window, then put the live state
        back. `on_frame` runs before each frame is drawn (e.g. to aim the camera)."""
        import mujoco

        if not len(recording):
            return
        live = copy.copy(data)
        try:
            self._loop(viewer, model, data, recording, start, title, on_frame)
        finally:
            mujoco.mj_copyData(data, model, live)
            if viewer.is_running():
                viewer.sync()

    def _loop(self, viewer, model, data, recording: Recording, start: float | None, title: str,
              on_frame: Callable[[], None] | None) -> None:
        times = recording.times
        begin, end = float(times[0]), float(times[-1])
        start = begin if start is None else min(max(start, begin), end)
        t, playing, speed = start, True, self.SPEEDS.index(1.0)
        before = self._clock()
        while viewer.is_running():
            now = self._clock()
            if playing:
                t = min(t + (now - before) * self.SPEEDS[speed], end)
                playing = t < end
            before = now
            for code in self.pressed():
                if code in (ENTER, LEAVE):
                    return
                if code == REPLAY:
                    t, playing = start, True
                if code == SPACE:
                    if not playing and t >= end:
                        t = start
                    playing = not playing
                elif code in (LEFT, RIGHT):
                    t = min(max(t + (2.0 if code == RIGHT else -2.0), begin), end)
                elif code in (UP, DOWN):
                    speed = min(max(speed + (1 if code == UP else -1), 0), len(self.SPEEDS) - 1)
            index = int(np.clip(np.searchsorted(times, t), 1, max(1, len(times) - 1)))
            index -= int(len(times) == 1 or t - times[index - 1] < times[index] - t)
            recording.show(data, model, index)
            if on_frame:
                on_frame()
            self._overlay(viewer, title, recording.caption(index), t - begin, end - begin, self.SPEEDS[speed], playing)
            viewer.sync()
            self._sleep(1 / 60 if playing else 1 / 30)

    @staticmethod
    def _overlay(viewer, title: str, caption: str, t: float, total: float, speed: float, playing: bool) -> None:
        import mujoco

        state = f"x{speed:g}" if playing else "paused"
        viewer.set_texts([
            (None, mujoco.mjtGridPos.mjGRID_TOPLEFT, f"{title}  {state}", caption),
            (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "Time\nSpace\nLeft / Right\nUp / Down\nEnter",
             f"{t:.1f} / {total:.1f} s\npause / play\nback / forward 2 s\nfaster / slower\nleave the replay")])


class LiveReplay:
    """Records a running simulation; Enter in the viewer window shows it again, Space holds it."""

    LAST_S = 8.0

    def __init__(self, model, data, *, meta: dict | None = None, on_frame: Callable[[], None] | None = None):
        self.model, self.data = model, data
        self.recording = Recording(model, meta=meta)
        self._controls = ReplayControls()
        self._on_frame = on_frame
        self.key = self._controls.key                   # the viewer's key_callback

    def capture(self, caption: str = "") -> None:
        self.recording.capture(self.data, caption)

    def offer(self, viewer) -> bool:
        """Show the last seconds, or hold the simulation, if the user asked for it. True if so: real
        time went on meanwhile."""
        keys = self._controls.pressed()
        if SPACE in keys:
            keys = self._hold(viewer)
        elif not {ENTER, REPLAY} & set(keys):
            return False
        if {ENTER, REPLAY} & set(keys):
            self._play(viewer, self.data.time - self.LAST_S)
        return True

    def _hold(self, viewer) -> list[int]:
        """Wait until the user goes on or asks for the replay; returns those keys."""
        import mujoco

        while viewer.is_running():
            keys = self._controls.pressed()
            if {SPACE, ENTER, REPLAY} & set(keys):
                return keys
            viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, "PAUSED\nSpace\nEnter", "\ngo on\nreplay"))
            viewer.sync()
            time.sleep(0.05)
        return []

    def linger(self, viewer, title: str, text: str) -> None:
        """Keep the window open after the end; Enter shows the whole recording."""
        import mujoco

        while viewer.is_running():
            if {ENTER, REPLAY} & set(self._controls.pressed()):
                self._play(viewer, None)
                if not viewer.is_running():
                    return
            viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, f"{title}\nEnter", f"{text}\nreplay everything"))
            viewer.sync()
            time.sleep(0.05)

    def _play(self, viewer, start: float | None) -> None:
        self._controls.play(viewer, self.model, self.data, self.recording, start=start, on_frame=self._on_frame)
