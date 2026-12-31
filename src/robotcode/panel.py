"""A control panel with buttons: start a robot, pause it, watch it again.

    python -m robotcode.panel          # or double-click panel.command

MuJoCo's window has no room for buttons of our own, so they are on a web page that only this computer
can open. Each button runs one of the usual commands in its own process and passes on "key presses".
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import secrets
import subprocess
import sys
import threading
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .config import ROOT
from .match import LAST_MATCH
from .replay import DOWN, KEYS_FROM_STDIN, LEAVE, LEFT, REPLAY, RIGHT, SPACE, UP
from .teach.library import names

KEYS = {"pause": SPACE, "replay": REPLAY, "leave": LEAVE, "back": LEFT, "forward": RIGHT, "slower": DOWN, "faster": UP}
MOTIONS = {"jab": "Đấm tay trước (jab)", "cross": "Đấm thẳng tay sau (cross)", "one_two": "Đấm một-hai",
           "circle": "Đi vòng tròn", "zigzag": "Đi xương cá", "circle_and_box": "Vòng tròn + đấm",
           "shadow_boxing": "Bài tập tổng hợp", "pick_bottle": "Gắp chai (robot giúp việc)"}
NOISE = re.compile(r"WARNING: ARB|getApplicationProperty|IMKCFRunLoop")
MAX_TASK = 300                          # characters of a typed instruction


def actions() -> list[tuple[str, list[tuple[str, str, list[str]]]]]:
    """Groups of buttons: (title, [(id, label, module and arguments)])."""
    ring = [("fight", "Đấu 1 hiệp", ["robotcode.match", "--rounds", "1"]),
            ("fight3", "Đấu 3 hiệp", ["robotcode.match", "--rounds", "3"])]
    if LAST_MATCH.exists():
        ring.append(("last", "Xem lại trận gần nhất", ["robotcode.match", "--replay"]))
    taught = [(f"motion:{n}", MOTIONS.get(n, n), ["robotcode.teach", "play", n]) for n in names()]
    taught.append(("mirror", "Làm theo tay người (giả lập)", ["robotcode.teach", "mirror", "--sim", "cross"]))
    return [("Võ đài", ring), ("Động tác đã dạy", taught),
            ("Robot nhện", [("spider", "Mở ra, đi, gập lại", ["robotcode.cli", "--scenario", "demo_spider"]),
                            ("logo", "Đi rồi gập thành logo", ["robotcode.cli", "--scenario", "spider_fold_in_office"]),
                            ("apple", "Tìm táo dưới gầm bàn", ["robotcode.cli", "--scenario", "spider_find_under_table"])]),
            ("Robot giúp việc", [("bottle", "Lấy chai nước cho tôi", [
                "robotcode.cli", "--task", "Đi vào phòng khách, tìm chai nước trên bàn, lấy nó rồi mang đến cho tao."]),
                                 ("kitchen", "Đi vào bếp", ["robotcode.cli", "--task", "Đi vào bếp"])])]


class Stage:
    """The one robot window that is open."""

    def __init__(self):
        self._lock = threading.RLock()
        self._process: subprocess.Popen | None = None
        self._last: tuple[str, list[str]] | None = None
        self.lines: deque[str] = deque(maxlen=200)

    def start(self, label: str, command: list[str]) -> None:
        with self._lock:
            self.stop()
            # macOS allows windows only in the main thread, which mjpython keeps free for them.
            python = Path(sys.executable).with_name("mjpython") if sys.platform == "darwin" else Path(sys.executable)
            process = subprocess.Popen(
                [str(python), "-m", *command], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "PYTHONUNBUFFERED": "1", KEYS_FROM_STDIN: "1"})
            self._process, self._last = process, (label, command)
            self.lines.clear()
            threading.Thread(target=self._read, args=(process,), daemon=True).start()

    def _read(self, process: subprocess.Popen) -> None:
        with process.stdout as stream:
            for line in stream:
                if line.strip() and not NOISE.search(line):
                    with self._lock:
                        if process is self._process:
                            self.lines.append(line.rstrip())

    def again(self) -> None:
        with self._lock:
            if self._last:
                self.start(*self._last)

    def press(self, code: int) -> None:
        with self._lock:
            if self.running:
                try:
                    self._process.stdin.write(f"{code}\n")
                    self._process.stdin.flush()
                except BrokenPipeError:
                    pass                        # the window was closed a moment ago

    def stop(self) -> None:
        with self._lock:
            if not self.running:
                return
            self._process.terminate()
            try:
                self._process.wait(5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def state(self) -> dict:
        with self._lock:
            return {"running": self.running, "label": self._last[0] if self._last else None,
                    "lines": list(self.lines)[-8:], "actions": [
                        {"title": title, "buttons": [{"id": i, "label": label} for i, label, _ in buttons]}
                        for title, buttons in actions()]}

    def do(self, wanted: str, text: str = "") -> None:
        if wanted in KEYS:
            self.press(KEYS[wanted])
        elif wanted == "stop":
            self.stop()
        elif wanted == "again":
            self.again()
        elif wanted == "task":
            text = text.strip()[:MAX_TASK]
            if not text:
                raise ValueError("chưa gõ lệnh")
            self.start(text, ["robotcode.cli", f"--task={text}"])
        else:
            found = [(label, command) for _, buttons in actions() for i, label, command in buttons if i == wanted]
            if not found:
                raise ValueError(f"không có nút {wanted!r}")
            label, command = found[0]
            if wanted.startswith("fight"):
                command = [*command, "--seed", str(random.randrange(1000))]
            self.start(label, command)


class Handler(BaseHTTPRequestHandler):
    stage: Stage
    key: str

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/" and secrets.compare_digest(parse_qs(url.query).get("key", [""])[0].encode(),
                                                    self.key.encode()):
            self._send(200, Path(__file__).with_name("panel.html").read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/state" and self._allowed():
            self._json(200, self.stage.state())
        else:
            self._json(403, {"error": "open the address printed in the terminal"})

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/do" or not self._allowed():
            return self._json(403, {"error": "not allowed"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 10_000:
                raise ValueError("invalid request length")
            body = json.loads(self.rfile.read(length))
            self.stage.do(str(body["do"]), str(body.get("text", "")))
        except (ValueError, KeyError, TypeError) as exc:
            return self._json(400, {"error": str(exc)})
        except OSError as exc:
            return self._json(500, {"error": str(exc)})
        self._json(200, self.stage.state())

    def _allowed(self) -> bool:
        """Only our own page knows the key; other web sites in the same browser do not."""
        return secrets.compare_digest(self.headers.get("X-Key", "").encode(), self.key.encode())

    def _json(self, status: int, value: dict) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def serve(port: int, stage: Stage) -> tuple[ThreadingHTTPServer, str]:
    key = secrets.token_urlsafe(16)
    handler = type("PanelHandler", (Handler,), {"stage": stage, "key": key})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server, f"http://127.0.0.1:{server.server_port}/?key={key}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="robotcode.panel", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=0, help="default: any free port")
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    args = parser.parse_args(argv)
    stage = Stage()
    server, url = serve(args.port, stage)
    print(f"Control panel: {url}\nCtrl+C ends it.", flush=True)
    try:
        if not args.no_browser:
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        stage.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
