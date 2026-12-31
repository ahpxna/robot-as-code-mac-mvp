"""The control panel: only its own page may press buttons, and buttons run only known commands."""
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robotcode.panel import Stage, serve  # noqa: E402


class PanelTests(unittest.TestCase):
    def test_buttons_need_the_key_and_run_only_known_commands(self):
        started = []
        stage = Stage()
        stage.start = lambda label, command: started.append(command)
        server, url = serve(0, stage)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base, key = url.split("/?key=")

        def press(body, key):
            request = urllib.request.Request(base + "/do", json.dumps(body).encode(), {"X-Key": key})
            try:
                with urllib.request.urlopen(request, timeout=5) as answer:
                    return answer.status
            except urllib.error.HTTPError as error:
                with error:
                    return error.code

        self.assertEqual(press({"do": "fight"}, "wrong"), 403)
        self.assertEqual(press({"do": "rm -rf"}, key), 400)
        self.assertEqual(press({"do": "task", "text": " "}, key), 400)
        self.assertEqual(started, [])
        self.assertEqual(press({"do": "task", "text": "--help; ls"}, key), 200)
        self.assertEqual(press({"do": "motion:jab"}, key), 200)
        self.assertEqual(started, [["robotcode.cli", "--task=--help; ls"], ["robotcode.teach", "play", "jab"]])


if __name__ == "__main__":
    unittest.main()
