"""Record docs/demo.cast and docs/demo.gif from the installed loopy binary.

The model is the fake OpenAI-compatible server from the tests, so the run
is the same every time and needs no network or real key. Linux only, since
it drives loopy through a pty and sets XDG_CONFIG_HOME for a fresh setup.

    python scripts/make_demo.py --loopy "$(which loopy)" --agg agg
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import pty
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import termios
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.fake_server import FakeOpenAI  # noqa: E402
from tests.sse import finish_chunk, text_chunk, tool_chunk  # noqa: E402

WIDTH, HEIGHT = 92, 30
PORT = 8399
FAKE_KEY = "sk-demo-not-a-real-key"
APP = """def greet(name):
    return "Hello, " + name


if __name__ == "__main__":
    print(greet("world"))
"""
# prompt_toolkit turns on bracketed paste when the input prompt is ready.
PROMPT_READY = "\x1b[?2004h"
# The permission prompt is styled, so match its plain tail.
APPROVAL = "for this session"
REQUEST = "greet() should capitalize the name. Fix it and run app.py"


def tool_call(call_id: str, name: str, text: str, **args: Any) -> list[dict[str, Any]]:
    arguments = json.dumps(args)
    return [
        text_chunk(text),
        tool_chunk(0, "", call_id=call_id, name=name),
        tool_chunk(0, arguments[:10]),
        tool_chunk(0, arguments[10:]),
        finish_chunk("tool_calls"),
    ]


def script() -> list[list[dict[str, Any]]]:
    usage = {"choices": [], "usage": {"prompt_tokens": 3184, "completion_tokens": 142}}
    return [
        tool_call("c1", "read_file", "Let me look at app.py first.", path="app.py"),
        tool_call(
            "c2",
            "edit_file",
            "The name is used as it is. I will call title() on it.",
            path="app.py",
            old_string='return "Hello, " + name',
            new_string='return "Hello, " + name.title()',
        ),
        tool_call("c3", "run_command", "Now let me run it.", command="python3 app.py"),
        [
            text_chunk("Done. greet() now capitalizes the name, "),
            text_chunk("and app.py prints `Hello, World`."),
            finish_chunk(),
            usage,
        ],
    ]


def start_server(fake: FakeOpenAI) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            fake.handle(self)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class Recorder:
    """Drives a program in a pty and writes what it prints as asciicast v2.

    Time is virtual: each step adds a fixed amount, so the recording does not
    depend on how fast this machine is.
    """

    def __init__(self, argv: list[str], cwd: Path, env: dict[str, str]) -> None:
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.chdir(cwd)
            os.execvpe(argv[0], argv, env)
        fcntl.ioctl(
            self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", HEIGHT, WIDTH, 0, 0)
        )
        self.clock = 0.0
        self.events: list[tuple[float, str]] = []
        self.screen = ""
        # Markers are searched after the last one found, not after "now",
        # because output can arrive while we are still typing.
        self.cursor = 0

    def _read(self, timeout: float) -> bool:
        ready, _, _ = select.select([self.fd], [], [], timeout)
        if not ready:
            return False
        try:
            data = os.read(self.fd, 65536).decode("utf-8", errors="replace")
        except OSError:
            return False
        if not data:
            return False
        self.clock += 0.05
        self.events.append((round(self.clock, 3), data))
        self.screen += data
        return True

    def wait_for(self, marker: str, timeout: float = 20.0) -> None:
        waited = 0.0
        while marker not in self.screen[self.cursor :]:
            if not self._read(0.2):
                waited += 0.2
                if waited > timeout:
                    tail = self.screen[-600:]
                    sys.exit(
                        f"timed out waiting for {marker!r}, screen ends with {tail!r}"
                    )
        self.cursor = self.screen.index(marker, self.cursor) + len(marker)
        self.settle()

    def settle(self) -> None:
        """Read whatever else is already on its way."""
        while self._read(0.3):
            pass

    def pause(self, seconds: float) -> None:
        self.clock += seconds

    def type(self, text: str, enter: bool = True) -> None:
        for char in text:
            os.write(self.fd, char.encode())
            self.clock += 0.06
            self._read(0.05)
        if enter:
            os.write(self.fd, b"\r")
            self.clock += 0.2
        self.settle()

    def finish(self) -> None:
        while self._read(1.0):
            pass
        os.waitpid(self.pid, 0)

    def write_cast(self, path: Path) -> None:
        header = {
            "version": 2,
            "width": WIDTH,
            "height": HEIGHT,
            "env": {"TERM": "xterm-256color", "SHELL": "/bin/bash"},
        }
        lines = [json.dumps(header)]
        lines += [json.dumps([time, "o", data]) for time, data in self.events]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def demo_env(config_home: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("LOOPY_")}
    env.update(
        {
            "XDG_CONFIG_HOME": str(config_home),
            "TERM": "xterm-256color",
            "COLUMNS": str(WIDTH),
            "LINES": str(HEIGHT),
            # No terminal emulator answers cursor position requests in a pty.
            "PROMPT_TOOLKIT_NO_CPR": "1",
        }
    )
    return env


def record(loopy: str, cast: Path) -> None:
    work = Path(tempfile.gettempdir()) / "loopy-demo"
    shutil.rmtree(work, ignore_errors=True)
    project = work / "my-app"
    project.mkdir(parents=True)
    (project / "app.py").write_text(APP, encoding="utf-8")

    fake = FakeOpenAI(script(), api_key=FAKE_KEY)
    server = start_server(fake)
    try:
        session = Recorder([loopy], project, demo_env(work / "config"))
        session.wait_for("Provider")
        session.pause(0.8)
        session.type("openai")
        session.wait_for("Model")
        session.type("demo-model")
        session.wait_for("Base URL")
        session.type(f"http://127.0.0.1:{PORT}/v1")
        session.wait_for("API key")
        session.type(FAKE_KEY)
        session.wait_for(PROMPT_READY)
        session.pause(1.0)
        session.type(REQUEST)
        session.wait_for(APPROVAL)
        session.pause(1.5)
        session.type("y")
        session.wait_for(APPROVAL)
        session.pause(1.0)
        session.type("y")
        session.wait_for("tokens:")
        session.wait_for(PROMPT_READY)
        session.pause(2.5)
        session.type("/exit")
        session.finish()
    finally:
        server.shutdown()
    if FAKE_KEY in session.screen:
        sys.exit("the API key showed up in the recording")
    session.write_cast(cast)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the readme demo.")
    parser.add_argument("--loopy", default="loopy", help="loopy binary to record")
    parser.add_argument("--agg", default="agg", help="agg binary for the GIF")
    parser.add_argument("--out", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    cast = args.out / "demo.cast"
    gif = args.out / "demo.gif"
    record(args.loopy, cast)
    subprocess.run(
        [
            args.agg,
            "--theme",
            "monokai",
            "--font-size",
            "15",
            "--idle-time-limit",
            "2",
            "--last-frame-duration",
            "4",
            str(cast),
            str(gif),
        ],
        check=True,
    )
    print(f"wrote {cast} and {gif} ({gif.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
