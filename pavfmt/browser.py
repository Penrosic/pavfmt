"""Pages as pictures: an installed browser draws a page that was built here, at any moment or as a whole video.

Chrome, Edge and Chromium listen on a local port when they are asked to. All it takes is a few messages over a WebSocket.
"""

from __future__ import annotations

import base64
import io
import json
import os
import secrets
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np
from PIL import Image

from .film import new, spot, stays
from .standin import encode
from .times import when
from .pack import Pack
from .sheets import Cell, full, save, shape_for, sheet

PLACES = (
    *(f"{{{root}}}/{path}" for root in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA") for path in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe", "Chromium/Application/chrome.exe")),
    *(f"/Applications/{name}.app/Contents/MacOS/{name}" for name in ("Google Chrome", "Microsoft Edge", "Chromium", "Brave Browser")),
)
NAMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "chrome")
WAIT = 60  # s for the browser or the page to get ready
MOST = 12  # moments on one sheet


def program() -> str:
    found = next((path for place in PLACES if Path(path := place.format_map({**dict.fromkeys(("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"), ""), **os.environ})).is_file()), None)
    if found := found or next(filter(None, map(shutil.which, NAMES)), None):
        return found
    raise SystemExit("No Chrome, Edge or Chromium was found to draw the page with. Open the page in a browser yourself, or install one of these.")


class Page:
    """A page in a browser of its own, which knows nothing of the user's and leaves nothing behind."""

    def __init__(self, path: Path):
        self.path, self.home, self.count, self.line = path, Path(tempfile.mkdtemp(prefix="pavfmt-page-")), 0, None
        root = ["--no-sandbox"] if hasattr(os, "geteuid") and os.geteuid() == 0 else []  # as root, such as in a container, it starts no other way
        quiet = ["--no-first-run", "--disable-extensions", "--mute-audio", "--hide-scrollbars", "--allow-file-access-from-files"]
        self.run = subprocess.Popen([program(), "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={self.home}", *quiet, *root, "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self._show()
        except BaseException:
            self.__exit__()
            raise

    def _show(self) -> None:
        port = int(self._until(lambda: (self.home / "DevToolsActivePort").read_text().split()[0]))
        tab = self._until(lambda: next(t for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5)) if t["type"] == "page"))
        self._join(port, tab["webSocketDebuggerUrl"].split(str(port), 1)[1])
        self.ask("Page.navigate", url=self.path.resolve().as_uri() + "#film")
        if self._until(lambda: self.js("document.readyState === 'complete' && (typeof ready !== 'undefined' ? 1 : 2)")) == 2:
            raise SystemExit(f"{self.path} is no page that pavfmt built, so its time cannot be set.")
        self.js("ready.then(() => 1)")
        self.width, self.height, self.fps, self.length, self.start = self.js("[scene.width, scene.height, scene.fps, scene.length, scene.from]")
        self.ask("Emulation.setDeviceMetricsOverride", width=self.width, height=self.height, deviceScaleFactor=1, mobile=False)

    def __enter__(self) -> Page:
        return self

    def __exit__(self, *_) -> None:
        try:
            if self.line:
                self.ask("Browser.close")
                self.run.wait(10)
            else:
                self.run.kill()
        except (OSError, ValueError, subprocess.TimeoutExpired):
            self.run.kill()
        for _ in range(20):  # its helpers let go of their files a little later
            shutil.rmtree(self.home, ignore_errors=True)
            if not self.home.exists():
                break
            time.sleep(0.1)

    def _until(self, ask):
        """The first answer that is one."""
        late = time.time() + WAIT
        while time.time() < late:
            try:
                if answer := ask():
                    return answer
            except (OSError, ValueError, LookupError, StopIteration):
                pass
            time.sleep(0.1)
        raise SystemExit("The browser did not get ready in time. Try again.")

    def _join(self, port: int, path: str) -> None:
        self.line = socket.create_connection(("127.0.0.1", port), timeout=WAIT)
        key = base64.b64encode(secrets.token_bytes(16)).decode()
        self.line.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        self.inbox = self.line.makefile("rb")
        while self.inbox.readline().strip():
            pass

    def ask(self, what: str, **more) -> dict:
        self.count += 1
        data = json.dumps({"id": self.count, "method": what, "params": more}).encode()
        size, mask = len(data), secrets.token_bytes(4)
        head = bytes([0x80 | size]) if size < 126 else b"\xfe" + struct.pack(">H", size) if size < 1 << 16 else b"\xff" + struct.pack(">Q", size)
        self.line.sendall(b"\x81" + head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))
        while True:
            said = json.loads(self._hear())
            if said.get("id") == self.count:
                if "error" in said:
                    raise ValueError(said["error"]["message"])
                return said["result"]

    def _hear(self) -> bytes:
        """One message, which may come in several pieces."""
        whole = b""
        while True:
            head, size = self.inbox.read(2)
            size &= 127
            if size > 125:
                size = struct.unpack(*((">H", self.inbox.read(2)) if size == 126 else (">Q", self.inbox.read(8))))[0]
            part = self.inbox.read(size)
            if head & 15 < 3:  # not a ping
                whole += part
                if head & 128:
                    return whole

    def js(self, code: str):
        answer = self.ask("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in answer:
            wrong = answer["exceptionDetails"]
            raise SystemExit(f"The page {self.path} has a mistake in it: {wrong.get('exception', {}).get('description', wrong['text'])}"[:600])
        return answer["result"].get("value")

    def frame(self, t: float) -> np.ndarray:
        """What it shows at t seconds."""
        self.js(f"seek({t}).then(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))))")
        shot = self.ask("Page.captureScreenshot", format="jpeg", quality=96, optimizeForSpeed=True)["data"]
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(shot))).convert("RGB"))

    def sound(self) -> np.ndarray | None:
        """What is heard with it, at 48 kHz."""
        src = self.js("sound()")
        if not src:
            return None
        try:
            box = av.open(io.BytesIO(base64.b64decode(src.split(",", 1)[1])) if src.startswith("data:") else str(self.path.parent / src))
        except OSError as problem:
            raise SystemExit(f"The sound {src[:80]} cannot be read: {problem}") from None
        with box:
            if not box.streams.audio:
                return None
            plain = av.AudioResampler("fltp", "stereo", 48000)
            parts = [part.to_ndarray() for frame in [*box.decode(audio=0), None] for part in plain.resample(frame)]
        samples = np.concatenate(parts, 1).T[: round(self.length * 48000)]
        return np.pad(samples, ((0, max(0, round(self.length * 48000) - len(samples))), (0, 0)))


def render(given: str, moments: list[str]) -> str:
    """A page as mp4, or some moments of it as a picture. Beside the pack it came from, the original is shown above."""
    path = Path(given)
    if path.is_dir():
        path /= "index.html"
    if path.suffix != ".html" or not path.is_file():
        raise SystemExit(f"{given} is no page. Give the index.html that `pavfmt build` wrote.")
    with Page(path) as page:
        wrong = [f"Look at this first: {fault}" for fault in page.js("typeof wrong === 'function' ? wrong() : []")]  # a page of an earlier version cannot tell
        if moments:
            return "\n".join([glimpse(page, moments), *wrong])
        asked, home, samples = path.with_suffix(".mp4"), pack_of(path), page.sound()
        frames = ((n * 1000 / page.fps, page.frame(n / page.fps)) for n in range(round(page.length * page.fps)))
        with new(made := spot(asked, home), (".mp4",), home) as part:
            encode(part, (page.width, page.height), page.fps, frames, samples)
    return "\n".join([f"{made} · {page.length:.2f} s, {page.width}x{page.height}, {page.fps:g} frames a second, {'with' if samples is not None else 'without'} sound", *stays(asked, made), *wrong])


def pack_of(page: Path) -> Path | None:
    """The pack a page lies in. None when it was taken elsewhere."""
    return next((p for p in page.resolve().parents if (p / "timeline.json").is_file()), None)


def glimpse(page: Page, moments: list[str]) -> str:
    times = []
    for given in (t for m in moments for t in m.split(",") if t):
        a, b = (v / 1000 for v in when(given))
        if a >= page.length:
            raise SystemExit(f"The page is {page.length:.2f} s long. {given} lies behind its end.")
        times += [a] if a == b else np.linspace(a, min(b, page.length - 1 / page.fps), 6).tolist()
    times = [round(round(t * page.fps) / page.fps, 4) for t in times[:MOST]]
    mine = {t: Cell(t * 1000, page.frame(t), 0, note="the page") for t in times}
    first = {}
    if home := pack_of(page.path):
        media = Pack(home).media
        wanted = {max(0, int(np.searchsorted(media.times, (page.start + t) * 1000 + 0.5, side="right")) - 1): t for t in mine}
        first = {wanted[f.index]: Cell(wanted[f.index] * 1000, f.image, 0, note="the original") for f in media.frames(pick=set(wanted))}
    cells = [cell for t in mine for cell in ([first[t]] if t in first else []) + [mine[t]]]
    w, h, cols = shape_for(len(cells), page.width / page.height)
    cols -= cols % 2 if first and cols > 1 else 0
    file = page.path.with_name(f"{'_'.join(f'{t:.2f}' for t in times[:4])}{'_more' if len(times) > 4 else ''}.webp")
    cost = save(full(next(iter(mine.values())).image) if len(cells) == 1 else sheet(cells, w, h, cols), file)
    return f"{file} · {cost:,} tokens · {', '.join(f'{t:.2f}' for t in times)}{': the original beside the page' if first else ''}. Open it: you have seen nothing yet."
