"""Helpers for a script that redraws a video from its pack. Times are seconds, boxes x, y, width, height, pictures RGB arrays.

Put a copy beside your script, write `from redraw import *` in it, and run it with
    uv run --no-project --with av --with numpy --with opencv-python-headless --with pillow rebuild.py
`pavfmt help rebuild` leads through the whole job.
"""

import re
import shutil
import subprocess
import wave
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = ("C:/Windows/Fonts", "~/AppData/Local/Microsoft/Windows/Fonts", "/System/Library/Fonts", "/Library/Fonts", "~/Library/Fonts", "/usr/share/fonts", "~/.local/share/fonts", "~/.fonts")


def pavfmt(*words):
    run = subprocess.run([shutil.which("pavfmt") or "pavfmt", *map(str, words)], capture_output=True, text=True, encoding="utf-8")
    if run.returncode:
        raise SystemExit(run.stdout + run.stderr or f"pavfmt {words[0]} stopped without a word: {run.returncode}")
    return run.stdout


class Shown(dict):
    """Frames by their own time. A time that is no frame's own gives the frame nearest to it."""

    def __missing__(self, t):
        near = min(self, key=lambda k: abs(k - t))
        if abs(near - t) > 0.1:
            raise KeyError(f"No frame was fetched near {t}")
        return self[near]


def frames(pack, times):
    """The frames shown at these times, in full size. Costs no tokens: you do not open them."""
    found = re.findall(r"^(.+?\.webp) · .* at ([\d.]+)", pavfmt("look", pack, *(f"{t:.3f}" for t in times)), re.M)
    return Shown((float(t), np.asarray(Image.open(f).convert("RGB"))) for f, t in found)


def sound(pack, start, end):
    """The sound of a stretch, (samples, channels) from -1 to 1, and its rate."""
    with wave.open(re.search(r"^(.+?\.wav) · ", pavfmt("listen", pack, f"{start}-{end}"), re.M)[1]) as f:
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, f.getnchannels()) / 32768, f.getframerate()


def ease(kind, t, over=10, power=3):
    """Share of the way done at t (0 to 1). Kinds as in the timeline; `over` is the overshoot in percent.
    `power`: 1.6 sine, 2 quad, 3 cubic, 4 quart, 6 expo."""
    t = min(1.0, max(0.0, t))
    if kind == "in":
        return t**power
    if kind == "out":
        return 1 - (1 - t) ** power
    if kind == "in-out":
        return (2 * t) ** power / 2 if t < 0.5 else 1 - (2 - 2 * t) ** power / 2
    if kind == "overshoot":
        s = np.linspace(0, 20, 2001)
        s = float(np.interp(over / 100, 4 * s**3 / (27 * (s + 1) ** 2), s))
        return 1 + (s + 1) * (t - 1) ** 3 + s * (t - 1) ** 2
    if kind == "spring":
        a, b = 5.3, 5.3 * np.pi / -np.log(over / 100)
        return 1 - np.exp(-a * t) * (np.cos(b * t) + a / b * np.sin(b * t)) if t < 1 else 1.0
    return t


def font(picture, box, words, colour):
    """The five installed fonts that redraw `words` best: (error 0 to 1, file, size, x, y). ImageDraw.text takes x, y as they are.
    About ten seconds a line. Letters under 15 px are too small to tell: take the font of their neighbours."""
    x, y, w, h = map(round, box)
    left, top = max(0, x - 14), max(0, y - 14)
    far = np.abs(picture[top : y + h + 14, left : x + w + 14].astype(np.float32) - np.float32(colour)).max(2)
    ink = np.clip(1 - far / max(30, 0.8 * np.median(far)), 0, 1)
    less = min(1, 30 / h)
    small = cv2.resize(ink, None, fx=less, fy=less, interpolation=cv2.INTER_AREA)
    rough = []
    for file in (f for d in FONTS for f in Path(d).expanduser().rglob("*") if f.suffix.lower() in (".ttf", ".otf", ".ttc")):
        try:
            shape, *_ = drawn(words, file, 100)
        except (OSError, ValueError):  # a broken font, or one without these letters
            continue
        size = w / shape.shape[1]
        if not 0.5 < shape.shape[0] * size / h < 1.6:  # letters of another build
            continue
        rough.append((min(fits(small, cv2.resize(shape, None, fx=size * less * k, fy=size * less * k, interpolation=cv2.INTER_AREA))[0] for k in np.arange(0.94, 1.03, 0.015)), str(file), 100 * size))
    best = []
    for _, file, size in sorted(rough)[:12]:
        sizes = []
        for n in range(max(4, int(size * 0.93)), int(size * 1.04) + 2):
            shape, a, b = drawn(words, file, n)
            error, px, py = fits(ink, shape)
            sizes.append((error, file, n, left + px - a, top + py - b))
        best.append(min(sizes))
    return sorted(best)[:5]


def drawn(words, file, size):
    """The words as ink from 0 to 1, and how far their first ink is from where they were put."""
    f = ImageFont.truetype(file, size)
    a, b, c, d = f.getbbox(words)
    shape = Image.new("L", (int(c - a), int(d - b)))
    ImageDraw.Draw(shape).text((-a, -b), words, font=f, fill=255)
    return np.asarray(shape, np.float32) / 255, a, b


def fits(ink, shape):
    """How far the shape is from the ink at its best place, from 0 to 1, and that place."""
    if shape.shape[0] > ink.shape[0] or shape.shape[1] > ink.shape[1]:
        return 1.0, 0, 0
    fit = cv2.matchTemplate(ink, shape, cv2.TM_CCOEFF_NORMED)
    fit[cv2.matchTemplate(ink, np.ones_like(shape), cv2.TM_CCORR) < 0.4 * shape.sum()] = -1  # nothing is written here
    _, best, _, (x, y) = cv2.minMaxLoc(fit)
    return round(1 - best, 3), x, y


def follow(shown, box, rest):
    """Where the thing that is at `box` in the frame of time `rest` is in the other frames: (time, x, y, difference 0 to 1).
    Only for things that keep their size. Parts outside the frame are guessed from its edge."""
    x, y, w, h = map(round, box)
    patch, path = shown[rest][y : y + h, x : x + w], []
    small = max(1, min(max(shown[rest].shape) // 480, min(w, h) // 8))
    less = lambda p: cv2.resize(p, None, fx=1 / small, fy=1 / small, interpolation=cv2.INTER_AREA)
    for t, picture in sorted(shown.items()):
        wide = cv2.copyMakeBorder(picture, h, h, w, w, cv2.BORDER_REPLICATE)
        _, px, py = place(less(wide), less(patch), w / small, h / small)
        x0, y0 = (max(0, min(int((v - 2) * small), full - size)) for v, full, size in ((px, wide.shape[1], w), (py, wide.shape[0], h)))
        off, px, py = place(wide[y0 : y0 + h + 5 * small, x0 : x0 + w + 5 * small], patch, w - x0, h - y0)
        path.append((t, x0 + px - w, y0 + py - h, round(off, 3)))
    return path


def place(picture, patch, left, top):
    """Best fit of the patch. A plain card fits anywhere outside the frame, which begins at `left`, `top`: take the place nearest to it."""
    fit = cv2.matchTemplate(picture, patch, cv2.TM_SQDIFF_NORMED)
    h, w = patch.shape[:2]
    fit += 0.02 * (np.maximum(top - np.arange(fit.shape[0]), 0)[:, None] / h + np.maximum(left - np.arange(fit.shape[1]), 0) / w)
    off, _, (px, py), _ = cv2.minMaxLoc(fit)
    return off, px, py


def apart(draw, shown, save="apart.png"):
    """Mean difference of `draw(t)` from each frame and its worst place, and a picture of the worst: original left, yours right."""
    rows = []
    for t, picture in sorted(shown.items()):
        mine = np.asarray(draw(t).convert("RGB"))
        side = max(picture.shape) // 16
        off = np.abs(picture.astype(np.float32) - mine).mean(2)
        cells = cv2.resize(off, (picture.shape[1] // side, picture.shape[0] // side), interpolation=cv2.INTER_AREA)
        r, c = np.unravel_index(cells.argmax(), cells.shape)
        rows.append((float(cells.max()), t, float(off.mean()), (int(c * side), int(r * side), side, side), picture, mine))
    for worst, t, mean, box, *_ in sorted(rows, key=lambda r: r[1]):
        print(f"{t:.2f}  mean {mean:.1f}  worst {worst:.1f} at {','.join(map(str, box))}")
    _, t, _, (x, y, side, _), *both = max(rows, key=lambda r: r[0])
    x0, y0 = max(0, x - side), max(0, y - side)
    both = [np.pad(b[y0 : y + 2 * side, x0 : x + 2 * side], ((0, 0), (0, 6), (0, 0))) for b in both]
    Image.fromarray(np.hstack(both)).save(save)
    print(f"{save}: {t:.2f}, from {x0},{y0}")


def movie(path, size, fps, length, draw, samples=None, rate=48000):
    """Write `draw(t)`, a Pillow picture for each frame, and `samples` (n,) or (n, 2) from -1 to 1 as mp4."""
    with av.open(str(path), "w") as out:
        v = out.add_stream("libx264", rate=fps, width=size[0], height=size[1], pix_fmt="yuv420p", options={"crf": "16", "preset": "fast", "x264-params": "colorprim=bt709:transfer=bt709:colormatrix=bt709"})
        a = out.add_stream("aac", rate=rate, layout="stereo") if samples is not None else None
        for i in range(round(length * fps)):
            frame = av.VideoFrame.from_ndarray(np.asarray(draw(i / fps).convert("RGB")), "rgb24")
            out.mux(v.encode(frame.reformat(format="yuv420p", dst_colorspace="ITU709")))
        out.mux(v.encode())
        if a:
            s = np.clip(np.asarray(samples, np.float32), -1, 1)
            s = np.stack([s, s], 1) if s.ndim == 1 else s
            for n in range(0, len(s), 1024):
                frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(s[n : n + 1024].T), "fltp", "stereo")
                frame.sample_rate, frame.pts = rate, n
                out.mux(a.encode(frame))
            out.mux(a.encode())
