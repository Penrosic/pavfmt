"""Pictures for a reader that takes only stills: sheets of frames with their times, and the sound drawn under them.

Every picture stays inside the limits of all current readers, so none of them shrinks or recompresses it unseen.
"""

from __future__ import annotations

import io
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import pairwise
from math import ceil, log
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .brief import clock, shots_of
from .media import Media

if TYPE_CHECKING:
    from .core import Job
    from .scan import Scan

TILE = 28  # px. Cells are whole tiles, so no visual token mixes two frames
SIDE, PATCHES, TOKENS, BYTES = 2048, 2500, 4784, 480_000
SHORT = 60_000  # ms. Up to here every distinct frame is drawn
LANE = 2 * TILE
BANDS = ((22, 58, 110), (104, 50, 14))  # label strip, switching at every shot
INK, DARK, CUT = (255, 255, 255), (14, 14, 14), (255, 226, 0)
VOICE, MUSIC, EFFECT = (240, 240, 240), (96, 190, 120), (255, 140, 40)


class Cell(NamedTuple):
    ms: float
    image: np.ndarray
    shot: int
    first: bool = False
    note: str = ""


def tokens(w: int, h: int) -> int:
    return ceil(w / 28) * ceil(h / 28)


def fits(w: int, h: int) -> bool:
    return max(w, h) <= SIDE and ceil(w / 32) * ceil(h / 32) <= PATCHES and tokens(w, h) <= TOKENS


def slot(ratio: float, area: int) -> tuple[int, int]:
    """Cell size in px, in whole tiles, near `area` tiles and the shape width / height."""
    options = [(w, h) for w in range(2, 72) for h in range(2, 72)]
    w, h = min(options, key=lambda o: abs(log(o[0] / o[1] / ratio)) * 3 + abs(log(o[0] * o[1] / area)))
    return w * TILE, h * TILE


def grid(w: int, h: int) -> tuple[int, int]:
    """Columns and rows that hold the most cells of this size. Between near-equals the squarer sheet wins."""
    options = [(c, r) for c in range(1, SIDE // w + 1) for r in range(1, SIDE // h + 1) if fits(c * w, r * h)] or [(1, 1)]
    most = max(c * r for c, r in options)
    return min((o for o in options if o[0] * o[1] >= 0.97 * most), key=lambda o: abs(o[0] * w - o[1] * h))


def shrink(image: np.ndarray, w: int, h: int) -> np.ndarray:
    """Fit inside w x h, keeping the shape. Grows by whole steps only, so pixels stay honest."""
    high, wide = image.shape[:2]
    scale = min(w / wide, h / high)
    if scale >= 2:
        return cv2.resize(image, None, fx=int(scale), fy=int(scale), interpolation=cv2.INTER_NEAREST)
    if scale >= 1:
        return image
    return cv2.resize(image, (max(1, round(wide * scale)), max(1, round(high * scale))), interpolation=cv2.INTER_AREA)


FONTS = {  # first and last letter a file is needed for
    (0x0900, 0x0DFF): ("Nirmala.ttc", "Nirmala.ttf", "Kohinoor.ttc", "NotoSansDevanagari-Regular.ttf"),
    (0x3000, 0x9FFF): ("msyh.ttc", "YuGothM.ttc", "PingFang.ttc", "NotoSansCJK-Regular.ttc"),
    (0xAC00, 0xD7A3): ("malgun.ttf", "AppleSDGothicNeo.ttc", "NotoSansCJK-Regular.ttc"),
    (0x0250, 0xFFFF): ("segoeui.ttf", "Arial Unicode.ttf", "DejaVuSans.ttf"),
}


@lru_cache(4096)
def font(size: int, text: str = "") -> ImageFont.FreeTypeFont | None:
    """Pillow's own font, or one from the system for other scripts. None when this computer has none."""
    rare = next((ord(c) for c in text if ord(c) >= 0x250 and not 0x2010 <= ord(c) <= 0x2026), None)
    if rare is None:
        return ImageFont.load_default(size)
    for (low, high), names in FONTS.items():
        for name in names if low <= rare <= high else ():
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
    return None


def write(draw: ImageDraw.ImageDraw, at: tuple[float, float], text: str, size: int, fill=INK, bold: bool = True) -> float:
    """Draw text and return its width. Text no font can show is left out: the brief has it."""
    face = font(size, text)
    if face is None:
        return 0
    draw.text(at, text, fill, face, stroke_width=0.6 if bold else 0, stroke_fill=fill)
    return face.getlength(text)


_quality: dict[str, int] = {}


def save(image: Image.Image, path: Path, kind: str = "", sharp: bool = False) -> int:
    """Write WebP under the size limit, lossless for text crops when that fits. Returns its tokens."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def pack(**how) -> bytes:
        out = io.BytesIO()
        image.save(out, "webp", method=2, **how)
        return out.getvalue()

    data = pack(lossless=True, quality=50) if sharp else b""
    if not sharp or len(data) > BYTES:
        quality = _quality.get(kind, 90)
        data = pack(quality=quality)
        while len(data) > BYTES:
            if quality > 30:
                quality = max(30, quality - max(3, round(30 * log(len(data) / BYTES))))
            else:  # heavy grain: a smoother picture beats a blocky one
                image = image.filter(ImageFilter.GaussianBlur(1.5))
            data = pack(quality=quality)
        _quality[kind] = min(92, quality + 3)
    path.write_bytes(data)
    return tokens(*image.size)


class Track:
    """The soundtrack and the events in it, ready to be drawn under pictures."""

    def __init__(self, timeline: dict, samples: np.ndarray, rate: int, begin: float = 0, number: int = 1):
        self.samples, self.rate, self.begin = samples, rate, begin  # `begin`: ms at which the first sample is heard
        n = len(samples) // (rate // 100)
        blocks = samples[: n * (rate // 100)].reshape(n, rate // 100)
        level = 20 * np.log10(np.sqrt((blocks**2).mean(1)) + 1e-6) if n else np.zeros(1)
        self.level = np.clip((level - max(level.max(), -50)) / 48 + 1, 0, 1)
        events = [e for e in timeline["events"] if e.get("audio", number) == number]
        self.number = number
        self.picture_end = timeline["source"].get("picture_duration", float("inf"))
        self.words = [(e["start"], e["end"], e["data"]["text"]) for e in events if e["kind"] == "word"]
        self.talk = [(e["start"], e["end"]) for e in events if e["kind"] in ("speech", "voice_activity")]
        self.beats = [(e["start"], bool(e["data"].get("down"))) for e in events if e["kind"] == "beat"]
        self.hits = [(e["start"], e["end"], e["data"].get("shape", "sound")) for e in events if e["kind"] == "effect"]
        self.cuts = [e["start"] for e in events if e["kind"] == "cut"]

    def lane(self, draw: ImageDraw.ImageDraw, x: int, y: int, w: int, start: float, end: float) -> None:
        """What is heard from one cell to the next: loudness, beats, effects, words."""
        scale = w / max(end - start, 1)
        for column in range(0, w - 2, 3):
            a = start + column / scale
            i, j = int(a / 10), max(int(a / 10) + 1, int((a + 3 / scale) / 10))
            part = self.level[i:j]
            if len(part) and (tall := round(float(part.max()) * (TILE - 5))) > 0:
                colour = VOICE if any(s <= a < e for s, e in self.talk) else MUSIC
                draw.rectangle((x + column, y + TILE - tall, x + column + 1, y + TILE - 1), colour)
        for at, down in self.beats:
            if start <= at < end:
                c = x + (at - start) * scale
                draw.rectangle((c, y, c + 1, y + (6 if down else 3)), CUT)
        for at, stop, _ in self.hits:
            if at < end and stop > start:
                a, b = x + max(0, (at - start) * scale), x + min(w - 3, (stop - start) * scale)
                draw.rectangle((a, y + TILE, max(b, a + 3), y + TILE + 3), EFFECT)
        said = " ".join(text for at, _, text in self.words if start <= at < end)
        size = 17
        while said and size > 12 and (face := font(size, said)) and face.getlength(said) > w - 8:
            size -= 1
        while said and (face := font(size, said)) and face.getlength(said) > w - 8:
            said = said.rsplit(" ", 1)[0] + "…" if " " in said else said[: len(said) // 2] + "…"
        if said:
            write(draw, (x + 4, y + TILE + 5), said, size, VOICE, bold=False)


def sheet(cells: list[Cell | None], w: int, h: int, cols: int, track: Track | None = None, end: float = 0) -> Image.Image:
    """Frames in reading order. Above each: its time. Below, if there is a track: the sound until the next one."""
    tall = h + TILE + (LANE if track else 0)
    page = Image.new("RGB", (cols * w, ceil(len(cells) / cols) * tall), DARK)
    draw = ImageDraw.Draw(page)
    for i, cell in enumerate(cells):
        if cell is None:  # the rest of a row
            continue
        x, y = i % cols * w, i // cols * tall
        draw.rectangle((x, y, x + w - 3, y + TILE - 1), BANDS[cell.shot % 2])
        if cell.first:
            draw.rectangle((x, y, x + 4, y + TILE - 1), CUT)
        big = w >= 6 * TILE
        text = f"{clock(cell.ms)} S{cell.shot:02d}" if big and cell.shot else clock(cell.ms)
        used = write(draw, (x + 8, y + 2), text, 21 if big else 19)
        if cell.note and used + 60 < w:
            size = 16 if big else 14
            write(draw, (x + w - 8 - font(size, cell.note).getlength(cell.note), y + 6), cell.note, size, bold=False)
        # two dark pixels between neighbours: without them near-equal frames run into one wide picture
        picture = shrink(cell.image, w - 2, h)
        page.paste(Image.fromarray(picture), (x + (w - 2 - picture.shape[1]) // 2, y + TILE + (h - picture.shape[0]) // 2))
        if track:
            after = cells[i + 1].ms if i + 1 < len(cells) else max(end, cell.ms + 1)
            track.lane(draw, x, y + TILE + h, w - 2, cell.ms, after)
    return page


ROW = 18 * TILE
RULER, STRIP, SPECTRUM = TILE, 3 * TILE, 12 * TILE
LOW, HIGH = 60, 12_000
WIDE = 1568


def heat(track: Track, start: float, end: float) -> np.ndarray:
    """A spectrogram WIDE px long, low notes at the bottom, on a log scale."""
    x, rate = track.samples, track.rate
    top = min(HIGH, rate / 2 * 0.98)
    edges = np.geomspace(LOW, top, SPECTRUM + 1)
    centre = ((start - track.begin + (np.arange(WIDE) + 0.5) * (end - start) / WIDE) * rate / 1000).astype(int)
    out = np.empty((SPECTRUM, WIDE), np.float32)
    # a long window tells low notes apart, a short one places hits
    for size, rows in ((4096, edges[:-1] < 300), (2048, edges[:-1] >= 300)):
        first = max(0, int(centre.min()) - size)
        last = min(len(x), int(centre.max()) + size)
        padded = np.pad(x[first:last], size // 2)
        frames = np.lib.stride_tricks.sliding_window_view(padded, size)
        window = np.hanning(size).astype(np.float32) * (4 / size)
        power = np.empty((WIDE, size // 2 + 1), np.float32)
        for i in range(0, WIDE, 128):
            at = np.clip(centre[i : i + 128] - first, 0, len(frames) - 1)
            power[i : i + 128] = np.abs(np.fft.rfft(frames[at] * window))
        bins = edges * size / rate
        for r in np.flatnonzero(rows):
            a, b = bins[r], bins[r + 1]
            out[r] = power[:, int(a)] * (1 - a % 1) + power[:, int(a) + 1] * (a % 1) if b - a < 1.5 else power[:, int(a) : int(b) + 1].max(1)
    out[:, centre >= len(x)] = 0
    return 20 * np.log10(out + 1e-7)


STOPS = np.array([(2, 2, 14), (58, 12, 104), (168, 40, 98), (240, 110, 40), (253, 214, 90), (255, 255, 235)], np.float32)


COLOURS = np.stack([np.interp(np.linspace(0, 1, 1024), np.linspace(0, 1, len(STOPS)), c) for c in STOPS.T], -1).astype(np.uint8)


def sound_picture(track: Track, start: float, end: float, frames: dict[float, np.ndarray]) -> Image.Image:
    """Up to three rows of sound. Each has a ruler, the frames, the spectrogram, the words and the effects."""
    seconds = row_length(start, end)
    rows = ceil((end - start) / seconds - 1e-6)
    page = Image.new("RGB", (WIDE, rows * ROW), DARK)
    draw = ImageDraw.Draw(page)
    decibels = [heat(track, start + r * seconds, start + (r + 1) * seconds) for r in range(rows)]
    peak = max(max(d.max() for d in decibels), -60)
    scale = WIDE / seconds
    for r in range(rows):
        y, a = r * ROW, start + r * seconds
        b = a + seconds
        value = np.clip((decibels[r][::-1] - peak) / 75 + 1, 0, 1)
        colours = COLOURS[np.rint(value * 1023).astype(int)]
        top = y + RULER + STRIP
        page.paste(Image.fromarray(colours), (0, top))
        for ms, image in frames.items():
            if a <= ms < b - 1:
                page.paste(Image.fromarray(shrink(image, WIDE, STRIP - 2)), (round((ms - a) * scale), y + RULER))
        if b > track.picture_end:
            write(draw, (max(3, (track.picture_end - a) * scale), y + RULER + 6), "Sound only", 16)
        if track.number > 1:
            write(draw, (3, y + RULER + STRIP - 24), f"Track {track.number}", 16)
        step = next(s for s in (100, 200, 500, 1000, 2000, 5000) if s * scale >= 78)
        for ms in np.arange(ceil(a / step) * step, min(b, end) + 1, step):
            c = (ms - a) * scale
            draw.line((c, top, c, top + SPECTRUM), (120, 120, 130))
            draw.line((c, y, c, y + 6), INK)
            if c < WIDE - 40 and ms < end:
                write(draw, (c + 4, y + 4), clock(ms), 18)
        for ms in track.cuts:
            if a <= ms < b:
                c = (ms - a) * scale
                draw.rectangle((c - 1, y, c + 1, top + SPECTRUM), CUT)
        for hz in (100, 300, 1000, 3000, 8000):
            v = top + SPECTRUM * (1 - log(hz / LOW) / log(min(HIGH, track.rate / 2 * 0.98) / LOW))
            write(draw, (WIDE - 46, v - 9), f"{hz}", 16, (190, 225, 255))
        lane, free = top + SPECTRUM, 0.0
        for at, _, word in track.words:
            if a <= at < b:
                c = (at - a) * scale
                if c >= free:
                    free = c + write(draw, (c, lane + 4), word, 16, VOICE, bold=False) + 5
        lane, free = lane + TILE, 0.0
        for at, down in track.beats:
            if a <= at < b:
                c = (at - a) * scale
                draw.rectangle((c, lane, c + 1, lane + (9 if down else 4)), CUT)
        for at, stop, shape in track.hits:
            if a <= at < b:
                c = (at - a) * scale
                draw.rectangle((c, lane + 1, max(c + 3, (stop - a) * scale), lane + 5), EFFECT)
                if c >= free:
                    free = c + write(draw, (c, lane + 8), shape, 15, EFFECT, bold=False) + 6
    return page


def row_length(start: float, end: float) -> float:
    """Ten seconds a row, or less for a short stretch, so that it fills the width."""
    return min(10_000, end - start) if end - start <= 30_000 else (end - start) / 3


def strip_times(ratio: float, start: float, end: float) -> list[float]:
    """When the small frames above the sound are taken: as many as fit side by side."""
    seconds = row_length(start, end)
    count = min(20, int(WIDE // ((STRIP - 2) * ratio + 3)))
    return [ms for ms in np.arange(start, end - 1, seconds / count)]


# Choosing frames


def features(scan: Scan) -> np.ndarray:
    """Brightness and colour of small blocks, one row per frame: near-equal for frames a viewer would call the same."""
    tall = scan.luma.shape[1] > scan.luma.shape[2]
    size, half = ((12, 20), (6, 10)) if tall else ((20, 12), (10, 6))
    small = lambda image, to: cv2.resize(image, to, interpolation=cv2.INTER_AREA).ravel()
    return np.stack([np.concatenate([small(y, size), small(c, half)]) for y, c in zip(scan.luma, scan.chroma)]).astype(np.float32)


def distance(rows: np.ndarray, one: np.ndarray) -> np.ndarray:
    gap = np.abs(rows - one)
    return gap.mean(-1) + 0.15 * gap.max(-1)


def visit(timeline: dict, start: float, end: float) -> list[tuple[int, float, float]]:
    """Moments a reader must be shown, most needed first: (rank, from, until). Any frame in between will do."""
    frame = 1000 / timeline["source"]["fps"]
    joins = [e for e in timeline["events"] if e["kind"] == "transition"]
    found = []
    for s in shots_of(timeline):
        join = next((j for j in joins if j["start"] - 1 <= s["start"] <= j["end"] + 1 and s["start"] > 0), None)
        first = join["end"] if join else s["start"]
        found.append((0, first, first + frame))
        if join:
            middle = (join["start"] + join["end"]) / 2
            found.append((1, middle, middle + frame))
    for e in timeline["events"]:
        d, kind = e["data"], e["kind"]
        last = max(e["start"], e["end"] - frame)
        if kind == "text":  # once it is complete
            ready = max([w["start"] for w in d.get("words") or []] + [e["start"] + d.get("enter_ms", 0)])
            found.append(({"caption": 3, "scene": 4}.get(d.get("role"), 2), min(ready + frame, last), last))
        elif kind == "flash":
            found.append((2, e["start"], last))
        elif kind in ("appear", "change"):
            found.append((3, min(e["start"] + 200, last), last))
        elif kind == "move" and "peak" in d:
            found.append((4, d["peak"], d["peak"] + frame))
    return sorted((rank, a, b) for rank, a, b in found if start <= a < end - 1)


def choose(timeline: dict, times: np.ndarray, looks: np.ndarray, sharp: np.ndarray, start: float, end: float, most: int) -> list[int]:
    """Frames that together show every visible change between start and end, sharp ones before smeared ones."""
    shots = np.array([s["start"] for s in shots_of(timeline)])
    low, high = np.searchsorted(times, [start - 0.01, end - 0.01])
    t, x = times[low:high], looks[low:high]
    shot = np.searchsorted(shots, t + 0.5, side="right")
    far = np.full(len(t), np.inf, np.float32)
    reach = max(1, int(np.searchsorted(times, 250)))
    best = np.lib.stride_tricks.sliding_window_view(np.pad(sharp, reach, "edge"), 2 * reach + 1).max(1)
    crisp = 0.5 + 0.5 * (sharp / np.maximum(best, 1e-6))[low:high]
    chosen: list[int] = []
    # the distance at which a frame counts as already shown: less in a dark or quiet video
    spots = np.linspace(0, len(x) - 1, 200).astype(int)
    enough = np.clip(0.4 * np.median(distance(x[spots], x[spots[::-1]])), 7, 14)

    def show(i: int) -> None:
        chosen.append(i)
        mine = shot == shot[i]
        # a fast move needs a frame every few tenths of a second here; film has all of them
        apart = np.clip(np.abs(t[mine] - t[i]) / 400, 0.25, 1)
        far[mine] = np.minimum(far[mine], distance(x[mine], x[i]) * apart)

    def room(ms: float) -> float:
        return np.abs(t[chosen] - ms).min(initial=np.inf)

    visits = visit(timeline, start, end)
    firsts = [v for v in visits if v[0] == 0]
    if len(firsts) > most:  # an overview of more shots than cells takes them evenly
        visits = [firsts[i] for i in np.linspace(0, len(firsts) - 1, most).astype(int)]
    for rank, a, b in visits:
        if len(chosen) == most or any(a - 1 <= t[c] <= b for c in chosen):
            continue
        spare = (0, 0, 120, 400, 400)[rank]
        spot = a if rank == 0 or room(a) > spare else max(a, (a + b) / 2, b, key=room)
        if rank == 0 or room(spot) > spare:
            show(max(0, int(np.searchsorted(t, spot + 0.5, side="right")) - 1))
    gap = 2000 if end - start <= SHORT else max(10_000, (end - start) / most)
    while len(chosen) < most:
        i = int((far * crisp).argmax())
        if far[i] < enough:
            marks = np.sort([*t[chosen], end])
            wide = int(np.diff(marks).argmax())
            a, b = marks[wide], marks[wide + 1]
            if b - a <= gap or far[(t > a) & (t < b)].max(initial=0) < 2:  # a held picture needs no second cell
                break
            i = int(np.searchsorted(t, (a + b) / 2))
        show(i)
    return sorted(low + i for i in chosen)


# Writing a pack's pictures


def draw(timeline: dict, job: Job, folder: Path, samples: np.ndarray, rate: int) -> list[dict]:
    """Write sheets, film, stills and sound pictures. Returns the index of what each file shows."""
    media, length = job.media, job.media.duration_ms
    ratio, short, heard = media.width / media.height, length <= SHORT, media.has_audio
    shots, parts = shots_of(timeline), timeline.get("parts") or []
    starts = np.array([s["start"] for s in shots])
    names = [s["data"].get("n", i + 1) for i, s in enumerate(shots)]
    track = Track(timeline, samples, rate)
    index: list[dict] = []
    work = []

    def shot_at(ms: float) -> int:
        return max(0, int(np.searchsorted(starts, ms + 0.5, side="right")) - 1)

    def store(kind: str, file: str, start: float, end: float, image, times=(), part=None) -> None:
        """Draw and write one picture on a worker. `image` is called there."""
        row = {"file": file, "kind": kind, "start": round(float(start), 1), "end": round(float(end), 1)}
        row |= {"part": part} if part is not None else {}
        row |= {"times": [round(float(t), 1) for t in times]} if len(times) else {}
        index.append(row)
        work.append(pool.submit(lambda: row.update(tokens=save(image(), folder / file, kind))))

    # What goes where: (kind, file, end, part, frame indexes) for every page
    w, h = slot(ratio, 144)
    cols, rows = grid(w, h + TILE + (LANE if heard else 0))
    fw, fh = slot(ratio, 28)
    fcols, frows = grid(fw, fh + TILE)
    looks = features(job.scan)
    pages, stills = [], {}
    per = cols * rows
    for start, end, part in [(0.0, length, None)] + [(a, b, n) for n, (a, b) in enumerate(parts)]:
        end = min(end, length)
        if start >= end:
            continue
        most = 6 if short or parts else 8
        if part is not None or not parts:  # outside an overview every shot is shown
            most = max(most, ceil(int(((starts >= start - 1) & (starts < end - 1)).sum()) / per))
        picked = choose(timeline, media.times, looks, job.scan.sharp, start, end, most * per)
        head = "sheets/" if part is None else f"parts/{part + 1:02d}-"
        pages += [("sheets", f"{head}{n + 1:02d}.webp", stop, part, page) for n, (page, stop) in enumerate(split_pages(picked, per, media, end))]
        if part is None and len(shots) <= 60:
            for k, s in enumerate(shots):
                own = [i for i in picked if shot_at(media.times[i]) == k] or [frame_at(media, s["start"])]
                stills.setdefault(min(own, key=lambda i: abs(media.times[i] - (s["start"] + s["end"]) / 2)), []).append(k)
    if short:
        distinct = np.flatnonzero(~job.scan.repeat).tolist()
        pages += [("film", f"film/{n + 1:02d}.webp", stop, None, page) for n, (page, stop) in enumerate(split_pages(distinct, fcols * frows, media, length))]
    stop = media.length
    begin = 0 if stop <= SHORT else length
    edges = np.linspace(begin, stop, ceil((stop - begin) / 33_000) + 1).tolist() if heard and stop > begin else []
    strips = {frame_at(media, ms): ms for a, b in pairwise(edges) for ms in strip_times(ratio, a, b) if ms < length}

    needed: dict[int, list[int]] = defaultdict(list)
    for n, page in enumerate(pages):
        for i in page[4]:
            needed[i].append(n)
    filling: list[dict[int, np.ndarray]] = [{} for _ in pages]
    strip: dict[float, np.ndarray] = {}

    def finish(n: int) -> None:
        kind, file, stop, part, frames = pages[n]
        times = media.times[frames]
        cells = []
        for j, i in enumerate(frames):
            after = times[j + 1] if j + 1 < len(times) else stop
            k = shot_at(times[j])
            fresh = k > 0 and (shot_at(times[j - 1]) != k if j else i == frame_at(media, starts[k]))
            held = after - times[j]
            note = f"x{round(held / media.frame_ms)}" if kind == "film" and held > 1.5 * media.frame_ms else ""
            if kind == "sheets" and held >= 5000 and distance(looks[i : frame_at(media, times[j] + held - 1)], looks[i]).max(initial=0) < 2:
                note = f"held {held / 1000:.0f} s"
            cells.append(Cell(float(times[j]), filling[n].pop(i), names[k], fresh, note))
        size = (w, h, cols, track if heard else None, stop) if kind == "sheets" else (fw, fh, fcols)
        store(kind, file, times[0], stop, lambda: sheet(cells, *size), times, part)

    with ThreadPoolExecutor(max(2, min(4, (os.cpu_count() or 4) // 2))) as pool:
        wanted = set(needed) | set(strips) | set(stills)
        def width(i: int) -> int | None:
            if i in stills:
                return None
            return w - 2 if i in strips or any(pages[n][0] != "film" for n in needed[i]) else fw - 2

        for f in media.frames(width=width, pick=wanted):
            for k in stills.get(f.index, ()):
                store("stills", f"stills/S{names[k]:02d}.webp", shots[k]["start"], shots[k]["end"], lambda image=f.image: full(image), [f.ms])
            image = shrink(f.image, w - 2, h) if f.index in stills else f.image
            for n in needed[f.index]:
                film = pages[n][0] == "film"
                filling[n][f.index] = shrink(image, fw - 2, fh) if film else image
                if len(filling[n]) == len(pages[n][4]):
                    finish(n)
            if f.index in strips:
                strip[strips[f.index]] = shrink(f.image, WIDE, STRIP - 2)
        for n, got in enumerate(filling):
            if got:  # the file ends early or has a broken frame: show what there is
                pages[n] = (*pages[n][:4], sorted(got))
                finish(n)
        for info in media.audio_tracks:
            number = info["number"]
            if not edges or "same_as" in info or "error" in info:
                continue
            own = track
            if number > 1:
                extra = job.extra.get(number)
                if extra is None:
                    extra = media.audio(16000, 1, begin, stop, number)[:, 0]
                own = Track(timeline, extra, 48000 if number in job.extra else 16000, begin, number)
            prefix = "" if number == 1 else f"track{number}_"
            for n, (a, b) in enumerate(pairwise(edges)):
                b = min(b, max(length, info["end"]))
                if b > a:
                    store("sound", f"sound/{prefix}{n + 1:02d}.webp", a, b, lambda a=a, b=b, t=own: sound_picture(t, a, b, strip))
                    index[-1]["audio"] = number
        for picture in work:
            picture.result()
    order = {"sheets": 0, "film": 1, "sound": 2, "stills": 3}
    return sorted(index, key=lambda p: (order[p["kind"]], p.get("part", -1), p["start"]))


def split_pages(frames: list[int], per: int, media: Media, end: float) -> list[tuple[list[int], float]]:
    """Frames by the page, each page with the moment the next one takes over."""
    found = [frames[i : i + per] for i in range(0, len(frames), per)]
    return [(page, float(media.times[after[0]]) if after else end) for page, after in zip(found, [*found[1:], None])]


def frame_at(media: Media, ms: float) -> int:
    """Index of the frame that is on screen at `ms`."""
    return max(0, int(np.searchsorted(media.times, ms + 0.5, side="right")) - 1)


def full(image: np.ndarray) -> Image.Image:
    """A frame as large as every reader takes it."""
    h, w = image.shape[:2]
    scale = 1.0
    while not fits(round(w * scale), round(h * scale)):
        scale -= 0.01
    return Image.fromarray(image if scale == 1 else shrink(image, round(w * scale), round(h * scale)))


def shape_for(count: int, ratio: float) -> tuple[int, int, int]:
    """The largest cells that still put `count` of them on one sheet: width, height, columns."""
    for area in range(1600, 27, -4):
        w, h = slot(ratio, area)
        cols, rows = grid(w, h + TILE)
        if cols * rows >= count and fits(cols * w, rows * (h + TILE)):
            return w, h, min(cols, count)
    w, h = slot(ratio, 28)
    return w, h, grid(w, h + TILE)[0]


def capacity(ratio: float) -> int:
    w, h = slot(ratio, 28)
    cols, rows = grid(w, h + TILE)
    return cols * rows
