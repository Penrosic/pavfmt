"""Pictures for a reader that takes only stills: sheets of frames with their times, and the sound drawn under them.

Every picture stays inside the limits of all current readers, so none of them shrinks or recompresses it unseen.
"""

from __future__ import annotations

import io
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import count, groupby, pairwise
from math import ceil, log
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, WebPImagePlugin  # noqa: F401  (named here, or the first save loads every format)

from .brief import clock, shots_of
from .media import Media

if TYPE_CHECKING:
    from .core import Job
    from .scan import Scan

TILE = 28  # px. Cells are whole tiles, so no visual token mixes two frames
SIDE, PATCHES, TOKENS, BYTES = 2048, 2500, 4784, 480_000
CALM = 1500  # ms into a shot at the most: what it is about is there, and its first title
SHORT = 60_000  # ms. Up to here the whole sound is drawn
CELL = 64  # tiles of a frame on a sheet. One with small print is twice as wide and high
MINUTE = 36  # places for a minute, or for a shorter video: more when more shots or titles need one
READABLE = 6, 11  # px of a letter: what is smaller cannot be read, what is larger is read by everyone
BANDS = ((22, 58, 110), (104, 50, 14))  # label strip, switching at every shot
INK, DARK, CUT = (255, 255, 255), (14, 14, 14), (255, 226, 0)
VOICE, EFFECT = (240, 240, 240), (255, 140, 40)


class Cell(NamedTuple):
    ms: float
    image: np.ndarray
    shot: int
    first: bool = False
    note: str = ""
    size: int = 1  # how many places wide and high


def tokens(w: int, h: int) -> int:
    return ceil(w / 28) * ceil(h / 28)


def fits(w: int, h: int) -> bool:
    return max(w, h) <= SIDE and ceil(w / 32) * ceil(h / 32) <= PATCHES and tokens(w, h) <= TOKENS


SIDES = np.log(np.arange(2, 72))


def slot(ratio: float, area: int) -> tuple[int, int]:
    """Cell size in px, in whole tiles, near `area` tiles and the shape width / height."""
    wide, high = SIDES[:, None], SIDES[None]
    w, h = np.unravel_index((np.abs(wide - high - log(ratio)) * 3 + np.abs(wide + high - log(area))).round(9).argmin(), (70, 70))
    return int(w + 2) * TILE, int(h + 2) * TILE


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
    (0x0080, 0xFFFF): ("segoeui.ttf", "Arial Unicode.ttf", "Arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"),
}
OWN = set("©«°±´·»‘’“”…")  # all that Pillow's own font has beside ASCII


@lru_cache(4096)
def font(size: int, text: str = "") -> ImageFont.FreeTypeFont | None:
    """Pillow's own font, or one from the system for other scripts. None when this computer has none."""
    rare = max((ord(c) for c in text if not c.isascii() and c not in OWN), default=None)
    if rare is None:
        return ImageFont.load_default(size)
    for (low, high), names in FONTS.items():
        for name in names if low <= rare <= high else ():
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
    return None


def readable(text: str) -> str:
    """The text, without its accents where no font on this computer has them."""
    return text if font(17, text) else unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def write(draw: ImageDraw.ImageDraw, at: tuple[float, float], text: str, size: int, fill=INK, bold: bool = True) -> float:
    """Draw text and return its width. Text no font can show is left out: the brief has it."""
    text = readable(text)
    face = font(size, text)
    if face is None:
        return 0
    draw.text(at, text, fill, face, stroke_width=0.6 if bold else 0, stroke_fill=fill)
    return face.getlength(text)


def save(image: Image.Image, path: Path) -> int:
    """Write WebP under the size limit. Returns its tokens."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def pack(quality: int) -> bytes:
        out = io.BytesIO()
        image.save(out, "webp", method=2, quality=quality)
        return out.getvalue()

    quality = 90
    data = pack(quality)
    while len(data) > BYTES:
        if quality > 30:
            quality = max(30, quality - max(3, round(30 * log(len(data) / BYTES))))
        else:  # heavy grain: a smoother picture beats a blocky one
            image = image.filter(ImageFilter.GaussianBlur(1.5))
        data = pack(quality)
    path.write_bytes(data)
    return tokens(*image.size)


class Track:
    """The soundtrack and the events in it, ready to be drawn under pictures."""

    def __init__(self, timeline: dict, samples: np.ndarray, rate: int, begin: float = 0):
        self.samples, self.rate, self.begin = samples, rate, begin  # `begin`: ms at which the first sample is heard
        events = timeline["events"]
        self.words = [(e["start"], e["end"], e["data"]["text"]) for e in events if e["kind"] == "word"]
        self.beats = [(e["start"], bool(e["data"].get("down"))) for e in events if e["kind"] == "beat"]
        self.hits = [(e["start"], e["end"], e["data"].get("shape", "sound")) for e in events if e["kind"] == "effect"]
        self.cuts = [e["start"] for e in events if e["kind"] == "cut"]

def arrange(sizes: list[int], cols: int) -> list[tuple[int, int]]:
    """The column and row of each frame on a sheet: the first free place, for a large one two by two."""
    taken: set[tuple[int, int]] = set()
    found = []
    for size in sizes:
        own = lambda c, r: {(c + i, r + k) for i in range(size) for k in range(size)}
        c, r = next((c, r) for r in count() for c in range(max(1, cols - size + 1)) if not own(c, r) & taken)
        taken |= own(c, r)
        found.append((c, r))
    return found


def columns(sizes: list[int], cols: int, rows: int) -> int:
    """How many columns leave the fewest places of a page empty, of at most `cols`: an empty one costs as much as a frame."""
    places = sum(size * size for size in sizes)
    high = {c: max(r + size for (_, r), size in zip(arrange(sizes, c), sizes)) for c in range(max(0, *sizes, ceil(places**0.5)), cols + 1)}
    return min((c for c in high if high[c] <= rows), key=lambda c: (c * high[c], -c), default=cols)


def sheet(cells: list[Cell | None], w: int, h: int, cols: int) -> Image.Image:
    """Frames in reading order, above each its time."""
    width, height, tall = w, h, h + TILE
    sizes = [cell.size if cell else 1 for cell in cells]
    spots = arrange(sizes, cols)
    page = Image.new("RGB", (cols * w, max(r + size for (_, r), size in zip(spots, sizes)) * tall), DARK)
    draw = ImageDraw.Draw(page)
    for cell, (c, r) in zip(cells, spots):
        if cell is None:  # the rest of a row
            continue
        x, y, w, h = c * width, r * tall, cell.size * width, cell.size * tall - TILE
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
    return page


def cell(page: Image.Image, spot: tuple[int, int, int], size: tuple[int, int]) -> Image.Image:
    """The picture at a place of a pack's sheet (column, row, and how many places wide), without what is written around it. `size` is that of the video."""
    c, r, places = spot
    w, h = slot(size[0] / size[1], CELL)
    x, y, w, h = c * w, r * (h + TILE) + TILE, places * w, places * (h + TILE) - TILE
    scale = min((w - 2) / size[0], h / size[1])
    wide, high = (int(side * (scale if scale < 1 else int(scale))) for side in size)
    x, y = x + (w - 2 - wide) // 2, y + (h - high) // 2
    return page.crop((x + 1, y + 1, x + wide - 1, y + high - 1))  # a pixel less, because of rounding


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
        padded = np.pad(x, size // 2)
        frames = padded[np.clip(centre, 0, len(x) - 1)[:, None] + np.arange(size)] * np.hanning(size)
        power = np.abs(np.fft.rfft(frames, axis=1)) / size * 4
        bins = edges * size / rate
        for r in np.flatnonzero(rows):
            a, b = bins[r], bins[r + 1]
            out[r] = power[:, int(a)] * (1 - a % 1) + power[:, int(a) + 1] * (a % 1) if b - a < 1.5 else power[:, int(a) : int(b) + 1].max(1)
    out[:, centre >= len(x)] = 0
    return 20 * np.log10(out + 1e-7)


STOPS = np.array([(2, 2, 14), (58, 12, 104), (168, 40, 98), (240, 110, 40), (253, 214, 90), (255, 255, 235)], np.float32)


def sound_picture(track: Track, start: float, end: float, frames: dict[float, np.ndarray], peak: float | None = None) -> Image.Image:
    """Up to three rows of sound. Each has a ruler, the frames, the spectrogram, the words and the effects. `peak`: the dB drawn brightest."""
    seconds = row_length(start, end)
    rows = ceil((end - start) / seconds - 1e-6)
    page = Image.new("RGB", (WIDE, rows * ROW), DARK)
    draw = ImageDraw.Draw(page)
    decibels = [heat(track, start + r * seconds, start + (r + 1) * seconds) for r in range(rows)]
    peak = max(max(d.max() for d in decibels), -60) if peak is None else peak
    scale = WIDE / seconds
    for r in range(rows):
        y, a = r * ROW, start + r * seconds
        b = a + seconds
        value = np.clip((decibels[r][::-1] - peak) / 75 + 1, 0, 1)
        colours = np.stack([np.interp(value, np.linspace(0, 1, len(STOPS)), STOPS[:, c]) for c in range(3)], -1)
        top = y + RULER + STRIP
        page.paste(Image.fromarray(colours.astype(np.uint8)), (0, top))
        for ms, image in frames.items():
            if a <= ms < b - 1:
                page.paste(Image.fromarray(shrink(image, WIDE, STRIP - 2)), (round((ms - a) * scale), y + RULER))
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
    count = min(20, max(1, int(WIDE // ((STRIP - 2) * ratio + 3))))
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


def news(looks: np.ndarray, width: int, height: int) -> dict[int, list[int]]:
    """Of frames of one shot those that differ from the one before in one part only, as on a screen, and the box of that part: shown larger it can be read.
    The same box for all of them, if it can hold what changes in each."""
    rows, cols = (20, 12) if height > width else (12, 20)
    gaps = np.abs(np.diff(looks[:, : rows * cols], axis=0)).reshape(-1, rows, cols)
    new = np.where(gaps > 4, gaps, 0)
    found = [n for n in range(len(gaps)) if new[n].any() and (gaps[n] < 1.5).mean() >= 0.75]
    shared = _part(new[found].sum(0), width, height) if found else None
    spots = {n + 1: shared or _part(new[n], width, height) for n in found}
    return {n: spot for n, spot in spots.items() if spot}


def _part(new: np.ndarray, width: int, height: int) -> list[int] | None:
    """The box around what is new, unless that is most of the picture."""
    rows, cols = new.shape
    ends = lambda row: np.searchsorted(np.cumsum(row) / row.sum(), (0.05, 0.95)) + (0, 1)  # but for what is far less than the rest, such as the pointer
    (left, right), (top, bottom) = ends(new.sum(0)) / cols, ends(new.sum(1)) / rows
    side = max(right - left, bottom - top, 1 / 3) + 0.04  # of both, so that the box has the shape of the video
    if side > 0.6:
        return None
    x, y = (min(max((a + b - side) / 2, 0), 1 - side) for a, b in ((left, right), (top, bottom)))
    return [round(x * width), round(y * height), round(side * width), round(side * height)]


def visit(timeline: dict, start: float, end: float) -> list[tuple[int, float, float]]:
    """Moments a reader must be shown, most needed first: (rank, from, until). Any frame in between will do."""
    frame = 1000 / timeline["source"]["fps"]
    joins = [e for e in timeline["events"] if e["kind"] == "transition"]
    found = []
    for s in shots_of(timeline):
        join = next((j for j in joins if j["start"] - 1 <= s["start"] <= j["end"] + 1 and s["start"] > 0), None)
        first = join["end"] if join else s["start"]
        calm = first + min(0.4 * max(0, s["end"] - first), CALM)
        found.append((0, calm, max(calm + frame, min(calm + 300, s["end"] - 3 * frame))))
        if join:
            middle = (join["start"] + join["end"]) / 2
            found.append((1, middle, middle + frame))
    for e in timeline["events"]:
        d, kind = e["data"], e["kind"]
        last = max(e["start"], e["end"] - frame)
        if kind == "text":  # once it is complete
            ready = max([w["start"] for w in d.get("words") or []] + [e["start"] + d.get("enter_ms", 0)])
            found.append(({"caption": 3, "scene": 4}.get(d.get("role"), 2), min(ready + frame, last), last))
        elif kind == "flash" or kind == "gap" and e["end"] - e["start"] < end - start - 1:  # what was not measured is there to be seen
            found.append((2, e["start"], last))
        elif kind in ("appear", "change"):
            found.append((3, min(e["start"] + 200, last), last))
        elif kind == "move" and "peak" in d:
            found.append((4, d["peak"], d["peak"] + frame))
    return sorted((rank, a, b) for rank, a, b in found if start <= a < end - 1)


def small_print(timeline: dict, shown: np.ndarray, scale: float, most: int) -> list[int]:
    """Which of the frames `shown` must be large, because letters stand in them that are too small at this scale and can be read at twice of it. Each text once."""
    short, tall = READABLE
    texts = [e for e in timeline["events"] if e["kind"] == "text" and e["data"].get("role") not in ("caption", "scene", "mark") and short / 2 <= e["data"].get("height", 0) * scale < tall]
    open_, found = {e["id"]: e for e in texts}, []
    while len(found) < min(most, len(shown)):
        there = [[e for e in open_.values() if e["start"] - 1 <= ms < e["end"]] for ms in shown]
        # what has just come may still be fading in, or stand in a dissolve
        letters = [sum(len(e["data"]["text"]) * min(1, 0.2 + (ms - e["start"]) / 600) for e in some) for some, ms in zip(there, shown)]
        best = int(np.argmax(letters))
        if sum(len(e["data"]["text"]) for e in there[best]) < 12:
            break
        found.append(best)
        for e in there[best]:
            del open_[e["id"]]
    return sorted(found)


def moments(timeline: dict, start: float, end: float) -> int:
    """How many different moments the shots, joins and titles make. Those within 400 ms share a cell."""
    found, last = 0, -np.inf
    for ms in sorted(a for rank, a, _ in visit(timeline, start, end) if rank <= 2):
        if ms - last >= 400:
            found, last = found + 1, ms
    return found


def views(timeline: dict, start: float, end: float) -> np.ndarray:
    """A number for each shot, the same for shots that show the same view again. In up to a minute each shot is a view of its own."""
    return np.array([s["data"].get("setup", -n) if end - start > SHORT else -n for n, s in enumerate(shots_of(timeline), 1)])


def choose(timeline: dict, times: np.ndarray, looks: np.ndarray, sharp: np.ndarray, start: float, end: float, most: int) -> list[int]:
    """Frames that together show every visible change between start and end, sharp ones before smeared ones."""
    shots = np.array([s["start"] for s in shots_of(timeline)])
    low, high = np.searchsorted(times, [start - 0.01, end - 0.01])
    t, x = times[low:high], looks[low:high]
    if not len(t):
        return []
    end = min(end, t[-1] + np.diff(t[-2:]).sum())  # the sound may go on without a picture
    seen = np.r_[0, views(timeline, start, end)]
    view = seen[np.searchsorted(shots, t + 0.5, side="right")]
    far = np.full(len(t), np.inf, np.float32)
    reach = max(1, int(np.searchsorted(times, times[0] + 250)))
    best = np.lib.stride_tricks.sliding_window_view(np.pad(sharp, reach, "edge"), 2 * reach + 1).max(1)
    crisp = 0.5 + 0.5 * (sharp / np.maximum(best, 1e-6))[low:high]
    chosen: list[int] = []
    # the distance at which a frame counts as already shown: less in a dark or quiet video
    spots = np.linspace(0, len(x) - 1, 200).astype(int)
    enough = np.clip(0.4 * np.median(distance(x[spots], x[spots[::-1]])), 7, 14)

    near = np.clip((end - start) / most, 100, 1500)

    def show(i: int) -> None:
        chosen.append(i)
        mine = view == view[i]
        # a fast move must not take the frames of all the rest; `look --every` has all of them
        apart = np.clip(np.abs(t[mine] - t[i]) / near, 0.25, 1)
        far[mine] = np.minimum(far[mine], distance(x[mine], x[i]) * apart)

    def room(ms: float) -> float:
        return np.abs(t[chosen] - ms).min(initial=np.inf)

    evenly = lambda row, n: row if len(row) <= n else [row[i] for i in np.linspace(0, len(row) - 1, n).astype(int)]
    ranks = defaultdict(list)
    for v in visit(timeline, start, end):
        ranks[v[0]].append(v)
    first: dict[int, tuple] = {}
    for v in ranks.pop(0, []):  # a view that comes back is shown again only when something in it looks new
        first.setdefault(int(seen[np.searchsorted(shots, v[1] + 0.5, side="right")]), v)
    visits = evenly(list(first.values()), most)
    left = (most - len(visits)) // 2  # the other half is for what looks new, whether or not an event says so
    for rank in sorted(ranks):
        more = evenly(ranks[rank], left)
        visits, left = visits + more, left - len(more)
    for rank, a, b in visits:
        if len(chosen) == most or any(a - 1 <= t[c] <= b for c in chosen):
            continue
        spare = (0, 0, 120, 400, 400)[rank]
        spot = a if rank == 0 or room(a) > spare else max(a, (a + b) / 2, b, key=room)
        if rank == 0 or room(spot) > spare:
            i = max(0, int(np.searchsorted(t, spot + 0.5, side="right")) - 1)
            show(i + int(crisp[i : max(i + 1, int(np.searchsorted(t, b)))].argmax()) if rank == 0 else i)
    gap = 2000 if end - start <= SHORT else max(10_000, (end - start) / most)
    while len(chosen) < most:
        marks = np.sort([start, *t[chosen], end])
        wide = int(np.diff(marks).argmax())
        a, b = marks[wide], marks[wide + 1]
        inside = np.abs(t - (a + b) / 2) < (b - a) / 4
        i = int((far * crisp).argmax())
        if b - a > 3 * (end - start) / most and far[inside].max(initial=0) > enough / 2:  # one wild stretch must not take the cells of all others
            i = int(np.where(inside, far * crisp, -1).argmax())
        elif far[i] < enough:
            if b - a <= gap or far[(t > a) & (t < b)].max(initial=0) < 2:  # a held picture needs no second cell
                break
            i = int(np.searchsorted(t, (a + b) / 2))
        show(i)
    return sorted(low + i for i in chosen)


# Writing a pack's pictures


def draw(timeline: dict, job: Job, folder: Path, samples: np.ndarray, rate: int) -> list[dict]:
    """Write sheets, stills and sound pictures. Returns the index of what each file shows."""
    media, (begin, over) = job.media, job.media.part
    ratio, short, heard, quick = media.width / media.height, over - begin <= SHORT, media.has_audio, timeline["source"].get("quick")
    shots, parts = shots_of(timeline), timeline.get("parts") or []
    starts = np.array([s["start"] for s in shots])
    names = [s["data"].get("n", i + 1) for i, s in enumerate(shots)]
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
        work.append(pool.submit(lambda: row.update(tokens=save(image(), folder / file))))

    # What goes where: (file, from when to when, part, frame indexes and how many places wide each is) for every page
    track = Track(timeline, samples, rate, media.times[0]) if heard else None
    w, h = slot(ratio, CELL)
    cols, rows = grid(w, h + TILE)
    looks = features(job.scan)
    pages, stills = [], {}
    per = cols * rows
    for start, end, part in [(begin, over, None)] + [(a, b, n) for n, (a, b) in enumerate(parts)]:
        most = per
        if part is not None or not parts:  # outside an overview
            shown, usual = len(set(views(timeline, start, end)[(starts >= start - 1) & (starts < end - 1)])), ceil(MINUTE * max(1, (end - start) / SHORT))
            most = max(shown, min(8 * per, max(usual, min(2 * usual, moments(timeline, start, end)))))
        pick = lambda most: choose(timeline, media.times, looks, job.scan.sharp, start, end, most)
        picked = pick(most)
        if print_ := small_print(timeline, media.times[picked], (w - 2) / media.width, most // 9):
            picked = pick(most - 3 * len(print_))  # a large one takes the place of four
            print_ = small_print(timeline, media.times[picked], (w - 2) / media.width, most // 9)
        sizes = [2 if n in print_ else 1 for n in range(len(picked))]
        head = "sheets/" if part is None else f"parts/{part + 1:02d}-"
        pages += [(f"{head}{n + 1:02d}.webp", (float(media.times[next(iter(page))]) if n else start, stop), part, page) for n, (page, stop) in enumerate(split_pages(dict(zip(picked, sizes)), cols, rows, media, end))]
        if part is None and len(shots) <= 60 and not quick:
            for k, s in enumerate(shots):
                own = [i for i in picked if shot_at(media.times[i]) == k] or [frame_at(media, s["start"])]
                stills.setdefault(min(own, key=lambda i: abs(media.times[i] - (s["start"] + s["end"]) / 2)), []).append(k)
    edges = np.linspace(begin, over, ceil((over - begin) / 33_000) + 1).tolist() if short and heard and not quick else []
    strips = {frame_at(media, ms): ms for a, b in pairwise(edges) for ms in strip_times(ratio, a, b)}

    needed: dict[int, list[int]] = defaultdict(list)
    closer: dict[tuple[int, int], list[int]] = {}  # of a page's frame only the box in which something is new
    for n, page in enumerate(pages):
        for i in page[3]:
            needed[i].append(n)
        for _, some in groupby(page[3], lambda i: shot_at(media.times[i])):
            some = list(some)
            closer |= {(n, some[k]): spot for k, spot in news(looks[some], media.width, media.height).items()}
    filling: list[dict[int, np.ndarray]] = [{} for _ in pages]
    strip: dict[float, np.ndarray] = {}

    def finish(n: int) -> None:
        file, (start, stop), part, sizes = pages[n]
        frames = [*sizes]
        times = media.times[frames]
        cells = []
        for j, i in enumerate(frames):
            after = times[j + 1] if j + 1 < len(times) else stop
            k = shot_at(times[j])
            fresh = k > 0 and (shot_at(times[j - 1]) != k if j else i == frame_at(media, starts[k]))
            held, note = after - times[j], ""
            if held >= 5000 and distance(looks[i : frame_at(media, times[j] + held - 1)], looks[i]).max(initial=0) < 2:
                note = f"held {held / 1000:.0f} s"
            cells.append(Cell(float(times[j]), filling[n].pop(i), names[k], fresh, ", ".join(["part"] * ((n, i) in closer) + [note] * bool(note)), sizes[i]))
        wide = columns([c.size for c in cells], cols, rows)
        store("sheets", file, start, stop, lambda: sheet(cells, w, h, wide), times, part)
        index[-1]["places"] = [[*spot, c.size] for spot, c in zip(arrange([c.size for c in cells], wide), cells)]
        if boxes := [[round(float(media.times[i]), 1), *closer[n, i]] for i in frames if (n, i) in closer]:
            index[-1]["closer"] = boxes

    widths: dict[int, set[int | None]] = defaultdict(set)
    for i in strips:
        widths[i].add(w - 2)
    for i, size in (row for page in pages for row in page[3].items()):
        widths[i].add(size * w - 2)
    for i in (*stills, *(i for _, i in closer)):
        widths[i].add(None)
    from .models import THREADS  # here, because `look` needs no model

    with ThreadPoolExecutor(max(3, THREADS)) as pool:
        for f in media.frames(pick=widths):
            for k in stills.get(f.index, ()):
                store("stills", f"stills/S{names[k]:02d}.webp", shots[k]["start"], shots[k]["end"], lambda image=f.image[None]: full(image), [f.ms])
            for n in needed[f.index]:
                x, y, wide, high = closer.get((n, f.index), (0, 0, 0, 0))
                size = pages[n][3][f.index]
                filling[n][f.index] = shrink(f.image[None][y : y + high, x : x + wide], size * w - 2, size * h).copy() if wide else f.image[size * w - 2]
                if len(filling[n]) == len(pages[n][3]):
                    finish(n)
            if f.index in strips:
                strip[strips[f.index]] = shrink(f.image[w - 2], WIDE, STRIP - 2)
        for n, got in enumerate(filling):
            if got:  # the file ends early or has a broken frame: show what there is
                pages[n] = (*pages[n][:3], {i: pages[n][3][i] for i in sorted(got)})
                finish(n)
        for n, (a, b) in enumerate(pairwise(edges)):
            store("sound", f"sound/{n + 1:02d}.webp", a, b, lambda a=a, b=b: sound_picture(track, a, b, strip))
        for picture in work:
            picture.result()
    order = {"sheets": 0, "stills": 1, "sound": 2}
    return sorted(index, key=lambda p: (order[p["kind"]], p.get("part", -1), p["start"]))


def split_pages(sizes: dict[int, int], cols: int, rows: int, media: Media, end: float) -> list[tuple[dict[int, int], float]]:
    """Frames and their sizes by the page, each page with the moment the next one takes over."""
    found: list[dict[int, int]] = []
    for i, size in sizes.items():
        here = [*found[-1].values(), size] if found else []
        if not here or max(r + n for (_, r), n in zip(arrange(here, cols), here)) > rows:
            found.append({})
        found[-1][i] = size
    return [(page, float(media.times[next(iter(after))]) if after else end) for page, after in zip(found, [*found[1:], None])]


def frame_at(media: Media, ms: float) -> int:
    """Index of the frame that is on screen at `ms`. A frame of 7.8333 s is printed as 7.83, and that means this one and not the one before."""
    return max(0, int(np.searchsorted(media.times, ms + min(5.5, media.frame_ms / 2), side="right")) - 1)


def full(image: np.ndarray, most: int = TOKENS) -> Image.Image:
    """A frame as large as every reader takes it, and for at most so many tokens."""
    h, w = image.shape[:2]
    scale = 1.0
    while not fits(round(w * scale), round(h * scale)) or tokens(round(w * scale), round(h * scale)) > most:
        scale -= 0.01
    return Image.fromarray(image if scale == 1 else shrink(image, round(w * scale), round(h * scale)))


def shape_for(count: int, ratio: float, largest: int = 1600) -> tuple[int, int, int]:
    """The largest cells, up to `largest` tiles, that still put `count` of them on one sheet: width, height, columns."""
    area = min(largest, 1600)
    while area > 28:
        w, h = slot(ratio, area)
        cols, rows = grid(w, h + TILE)
        if cols * rows >= count and fits(cols * w, rows * (h + TILE)):
            return w, h, min(cols, count)
        area = area * 24 // 25
    w, h = slot(ratio, 28)
    return w, h, grid(w, h + TILE)[0]


def capacity(ratio: float) -> int:
    w, h = slot(ratio, 28)
    cols, rows = grid(w, h + TILE)
    return cols * rows
