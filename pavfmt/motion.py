"""What moves inside each shot and how: the camera, things on screen, stills and speed changes.

Pictures are compared at a short side of 270 px. Every number that leaves this module is in source pixels and file time.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np

from .core import Event, Job
from .ground import CELL as POINTS_EVERY
from .ground import HELD, Look, chain, corners, look, looks, matrix, votes
from .hearing import bridged, highest_near, rank_near, runs
from .scan import lit, tiles
from .things import CLEAR as CLEARLY
from .things import LIVING, REST_MS, SOON_MS, STIRS

WORKERS = 3  # for whole pictures only: on small patches threads spend more time waiting for each other than working
CELL = 6  # px here: change is judged per cell
FAINT, CLEAR = 3.5, 7.0  # levels: a change must reach CLEAR somewhere or add up to it, and is followed while it stays over FAINT
SMEAR = 0.12  # beside a change and just after it, less than this share of it is what compression leaves
SLOW_MS = 200  # a fade or a drift too slow to show from one frame to the next is judged over this long
STAGGER_MS = 45  # what comes this much later is another thing
GAP_MS = 90  # pauses shorter than this do not split one movement
PULSE_MS = 250  # a beat faster than this is flicker, not a pulse
LOOP_MS = 1500  # what is undone sooner than this, again and again, is a loop
LONG_MS = 4000  # what never rests for longer is living movement, not a move
CHUNK_MS = 30000  # longer shots are worked on in pieces, to keep memory small
SAMPLES = 45  # frames looked at closely in one movement, about
REST = 4  # frames of rest kept on each side of a movement when its curve is fitted
BLOCK = np.ones((3, 3), np.uint8)
CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
STILL = 2.5  # levels: drawn things sit this still before they move or after they land, living ones do not
SMALL = 9  # px of a thumb: a picture lower or narrower than this is one line of text
LARGE = 0.005  # share of the picture a drawn thing must cover to be believed over living footage
CAME = 0.33  # log ratio of outline strength that tells something new from something altered
TURN = 4  # degrees, the smallest turn worth reporting


# Easing


def _curves() -> list[tuple[str, str, np.ndarray]]:
    p = np.linspace(0, 1, 401)
    rows = [("linear", "linear", p)]
    for power, name in ((1.6, "sine"), (2, "quad"), (3, "cubic"), (4, "quart"), (6, "expo")):
        rows.append(("in", name, p**power))
        rows.append(("out", name, 1 - (1 - p) ** power))
        rows.append(("in-out", name, np.where(p < 0.5, 0.5 * (2 * p) ** power, 1 - 0.5 * (2 - 2 * p) ** power)))
    for c in (0.8, 1.70158, 3):
        rows.append(("overshoot", "back", 1 + (c + 1) * (p - 1) ** 3 + c * (p - 1) ** 2))
    for decay in (4, 6, 9):
        for swings in (1, 1.5, 2, 3):
            rows.append(("spring", f"{swings:g} swings", np.where(p < 1, 1 - np.exp(-decay * p) * np.cos(2 * np.pi * swings * p), 1)))
    return rows


CURVES = _curves()
TABLE = np.stack([curve for *_, curve in CURVES])
FAMILY = np.array([family for family, *_ in CURVES])
LAST = TABLE.shape[1] - 1


def fit_ease(ms: np.ndarray, values: np.ndarray, first: float, last: float, begins: tuple = (-np.inf, np.inf), ends: tuple = (-np.inf, np.inf), leaves: bool = False, plain: bool = False, hidden: float = 1, weight: np.ndarray | None = None) -> dict:
    """The one start, length and curve that carry every channel of `values` (n, k) from rest to rest.

    `first` and `last` are when change was first and last seen. It `begins` and `ends` within these bounds.
    Channels share a unit. When the thing `leaves` the picture its landing is out of sight, so only what speeds up or holds its speed fits.
    `plain` rules out swinging past the end, which a hand-held camera seems to do by chance.
    At most the share `hidden` of the way lies before the first value. `weight` says how far each row can be trusted.
    """
    count = len(TABLE)
    weight = np.ones(len(ms)) if weight is None else weight
    weight = weight / weight.sum()
    middle = weight @ values
    centred = values - middle
    total = weight @ (centred**2).sum(1)
    begin, length = np.full(count, float(first)), np.full(count, max(last - first, 1.0))
    reach_t, reach_l = np.full(count, max(length[0] * 0.6, 60)), np.full(count, 0.9)
    steps, alive, best = np.linspace(-1, 1, 9), np.arange(count), np.full(count, np.inf)
    for turn in range(8):
        if turn == 4:  # the fast end of a curve is found by now: with that held tight, the slow end may still be far from here
            wide, tight = np.maximum(0.5 * length, 60), np.full(count, 25.0)
            into, out = FAMILY == "in", FAMILY == "out"  # one that swings fits almost anywhere: it goes on as it was
            reach_t = np.where(into, wide, np.where(out, tight, reach_t))
            reach_l = np.where(into, tight, np.where(out, wide, reach_l * length))
            alive = np.flatnonzero(best <= 25 * best.min() + 0.1)  # the rest is too far off to win
        t = begin[alive, None, None] + reach_t[alive, None, None] * steps[None, :, None]
        if turn < 4:
            l = length[alive, None, None] * np.exp(reach_l[alive, None, None] * steps[None, None, :])
        else:
            l = np.maximum((begin + length)[alive, None, None] + reach_l[alive, None, None] * steps[None, None, :] - t, 1)
        t, l = (x.reshape(len(alive), -1) for x in np.broadcast_arrays(t, l))
        at = np.clip((ms - t[..., None]) / l[..., None], 0, 1) * LAST
        low = np.minimum(at.astype(int), LAST - 1)
        spot = low + alive[:, None, None] * (LAST + 1)
        e = TABLE.take(spot) * (low + 1 - at) + TABLE.take(spot + 1) * (at - low)
        gone = e[..., 0].copy()
        e -= (e @ weight)[..., None]
        power = e**2 @ weight
        left = np.where(power < 1e-8, total, total - ((e @ (weight[:, None] * centred)) ** 2).sum(-1) / np.maximum(power, 1e-9))
        left[(t < begins[0]) | (t > begins[1]) | (t + l < ends[0]) | (t + l > ends[1]) | (gone > hidden)] = np.inf
        pick, row = left.argmin(1), np.arange(len(alive))
        begin[alive], length[alive], best[alive] = t[row, pick], l[row, pick], left[row, pick]
        reach_t, reach_l = reach_t * 0.37, reach_l * 0.37
    rms = np.sqrt(np.clip(best, 0, 1e9))
    if leaves:
        rms = np.where(np.isin(FAMILY, ("linear", "in")), rms, np.inf)
    if plain:
        rms = np.where(np.isin(FAMILY, ("overshoot", "spring")), np.inf, rms)
    k = _choose(rms, values)
    if FAMILY[k] in ("in", "out"):  # of the curves that fit as well, the one that claims the least time in which nothing was seen to change
        k = min(np.flatnonzero((FAMILY == FAMILY[k]) & (rms <= 1.15 * rms[k])), key=lambda i: length[i])
    family, name, curve = CURVES[k]
    e = np.interp((ms - begin[k]) / length[k], np.linspace(0, 1, LAST + 1), curve)
    e -= (mean := weight @ e)
    slope = (weight * e) @ centred / max(weight @ e**2, 1e-9)
    origin = middle - slope * mean
    seen = np.flatnonzero(np.abs(curve) > 0.02)[0], np.flatnonzero(np.abs(curve - 1) > 0.02)[-1]
    return {
        "start": begin[k],
        "end": begin[k] + length[k],
        "ease": family,
        "alike": sorted({CURVES[i][1] for i in np.flatnonzero((FAMILY == family) & (rms <= 1.2 * rms[k] + 0.05))}),
        "rms": float(rms[k]),
        "seen": [float(begin[k] + length[k] * i / LAST) for i in seen],
        "from": origin,
        "to": origin + slope,
        "peak": float(begin[k] + length[k] * np.abs(np.diff(curve)).argmax() / LAST),
        "overshoot": float(max(curve.max() - 1, 0)),
        "path": lambda t: origin + slope * np.interp((t - begin[k]) / length[k], np.linspace(0, 1, LAST + 1), curve)[:, None],
    }


def _choose(rms: np.ndarray, values: np.ndarray) -> int:
    """The simplest family that fits. Going past the end must be seen in the numbers, not only allowed by the fit."""
    into, out, both = (int(np.where(FAMILY == f, rms, np.inf).argmin()) for f in ("in", "out", "in-out"))
    best = min(into, out, key=lambda k: rms[k])
    if rms[best] > 1.25 * rms[both] + 0.05:  # half of an in-out is an in: slow at both ends only if both were seen
        best = both
    if rms[0] <= 1.25 * rms[best] + 0.12 or not np.isfinite(rms[best]):
        best = 0
    main = values[:, np.ptp(values, 0).argmax()]
    travel = np.median(main[-3:]) - main[0]
    if abs(travel) > 1e-6 and ((main - main[0]) / travel).max() - 1 > max(0.02, 0.4 / abs(travel)):
        swinging = [k for k in range(len(rms)) if FAMILY[k] in ("overshoot", "spring")]
        swing = min(swinging, key=lambda k: rms[k] * (1.15 if FAMILY[k] == "spring" else 1))
        if rms[swing] < rms[best]:
            return swing
    return best


# The frames of one shot


class Stretch:
    """The frames of one shot without copies, and where the camera takes the picture through them."""

    def __init__(self, job: Job, start: float, end: float):
        index, ms, self.luma, self.ratio = job.scan.window(start, end)
        self.size = job.media.width, job.media.height
        self.h, self.w = self.luma.shape[1:]
        self.middle = np.array([(self.w - 1) / 2, (self.h - 1) / 2, 1])
        steps = job.scan.step[index] / (self.ratio, self.ratio, 1, 1)
        self.lights: dict[tuple[int, int], tuple[float, float] | None] = {}
        self.path = np.empty((len(ms), 3, 3))
        at = np.eye(3)
        for i, step in enumerate(steps):
            at = _similarity(*step, (self.w - 1) / 2, (self.h - 1) / 2) @ at if i else at
            self.path[i] = at
        self.back = np.linalg.inv(self.path)
        self.corners = np.array([[0, 0, 1], [self.w, 0, 1], [0, self.h, 1], [self.w, self.h, 1]], float).T
        keep = ~_rhythm(job.scan.repeat[index], ms)
        keep[[0, -1]] = True
        self.index, self.ms, self.luma, self.path, self.back = index[keep], ms[keep], self.luma[keep], self.path[keep], self.back[keep]
        self.level, self.contrast = np.array([cv2.meanStdDev(frame) for frame in self.luma])[..., 0, 0].T
        self.frame_ms = float(np.median(np.diff(self.ms))) if len(self.ms) > 1 else job.media.frame_ms
        self.looks: list[Look] = []

    def steps(self) -> np.ndarray:
        """The camera from each frame to the next: dx, dy of the middle in px here, log scale, angle."""
        out = np.zeros((len(self), 4))
        for i in range(1, len(self)):
            m = self.carry(i - 1, i)
            out[i] = *(m @ self.middle - self.middle)[:2], np.log(np.hypot(m[0, 0], m[1, 0])), np.arctan2(m[1, 0], m[0, 0])
        return out

    def settle(self) -> None:
        """Let the path follow the ground, where that can be told from what moves in front of it."""
        steps, size = self.steps(), (1, 1, self.w / 2, self.w / 2)
        self.looks = looks(self.luma, self.ms, steps)
        for a, b in runs(np.array([x.framed > 0 for x in self.looks], bool)):
            if not self.framed(self.looks[a].a, self.looks[b - 1].b):
                for seen in self.looks[a:b]:
                    seen.framed = 0.0
        for seen in self.looks:
            span = slice(seen.a + 1, seen.b + 1)
            off = seen.step - chain(steps[span])
            if seen.still:
                steps[span] = 0
            elif (seen.goes >= 0.45 or seen.framed) and np.abs(off * size).max() > 0.5:
                if np.abs(off * size).max() < 0.3 * np.abs(seen.step * size).max():
                    steps[span] += off * (share := np.abs(steps[span]) + 1e-9) / share.sum(0)
                else:  # it followed something else
                    steps[span] = seen.step / (seen.b - seen.a)
        clear = [x for x in self.looks if x.still or x.goes >= 0.45]
        for one, two in pairwise(clear):
            between = slice(one.b + 1, two.a + 1)
            seen = any(one.b <= x.a < two.a for x in self.looks)
            if one.still and two.still and not (seen and np.abs(chain(steps[between]) * size).max() > 3):  # nothing shows that it moved meanwhile
                steps[between] = 0
        for i in range(1, len(self)):
            self.path[i] = np.vstack([matrix(steps[i], self.middle[:2]), (0, 0, 1)]) @ self.path[i - 1]
        self.back = np.linalg.inv(self.path)

    def framed(self, a: int, b: int) -> bool:
        """Whether what moves between two frames does so behind edges that stay where they are. Something in front takes its edges with it."""
        edges = []
        for i, j in pairwise(np.unique(np.linspace(a, b, 5).round().astype(int))):
            changed = cv2.absdiff(cv2.blur(self.luma[i], (3, 3)), cv2.blur(self.luma[j], (3, 3))) > CLEAR
            lines = [np.flatnonzero(changed.mean(axis) > 0.03) for axis in (1, 0)]
            if all(map(len, lines)):
                edges.append([end for line in lines for end in (line[0], line[-1])])
        return len(edges) > 1 and np.ptp(edges, 0).max() <= 3

    def __len__(self) -> int:
        return len(self.ms)

    def carry(self, i: int, j: int) -> np.ndarray:
        return self.path[j] @ self.back[i]

    def hold(self, a: int, b: int) -> None:
        """The picture stood still from frame a to b after all: what seemed to carry it was something large in front."""
        self.path[b:] = self.path[b:] @ self.back[b] @ self.path[a]
        self.path[a:b] = self.path[a]
        self.back = np.linalg.inv(self.path)
        self.lights.clear()

    def moved(self, i: int, j: int) -> float:
        """The furthest the camera carries any corner between two frames, px."""
        return float(np.abs((self.carry(i, j) @ self.corners - self.corners)[:2]).max())

    def carried(self, image: np.ndarray, i: int, j: int) -> np.ndarray:
        """A picture that belongs to frame i as the camera and the light would show it at frame j."""
        if self.moved(i, j) >= 0.05:
            image = cv2.warpAffine(image, self.carry(i, j)[:2], (self.w, self.h), borderMode=cv2.BORDER_REPLICATE)
        light = self.light(i, j)
        return cv2.convertScaleAbs(image, None, *light) if light else image

    def light(self, i: int, j: int) -> tuple[float, float] | None:
        """Gain and offset of a layer that dims or pales the whole page between two frames, as when a sheet opens over it. None when there is none.

        Judged where the page has structure, so a flat card that covers most of it is no change of light.
        """
        if (i, j) not in self.lights:
            same = max(abs(v[i] - v[j]) for v in (self.level, self.contrast)) < 0.2  # nearly free, and true of most pairs in footage
            self.lights[i, j] = None if same else self._fit_light(i, j)
        return self.lights[i, j]

    def _fit_light(self, i: int, j: int, turn: bool = True) -> tuple[float, float] | None:
        old, now = self.luma[i], self.luma[j]
        if self.moved(i, j) >= 0.05:
            old = cv2.warpAffine(old, self.carry(i, j)[:2], (self.w, self.h), borderMode=cv2.BORDER_REPLICATE)
        slope, x, y = (image[::3, ::3].ravel().astype(np.int16) for image in (cv2.morphologyEx(old, cv2.MORPH_GRADIENT, BLOCK), old, now))
        way = np.where(np.abs(y - x) > 2, np.sign(y - x), 0)[slope > 4]
        if len(way) < 40 or (way != 0).mean() < 0.4 or abs(way.mean()) < 0.2 * (way != 0).mean():
            return None  # most of it stays, or as much gets lighter as darker
        rough = np.flatnonzero(slope > max(4, np.median(slope)))  # on a page full of detail only the clearer half counts
        x, y = x[rough].astype(np.float32), y[rough].astype(np.float32)
        still, some = (np.abs(y - x) <= 2).mean(), np.random.default_rng(0).integers(0, len(x), (3, 400))
        one, two, seen = some[0][:80], some[1][:80], some[2]
        apart = np.abs(x[one] - x[two]) > 24
        gain = (y[one] - y[two])[apart] / (x[one] - x[two])[apart]
        gain = gain[(gain > 0.15) & (gain < 6)]
        if not len(gain):
            return None
        rest = y[seen] - gain[:, None] * x[seen]
        offset = np.median(rest, 1)
        best = int(np.minimum(np.abs(rest - offset[:, None]), 4).mean(1).argmin())
        gain, offset = gain[best], offset[best]
        for _ in range(3):
            fits = np.abs(y - gain * x - offset) <= 2.5
            if fits.mean() < still + 0.25:
                return None
            gain, offset = np.polyfit(x[fits], y[fits], 1)
        down, across = np.divmod(rough[fits], self.w // 3 + (self.w % 3 > 0))
        if np.ptp(np.percentile(down, (3, 97))) * np.ptp(np.percentile(across, (3, 97))) * 9 < 0.4 * self.h * self.w:
            return None  # one thing that fades in, not the page around it
        if turn and gain > 1 and (back := self._fit_light(j, i, turn=False)) and back[0] < 1:
            return 1 / back[0], -back[1] / back[0]  # read from the picture with more contrast, where rounding costs less
        return float(gain), float(offset)

    def plate(self, i: int, j: int) -> np.ndarray:
        return self.carried(self.luma[i], i, j)

    def apart(self, i: int, j: int) -> np.ndarray:
        """How far frame j is from frame i, counting as equal what stood still or went with the camera."""
        now, old = cv2.blur(self.luma[j], (3, 3)), cv2.blur(self.luma[i], (3, 3))
        gap = cv2.absdiff(now, old)
        if light := self.light(i, j):
            gap = np.minimum(gap, cv2.absdiff(now, cv2.convertScaleAbs(old, None, *light)))
        if self.moved(i, j) >= 0.05:
            slope = cv2.morphologyEx(now, cv2.MORPH_GRADIENT, BLOCK)
            along = cv2.absdiff(now, cv2.blur(self.plate(i, j), (3, 3)))
            held = ((gap < FAINT) & (along > 2 * FAINT)).astype(np.uint8)
            gap = np.minimum(gap, cv2.subtract(along, slope // 5))
            reach = 2 * int(np.ceil(self.moved(i, j))) + 3
            if reach < 25:  # beside something fixed to the screen, the moving picture shows what was hidden
                gap *= 1 - cv2.dilate(cv2.morphologyEx(held, cv2.MORPH_OPEN, BLOCK[:2, :2]), np.ones((reach, reach), np.uint8))
            inside = cv2.warpAffine(np.ones_like(gap), self.carry(i, j)[:2], (self.w, self.h))
            gap *= cv2.erode(inside, BLOCK, borderValue=0)  # what the camera has only just uncovered is not a change
        return gap


def _similarity(dx: float, dy: float, grow: float, angle: float, cx: float, cy: float) -> np.ndarray:
    c, s = np.exp(grow) * np.cos(angle), np.exp(grow) * np.sin(angle)
    return np.array([[c, -s, cx + dx - c * cx + s * cy], [s, c, cy + dy - s * cx - c * cy], [0, 0, 1]])


def _rhythm(repeat: np.ndarray, ms: np.ndarray) -> np.ndarray:
    """Copies that come in short runs again and again: 24 pictures a second in a 30 file. A still stretch is not that."""
    out = np.zeros(len(repeat), bool)
    short = [(a, b) for a, b in runs(repeat) if b - a <= 3 and a]
    begins = np.array([ms[a] for a, _ in short])
    for a, b in short:
        out[a:b] = (np.abs(begins - ms[a]) < 700).sum() >= 4
    return out


def _paced(repeat: np.ndarray, ms: np.ndarray) -> dict:
    """How many new pictures a second a cartoon, stop motion or a time lapse shows, when each is held for several frames of the file."""
    new = np.flatnonzero(~repeat[1:]) + 1
    held = np.diff(new)
    if len(held) < 6 or np.median(held) < 2 or (held == np.median(held)).mean() < 0.75:
        return {}
    rate = 1000 / float(np.median(np.diff(ms[new])))
    return {"pictures_per_second": round(rate, 1)} if rate < 16 else {}


# Changes grouped into tubes


@dataclass
class Tube:
    """A patch of picture that kept changing. Frame `first` is the first that differs from the one before."""

    first: int
    last: int
    box: tuple[int, int, int, int]  # x0, y0, x1, y1
    cells: np.ndarray
    peak: float
    calm: float = 0.0  # change per frame in its place just before or just after, whichever is stiller
    busy: np.ndarray | None = None  # per frame of the shot, whether anything in its place changed
    own: np.ndarray | bool = True  # pixels that do not belong to a neighbour that came at another time


def _activity(s: Stretch) -> np.ndarray:
    with ThreadPoolExecutor(WORKERS) as pool:
        steps = pool.map(lambda i: _cells(s, s.apart(i - 1, i)), range(1, len(s)))
        return np.stack([np.zeros((s.h // CELL, s.w // CELL), np.float32), *steps])


def _cells(s: Stretch, gap: np.ndarray) -> np.ndarray:
    """The largest change in every cell."""
    return cv2.dilate(gap, np.ones((CELL, CELL), np.uint8), anchor=(0, 0))[: s.h // CELL * CELL : CELL, : s.w // CELL * CELL : CELL].astype(np.float32)


def _slowly(s: Stretch, active: np.ndarray) -> np.ndarray:
    """The same, with what changes too slowly to show from one frame to the next. Beside something quick it lasts as long as that does."""
    lag, out = max(2, round(SLOW_MS / s.frame_ms)), active.copy()

    def one(j: int) -> np.ndarray:
        gap, quick = _cells(s, s.apart(j - lag, j)), active[j - lag + 1 : j + 1] > FAINT
        taken = cv2.dilate(quick.any(0).astype(np.uint8), BLOCK)
        changed = gap > max(FAINT, 3 * np.percentile(gap, 25))
        count, patch = cv2.connectedComponents((changed | (taken > 0)).astype(np.uint8))
        lasts = np.zeros((lag, count), bool)
        for frame, now in zip(lasts, quick):
            frame[patch[now]] = True
        lasts = np.maximum.accumulate(lasts) & np.maximum.accumulate(lasts[::-1])[::-1] | ~lasts.any(0)
        lasts &= np.bincount(patch[changed & (taken == 0)], minlength=count) > 3  # fewer cells are noise
        return np.where(changed & lasts[:, patch], gap, 0)

    ends = range(lag, len(s), lag // 2)
    with ThreadPoolExecutor(WORKERS) as pool:
        for j, found in zip(ends, pool.map(one, ends)):
            span = out[j - lag + 1 : j + 1]
            np.maximum(span, found, out=span)
    return out


def _tubes(s: Stretch, active: np.ndarray) -> tuple[list[Tube], list[Event], np.ndarray, np.ndarray]:
    """Tubes, the long steady moves among them, the cells that are hardly ever at rest, and the frames where the whole picture changed."""
    reach = max(1, round(GAP_MS / s.frame_ms / 2))
    near = np.stack([cv2.dilate(x, BLOCK) for x in highest_near(active, 2 * reach + 1)])
    low = active > np.maximum(np.maximum(FAINT, 2.5 * np.median(active[1:], 0)), SMEAR * near)
    whole = low.mean((1, 2)) > 0.7
    restless = (active > FAINT)[~whole].sum(0) > 0.5 * (~whole).sum()
    low[whole] = False
    grown = np.pad(_spread(low), ((reach, reach), (0, 0), (0, 0))).astype(np.uint8)
    closed = cv2.morphologyEx(grown.reshape(len(grown), -1), cv2.MORPH_CLOSE, np.ones((2 * reach + 1, 1), np.uint8))  # over time
    labels = _patches(closed.reshape(grown.shape)[reach:-reach]) * low
    tubes, steady = [], []
    for tube, k in _cut_out(s, active, labels):
        if s.ms[tube.last] - s.ms[tube.first] > LONG_MS and (move := _steady(s, tube, labels == k)):
            steady.append(move)
        elif tube.cells.mean() > 0.6 or s.ms[tube.last] - s.ms[tube.first] > LONG_MS:
            # Many things in a row grew together. Busy and quiet stretches are taken apart and looked at on their own.
            mine = labels == k
            count = mine.sum((1, 2))
            busy = count > max(8, 0.1 * count.max())
            for stretch in (busy, ~busy):
                pieces = _patches(_spread(mine & stretch[:, None, None]))
                tubes += [piece for piece, _ in _cut_out(s, active, pieces * mine)]
        else:
            tubes += _staggered(s, active, tube)
    tubes = _chained(s, active, tubes)
    for tube in tubes:
        sides = [active[max(tube.first - 5, 1) : tube.first - 1], active[tube.last + 2 : tube.last + 6]]
        tube.busy = active[:, tube.cells].max(1) > FAINT / 2
        tube.calm = min((float(np.median(x.mean(0)[tube.cells])) for x in sides if len(x)), default=0.0)
    return tubes, steady, restless, whole


def _steady(s: Stretch, tube: Tube, mine: np.ndarray) -> Event | None:
    """One small thing that goes its way for long, at one speed and in one size. None if that is not what the patch is."""
    a, b, span = tube.first, tube.last, s.ms[tube.last] - s.ms[tube.first]
    frame, *at = np.nonzero(mine[a : b + 1])
    frames, row = np.unique(frame, return_inverse=True)
    beside = cv2.resize(tube.cells.astype(np.uint8), (s.w, s.h), interpolation=cv2.INTER_NEAREST) == 0
    if not beside.any() or len(frames) < 0.8 * (b - a + 1) or (cv2.absdiff(s.luma[a - 1], s.luma[b])[beside] > CLEAR).mean() > 0.01:  # not by the camera's path: alone on a plain page the thing itself bends it
        return None
    low, high = np.full((len(frames), 2), 1 << 30), np.zeros((len(frames), 2), int)
    np.minimum.at(low, row, np.stack(at[::-1], 1))
    np.maximum.at(high, row, np.stack(at[::-1], 1) + 1)
    middle, size = (low + high) * CELL / 2, np.percentile((high - low) * CELL, (10, 50, 90), axis=0)
    t = (s.ms[a + frames] - s.ms[a]) / span
    way, begin = np.polyfit(t, middle, 1)
    off = np.linalg.norm(middle - begin - t[:, None] * way, axis=1)
    if size[1].max() > min(s.w, s.h) / 4 or np.ptp(size[::2], 0).max() > 2 * CELL or np.percentile(off, 90) > CELL or np.hypot(*way) < 3 * size[1].max():
        return None
    boxes = []
    for i, far, centre in ((a - 1, b, begin), (b, a - 1, begin + way)):  # its outline, where it is at one end and not at the other
        x0, y0, x1, y1 = (int(v) for v in np.clip([*(centre - size[1] / 2 - CELL), *(centre + size[1] / 2 + CELL)], 0, (s.w, s.h) * 2))
        there = cv2.absdiff(s.luma[i], s.luma[far])[y0:y1, x0:x1]
        mask = np.zeros((s.h, s.w), bool)
        mask[y0:y1, x0:x1] = there > max(CLEAR, 0.5 * there.max(initial=0))
        boxes.append(_mask_box(mask, s.ratio) if mask.any() else _box(centre - 0.5, size[1], s.ratio))
    return _event("move", s.ms[a - 1], s.ms[b], 0.9, s.frame_ms, box_from=boxes[0], box_to=boxes[1], ease="linear", off=round(float(np.median(off)) * s.ratio, 1))


def _spread(mask: np.ndarray) -> np.ndarray:
    """Every cell of (frames, rows, cols) that is set or touches one that is, frame by frame."""
    wide = np.pad(mask, ((0, 0), (1, 1), (1, 1)))
    wide = wide[:, :-2] | wide[:, 1:-1] | wide[:, 2:]
    return wide[..., :-2] | wide[..., 1:-1] | wide[..., 2:]


def _patches(mask: np.ndarray) -> np.ndarray:
    """Numbers the set cells of (frames, rows, cols), one number for all that touch in space or time, corners too, in the order they begin."""
    n, rows, cols = mask.shape
    sheet = np.pad(mask, ((0, 0), (0, 1), (0, 1))).astype(np.uint8)  # the frames one below the other, a free row between
    parts = cv2.connectedComponents(sheet.reshape(-1, cols + 1), connectivity=8, ltype=cv2.CV_32S)[1].ravel()
    cells, count = np.flatnonzero(parts), int(parts.max()) + 1
    joins = []
    for step in (((rows + 1) + y) * (cols + 1) + x for y in (-1, 0, 1) for x in (-1, 0, 1)):  # the nine cells it touches one frame later
        ahead = cells[(cells + step >= 0) & (cells + step < len(parts))]
        ahead = ahead[parts[ahead + step] > 0]
        joins.append(parts[ahead].astype(np.int64) * count + parts[ahead + step])
    home = np.arange(count).tolist()

    def root(k: int) -> int:
        while home[k] != k:
            home[k] = k = home[home[k]]
        return k

    for join in np.unique(np.concatenate(joins)).tolist():
        a, b = root(join // count), root(join % count)
        home[max(a, b)] = min(a, b)
    whole = np.array([root(k) for k in range(count)])[parts[cells]]
    known, first, place = np.unique(whole, return_index=True, return_inverse=True)
    order = np.empty(len(known), np.int32)
    order[np.argsort(first)] = np.arange(1, len(known) + 1)
    parts[cells] = order[place]
    return parts.reshape(n, rows + 1, cols + 1)[:, :rows, :cols]


def _places(labels: np.ndarray) -> list[tuple[slice, ...] | None]:
    """The box around every number from 1 on, None where no cell has it."""
    cells, count = np.nonzero(labels), int(labels.max(initial=0)) + 1
    who, box = labels[cells], []
    for at, size in zip(cells, labels.shape):
        low, high = np.full(count, size), np.zeros(count, int)
        np.minimum.at(low, who, at)
        np.maximum.at(high, who, at + 1)
        box.append(list(zip(low.tolist(), high.tolist())))
    return [tuple(slice(*side) for side in sides) if sides[0][1] else None for sides in zip(*box)][1:]


def _cut_out(s: Stretch, active: np.ndarray, labels: np.ndarray) -> Iterator[tuple[Tube, int]]:
    """The labelled patches that change clearly enough, each with its label."""
    for k, place in enumerate(_places(labels), 1):
        if place is None:
            continue
        mine = labels[place] == k
        times = np.flatnonzero(mine.any((1, 2))) + place[0].start
        y, x = place[1:]
        cells = np.zeros(active.shape[1:], bool)
        cells[y, x] = mine.any(0)
        peak, lasts = float(active[place][mine].max()), times[-1] - times[0] > 2 and cells.sum() > 3
        if cells.sum() < 2 or peak < CLEAR and not (lasts and _cells(s, s.apart(times[0] - 1, times[-1]))[cells].max() > CLEAR):
            continue
        box = (max(0, (x.start - 2) * CELL), max(0, (y.start - 2) * CELL), min(s.w, (x.stop + 3) * CELL), min(s.h, (y.stop + 3) * CELL))
        yield Tube(int(times[0]), int(times[-1]), box, cells, peak), k


def _staggered(s: Stretch, active: np.ndarray, tube: Tube) -> list[Tube]:
    """Things that touch but come one after another. The cells of one thing change around one moment, or sweep on without a gap when it travels."""
    ys, xs = np.nonzero(tube.cells)
    change = active[tube.first : tube.last + 1, ys, xs]
    change = change * (change > FAINT)
    when = s.ms[tube.first : tube.last + 1] @ change / np.maximum(change.sum(0), 1e-6)
    order, least = np.argsort(when), max(4, len(xs) // 30)  # fewer cells are stragglers of the same thing
    waits = np.diff(when[order])[least - 1 : 1 - least]
    if not len(waits):
        return [tube]
    cut = int(waits.argmax()) + least
    groups = order[:cut], order[cut:]
    if waits.max() < STAGGER_MS or any(np.ptp(np.percentile(when[g], (10, 90))) > waits.max() for g in groups):
        return [tube]
    side = np.zeros(tube.cells.shape, np.float32)
    side[ys[groups[0]], xs[groups[0]]], side[ys[groups[1]], xs[groups[1]]] = -1, 1
    side = cv2.blur(side, (5, 5), borderType=cv2.BORDER_CONSTANT)[ys, xs]  # a stray cell goes with those around it
    if min((side > 0).sum(), (side <= 0).sum()) < least:
        return [tube]
    before, between = max(tube.first - 1, 0), int(np.searchsorted(s.ms, when[order[cut - 1 : cut + 1]].mean()))
    early, out = 2.0 * s.apart(before, between) > s.apart(before, tube.last), []
    for mine, own in ((side <= 0, early), (side > 0, ~early)):
        y, x, times = ys[mine], xs[mine], tube.first + np.flatnonzero(change[:, mine].any(1))
        cells = np.zeros_like(tube.cells)
        cells[y, x] = True
        box = max(0, (x.min() - 2) * CELL), max(0, (y.min() - 2) * CELL), min(s.w, (x.max() + 4) * CELL), min(s.h, (y.max() + 4) * CELL)
        out += _staggered(s, active, Tube(int(times[0]), int(times[-1]), tuple(map(int, box)), cells, float(change[:, mine].max()), own=tube.own & own))
    return out


def _chained(s: Stretch, active: np.ndarray, tubes: list[Tube]) -> list[Tube]:
    """Something small and fast leaves patches that do not touch. One that begins right where and when another ends goes on with it."""
    out: list[Tube] = []
    for tube in sorted(tubes, key=lambda t: (t.first, t.last)):
        begins = _seat(active[tube.first], tube)
        for old in out:
            if not (-1 <= tube.first - old.last <= 1 and tube.last > old.last):
                continue
            ends = _seat(active[old.last], old)
            if np.maximum(begins[:2] - ends[2:], ends[:2] - begins[2:]).max() * CELL < 0.25 * min(s.w, s.h):
                old.last, old.cells, old.peak = tube.last, old.cells | tube.cells, max(old.peak, tube.peak)
                old.box = (*np.minimum(old.box[:2], tube.box[:2]).tolist(), *np.maximum(old.box[2:], tube.box[2:]).tolist())
                break
        else:
            out.append(tube)
    return out


def _seat(active: np.ndarray, tube: Tube) -> np.ndarray:
    """x0, y0, x1, y1 in cells of what changes in one frame of a tube."""
    ys, xs = np.nonzero((active > FAINT) & tube.cells)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) if len(xs) else np.array([0, 0, *active.shape[::-1]])


# Following one thing through a tube


@dataclass(eq=False)
class Thing:
    """Something drawn over the picture: where it covers frame `at`, and that frame without it."""

    at: int
    mask: np.ndarray
    clean: np.ndarray
    change: Event | None = None  # set when it is an altered look of what was there


@dataclass
class Track:
    """One thing, frame by frame: x and y of its centre, log scale, angle, opacity."""

    frames: np.ndarray
    pose: np.ndarray
    worth: float  # share of the change it explains, over the whole tube
    size: np.ndarray
    thing: Thing
    before: bool  # already there when the tube began
    after: bool

    def carry(self, j: int) -> np.ndarray:
        """Where the thing goes from the frame it was cut out of to its place in row j."""
        k = int(np.argmin(np.abs(self.frames - self.thing.at)))
        (x, y, grow, angle), (x1, y1, grow1, angle1) = self.pose[k, :4], self.pose[j, :4]
        return _similarity(x1 - x, y1 - y, grow1 - grow, angle1 - angle, x, y)


def _shift(image: np.ndarray, m: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(image, m[:2], image.shape[::-1], borderMode=cv2.BORDER_CONSTANT)


def _render(pose: np.ndarray, layer: np.ndarray, cover: np.ndarray, centre: np.ndarray, corner, shape):
    m = _similarity(pose[0] - centre[0], pose[1] - centre[1], pose[2], pose[3], *centre)[:2]
    m[:, 2] -= corner
    return cv2.warpAffine(layer, m, shape[::-1]), cv2.warpAffine(cover, m, shape[::-1])


def _settle(image, plate, layer, cover, centre, pose) -> np.ndarray:
    """Move, scale, turn and fade the layer until it looks like the image over the plate."""
    whole = float(cover.sum())
    size = max(np.sqrt(whole), 4)
    x0, y0, x1, y1 = _window(pose, layer, image.shape)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return pose
    image, plate = image[y0:y1, x0:x1], plate[y0:y1, x0:x1]
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    pose = pose.copy()
    best, best_cost = pose.copy(), np.inf
    for _ in range(6):
        drawn, seen = _render(pose, layer, cover, centre, (x0, y0), image.shape)
        change = drawn - seen * plate
        error = image - plate - pose[4] * change
        far = np.abs(error)
        cost = float(np.where(far < 8, far**2 / 16, far - 4).mean())  # what the weights below make smaller at every step
        if cost >= best_cost:
            break
        best, best_cost = pose.copy(), cost
        gx, gy = (pose[4] * (cv2.Sobel(drawn, cv2.CV_32F, *way, scale=1 / 8) - plate * cv2.Sobel(seen, cv2.CV_32F, *way, scale=1 / 8)) for way in ((1, 0), (0, 1)))
        x, y = xs - pose[0], ys - pose[1]
        j = np.stack([-gx, -gy, -(gx * x + gy * y), gx * y - gy * x, change]).reshape(5, -1)
        weighted = j / np.maximum(1, far / 8).ravel()
        lhs = (weighted @ j.T).astype(float)
        cut_off = seen.sum() < 0.93 * whole * np.exp(2 * pose[2])  # the picture's edge hides part: only its place can be read
        lhs[np.diag_indices(5)] += np.array([1, 1, *([1e9] * 3 if cut_off else [size**2 / 6, size**2 / 6, 100])]) + 1e-3 * np.diag(lhs)
        move = np.clip(np.linalg.solve(lhs, weighted @ error.ravel()), -STRIDE, STRIDE)
        if np.abs(move[:2]).max() < 0.03 and np.abs(move[2:4]).max() * size < 0.06 and abs(move[4]) < 0.03:
            break
        pose += move
        pose[2], pose[4] = np.clip(pose[2], -4, 1.5), np.clip(pose[4], 0, 1.1)
    return best


STRIDE = np.array([6, 6, 0.3, 0.3, 0.4])  # the most one round of fitting may change
WIDER = ((0, 0.25), (0, -0.25), (0, 0.55), (0, -0.55), (0.2, 0), (-0.2, 0), (0.45, 0), (-0.45, 0))  # log scale, angle


def _window(pose: np.ndarray, layer: np.ndarray, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """x0, y0, x1, y1 around the layer at this pose, inside the picture."""
    radius = np.hypot(*layer.shape) / 2 * np.exp(pose[2]) + 6
    x, y, r = float(pose[0]), float(pose[1]), float(radius)
    inside = lambda at, side: int(min(max(at, 0), side))
    return inside(x - r, shape[1]), inside(y - r, shape[0]), inside(x + r + 1, shape[1]), inside(y + r + 1, shape[0])


def _rate(image, plate, layer, cover, centre, bare, pose) -> tuple[float, np.ndarray]:
    """How much of the change stays unexplained with the layer at this pose. `bare` is the change with no layer at all."""
    pose = np.array([*pose[:4], max(pose[4], 0.3)])
    x0, y0, x1, y1 = _window(pose, layer, image.shape)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return np.inf, pose
    here = np.s_[y0:y1, x0:x1]
    drawn, seen = _render(pose, layer, cover, centre, (x0, y0), (y1 - y0, x1 - x0))
    error = np.abs(image[here] - plate[here] - pose[4] * (drawn - seen * plate[here]))
    return float(np.minimum(error, 40).sum() - bare[here].sum()), pose


def _outline(gap: np.ndarray, size: np.ndarray, pose: np.ndarray) -> np.ndarray | None:
    """Place and scale read from the outline of what differs from the plate. A side cut off by the picture's edge says nothing."""
    mask = gap > max(10, 0.35 * float(gap.max()))
    if mask.sum() < 8:
        return None
    out, grow, sides = pose.copy(), [], []
    for axis in (0, 1):
        line, length = np.flatnonzero(mask.any(axis)), gap.shape[1 - axis]
        sides.append((line[0], line[-1], line[0] > 1, line[-1] < length - 2))
        if sides[-1][2] and sides[-1][3]:
            grow.append(np.log((line[-1] - line[0] + 1) / size[axis]))
    if len(grow) == 2 and abs(grow[0] - grow[1]) < 0.3:
        out[2:4] = np.mean(grow), 0
    for axis, (low, high, open_low, open_high) in enumerate(sides):
        half = size[axis] * np.exp(out[2]) / 2
        if open_low == open_high:
            out[axis] = (low + high) / 2
        else:
            out[axis] = low + half if open_low else high - half
    return out


def _follow(s: Stretch, tube: Tube, thing: Thing, frames: range, alone: bool = False) -> Track | None:
    """Follow a thing through `frames`, over the picture as it is without it. If `alone`, it must explain the whole tube."""
    origin = tube.box[:2]
    crop = np.s_[tube.box[1] : tube.box[3], tube.box[0] : tube.box[2]]
    mask = thing.mask[crop].astype(np.float32)
    area = mask.sum()
    if area < 12:
        return None
    shrink = 2 ** int(np.clip(np.floor(np.log2(np.sqrt(area) / 20)), 0, 3))

    def small(image: np.ndarray, by: int = shrink) -> np.ndarray:
        size = max(1, image.shape[1] // by), max(1, image.shape[0] // by)
        whole = image[: size[1] * by, : size[0] * by].astype(np.float32)  # a cut row costs less than a scale that is slightly off
        return cv2.resize(whole, size, interpolation=cv2.INTER_AREA) if by > 1 else whole

    cover = cv2.GaussianBlur(small(mask), (3, 3), 0.6)
    ys, xs = np.nonzero(cover > 0.5)
    if len(xs) < 6:
        return None
    ends = np.array([np.flatnonzero(mask.any(axis))[[0, -1]] + (0, 1) for axis in (0, 1)]) / shrink
    centre, size = ends.mean(1) - 0.5, np.ptp(ends, 1)
    tight = np.s_[max(ys.min() - 2, 0) : ys.max() + 3, max(xs.min() - 2, 0) : xs.max() + 3]
    bare = small(np.where(thing.mask, thing.clean, s.luma[thing.at])[crop]) * (1 - cover)
    layer, cover = ((small(s.luma[thing.at][crop]) - bare) * (cover > 0))[tight], cover[tight]  # so that it gives back the frame it was cut out of
    inner = centre - (tight[1].start, tight[0].start)
    coarse = 2 if size.min() > 14 else 1
    rough = (small(layer, 2), small(cover, 2), inner / 2 - 0.25)
    unit = np.array([1 / coarse, 1 / coarse, 1, 1, 1])  # from this size to the size places are searched at
    half = np.array([0.25, 0.25, 0, 0, 0]) * (coarse - 1)
    room = small(_room(s, tube)[crop]) > 0
    pose, speed, lost = np.array([*centre, 0, 0, 1.0]), np.zeros(5), 0
    used, poses, fits = [], [], []
    stride = max(1 + (tube.last - tube.first) // SAMPLES, round(25 / s.frame_ms) if tube.last - tube.first > 16 else 1)
    for i in frames:
        if tube.first + 3 < i < tube.last - 3 and (i - tube.first) % stride:
            continue
        if used and not tube.busy[max(i, used[-1])] and abs(i - used[-1]) == 1 and s.moved(used[-1], i) < 0.05:
            used, poses, fits = [*used, i], [*poses, pose], [*fits, fits[-1]]
            continue
        image, plate = small(s.luma[i][crop]), small(s.carried(thing.clean, thing.at, i)[crop])
        gap = np.abs(cv2.blur(image - plate, (3, 3)))
        look = (small(image, 2), small(plate, 2), *rough) if coarse > 1 else (image, plate, layer, cover, inner)
        bare = np.minimum(np.abs(look[0] - look[1]), 40)
        ahead = pose + speed * abs(i - used[-1]) if used else pose
        reach = size * np.exp(pose[2]) * 0.8 + 4
        (left, top), (right, low) = (np.clip(ahead[:2] + k * reach, 0, image.shape[::-1]).astype(int) for k in (-1, 1))
        near = np.zeros_like(gap)
        near[top:low, left:right] = gap[top:low, left:right]
        # What is left of the change once the layer is drawn, as a share of all change near it.
        nearby = float(np.minimum(near, 40).sum()) / coarse**2 + 1
        rated = [_rate(*look, bare, ahead * unit - half)]
        if rated[0][0] > -0.8 * nearby:
            rated += [_rate(*look, bare, start * unit - half) for start in (pose, _outline(gap, size, pose), _outline(near, size, pose)) if start is not None]
        half_size = size * np.exp(pose[2]) / 2
        whole = (ahead[:2] > half_size - 2).all() and (ahead[:2] + half_size < np.add(image.shape[::-1], 1)).all()  # a sliver at the edge fits at any scale
        if whole and min(rated, key=lambda r: r[0])[0] > -0.6 * nearby and (not fits or fits[-1] > 0.5):
            rated += [_rate(*look, bare, (pose + (0, 0, grow, turn, 0)) * unit - half) for grow, turn in WIDER]
        rated.sort(key=lambda r: r[0])
        if coarse > 1:
            rated = [_rate(*look, bare, _settle(*look, start)) for _, start in rated[: 1 if len(rated) < 2 or rated[1][0] > 0.6 * rated[0][0] else 2]]
        start = min(rated, key=lambda r: r[0])[1]
        found = _settle(image, plate, layer, cover, inner, (start + half) / unit)
        x0, y0, x1, y1 = _window(found, layer, image.shape)
        visible = 0.0
        if x1 - x0 > 2 and y1 - y0 > 2:
            here = np.s_[y0:y1, x0:x1]
            drawn, seen = _render(found, layer, cover, inner, (x0, y0), (y1 - y0, x1 - x0))
            due = found[4] * np.abs(drawn - seen * plate[here]) * seen  # what it must change here, against what did change
            if due.sum() < FAINT * seen.sum() or (gap[here] * seen).sum() > 0.3 * due.sum():
                visible = seen.sum() * found[4]
        if visible < 0.02 * cover.sum() or found[4] < 0.05:
            lost += 1
            if lost > 1:
                break
            continue
        lost = 0
        spare = 2 + (0.2 * cv2.morphologyEx(image, cv2.MORPH_GRADIENT, BLOCK) if s.moved(thing.at, i) >= 0.05 else 0)
        change = np.maximum(gap - spare, 0)
        far = change * (gap > 8) * room
        change = np.where(cv2.dilate(seen, np.ones((5, 5))) > 0.1, change[here], far[here] * (alone | (cv2.dilate(seen, np.ones((17, 17))) > 0.1)))
        error = np.maximum(np.abs(cv2.blur(image[here] - plate[here] - found[4] * (drawn - seen * plate[here]), (3, 3))) - (spare if np.isscalar(spare) else spare[here]), 0) * (change > 0)
        beyond = float(far.sum() - far[here].sum()) if alone else 0.0
        error, change, about = float(error.sum()) + beyond, float(change.sum()) + beyond, float(seen.sum())
        used.append(i)
        poses.append(found)
        fits.append(1 - error / change if change > about else float(error < about))
        moving = [f for i, f in zip(used, fits) if tube.first <= i <= tube.last]
        if len(fits) % 4 == 0 and (np.mean(fits) < 0.5 or len(moving) > 3 and np.mean(moving) < 0.5):
            return None
        if len(fits) > 4 and max(fits[-3:]) < 0.1:
            break
        speed = np.array([*(found - pose)[:2], 0, 0, 0]) / abs(used[-1] - used[-2]) if len(poses) > 1 else speed
        pose = found
    there = np.flatnonzero(np.array(fits) > 0.3)
    if len(there) < 2:
        return None
    there = slice(there[0], there[-1] + 1)
    explained = dict(zip(used[there], np.clip(fits[there], 0, 1)))
    for i in frames:  # frames without the thing must show the picture without it
        if tube.first <= i <= tube.last and i not in explained and not used[0] < i < used[-1] and not used[-1] < i < used[0]:
            gap = np.abs(cv2.blur(small(s.luma[i][crop]) - small(s.carried(thing.clean, thing.at, i)[crop]), (3, 3)))
            explained[i] = float((gap > 12).sum() < 0.1 * cover.sum())
    worth = float(np.mean([v for i, v in explained.items() if tube.first <= i <= tube.last] or [0]))
    used, poses, fits = used[there], poses[there], fits[there]
    order = np.argsort(used)
    used, pose = np.array(used)[order], np.array(poses)[order]
    pose[:, :2] = (pose[:, :2] + 0.5) * shrink - 0.5 + origin
    return Track(used, pose, worth, size * shrink, thing, used[0] < tube.first, used[-1] > tube.last or used[-1] == len(s) - 1)


def _step(image: np.ndarray, part: np.ndarray) -> float:
    """How clearly an outline runs around `part`: sharp along it, and different inside from outside."""
    p = part.astype(np.uint8)
    ring = (cv2.dilate(p, BLOCK, iterations=2) - cv2.erode(p, BLOCK, iterations=2)) > 0
    if not ring.any():
        return 3.0
    sharp = np.percentile(cv2.morphologyEx(image, cv2.MORPH_GRADIENT, BLOCK)[ring], 70)
    sides = []
    for band in (p - cv2.erode(p, BLOCK, iterations=3), cv2.dilate(p, BLOCK, iterations=4) - cv2.dilate(p, BLOCK)):
        share = cv2.GaussianBlur(band.astype(np.float32), (0, 0), 2.5)
        sides.append(cv2.GaussianBlur(band * image.astype(np.float32), (0, 0), 2.5) / np.maximum(share, 1e-3))
    return float(np.sqrt((sharp + 3) * (np.abs(sides[0] - sides[1])[ring].mean() + 3)))


def _room(s: Stretch, tube: Tube) -> np.ndarray:
    """1 where the tube is, with a margin of one cell."""
    room = np.zeros((s.h, s.w), np.uint8)
    near = cv2.dilate(tube.cells.astype(np.uint8), BLOCK).repeat(CELL, 0).repeat(CELL, 1)
    room[: near.shape[0], : near.shape[1]] = near
    return room * tube.own


def _parts(s: Stretch, tube: Tube, a: int, b: int) -> list[tuple[np.ndarray, float]]:
    """The patches that differ between frames a and b, largest first. The number is above 0 when the patch shows a thing at b."""
    x0, y0, x1, y1 = tube.box
    crop = np.s_[y0:y1, x0:x1]
    gap, room = s.apart(a, b)[crop], _room(s, tube)[crop] > 0
    mask = _solid(_differs(gap) & room)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask.astype(np.uint8), BLOCK, iterations=2))
    labels *= mask
    sizes = np.bincount(labels.ravel(), minlength=count)[1:]
    now, old, out = s.luma[b][crop], s.plate(a, b)[crop], []
    parts = [labels == k + 1 for k in np.argsort(-sizes)[:6] if sizes[k] >= max(10, 0.03 * sizes.max())]
    whole = _card(now, old, np.any(parts, 0)) if len(parts) > 1 else None
    for part, lean in [whole] if whole else [_card(now, old, part) or (part, float(np.log(_step(now, part) / _step(old, part)))) for part in parts]:
        full = np.zeros((s.h, s.w), bool)
        full[crop] = part
        out.append((full, lean))
    return out


def _card(now: np.ndarray, old: np.ndarray, part: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The whole card a patch belongs to, when a frame runs all around it in one of two pictures only.

    Over another card of the same colour only its edge and its writing show in the difference.
    """
    (y0, *_, y1), (x0, *_, x1) = (np.flatnonzero(part.any(axis))[[0, 0, -1]] for axis in (1, 0))
    line = np.zeros(part.shape, np.uint8)
    cv2.rectangle(line, (int(x0), int(y0)), (int(x1), int(y1)), 1)
    line[[0, 1, -2, -1]] = line[:, [0, 1, -2, -1]] = 0  # the edge of the picture is no frame
    framed = [(cv2.morphologyEx(image, cv2.MORPH_GRADIENT, BLOCK)[line > 0] > FAINT).mean() if line.any() else 0 for image in (now, old)]
    if abs(framed[0] - framed[1]) < 0.5 or max(framed) < 0.65:
        return None
    card = np.zeros(part.shape, bool)
    card[y0 : y1 + 1, x0 : x1 + 1] = True
    return card, float(np.sign(framed[0] - framed[1]))


def _differs(gap: np.ndarray) -> np.ndarray:
    """Where a change is real and not the smear of a stronger one beside it."""
    return gap > np.maximum(CLEAR, SMEAR * cv2.dilate(gap, np.ones((9, 9), np.uint8)))


def _solid(mask: np.ndarray) -> np.ndarray:
    closed = cv2.morphologyEx(np.pad(mask, 3).astype(np.uint8), cv2.MORPH_CLOSE, CROSS, iterations=2)[3:-3, 3:-3]
    outside = cv2.connectedComponents(1 - np.pad(closed, 1), connectivity=4)[1]  # what the free rim round the picture reaches is no hole
    return (outside != outside[0, 0])[1:-1, 1:-1]


def _without(s: Stretch, at: int, other: int, hide: np.ndarray) -> np.ndarray:
    """Frame `other` as seen from frame `at`, but with frame `at` itself wherever `hide` is set."""
    return np.where(hide, s.luma[at], s.plate(other, at))


def _around(s: Stretch, tube: Tube) -> range:
    return range(max(tube.first - 1 - REST, 0), min(tube.last + REST, len(s) - 1) + 1)


def _recall(s: Stretch, tube: Tube, parts: list[tuple[np.ndarray, float]], known: list[Thing]) -> tuple[list[Track], list[tuple[np.ndarray, float]]]:
    """Follow the things already known to be here. Returns their tracks and the patches they do not account for."""
    before, tracks = max(tube.first - 1, 0), []
    gap = s.apart(before, tube.last) if known and parts else None
    changed = np.any([np.zeros((s.h, s.w), bool), *(p for p, _ in parts)], 0)
    cells = tube.cells.repeat(CELL, 0).repeat(CELL, 1)
    touched = np.pad(cells, ((0, s.h - cells.shape[0]), (0, s.w - cells.shape[1])))
    for thing in list(known):
        outline = cv2.morphologyEx(thing.mask.astype(np.uint8), cv2.MORPH_GRADIENT, BLOCK) > 0  # all that changes when something plain grows
        if (thing.mask & touched).sum() < 0.15 * thing.mask.sum() and (outline & touched).sum() < 0.5 * outline.sum() or len(tracks) > 5:
            continue
        mask = max((thing.mask, _shift(thing.mask.astype(np.uint8), s.carry(thing.at, before)) > 0), key=lambda m: _step(s.luma[before], m))
        clean = s.carried(thing.clean, thing.at, before)
        whole = mask.astype(np.uint8)
        edge = (cv2.morphologyEx(whole, cv2.MORPH_GRADIENT, BLOCK) > 0) & (cv2.absdiff(s.luma[before], clean) > CLEAR)
        rim = (cv2.dilate(edge.astype(np.uint8), BLOCK, iterations=2) > 0) & (cv2.dilate(whole, BLOCK) == 0)  # one that grows leaves its old edge as it was, but not what lay around it
        if parts and edge.any() and all((gap[place] < CLEAR).mean() > 0.5 for place in (edge, rim) if place.any()):
            continue  # it stays where it is, and something else came or went over it
        track = _follow(s, tube, Thing(before, mask, clean), _around(s, tube))
        if track and track.before and track.worth > 0.6:
            known.remove(thing)
            tracks.append(track)
            changed &= cv2.dilate((mask | (_shift(mask.astype(np.uint8), track.carry(-1)) > 0)).astype(np.uint8), CROSS, iterations=3) == 0
    return tracks, [(p, o) for p, o in parts if (p & changed).sum() > 0.5 * p.sum()]


def _best_track(s: Stretch, tube: Tube, parts: list[tuple[np.ndarray, float]], alone: bool = True) -> Track | None:
    """Try the thing as it rests after the tube and as it rested before, and keep the one that explains more."""
    before, after, ahead = max(tube.first - 1, 0), tube.last, _around(s, tube)
    tries = []
    if parts:
        changed = np.any([p for p, _ in parts], 0)
        came = np.any([changed & False, *(p for p, o in parts if o > -0.1)], 0)
        left = np.any([changed & False, *(p for p, o in parts if o < 0.1)], 0)
        new = Thing(after, came if came.any() else changed, _without(s, after, before, left & ~came)), ahead[::-1]
        old_mask, old_came = (_shift(m.astype(np.uint8), s.carry(after, before)) > 0 for m in (left if left.any() else changed, came & ~left))
        old = Thing(before, old_mask, _without(s, before, after, old_came)), ahead
        lean = sum(o * p.sum() for p, o in parts) / changed.sum()
        tries = [new, old] if lean >= 0 else [old, new]
    best = None
    for thing, frames in tries:
        track = _follow(s, tube, thing, frames, alone)
        if track and (best is None or _merit(track) > _merit(best)):
            best = track
        if best and best.worth > 0.97:
            return best
    if parts:
        return best
    guest = _guest(s, tube)  # it came and went: the picture ends as it began
    if guest is None:
        return best
    a, b = _follow(s, tube, guest, range(guest.at, ahead[0] - 1, -1)), _follow(s, tube, guest, range(guest.at + 1, ahead[-1] + 1))
    if a and b:
        a = Track(np.append(a.frames, b.frames), np.concatenate([a.pose, b.pose]), (a.worth + b.worth) / 2, a.size, guest, a.before, b.after)
    return max((x for x in (best, a or b) if x), key=_merit, default=None)


def _merit(track: Track) -> float:
    """Something that is there before and after is the better story than one thing fading while another comes."""
    return track.worth + 0.1 * (track.before and track.after)


def _told(active: np.ndarray, tube: Tube, track: Track) -> bool:
    """The tube is only the other side of a thing already followed, or what that uncovers: it changes where the thing is, and when."""
    if tube.first < track.frames[0] or tube.first > track.frames[-1]:
        return False
    inside = []
    for i in range(tube.first, tube.last + 1):
        changed = (active[i] > FAINT) & tube.cells
        if changed.any():
            rows = np.searchsorted(track.frames, (i - 1, i)).clip(max=len(track.frames) - 1)
            there = np.any([_shift(track.thing.mask.astype(np.uint8), track.carry(row)) for row in rows], 0).astype(np.uint8)
            there = cv2.dilate(there, np.ones((2 * CELL + 1, 2 * CELL + 1), np.uint8))[: changed.shape[0] * CELL : CELL, : changed.shape[1] * CELL : CELL]
            inside.append((there[changed] > 0).mean())
    return bool(inside) and float(np.mean(inside)) > 0.8


def _guest(s: Stretch, tube: Tube) -> Thing | None:
    """What is on screen in the frame of the tube that differs most from the picture before it."""
    x0, y0, x1, y1 = tube.box
    before, best = max(tube.first - 1, 0), None
    for i in range(tube.first, tube.last + 1):
        gap = s.apart(before, i)[y0:y1, x0:x1]
        mask = _differs(gap)
        if best is None or mask.sum() > best[0]:
            best = mask.sum(), i, mask
    if best[0] < 12:
        return None
    full = np.zeros((s.h, s.w), bool)
    full[y0:y1, x0:x1] = _solid(best[2])
    return Thing(best[1], full, s.plate(before, best[1]))


def _landed(s: Stretch, track: Track) -> Thing:
    """The followed thing where it came to rest."""
    at = int(track.frames[-1])
    mask = _shift(track.thing.mask.astype(np.uint8), track.carry(-1)) > 0
    return Thing(at, mask, s.carried(track.thing.clean, track.thing.at, at))


# From tracks to events


def _box(centre: np.ndarray, size: np.ndarray, ratio: float) -> list[int]:
    x, y = centre + 0.5 - size / 2
    return [round(float(v) * ratio) for v in (x, y, *size)]


def _mask_box(mask: np.ndarray, ratio: float) -> list[int]:
    ys, xs = np.nonzero(mask)
    return [round(float(v) * ratio) for v in (xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1)]


def _event(kind: str, start: float, end: float, conf: float, err: float, **data) -> Event:
    return Event("picture", kind, float(start), float(end), conf, err, "motion", data)


def _describe(s: Stretch, tube: Tube, track: Track, alive: bool = False) -> list[Event]:
    """A followed thing in words: how it came, moved, changed or left."""
    ms, pose, fade, reach = s.ms[track.frames], track.pose, track.pose[:, 4], float(np.sqrt(track.size.prod()))
    solid = fade > 0.12
    if solid.sum() < 2:
        return []
    if track.before and track.after:
        along = np.array([(s.carry(track.frames[0], i) @ (*pose[0, :2], 1))[:2] for i in track.frames])
        if np.abs(pose[:, :2] - along).max() < 0.15 * np.ptp(along, 0).max() + 0.3 < np.ptp(along, 0).max():
            return []  # it stands still on a page that the camera moves over
    turned = abs(np.median(pose[solid][-3:, 3]) - np.median(pose[solid][:3, 3])) > np.radians(TURN)
    shape = np.column_stack([pose[:, :2], np.exp(pose[:, 2]) * reach / 2, pose[:, 3] * reach / 2])
    first, last = s.ms[max(tube.first - 1, 0)], s.ms[tube.last]
    sides = track.size * np.exp(pose[:, 2:3])
    corner = pose[:, :2] - sides / 2
    shown = ((np.minimum(corner + sides, (s.w, s.h)) - np.maximum(corner, 0)).clip(0) / sides).prod(1)
    inside = [shown[j] > 0.97 for j in (0, -1)]
    fades = float(np.ptp(fade)) > 0.4 and int(((fade > 0.15) & (fade < 0.85)).sum()) > 1
    if fades:
        pads = [(1 - there) * REST for there in (track.before, track.after)]  # just before it came and after it went there was nothing
        when = ms[0] + s.frame_ms * np.arange(-pads[0], 0), ms, ms[-1] + s.frame_ms * np.arange(1, pads[1] + 1)
        faded = fit_ease(np.concatenate(when), np.pad(fade, pads)[:, None] * 40, first, last)
    if track.before:
        floor, hidden = -np.inf, 1
    elif inside[0]:
        floor, hidden = (min(faded["start"], ms[0]) if fades else min(ms[0], s.ms[tube.first])) - s.frame_ms, 1
    else:
        floor, hidden = 2 * ms[0] - last, 0.25  # it starts out of sight, but not far away
    roof = np.inf if track.after or not inside[1] else ms[-1] + s.frame_ms
    leaves = not track.after and not inside[1]
    if leaves:
        roof = ms[-1] + 1.5 * s.frame_ms
    limits = {"begins": (floor, np.inf if track.before or inside[0] else ms[0] - 1), "ends": (-np.inf, roof), "leaves": leaves, "hidden": hidden, "weight": (np.minimum(shown + 0.02, 0.5) * np.minimum(fade, 1) ** 2)[solid]}  # a sliver or a shadow of it is hard to place
    fit = fit_ease(ms[solid], shape[solid, :3], first, last, **limits)
    if fades:  # what fades and moves does both together, unless the numbers speak against it
        a, b = faded["start"], faded["end"]
        window = {"begins": (a - s.frame_ms, a + s.frame_ms)}, {"ends": (b - s.frame_ms, b + s.frame_ms)}
        tries = [fit_ease(ms[solid], shape[solid, :3], a, b, **limits | bounds) for bounds in (window[0] | window[1], window[0])]
        fit = next((x for x in tries if x["rms"] < 1.25 * fit["rms"] + 0.12), fit)
    whole = fit_ease(ms[solid], shape[solid], first, last, **limits) if turned else None
    if whole and (whole["rms"] < 1.3 * fit["rms"] + 0.2 or np.abs(fit["to"] - fit["from"]).max() < 1):
        fit = whole
    else:
        fit |= {side: np.append(fit[side], 0) for side in ("from", "to")}
    if hidden < 1 and fit["ease"] not in ("in", "in-out"):  # only a slow start tells how far away it began: the others begin where they come into sight
        at, soon = fit["path"](ms[[0, 0]] + (0, 1))[:, :2]
        speed = np.where(np.abs(soon - at) > 1e-4, soon - at, 1e-4)
        ago = (np.where(speed > 0, corner[0] + sides[0], (s.w, s.h) - corner[0]) / np.abs(speed)).min()
        fit["start"], fit["from"][:2] = ms[0] - ago, at - speed * ago
    travel = float(np.hypot(*(fit["to"] - fit["from"])[:2])) * s.ratio
    scale = [max(float(fit[side][2] / (reach / 2)), 0) for side in ("from", "to")]
    grow = scale[1] / max(scale[0], 0.01) if scale[1] > scale[0] else scale[0] / max(scale[1], 0.01)
    turn = float(np.degrees((fit["to"] - fit["from"])[3] / (reach / 2)))
    short = min(s.w, s.h) * s.ratio
    begun, done = fit["path"](ms[solid][[0, -1]])  # what was seen of it
    moves = np.hypot(*(done - begun)[:2]) * s.ratio > 0.012 * short or abs(np.log(done[2] / begun[2])) > np.log(1.05) or abs(turn) > TURN
    if alive and (moves and (grow > 6 or min(scale) ** 2 * track.size.prod() < LARGE * s.w * s.h) or fit["rms"] * s.ratio > 0.04 * max(travel, 0.02 * short)):
        return []
    stray = max(0.5, 0.12 * float(np.ptp(shape[solid, :3], 0).max())) if moves else 0.012 * min(s.w, s.h)
    if max(scale) ** 2 * track.size.prod() > 1.2 * s.w * s.h or fit["rms"] > stray:
        return []  # larger than the picture, or on no one curve: not one thing on one move
    fit["start"] = max(fit["start"], s.ms[0])
    if leaves:  # still on its way when it is last seen
        fit["end"] = s.ms[min(track.frames[-1] + 1, len(s) - 1)]
    close = s.ms[-1] + s.frame_ms
    cut_off = fit["end"] > close + s.frame_ms / 2  # the shot ends before the move does
    fit["end"] = min(fit["end"], close)
    rest = pose[np.abs(track.frames - track.thing.at).argmin()]  # where it is read best
    ends = [(fit[side][:2], k) for side, k in zip(("from", "to"), scale)] if moves else [(rest[:2], np.exp(rest[2]))] * 2
    boxes = [_box(centre, track.size * k, s.ratio) for centre, k in ends]
    for box in boxes:  # beyond the picture's edge a place is only a guess, so stop it there
        box[0], box[1] = (min(max(at, -size), round(full * s.ratio)) for at, size, full in zip(box[:2], box[2:], (s.w, s.h)))
    conf, err = round(min(0.95, track.worth), 2), s.frame_ms * (0.5 if fit["rms"] < 0.5 else 1)
    events = []
    if moves:
        between = int(((ms > fit["start"]) & (ms < fit["end"])).sum())
        data = {"box_from": boxes[0], "box_to": boxes[1], "ease": fit["ease"] if between > (5 if fit["ease"] == "linear" else 3) else "too short to tell"}
        if grow > 1.05:
            data["scale"] = round(float(np.clip(scale[1] / max(scale[0], 1e-3), 0.01, 100)), 2)
        if abs(turn) > TURN:
            data["rotate"] = round(turn)
        if fit["overshoot"] and between > 3:
            data["overshoot"] = round(100 * fit["overshoot"], 1)
        if cut_off:
            data["cut_off"] = True
        if fit["ease"] != "linear":
            data["peak"] = round(max(fit["peak"], fit["start"]))
        data |= {"curve": fit["alike"], "seen": [round(max(v, fit["start"])) for v in fit["seen"]], "off": round(fit["rms"] * s.ratio, 1)}
        events.append(_event("move", fit["start"], fit["end"], conf, err, **data))
    begin, settled = ms[0], fit["end"] if moves else last
    if fades:
        begin, settled = min(begin, faded["start"]), max(faded["end"], fit["end"]) if moves else faded["end"]
    style = "slide" if moves and travel > 0.05 * short else "fade" if fades else "pop"
    if not track.before:
        events.append(_event("appear", begin, max(begin, settled), conf, s.frame_ms / 2, box=boxes[1], style=style))
    if not track.after and track.frames[-1] + 1 < len(s):
        gone = s.ms[track.frames[-1] + 1]
        events.append(_event("vanish", gone, gone, conf, s.frame_ms / 2, box=boxes[0], style=style))
    return events


def _uncovered(s: Stretch, tube: Tube, part: np.ndarray, lean: float) -> Event | None:
    """Something that comes or goes from one side to the other in its place, as when a bar grows: every pixel shows either what was or what will be."""
    a, b = max(tube.first - 1, 0), tube.last
    (y0, *_, y1), (x0, *_, x1) = (np.flatnonzero(part.any(axis))[[0, 0, -1]] for axis in (1, 0))
    crop, sides = np.s_[y0 : y1 + 1, x0 : x1 + 1], np.array([x1 - x0 + 1, y1 - y0 + 1])

    def off(i: int, k: int) -> np.ndarray:
        """How far frame i is from frame k in the place, whether what is there stays on the screen or goes with the camera."""
        return cv2.min(*(cv2.absdiff(s.luma[i][crop], image[crop]) for image in (s.luma[k], s.plate(k, i)))).astype(np.int16)

    gap = off(b, a)
    clear = part[crop] & (gap > 2 * CLEAR)
    if b - a < 4 or clear.mean() < 0.12 or clear.sum() < 40:
        return None
    room = (_room(s, tube) > 0) & (cv2.dilate(part.astype(np.uint8), BLOCK, iterations=3) == 0)
    turned = []
    for i in range(a, b + 1):
        to_old, to_now = off(i, a)[clear], off(i, b)[clear]
        if (np.minimum(to_old, to_now) > 0.25 * gap[clear]).mean() > 0.12 or (s.apart(a, i)[room] > 2 * CLEAR).sum() > 0.03 * clear.sum():
            return None  # it fades, or something passes by outside
        turned.append(to_now < to_old)
    turned = np.array(turned)
    down, across = np.nonzero(clear)
    place = np.column_stack([across / sides[0], down / sides[1], np.ones(len(down))])
    when = len(turned) - turned.sum(0)
    plane = np.linalg.lstsq(place, when, rcond=None)[0]
    side = int(np.abs(plane[:2]).argmax())
    begins = (x0, y0)[side] if plane[side] > 0 else ((s.w, s.h)[side] - 1 - (x1, y1)[side])
    if when.var() < 1 or (when - place @ plane).var() > 0.15 * when.var() or abs(plane[1 - side]) > 0.25 * abs(plane[side]) or begins < 3:
        return None  # in no order, or from beyond the picture's edge, where it may as well slide in
    way = (("left", "right"), ("up", "down"))[side][int(plane[side] > 0)]
    ms, rest = s.ms[a : b + 1], s.frame_ms * np.arange(1, REST + 1)
    share = np.pad(turned.mean(1), REST, constant_values=(0, 1))
    fit = fit_ease(np.concatenate([ms[0] - rest[::-1], ms, ms[-1] + rest]), share[:, None] * sides[side], ms[0], ms[-1])
    data = {"box": _mask_box(part, s.ratio), "style": "wipe", "direction": way}
    if lean < 0:
        return _event("vanish", ms[-1], ms[-1], 0.9, s.frame_ms / 2, **data)
    return _event("appear", max(fit["start"], s.ms[0]), fit["end"], 0.9, s.frame_ms / 2, **data, ease=fit["ease"], curve=fit["alike"])


def _panels(s: Stretch) -> list[tuple[Event, slice, tuple[slice, slice]]]:
    """Panels that slide at the same time, each its own way, with the frames and the cells that each takes up.

    They are looked for before the camera: where they cover most of a page they pass for it, and where they overlap they are one patch to `_tubes`.
    """
    found = []
    busy = np.array([False, *((_cells(s, cv2.absdiff(one, two)) > FAINT).sum() >= 8 for one, two in pairwise(s.luma))])
    for first, stop in runs(bridged(busy, 2)):
        if stop - first < 5 or s.ms[stop - 1] - s.ms[first] > LONG_MS:
            continue
        a, b, slides = max(0, first - REST), min(len(s), stop + REST), []
        for down in (False, True):
            frames = s.luma[a:b].swapaxes(1, 2) if down else s.luma[a:b]
            boxes = _framed(frames[-1])
            slides += _whole([e for box in boxes if (e := _slide(s, frames, s.ms[a:b], box, down))], 0 if down else 1, s) if len(boxes) > 1 else []
        ways = [np.subtract(e.data["box_to"][:2], e.data["box_from"][:2]) for e in slides]
        if len(slides) < 2 or np.ptp(ways, 0).max() <= 2 * s.ratio:  # what goes as one may be the camera
            continue
        beside, places = np.ones((s.h, s.w), bool), []
        for e in slides:
            one, two = (np.array(e.data[k]) / s.ratio / CELL for k in ("box_from", "box_to"))
            (x, y), (u, v) = np.maximum(np.minimum(one, two)[:2].astype(int) - 2, 0), np.ceil(np.maximum(one[:2] + one[2:], two[:2] + two[2:])).astype(int) + 2
            places.append((slice(y, v), slice(x, u)))
            beside[y * CELL : v * CELL, x * CELL : u * CELL] = False
        if beside.any() and (cv2.absdiff(s.luma[a], s.luma[b - 1])[beside] > CLEAR).mean() > 0.01:
            continue  # the page moves as well
        found += [(e, slice(first, stop), place) for e, place in zip(slides, places)]
    return found


def _whole(slides: list[Event], side: int, s: Stretch) -> list[Event]:
    """Panels again from pieces that lie below each other (`side` 1) or beside each other (0) and go the same way together: print on a panel cuts it."""
    kept: list[Event] = []
    for e in sorted(slides, key=lambda e: e.data["box_to"][side]):
        last = kept[-1] if kept else None
        same = last and all(abs(last.data[k][i] - e.data[k][i]) <= 2 * s.ratio for k in ("box_from", "box_to") for i in (1 - side, 3 - side))
        if same and max(abs(last.start - e.start), abs(last.end - e.end)) < s.frame_ms and abs(last.data["box_to"][side] + last.data["box_to"][side + 2] - e.data["box_to"][side]) <= 2 * s.ratio:
            for k in ("box_from", "box_to"):
                last.data[k][side + 2] = e.data[k][side] + e.data[k][side + 2] - last.data[k][side]
        else:
            kept.append(e)
    return kept


def _framed(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """x0, y0, x1, y1 of what stands between two long upright edges and is lighter or darker than what is beside it on both sides."""
    h, w = image.shape
    edge = (cv2.absdiff(image[:, 3:], image[:, :-3]) > 10).astype(np.uint8)
    bars = cv2.morphologyEx(edge, cv2.MORPH_OPEN, np.ones((max(10, h // 16), 1), np.uint8))
    lines = sorted((x + 2 + wide // 2, y, y + tall) for x, y, wide, tall, _ in cv2.connectedComponentsWithStats(bars)[2][1:].tolist() if wide < 12)
    found = []
    if len(lines) > 50:  # a grille, print or a dense texture
        return found
    for i, (x0, top, bottom) in enumerate(lines):
        paired: list[tuple[int, int]] = []
        for x1, low, high in lines[i + 1 :]:
            a, b = max(top, low), min(bottom, high)
            if x0 < 4 or x1 + 5 > w or not 0.08 * w < x1 - x0 < 0.8 * w or b - a < max(h / 14, 0.6 * min(bottom - top, high - low)) or any(min(b, v) - max(a, u) > 0.25 * (b - a) for u, v in paired):
                continue
            rows = image[a:b].astype(np.float32)
            left, right = (rows[:, x0 + 3 : x1 - 3].mean() - rows[:, at].mean() for at in (x0 - 4, x1 + 4))
            if min(abs(left), abs(right)) > 6 and left * right > 0:  # else it is the gap between two
                steps = np.flatnonzero(np.abs(np.diff(rows[:, x0 + 4 : x1 - 4].mean(1))) > 6) + a + 1
                cuts = [a]
                for at in steps.tolist():  # two that come to lie below each other share their sides
                    if min(at - cuts[-1], b - at) > h / 14:
                        cuts.append(at)
                found += [(x0, u, x1, v) for u, v in pairwise([*cuts, b])]
                paired.append((a, b))
    return found


def _slide(s: Stretch, frames: np.ndarray, ms: np.ndarray, box: tuple[int, int, int, int], down: bool) -> Event | None:
    """The way of one panel along its rows to where it stands in the last of `frames`, by its middle rows, which others cover least."""
    x0, y0, x1, y1 = box
    band = frames[:, y0 + (y1 - y0) // 4 : y1 - (y1 - y0) // 4]
    whole, third = band[-1][:, x0 - 4 : x1 + 5], (x1 - x0 + 9) // 3

    def find(row: np.ndarray, part: np.ndarray) -> tuple[float, int]:
        _, like, _, (at, _) = cv2.minMaxLoc(cv2.matchTemplate(row, part, cv2.TM_CCOEFF_NORMED))
        return like, at

    at = []
    for row in band:
        like, x = find(row, whole)
        if like < 0.65:  # partly out of the picture: by the side that still shows
            like, x = find(row, whole[:, :third])
            if like < 0.75 or x + whole.shape[1] < row.shape[1] - 2:
                like, x = find(row, whole[:, -third:])
                x -= whole.shape[1] - third
                if like < 0.75 or x > 2:
                    return None
        at.append(x + 4)
    at, steps = np.array(at, float), np.abs(np.diff(at)).sum()
    away = np.flatnonzero(np.abs(at - at[0]) > 1), np.flatnonzero(np.abs(at - at[-1]) > 1)
    if abs(at[0] - at[-1]) < 8 or steps > 1.25 * abs(at[0] - at[-1]) or away[1][-1] + 1 - (away[0][0] - 1) < 4:
        return None
    fit = fit_ease(ms, at[:, None], ms[away[0][0] - 1], ms[away[1][-1] + 1], begins=(ms[0], np.inf), ends=(-np.inf, ms[-1]))
    if fit["rms"] > 1.5 or fit["end"] - fit["start"] < 3 * s.frame_ms:
        return None
    places = [[round(float(v) * s.ratio) for v in ((y0, x, y1 - y0, x1 - x0) if down else (x, y0, x1 - x0, y1 - y0))] for x in (at[0], at[-1])]
    data = {"box_from": places[0], "box_to": places[1], "ease": fit["ease"], "off": round(fit["rms"] * s.ratio, 1), "curve": fit["alike"], "seen": [round(float(v)) for v in fit["seen"]]}
    return _event("move", fit["start"], fit["end"], 0.9, s.frame_ms, **data | ({"peak": round(fit["peak"])} if fit["ease"] != "linear" else {}))


def _instant(s: Stretch, tube: Tube, parts: list[tuple[np.ndarray, float]], known: list[Thing]) -> list[Event]:
    """What changed from one frame to the next."""
    if not parts:
        return []
    at, mask = tube.first, np.any([p for p, _ in parts], 0)
    balance = sum(o * p.sum() for p, o in parts) / mask.sum()
    kind = "appear" if balance > CAME else "vanish" if balance < -CAME else "change"
    for thing in known:
        there = _shift(thing.mask.astype(np.uint8), s.carry(thing.at, at)) > 0
        if (there & mask).sum() > 0.5 * max(there.sum(), mask.sum()):
            clean = s.carried(thing.clean, thing.at, at)
            bare = cv2.absdiff(s.luma[at], clean)[there].mean() < max(8, 0.4 * cv2.absdiff(s.plate(at - 1, at), clean)[there].mean())
            kind = "vanish" if bare else "change"
            if bare:
                known.remove(thing)
            if bare and thing.change:
                if s.ms[at] - thing.change.start < 1000:
                    thing.change.end = float(s.ms[at])  # pressed and let go is one change
                    return []
                thing.change.kind = "appear"  # it came, stayed and went
            break
    event = _event(kind, s.ms[at], s.ms[at], 0.8, s.frame_ms / 2, box=_mask_box(mask, s.ratio), style="cut")
    if kind != "vanish":
        elsewhere = cv2.dilate(mask.astype(np.uint8), BLOCK, iterations=2) == 0  # something else may have gone there at the same moment
        known.append(Thing(at, mask, _without(s, at, at - 1, elsewhere), event if kind == "change" else None))
    return [event]


def _crisp(s: Stretch, tube: Tube, parts: list[tuple[np.ndarray, float]]) -> bool:
    """In living footage only something large, hard-edged and quick counts as drawn. Parts of a person never do."""
    if not parts or s.ms[tube.last] - s.ms[tube.first] > 1300:
        return False
    mask = np.any([p for p, _ in parts], 0)
    lean = abs(sum(o * p.sum() for p, o in parts)) / mask.sum()
    contrast = cv2.absdiff(s.luma[tube.last], s.plate(max(tube.first - 1, 0), tube.last))[mask].mean()
    return mask.sum() > LARGE * s.w * s.h and lean > 0.8 and contrast > 25


def _things(s: Stretch, active: np.ndarray, sways: bool, film: bool = False) -> tuple[list[Event], dict]:
    """Everything that changes inside one shot beside the camera, and a summary of what never settles.

    Of `film` only what may have been laid over it is worked out, for `things.sift` leaves out the rest. Of that the times are kept.
    """
    bare = _bare(s)
    alive = sways or bare < 0.6 and float(np.median((active[1:] > FAINT).mean((1, 2)))) > 0.022  # a page is no footage, however long something moves on it
    pulses = []
    if not alive:
        pulses, taken = _pulses(s, active)
        active = np.where(taken, 0, _slowly(s, active))
    tubes, steady, restless, whole = _tubes(s, active)
    filmed = bare < 0.1  # large parts of what is drawn have no grain at all
    events, living = [] if alive else steady, restless.copy()
    fit = [t for t in tubes if s.ms[t.last] - s.ms[t.first] <= LONG_MS and restless[t.cells].mean() <= 0.6 and (t.calm < STILL or t.peak > 90) and t.cells.mean() < 0.6]
    most = 6 + round(3 * (s.ms[-1] - s.ms[0]) / 1000)
    worthy = {id(t) for t in sorted(fit, key=lambda t: -t.peak * np.sqrt(t.cells.sum()) / (1 + t.calm))[:most]}
    idle = [t for t in tubes if film and id(t) in worthy and not _may_be_laid(s, t)]
    worthy -= {id(t) for t in idle}
    stirs = [round(float(s.ms[t.first])) for t in idle if t.calm < STILL and t.peak > 8 * FAINT and t.cells.mean() > 4 * LARGE]  # what a viewer sees begin

    def one(tube: Tube, known: list[Thing]) -> bool:
        """Turn one tube into events. False when it is living movement that no single thing explains."""
        if id(tube) not in worthy:
            return False
        if any(_told(active, tube, track) for track in followed):
            return True
        parts = _parts(s, tube, max(tube.first - 1, 0), tube.last)
        x0, y0, x1, y1 = (v * s.ratio for v in tube.box)
        sure = not alive and (not filmed or _stands(s, _event("appear", s.ms[tube.first], s.ms[tube.last], 1, 0, box=[x0, y0, x1 - x0, y1 - y0])) is not False)
        drawn = sure or _crisp(s, tube, parts)  # over a filmed picture that moves `things.sift` would leave the rest out again
        if tube.last == tube.first:
            events.extend(_instant(s, tube, parts, known) if drawn else [])
            return drawn
        whole = [(np.any([p for p, _ in parts], 0), sum(o * p.sum() for p, o in parts))] if len(parts) > 1 else []
        for pieces in (whole, parts) if drawn else ():  # a bar that grows, a line that is written: nothing travels
            wiped = [_uncovered(s, tube, *piece) for piece in pieces]
            if wiped and all(wiped):
                events.extend(wiped)
                gone = [piece for piece, lean in pieces if lean < 0]
                known[:] = [x for x in known if not any((x.mask & piece).sum() > 0.5 * x.mask.sum() for piece in gone)]
                known.extend(Thing(tube.last, piece, s.plate(max(tube.first - 1, 0), tube.last)) for piece, lean in pieces if lean > 0)
                return True
        good, parts = _recall(s, tube, parts, known)  # what is known to be drawn may move over living footage too
        if drawn and (parts or not good):
            tracks = [_best_track(s, tube, parts)]
            if 1 < len(parts) < 5 and tube.calm < STILL and not alive and not (tracks[0] and tracks[0].worth > 0.6):
                tracks = [_best_track(s, tube, [part], alone=False) for part in parts]
            sure = 0.8 if alive else 0.75 if s.moved(max(tube.first - 1, 0), tube.last) > 1 else 0.6
            good += [track for track in tracks if track and track.worth > sure and track.size.prod() < 0.8 * s.w * s.h]
        followed.extend(good)
        for track in good:
            told = _describe(s, tube, track, alive)
            if any(e.kind == "move" for e in told) and _only_fades(s, tube, track.worth):
                told = [e for e in told if e.kind != "move"]
                for e in told:
                    e.data["style"] = "fade"
            for e in told:
                if e.data.get("ease") == "too short to tell" and track.worth < 0.95:  # a few frames, not quite explained: it went somewhere, but no figure can be read off them
                    e.conf, e.data = min(e.conf, 0.5), {k: v for k, v in e.data.items() if k not in ("scale", "rotate")}
            events.extend(told)
            if track.after:
                known.append(_landed(s, track))
        return bool(good)

    for group in _groups(tubes):
        known: list[Thing] = []  # what came in is known when it moves on
        followed: list[Track] = []
        for tube in group:
            if not one(tube, known):
                living[tube.cells] = True
    events = _ticks(_loops(s, events), (s.w * s.ratio, s.h * s.ratio))
    for e in events:
        stands = _stands(s, e)
        if stands is None and living.mean() <= LIVING:  # nothing was seen to move but the thing: a guess
            e.conf = min(e.conf, 0.5)
        elif not stands:
            e.data["loose"] = True  # for `things.sift`, which knows what is a text
    events += _light(s, whole) + pulses
    _series(events, s.frame_ms)
    return events, {"living": round(float(living.mean()), 2)} | ({"stirs": sorted(stirs)} if stirs else {})


def _may_be_laid(s: Stretch, tube: Tube) -> bool:
    """Whether a good part of a patch looks clearly different after its change and stands still beside it: what `things.laid_over` asks, with some room."""
    rest, soon, least = *(max(3, round(ms / s.frame_ms)) for ms in (REST_MS, SOON_MS)), LARGE / 2 * s.w * s.h / CELL**2
    before, after = max(tube.first - 1, 0), min(tube.last + 1, len(s) - 1)
    x0, y0, x1, y1 = tube.box
    size = max(1, (x1 - x0) // CELL), max(1, (y1 - y0) // CELL)
    gap = lambda i, j: cv2.resize(cv2.absdiff(s.luma[i][y0:y1, x0:x1], s.luma[j][y0:y1, x0:x1]).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    differs = gap(before, after) > 0.7 * CLEARLY
    if differs.sum() < least:
        return False
    for a, b in ((after, min(after + soon, len(s))), (max(before + 1 - soon, 0), before + 1)):
        if b - a >= rest:
            calm = np.stack([gap(i - 1, i) < 1.5 * STIRS for i in range(a + 1, b)])
            for still in np.lib.stride_tricks.sliding_window_view(calm, rest - 1, axis=0).all(-1) & differs:
                if still.sum() >= least and cv2.connectedComponentsWithStats(still.astype(np.uint8), connectivity=4)[2][1:, cv2.CC_STAT_AREA].max() >= least:
                    return True
    return False


def _light(s: Stretch, whole: np.ndarray) -> list[Event]:
    """The whole picture gets lighter, darker or another tone and stays that way, or it flickers."""
    out, level = [], s.level
    lit = whole | [False, *(s.light(k - 1, k) is not None for k in range(1, len(s)))]
    box, step = [0, 0, *s.size], np.diff(level, prepend=level[0])
    steps = runs(lit & (np.abs(step) > 2))
    lit_steps = [k for a, b in steps for k in range(a, b)]
    turns = np.array([(a, b) for a, b in zip(lit_steps, lit_steps[1:]) if step[a] * step[b] < 0 and s.ms[b] - s.ms[a] < LOOP_MS], int).reshape(-1, 2)
    flickers = [many for many in np.split(turns, np.flatnonzero(np.diff(s.ms[turns[:, 1]]) > LOOP_MS) + 1) if len(many) > 2]
    if flickers:  # one flicker with rests in it, as in old film. What is no stronger belongs to it
        spans = [(next(p for p, q in steps if q > many[0, 0]), next(q - 1 for _, q in steps if q > many[-1, 1])) for many in flickers]  # a soft step takes several frames
        out.append(_event("change", s.ms[spans[0][0]], s.ms[spans[-1][1]], 0.7, s.frame_ms, box=box, style="cut", times=sum(map(len, flickers)) // 2 + 1))
        lit &= np.abs(step) > 2.5 * np.median(np.abs(step[np.concatenate(flickers)[:, 1]]))
        for a, b in spans:
            lit[a : b + 2] = False
    for a, b in runs(bridged(lit, round(GAP_MS / s.frame_ms))):
        if a < 4 or b > len(s) - 4 or s.moved(a - 1, b) >= 2:
            continue
        light = s.light(a - 1, b + 2)
        if not light and b - a > 3:
            continue
        was = max(np.median(level[max(0, a - 6) : a]), 1)
        times = (light[0] * was + light[1]) / was if light else None  # the slope alone is contrast: near 0 when another pattern is there
        if abs(times - 1) > 0.1 if light else abs(np.median(level[b : b + 6]) - was) > 2:
            more = {"light": round(float(times), 2)} if light else {}
            out.append(_event("change", s.ms[a], s.ms[b - 1], 0.7, s.frame_ms / 2, box=box, style="cut" if b - a < 4 else "fade", **more))
    return out


def _only_fades(s: Stretch, tube: Tube, worth: float) -> bool:
    """Does one picture fading into the next explain the frames between as well as a thing that moves, which explains the share `worth`? Then nothing moved."""
    a, b = max(tube.first - 1, 0), min(tube.last + 1, len(s) - 1)
    x0, y0, x1, y1 = tube.box
    cells = tube.cells.repeat(CELL, 0).repeat(CELL, 1)[y0:y1, x0:x1]
    soft = lambda image: cv2.blur(image[y0:y1, x0:x1].astype(np.float32), (9, 9))[: cells.shape[0], : cells.shape[1]][cells[: y1 - y0, : x1 - x0]]  # so that a blur that clears up is no movement
    left = change = 0.0
    for i in range(tube.first, tube.last + 1):
        old, new, now = soft(s.plate(a, i)), soft(s.plate(b, i)), soft(s.luma[i])
        way, gone = new - old, now - old
        part = np.clip(gone @ way / max(way @ way, 1e-6), 0, 1)
        left += float(np.abs(gone - part * way).sum())
        change += float(min(np.abs(gone).sum(), np.abs(now - new).sum()))
    faint = change < 1.5 * max(cells.sum(), 1) * (tube.last + 1 - tube.first)  # so little changes that any move would seem to fit
    return change > 0 and 1 - left / change > (0.6 if faint else worth - 0.1)


def _loops(s: Stretch, events: list[Event]) -> list[Event]:
    """What comes and goes, or moves to and fro, in one place again and again is one thing told once: a caret, a pulsing dot."""
    out, chains = [], []
    for e in sorted(events, key=lambda e: e.start):
        chain = next((c for c in chains if e.start - c[-1].end < LOOP_MS and _undoes(s, c[-1], e)), None)
        if chain:
            chain.append(e)
        else:
            chains.append([e])
    for chain in chains:
        if len(chain) < 4:
            out += chain
            continue
        first, turns = chain[0], np.diff([e.start for e in chain[::2]])
        more = {"times": (len(chain) + 1) // 2} | ({"every": round(float(turns.mean()))} if turns.std() < 0.2 * turns.mean() else {})
        kept = {k: first.data[k] for k in ("box", "style", "box_from", "box_to", "scale", "rotate") if k in first.data}
        out.append(_event("move" if first.kind == "move" else "change", first.start, chain[-1].end, min(e.conf for e in chain), first.err, **kept, **more))
    return out


def _bare(s: Stretch) -> float:
    """Share of the picture without any grain or detail."""
    return float((tiles(s.luma[:: max(1, len(s) // 3)]).std(2) < 0.7).mean())


def _stands(s: Stretch, e: Event) -> bool | None:
    """Just before or just after, the picture around a thing stands still. If not, the camera, a light or somebody in the picture may have done what it seems to do.
    None when the shot is too short to see."""
    told = None
    near, first, last = max(2, round(250 / s.frame_ms)), int(np.searchsorted(s.ms, e.start - 1)) - 2, int(np.searchsorted(s.ms, e.end + 1)) + 1
    outside = np.ones((s.h, s.w), bool)
    for key in ("box", "box_from", "box_to"):
        if key in e.data:
            x, y, w, h = (round(v / s.ratio) for v in e.data[key])
            outside[max(0, y - 2 * CELL) : max(0, y + h + 2 * CELL), max(0, x - 2 * CELL) : max(0, x + w + 2 * CELL)] = False
    for a, b in ((first - near, first), (last, last + near)):
        if a < 0 or b >= len(s):
            continue
        gap, slope = cv2.absdiff(s.luma[a], s.luma[b]), cv2.morphologyEx(s.luma[a], cv2.MORPH_GRADIENT, BLOCK)
        rough = outside & (slope > 2 * CLEAR)
        if gap[rough].sum(dtype=float) < 0.18 * slope[rough].sum(dtype=float) if rough.sum() > 30 else not outside.any() or (gap[outside] > CLEAR).mean() < 0.03:
            return True
        told = False
    return told


def _ticks(events: list[Event], size: tuple[float, float]) -> list[Event]:
    """Small events worth telling: a clock or a counter is one thing that changes so often, and what is a hair wide does not travel."""
    out, places = [], []
    for e in sorted(events, key=lambda e: e.start):
        box = e.data.get("box") or [max(sides) for sides in zip(e.data["box_from"], e.data["box_to"])]
        if min(box[2:]) < 0.008 * min(size) and (e.kind == "move" or e.data["style"] not in ("cut", "wipe")):
            continue
        if e.kind != "change" or "times" in e.data or box[2] * box[3] > 0.005 * size[0] * size[1]:
            out.append(e)
        elif same := next((p for p in places if _overlap(p[0].data["box"], box) > 0.3), None):
            same.append(e)
        else:
            places.append([e])
    for place in places:
        if len(place) < 3:
            out += place
            continue
        gaps = np.diff([e.start for e in place])
        steady = {"every": round(float(gaps.mean()))} if gaps.std() < 0.2 * gaps.mean() else {}
        out.append(_event("change", place[0].start, place[-1].end, min(e.conf for e in place), place[0].err, box=place[0].data["box"], style="cut", times=len(place), **steady))
    return out


def _series(events: list[Event], frame_ms: float) -> None:
    """Things of one size that come in one after another at a steady pace: each is told which of how many it is, and the pace."""
    moves = {tuple(e.data["box_to"]): e for e in events if e.kind == "move"}
    came = [(moves.get(tuple(e.data["box"]), e).start, e) for e in events if e.kind == "appear"]
    came.sort(key=lambda row: row[0])
    left = list(range(len(came)))
    while left:
        row = [left.pop(0)]
        for k in list(left):
            (start, e), (last, before) = came[k], came[row[-1]]
            alike = e.data["style"] == before.data["style"] and all(abs(a - b) <= max(4, 0.08 * b) for a, b in zip(e.data["box"][2:], before.data["box"][2:]))
            pace = came[row[1]][0] - came[row[0]][0] if len(row) > 1 else start - last
            if alike and 25 < start - last < 500 and abs(start - last - pace) <= max(frame_ms, 0.1 * pace):
                row.append(k)
                left.remove(k)
        if len(row) > 2:
            gap = round((came[row[-1]][0] - came[row[0]][0]) / (len(row) - 1))
            for n, k in enumerate(row, 1):
                came[k][1].data |= {"series": [n, len(row)], "gap": gap}


def _pulses(s: Stretch, active: np.ndarray) -> tuple[list[Event], np.ndarray]:
    """What gets lighter and darker in a steady beat and never rests, such as a pulsing dot or a spinner, and the cells it fills."""
    rows, cols = active.shape[1:]
    busy, taken, out = active > FAINT, np.zeros((rows, cols), bool), []
    first, last = busy.argmax(0), len(s) - 1 - busy[::-1].argmax(0)
    lasting = s.ms[last] - s.ms[first] > 3 * PULSE_MS
    ys, xs = np.nonzero(lasting & (busy.sum(0) > 0.3 * (last - first)))
    if not 1 < len(ys) < 0.3 * rows * cols or s.moved(0, len(s) - 1) > 2:
        return out, taken
    level = np.stack([cv2.resize(image[: rows * CELL, : cols * CELL], (cols, rows), interpolation=cv2.INTER_AREA)[ys, xs] for image in s.luma]).astype(np.float32)
    at = np.searchsorted(s.ms, np.arange(s.ms[0], s.ms[-1], s.frame_ms) - 1)[:, None]  # frames left out as copies are back in their place
    level, seen = level[at[:, 0]], (at >= first[ys, xs]) & (at <= last[ys, xs])
    level = (level - (level * seen).sum(0) / seen.sum(0)) * seen
    alike = np.fft.irfft(np.abs(np.fft.rfft(level, 2 * len(at), axis=0)) ** 2, axis=0)[: len(at)]
    alike /= np.maximum(alike[0], 1e-6) * np.maximum(1 - np.arange(len(at))[:, None] / seen.sum(0), 0.2)
    low, high = round(PULSE_MS / s.frame_ms), len(at) // 2
    if low < 1 or high < low + 2:
        return out, taken  # too few frames to see a beat
    inner = alike[low : high + 1]
    peak = np.where((inner[1:-1] >= inner[:-2]) & (inner[1:-1] > inner[2:]), inner[1:-1], 0)
    top = (peak > 0.7) & (peak > 0.9 * peak.max(0))  # twice the beat fits as well: the first one counts
    beat = np.where(top.any(0) & (alike[:low].min(0) < 0.5), top.argmax(0) + low + 1, 0)
    place = np.zeros((rows, cols), int)
    place[ys, xs] = beat
    count, labels = cv2.connectedComponents(cv2.dilate((place > 0).astype(np.uint8), BLOCK), connectivity=4)
    for k in range(1, count):
        mine = (labels == k) & (place > 0)
        every, a, b = float(np.median(place[mine])), int(np.median(first[mine])), int(np.median(last[mine]))
        times = (s.ms[b] - s.ms[a]) / (every * s.frame_ms)
        if mine.sum() < 2 or times < 2.5:
            continue
        y, x = np.nonzero(mine)
        taken[max(y.min() - 2, 0) : y.max() + 3, max(x.min() - 2, 0) : x.max() + 3] = True
        box = [round(float(v) * CELL * s.ratio) for v in (x.min(), y.min(), np.ptp(x) + 1, np.ptp(y) + 1)]
        out.append(_event("change", s.ms[a], s.ms[b], 0.8, 2 * s.frame_ms, box=box, times=round(times), every=round(every * s.frame_ms)))
    return out, taken


def _undoes(s: Stretch, last: Event, e: Event) -> bool:
    """After this change everything there is as it was before the last one."""
    if "move" in (last.kind, e.kind):
        return last.kind == e.kind and all(_overlap(last.data[a], e.data[b]) > 0.6 for a, b in (("box_from", "box_to"), ("box_to", "box_from")))
    if _overlap(last.data["box"], e.data["box"]) < 0.6 or "times" in last.data or "times" in e.data:
        return False
    before, after = max(int(np.searchsorted(s.ms, last.start - 1)) - 1, 0), min(int(np.searchsorted(s.ms, e.end + 1)), len(s) - 1)
    x, y, w, h = (round(v / s.ratio) for v in e.data["box"])
    there = s.apart(before, after)[max(y, 0) : y + h, max(x, 0) : x + w]
    return there.size > 0 and float((there > CLEAR).mean()) < 0.1


def _overlap(one: list[int], two: list[int]) -> float:
    """Shared part of two boxes, 0 to 1."""
    w, h = (max(min(one[k] + one[k + 2], two[k] + two[k + 2]) - max(one[k], two[k]), 0) for k in (0, 1))
    return w * h / max(one[2] * one[3] + two[2] * two[3] - w * h, 1)


def _groups(tubes: list[Tube]) -> list[list[Tube]]:
    """Tubes that share a place, in order of time."""
    groups: list[tuple[np.ndarray, list[Tube]]] = []
    for tube in sorted(tubes, key=lambda t: t.first):
        touching = [g for g in groups if (g[0] & tube.cells).any()]
        groups = [g for g in groups if not any(g is t for t in touching)]
        cells = np.any([tube.cells, *(g[0] for g in touching)], 0)
        groups.append((cells, sorted((t for g in touching for t in g[1]), key=lambda t: t.first) + [tube]))
    return [members for _, members in groups]


# The camera

SLOW = 0.002  # px here per ms: slower than this the picture stands still
NAMES = {"x": ("pan_left", "pan_right"), "y": ("tilt_up", "tilt_down"), "zoom": ("zoom_in", "zoom_out"), "turn": ("rotate", "rotate")}


def _turns(line: np.ndarray, slack: float) -> list[int]:
    """The places where a line changes direction by more than `slack`, with its two ends."""
    marks, way, best = [0], 0, 0
    for i, value in enumerate(line):
        if way == 0:
            if abs(value - line[0]) > slack:
                way, best = np.sign(value - line[0]), i
        elif (value - line[best]) * way > 0:
            best = i
        elif (line[best] - value) * way > slack:
            marks.append(best)
            way, best = -way, i
    return [*marks, len(line) - 1]


def _smooth(line: np.ndarray, frames: int) -> np.ndarray:
    """Each value read off the parabola that fits its window best, and at the two ends off the outermost window's."""
    frames = min(frames | 1, len(line) - (len(line) + 1) % 2)
    if frames < 4:
        return line
    half = frames // 2
    powers = np.vander(np.arange(-half, half + 1), 3)
    weights = powers @ np.linalg.pinv(powers)
    windows = np.lib.stride_tricks.sliding_window_view(line, frames)
    return np.concatenate([weights[:half] @ windows[0], windows @ weights[half], weights[half + 1 :] @ windows[-1]])


def _strokes(line: np.ndarray, ms: np.ndarray, slack: float, least: float, a: int, b: int) -> list[tuple[int, int]]:
    """Stretches of [a, b] where the line keeps going one way, without the rests inside them."""
    out = []
    marks = _turns(line[a : b + 1], slack)
    for i, j in zip(marks, marks[1:]):
        i, j = a + i, a + j
        if abs(line[j] - line[i]) < least or j - i < 2:
            continue
        speed = np.abs(np.gradient(line[i : j + 1], ms[i : j + 1]))
        rests = [(p, q) for p, q in runs(speed < 0.08 * np.percentile(speed, 95)) if ms[i + q - 1] - ms[i + p] > 350]
        edges = [i, *(i + k for p, q in rests for k in (p, q - 1)), j]
        for k, (p, q) in enumerate(zip(edges, edges[1:])):
            if abs(line[q] - line[p]) >= least and q - p >= 2:
                out += _strokes(line, ms, slack, least, p, q) if rests and k % 2 else [(p, q)]
    return out


def _shakes(s: Stretch, lines: dict[str, np.ndarray]) -> list[tuple[int, int, float]]:
    """Stretches where the picture trembles: first frame, last frame, reach in px here."""
    trembling = np.zeros(len(s), bool)
    around = max(5, round(400 / s.frame_ms))
    swing = {k: lines[k] - _smooth(lines[k], around) for k in ("x", "y")}
    for line in swing.values():
        marks = _turns(line, 0.0012 * min(s.w, s.h))[1:-1]
        for k in range(len(marks) - 4):
            if s.ms[marks[k + 4]] - s.ms[marks[k]] < 800:
                trembling[marks[k] : marks[k + 4] + 1] = True
    wide = 3 * around
    trembling = bridged(trembling, wide - 1)
    edge = 3 * around
    if trembling[:edge].any():
        trembling[: int(trembling.argmax())] = True
    if trembling[-edge:].any():
        trembling[len(trembling) - int(trembling[::-1].argmax()) :] = True
    size = np.hypot(swing["x"], swing["y"])
    return [(a, b - 1, float(np.percentile(size[a:b], 90))) for a, b in runs(trembling)]


def _freezes(s: Stretch, job: Job, active: np.ndarray, pace: np.ndarray) -> list[Event]:
    """Footage that was running and stops dead. A picture that glides to rest, or never moved, is not a freeze."""
    diff, change, out = job.scan.diff[s.index], job.scan.change[s.index], []
    for a, b in runs(job.scan.repeat[s.index]):
        before = np.arange(max(1, a - max(6, round(600 / s.frame_ms))), a)
        if b - a < 3 or s.ms[b - 1] - s.ms[a - 1] < 120 or len(before) < 5:
            continue
        living = ((active[before] > FAINT).mean(0) > 0.5).mean() > 0.05
        dead = np.median(change[before]) > 4 and np.median(change[a:b]) < 0.15 * np.median(change[before])
        resumes = b < len(s) and np.median(diff[b : b + 6]) > 0.3 * np.median(diff[before])
        # A camera move that ends in a hold looks the same, unless the motion comes back.
        if dead and (living or resumes and np.median(pace[before]) > SLOW) and diff[a - 2 : a].mean() > 0.5 * np.median(diff[before]):
            end = s.ms[b] if b < len(s) else s.ms[-1] + s.frame_ms
            out.append(_event("freeze", s.ms[a - 1], end, 0.9, s.frame_ms))
    return out


def _speeds(s: Stretch, pace: np.ndarray, diff: np.ndarray) -> list[Event]:
    """Footage that runs at one speed and then at another. Told from the drift of the whole picture, so it stays a guess."""
    if np.median(pace) < SLOW:
        return []
    frames = max(1, round(250 / s.frame_ms))
    level = np.log(np.maximum(_smooth(rank_near(pace, frames // 2, frames), frames), 1e-6))
    slope = np.abs(np.gradient(level, s.ms))
    flats = [slice(a, b) for a, b in runs((slope < 0.0008) & (pace > SLOW / 2)) if s.ms[b - 1] - s.ms[a] > 500]
    rates = [float(np.exp(np.median(level[p]))) for p in flats]
    out = []
    for p, q, one, two in zip(flats, flats[1:], rates, rates[1:]):
        busier = np.log(np.median(diff[q]) / max(np.median(diff[p]), 0.01))
        a, b = p.stop - 1, q.start
        if abs(np.log(two / one)) > 0.6 and busier * np.log(two / one) > 0 and abs(busier) > 0.18 and s.ms[b] - s.ms[a] < 1200:
            out.append(_event("speed", s.ms[a], s.ms[b], 0.5, 100, **{"from": round(one / rates[0], 1), "to": round(two / rates[0], 1)}))
    return out


def _lines(s: Stretch, job: Job) -> tuple:
    """Where the path goes along each line, rough and smoothed, how far it swings, the least that is a move, and whether it shakes or sways."""
    steps, short = s.steps(), min(s.w, s.h)
    unit = {"x": 1, "y": 1, "zoom": short / 2, "turn": short / 2}  # every line in px, so one slack and one curve fit serve all
    least = {"x": 0.02 * s.w, "y": 0.02 * s.w, "zoom": np.log(1.015) * unit["zoom"], "turn": np.radians(2) * unit["turn"]}
    lines = {k: np.cumsum(steps[:, i]) * unit[k] for i, k in enumerate(unit)}
    pace = np.hypot(steps[1:, 0], steps[1:, 1]) + np.abs(steps[1:, 2:]).sum(1) * short / 2
    rigid = float(((pace < 0.05) & (job.scan.diff[s.index[1:]] < 1)).mean()) > 0.15  # a hand never holds this still, a screen recording or a tripod does
    shakes = [x for x in _shakes(s, lines) if not rigid or _at_cut(s, job, x)]
    wild = any(size > 0.02 * s.w for *_, size in shakes)  # steps that jump about: a view flying through depth, not a tremble
    calm = {k: _smooth(line, round((350 if shakes else 130) / s.frame_ms)) for k, line in lines.items()}
    swings = {k: np.abs(np.diff(line[_turns(line, 0.1 * least[k])])) for k, line in calm.items()}
    sways = not rigid and (bool(shakes) or sum(len(v) - 1 for v in swings.values()) > 3)
    if sways:
        least = {k: v * (1.5 if k == "zoom" else 2.5) for k, v in least.items()}
    return lines, calm, swings, least, unit, shakes, wild, sways


def _ways(s: Stretch, k: str, line: np.ndarray, swings: np.ndarray, least: float, wild: bool, sways: bool) -> list[tuple[int, int]]:
    """The stretches in which a line goes one way, far enough and not as part of a swaying hand."""
    far = lambda a, b: abs(float(line[b] - line[a]))
    large = 0.3 * min(s.w, s.h) if k in "xy" else np.inf  # no hand sways by a third of the picture
    found = _strokes(line, s.ms, 0.25 * least, least, 0, len(s) - 1)
    if wild:
        found = [(a, b) for a, b in found if far(a, b) >= large] or ([(0, len(s) - 1)] if far(0, len(s) - 1) > 2 * least else [])
    others = np.sort(swings)[:-1]
    sway = min(2.5 * np.percentile(others, 75), large) if sways and len(others) > 2 else 0
    return [(a, b) for a, b in found if far(a, b) >= sway and not (k in "xy" and s.moved(a, b) < 0.3 * far(a, b))]


def _first_sight(s: Stretch, job: Job) -> list[Event]:
    """What seems to move from frame to frame, before the ground is asked: the first of two witnesses. It follows whatever has most detail."""
    lines, calm, swings, least, unit, _, wild, sways = _lines(s, job)
    out = []
    for k, line in calm.items():
        for a, b in _ways(s, k, line, swings[k], least[k], wild, sways):
            travel = float(line[b] - line[a])
            part = np.abs(line[a : b + 1] - line[a]) / abs(travel)
            a, b = a + max(int(np.argmax(part > 0.02)) - 1, 0), a + int(np.argmax(part > 0.98))  # without the rest at both ends
            rim, one = _carries(s, a, b), _as_one(s, a, b, k)
            move, amount = NAMES[k][travel < 0], np.exp(abs(travel) / unit["zoom"]) if k == "zoom" else np.degrees(travel / unit["turn"]) if k == "turn" else abs(travel) * s.ratio
            if k == "turn" and (rim < 1 or (one or 0) < 0.5) or rim < 1 and (one is None if k == "zoom" else (one or 0) < 0.35):
                continue  # a card glides over the page, or somebody large ducks
            if k == "zoom" and amount < 1.03 and (sways or s.ms[b] - s.ms[a] < 1000):
                continue
            if k == "zoom" and amount > 1.15 and one is not None and one < 0.35:
                move = {"zoom_in": "forward", "zoom_out": "back"}[move]
            out.append(_event("camera", s.ms[a], s.ms[b], 0.5, 200, move=move, **{"grows" if move in ("forward", "back") else "amount": round(float(amount), 3)}, made_by="unknown", evidence="seen from frame to frame only"))
    return out


ALIKE = ({"zoom_in", "forward"}, {"zoom_out", "back"}, {"pan_left", "left"}, {"pan_right", "right"}, {"tilt_up", "up"}, {"tilt_down", "down"})


def _agreed(s: Stretch, first: list[Event], ground: list[Event], path: np.ndarray) -> list[Event]:
    """Both witnesses say the same: sure. One says it alone: a guess. Where the ground is seen to stand, something in front moved, and that is said of the shot."""
    shared = lambda e, o: min(e.end, o.end) - max(e.start, o.start)
    begins = lambda e, o: shared(e, o) > 0.4 * max(e.end - e.start, o.end - o.start) or shared(e, o) > 0 and abs(e.start - o.start) < 300
    alike = lambda e, o: begins(e, o) and (e.data["move"] == o.data["move"] or any({e.data["move"], o.data["move"]} == x for x in ALIKE))
    for e in ground:
        if e.data["move"] != "shake" and "part" not in e.data:
            split = e.data["move"].startswith("zoom") and e.data["made_by"] == "unknown"  # near and far go different ways: it may be travel, and the first witness cannot tell
            e.conf = max(e.conf, 0.8) if not split and "or" not in e.data and any(alike(e, o) for o in first) else min(e.conf, 0.55)
    out = list(ground)
    gone = np.cumsum([0, *np.abs(np.diff(path, axis=0)).sum(1)])
    for o in first:
        a, b = (int(np.searchsorted(s.ms, at - 0.01)) for at in (o.start, o.end))
        parts = [(abs(gone[min(x.b, b)] - gone[max(x.a, a)]), x) for x in s.looks if min(x.b, b) > max(x.a, a)]
        stands = sum(n for n, x in parts if x.still or x.held >= HELD or x.rests >= 0.3) >= 0.5 * max(sum(n for n, _ in parts), 1e-6)
        if not stands and not any(alike(o, e) for e in ground):
            out.append(o)
    lone, sized = out[len(ground) :], [e for e in out if "amount" in e.data and e.data["move"] != "shake"]
    zooms, short = [e for e in sized if e.data["move"].startswith("zoom")], min(s.w, s.h) * s.ratio
    aside = lambda o: "amount" in o.data and (_beside(o, sized, s.size[0]) or any(_shifts(z, o, short) for z in zooms if z is not o))
    return ground + [o for o in lone if not aside(o)]


def _camera(s: Stretch, job: Job) -> tuple[list[Event], bool]:
    """Pans, zooms, turns and shakes that a viewer would notice, and whether the picture sways as if hand-held."""
    centre, short = s.middle, min(s.w, s.h)
    lines, calm, swings, least, unit, shakes, wild, sways = _lines(s, job)
    events, deep, stood, walks = [], [], [], set()
    for k, line in calm.items():
        last = None  # the move before on this line, and where it ended
        for a, b in _ways(s, k, line, swings[k], least[k], wild, sways):
            travel = float(line[b] - line[a])
            goes, held, seen, _ = votes(s.looks, line, a, b) or (_as_one(s, a, b, k) or 0 if _carries(s, a, b) >= 2 else 0, 0, 1, None)
            if seen < 0.5:
                stood.append((a, b))  # a card on a plain page
                continue
            part = fixed = None
            if held >= HELD:  # something in front moves, or a picture inside a frame, or a page under its bars
                framed = np.median([x.framed for x in s.looks if x.b > a and x.a < b])
                part, fixed = _grown(s, a, b) if k == "zoom" and framed else None, _fixed(s, a, b) if k in "xy" and framed > 0.6 else None
                if not part and not fixed:
                    stood.append((a, b))
                    continue
            elif goes < (0.7 if k == "turn" else 0.5):  # a head that tilts takes half of the picture along
                deep += [(a, b)] if k != "turn" else []
                continue
            event = _stroke(s, k, lines, line, a, b, travel, unit, centre, sways, wild)
            if event.end - event.start < 2.5 * s.frame_ms or k == "zoom" and event.data["amount"] < 1.03 and (sways or event.end - event.start < 1000):
                continue
            if fixed := fixed or (_fixed(s, a, b) if k in "xy" and not sways else None):
                event.data |= {"made_by": "edit", "fixed": fixed, "evidence": "content slides, as a page scrolls, while the part in `fixed` stays put"}
            if part:
                event.data["part"] = part
            if event.data["made_by"] == "edit" and goes < 0.8 and not part:
                event.data |= {"made_by": "unknown", "evidence": "not everything in the picture goes along"}
            event.conf = 0.9 if part else min(0.95, goes)
            depth = [x.depth for x in s.looks if x.b > a and x.a < b and x.depth]
            if k == "zoom" and not part and goes < 0.6 and event.data["amount"] > 1.15 and depth and np.median(depth) > 0.14:
                walks.add(id(event))
            if last and last[0].end > event.start:  # a slow end may be drawn out too far, but not past the point where the next one begins
                if event.end - last[1] < 1.5 * s.frame_ms:
                    continue  # the same move once more
                last[0].end, event.start = min(last[0].end, last[1]), max(event.start, last[1])
                if last[0].end - last[0].start < 1.5 * s.frame_ms:
                    events.remove(last[0])  # nothing is left of it between its neighbours
            last = event, float(s.ms[b])
            events.append(event)
    zooms = [e for e in events if e.data["move"].startswith("zoom")]
    events = [e for e in events if not any(_shifts(z, e, short * s.ratio) for z in zooms) and not _beside(e, events, s.size[0])]
    for e in events:
        if id(e) in walks:
            way = "forward" if e.data["move"] == "zoom_in" else "back"
            e.data = {"move": way, "grows": e.data["amount"], "made_by": "camera", "evidence": "near things grow faster than far ones", "or": "a zoom"}
    through = _through(s, deep)
    for a, b in () if sways else stood:
        s.hold(a, b)
    return events + through + ([] if wild and events else _trembles(s, job, shakes, events)), sways


def _beside(e: Event, events: list[Event], width: int) -> bool:
    """A little zoom, turn or way aside that comes with a far larger way of the picture: a lens and the lie of the ground do that, nobody would name it."""
    move, amount = e.data["move"], abs(e.data["amount"])
    edge = {"zoom": np.log(amount) * width / 2, "rotate": np.radians(amount) * width / 2}.get(move.split("_")[0], 1.8 * amount)  # in px where it is largest
    shared = lambda o: max(0, min(e.end, o.end) - max(e.start, o.start))
    return any(o.data["move"].startswith(("pan", "tilt")) and edge < 0.25 * o.data["amount"] * shared(o) / max(o.end - o.start, 1) for o in events if shared(o) > 0.5 * (e.end - e.start))


def _through(s: Stretch, spans: list[tuple[int, int]]) -> list[Event]:
    """A camera on its way through a place: near things go by faster than far ones, so no one move of the whole picture explains it."""
    going = np.zeros(len(s), bool)
    for a, b in spans:
        going[a : b + 1] = True
    out, gone = [], np.cumsum([0, *(s.moved(i - 1, i) for i in range(1, len(s)))])
    for a, b in runs(going):
        goes, held, _, flow = votes(s.looks, gone, a, b - 1) or (0, 1, 0, None)
        if held >= HELD or goes < 0.3:  # where hardly anything goes together, cream or smoke spreads before the lens
            continue
        at, way = flow[:, :2] - s.middle[:2], flow[:, 2:]
        far = np.linalg.norm(way, axis=1)
        moves = far > 1
        if moves.mean() < 0.5:
            continue
        at, way = at[moves] / np.maximum(np.linalg.norm(at[moves], axis=1), 1)[:, None], way[moves] / far[moves, None]
        across, apart = (way * (np.abs(way) > 0.5)).mean(0), float((at * way).sum(1).mean())
        if abs(across[0]) > 0.8:
            move = "left" if across[0] > 0 else "right"
        elif abs(across[1]) > 0.8:
            move = "up" if across[1] > 0 else "down"
        elif abs(apart) > 0.8:
            move = "forward" if apart > 0 else "back"
        else:
            continue
        doubt = {"move": move, "made_by": "camera", "evidence": "near things go by faster than far ones", "or": "something large goes by"}
        out.append(_event("camera", s.ms[a], s.ms[b - 1] + s.frame_ms, 0.55, 200, **doubt))
    return out


def _carries(s: Stretch, a: int, b: int) -> float:
    """How much more of the picture's border goes along with the camera from frame a to b than stands still. Below 1 something in the picture moves, not the camera."""
    went = held = 1.0
    for part in (1, 3, 5):
        i = j = a + (b - a) * part // 6
        while (i, j) != (a, b) and s.moved(i, j) < 8 and s.ms[j] - s.ms[i] < (400 if s.moved(i, j) > 3 else 2000):
            i, j = max(i - 1, a), min(j + 1, b)
        if s.moved(i, j) < 2:
            continue
        now, old, along = s.luma[j], s.luma[i], s.plate(i, j)
        gain = s.contrast[j] / max(s.contrast[i], 1)  # a flicker is no movement
        old, along = (cv2.convertScaleAbs(x, None, gain, s.level[j] - gain * s.level[i]) for x in (old, along))
        now, old, along = (cv2.blur(x, (3, 3)) for x in (now, old, along))
        stays, slides = cv2.absdiff(now, old), cv2.absdiff(now, along)
        rows, cols, wide = np.flatnonzero(now.std(1) > 3), np.flatnonzero(now.std(0) > 3), round(0.15 * min(s.w, s.h))
        if not len(rows) or not len(cols):
            continue
        rim = np.zeros(now.shape, bool)  # inside plain bars
        rim[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = True
        rim[rows[0] + wide : rows[-1] + 1 - wide, cols[0] + wide : cols[-1] + 1 - wide] = False
        went += (cv2.subtract(stays, slides)[rim] > FAINT).sum()
        held += (cv2.subtract(slides, stays)[rim] > FAINT).sum()
    return float(went / held) if went + held > 40 else 3.0


def _as_one(s: Stretch, a: int, b: int, kind: str) -> float | None:
    """Share of the points on their way from frame a to b that fit one scaling: nearly all when a picture is enlarged, few when a camera travels past near and far things.
    None when no points show the move."""
    shares, way = [], np.cumsum([s.moved(k, k + 1) for k in range(a, b)])
    for part in (0.25, 0.5, 0.75):  # of the way, not of the time: a slow start may take long
        i = j = a + int(np.searchsorted(way, part * way[-1]))
        while s.moved(i, j) < 24 and (i, j) != (a, b):
            i, j = max(i - 1, a), min(j + 1, b)
        here = cv2.goodFeaturesToTrack(s.luma[i], 300, 0.01, 8)
        if here is None:
            continue
        m, flow = s.carry(i, j)[:2], {"winSize": (15, 15), "maxLevel": 2, "flags": cv2.OPTFLOW_USE_INITIAL_FLOW}
        there, ok, _ = cv2.calcOpticalFlowPyrLK(s.luma[i], s.luma[j], here, (here @ m[:, :2].T + m[:, 2]).astype(np.float32), **flow)
        back, again, _ = cv2.calcOpticalFlowPyrLK(s.luma[j], s.luma[i], there, here.copy(), **flow)
        here, there, back = (v.reshape(-1, 2) for v in (here, there, back))
        goes = (ok & again).ravel().astype(bool) & (np.linalg.norm(back - here, axis=1) < 1) & (np.linalg.norm(there - here, axis=1) > 0.5)  # a frame or a caption stays
        if goes.sum() < 12:
            continue
        here, there = here[goes], there[goes]
        far = np.linalg.norm(there - here, axis=1)
        due = here @ m[:, :2].T + m[:, 2] - here
        if np.median(((there - here) * due).sum(1) / (far * np.linalg.norm(due, axis=1) + 1e-6)) < 0.5:
            continue  # they go another way than the camera is said to take them, which shows nothing of it
        fit, _ = cv2.estimateAffinePartial2D(here, there, method=cv2.LMEDS)
        if fit is not None:
            size, turn = ([f(v) for v in (fit, m)] for f in (lambda v: np.log(np.hypot(v[0, 0], v[1, 0])), lambda v: np.arctan2(v[1, 0], v[0, 0])))
            does, should = {"zoom": size, "turn": turn}.get(kind, (1, 1))
            if abs(should) < 1e-3 or does / should < 0.4:
                continue  # they only slide
            off = np.linalg.norm(here @ fit[:, :2].T + fit[:, 2] - there, axis=1)
            shares.append((off < np.maximum(0.7, 0.05 * far)).mean())
    return float(np.median(shares)) if shares else None


def _grown(s: Stretch, a: int, b: int) -> list[int] | None:
    """The box that changes while something is enlarged, when a good part of the frame around it stands still."""
    rows, cols = np.nonzero(cv2.absdiff(cv2.blur(s.luma[a], (3, 3)), cv2.blur(s.luma[b], (3, 3))) > CLEAR)
    if not len(rows):
        return None
    (x0, x1), (y0, y1) = (np.percentile(v, (1, 99)) for v in (cols, rows))
    if (x1 - x0) * (y1 - y0) > 0.75 * s.w * s.h:
        return None
    return [round(float(v) * s.ratio) for v in (x0, y0, x1 - x0, y1 - y0)]


def _fixed(s: Stretch, a: int, b: int) -> list[int] | None:
    """The box of what stays put on screen while the rest of the picture slides from frame a to frame b."""
    j = next((k for k in range(a + 1, b + 1) if s.moved(a, k) > 8), None)
    if j is None:
        return None
    now, old, along = (cv2.blur(x, (3, 3)) for x in (s.luma[j], s.luma[a], s.plate(a, j)))
    stays, slides = cv2.absdiff(now, old), cv2.absdiff(now, along)
    held = cv2.morphologyEx(((stays < FAINT) & (slides > 4 * FAINT)).astype(np.uint8), cv2.MORPH_OPEN, BLOCK[:2, :2])
    gone = (slides < FAINT) & (stays > 4 * FAINT)
    if held.sum() < 0.0008 * held.size or held.sum() < 0.02 * gone.sum():
        return None
    count, near = cv2.connectedComponents(cv2.dilate(held, np.ones((15, 15), np.uint8)))
    near *= held
    return _mask_box(near == np.bincount(near.ravel(), minlength=count)[1:].argmax() + 1, s.ratio)


def _apart(s: Stretch) -> tuple[float, float] | None:
    """Two frames two seconds apart: the share of the picture that is where it was, and the share that went one way. None when too little can be followed."""
    box = lit(s.luma[:: max(1, len(s.ms) // 7)])
    found, lag = [], min(2000.0, 0.9 * (s.ms[-1] - s.ms[0]))
    for start in np.linspace(s.ms[0], s.ms[-1] - lag, 5):
        i, j = (int(np.searchsorted(s.ms, at - 0.01)) for at in (start, start + lag))
        points = corners(s.luma[i], box) if i < j < len(s.ms) and min(box[1] - box[0], box[3] - box[2]) > 4 * POINTS_EVERY else []
        if len(points) > 11 and (seen := look(s.luma[i], s.luma[j], points, np.zeros(4), box)):
            _, goes, _, rests, known, *_ = seen
            found.append((rests, goes, known))
    rests, goes, known = np.median(found, 0) if found else (0, 0, 0)
    return (float(rests), float(goes)) if known >= 0.5 else None


def _rest(s: Stretch) -> dict:
    """The camera when it makes no move worth telling: still, or a little to and fro as one that is held or stabilised. Empty when the ground does not show it."""
    if len(s.luma) and np.ptp(s.luma[0]) > 8:  # on an empty page nothing shows it
        rests, goes = _apart(s) or (0, 0)
        if rests >= 0.25:
            return {"camera": "still"}
        if goes < 0.5:
            return {}  # somebody fills the picture
    way, ms, window = np.array([(at @ s.middle - s.middle)[:2] for at in s.path]), s.ms - s.ms[0], max(5, round(130 / s.frame_ms))  # a parabola runs through any three
    calm = np.column_stack([_smooth(line, window) for line in way.T])
    reach = np.ptp(np.percentile(calm, (2, 98), axis=0), axis=0)
    if reach.max() < 0.3 or (way - calm).std(0).max() > 0.15 * reach.max():
        return {"camera": "still"} if (way - calm).std(0).max() < 1 else {}  # a shake is no rest
    line = calm[:, reach.argmax()]
    line = line - np.polyval(np.polyfit(ms, line, 1), ms)
    turns = len(_turns(line, 0.25 * np.ptp(line))) - 2
    data = {"across": round(float(reach[0] * s.ratio), 1), "down": round(float(reach[1] * s.ratio), 1)} | ({"every": round(2 * float(ms[-1]) / (turns + 1))} if turns > 3 else {})
    return {"camera": "sways" if reach.max() < 0.01 * s.w else "drifts", "sway": data}


def _shifts(zoom: Event, pan: Event, short: float) -> bool:
    """A zoom that is not centred moves the middle of the picture too. That is not a pan."""
    shared = min(zoom.end, pan.end) - max(zoom.start, pan.start)
    return pan.data["move"][:3] in ("pan", "til") and shared > 0.6 * (pan.end - pan.start) and pan.data["amount"] < 0.6 * short * (zoom.data["amount"] - 1)


def _stroke(s: Stretch, k: str, lines: dict, line: np.ndarray, a: int, b: int, travel: float, unit: dict, centre: np.ndarray, sways: bool, wild: bool) -> Event:
    """One steady camera move along line k between frames a and b."""
    pad = max(3, round(200 / s.frame_ms))
    low, high = max(0, a - pad), min(len(s), b + pad + 1)
    part = np.abs(line[a : b + 1] - line[a]) / abs(travel)
    first, last = s.ms[a + int(np.argmax(part > 0.02))], s.ms[a + int(np.argmax(part > 0.98))]
    pick = np.unique(np.linspace(low, high - 1, 60).round().astype(int))
    fit = fit_ease(s.ms[pick], (line if wild else lines[k])[pick, None], first, last, plain=sways)
    start, end, close = max(fit["start"], s.ms[0]), min(fit["end"], s.ms[-1] + s.frame_ms), 0.05 * (fit["end"] - fit["start"])
    if fit["ease"] == "linear":  # a steady move that all but reaches the cut runs through it
        start = s.ms[0] if start - s.ms[0] < close else start
        end = s.ms[-1] + s.frame_ms if s.ms[-1] - end < close else end
    amount = {"zoom": np.exp(abs(travel) / unit["zoom"]), "turn": np.degrees(travel / unit["turn"])}.get(k, abs(travel) * s.ratio)
    data = {"move": NAMES[k][travel < 0], "amount": round(float(amount), 3 if k == "zoom" else 1), "ease": fit["ease"]}
    data |= {"seen": [round(float(np.clip(v, start, end))) for v in fit["seen"]], "curve": fit["alike"]}
    if k == "zoom" and not wild:
        shift = [lines[c][b] - lines[c][a] for c in "xy"]
        x, y = (float(c - d / np.expm1(travel / unit["zoom"])) for c, d in zip(centre, shift))
        if 0 <= x < s.w and 0 <= y < s.h:  # else a pan goes with it, and the point says nothing
            data["centre"] = [round(x * s.ratio), round(y * s.ratio)]
    off = fit["rms"] * s.ratio
    if fit["ease"] == "linear" and fit["rms"] > 0.03 * abs(travel):
        data["ease"] = "uneven"
    if wild:
        maker, why = "unknown", "parts of the picture move at different speeds, as when a view travels through depth"
    elif fit["rms"] < 0.15 and (k == "zoom" or end - start < 600):
        maker, why = "edit", f"follows one curve to {off:.1f} px with no tremble"
    elif sways:
        maker, why = "camera", "the picture sways as hand-held footage does"
    else:
        maker, why = "unknown", f"off a smooth curve by {off:.1f} px, no tremble"
    return _event("camera", start, end, 1, 1.5 * s.frame_ms, **data, made_by=maker, evidence=why)


def _at_cut(s: Stretch, job: Job, shake: tuple[int, int, float]) -> bool:
    a, b, _ = shake
    return s.ms[b] - s.ms[a] < 900 and any(abs(e.start - s.ms[a]) < 150 for e in job.of("cut", "flash", "transition"))


def _trembles(s: Stretch, job: Job, shakes: list[tuple[int, int, float]], moves: list[Event]) -> list[Event]:
    """Shakes worth telling: a burst at a cut on its own, all hand-held tremble of the shot as one."""
    out, loose = [], []
    for a, b, size in shakes:
        if _at_cut(s, job, (a, b, size)):
            out.append((a, b, size, "edit", "a short burst at a cut"))
        else:
            loose.append((a, b, size))
    if loose:
        out.append((loose[0][0], loose[-1][1], max(size for *_, size in loose), "camera", "irregular tremble, as when held by hand"))
    told = []
    for a, b, size, maker, why in out:
        during = [x for x in s.looks if x.b > a and x.a < b]
        whole = during and np.mean([x.goes >= 0.5 and x.held < HELD and x.rests < 0.3 for x in during]) > 0.8  # not somebody who moves before a wall
        busy = sum(max(0, min(e.end, s.ms[b]) - max(e.start, s.ms[a])) for e in moves) > 0.5 * (s.ms[b] - s.ms[a])
        if size > 0.004 * s.w and whole and not busy:
            told.append(_event("camera", s.ms[a], s.ms[b], 0.8, 2 * s.frame_ms, move="shake", amount=round(size * s.ratio, 1), made_by=maker, evidence=why))
    return told


def _spans(job: Job) -> list[tuple[Event | None, float, float]]:
    """All of each shot that no transition covers, in pieces short enough for memory."""
    out = []
    for shot in job.of("shot") or [None]:
        at, end = (shot.start, shot.end) if shot else (0.0, job.media.duration_ms)
        pieces = []
        for join in job.of("transition"):
            if join.start < end and join.end > at:
                pieces.append((at, join.start))
                at = join.end
        for a, b in (*pieces, (at, end)):
            edges = np.linspace(a, b, max(1, round((b - a) / CHUNK_MS)) + 1)
            out += [(shot, *edge) for edge, frames in zip(pairwise(edges), np.diff(np.searchsorted(job.scan.ms, edges - 0.01))) if frames > 3]  # one picture may stand for minutes
    return out


def _filmed(job: Job) -> list[Event]:
    """The shots that are surely film, told by the scan alone. One in which little moves may be a recorded screen with photos on it: that shows only with its texts and pointer."""
    from .finish import all_drawn, clear, flatness, lamplit  # not at the top: it loads the speech reader

    scan, found, signs = job.scan, [], []
    for shot in job.of("shot") if scan.small is not None else ():
        a, b = clear(job, shot)
        box = lit(scan.luma[a:b][:: max(1, (b - a) // 7)])
        if b - a < 4 or min(box[1] - box[0], box[3] - box[2]) < SMALL:
            continue
        flat, smooth, drawn = flatness(scan, a, b, box)
        signs.append((b - a, flat, smooth))
        looks_at = np.unique(np.linspace(a + 1, b - 1, 24).astype(int))
        stirs = [cv2.absdiff(scan.small[i - 1], scan.small[i]) for i in looks_at]
        calm = np.median((tiles(np.stack(stirs)).mean(2) < 0.15).mean(1))
        if not drawn and (calm <= 0.5 or lamplit(scan, a, b, box) < 0.2):
            found.append(shot)
    return [] if signs and all_drawn(*np.array(signs).T) else found


def _stretch(job: Job, a: float, b: float, film: bool = False) -> tuple[list[Event], dict]:
    """Everything that moves in one stretch of one shot, and what to note about the shot."""
    s = Stretch(job, a, b)
    if len(s) < 3:
        return [], {}
    panels = _panels(s)
    for _, when, _ in panels:
        s.hold(when.start - 1, when.stop - 1)
    first, before = _first_sight(s, job), (s.path @ s.middle)[:, :2]
    s.settle()
    camera, sways = _camera(s, job)
    camera = _agreed(s, first, camera, before)
    active = _activity(s)  # after the camera, which may turn out to have stood still
    for _, when, place in panels:
        active[when][(slice(None), *place)] = 0
    things, about = _things(s, active, sways, film)
    things += [move for move, *_ in panels]
    within = slice(s.index[0], s.index[-1] + 1)
    pace = np.array([0.0, *(s.moved(i - 1, i) for i in range(1, len(s)))]) / s.frame_ms
    joins = job.of("cut", "transition", "flash")
    things = [e for e in things if e.data.get("style") != "cut" or not any(j.start - 100 < e.start < j.end + 100 for j in joins)]
    freezes = _freezes(s, job, active, pace)
    speeds = [] if sways else _speeds(s, pace, job.scan.diff[s.index])  # a hand never pans evenly
    if speeds:  # one steady drift seen at changing speed
        ends = [-np.inf, *(f.start + 1 for f in freezes), np.inf]
        for low, high in zip(ends, ends[1:]):  # a frozen picture does not drift
            drifts = [e for e in camera if e.data["move"].startswith(("pan", "tilt")) and low <= e.start < high]
            for drift in drifts[1:]:
                camera.remove(drift)
            for drift in drifts[:1]:
                drift.end = max(e.end for e in drifts)
                drift.data = {k: drift.data[k] for k in ("move", "made_by")} | {"amount": round(sum(e.data["amount"] for e in drifts), 1), "ease": "linear"}
    return camera + things + speeds + freezes, about | _paced(job.scan.repeat[within], job.scan.ms[within]) | ({} if camera else _rest(s))


def run(job: Job) -> None:
    spans, film = _spans(job), {id(shot) for shot in _filmed(job)}
    found = [_stretch(job, a, b, id(shot) in film) for shot, a, b in spans]
    for (shot, *_), (events, about) in sorted(zip(spans, found), key=lambda row: row[0][2] - row[0][1]):  # what is said of a shot is true of its longest part
        job.events += events
        if shot:
            stirs = shot.data.get("stirs", []) + about.pop("stirs", [])
            shot.data |= about | ({"stirs": sorted(stirs)} if stirs else {})
    for shot in job.of("shot"):
        if any(e.start < shot.end and e.end > shot.start for e in job.of("camera")):  # still in one part of it only
            shot.data = {k: v for k, v in shot.data.items() if k not in ("camera", "sway")}
    job.absent += ["frozen footage"] if not job.of("freeze") else []
    if not job.of("camera"):
        if all("camera" in shot.data for shot in job.of("shot")):  # each was seen to stand still, or to be held by hand
            job.absent.append("camera movement")
        else:
            job.events.append(Event("picture", "gap", 0, job.media.duration_ms, by="motion", data={"what": "camera movement: none found, but very fast moves, and slow ones behind something large, are missed"}))
    # Only a steady drift of the whole picture tells it. Where people or things are filmed, a camera that turns faster looks the same to every measure tried.
    job.events.append(Event("picture", "gap", 0, job.media.duration_ms, by="motion", data={"what": "changes of playback speed in filmed pictures, slow motion and time lapse are not read"}))
