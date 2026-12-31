"""One decode of every frame, kept small: thumbs, repeats, camera steps, sharpness."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property

import cv2
import numpy as np

from .media import Media

SHORT = 270  # short side the camera is measured at
THUMB = 54  # short side of the thumbs kept for the whole video
BLOCK = 9  # thumb pixels
CELL = 20  # one tracked point per cell, so no single caption or object can outvote the rest
LAG_MS = 500  # chained frame steps drift by up to 13% on a slow zoom; steps this long do not
WORKERS = 6
KEEP = 400_000_000  # bytes of larger luma held in memory. Longer videos are decoded again where needed
LK = {"winSize": (15, 15), "maxLevel": 3}


class _View:
    """What fitting needs from one frame."""

    def __init__(self, image: np.ndarray, thumb: np.ndarray):
        self.image, self.thumb = image, thumb

    @cached_property
    def points(self) -> np.ndarray:
        """The strongest corner of every cell that has one."""
        rows, cols = self.image.shape[0] // CELL, self.image.shape[1] // CELL
        corner = cv2.cornerMinEigenVal(self.image, 7, ksize=3)[: rows * CELL, : cols * CELL]
        cells = corner.reshape(rows, CELL, cols, CELL).swapaxes(1, 2).reshape(rows * cols, -1)
        best, strong = cells.argmax(1), cells.max(1)
        keep = strong > (1e-4 if (strong > 1e-4).sum() >= 40 else 2e-5)
        row, col = np.divmod(np.arange(rows * cols), cols)
        return np.stack([col * CELL + best % CELL, row * CELL + best // CELL], 1)[keep].astype(np.float32)


class Scan:
    """Whole-video arrays, one row per frame.

    ms, luma (n, h, w), chroma (n, h/2, w/2, 2) as U and V, repeat (no visible change from the frame before),
    step (n, 4) as dx, dy of the picture centre in source pixels, log scale and clockwise angle in radians,
    small (n, h, w) luma with a short side of SHORT, or None when the video is too long to hold it,
    trust 0..1 in that step, sharp, change (largest block change, 0..255), diff (mean change, 0..255).
    """

    def __init__(self, media: Media):
        self.media = media
        self.ms = media.times
        n, w, h = len(self.ms), media.width, media.height
        width = round(w * SHORT / min(w, h))
        tw, th = (round(side * THUMB / min(w, h) / 2) * 2 for side in (w, h))
        self.luma = np.zeros((n, th, tw), np.uint8)
        self.chroma = np.zeros((n, th // 2, tw // 2, 2), np.uint8)
        self.small = None
        self.step = np.zeros((n, 4))
        self.trust, self.sharp, self.change, self.diff = (np.zeros(n) for _ in range(4))
        lag = max(2, round(LAG_MS / media.frame_ms))
        recent: deque[tuple[int, _View]] = deque(maxlen=lag + 1)
        pairs, longs, before, seen = [], [], None, []
        threads = cv2.getNumThreads()
        cv2.setNumThreads(1)  # one frame per worker is nearly twice as fast as many threads per frame
        with ThreadPoolExecutor(WORKERS) as pool:
            for frame in media.frames(width=width):
                i = frame.index
                yuv = cv2.cvtColor(frame.image, cv2.COLOR_RGB2YUV)
                y = cv2.extractChannel(yuv, 0)
                if not seen and n * y.size < KEEP:
                    self.small = np.zeros((n, *y.shape), np.uint8)
                if self.small is not None:
                    self.small[i] = y
                small = cv2.resize(yuv, (tw, th), interpolation=cv2.INTER_AREA)
                self.luma[i] = small[..., 0]
                self.chroma[i] = cv2.resize(small[..., 1:], (tw // 2, th // 2), interpolation=cv2.INTER_AREA)
                view = _View(y, self.luma[i])
                pool.submit(self._still, i, y, before)
                if recent:
                    pairs.append((i, pool.submit(_fit, recent[-1][1], view)))
                if len(recent) > lag and i % (lag // 2) == 0:
                    longs.append((recent[0][0], i, pool.submit(_fit, recent[0][1], view)))
                recent.append((i, view))
                before = y
                seen.append(i)
                if len(pairs) > 100:
                    pairs[-100][1].result()  # keeps decoding from running far ahead of fitting
        cv2.setNumThreads(threads)
        self._fill(seen)
        for i, job in pairs:
            self.step[i], self.trust[i] = job.result()
        self._correct([(a, b, *job.result()) for a, b, job in longs])
        self.step[:, :2] *= w / y.shape[1]
        self.repeat = self._repeats()

    def window(self, start: float, end: float, short: int = SHORT) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Every frame in [start, end) ms, larger: indexes, ms, luma (m, h, w) to read only, source pixels per pixel here."""
        if short == SHORT and self.small is not None:
            a, b = np.searchsorted(self.ms, [start - 0.01, end - 0.01])
            return np.arange(a, b), self.ms[a:b], self.small[a:b], self.media.width / self.small.shape[2]
        width = round(self.media.width * short / min(self.media.width, self.media.height))
        got = list(self.media.frames(max(0, start), end, width))
        luma = np.stack([_luma(f.image) for f in got]) if got else np.zeros((0, short, width), np.uint8)
        return np.array([f.index for f in got], int), np.array([f.ms for f in got]), luma, self.media.width / luma.shape[2]

    def _still(self, i: int, y: np.ndarray, before: np.ndarray | None) -> None:
        self.sharp[i] = cv2.mean(cv2.absdiff(y, cv2.blur(y, (3, 3))))[0]
        if before is not None:
            self.diff[i], self.change[i] = _gap(y, before)

    def _fill(self, seen: list[int]) -> None:
        """Frames the decoder could not show repeat the one before, so indexes stay true to the file."""
        source = np.zeros(len(self.ms), int)
        source[seen] = seen
        source = np.maximum.accumulate(source)
        for name in ("luma", "chroma", "sharp", "small"):
            if (rows := getattr(self, name)) is not None and len(seen) < len(source):
                setattr(self, name, rows[source])

    def _correct(self, longs: list[tuple[int, int, np.ndarray, float]]) -> None:
        """Share the error of the chained steps against the long steps out over the frames that moved."""
        owed, votes = np.zeros_like(self.step), np.zeros(len(self.step))
        for a, b, true, trust in longs:
            span = slice(a + 1, b + 1)
            if trust < 0.7 or self.trust[span].min() < 0.5:
                continue
            steps = self.step[span]
            chained = chain(steps)
            if (np.abs(true - chained) > 0.2 * np.abs(steps).sum(0) + (0.5, 0.5, 0.004, 0.004)).any():
                continue  # not drift: the long step followed something else
            share = np.abs(steps) + (0.02, 0.02, 1e-4, 1e-4)
            owed[span] += (true - chained) * share / share.sum(0)
            votes[span] += 1
        self.step += owed / np.maximum(votes, 1)[:, None]

    def _repeats(self) -> np.ndarray:
        """Re-encoded copies are never identical, but they change far less than the frames around them."""
        reach = max(3, round(1000 / self.media.frame_ms))
        edge = np.pad(np.stack([self.diff, self.change]), ((0, 0), (reach, reach)), "reflect" if len(self.ms) > reach else "edge")
        around = np.lib.stride_tricks.sliding_window_view(edge, 2 * reach + 1, axis=1)
        usual_diff, usual_change = np.percentile(around[0], 60, axis=1), np.percentile(around[1], 75, axis=1)
        copy = (self.diff < np.clip(0.35 * usual_diff, 0.1, 0.77)) & (self.change < np.clip(0.35 * usual_change, 1, 6.4))
        copy[0] = False
        return copy


def _gap(one: np.ndarray, two: np.ndarray) -> tuple[float, float]:
    """Mean change and largest block change."""
    gap = cv2.absdiff(one, two)
    cells = (gap.shape[1] // 15, gap.shape[0] // 15)
    return cv2.mean(gap)[0], float(cv2.resize(gap.astype(np.float32), cells, interpolation=cv2.INTER_AREA).max())


def _luma(rgb: np.ndarray) -> np.ndarray:
    return cv2.extractChannel(cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV), 0)


def _fit(one: _View, two: _View) -> tuple[np.ndarray, float]:
    """The similarity that carries the picture of view `one` onto view `two`, and how well it does."""
    h, w = one.image.shape
    if _gap(one.image, two.image)[1] < 1:  # nothing moved that could be measured
        return np.zeros(4), 1.0
    best = np.zeros(4), _agree(one.thumb, two.thumb)
    found = _track(one, two, np.array([(w - 1) / 2, (h - 1) / 2]))
    if found is not None:
        trust = _agree(one.thumb, two.thumb, found, one.thumb.shape[1] / w)
        if trust > best[1] - 0.02:
            best = found, trust
    if best[1] < 0.6:
        scale = one.thumb.shape[1] / w
        for dx, dy in _slides(one.thumb, two.thumb):
            slide = np.array([dx, dy, 0, 0]) / (scale, scale, 1, 1)
            trust = _agree(one.thumb, two.thumb, slide, scale)
            if trust > best[1] + 0.1:
                best = slide, trust
    return best


def _slides(one: np.ndarray, two: np.ndarray) -> list[tuple[float, float]]:
    """Straight moves too far or too blurred to track: by phase, and by where each side of the picture went."""
    h, w = one.shape
    found = [cv2.phaseCorrelate(np.float32(one), np.float32(two), cv2.createHanningWindow((w, h), cv2.CV_32F))[0]]
    for x0, x1, y0, y1 in ((0, w // 2, 4, h - 4), (w // 2, w, 4, h - 4), (4, w - 4, 0, h // 2), (4, w - 4, h // 2, h)):
        at = cv2.minMaxLoc(cv2.matchTemplate(two, one[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED))[3]
        found.append((at[0] - x0, at[1] - y0))
    return found


def _track(one: _View, two: _View, centre: np.ndarray) -> np.ndarray | None:
    a = one.points
    if len(a) < 12:
        return None
    b, ok, _ = cv2.calcOpticalFlowPyrLK(one.image, two.image, a, None, **LK)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(two.image, one.image, b, None, **LK)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(back - a, axis=1) < 0.7)
    a, b = a[good], b[good]
    if len(a) < 12:
        return None
    moved = np.linalg.norm(b - a, axis=1)
    fixed = moved < 0.12
    if fixed.mean() < 0.5 and np.median(moved[~fixed]) > 0.36:  # captions stay put while the picture moves
        a, b = a[~fixed], b[~fixed]
    m, inside = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=1.0, maxIters=500, confidence=0.995)
    if m is None:
        return None
    inside = inside.ravel() == 1
    if inside.sum() < max(12, 0.3 * len(a)) or (a[inside].std(0) < 0.12 * centre).any():
        return None
    dx, dy = m[:, :2] @ centre + m[:, 2] - centre
    return np.array([dx, dy, np.log(np.hypot(m[0, 0], m[1, 0])), np.arctan2(m[1, 0], m[0, 0])])


def chain(steps: np.ndarray) -> np.ndarray:
    """One camera step that does the same as all of `steps` in turn."""
    turn, shift = 1 + 0j, 0j
    for dx, dy, grow, angle in steps:
        now = np.exp(grow + 1j * angle)
        turn, shift = turn * now, shift * now + complex(dx, dy)
    return np.array([shift.real, shift.imag, np.log(abs(turn)), np.angle(turn)])


def warp(image: np.ndarray, step: np.ndarray, border: int = cv2.BORDER_REPLICATE) -> np.ndarray:
    """`image` moved by a camera step whose dx, dy are in this image's own pixels."""
    h, w = image.shape[:2]
    cx, cy = (w - 1) / 2, (h - 1) / 2
    c, s = np.exp(step[2]) * np.cos(step[3]), np.exp(step[2]) * np.sin(step[3])
    m = np.array([[c, -s, cx + step[0] - c * cx + s * cy], [s, c, cy + step[1] - s * cx - c * cy]])
    return cv2.warpAffine(image, m, (w, h), borderMode=border)


def _agree(one: np.ndarray, two: np.ndarray, step: np.ndarray | None = None, scale: float = 1) -> float:
    if step is not None:
        one = warp(one, step * (scale, scale, 1, 1))
    return float(likeness(one[None], two[None])[0])


def tiles(thumbs: np.ndarray) -> np.ndarray:
    """(n, h, w) cut into blocks: (n, blocks, BLOCK * BLOCK), row by row."""
    n, rows, cols = len(thumbs), thumbs.shape[1] // BLOCK, thumbs.shape[2] // BLOCK
    whole = thumbs[:, : rows * BLOCK, : cols * BLOCK].astype(np.float32)
    return whole.reshape(n, rows, BLOCK, cols, BLOCK).swapaxes(2, 3).reshape(n, rows * cols, -1)


def block_likeness(one: np.ndarray, two: np.ndarray) -> np.ndarray:
    """How alike each block is in two stacks of thumbs, whatever the brightness. NaN where neither has detail."""
    a, b = tiles(one), tiles(two)
    a, b = a - a.mean(2, keepdims=True), b - b.mean(2, keepdims=True)
    va, vb = (a * a).mean(2), (b * b).mean(2)
    return np.where(np.maximum(va, vb) > 9, (2 * (a * b).mean(2) + 1) / (va + vb + 1), np.nan)


def likeness(one: np.ndarray, two: np.ndarray) -> np.ndarray:
    """Median block likeness, 0..1, so a caption or one moving thing does not count. 0 without detail to compare."""
    blocks = block_likeness(one, two)
    blocks[(~np.isnan(blocks)).sum(1) < 4] = 0
    return np.clip(np.nanmedian(blocks, axis=1), 0, 1)
