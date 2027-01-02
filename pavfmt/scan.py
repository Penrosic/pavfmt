"""One decode of every frame, kept small: thumbs, repeats, camera steps, sharpness."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property

import cv2
import numpy as np

from .media import Media, room

SHORT = 270  # short side the camera is measured at
THUMB = 54  # short side of the thumbs kept for the whole video
BLOCK = 9  # thumb pixels
CELL = 26  # one tracked point per cell of this size, less in smaller videos, so no single caption or object can outvote the rest
LAG_MS = 500  # chained frame steps drift by up to 13% on a slow zoom; steps this long do not
READERS, WORKERS = 2, 4  # threads that decode, threads that fit
KEEP = 4_000_000_000  # bytes of larger luma kept, 17 minutes at 30 frames a second. Longer videos are decoded again where needed
LK = {"winSize": (11, 11), "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.02)}


class _View:
    """What fitting needs from one frame."""

    def __init__(self, image: np.ndarray, size: tuple[int, int]):
        self.image, self.thumb = image, cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    @cached_property
    def points(self) -> np.ndarray:
        """The strongest corner of every cell that has one."""
        half = max(4, CELL * min(self.image.shape) // SHORT // 2)
        rows, cols = (side // (2 * half) for side in self.image.shape)
        corner = cv2.cornerMinEigenVal(cv2.pyrDown(self.image), 5, ksize=3)[: rows * half, : cols * half]
        cells = corner.reshape(rows, half, cols, half).swapaxes(1, 2).reshape(rows * cols, -1)
        best, strong = cells.argmax(1), cells.max(1)
        keep = strong > (1e-4 if (strong > 1e-4).sum() >= 40 else 2e-5)
        row, col = np.divmod(np.arange(rows * cols), cols)
        return 2 * np.stack([col * half + best % half, row * half + best // half], 1)[keep].astype(np.float32)


class Scan:
    """Whole-video arrays, one row per frame.

    ms, luma (n, h, w), chroma (n, h/2, w/2, 2) as U and V, repeat (no visible change from the frame before),
    step (n, 4) as dx, dy of the picture centre in source pixels, log scale and clockwise angle in radians,
    small (n, h, w) luma with a short side of SHORT or the video's own if less, or None when too long to keep,
    trust 0..1 in that step, sharp, change (largest block change, 0..255), diff (mean change, 0..255).
    """

    def __init__(self, media: Media):
        self.media = media
        self.ms = media.times
        n, w, h = len(self.ms), media.width, media.height
        if min(w, h) < BLOCK:
            raise ValueError(f"{w}x{h} pixels are too few to tell anything from")
        width = round(w * min(1, SHORT / min(w, h)))  # frames are never enlarged
        tw, th = (round(side * THUMB / min(w, h) / 2) * 2 for side in (w, h))
        self.luma = room((n, th, tw), np.uint8)
        self.chroma = room((n, th // 2, tw // 2, 2), np.uint8)
        shape = n, *next(media.frames(width=width)).image.shape[:2]
        self.small = room(shape, np.uint8) if np.prod(shape) < KEEP else None
        self.step = np.zeros((n, 4))
        self.trust, self.sharp, self.change, self.diff = (np.zeros(n) for _ in range(4))
        seen = np.zeros(n, bool)
        with ThreadPoolExecutor(READERS) as readers, ThreadPoolExecutor(WORKERS) as fitters:
            parts = readers.map(lambda span: self._read(*span, width, seen, fitters), self._stretches())
            longs = [row for part in parts for row in part]
        self._fill(np.flatnonzero(seen))
        self._correct(longs)
        self.step[:, :2] *= w / shape[2]
        self.repeat = self._repeats()

    def lost(self, i: int) -> tuple[float, float, float]:
        """Share of the corners of frame i-1 that are nowhere in frame i: followed there and back, they do not end where they began. Then the box most of them lie in: how much of the height it has, and the share of the corners in it that are lost."""
        one, two = self.window(self.ms[i - 1], self.ms[i] + 0.02)[2][-2:]
        points = _View(one, self.luma.shape[2:0:-1]).points
        if len(points) < 8:
            return 0.0, 0.0, 0.0
        there, ok, _ = cv2.calcOpticalFlowPyrLK(one, two, points, None, **LK, maxLevel=3)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(two, one, there, points.copy(), **LK, maxLevel=0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        gone = ((ok & ok2).ravel() == 0) | (np.linalg.norm(back - points, axis=1) >= 0.7)
        if not gone.any():
            return 0.0, 0.0, 0.0
        low, top = np.percentile(points[gone], (10, 90), axis=0)
        within = ((points >= low) & (points <= top)).all(1)  # none, when the few that are lost lie in opposite corners
        return float(gone.mean()), float((top - low)[1] / len(one)), float(gone[within].mean()) if within.any() else 0.0

    def _stretches(self) -> list[tuple[int, int]]:
        """The video cut at key frames into stretches that can be decoded side by side, as [first, last) frame indexes."""
        length = np.clip(self.media.duration_ms / READERS / 2, 3000, 20000)
        cuts = [0]
        for key in np.searchsorted(self.ms, self.media.keys - 0.01).tolist():
            if key < len(self.ms) and self.ms[key] - self.ms[cuts[-1]] >= length:
                cuts.append(key)
        return list(zip(cuts, [*cuts[1:], len(self.ms)]))

    def _read(self, first: int, last: int, width: int, seen: np.ndarray, fitters: ThreadPoolExecutor) -> list[tuple]:
        """Decode one stretch and a little of the next, so that every step has one stretch that measures it."""
        lag = max(2, round(LAG_MS / self.media.frame_ms))
        until = self.ms[last - 1 + lag] + 0.02 if last - 1 + lag < len(self.ms) else float("inf")
        recent: deque[tuple[int, _View]] = deque(maxlen=lag + 1)
        waiting, longs = deque(), []
        for frame in self.media.frames(self.ms[first], until, width):
            i, rgb = frame.index, frame.image
            view = _View(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), self.luma.shape[2:0:-1])
            if i < last:
                self._keep(i, rgb, view)
                seen[i] = True
            if recent and recent[-1][0] < last:
                waiting.append(fitters.submit(self._pair, i, recent[-1][1], view))
            if len(recent) > lag and recent[0][0] < last and i % (lag // 2) == 0:
                longs.append((recent[0][0], i, fitters.submit(_fit, recent[0][1], view)))
            recent.append((i, view))
            if len(waiting) > 40:
                waiting.popleft().result()  # keeps decoding from running far ahead of fitting
        for job in waiting:
            job.result()
        return [(a, b, *job.result()) for a, b, job in longs]

    def _keep(self, i: int, rgb: np.ndarray, view: _View) -> None:
        self.luma[i] = view.thumb
        yuv = cv2.cvtColor(rgb[::3, ::3], cv2.COLOR_RGB2YUV)
        self.chroma[i] = cv2.resize(yuv, self.chroma.shape[2:0:-1], interpolation=cv2.INTER_AREA)[..., 1:]
        self.sharp[i] = cv2.mean(cv2.absdiff(view.image, cv2.blur(view.image, (3, 3))))[0]
        if self.small is not None:
            self.small[i] = view.image

    def _pair(self, i: int, one: _View, two: _View) -> None:
        gap = cv2.absdiff(one.image, two.image)
        if gap.any():
            cells = (max(1, gap.shape[1] // 15), max(1, gap.shape[0] // 15))
            self.diff[i] = cv2.mean(gap)[0]
            self.change[i] = cv2.resize(gap.astype(np.float32), cells, interpolation=cv2.INTER_AREA).max()
        self.step[i], self.trust[i] = _fit(one, two)

    def window(self, start: float, end: float, short: int = SHORT) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Every frame in [start, end) ms, larger: indexes, ms, luma (m, h, w) to read only, source pixels per pixel here."""
        if short == SHORT and self.small is not None:
            a, b = np.searchsorted(self.ms, [start - 0.01, end - 0.01])
            return np.arange(a, b), self.ms[a:b], self.small[a:b], self.media.width / self.small.shape[2]
        width = round(self.media.width * min(1, short / min(self.media.width, self.media.height)))
        got = list(self.media.frames(max(0, start), end, width))
        luma = np.stack([cv2.cvtColor(f.image, cv2.COLOR_RGB2GRAY) for f in got]) if got else np.zeros((0, short, width), np.uint8)
        return np.array([f.index for f in got], int), np.array([f.ms for f in got]), luma, self.media.width / luma.shape[2]

    def _fill(self, seen: np.ndarray) -> None:
        """Frames the decoder could not show repeat the one before, so indexes stay true to the file."""
        if len(seen) == len(self.ms):
            if self.media.damaged:
                self.media.note("Part of the picture data is damaged. No frame is missing, but some may be smeared, so check what matters.")
            return
        source = np.full(len(self.ms), seen[0])
        source[seen] = seen
        source = np.maximum.accumulate(source)
        lost = np.setdiff1d(np.arange(len(self.ms)), seen)
        for i in lost:  # in place: `small` may lie on disk
            for rows in (self.luma, self.chroma, self.sharp, self.small):
                if rows is not None:
                    rows[i] = rows[source[i]]
        ends = np.append(self.ms, self.media.duration_ms) + self.media.offset
        spans = [f"{ends[part[0]] / 1000:.2f}-{ends[part[-1] + 1] / 1000:.2f}" for part in np.split(lost, np.flatnonzero(np.diff(lost) > 1) + 1)]
        self.media.note(
            f"{len(lost)} of {len(self.ms)} frames cannot be read: {', '.join(spans[:6])}{' and more' if len(spans) > 6 else ''} s. "
            "Each is told as a copy of the one before. Pictures near them may be smeared, so check there what matters."
        )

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


def _fit(one: _View, two: _View) -> tuple[np.ndarray, float]:
    """The similarity that carries the picture of view `one` onto view `two`, and how well it does."""
    h, w = one.image.shape
    if np.array_equal(one.image, two.image):
        return np.zeros(4), 1.0
    scale = one.thumb.shape[1] / w
    found = _track(one, two, np.array([(w - 1) / 2, (h - 1) / 2]))
    best = (np.zeros(4), 0.0) if found is None else (found, _agree(one.thumb, two.thumb, found, scale))
    far = np.hypot(*best[0][:2]) * scale > 0.7
    if far or best[1] < 0.98:
        still = _agree(one.thumb, two.thumb)
        # Straight lines look the same wherever they slide along themselves, so a long step has to explain more than none.
        if still > best[1] + (-0.01 if far else 0.02) and (found is None or not _explains(one.image, two.image, found)):
            best = np.zeros(4), still
    if best[1] < 0.6:
        for dx, dy in _slides(one.thumb, two.thumb):
            slide = np.array([dx, dy, 0, 0]) / (scale, scale, 1, 1)
            trust = _agree(one.thumb, two.thumb, slide, scale)
            if trust > best[1] + 0.1:
                best = slide, trust
    return best


def _explains(one: np.ndarray, two: np.ndarray, step: np.ndarray) -> bool:
    """Whether a step tells clearly more of the change between two pictures than standing still does, and not in one spot only.

    Counted in pixels: moving a small thumb blurs fine print more than a small step shifts it, so thumbs lean to standing still.
    """
    (mean, spread), (level, contrast) = ([v.item() for v in cv2.meanStdDev(x)] for x in (one, two))
    gain = contrast / max(spread, 1)
    now, old, along = (cv2.blur(x, (3, 3)) for x in (two, *(cv2.convertScaleAbs(x, None, gain, level - gain * mean) for x in (one, warp(one, step)))))
    stays, slides = cv2.absdiff(now, old), cv2.absdiff(now, along)
    went, held, changed = (cv2.compare(x, 3, cv2.CMP_GT) for x in (cv2.subtract(stays, slides), cv2.subtract(slides, stays), stays))
    if cv2.countNonZero(went) < max(2 * cv2.countNonZero(held), 0.2 * cv2.countNonZero(changed), 12):
        return False
    return _wide(cv2.findNonZero(went).reshape(-1, 2), one.shape)


def _wide(points: np.ndarray, shape: tuple[int, int]) -> bool:
    """Points in one spot or along one line belong to an object, not to the picture."""
    return np.linalg.eigvalsh(np.cov(points.T))[0] > (0.06 * min(shape)) ** 2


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
    for levels in (1, 3):  # small steps first: they are most of them, and take half the time
        b, ok, _ = cv2.calcOpticalFlowPyrLK(one.image, two.image, a, None, **LK, maxLevel=levels)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(two.image, one.image, b, a.copy(), **LK, maxLevel=0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(back - a, axis=1) < 0.7)
        if good.mean() > 0.7:
            break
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
    if inside.sum() < max(12, 0.3 * len(a)):
        return None
    if not _wide(a[inside], one.image.shape):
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
    return float(np.nan_to_num(likeness(one[None], two[None])[0]))


def lit(frames: np.ndarray) -> tuple[int, int, int, int]:
    """The part of the frames that is picture and not plain bars, as top, bottom, left, right. Empty when all is plain."""
    rows, cols = (np.flatnonzero(np.ptp(frames, axis=axis).max(0) > 8) for axis in (2, 1))
    return (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1) if len(rows) and len(cols) else (0, 0, 0, 0)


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
    """Median block likeness, 0..1, so a caption or one moving thing does not count. NaN without detail to compare."""
    ordered = np.sort(block_likeness(one, two), axis=1)  # NaN goes last
    count = (~np.isnan(ordered)).sum(1)
    at = np.arange(len(ordered))
    middle = (ordered[at, np.maximum(count - 1, 0) // 2] + ordered[at, np.minimum(count // 2, ordered.shape[1] - 1)]) / 2
    return np.where(count < 4, np.nan, np.clip(middle, 0, 1))
