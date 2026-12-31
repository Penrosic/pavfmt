"""What moves inside each shot and how: the camera, things on screen, stills and speed changes.

Pictures are compared at a short side of 270 px. Every number that leaves this module is in source pixels and file time.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from .core import Event, Job

WORKERS = 3  # for whole pictures only: on small patches threads spend more time waiting for each other than working
CELL = 6  # px here: change is judged per cell
FAINT, CLEAR = 3.5, 7.0  # levels: a change must reach CLEAR somewhere, and is followed while it stays over FAINT
GAP_MS = 90  # pauses shorter than this do not split one movement
LONG_MS = 4000  # what never rests for longer is living movement, not a move
CHUNK_MS = 30000  # longer shots are worked on in pieces, to keep memory small
SAMPLES = 45  # frames looked at closely in one movement, about
REST = 4  # frames of rest kept on each side of a movement when its curve is fitted
BLOCK = np.ones((3, 3), np.uint8)
STILL = 2.5  # levels: drawn things sit this still before they move or after they land, living ones do not
LARGE = 0.005  # share of the picture a drawn thing must cover to be believed over living footage
CAME = 0.33  # log ratio of outline strength that tells something new from something altered
TURN = 4  # degrees, the smallest turn worth reporting


# Easing


def _curves() -> list[tuple[str, str, np.ndarray]]:
    p = np.linspace(0, 1, 401)
    rows = [("linear", "linear", p), ("in-out", "smoothstep", p * p * (3 - 2 * p))]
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


def fit_ease(ms: np.ndarray, values: np.ndarray, first: float, last: float, floor: float = -np.inf, roof: float = np.inf, leaves: bool = False, plain: bool = False) -> dict:
    """The one start, length and curve that carry every channel of `values` (n, k) from rest to rest.

    `first` and `last` are when change was first and last seen. Nothing starts before `floor` or ends after `roof`.
    Channels share a unit. When the thing `leaves` the picture its landing is out of sight, so only what speeds up or holds its speed fits.
    `plain` rules out swinging past the end, which a hand-held camera seems to do by chance.
    """
    count = len(TABLE)
    centred = values - values.mean(0)
    total = (centred**2).sum()
    begin, length = np.full(count, float(first)), np.full(count, max(last - first, 1.0))
    reach_t, reach_l = max(length[0] * 0.6, 60), 0.9
    rows = np.arange(count)[:, None]
    for _ in range(6):
        t = begin[:, None, None] + reach_t * np.linspace(-1, 1, 9)[None, :, None]
        l = length[:, None, None] * np.exp(reach_l * np.linspace(-1, 1, 9))[None, None, :]
        t, l = (x.reshape(count, -1) for x in np.broadcast_arrays(t, l))
        at = np.clip((ms - t[..., None]) / l[..., None], 0, 1) * LAST
        low = np.minimum(at.astype(int), LAST - 1)
        e = TABLE[rows[..., None], low] * (low + 1 - at) + TABLE[rows[..., None], low + 1] * (at - low)
        e -= e.mean(-1, keepdims=True)
        power = (e**2).sum(-1)
        left = np.where(power < 1e-6, total, total - ((e @ centred) ** 2).sum(-1) / np.maximum(power, 1e-9))
        left[(t < floor) | (t + l > roof)] = np.inf
        pick = left.argmin(1)
        begin, length, best = t[rows[:, 0], pick], l[rows[:, 0], pick], left.min(1)
        reach_t, reach_l = reach_t * 0.37, reach_l * 0.37
    rms = np.sqrt(np.clip(best, 0, 1e9) / len(ms))
    if leaves:
        rms = np.where(np.isin(FAMILY, ("linear", "in")), rms, np.inf)
    if plain:
        rms = np.where(np.isin(FAMILY, ("overshoot", "spring")), np.inf, rms)
    k = _choose(rms, values)
    family, name, curve = CURVES[k]
    e = np.interp((ms - begin[k]) / length[k], np.linspace(0, 1, LAST + 1), curve)
    slope = ((e - e.mean()) @ centred) / max(((e - e.mean()) ** 2).sum(), 1e-9)
    origin = values.mean(0) - slope * e.mean()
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
    }


def _choose(rms: np.ndarray, values: np.ndarray) -> int:
    """The simplest family that fits. Going past the end must be seen in the numbers, not only allowed by the fit."""
    best = min((int(np.where(FAMILY == f, rms, np.inf).argmin()) for f in ("in", "out", "in-out")), key=lambda k: rms[k])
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
        self.h, self.w = self.luma.shape[1:]
        steps = job.scan.step[index] / (self.ratio, self.ratio, 1, 1)
        self.path = np.empty((len(ms), 3, 3))
        at = np.eye(3)
        for i, step in enumerate(steps):
            at = _similarity(*step, (self.w - 1) / 2, (self.h - 1) / 2) @ at if i else at
            self.path[i] = at
        keep = ~_rhythm(job.scan.repeat[index], ms)
        keep[[0, -1]] = True
        self.index, self.ms, self.path = index[keep], ms[keep], self.path[keep]
        if not keep.all():
            self.luma = self.luma[keep]
        self.inverse = np.linalg.inv(self.path)
        self.fixed = not steps[1:].any()
        self.frame_ms = float(np.median(np.diff(self.ms))) if len(self.ms) > 1 else job.media.frame_ms

    def __len__(self) -> int:
        return len(self.ms)

    def carry(self, i: int, j: int) -> np.ndarray:
        return self.path[j] @ self.inverse[i]

    def moved(self, i: int, j: int) -> float:
        """The furthest the camera carries any corner between two frames, px."""
        if self.fixed:
            return 0.0
        corners = np.array([[0, 0, 1], [self.w, 0, 1], [0, self.h, 1], [self.w, self.h, 1]], float).T
        return float(np.abs((self.carry(i, j) @ corners - corners)[:2]).max())

    def carried(self, image: np.ndarray, i: int, j: int) -> np.ndarray:
        """A picture that belongs to frame i as the camera would show it at frame j."""
        if self.moved(i, j) < 0.05:
            return image
        return cv2.warpAffine(image, self.carry(i, j)[:2], (self.w, self.h), borderMode=cv2.BORDER_REPLICATE)

    def plate(self, i: int, j: int) -> np.ndarray:
        return self.carried(self.luma[i], i, j)

    def apart(self, i: int, j: int) -> np.ndarray:
        """How far frame j is from frame i, counting as equal what stood still or went with the camera."""
        now, old = cv2.blur(self.luma[j], (3, 3)), cv2.blur(self.luma[i], (3, 3))
        gap = cv2.absdiff(now, old)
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
    labels, count = ndimage.label(repeat)
    out = np.zeros(len(repeat), bool)
    runs = [(p[0].start, p[0].stop) for p in ndimage.find_objects(labels) if p[0].stop - p[0].start <= 3 and p[0].start]
    begins = np.array([ms[a] for a, _ in runs])
    for a, b in runs:
        out[a:b] = (np.abs(begins - ms[a]) < 700).sum() >= 4
    return out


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


def _activity(s: Stretch) -> np.ndarray:
    rows, cols = s.h // CELL, s.w // CELL
    out = np.zeros((len(s), rows, cols), np.float32)

    def one(i: int) -> None:
        most = cv2.dilate(s.apart(i - 1, i), np.ones((CELL, CELL), np.uint8), anchor=(0, 0))
        out[i] = most[: rows * CELL : CELL, : cols * CELL : CELL]

    if s.fixed:
        old = cv2.blur(s.luma[0], (3, 3))
        for i in range(1, len(s)):
            now = cv2.blur(s.luma[i], (3, 3))
            most = cv2.dilate(cv2.absdiff(now, old), np.ones((CELL, CELL), np.uint8), anchor=(0, 0))
            out[i] = most[: rows * CELL : CELL, : cols * CELL : CELL]
            old = now
    else:
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(one, range(1, len(s))))
    return out


def _straight(s: Stretch, tube: Tube, labels: np.ndarray, k: int) -> Event | None:
    """A long, compact trail can be one steady move. Fit its centre before splitting on changes in area."""
    a, b = tube.first, tube.last
    f, y, x = np.nonzero(labels[a : b + 1] == k)
    count = np.bincount(f)
    if np.count_nonzero(count) < 0.8 * len(count):
        return None
    extents = []
    for values in (x, y):
        lo, hi = np.full(len(count), values.max()), np.zeros(len(count), int)
        np.minimum.at(lo, f, values)
        np.maximum.at(hi, f, values)
        extents.append(np.stack([lo, hi + 1]))
    low, high = np.stack(extents, -1)[:, count > 0] * CELL
    centres, size = (low + high) / 2, np.median(high - low, axis=0)
    if size.max() > min(s.w, s.h) / 4:
        return None
    times = s.ms[a : b + 1][count > 0]
    t = (times - times[0]) / (times[-1] - times[0])
    fit = np.column_stack([1 - t, t])
    ends = np.linalg.lstsq(fit, centres, rcond=None)[0]
    error = np.linalg.norm(fit @ ends - centres, axis=1)
    if np.percentile(error, 90) > CELL or np.linalg.norm(ends[1] - ends[0]) < 3 * size.max():
        return None
    boxes = [_box(at, size, s.ratio) for at in ends]
    return _event("move", s.ms[a - 1], s.ms[b], 0.85, s.frame_ms, box_from=boxes[0], box_to=boxes[1],
                  ease="linear", off=round(float(np.median(error)) * s.ratio, 1))


def _tubes(s: Stretch, active: np.ndarray, events: list[Event]) -> tuple[list[Tube], np.ndarray, np.ndarray]:
    """Tubes, the cells that are hardly ever at rest, and the frames where the whole picture changed."""
    low = active > np.maximum(FAINT, 2.5 * np.median(active[1:], 0))
    whole = low.mean((1, 2)) > 0.7
    restless = (active > FAINT)[~whole].mean(0) > 0.5
    low[whole] = False
    reach = max(1, round(GAP_MS / s.frame_ms / 2))
    # Close each cell's timeline independently. OpenCV can do the whole
    # time-by-cell matrix in one pass, even at high frame rates.
    grown = np.stack([cv2.dilate(row, BLOCK) for row in low.view(np.uint8)])
    lines = grown.reshape(len(s), -1)
    joined = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, np.ones((2 * reach + 1, 1), np.uint8))
    grown = joined.reshape(low.shape)
    labels, _ = ndimage.label(grown, np.ones((3, 3, 3), bool))
    labels *= low
    tubes = []
    for tube, k in _cut_out(s, active, labels):
        if tube.cells.mean() > 0.6 or s.ms[tube.last] - s.ms[tube.first] > LONG_MS:
            if s.fixed and s.ms[tube.last] - s.ms[tube.first] > LONG_MS and (move := _straight(s, tube, labels, k)):
                events.append(move)
                continue
            # Many things in a row grew together. Busy and quiet stretches are taken apart and looked at on their own.
            mine = labels == k
            count = mine.sum((1, 2))
            busy = count > max(8, 0.1 * count.max())
            for stretch in (busy, ~busy):
                pieces, _ = ndimage.label(ndimage.binary_dilation(mine & stretch[:, None, None], np.ones((1, 3, 3), bool)), np.ones((3, 3, 3), bool))
                tubes += [piece for piece, _ in _cut_out(s, active, pieces * mine)]
        else:
            tubes.append(tube)
    tubes = _chained(s, tubes)
    for tube in tubes:
        sides = [active[max(tube.first - 5, 1) : tube.first - 1], active[tube.last + 2 : tube.last + 6]]
        tube.busy = active[:, tube.cells].max(1) > FAINT / 2
        tube.calm = min((float(np.median(x.mean(0)[tube.cells])) for x in sides if len(x)), default=0.0)
    return tubes, restless, whole


def _cut_out(s: Stretch, active: np.ndarray, labels: np.ndarray) -> Iterator[tuple[Tube, int]]:
    """The labelled patches that change clearly enough, each with its label."""
    for k, place in enumerate(ndimage.find_objects(labels), 1):
        if place is None:
            continue
        mine = labels[place] == k
        peak = float(active[place][mine].max())
        if peak < CLEAR or mine.any(0).sum() < 2:
            continue
        times = np.flatnonzero(mine.any((1, 2))) + place[0].start
        y, x = place[1:]
        cells = np.zeros(active.shape[1:], bool)
        cells[y, x] = mine.any(0)
        box = (max(0, (x.start - 2) * CELL), max(0, (y.start - 2) * CELL), min(s.w, (x.stop + 3) * CELL), min(s.h, (y.stop + 3) * CELL))
        yield Tube(int(times[0]), int(times[-1]), box, cells, peak), k


def _chained(s: Stretch, tubes: list[Tube]) -> list[Tube]:
    """Something small and fast leaves patches that do not touch. One that begins right where and when another ends goes on with it."""
    out: list[Tube] = []
    for tube in sorted(tubes, key=lambda t: t.first):
        for old in out:
            apart = max(tube.box[0] - old.box[2], old.box[0] - tube.box[2], tube.box[1] - old.box[3], old.box[1] - tube.box[3])
            if -1 <= tube.first - old.last <= 1 and apart < 0.25 * min(s.w, s.h) and tube.last > old.last and min(old.last - old.first, tube.last - tube.first) < 4:
                old.last, old.cells, old.peak = tube.last, old.cells | tube.cells, max(old.peak, tube.peak)
                old.box = (*np.minimum(old.box[:2], tube.box[:2]).tolist(), *np.maximum(old.box[2:], tube.box[2:]).tolist())
                break
        else:
            out.append(tube)
    return out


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
        cost = float(np.minimum(far, 40).mean())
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
    (x0, x1), (y0, y1) = (np.clip([at - radius, at + radius + 1], 0, side).astype(int) for at, side in ((pose[0], shape[1]), (pose[1], shape[0])))
    return x0, y0, x1, y1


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
    centre = np.array([xs.min() + xs.max(), ys.min() + ys.max()]) / 2
    size = np.array([np.ptp(xs) + 1.0, np.ptp(ys) + 1.0])
    tight = np.s_[max(ys.min() - 2, 0) : ys.max() + 3, max(xs.min() - 2, 0) : xs.max() + 3]
    layer, cover = (small(s.luma[thing.at][crop]) * cover)[tight], cover[tight]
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
        ahead = pose + speed
        reach = size * np.exp(pose[2]) * 0.8 + 4
        (left, top), (right, low) = (np.clip(ahead[:2] + k * reach, 0, image.shape[::-1]).astype(int) for k in (-1, 1))
        near = np.zeros_like(gap)
        near[top:low, left:right] = gap[top:low, left:right]
        # What is left of the change once the layer is drawn, as a share of all change near it.
        nearby = float(np.minimum(near, 40).sum()) / coarse**2 + 1
        rated = [_rate(*look, bare, ahead * unit - half)]
        if rated[0][0] > -0.8 * nearby:
            rated += [_rate(*look, bare, start * unit - half) for start in (pose, _outline(gap, size, pose), _outline(near, size, pose)) if start is not None]
        if min(rated, key=lambda r: r[0])[0] > -0.6 * nearby and (not fits or fits[-1] > 0.5):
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
            visible = seen.sum() * found[4]
        if visible < 0.02 * cover.sum() or found[4] < 0.05:
            lost += 1
            if lost > 1:
                break
            continue
        lost = 0
        spare = 2 + (0.2 * cv2.morphologyEx(image, cv2.MORPH_GRADIENT, BLOCK) if s.moved(thing.at, i) >= 0.05 else 0)
        change = np.maximum(np.abs(image - plate) - spare, 0)
        far = change * (gap > 8) * room
        change = np.where(cv2.dilate(seen, np.ones((5, 5))) > 0.1, change[here], far[here] * (alone | (cv2.dilate(seen, np.ones((17, 17))) > 0.1)))
        error = np.maximum(np.abs(image[here] - plate[here] - found[4] * (drawn - seen * plate[here])) - (spare if np.isscalar(spare) else spare[here]), 0) * (change > 0)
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
        speed = np.array([*(found - pose)[:4], 0]) if len(poses) > 1 else speed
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
    return room


def _parts(s: Stretch, tube: Tube, a: int, b: int) -> list[tuple[np.ndarray, float]]:
    """The patches that differ between frames a and b, largest first. The number is above 0 when the patch shows a thing at b."""
    x0, y0, x1, y1 = tube.box
    crop = np.s_[y0:y1, x0:x1]
    gap, room = s.apart(a, b)[crop], _room(s, tube)[crop] > 0
    mask = _solid((gap > max(8, 0.12 * float(gap[room].max(initial=0)))) & room)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask.astype(np.uint8), BLOCK, iterations=2))
    labels *= mask
    sizes = np.bincount(labels.ravel(), minlength=count)[1:]
    now, old, out = s.luma[b][crop], s.plate(a, b)[crop], []
    for k in np.argsort(-sizes)[:6]:
        if sizes[k] < max(10, 0.03 * sizes.max()):
            break
        part = labels == k + 1
        full = np.zeros((s.h, s.w), bool)
        full[crop] = part
        out.append((full, float(np.log(_step(now, part) / _step(old, part)))))
    return out


def _solid(mask: np.ndarray) -> np.ndarray:
    return ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(mask, 3), iterations=2)[3:-3, 3:-3])


def _without(s: Stretch, at: int, other: int, hide: np.ndarray) -> np.ndarray:
    """Frame `other` as seen from frame `at`, but with frame `at` itself wherever `hide` is set."""
    return np.where(hide, s.luma[at], s.plate(other, at))


def _around(s: Stretch, tube: Tube) -> range:
    return range(max(tube.first - 1 - REST, 0), min(tube.last + REST, len(s) - 1) + 1)


def _recall(s: Stretch, tube: Tube, parts: list[tuple[np.ndarray, float]], known: list[Thing]) -> tuple[list[Track], list[tuple[np.ndarray, float]]]:
    """Follow the things already known to be here. Returns their tracks and the patches they do not account for."""
    before, tracks = max(tube.first - 1, 0), []
    changed = np.any([np.zeros((s.h, s.w), bool), *(p for p, _ in parts)], 0)
    cells = tube.cells.repeat(CELL, 0).repeat(CELL, 1)
    touched = np.pad(cells, ((0, s.h - cells.shape[0]), (0, s.w - cells.shape[1])))
    for thing in list(known):
        if (thing.mask & touched).sum() < 0.15 * thing.mask.sum() or len(tracks) > 5:
            continue
        mask = max((thing.mask, s.carried(thing.mask.astype(np.uint8), thing.at, before) > 0), key=lambda m: _step(s.luma[before], m))
        track = _follow(s, tube, Thing(before, mask, s.carried(thing.clean, thing.at, before)), _around(s, tube))
        if track and track.before and track.worth > 0.6:
            known.remove(thing)
            tracks.append(track)
            changed &= ~ndimage.binary_dilation(mask | (_shift(mask.astype(np.uint8), track.carry(-1)) > 0), iterations=3)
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
        old_mask, old_came = (s.carried(m.astype(np.uint8), after, before) > 0 for m in (left if left.any() else changed, came & ~left))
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


def _guest(s: Stretch, tube: Tube) -> Thing | None:
    """What is on screen in the frame of the tube that differs most from the picture before it."""
    x0, y0, x1, y1 = tube.box
    before, best = max(tube.first - 1, 0), None
    for i in range(tube.first, tube.last + 1):
        gap = s.apart(before, i)[y0:y1, x0:x1]
        mask = gap > max(8, 0.15 * float(gap.max()))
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
    ms = s.ms[track.frames]
    solid = track.pose[:, 4] > 0.25
    if solid.sum() < 2:
        return []
    pose, reach = track.pose, float(np.sqrt(track.size.prod()))
    turned = abs(np.median(pose[solid][-3:, 3]) - np.median(pose[solid][:3, 3])) > np.radians(TURN)
    shape = np.column_stack([pose[:, :2], np.exp(pose[:, 2]) * reach / 2, pose[:, 3] * reach / 2])
    first, last = s.ms[max(tube.first - 1, 0)], s.ms[tube.last]
    inside = [_inside(s, track, j) for j in (0, -1)]
    if track.before:
        floor = -np.inf
    elif inside[0]:
        floor = min(ms[0], s.ms[tube.first]) - s.frame_ms
    else:
        floor = ms[0] - 0.3 * (last - ms[0])  # it starts out of sight, but not far away
    roof = np.inf if track.after or not inside[1] else ms[-1] + s.frame_ms
    leaves = not track.after and not inside[1]
    if leaves:
        roof = ms[-1] + 1.5 * s.frame_ms
    fit = fit_ease(ms[solid], shape[solid, :3], first, last, floor, roof, leaves)
    whole = fit_ease(ms[solid], shape[solid], first, last, floor, roof, leaves) if turned else None
    if whole and (whole["rms"] < 1.3 * fit["rms"] + 0.2 or np.abs(fit["to"] - fit["from"]).max() < 1):
        fit = whole
    else:
        fit |= {side: np.append(fit[side], 0) for side in ("from", "to")}
    travel = float(np.hypot(*(fit["to"] - fit["from"])[:2])) * s.ratio
    scale = [max(float(fit[side][2] / (reach / 2)), 0) for side in ("from", "to")]
    grow = scale[1] / max(scale[0], 0.01) if scale[1] > scale[0] else scale[0] / max(scale[1], 0.01)
    turn = float(np.degrees((fit["to"] - fit["from"])[3] / (reach / 2)))
    short = min(s.w, s.h) * s.ratio
    moves = travel > 0.012 * short or grow > 1.05 or abs(turn) > TURN
    if alive and (moves and (grow > 6 or min(scale) ** 2 * track.size.prod() < LARGE * s.w * s.h) or fit["rms"] * s.ratio > 0.04 * max(travel, 0.02 * short)):
        return []
    if max(scale) ** 2 * track.size.prod() > 1.2 * s.w * s.h or fit["rms"] > max(0.5, 0.12 * float(np.ptp(shape[solid, :3], 0).max())):
        return []  # larger than the picture, or on no one curve: not one thing on one move
    fit["start"] = max(fit["start"], s.ms[0])
    if leaves:  # still on its way when it is last seen
        fit["end"] = s.ms[min(track.frames[-1] + 1, len(s) - 1)]
    close = s.ms[-1] + s.frame_ms
    cut_off = fit["end"] > close + s.frame_ms / 2  # the shot ends before the move does
    fit["end"] = min(fit["end"], close)
    boxes = [_box(fit[side][:2], track.size * k, s.ratio) for side, k in zip(("from", "to"), scale)]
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
            data["peak"] = round(fit["peak"])
        data |= {"curve": fit["alike"], "seen": [round(v) for v in fit["seen"]], "off": round(fit["rms"] * s.ratio, 1)}
        events.append(_event("move", fit["start"], fit["end"], conf, err, **data))
    fade = track.pose[:, 4]
    fades = float(np.ptp(fade)) > 0.4 and int(((fade > 0.15) & (fade < 0.85)).sum()) > 1
    begin, rest = s.ms[track.frames[0]], fit["end"] if moves else last
    if fades and not moves:
        faded = fit_ease(ms, fade[:, None] * 40, first, last)
        begin, rest = min(begin, max(faded["start"], begin - 2 * s.frame_ms)), faded["end"]
    style = "slide" if moves and travel > 0.05 * short else "fade" if fades else "pop"
    if not track.before:
        events.append(_event("appear", begin, max(begin, rest), conf, s.frame_ms / 2, box=boxes[1], style=style))
    if not track.after and track.frames[-1] + 1 < len(s):
        gone = s.ms[track.frames[-1] + 1]
        events.append(_event("vanish", gone, gone, conf, s.frame_ms / 2, box=boxes[0], style=style))
    return events


def _inside(s: Stretch, track: Track, j: int) -> bool:
    """The picture's edge does not cut into the thing in row j."""
    half = track.size * np.exp(track.pose[j, 2]) / 2
    return bool((track.pose[j, :2] - half > 1).all() and (track.pose[j, :2] + half < (s.w - 2, s.h - 2)).all())


def _instant(s: Stretch, tube: Tube, parts: list[tuple[np.ndarray, float]], known: list[Thing]) -> list[Event]:
    """What changed from one frame to the next."""
    if not parts:
        return []
    at, mask = tube.first, np.any([p for p, _ in parts], 0)
    balance = sum(o * p.sum() for p, o in parts) / mask.sum()
    kind = "appear" if balance > CAME else "vanish" if balance < -CAME else "change"
    for thing in known:
        there = s.carried(thing.mask.astype(np.uint8), thing.at, at) > 0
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
        known.append(Thing(at, mask, s.plate(at - 1, at), event if kind == "change" else None))
    return [event]


def _crisp(s: Stretch, tube: Tube, parts: list[tuple[np.ndarray, float]]) -> bool:
    """In living footage only something large, hard-edged and quick counts as drawn. Parts of a person never do."""
    if not parts or s.ms[tube.last] - s.ms[tube.first] > 1300:
        return False
    mask = np.any([p for p, _ in parts], 0)
    lean = abs(sum(o * p.sum() for p, o in parts)) / mask.sum()
    contrast = cv2.absdiff(s.luma[tube.last], s.plate(max(tube.first - 1, 0), tube.last))[mask].mean()
    return mask.sum() > LARGE * s.w * s.h and lean > 0.8 and contrast > 25


def _panels(image: np.ndarray):
    """Pairs of long opposite edges. Even partly covered panels have a strip in common."""
    h, w = image.shape
    edge = cv2.absdiff(image[:, 3:], image[:, :-3]) > 10
    bars = cv2.morphologyEx(edge.view(np.uint8), cv2.MORPH_OPEN, np.ones((max(10, h // 16), 1), np.uint8))
    stats = cv2.connectedComponentsWithStats(bars)[2][1:]
    lines = sorted((x + 2 + d // 2, y, y + height) for x, y, d, height, _ in stats.tolist() if d < 12)
    if len(lines) > 50:
        return  # a grille, page of print or dense texture
    for i, (x, y, end) in enumerate(lines):
        paired = []
        for right, top, bottom in lines[i + 1 :]:
            a, b = max(y, top), min(end, bottom)
            if not 0.08 * w < right - x < 0.8 * w or b - a < 0.6 * min(end - y, bottom - top):
                continue
            if x < 4 or right + 5 >= w or b - a < h / 14 or any(min(b, hi) - max(a, lo) > 0.25 * (b - a) for lo, hi in paired):
                continue
            # Reject pairs that enclose the gap between two panels.
            middle = image[a:b, x + 3 : right - 3].mean()
            signs = [middle - image[a:b, col].mean() for col in (x - 4, right + 4)]
            if min(map(abs, signs)) > 6 and signs[0] * signs[1] > 0:
                # Adjacent panels can share two aligned sides after they land.
                line = image[a:b, x + 4 : right - 4].mean(1)
                joins = np.flatnonzero(abs(np.diff(line)) > 6)
                edges = [a]
                for at in joins + a:
                    if min(at - edges[-1], b - at) > h / 14:
                        edges.append(int(at))
                for first, last in zip(edges, [*edges[1:], b]):
                    yield x, first, right, last
                paired.append((a, b))


def _slide(s: Stretch, frames: np.ndarray, ms: np.ndarray, box: tuple, vertical: bool) -> Event | None:
    """Follow the visible interior and its edges back from rest, independently of adjacent layers."""
    x, y, right, end = box
    pad = (end - y) // 4
    band = frames[:, y + pad : end - pad]
    template = band[-1, :, x - 4 : right + 5]
    # At the screen edge, register the visible side alone.
    positions = []
    for image in band:
        _, score, _, (at, _) = cv2.minMaxLoc(cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED))
        if score < 0.65:
            side = template.shape[1] // 3
            _, score, _, (at, _) = cv2.minMaxLoc(cv2.matchTemplate(image, template[:, :side], cv2.TM_CCOEFF_NORMED))
            if score < 0.75 or at + template.shape[1] < image.shape[1] - 2:
                _, score, _, (at, _) = cv2.minMaxLoc(cv2.matchTemplate(image, template[:, -side:], cv2.TM_CCOEFF_NORMED))
                at -= template.shape[1] - side
                if score < 0.75 or at > 2:
                    return None
        positions.append(at + 4)
    values = np.array(positions)
    travel = abs(values[0] - values[-1])
    if travel < 8 or np.abs(np.diff(values)).sum() > 1.25 * travel:
        return None
    first = np.flatnonzero(abs(values - values[0]) > 1)[0] - 1
    last = np.flatnonzero(abs(values - values[-1]) > 1)[-1] + 1
    if last - first < 4:
        return None
    fit = fit_ease(ms, values[:, None], ms[first], ms[last], ms[0], ms[-1])
    if fit["rms"] > 1.5 or fit["end"] - fit["start"] < 3 * s.frame_ms:
        return None
    def location(x):
        bounds = [x, y, right - box[0], end - y]
        return [round(float(bounds[k]) * s.ratio) for k in ((1, 0, 3, 2) if vertical else range(4))]

    return _event("move", fit["start"], fit["end"], 0.9, s.frame_ms, box_from=location(values[0]),
                  box_to=location(values[-1]), ease=fit["ease"], off=round(fit["rms"] * s.ratio, 1),
                  curve=fit["alike"], seen=list(map(round, fit["seen"])), peak=round(fit["peak"]))


def _layers(s: Stretch, active: np.ndarray, camera: list[Event]) -> list[Event]:
    """Separate simultaneous rigid slides before connected changes join them into a single object."""
    busy = (active > FAINT).sum((1, 2)) >= 8
    busy = ndimage.binary_closing(np.pad(busy, 2), iterations=1)[2:-2]
    edges = np.flatnonzero(np.diff(np.r_[False, busy, False]))
    events = []
    for start, stop in zip(edges[::2], edges[1::2]):
        if stop - start < 5 or s.ms[stop - 1] - s.ms[start] > LONG_MS:
            continue
        a, b = max(0, start - REST), min(len(s), stop + REST)
        slides = []
        for vertical in (False, True):
            frames = s.luma[a:b]
            if vertical:
                frames = frames.swapaxes(1, 2)
            boxes = list(_panels(frames[-1]))
            if len(boxes) >= 2:
                for box in boxes:
                    if move := _slide(s, frames, s.ms[a:b], box, vertical):
                        slides.append(move)
        if len(slides) < 2:
            continue
        # A pan carries many edges together. An apparent camera step can
        # also come from several panels, so check their actual displacements.
        if any(e.start < s.ms[stop - 1] and e.end > s.ms[start - 1] for e in camera):
            shifts = [np.subtract(e.data["box_to"][:2], e.data["box_from"][:2]) for e in slides]
            if np.ptp(shifts, axis=0).max() <= 2 * s.ratio:
                continue
        events += slides
        for move in slides:
            # Leave other changes at the same moment for the general tracker.
            one, two = np.array([move.data[k] for k in ("box_from", "box_to")]) / (s.ratio * CELL)
            x, y = np.maximum(0, np.minimum(one, two)[:2].astype(int) - 2)
            u, v = np.ceil(np.maximum(one, two)[:2] + one[2:]).astype(int) + 2
            active[start:stop, y:v, x:u] = 0
    return events


def _things(s: Stretch, active: np.ndarray, sways: bool, camera: list[Event]) -> tuple[list[Event], dict]:
    """Everything that changes inside one shot beside the camera, and a summary of what never settles."""
    events = _layers(s, active, camera)
    tubes, restless, whole = _tubes(s, active, events)
    living = restless.copy()
    alive = sways or float(np.median((active[1:] > FAINT).mean((1, 2)))) > 0.022
    fit = [t for t in tubes if s.ms[t.last] - s.ms[t.first] <= LONG_MS and restless[t.cells].mean() <= 0.6 and (t.calm < STILL or t.peak > 90) and t.cells.mean() < 0.6]
    most = 6 + round(3 * (s.ms[-1] - s.ms[0]) / 1000)
    worthy = {id(t) for t in sorted(fit, key=lambda t: -t.peak * np.sqrt(t.cells.sum()) / (1 + t.calm))[:most]}

    def one(tube: Tube, known: list[Thing]) -> bool:
        """Turn one tube into events. False when it is living movement that no single thing explains."""
        if id(tube) not in worthy:
            return False
        parts = _parts(s, tube, max(tube.first - 1, 0), tube.last)
        drawn = not alive or _crisp(s, tube, parts)
        if tube.last == tube.first:
            events.extend(_instant(s, tube, parts, known) if drawn else [])
            return drawn
        good, parts = _recall(s, tube, parts, known)  # what is known to be drawn may move over living footage too
        if drawn and (parts or not good):
            tracks = [_best_track(s, tube, parts)]
            if 1 < len(parts) < 5 and tube.calm < STILL and not alive and not (tracks[0] and tracks[0].worth > 0.6):
                tracks = [_best_track(s, tube, [part], alone=False) for part in parts]
            sure = 0.8 if alive else 0.75 if s.moved(max(tube.first - 1, 0), tube.last) > 1 else 0.6
            good += [track for track in tracks if track and track.worth > sure and track.size.prod() < 0.8 * s.w * s.h]
        for track in good:
            events.extend(_describe(s, tube, track, alive))
            if track.after:
                known.append(_landed(s, track))
        return bool(good)

    for group in _groups(tubes):
        known: list[Thing] = []  # what came in is known when it moves on
        for tube in group:
            if not one(tube, known):
                living[tube.cells] = True
    events += _light(s, whole)
    return events, {"living": round(float(living.mean()), 2)}


def _light(s: Stretch, whole: np.ndarray) -> list[Event]:
    """The whole picture gets lighter, darker or another tone at once, and stays that way."""
    out, level = [], s.luma.mean((1, 2))
    labels, _ = ndimage.label(whole)
    for (run,) in ndimage.find_objects(labels):
        a, b = run.start, run.stop
        lasts = 3 < a and b < len(s) - 3 and abs(np.median(level[b : b + 6]) - np.median(level[a - 6 : a])) > 2
        if lasts and b - a < 4 and s.moved(a - 1, b) < 2:
            out.append(_event("change", s.ms[a], s.ms[b - 1], 0.7, s.frame_ms / 2, box=[0, 0, round(s.w * s.ratio), round(s.h * s.ratio)], style="cut"))
    return out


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
        slow, count = ndimage.label(speed < 0.08 * np.percentile(speed, 95))
        rests = [p[0] for p in ndimage.find_objects(slow) if ms[i + p[0].stop - 1] - ms[i + p[0].start] > 350]
        edges = [i, *(i + k for r in rests for k in (r.start, r.stop - 1)), j]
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
    trembling = ndimage.binary_closing(np.pad(trembling, wide, "edge"), np.ones(wide))[wide:-wide]
    edge = 3 * around
    if trembling[:edge].any():
        trembling[: int(trembling.argmax())] = True
    if trembling[-edge:].any():
        trembling[len(trembling) - int(trembling[::-1].argmax()) :] = True
    labels, _ = ndimage.label(trembling)
    size = np.hypot(swing["x"], swing["y"])
    return [(p[0].start, p[0].stop - 1, float(np.percentile(size[p[0]], 90))) for p in ndimage.find_objects(labels)]


def _freezes(s: Stretch, job: Job, active: np.ndarray, pace: np.ndarray) -> list[Event]:
    """Footage that was running and stops dead. A picture that glides to rest, or never moved, is not a freeze."""
    diff, change, out = job.scan.diff[s.index], job.scan.change[s.index], []
    labels, _ = ndimage.label(job.scan.repeat[s.index])
    for (run,) in ndimage.find_objects(labels):
        a, b = run.start, run.stop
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
    frames = round(250 / s.frame_ms)
    level = np.log(np.maximum(_smooth(ndimage.median_filter(pace, frames), frames), 1e-6))
    slope = np.abs(np.gradient(level, s.ms))
    labels, _ = ndimage.label((slope < 0.0008) & (pace > SLOW / 2))
    flats = [p[0] for p in ndimage.find_objects(labels) if s.ms[p[0].stop - 1] - s.ms[p[0].start] > 500]
    rates = [float(np.exp(np.median(level[p]))) for p in flats]
    out = []
    for p, q, one, two in zip(flats, flats[1:], rates, rates[1:]):
        busier = np.log(np.median(diff[q]) / max(np.median(diff[p]), 0.01))
        a, b = p.stop - 1, q.start
        if abs(np.log(two / one)) > 0.6 and busier * np.log(two / one) > 0 and abs(busier) > 0.18 and s.ms[b] - s.ms[a] < 1200:
            out.append(_event("speed", s.ms[a], s.ms[b], 0.5, 100, **{"from": round(one / rates[0], 1), "to": round(two / rates[0], 1)}))
    return out


def _camera(s: Stretch, job: Job) -> tuple[list[Event], bool]:
    """Pans, zooms, turns and shakes that a viewer would notice, and whether the picture sways as if hand-held."""
    centre = np.array([(s.w - 1) / 2, (s.h - 1) / 2, 1])
    steps = np.zeros((len(s), 4))
    for i in range(1, len(s)):
        m = s.carry(i - 1, i)
        steps[i] = *(m @ centre - centre)[:2], np.log(np.hypot(m[0, 0], m[1, 0])), np.arctan2(m[1, 0], m[0, 0])
    short = min(s.w, s.h)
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

    events = []
    for k, line in calm.items():
        if wild:
            strokes = [(0, len(s) - 1)] if abs(line[-1] - line[0]) > 2 * least[k] else []
        else:
            strokes = _strokes(line, s.ms, 0.25 * least[k], least[k], 0, len(s) - 1)
        for a, b in strokes:
            travel, others = float(line[b] - line[a]), np.sort(swings[k])[:-1]
            if len(others) > 2 and abs(travel) < 2.5 * np.percentile(others, 75):
                continue
            event = _stroke(s, k, lines, line, a, b, travel, unit, centre, sways, wild)
            if k == "zoom" and event.data["amount"] < 1.03 and (sways or event.end - event.start < 1000):
                continue
            fixed = _fixed(s, a, b) if k in "xy" and not sways else None
            if fixed:
                event.data |= {"made_by": "edit", "fixed": fixed, "evidence": "content slides, as a page scrolls, while the part in `fixed` stays put"}
            event.conf = float(np.clip(np.median(job.scan.trust[s.index[a : b + 1]]), 0, 0.6 if wild else 0.95))
            events.append(event)
    zooms = [e for e in events if e.data["move"].startswith("zoom")]
    events = [e for e in events if not any(_shifts(z, e, short * s.ratio) for z in zooms)]
    return events + ([] if wild else _trembles(s, job, shakes)), sways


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
        data["centre"] = [round(float(c - d / np.expm1(travel / unit["zoom"])) * s.ratio) for c, d in zip(centre, shift)]
    off = fit["rms"] * s.ratio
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


def _trembles(s: Stretch, job: Job, shakes: list[tuple[int, int, float]]) -> list[Event]:
    """Shakes worth telling: a burst at a cut on its own, all hand-held tremble of the shot as one."""
    out, loose = [], []
    for a, b, size in shakes:
        if _at_cut(s, job, (a, b, size)):
            out.append((a, b, size, "edit", "a short burst at a cut"))
        else:
            loose.append((a, b, size))
    if loose:
        out.append((loose[0][0], loose[-1][1], max(size for *_, size in loose), "camera", "irregular tremble, as when held by hand"))
    return [
        _event("camera", s.ms[a], s.ms[b], 0.8, 2 * s.frame_ms, move="shake", amount=round(size * s.ratio, 1), made_by=maker, evidence=why)
        for a, b, size, maker, why in out
        if size > 0.004 * s.w
    ]


def _spans(job: Job) -> list[tuple[Event | None, float, float]]:
    """Each shot without the transitions at its ends, in pieces short enough for memory."""
    shots = job.of("shot") or [None]
    out = []
    for shot in shots:
        a, b = (shot.start, shot.end) if shot else (0.0, job.media.duration_ms)
        for join in job.of("transition"):
            if join.start - 1 <= a < join.end or a < join.end <= b and join.start <= a + 1:
                a = max(a, join.end)
            elif a < join.start < b:
                b = min(b, join.start)
        edges = np.linspace(a, b, max(1, round((b - a) / CHUNK_MS)) + 1)
        out += [(shot, *edge) for edge in zip(edges, edges[1:]) if edge[1] - edge[0] > 3 * job.media.frame_ms]
    return out


def _stretch(job: Job, a: float, b: float) -> tuple[list[Event], dict]:
    """Everything that moves in one stretch of one shot, and what to note about the shot."""
    s = Stretch(job, a, b)
    if len(s) < 3:
        return [], {}
    active = _activity(s)
    pace = np.array([0.0, *(s.moved(i - 1, i) for i in range(1, len(s)))]) / s.frame_ms
    camera, sways = _camera(s, job)
    things, about = _things(s, active, sways, camera)
    joins = job.of("cut", "transition", "flash")
    things = [e for e in things if e.data.get("style") != "cut" or not any(j.start - 100 < e.start < j.end + 100 for j in joins)]
    speeds = _speeds(s, pace, job.scan.diff[s.index])
    if speeds:  # one steady drift seen at changing speed
        drifts = [e for e in camera if e.data["move"].startswith(("pan", "tilt"))]
        for drift in drifts[1:]:
            camera.remove(drift)
        for drift in drifts[:1]:
            drift.end = max(e.end for e in drifts)
            drift.data = {k: drift.data[k] for k in ("move", "made_by")} | {"amount": round(sum(e.data["amount"] for e in drifts), 1), "ease": "linear"}
    return camera + things + speeds + _freezes(s, job, active, pace), about | ({} if camera else {"camera": "still"})


def run(job: Job) -> None:
    spans, threads = _spans(job), cv2.getNumThreads()
    cv2.setNumThreads(1)  # on pictures this small its own threads cost three times what they save
    try:
        found = [_stretch(job, a, b) for _, a, b in spans]
    finally:
        cv2.setNumThreads(threads)
    for (shot, *_), (events, about) in zip(spans, found):
        job.events += events
        if shot:
            shot.data |= about
    for kind, words in (("camera", "camera movement"), ("move", "things that travel, scale or turn inside a shot"), ("freeze", "frozen footage"), ("speed", "changes of playback speed")):
        if not job.of(kind):
            job.absent.append(words)
