"""Where the picture behind everything goes: told by votes of the parts of the frame, over steps long enough to see it move or stand.

From one frame to the next a passer-by with much detail outvotes a plain wall, and a wall that stands still looks like one that moves slowly.
Here every part of the frame has one vote, however much detail it has, and looks across many frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .scan import LK, chain, lit

ROWS, COLS = 5, 8  # parts of the frame that vote
EDGE = np.array([row in (0, ROWS - 1) or col in (0, COLS - 1) for row in range(ROWS) for col in range(COLS)])
CORNERS = [[COLS * row + col, COLS * row + beside, COLS * near + col] for row, near in ((0, 1), (ROWS - 1, ROWS - 2)) for col, beside in ((0, 1), (COLS - 1, COLS - 2))]
CELL = 26  # px here: one point per cell
OFF = 0.4  # px here that a tracked point may be off
LONG_MS, FAR = 1500, 12  # a look spans as many frames as it takes to move this many px, and no longer than this
SHORT_MS = 250  # a slow camera goes no visible way in less
REST_MS = 120  # from one look to the next: where it goes fast, not every frame is looked at
HELD = 0.4  # share of the corners that stand still although the camera is said to move them: then something in front moves. A logo holds one of four


@dataclass
class Look:
    """What the ground does from frame a to frame b."""

    a: int
    b: int
    ms: float  # how long that is
    step: np.ndarray  # dx, dy of the middle, log scale, angle
    goes: float  # share of the parts that go along with `step`
    held: float  # share of the four corners that stand still where `step` would move them
    rests: float  # share of the parts that stand still
    seen: float  # share of the parts with anything in them that can be followed
    framed: float  # share of the frame that moves as one picture in a frame or beside a bar that stands still. 0 when it is not so
    depth: float  # how differently far the points go that `step` takes along: nothing in a zoom, much where a camera passes near and far things
    flow: np.ndarray  # x, y and their way, of every tracked point

    @property
    def still(self) -> bool:
        return not self.framed and self.rests > 0.15 and (self.held >= HELD or self.ms > SHORT_MS and np.abs(self.step * (1, 1, 240, 240)).max() < 0.5)


def corners(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """The strongest corner of every cell inside `box` that has one."""
    top, bottom, left, right = box
    half = CELL // 2
    rows, cols = (bottom - top) // CELL, (right - left) // CELL
    if min(rows, cols) < 2:
        return np.zeros((0, 2), np.float32)
    strength = cv2.cornerMinEigenVal(cv2.pyrDown(image[top:bottom, left:right]), 5, ksize=3)[: rows * half, : cols * half]
    cells = strength.reshape(rows, half, cols, half).swapaxes(1, 2).reshape(rows * cols, -1)
    best = cells.argmax(1)
    row, col = np.divmod(np.arange(rows * cols), cols)
    points = np.stack([left + 2 * (col * half + best % half), top + 2 * (row * half + best // half)], 1)
    return points[cells.max(1) > 1e-5].astype(np.float32)


def matrix(step: np.ndarray, middle: np.ndarray) -> np.ndarray:
    dx, dy, grow, angle = step
    c, s = np.exp(grow) * np.cos(angle), np.exp(grow) * np.sin(angle)
    turn = np.array([[c, -s], [s, c]])
    return np.column_stack([turn, middle + (dx, dy) - turn @ middle])


def follow(one: np.ndarray, two: np.ndarray, points: np.ndarray, guesses: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Where each point went, looked for from every guess, and whether it is found there and leads back."""
    there, least = points.copy(), np.full(len(points), np.inf)
    for guess in guesses:
        at, ok, error = cv2.calcOpticalFlowPyrLK(one, two, points, guess.astype(np.float32), **LK, maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        back, again, _ = cv2.calcOpticalFlowPyrLK(two, one, at, points.copy(), **LK, maxLevel=0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        error = np.where((ok & again).ravel().astype(bool) & (np.linalg.norm(back - points, axis=1) < 0.5), error.ravel(), np.inf)
        better = error < least - 0.01
        there[better], least[better] = at[better], error[better]
    return there, np.isfinite(least)


def look(one: np.ndarray, two: np.ndarray, points: np.ndarray, guess: np.ndarray, box: tuple[int, int, int, int]) -> tuple | None:
    """The step that most parts of the frame take, and how the votes stand. None when too little can be followed."""
    h, w = one.shape
    middle = np.array([(w - 1) / 2, (h - 1) / 2])
    go = lambda m: points @ m[:, :2].T + m[:, 2]
    starts = [points, go(matrix(guess, middle))]
    there, found = follow(one, two, points, starts if np.abs(starts[1] - points).max() > 1 else starts[:1])
    points, there = points[found], there[found]
    if len(points) < 12:
        return None
    top, bottom, left, right = box
    part = np.minimum(((points[:, 1] - top) * ROWS / (bottom - top)).astype(int), ROWS - 1) * COLS + np.minimum(((points[:, 0] - left) * COLS / (right - left)).astype(int), COLS - 1)
    count = np.bincount(part, minlength=ROWS * COLS)
    seen, way = count > 0, there - points
    share = lambda yes, where: float((np.bincount(part, yes, minlength=ROWS * COLS)[where] / count[where]).mean()) if where.any() else 0.0
    edge, rests = EDGE[part], np.linalg.norm(way, axis=1) < OFF
    fit = lambda of: [cv2.estimateAffinePartial2D(points[of], there[of], ransacReprojThreshold=1.0, maxIters=300)[0]] if of.sum() > 7 else []

    def rate(m: np.ndarray) -> tuple:
        due = go(m) - points
        size = np.linalg.norm(due, axis=1)
        along = np.linalg.norm(way - due, axis=1) < np.maximum(OFF, 0.1 * size)
        return share(along, seen), m, along, rests & (size > 2.5 * OFF)

    def sides(along: np.ndarray, stays: np.ndarray) -> tuple[int, int]:
        """How many of the four corners go along, and how many stand still although they should."""
        went, stayed = (np.bincount(part, which, minlength=ROWS * COLS) > count / 2 for which in (along & ~stays, stays))
        ahead = [int(went[c].sum()) - int(stayed[c].sum()) for c in CORNERS]
        return sum(n > 0 for n in ahead), sum(n < 0 for n in ahead)

    rated = [rate(m) for m in (matrix(guess, middle), *fit(edge | True), *fit(edge)) if m is not None]
    goes, m, along, stays = max(rated, key=lambda r: r[0])
    framed = 0.0
    if 0.1 < share(rests, seen) < 0.75 and (inner := fit(~rests)) and inner[0] is not None:  # a frame or a bar that stands still, and a picture that moves in it
        other = rate(inner[0])
        moving = (seen & (np.bincount(part, rests, minlength=ROWS * COLS) <= count / 2)).reshape(ROWS, COLS)
        alike = (np.bincount(part, other[2], minlength=ROWS * COLS) >= count / 2).reshape(ROWS, COLS)
        rows, cols = np.flatnonzero(moving.any(1)), np.flatnonzero(moving.any(0))
        if moving.sum() > 0.25 * moving.size and alike[moving].mean() > 0.6:  # parts cut by the edge of the picture do neither
            box = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
            if (seen.reshape(ROWS, COLS) & ~moving)[box].sum() < 2 and moving[box].size < moving.size:
                framed = moving[box].size / moving.size
                goes, m, along, stays = other
        if not framed and sides(*other[2:]) >= (3, 0) and sides(*other[2:])[1] == 0:  # the corners go, the middle stands: a card lies on a picture that moves
            _, m, along, stays = other
            goes = share(along, moving.ravel())
    step = np.array([*(m[:, :2] @ middle + m[:, 2] - middle), np.log(np.hypot(m[0, 0], m[1, 0])), np.arctan2(m[1, 0], m[0, 0])])
    held = sides(along, stays)[1] / 4
    return step, goes, held, share(rests, seen), float(seen.mean()), framed, _depth(go(m) - points, way), np.column_stack([points, way])


def _depth(due: np.ndarray, way: np.ndarray) -> float:
    size = np.linalg.norm(due, axis=1)
    far = (size > 3) & (np.linalg.norm(way, axis=1) > OFF)  # what stands still is laid over the picture, not far away
    return float(np.ptp(np.percentile((way * due).sum(1)[far] / size[far] ** 2, (25, 75)))) if far.sum() > 14 else 0.0


def looks(frames: np.ndarray, ms: np.ndarray, steps: np.ndarray) -> list[Look]:
    """One look after the other through a shot. `steps` say where the camera seems to go from each frame to the next."""
    box = lit(frames[:: max(1, len(frames) // 7)])
    if min(box[1] - box[0], box[3] - box[2]) < 4 * CELL:
        return []
    middle = np.array([(frames.shape[2] - 1) / 2, (frames.shape[1] - 1) / 2])
    rim = np.array([[0, 0], [2, 0], [0, 2], [2, 2]]) * middle
    found, i, reach = [], 0, len(frames)
    while i < len(frames) - 1:
        j, points = i + 1, corners(frames[i], box)
        while j < min(len(frames) - 1, i + reach) and ms[j + 1] - ms[i] <= LONG_MS and np.abs(rim @ (m := matrix(chain(steps[i + 1 : j + 1]), middle))[:, :2].T + m[:, 2] - rim).max() < FAR:
            j += 1
        for _ in range(3):  # what cannot be followed this far can be over fewer frames
            told = look(frames[i], frames[j], points, chain(steps[i + 1 : j + 1]), box) if len(points) > 11 else None
            seen = told and Look(i, j, ms[j] - ms[i], *told)
            clear = bool(seen) and (seen.goes > 0.45 or seen.still or seen.framed)
            if clear or j - i < 2:
                break
            j = (i + j + 1) // 2
        found += [seen] if seen else []
        reach = (j - i) * (2 if clear else 1)
        i = j if seen and seen.still else max(j, int(np.searchsorted(ms, ms[i] + REST_MS - 0.1)))
    return found


def votes(looked: list[Look], line: np.ndarray, a: int, b: int) -> tuple[float, float, float, np.ndarray] | None:
    """What was seen while `line` went from frame a to b: how well the ground goes along, how many of its corners stand still, how much of the frame
    could be followed, and every point with its way. A look counts as much as the line moves in it. None where nobody looked."""
    parts = [x for x in looked if min(x.b, b) > max(x.a, a)]
    weight = np.array([abs(line[min(x.b, b)] - line[max(x.a, a)]) for x in parts])
    if not weight.sum() > 0:
        return None
    goes, held, seen = (np.array([[x.goes, x.held, x.seen] for x in parts]) * weight[:, None]).sum(0) / weight.sum()
    return float(goes), float(held), float(seen), np.concatenate([x.flow for x in parts])
