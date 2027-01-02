"""Hangs: moments in which the picture stands still although the same thing goes on moving right before and right after."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .scan import Scan

STEPS = 4  # of the motion on either side that are looked at
APART = 15  # ms from one step to the next at the least: a 120th of a second shows too little of it
MOVES = 4  # of 255, the change in the busiest spot from one frame to the next: noise and grain have less
VISIBLE = 1.5  # px at 270 lines that a thing falls behind: less is not seen
ALIVE = 0.4  # of 255: as much changes on average in every picture of living footage
MEANT, LONGEST = 600, 3000  # ms from which a stop is a freeze somebody wanted: one that goes on where it stopped, and one after which time was lost
LK = {"winSize": (15, 15), "maxLevel": 3, "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02)}


def hangs(scan: Scan, shots: list[dict], flashes: list[dict] = ()) -> list[list]:
    """Each hang as [ms, for how many ms the picture stands, how it goes on].

    That is "ahead" when it jumps to where it would be by now, "same" when it goes on where it stopped, "" when that cannot be told.

    Not a rest that is meant: that one begins or ends gently, turns back, or something else moves after it. Nor pictures held at a steady pace,
    such as film in a file with more frames and animation drawn on twos. Nor one that begins or ends with a flash: that is flicker.
    """
    found = []
    views: list[list[dict]] = []
    for s in shots:  # where much was lost the picture leaps, and that was told as a cut to the same view
        if views and s["data"]["setup"] == views[-1][-1]["data"]["setup"]:
            views[-1].append(s)
        else:
            views.append([s])
    for view in views:
        first, stop = np.searchsorted(scan.ms, [view[0]["start"] + 1, view[-1]["end"] - 1])
        new = np.union1d(first, first + np.flatnonzero(~scan.repeat[first:stop]))
        ms = scan.ms[new] if first < stop else new
        held = np.diff(ms)
        begins = ms[:-1][held > 1.4 * np.median(held)] if len(held) else held
        for k in range(STEPS, len(held) - STEPS):
            pace = max(np.median(held[max(0, k - 5) : k]), np.median(held[k + 1 : k + 6]))
            long = max(2.6 * pace, pace + 28)  # one picture shown twice is nothing anybody sees
            if not long < held[k] < LONGEST or max(held[k - 1], held[k + 1]) > long or held[k] < 2.5 * pace and _steady(begins[np.abs(begins - ms[k]) < 1500], scan.media.frame_ms):
                continue
            if any(f["start"] <= ms[k + 1] + scan.media.frame_ms and f["end"] >= ms[k] - scan.media.frame_ms for f in flashes):
                continue
            how = _goes_on(scan, new, k, pace, held[k]) or _in_film(scan, new, k, held) if _stands(scan, new, k) else None
            if how is not None:
                found.append([round(float(ms[k]), 1), round(float(held[k]), 1), how])
    return found


def _stands(scan: Scan, new: np.ndarray, k: int) -> bool:
    """Whether nothing at all changes in the hold at new[k]. In a calm moment of a film as much changes as beside it."""
    beside = [np.median(scan.diff[side]) for side in (new[k - STEPS : k + 1], new[k + 2 : k + 3 + STEPS])]
    return scan.diff[new[k] + 1 : new[k + 1]].max(initial=0) < 0.35 * min(beside)


def _in_film(scan: Scan, new: np.ndarray, k: int, held: np.ndarray) -> str | None:
    """How it goes on after the hold at new[k] in living footage: there something changes in every picture, so nothing stands by itself. None where others are held as well."""
    near = np.abs(scan.ms[new] - scan.ms[new[k]]) < 1500
    near[k : k + 2] = False
    sides = [scan.diff[new[near & side]] for side in (np.arange(len(new)) < k, np.arange(len(new)) > k)]
    still = scan.diff[new[k] + 1 : new[k + 1]].max(initial=0)
    gap = cv2.absdiff(*scan.window(scan.ms[new[k - 1]], scan.ms[new[k]] + 0.02)[2][[0, -1]])
    if (gap > 0).mean() < 0.5 or gap.std() < 0.5:
        return None  # drawn: most of it stands still while something moves, or all of it gets lighter alike
    if (held[near[: len(held)]] > 1.7 * np.median(held[near[: len(held)]])).any() or min(map(len, sides)) < 12 or min(np.percentile(side, 5) for side in sides) < max(ALIVE, 5 * still):
        return None
    if scan.diff[new[k + 1]] > 1.5 * np.median(np.concatenate([side[-5:] if n == 0 else side[:5] for n, side in enumerate(sides)])):
        return "ahead"
    return "same" if held[k] < MEANT else None


def _steady(begins: np.ndarray, frame_ms: float) -> bool:
    """Whether pictures are held longer at a steady pace, as every fifth one of film in a file with 30 a second. One or two may be missing."""
    gaps = np.diff(begins)
    if len(gaps) < 3:
        return False
    pace = gaps[np.abs(gaps / np.sort(gaps)[len(gaps) // 2] - 1) < 0.4].mean()  # every third or fourth frame, in turn
    return (np.abs(gaps - pace * np.maximum(1, (gaps / pace).round())) < min(1.2 * frame_ms, pace / 4)).mean() >= 0.6


def _goes_on(scan: Scan, new: np.ndarray, k: int, pace: float, held: float) -> str | None:
    """How the same motion goes on after the hold at new[k]. None when it is another one, or none to speak of."""
    sides = new[k - STEPS : k + 1][::-1], new[k + 2 : k + 3 + STEPS]
    usual, change = ([np.median(rows[side]) for side in sides] for rows in (scan.diff, scan.change))
    if min(change) < MOVES or max(usual) > 4 * min(usual) or any(scan.diff[side[0]] < 0.3 * u for side, u in zip(sides, usual)):
        return None  # it comes to rest, or from rest: told here without looking at the pictures
    wide = max(1, round(APART / pace))
    back, on = new[max(0, k - STEPS * wide) : k + 1][::-wide], new[k + 1 : k + 2 + STEPS * wide][::wide]
    if min(len(back), len(on)) <= STEPS:
        return None
    index, _, luma, _ = scan.window(scan.ms[back[-1]], scan.ms[on[-1]] + 0.1)
    past, later = ([luma[i - index[0]] for i in side] for side in (back, on))
    before, after = [_flow(*pair) for pair in zip(past[1:], past)], [_flow(*pair) for pair in zip(later, later[1:])]
    if all(len(way) for _, way in before + after):
        (spots, ways), (there, then) = before[0], after[0]
        speeds = [[_far(way) for _, way in side] for side in (before, after)]
        apart = np.linalg.norm(there[:, None] - spots[None], axis=2)
        ways = ways[apart.argmin(1)]
        alike = np.median((ways * then).sum(1) / np.linalg.norm(ways, axis=1) / np.linalg.norm(then, axis=1))
        step = speeds[0][0]
        behind = step * (held - pace) / (pace * wide)
        sudden = all(side[0] > 0.5 * max(side) for side in speeds) and 0.4 < step / speeds[1][0] < 2.5
        if alike > 0.8 and sudden and behind > VISIBLE and np.median(apart.min(1)) < behind + 30:
            near, far = (_miss(past[0], later[0], there, then * steps) for steps in (1 / wide, held / pace / wide))
            how = "ahead" if far < 0.6 * near else "same" if near < 0.6 * far else ""
            return how if how == "ahead" or held < MEANT else None
    return "ahead" if _lost(scan, new[k + 1], sides) and _in_place(past, later) else None


def _lost(scan: Scan, jump: int, sides: tuple[np.ndarray, np.ndarray]) -> bool:
    """Whether what never rests, such as people on film, is much further on after the hold than one frame could take it."""
    for rows, least in ((scan.diff, 1.8), (scan.change, 1.3)):
        usual = [np.median(rows[side]) for side in sides]
        if rows[jump] < least * np.median(rows[np.concatenate(sides)]) or max(usual) > 4 * min(usual) or any(rows[side[0]] < 0.5 * u for side, u in zip(sides, usual)):
            return False
    return True


def _in_place(past: list[np.ndarray], later: list[np.ndarray]) -> bool:
    """Whether the jump after the hold changes the same places as the motion before and after it."""
    jump, *sides = (
        np.maximum.reduce([cv2.dilate(cv2.absdiff(a, b), np.ones((9, 9), np.uint8)) for a, b in zip(side, side[1:])]) > 12 for side in ([past[0], later[0]], past, later)
    )
    return all((jump & side).sum() > 0.6 * side.sum() for side in sides)


def _miss(one: np.ndarray, two: np.ndarray, spots: np.ndarray, ways: np.ndarray) -> float:
    """How badly what is at these spots of the second picture fits the first one where it would have come from, give or take 2 px."""
    found = []
    for (x, y), (fx, fy) in zip(spots.round().astype(int), (spots - ways).round().astype(int)):
        if min(x, y, fx - 2, fy - 2) >= 7 and max(x, fx + 2) < one.shape[1] - 7 and max(y, fy + 2) < one.shape[0] - 7:
            found.append(cv2.matchTemplate(one[fy - 9 : fy + 10, fx - 9 : fx + 10], two[y - 7 : y + 8, x - 7 : x + 8], cv2.TM_SQDIFF).min())
    return float(np.median(found)) ** 0.5 if found else float("inf")


def _far(way: np.ndarray) -> float:
    return float(np.median(np.linalg.norm(way, axis=1))) if len(way) else 0.0


def _flow(one: np.ndarray, two: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points of what moved between two pictures, and how far each went, px. Both empty when next to nothing did."""
    gap = cv2.dilate(cv2.threshold(cv2.absdiff(one, two), 8, 255, cv2.THRESH_BINARY)[1], np.ones((9, 9), np.uint8))
    spots = cv2.goodFeaturesToTrack(two, 200, 0.01, 5, mask=gap)
    if spots is not None:
        from_, ok, _ = cv2.calcOpticalFlowPyrLK(two, one, spots, None, **LK)
        again, sure, _ = cv2.calcOpticalFlowPyrLK(one, two, from_, None, **LK)
        way = (spots - from_)[:, 0]
        good = (ok & sure).ravel().astype(bool) & (np.linalg.norm(again - spots, axis=2)[:, 0] < 0.7) & (np.linalg.norm(way, axis=1) > 0.25)
        if good.sum() >= 4:
            return spots[good, 0], way[good]
    return np.zeros((0, 2)), np.zeros((0, 2))
