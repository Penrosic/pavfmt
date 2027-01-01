"""What a viewer knows at once and no single event says: how each shot was made, its colours, the part of the frame it fills, how its light changes, how it ends."""

from __future__ import annotations

import cv2
import numpy as np

from .core import Event, Job
from .scan import BLOCK, Scan, block_likeness, chain, lit, tiles, warp
from .speech import ends

SQUARE = 6  # thumb pixels
SAME = 5  # grey levels a square may change by while the picture counts as still
HELD = 1000  # ms
BAR = 0.03  # of the frame's height or width
PLAIN = 3  # how far from grey a pixel of a black and white video may be, of 128
SLOW = 500  # ms
CLEAR = 12  # of 100, a change of light nobody misses
LEAST = 1000  # ms a shot must last before a still picture can be told from people who hardly move
DARK = 28  # greys below this say nothing: a hall without light is as even as an empty page


def run(job: Job) -> None:
    if not job.of("shot"):
        return
    scan, threads = job.scan, cv2.getNumThreads()
    cv2.setNumThreads(1)  # on pictures this small its own threads cost more than they save
    try:
        describe(job, scan)
    finally:
        cv2.setNumThreads(threads)
    if (last := ending(job, blocks(scan.luma))).data:
        job.events.append(last)


def describe(job: Job, scan: Scan) -> None:
    views, signs = [], []
    for shot in job.of("shot"):
        a, b = clear(job, shot)
        box = lit(scan.luma[a:b][:: max(1, (b - a) // 7)])
        if min(box[1] - box[0], box[3] - box[2]) >= BLOCK:  # not one line of text on an empty page
            flat, smooth, drawn = flatness(scan, a, b, box)
            signs.append((b - a, flat, smooth))
            if drawn and written(job, shot) > 0.01:
                shot.data["made"] = "page"
            elif not drawn and held(scan, a, b):
                shot.data["made"] = "still"
            if not drawn:
                shot.data |= area(scan, a, b) | grey(scan, a, b)
                views.append((shot.data, a, b))
        known = job.of("transition") + [e for e in job.of("change") if "light" in e.data]
        job.events += [e for e in light(scan, a, b) if not any(k.start < e.end and e.start < k.end for k in known)]
    turned(job, scan)
    if signs and all_drawn(*np.array(signs).T):
        for shot in job.of("shot"):
            shot.data["made"] = "graphics"
            if shot.data.get("camera") in ("sways", "drifts"):  # no hand holds a camera there
                del shot.data["camera"]
                shot.data.pop("sway", None)
            for face in shot.data.get("people") or []:
                face["person"] = 0  # drawn faces are too alike to say which are the same
        for move in job.of("camera"):
            if move.data.get("made_by") == "camera":
                del move.data["made_by"]
                move.data.pop("evidence", None)
    areas = [d["area"] for d, _, _ in views if "area" in d]
    for d, a, b in views if areas else ():
        if "area" not in d:  # its edge against the bars is too dark to be seen
            d |= area(scan, a, b, areas)
    # One brown wall is no old film: a tint has to lie over different views, and over every one.
    if not all("grey" in d for d, _, _ in views) or len({d.get("setup") for d, _, _ in views}) < 2:
        for d, _, _ in views:
            if d.get("grey") == "tinted":
                del d["grey"]


def turned(job: Job, scan: Scan) -> None:
    """A change of the whole picture from light to dark or back, such as a page in its dark dress or a lamp that goes out, is told as that."""
    whole = [0, 0, scan.media.width, scan.media.height]
    for e in job.of("change"):
        if e.data.get("box") == whole and not e.data.keys() & {"light", "times"}:
            a, b = np.searchsorted(scan.ms, (e.start - 0.01, e.end + 0.01))
            before, after = (float(np.mean(f)) / 2.55 if len(f) else 50 for f in (scan.luma[max(0, a - 3) : a], scan.luma[b + 1 : b + 4]))
            if min(before, after) < 30 and max(before, after) > 55:
                e.data["turns"] = "light to dark" if before > after else "dark to light"


def clear(job: Job, shot: Event) -> tuple[int, int]:
    """First frame and frame after the last of a shot, without the joins at its ends."""
    start = max([shot.start, *(j.end for j in job.of("transition") if j.start <= shot.start < j.end)])
    end = min([shot.end, *(j.start for j in job.of("transition") if j.start < shot.end <= j.end)])
    a, b = np.searchsorted(job.scan.ms, (start - 0.01, end - 0.01))
    if b - a < 1:
        a, b = np.searchsorted(job.scan.ms, (shot.start - 0.01, shot.end - 0.01))
    return int(a), max(int(b), int(a) + 1)


def flatness(scan: Scan, a: int, b: int, box: tuple[int, int, int, int]) -> tuple[float, float, bool]:
    """How few greys fill a shot, less how much of it changes from frame to frame; how much is smooth; and whether that makes it a page, a title or flat animation.

    What light made has many greys and is never quite the same twice.
    """
    inside = slice(*box[:2]), slice(*box[2:])
    counts = [np.bincount(f[inside].ravel(), minlength=256) for f in scan.luma[a:b][:: max(1, (b - a) // 7)]]
    few = float(np.median([np.sort(c)[-4:].sum() / c.sum() for c in counts]))
    at = np.unique(np.linspace(a + 1, b - 1, 100).astype(int)) if b - a > 1 else np.zeros(0, int)
    changed = (scan.luma[at][:, *inside] != scan.luma[at - 1][:, *inside]).mean((1, 2))
    life = float(np.median(changed[changed > 0.0005])) if (changed > 0.0005).any() else 0.0
    smooth = plain(scan, a, b, box)
    if (few - life > 0.25 or smooth > 0.5) and (lit_greys := lamplit(scan, a, b, box)) < 0.2:
        return lit_greys - life, 0.0, False
    return few - life, smooth, few - life > 0.25 or smooth > 0.5 > life


def lamplit(scan: Scan, a: int, b: int, box: tuple[int, int, int, int]) -> float:
    """How few greys fill what is not black in a mostly black picture, as in a hall with one lamp. 1 when it is not dark, or nothing is lit."""
    if scan.small is None:
        return 1.0
    top, bottom, left, right = (round(v * scan.small.shape[2] / scan.luma.shape[2]) for v in box)
    frames = scan.small[a:b][:: max(1, (b - a) // 5), top:bottom, left:right]
    counts = np.array([np.bincount(f.ravel(), minlength=256) for f in frames])[:, DARK:]
    lit = counts.sum(1) / frames[0].size
    return float(np.median(np.sort(counts, 1)[:, -4:].sum(1) / np.maximum(counts.sum(1), 1))) if 0.08 < np.median(lit) < 0.5 else 1.0


def all_drawn(frames: np.ndarray, flat: np.ndarray, smooth: np.ndarray) -> bool:
    """Is the whole film drawn or rendered? Told from all its shots together, since one alone can look like either, and not when a fifth of it looks filmed."""
    middle = lambda values: values[order][np.searchsorted(np.cumsum(frames[order]), frames.sum() / 2)] if len(order := np.argsort(values)) else 0
    filmed = frames[(smooth < 0.2) & (flat < -0.1)].sum() / frames.sum()
    return bool(filmed < 0.2 and (middle(flat) > 0.25 or middle(smooth) > 0.33 and middle(flat) > -0.1))


def written(job: Job, shot: Event) -> float:
    """Share of the frame that text laid over a shot takes up."""
    boxes = [e.data["box"] for e in job.of("text") if "box" in e.data and e.data.get("role") != "scene" and min(e.end, shot.end) - max(e.start, shot.start) > (shot.end - shot.start) / 3]
    return sum(w * h for *_, w, h in boxes) / (job.media.width * job.media.height)


def plain(scan: Scan, a: int, b: int, box: tuple[int, int, int, int]) -> float:
    """Share of the picture without any grain or detail, as in a drawn gradient. The smallest copies cannot show it."""
    if scan.small is None:
        return 0.0
    frames = scan.small[a:b][:: max(1, (b - a) // 3)]
    top, bottom, left, right = (round(v * frames.shape[2] / scan.luma.shape[2]) for v in box)
    return float((tiles(frames[:, top:bottom, left:right]).std(2) < 0.7).mean())


def area(scan: Scan, a: int, b: int, known: list[list[int]] = ()) -> dict:
    """The box the picture fills, when plain bars stand on two sides of it, or the `known` box it does not leave."""
    small = scan.luma if scan.small is None else scan.small
    frames = small[a:b][:: max(1, (b - a) // 12)]
    high, wide = frames.shape[1:]
    top, bottom, left, right = lit(frames)
    size, near = scan.media.width / wide, BAR * scan.media.height
    box = [round(v * size) for v in (left, top, right - left, bottom - top)]
    bars = min(top, high - bottom) >= BAR * high or min(left, wide - right) >= BAR * wide
    if bars and min(edge(frames, top), edge(frames, bottom), edge(frames.swapaxes(1, 2), left), edge(frames.swapaxes(1, 2), right)) >= 0.3:
        return {"area": box}
    x, y, w, h = box
    inside = lambda k: x > k[0] - near and y > k[1] - near and x + w < k[0] + k[2] + near and y + h < k[1] + k[3] + near
    return next(({"area": k} for k in known if inside(k)), {})


def edge(frames: np.ndarray, at: int) -> float:
    """Share of a line across the frames where picture and bar meet sharply. The rim of the frame is as sharp as can be."""
    if at in (0, frames.shape[1]):
        return 1.0
    return float((np.abs(frames[:, at].astype(int) - frames[:, at - 1]) > 6).any(0).mean())


def grey(scan: Scan, a: int, b: int) -> dict:
    """Is the picture black and white, perhaps with one tint over all of it, as old film has?"""
    tint = scan.chroma[a:b][:: max(1, (b - a) // 4)].astype(np.float32) - 128
    if np.percentile(np.abs(tint), 99) < PLAIN:
        return {"grey": "plain"}
    rows, cols = tint.shape[1:3]
    luma = scan.luma[a:b][:: max(1, (b - a) // 4), : rows * 2, : cols * 2].reshape(-1, rows, 2, cols, 2).mean((2, 4)).ravel() / 255
    fit = np.stack([np.ones_like(luma), luma, luma**2], 1)
    flat = tint.reshape(-1, 2)
    off = flat - fit @ np.linalg.lstsq(fit, flat, rcond=None)[0]
    return {"grey": "tinted"} if np.percentile(np.abs(off), 99) < PLAIN else {}


def held(scan: Scan, a: int, b: int) -> bool:
    """One picture, held or moved: all of it goes exactly where the camera takes it, whenever one looks."""
    if scan.ms[b - 1] - scan.ms[a] < LEAST:
        return False
    middle, looks = (a + b) // 2, 0
    for i in np.unique(np.linspace(a, b - 1, 7).astype(int)):
        one, two, seen = carried(scan, min(i, middle), max(i, middle))
        alike = block_likeness(one[None], two[None])[0][seen]
        alike = alike[~np.isnan(alike)]
        if len(alike) >= 4:
            if np.percentile(alike, 5) <= 0.9:
                return False
            looks += i != middle
    return looks > 2


def carried(scan: Scan, a: int, b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frame a moved to where the camera is in frame b, frame b, and which blocks both show."""
    small = scan.luma.shape[2] / scan.media.width
    step = chain(scan.step[a + 1 : b + 1]) * (small, small, 1, 1)
    seen = tiles(warp(np.full_like(scan.luma[a], 255), step, cv2.BORDER_CONSTANT)[None])[0].min(1) > 250
    return warp(scan.luma[a], step), scan.luma[b], seen


def blocks(luma: np.ndarray) -> np.ndarray:
    """Average brightness of every small square of every frame."""
    n, rows, cols = len(luma), luma.shape[1] // SQUARE, luma.shape[2] // SQUARE
    return luma[:, : rows * SQUARE, : cols * SQUARE].reshape(n, rows, SQUARE, cols, SQUARE).mean((2, 4), dtype=np.float32).reshape(n, -1)


def light(scan: Scan, a: int, b: int) -> list[Event]:
    """Light that slowly rises, sinks or comes and goes on the whole picture, not something bright that moves through it."""
    every = max(1, round(200 / scan.media.frame_ms))
    level = blocks(scan.luma[a:b:every]) / 2.55
    if len(level) < 5:
        return []
    mean = level.mean(1)
    mean = np.median([np.r_[mean[0], mean[:-1]], mean, np.r_[mean[1:], mean[-1]]], 0)  # without single flashes
    turns, up = [0], 0
    for i in range(1, len(mean)):  # turning points, small ripples aside
        last = turns[-1]
        if up * (mean[i] - mean[last]) > 0:
            turns[-1] = i
        elif abs(mean[i] - mean[last]) > max(5, 0.15 * max(mean[i], mean[last])):
            up = np.sign(mean[i] - mean[last])
            turns.append(i)
    found = []
    for i, j in zip(turns, turns[1:]):
        change = level[j] - level[i]
        if abs(mean[j] - mean[i]) < CLEAR or (change * (mean[j] - mean[i]) > 0).mean() < 0.8:
            continue
        done = np.abs(mean[i : j + 1] - mean[i]) / abs(mean[j] - mean[i])
        start = a + (i + np.flatnonzero(done < 0.05)[-1]) * every
        end = a + (i + np.flatnonzero(done > 0.95)[0]) * every
        if scan.ms[end] - scan.ms[start] < SLOW:
            continue
        way = np.abs(chain(scan.step[start + 1 : end + 1])) / (scan.media.width, scan.media.height, 1, 1)
        if way[:3].max() > 0.25:
            continue  # the camera has gone to another place, with a light of its own
        one, two, seen = carried(scan, start, end)
        one, two = (t - t.mean(1, keepdims=True) for t in (tiles(f[None])[0][seen] for f in (one, two)))
        alike = (one * two).sum(1) / np.sqrt((one**2).sum(1) * (two**2).sum(1) + 1)
        if len(alike) and np.median(alike) > 0.5:  # the same things in another light
            data = {"box": [0, 0, scan.media.width, scan.media.height], "light": round(float(mean[j] / max(mean[i], 1)), 2)}
            found.append(Event("picture", "change", float(scan.ms[start]), float(scan.ms[end]), 0.8, 200, "finish", data))
    return found


def ending(job: Job, level: np.ndarray) -> Event:
    """How the video stops: how long the last picture stands, whether it leads into the first, what is cut off."""
    end, over, data = job.media.duration_ms, job.media.picture_ms, {}
    back = level[::-1]
    apart = (np.maximum.accumulate(back) - np.minimum.accumulate(back)).max(1)
    held = int((apart < SAME).sum())
    start = float(job.scan.ms[len(level) - held])
    if any(e.end > start for e in job.of("camera", "move")):
        start = max(e.end for e in job.of("camera", "move"))
    if over - start >= HELD:
        data["still_for"] = round(over - start)
    if end > over:
        data["sound_after"] = round(end - over)
    if loops(level, job.scan.luma):
        data["loops"] = True
    sung = [w.start for w in job.of("word") if w.data.get("sung")]
    said = [e for e in job.of("speech") if not any(e.start - 1 <= ms < e.end for ms in sung)]  # a song has no stops
    whole = [ends(e.data["text"]) for e in said]
    if said and end - said[-1].end < 700 and any(whole) and not whole[-1]:  # some recognisers never write a stop
        data["cut_off"] = "speech"
    return Event("picture", "ending", start, end, 0.9, job.media.frame_ms, "finish", data)


def loops(level: np.ndarray, luma: np.ndarray) -> bool:
    """The picture goes away from the first frame and comes back: the step from the last to the first is no larger than those beside it."""
    if len(level) < 10 or min(luma[0].std(), luma[-1].std()) < 3:
        return False
    far = lambda one, two: np.abs(one - two).max(-1)  # where it differs most: one changed word is no loop
    near = np.concatenate([far(level[1:6], level[:5]), far(level[-5:], level[-6:-1])])
    least = max(1.5 * float(np.median(near)), 4)
    return bool(far(level[-1], level[0]) < least and far(level, level[0]).max() > max(1.5 * least, 20))
