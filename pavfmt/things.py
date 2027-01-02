"""What becomes of the things that move once the texts are known: which are told, how they come and go, and their colour."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .core import Event

if TYPE_CHECKING:
    from .core import Job
    from .scan import Scan

KINDS = ("move", "appear", "vanish", "change")
SLOW_MS = 1300
LIVING = 0.2  # share of a shot that is hardly ever at rest
LARGE = 0.005  # share of the picture that something laid over film must cover
REST_MS, SOON_MS = 150, 400  # so long it must stand without a stir, and so soon
LINES = 12  # so much writing stands on a screen, and on no film
STIRS, CLEAR = 0.7, 30  # grey levels: no filmed thing stands so still, and a viewer sees at once that this is there
SAME = 40  # how far from its main colour a pixel of the thing may be, summed over red, green and blue


def sift(job: Job) -> None:
    """Leave out what nobody would see as a thing of its own.

    Where the picture around it moves as well, only a text that was laid on it is sure to be one. On a drawn page the rest stays as a guess.
    What was filmed lives everywhere, and no measurement says whether a change is a thing: there only what was laid over the film is told.
    """
    lights = [e.data["light"] for e in job.of("cut") if "light" in e.data]  # told with the cut
    shots, moves, laid = job.of("shot"), job.of("camera"), {f"“{e.data['text']}”" for e in job.of("text") if e.data.get("role") != "scene"}
    leaving = [(j.start - 100, j.end) for j in job.of("transition") if j.data["type"] == "fade_out"]
    typed = [(e.start, e.start + e.data.get("enter_ms", 0), e.data["box"]) for e in job.of("text") if e.data.get("enter") == "type"]
    loose, kept, scratches = {id(e) for e in job.events if e.data.pop("loose", False)}, [], _scratches(job)
    screens = {id(s) for s in shots if screen(job, s)}
    for e in job.events:
        shot = next((s for s in shots if s.start <= e.start < s.end), None)
        filmed = e.kind in KINDS and e.by == "motion" and shot and shot.data.get("made") not in ("graphics", "page") and id(shot) not in screens and e.data.get("what") not in laid
        if filmed and not laid_over(job.scan, e, shot):
            shot.data.setdefault("stirs", []).append(round(e.start))  # no word of it, but a pause in which something happens is none to cut
            continue
        if id(e) in scratches:
            continue
        if e.kind == "change" and "what" not in e.data and any(a - 100 <= e.start <= b + 100 for a, b in lights):
            continue
        if e.kind in ("move", "vanish") and "what" not in e.data and any(a <= e.start <= b for a, b in leaving):
            continue  # the whole scene goes
        if e.kind in ("move", "appear") and "what" not in e.data and any(min(e.end, b) - max(e.start, a) > (e.end - e.start) / 2 and _holds(e.data.get("box_to") or e.data["box"], box) for a, b, box in typed):
            continue  # letters that are typed there
        if e.kind in KINDS and "times" not in e.data and "light" not in e.data:
            about = shot.data if shot else {}
            middle = (e.start + e.end) / 2
            lives = about.get("living", 0) > LIVING
            slow = e.end - e.start > SLOW_MS and (lives or any(c.start < middle < c.end for c in moves))  # drawn things arrive quickly: this is somebody, or the view, going by
            doubtful = id(e) in loose or slow
            if e.data.get("what") not in laid and not filmed:  # over film it is proven by now
                if doubtful and about.get("made") not in ("graphics", "page"):
                    continue
                if doubtful or lives:
                    e.conf = min(e.conf, 0.5)
        kept.append(e)
    stirred = [s for s in shots if "stirs" in s.data]
    for shot in stirred:
        shot.data["stirs"].sort()
        if shot.data.get("movement") == "still":
            shot.data["movement"] = "some"  # too little to change the measure, and yet somebody moved
    if stirred:
        what = "small movements in what was filmed (somebody comes, turns, puts something down): not told"
        kept.append(Event("picture", "gap", 0, job.media.duration_ms, by="motion", data={"what": what}))
    job.events[:] = kept


def screen(job: Job, shot: Event) -> bool:
    """Whether a screen was recorded, even where a photo or a film on it hides that it is drawn: a mouse pointer goes over it, or it is full of writing."""
    if any(shot.start <= e.start < shot.end for e in job.of("pointer", "click")):
        return True
    stands = lambda e: min(e.end, shot.end) - max(e.start, shot.start) > (shot.end - shot.start) / 3
    return sum(e.data.get("role") in ("ui", "label", "title") and stands(e) for e in job.of("text")) >= LINES


def laid_over(scan: Scan, e: Event, shot: Event) -> bool:
    """Whether a thing was laid over a film in the edit: it is large and clear, and for a moment beside its move not a pixel of it stirs."""
    frames = scan.luma if scan.small is None else scan.small
    x, y, w, h = e.data.get("box_to") or e.data["box"]
    if w * h < LARGE * scan.media.width * scan.media.height:
        return False
    first, last, came, went = np.searchsorted(scan.ms, (shot.start - 0.01, shot.end - 0.01, e.start - 0.01, e.end + 0.01))
    rest, soon = (max(3, round(ms / scan.media.frame_ms)) for ms in (REST_MS, SOON_MS))
    there, gone = (slice(max(first, came - soon), came), went) if e.kind == "vanish" else (slice(went, min(went + soon, last)), came - 1)
    if there.stop - there.start < rest or not first <= gone < last:
        return False
    size = frames.shape[2] / scan.media.width
    place = slice(max(0, round(y * size)), round((y + h) * size)), slice(max(0, round(x * size)), round((x + w) * size))
    shown = frames[there][:, *place].astype(np.int16)
    if not shown.size:
        return False
    stirs = np.abs(np.diff(shown, axis=0)).mean((1, 2))
    calm = np.lib.stride_tricks.sliding_window_view(stirs, rest - 1).max(1).min()
    beside = shown[-1 if e.kind == "vanish" else 0]
    return bool(calm <= STIRS and np.percentile(np.abs(beside - frames[gone][place]), 75) >= CLEAR)


def _scratches(job: Job) -> set[int]:
    """What flashes up from top to bottom of the picture in three or more places of one shot, mostly narrow: the lines of a worn film."""
    found = set()
    for s in job.of("shot"):
        tall = [e for e in job.of("appear", "vanish", "change") if s.start <= e.start < s.end and "what" not in e.data and e.data.get("box", [0] * 4)[3] >= 0.98 * job.media.height]
        lefts = sorted(e.data["box"][0] for e in tall)
        places = 1 + sum(b - a > 8 for a, b in pairwise(lefts))
        if places > 2 and np.median([e.data["box"][2] for e in tall]) < job.media.width / 10:
            found |= {id(e) for e in tall}
    return found


def _holds(box: list[float], inside: list[float]) -> bool:
    (x, y, w, h), (a, b, c, d) = box, inside
    return x - 8 <= a + c / 2 <= x + w + 8 and y - 8 <= b + d / 2 <= y + h + 8 and c <= 1.1 * w and d <= 1.1 * h


def soften(job: Job) -> None:
    """Tell what sharpens out of a blur, or goes into one, from what only fades: its coarse shape is there long before its detail."""
    if job.scan.small is None:
        return
    edges, joins = np.array([0, *(s.end for s in job.of("shot"))]), [j for j in job.of("transition") if j.data["type"] != "fade_out"]
    found = []
    for e in job.of("text", "appear", "vanish"):
        for name, way in (("enter", 1), ("exit", -1), ("style", -1 if e.kind == "vanish" else 1)):
            at = e.start if way > 0 else e.end
            if e.data.get(name) not in ("fade", "pop", "cut") or "box" not in e.data or any(j.start - 50 <= at <= j.end + 50 for j in joins):
                continue
            side = "right" if way > 0 else "left"
            last = int(np.searchsorted(edges, at, side).clip(1, len(edges) - 1))
            if took := _sharpens(job.scan, e.data["box"], at, way, (edges[last - 1], edges[last])):
                found.append((e, name, at, took))
    for e, name, at, took in found:
        if e.data[name] == "cut" and sum(name == other and abs(at - when) < 150 for _, other, when, _ in found) < 3:
            continue  # somebody who moves behind a line of text looks the same, but not behind many lines at once
        e.data[name] = "blur"
        if name != "style":
            e.data[f"{name}_ms"] = round(took)
    for j in job.of("transition"):
        if j.data["type"] == "fade_out" and sum(name == "exit" and j.start <= at <= j.end + 100 for _, name, at, _ in found) > 1:
            j.data["blur"] = True  # what stood there shows how the scene goes


def _sharpens(scan: Scan, box: list[float], at: float, way: int, shot: tuple[float, float]) -> float | None:
    """How long the thing in `box` takes to get sharp around the moment `at`, or to lose it when `way` is -1. None when it does not come out of a blur."""
    reach = (400, 900) if way > 0 else (900, 400)
    _, ms, luma, ratio = scan.window(max(at - reach[0], shot[0]), min(at + reach[1], shot[1]))
    x, y, w, h = (round(v / ratio) for v in box)
    part = luma[::way, max(0, y - 3) : max(0, y + h + 3), max(0, x - 3) : max(0, x + w + 3)].astype(np.float32)
    if len(part) < 8 or min(part.shape[1:]) < 8:
        return None
    gap = part - part[0]
    coarse = np.stack([cv2.GaussianBlur(frame, (0, 0), 2.5) for frame in gap])
    here, sharp = (np.sqrt((v**2).mean((1, 2))) for v in (coarse, gap - coarse))
    before = part[0] - cv2.GaussianBlur(part[0], (0, 0), 2.5)
    if here[-1] < 3 or sharp[-1] < 3 or np.sqrt((before**2).mean()) > 0.35 * sharp[-1]:
        return None  # hardly to be seen, or something else stood there before
    here, sharp = here / here[-1], sharp / sharp[-1]
    under_way = np.flatnonzero((here > 0.25) & (here < 0.9))
    if len(under_way) < 3 or np.median(sharp[under_way] / here[under_way]) > 0.5 or np.ptp(under_way) > len(under_way) + 1:
        return None
    took = float(abs(ms[::way][np.argmax(sharp > 0.9)] - ms[::way][np.argmax(here > 0.1)]))
    return took if took >= 150 else None


def tint(events: list[Event], scan: Scan, size: tuple[int, int]) -> None:
    """Give each thing that is mostly of one colour that colour."""
    known: dict[tuple, str] = {}  # a thing that shrank away has left the place where it is told to vanish
    for e in events:
        if e.kind in ("cut", "transition"):
            known.clear()  # another picture: nothing stands where it stood
        if e.kind not in KINDS:
            continue
        d = e.data
        if e.kind == "vanish" and tuple(d["box"]) in known:
            d["colour"] = known[tuple(d["box"])]
            continue
        places = [(d[key], ms) for key, ms in (("box_to", e.end), ("box_from", e.start), ("box", e.start - 1 if e.kind == "vanish" else e.end)) if key in d]
        seen = [(*found, box) for box, ms in places if (found := look(scan, box, ms, size))]
        if not seen:
            continue
        # one that fades in is not there yet where it starts, one that fades out no longer where it stops
        clear = max(contrast for _, contrast, _ in seen)
        pixels, _, _ = max((s for s in seen if s[1] >= 0.6 * clear), key=lambda s: len(s[0]))
        main = np.median(pixels, 0)
        if (np.abs(pixels - main).sum(1) < SAME).mean() >= 0.5:
            d["colour"] = "#%02x%02x%02x" % tuple(main.astype(int).tolist())
            known |= {tuple(box): d["colour"] for box, _ in places}


def look(scan: Scan, box: list[float], ms: float, size: tuple[int, int]) -> tuple[np.ndarray, float] | None:
    """The pixels in the middle of a box on the frame shown at `ms`, and how much they stand out from what is around it."""
    i = max(0, int(np.searchsorted(scan.ms, ms + 0.5, side="right")) - 1)
    tall, wide = scan.chroma.shape[1:3]
    x, y, w, h = box

    def span(low: float, high: float) -> tuple[slice, slice]:
        across = [np.clip((x + w * part) / size[0], 0, 1) * wide for part in (low, high)]
        down = [np.clip((y + h * part) / size[1], 0, 1) * tall for part in (low, high)]
        return slice(int(down[0]), int(np.ceil(down[1]))), slice(int(across[0]), int(np.ceil(across[1])))

    luma = cv2.resize(scan.luma[i], (wide, tall), interpolation=cv2.INTER_AREA)
    frame = cv2.cvtColor(np.dstack([luma, scan.chroma[i]]), cv2.COLOR_YUV2RGB).astype(float)
    pixels = frame[span(0.25, 0.75)].reshape(-1, 3)
    if not len(pixels):
        return None
    around = np.zeros((tall, wide), bool)
    around[span(-0.25, 1.25)] = True
    around[span(0, 1)] = False
    page = np.median(frame[around], 0) if around.any() else np.zeros(3)
    return pixels, float(np.abs(np.median(pixels, 0) - page).sum())
