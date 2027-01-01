"""A colour for every moving thing, so that words can tell one from another."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .core import Event, Job
    from .scan import Scan

KINDS = ("move", "appear", "vanish", "change")
SLOW_MS = 1300
LIVING = 0.2  # share of a shot that is hardly ever at rest
SAME = 40  # how far from its main colour a pixel of the thing may be, summed over red, green and blue


def sift(job: Job) -> None:
    """Leave out what nobody would see as a thing of its own.

    Where the picture around it moves as well, only a text that was laid on it is sure to be one. On a drawn page the rest stays as a guess.
    """
    lights = [e.data["light"] for e in job.of("cut") if "light" in e.data]  # told with the cut
    shots, moves, laid = job.of("shot"), job.of("camera"), {f"“{e.data['text']}”" for e in job.of("text") if e.data.get("role") != "scene"}
    loose, kept = {id(e) for e in job.events if e.data.pop("loose", False)}, []
    for e in job.events:
        if e.kind == "change" and "what" not in e.data and any(a - 100 <= e.start <= b + 100 for a, b in lights):
            continue
        if e.kind in KINDS and "times" not in e.data and "light" not in e.data:
            shot = next((s.data for s in shots if s.start <= e.start < s.end), {})
            middle = (e.start + e.end) / 2
            lives = shot.get("living", 0) > LIVING
            slow = e.end - e.start > SLOW_MS and (lives or any(c.start < middle < c.end for c in moves))  # drawn things arrive quickly: this is somebody, or the view, going by
            doubtful = id(e) in loose or slow
            if e.data.get("what") not in laid:
                if doubtful and shot.get("made") not in ("graphics", "page"):
                    continue
                if doubtful or lives:
                    e.conf = min(e.conf, 0.5)
        kept.append(e)
    job.events[:] = kept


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
