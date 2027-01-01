"""The words in some frames, for a quick look: what they say, and in which frames they were read.

When each of them comes and goes is left to the full run.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import numpy as np

from . import text
from .core import Event, Job
from .text import PARTS, Reader, ahead  # noqa: F401  (`ahead` loads the reader while the pictures are being read)

BRIEF = 250  # ms: nobody reads what stands for less
ONCE = 0.9  # how sure a text that was read in one frame alone must be, to be told without a `?`
LOOKS = 24  # frames that are read: in a video of up to a minute, and for every minute of a longer one


def run(job: Job) -> None:
    text.run(job, read)


def read(job: Job, reader: Reader) -> list[Event]:
    media = job.media
    edges, most = np.linspace(0, len(media.times), PARTS + 1).astype(int).tolist(), round(LOOKS * max(1, media.duration_ms / 60_000))

    def part(first: int, last: int) -> dict[int, list[text.Line]]:
        frames = [first + i for i in stillest(text.stroke_changes(job, first, last), media.times[first:last], most // PARTS)]
        return text.look(job, reader.again(), frames, np.ones((last - first, 1, 1), bool), first)  # each look takes in the whole picture

    with ThreadPoolExecutor(1 if job.alone else PARTS) as pool:
        lines = {frame: found for seen in pool.map(part, edges, edges[1:]) for frame, found in seen.items()}
    frames = sorted(lines)
    tracks = text.link(job, lines, frames)
    for track in tracks:
        track.first, track.last = track.lines[0].frame, track.lines[-1].frame + 1
    short = min(media.width, media.height)
    events = text.group(job, text.fair_copy(reader, text.thin_out(tracks, short, media.frame_ms), short))
    for e in events:
        e.end = float(media.times[np.searchsorted(media.times, e.end - 0.01) - 1])  # the last frame it was read in
        del e.data["enter"], e.data["exit"]
        if e.end == e.start and e.conf < ONCE:
            e.conf = min(e.conf, 0.5)
    if not events:
        job.absent.append(f"No text could be read in the {len(frames)} frames looked at.")
    return events


def stillest(places: np.ndarray, times: np.ndarray, most: int) -> list[int]:
    """The frames a viewer can read: in each of `most` equal spans of time the middle of what stands longest without a change of strokes.
    Where that leaves room, the middle of what else stands for a while."""
    if not len(times):
        return []
    edges = [0, *np.flatnonzero(places.sum((1, 2))[1:] >= 2) + 1, len(times)]
    spans = np.linspace(times[0], times[-1] + 1, most + 1)
    longest: dict[int, tuple[float, int]] = {}
    rests = []
    for a, b in pairwise(edges):
        rest = float(times[b - 1] - times[a]), int(a + b) // 2
        rests += [rest] if rest[0] >= BRIEF else []
        for span in range(np.searchsorted(spans, times[a], "right") - 1, np.searchsorted(spans, times[b - 1], "right")):
            longest[span] = max(longest.get(span, rest), rest)
    found = {frame for _, frame in longest.values()}
    more = [frame for _, frame in sorted(rests, reverse=True) if frame not in found]
    return sorted([*found, *more[: max(0, most - len(found))]])


def captions(job: Job) -> None:
    """Calls a text a caption when it says what is being said."""
    words = job.of("word")
    for e in job.of("text"):
        if text.says(e, words):
            e.data["role"] = "caption"
