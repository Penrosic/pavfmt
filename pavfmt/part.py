"""Only a part of a video, measured with a little of what lies around it, so that what happens at its edges is judged as in the whole.

Analysers expect a clock that starts at 0 and get one. Once they are done, `settle` tells everything in the times of the whole video.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .core import Event, Job
from .media import Frame, Media
from .times import within

AROUND = 5000  # ms before and after the part
FRAME = 1000  # ms. A picture that stays longer stands still
TIMES = {"at", "best", "end", "jumps", "largest", "left", "loudest", "onset", "peak", "seen", "start", "stirs", "strokes", "swaps"}  # what an event's data names a moment by


class Part:
    """Stands in for the `whole` Media, and has only the frames and the sound of the part and around it. `offset` is added to its times to get those of the whole video."""

    threads = Media.threads

    def __init__(self, whole: Media, start: float, end: float):
        self.whole, self.part = whole, within(start, end, whole.duration_ms)
        self.first = max(0, int(np.searchsorted(whole.times, start - AROUND + 0.01, "right")) - 1)
        last = max(self.first + 1, int(np.searchsorted(whole.times, end + AROUND - 0.01)))
        begin, over = whole.times[self.first], whole.times[last] if last < len(whole.times) else whole.duration_ms
        if start - AROUND - begin > FRAME:  # the picture stands, or there is none: the clock does not wait for the next one
            begin = start - AROUND
        if over - end - AROUND > FRAME:
            over = end + AROUND
        self.to_the_end = over == whole.duration_ms
        self.offset = float(begin)
        self.times = np.maximum(whole.times[self.first : last] - self.offset, 0)
        self.duration_ms, self.picture_ms = float(over) - self.offset, float(min(over, whole.picture_ms)) - self.offset
        self.keys = np.array([0.0, *(key for key in whole.keys - self.offset if 0 < key < self.duration_ms)])

    def __getattr__(self, name: str):
        return getattr(self.whole, name)

    def frames(self, start: float = 0, end: float = float("inf"), width: int | None = None, fmt: str = "rgb24", pick=None) -> Iterator[Frame]:
        self.whole.threads = self.threads
        if pick is not None:
            pick = {i + self.first: pick[i] for i in pick} if isinstance(pick, dict) else {i + self.first for i in pick}
        begin = start + self.offset if start > self.times[0] else self.whole.times[self.first]
        for f in self.whole.frames(begin, min(end, self.duration_ms) + self.offset, width, fmt, pick):
            yield Frame(f.index - self.first, float(self.times[f.index - self.first]), f.image)

    def audio(self, rate: int, channels: int, start: float = 0, end: float | None = None, mend: bool = True) -> np.ndarray:
        end = self.duration_ms if end is None else min(end, self.duration_ms)
        return self.whole.audio(rate, channels, max(start, self.times[0]) + self.offset, end + self.offset, mend)

    def keep(self, job: Job) -> None:
        """Leaves only what reaches into the part, with every word of a sentence that does."""
        from .sound import loudness

        a, b = (ms - self.offset for ms in self.part)
        for e in job.events:
            if row := e.data.get("strokes"):
                here = [ms for ms in row if a <= ms < b]
                by = here[0] - row[0] if here else 0
                e.start, e.end = e.start + by, (here or row)[-1] + e.end - row[-1]
                e.data |= {"strokes": here, "count": len(here)} | {k: e.data[k] + by for k in ("onset", "peak") if k in e.data}
                if len(here) == 1:
                    e.data = {k: v for k, v in e.data.items() if k not in ("strokes", "count", "every")}
        inside = lambda e: (a <= e.start < b or e.start < a < e.end or e.kind == "name") and e.data.get("strokes") != []  # a plate just before tells who is in it
        said = [(e.start - 1, e.end, e.data.get("speaker")) for e in job.events if e.kind == "speech" and inside(e)]
        in_sentence = lambda e: e.kind == "word" and any(low <= e.start < high and who == e.data.get("speaker") for low, high, who in said)
        job.events = [e for e in job.events if (inside(e) or in_sentence(e)) and (e.kind != "ending" or self.to_the_end)]
        for n, shot in enumerate(job.of("shot"), 1):
            shot.data["n"] = n
        for e in job.of("loudness"):
            e.start, e.end, e.data = a, b, loudness(job.audio[round(a * 48) : round(b * 48)])
            if "loudest" in e.data:
                e.data["loudest"] = [ms + a for ms in e.data["loudest"]]
        for e in job.of("ending"):
            if self.first:  # it is not known what the video begins with
                e.data.pop("loops", None)

    def settle(self, events: list[Event]) -> None:
        """Ends at the edges what runs over them, and goes over to the clock of the whole video, with `times` and so with those of the scan."""
        a, b = (ms - self.offset for ms in self.part)
        for e in events:
            if e.kind not in ("speech", "word", "name"):
                if e.kind in ("camera", "move", "change") and e.data.get("move") != "shake" and (e.start < a or e.end > b):  # these are of the whole move, not of the piece that lies in the part
                    e.data = {k: v for k, v in e.data.items() if k not in ("amount", "scale", "ease", "curve", "peak", "overshoot", "times", "every")}
                if e.start < a:
                    e.start, e.data = a, without(e.data, "enter", "enter_ms", label="intro") | {"from_before": True}
                if e.end > b:
                    e.end, e.data = b, without(e.data, "exit", "exit_ms", label="outro") | {"goes_on": True}
            e.start, e.end = e.start + self.offset, e.end + self.offset
            loud = {"peak": e.data["peak"]} if e.kind == "loudness" else {}  # a level, not a time
            e.data = later(e.data, self.offset) | loud
            if "frame" in e.data:
                e.data["frame"] += self.first
        for clock in (self.times, self.keys):
            clock += self.offset
        self.duration_ms, self.picture_ms, self.offset = self.duration_ms + self.offset, self.picture_ms + self.offset, 0.0


def without(data: dict, *keys: str, label: str) -> dict:
    return {k: v for k, v in data.items() if k not in keys and (k, v) != ("label", label)}


def later(value, by: float, name: str = ""):
    """The data of an event with every time in it moved."""
    if isinstance(value, dict):
        return {k: later(v, by, k) for k, v in value.items()}
    if name == "stays":
        return [[shown, start + by, end + by] for shown, start, end in value]
    if name == "path":
        return [[ms + by, x, y] for ms, x, y in value]
    if isinstance(value, list):
        return [later(v, by, "at" if name == "light" else name) for v in value]  # `light` is from when to when, or a ratio
    return value + by if name in TIMES else value
