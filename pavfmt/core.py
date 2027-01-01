"""The contract every analyser shares: events on one clock."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from .media import Media
from .scan import Scan


@dataclass
class Event:
    """One thing that was seen or heard. Times are ms from the first shown frame."""

    track: str
    kind: str
    start: float
    end: float
    conf: float = 1.0
    err: float = 0.0
    by: str = ""
    data: dict = field(default_factory=dict)
    id: str = ""

    def to_json(self) -> dict:
        row = asdict(self)
        row["start"], row["end"], row["err"] = round(self.start, 1), round(self.end, 1), round(self.err, 1)
        row["conf"] = round(self.conf, 2)
        return row


class Job:
    """One video being analysed. Analysers read it, append to `events`, and say what they looked for and did not find."""

    def __init__(self, video: Path, out: Path, track: int | None = None, part: tuple[float, float] | None = None):
        self.media = Media(video, track)
        if part:
            from .part import Part

            self.media = Part(self.media, *part)
        self.out = out
        self.events: list[Event] = []
        self.absent: list[str] = []
        self.warnings: list[str] = list(self.media.warnings)
        self.words: list[dict] = []  # what came of the words the user gave: file, lines
        self.made: dict[Callable, Any] = {}
        self.locks: dict[Callable, Lock] = {}
        self.alone = False  # one thing at a time, because memory is short

    def of(self, *kinds: str) -> list[Event]:
        return sorted((e for e in self.events if e.kind in kinds), key=lambda e: e.start)

    def once(self, work: Callable[[Job], Any]) -> Any:
        """What `work` makes of this job. Whoever asks first works it out, others wait for it, and copies of the job share it."""
        with self.locks.setdefault(work, Lock()):
            if work not in self.made:
                self.made[work] = work(self)
            return self.made[work]

    @property
    def scan(self) -> Scan:
        """Small copies and camera steps of every frame, from one decode."""
        return self.once(_scan)

    @property
    def audio(self) -> np.ndarray:
        """Stereo float32 at 48 kHz, shape (n, 2). Sample 0 plays with the first shown frame."""
        return self.once(_audio)

    @property
    def mono16(self) -> np.ndarray:
        """Mono float32 at 16 kHz on the same clock, for speech models."""
        return self.once(_mono16)


def _scan(job: Job) -> Scan:
    return Scan(job.media)


def _audio(job: Job) -> np.ndarray:
    return job.media.audio(48000, 2)


def _mono16(job: Job) -> np.ndarray:
    return job.media.audio(16000, 1)[:, 0]
