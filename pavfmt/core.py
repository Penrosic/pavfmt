"""The contract every analyser shares: events on one clock."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import cached_property
from hashlib import sha256
from pathlib import Path

import numpy as np

from .media import Media
from .scan import Scan

TRACKS = ("picture", "text", "voice", "music", "sound")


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

    def __init__(self, video: Path | Media, out: Path, track: int = 1):
        self.media = video if isinstance(video, Media) else Media(video)
        self.out = out
        self.track = track
        self.events: list[Event] = []
        self.absent: list[str] = []
        self.warnings: list[str] = [] if isinstance(video, Media) else list(self.media.warnings)

    def of(self, *kinds: str) -> list[Event]:
        return sorted((e for e in self.events if e.kind in kinds), key=lambda e: e.start)

    @cached_property
    def scan(self) -> Scan:
        """Small copies and camera steps of every frame, from one decode."""
        return Scan(self.media)

    @cached_property
    def audio(self) -> np.ndarray:
        """Stereo float32 at 48 kHz, shape (n, 2). Sample 0 plays with the first shown frame."""
        stereo = self.media.audio(48000, 2, track=self.track)
        if len(self.media.audio_tracks) > 1:
            self.digest = sha256(stereo).digest()
        return self.media.aligned(stereo, 48000, self.track)

    @cached_property
    def mono16(self) -> np.ndarray:
        """Mono float32 at 16 kHz on the same clock, for speech models."""
        import av

        convert = av.AudioResampler(format="flt", layout="mono", rate=16000)
        parts = []
        for start in range(0, len(self.audio), 480000):
            mono = self.audio[start : start + 480000].mean(1)
            frame = av.AudioFrame.from_ndarray(mono[None], "flt", "mono")
            frame.sample_rate = 48000
            parts.extend(convert.resample(frame))
        parts.extend(convert.resample(None))
        return np.concatenate([p.to_ndarray()[0] for p in parts]) if parts else np.zeros(0, np.float32)
