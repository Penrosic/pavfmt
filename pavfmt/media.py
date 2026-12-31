"""Reading a video file: real frame times, true colours, upright pictures, sound on the picture's clock."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import av
import numpy as np
from av.video.reformatter import Colorspace, Interpolation


class Frame(NamedTuple):
    index: int
    ms: float
    image: np.ndarray


class Media:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.warnings: list[str] = []
        with av.open(str(self.path)) as box:
            if not box.streams.video:
                raise ValueError(f"{self.path.name} has no picture track")
            stream = box.streams.video[0]
            self.origin = 0.0
            self.times = self._frame_times(box, stream)
            self.has_audio = bool(box.streams.audio)
        self.origin = self.times[0]
        self.times = self.times - self.origin
        gaps = np.diff(self.times)
        self.frame_ms = float(np.median(gaps)) if len(gaps) else 1000 / 30
        self.fps = 1000 / self.frame_ms
        self.duration_ms = float(self.times[-1] + self.frame_ms)
        first = next(self.frames())
        self.height, self.width = first.image.shape[:2]
        if len(gaps) and np.ptp(gaps) > 0.5 * self.frame_ms:
            self.warnings.append(
                f"Variable frame rate: gaps run from {gaps.min():.0f} to {gaps.max():.0f} ms. Times are the file's own."
            )

    @staticmethod
    def _frame_times(box, stream) -> np.ndarray:
        """Presentation time of every frame in ms, read from packets without decoding."""
        scale = float(stream.time_base) * 1000
        times = sorted(p.pts * scale for p in box.demux(stream) if p.pts is not None and not p.is_discard)
        if not times:
            raise ValueError("no timed picture frames")
        return np.array(times)

    def frames(
        self,
        start: float = 0,
        end: float = float("inf"),
        width: int | None = None,
        fmt: str = "rgb24",
        pick: set[int] | None = None,
    ) -> Iterator[Frame]:
        """Every shown frame in [start, end) ms, upright, or only the indexes in `pick`.

        `width` scales by area averaging and keeps the shape.
        """
        with av.open(str(self.path)) as box:
            stream = box.streams.video[0]
            stream.thread_type = "AUTO"
            tick = float(stream.time_base) * 1000
            if start > 0:
                box.seek(int((start + self.origin) / tick), stream=stream, backward=True)
            for frame in box.decode(stream):
                if frame.pts is None:
                    continue
                ms = frame.pts * tick - self.origin
                if ms < start - 0.01:
                    continue
                if ms >= end - 0.01:
                    return
                index = int(np.searchsorted(self.times, ms - 0.01))
                if pick is None or index in pick:
                    yield Frame(index, ms, self._pixels(frame, width, fmt))

    @staticmethod
    def _pixels(frame, width: int | None, fmt: str) -> np.ndarray:
        turned = frame.rotation % 180 != 0
        w, h = frame.width, frame.height
        if width:
            shown = h if turned else w
            ratio = min(1, width / shown)
            w, h = round(w * ratio / 2) * 2, round(h * ratio / 2) * 2
        space = Colorspace.ITU709 if frame.colorspace == 2 and frame.height >= 720 else None
        image = frame.reformat(w, h, fmt, src_colorspace=space, interpolation=Interpolation.AREA).to_ndarray()
        return np.ascontiguousarray(np.rot90(image, frame.rotation // 90)) if frame.rotation else image

    def audio(self, rate: int, channels: int) -> np.ndarray:
        """The whole soundtrack as float32 (n, channels), trimmed or padded so sample 0 is the first shown frame."""
        total = round(self.duration_ms * rate / 1000)
        out = np.zeros((total, channels), np.float32)
        if not self.has_audio:
            return out
        with av.open(str(self.path)) as box:
            stream = box.streams.audio[0]
            layout = "stereo" if channels == 2 else "mono"
            resampler = av.AudioResampler(format="flt", layout=layout, rate=rate)
            at = None
            for frame in (*box.decode(stream), None):
                if frame is not None and at is None:
                    at = round((float(frame.pts * frame.time_base) * 1000 - self.origin) * rate / 1000)
                for part in resampler.resample(frame):
                    block = part.to_ndarray().reshape(-1, channels)
                    low, high = max(at, 0), min(at + len(block), total)
                    if high > low:
                        out[low:high] = block[low - at : high - at]
                    at += len(block)
        return out
