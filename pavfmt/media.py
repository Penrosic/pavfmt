"""Reading a video file: real frame times, true colours, upright pictures, sound on the picture's clock."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import chain
from pathlib import Path
from typing import NamedTuple

import av
import numpy as np
from av.video.reformatter import ColorTrc, Colorspace, Interpolation

HDR = (ColorTrc.SMPTE2084, ColorTrc.ARIB_STD_B67)


class Frame(NamedTuple):
    index: int
    ms: float
    image: np.ndarray


class Media:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.warnings: list[str] = []
        try:
            box = av.open(str(self.path))
        except av.InvalidDataError:
            raise ValueError(f"{self.path.name} is not a video file, or it is damaged") from None
        with box:
            if not box.streams.video:
                raise ValueError(f"{self.path.name} has no picture track")
            stream = box.streams.video[0]
            self.stretch = float(stream.sample_aspect_ratio or 1)
            self.origin = 0.0
            self.times, self.keys, ends = self._frame_times(box, stream)
            self.has_audio = bool(box.streams.audio)
            stated = float(stream.average_rate or 0)
            self.audio_tracks = [
                {"number": n, "end": round(max(0.0, float(ends.get(t.index, 0) - self.times[0])), 3),
                 "channels": t.codec_context.channels, "rate": t.codec_context.sample_rate}
                for n, t in enumerate(box.streams.audio, 1)
            ]
            promised = float(stream.duration * stream.time_base) * 1000 if stream.duration else 0
        self.origin = self.times[0]
        self.times, self.keys = self.times - self.origin, self.keys - self.origin
        gaps = np.diff(self.times) if len(self.times) > 1 else np.array([1000 / 30])
        middle = float(np.median(gaps))
        steady = np.abs(gaps - middle) < 0.4 * middle
        self.frame_ms = float(gaps[steady].mean())  # some boxes round times to whole ms, so one gap alone is off
        self.fps = 1000 / self.frame_ms
        if abs(stated - self.fps) < 0.002 * self.fps:
            self.fps, self.frame_ms = stated, 1000 / stated
        self.duration_ms = float(self.times[-1] + self.frame_ms)
        if promised > 1.05 * self.duration_ms + 200:
            self.warnings.append(f"The file breaks off: it should last {promised / 1000:.1f} s, only {self.duration_ms / 1000:.1f} s can be read.")
        self.length = max([self.duration_ms, *(t["end"] for t in self.audio_tracks)])
        if (rest := self.length - self.duration_ms) >= 50:
            self.warnings.append(f"The sound goes on for {rest / 1000:.1f} s after the last picture.")
        first = next(self.frames())
        self.height, self.width = first.image.shape[:2]
        if (~steady).mean() > 0.02:
            self.warnings.append(
                f"Variable frame rate: gaps run from {gaps.min():.0f} to {gaps.max():.0f} ms. Times are the file's own."
            )

    @staticmethod
    def _frame_times(box, stream) -> tuple[np.ndarray, np.ndarray, dict]:
        """Use the packets we actually have, including in files with no stream duration or a broken end."""
        scale = float(stream.time_base) * 1000
        times, ends = [], {}
        last = {}
        for packet in box.demux(stream, *box.streams.audio):
            if packet.pts is None or packet.is_discard:
                continue
            if packet.stream.index == stream.index:
                times.append((packet.pts * scale, packet.is_keyframe))
            else:
                stop = float((packet.pts + (packet.duration or 0)) * packet.time_base) * 1000
                index = packet.stream.index
                if stop >= ends.get(index, stop):
                    ends[index], last[index] = stop, float((packet.duration or 0) * packet.time_base) * 1000
        for audio in box.streams.audio:
            i = audio.index
            if i in ends and audio.duration:
                stated = float(((audio.start_time or 0) + audio.duration) * audio.time_base) * 1000
                if 0 < ends[i] - stated < last[i]:  # the final codec block includes padding
                    ends[i] = stated
        if not times:
            raise ValueError("no timed picture frames")
        times.sort()
        return np.array([t for t, _ in times]), np.array([t for t, key in times if key]), ends

    def frames(
        self,
        start: float = 0,
        end: float = float("inf"),
        width: int | Callable[[int], int | None] | None = None,
        fmt: str = "rgb24",
        pick: set[int] | None = None,
    ) -> Iterator[Frame]:
        """Every shown frame in [start, end) ms, upright, or only the indexes in `pick`.

        `width` scales by area averaging and can be chosen per index.
        """
        if pick is not None:
            if not pick:
                return
            if min(pick) >= 0 and max(pick) < len(self.times):
                start = max(start, self.times[min(pick)])
                end = min(end, self.times[max(pick)] + 0.02)
        with av.open(str(self.path)) as box:
            stream = box.streams.video[0]
            stream.codec_context.thread_type = "AUTO"
            tick = float(stream.time_base) * 1000
            if start > 0:
                box.seek(round((start + self.origin) / tick), stream=stream, backward=True)
            for frame in self._decoded(box, stream):
                if frame.pts is None:
                    continue
                ms = frame.pts * tick - self.origin
                if ms < start - 0.01:
                    continue
                if ms >= end - 0.01:
                    return
                index = int(np.searchsorted(self.times, ms - 0.01))
                if pick is None or index in pick:
                    yield Frame(index, ms, self._pixels(frame, width(index) if callable(width) else width, fmt))

    def _decoded(self, box, stream) -> Iterator:
        """Decoded frames in order. A damaged spot is skipped and mentioned once."""
        for packet in box.demux(stream):
            try:
                yield from packet.decode()
            except av.InvalidDataError:
                note = f"Part of the {stream.type} data is damaged and was skipped."
                if note not in self.warnings:
                    self.warnings.append(note)

    def _pixels(self, frame, width: int | None, fmt: str) -> np.ndarray:
        turned = frame.rotation % 180 != 0
        w, h = round(frame.width * self.stretch), frame.height
        if width:
            shown = h if turned else w
            ratio = min(1, width / shown)
            w, h = round(w * ratio / 2) * 2, round(h * ratio / 2) * 2
        space = Colorspace.ITU709 if frame.colorspace == 2 and frame.height >= 720 else None
        hdr = frame.color_trc in HDR
        small = frame.reformat(w, h, "rgb24" if hdr else fmt, src_colorspace=space, interpolation=Interpolation.AREA)
        image = small.to_ndarray()
        if hdr:
            image = _to_sdr(image, frame.color_trc)
            if fmt != "rgb24":
                image = av.VideoFrame.from_ndarray(image, "rgb24").reformat(format=fmt).to_ndarray()
        return np.ascontiguousarray(np.rot90(image, frame.rotation // 90)) if frame.rotation else image

    def audio(self, rate: int, channels: int, start: float = 0, end: float | None = None, track: int = 1) -> np.ndarray:
        """Original stereo or protected mono on the picture clock. Keep gaps where packets are missing."""
        if channels == 1:
            return self.aligned(self.audio(rate, 2, start, end, track), rate, track).mean(1, keepdims=True)
        limit = max(self.duration_ms, self.audio_tracks[track - 1]["end"]) if self.has_audio else self.duration_ms
        total = max(0, round(((limit if end is None else min(end, limit)) - start) * rate / 1000))
        out = np.zeros((total, 2), np.float32)
        if not self.has_audio:
            return out
        with av.open(str(self.path)) as box:
            stream = box.streams.audio[track - 1]
            if start > 1000:
                box.seek(int((start + self.origin - 500) / 1000 / stream.time_base), stream=stream, backward=True)
            resampler = av.AudioResampler(format="flt", layout="stereo", rate=rate)
            at = None
            for frame in chain(self._decoded(box, stream), [None]):
                for part in resampler.resample(frame):
                    if part.pts is not None:
                        stamp = round((float(part.pts * part.time_base) * 1000 - self.origin - start) * rate / 1000)
                        if at is None or abs(stamp - at) > max(2, round(rate * float(stream.time_base))):
                            at = stamp
                    if at is None:
                        at = 0
                        self.warnings.append(f"Sound track {track} has no timestamps. Its start was assumed.")
                    block = part.to_ndarray().reshape(-1, 2)
                    low, high = max(at, 0), min(at + len(block), total)
                    if high > low:
                        out[low:high] = block[low - at : high - at]
                    at += len(block)
                if at is not None and at >= total:
                    break
            if at is None:
                raise ValueError(f"No samples could be decoded on sound track {track}")
        return out

    def aligned(self, stereo: np.ndarray, rate: int, track: int) -> np.ndarray:
        """Reverse polarity only in blocks where the sum loses most of the channels' power."""
        step = rate // 50
        for start in range(0, len(stereo), step * 1000):
            block = stereo[start : start + step * 1000]
            edges = np.arange(0, len(block), step)
            power = np.add.reduceat(block[:, 0] ** 2 + block[:, 1] ** 2, edges)
            mixed = np.add.reduceat(np.square(block[:, 0] + block[:, 1]), edges)
            lost = mixed < 0.4 * power
            if lost.any():
                block[np.repeat(lost, step)[:len(block)], 1] *= -1
                note = f"Sound track {track}: the channels cancel. Reversed one side there for analysis. WAV keeps both originals."
                if note not in self.warnings:
                    self.warnings.append(note)
        return stereo


def _to_sdr(image: np.ndarray, curve: int) -> np.ndarray:
    """HDR pixels as an ordinary screen shows them: paper white (203 nits) near white, highlights rolled off up to 1000 nits."""
    v = np.arange(256) / 255
    if curve == ColorTrc.SMPTE2084:
        root = v ** (1 / 78.84375)
        light = 10000 * (np.maximum(root - 0.8359375, 0) / (18.8515625 - 18.6875 * root)) ** (1 / 0.1593017578125)
    else:
        light = 1000 * np.where(v <= 0.5, v * v / 3, (np.exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12) ** 1.2
    linear = (light / 203).astype(np.float32)[image]
    linear = np.maximum(linear @ np.array([[1.6605, -0.1246, -0.0182], [-0.5876, 1.1329, -0.1006], [-0.0728, -0.0083, 1.1187]], np.float32), 0)
    top, knee, peak = linear.max(-1, keepdims=True), 0.7, 1000 / 203
    a = -knee * knee * (peak - 1) / (knee * knee - 2 * knee + peak)
    b = (knee * knee - 2 * knee * peak + peak) / (peak - 1)
    rolled = (b * b + 2 * b * knee + knee * knee) / (b - a) * (top + a) / (top + b)
    linear *= np.where(top > knee, np.minimum(rolled, 1) / np.maximum(top, 1e-6), 1)
    return (255 * np.where(linear < 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055) + 0.5).clip(0, 255).astype(np.uint8)
