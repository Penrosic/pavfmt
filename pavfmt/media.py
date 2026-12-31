"""Reading a video file: real frame times, true colours, upright pictures, sound on the picture's clock."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from typing import NamedTuple

import av
import cv2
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
            self.times, self.keys = self._frame_times(box, stream)
            self.has_audio = bool(box.streams.audio)
            if len(box.streams.audio) > 1:
                self.warnings.append(f"The file has {len(box.streams.audio)} sound tracks. Only the first was measured.")
            stated = float(stream.average_rate or 0)
            sound = box.streams.audio[0] if self.has_audio else None
            heard_until = float(((sound.start_time or 0) + sound.duration) * sound.time_base) * 1000 if sound and sound.duration else 0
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
        elif (rest := heard_until - self.origin - self.duration_ms) > 500:
            self.warnings.append(f"The sound goes on for {rest / 1000:.1f} s after the last picture. That part was not measured.")
        first = next(self.frames())
        self.height, self.width = first.image.shape[:2]
        if (~steady).mean() > 0.02:
            self.warnings.append(
                f"Variable frame rate: gaps run from {gaps.min():.0f} to {gaps.max():.0f} ms. Times are the file's own."
            )

    @staticmethod
    def _frame_times(box, stream) -> tuple[np.ndarray, np.ndarray]:
        """Presentation times in ms of every frame and of the key frames, read from packets without decoding."""
        scale = float(stream.time_base) * 1000
        times = sorted((p.pts * scale, p.is_keyframe) for p in box.demux(stream) if p.pts is not None and not p.is_discard)
        if not times:
            raise ValueError("no timed picture frames")
        return np.array([t for t, _ in times]), np.array([t for t, key in times if key])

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
                    yield Frame(index, ms, self._pixels(frame, width, fmt))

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

    def audio(self, rate: int, channels: int, start: float = 0, end: float | None = None) -> np.ndarray:
        """Sound in [start, end) ms as float32 (n, channels). Sample 0 is heard at `start` on the picture's clock.

        Two channels can be added without losing what they hold in opposite phase.
        """
        end = self.duration_ms if end is None else min(end, self.duration_ms)
        total = round((end - start) * rate / 1000)
        if not self.has_audio:
            return np.zeros((total, channels), np.float32)
        with av.open(str(self.path)) as box:
            stream = box.streams.audio[0]
            if start > 1000:
                box.seek(int((start + self.origin - 500) / 1000 / stream.time_base), stream=stream, backward=True)
            at, out = None, np.zeros((total, 1), np.float32)
            for frame in chain(self._decoded(box, stream), [None]):
                if at is None:
                    if frame is None:
                        break
                    at = round((float(frame.pts * frame.time_base) * 1000 - self.origin - start) * rate / 1000)
                    sides = min(frame.layout.nb_channels, 2)
                    resampler = av.AudioResampler(format="flt", layout=("mono", "stereo")[sides - 1], rate=rate)
                    out = np.zeros((total, sides), np.float32)
                if at >= total:
                    break
                for part in resampler.resample(frame):
                    block = part.to_ndarray().reshape(-1, sides)
                    low, high = max(at, 0), min(at + len(block), total)
                    if high > low:
                        out[low:high] = block[low - at : high - at]
                    at += len(block)
        if out.shape[1] == 1:
            return np.repeat(out, channels, 1)
        _agree(out, rate)
        return out if channels == 2 else out.sum(1, keepdims=True) * np.float32(0.5**0.5)


def _agree(sound: np.ndarray, rate: int) -> None:
    """Lets the right channel follow the left at the times and pitches where the two are in opposite phase, so that adding them keeps what they hold.

    One microphone wired with crossed poles does this: heard on two speakers, gone in mono. Ordinary stereo stays as it is, sample for sample.
    """
    hop, long = rate // 50, 30 * rate
    window = np.sin(np.pi * (np.arange(2 * hop) + 0.5) / (2 * hop)).astype(np.float32)
    change = np.zeros(len(sound), np.float32)
    for at in range(0, len(sound), long):  # with a second on each side, which the averages below reach into
        low, high = max(0, at - rate), min(len(sound), at + long + rate)
        rows = np.lib.stride_tricks.sliding_window_view(np.pad(sound[low:high].T, ((0, 0), (hop, 3 * hop))), 2 * hop, axis=1)[:, ::hop]
        left, right = np.fft.rfft(rows * window)
        near = {"ksize": (9, 25), "borderType": cv2.BORDER_REFLECT}  # 225 Hz and half a second
        both = cv2.blur(np.square(np.abs(left)) + np.square(np.abs(right)), **near)
        against = cv2.blur((left * right.conj()).real, **near) < -0.15 * both  # sounds of their own on each side come to 0 +- 0.05
        against &= both > 1e-5 * both.max()  # codecs fill what nobody hears with noise of any phase
        if against.any():
            parts = (np.fft.irfft((left - right) * against) * window)[: len(rows[0]) // 2 * 2]
            whole = parts[::2].reshape(-1)
            whole[hop:] += parts[1::2].reshape(-1)[:-hop]
            change[at : at + long] = whole[hop + at - low :][: len(change[at : at + long])]
    sound[:, 1] += change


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
