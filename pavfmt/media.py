"""Reading a video file: real frame times, true colours, upright pictures, sound on the picture's clock."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, count, takewhile
from math import log2
from pathlib import Path
from typing import NamedTuple

import av
import cv2
import numpy as np
from av.format import Flags
from av.stream import Disposition
from av.video.reformatter import ColorTrc, Colorspace, Interpolation

HDR = (ColorTrc.SMPTE2084, ColorTrc.ARIB_STD_B67)
PLANAR = {"yuv420p", "yuvj420p", "yuv422p", "yuvj422p", "yuv444p", "yuvj444p"}  # 8 bits, grey in a plane of its own
STUDIO = ((np.arange(256) - 16) * 255 / 219).round().clip(0, 255).astype(np.uint8)  # 16 to 235 stretched to 0 to 255
HOLD = 200  # ms the sound may stick out before or after the picture and still count as together: codecs pad it by up to 100
WAIT = 64  # packets until a decoder must have shown something: threads and reordering hold back up to 40 frames
LARGE = 1 << 28  # bytes: 12 minutes of stereo
JUMP = 12  # frames: a jump to the next key frame costs about as much as decoding so many
DRIFT = 30  # ms the sound may be off its own times before it is put right: some boxes round them to whole ms


def room(shape: tuple[int, ...], kind: type) -> np.ndarray:
    """Zeros. Large ones lie in a temporary file that goes with them, so that a long video does not fill the memory."""
    size = int(np.prod(shape)) * np.dtype(kind).itemsize
    if size < LARGE or shutil.disk_usage(tempfile.gettempdir()).free < 2 * size:
        return np.zeros(shape, kind)
    try:
        file = tempfile.TemporaryFile()
        if hasattr(os, "posix_fallocate"):  # else the system ends the program when the disk fills up while the array is written
            os.posix_fallocate(file.fileno(), 0, size)
        return np.asarray(np.memmap(file, kind, "w+", shape=shape))
    except OSError:
        return np.zeros(shape, kind)


class Frame(NamedTuple):
    index: int
    ms: float
    image: np.ndarray | dict[int | None, np.ndarray]


class Door(NamedTuple):
    """A key frame, where decoding can begin: its place among the frames, its packet's own time, and the time to jump to for it, both in ticks of the track."""

    index: int
    mark: int
    aim: int


class Media:
    """One picture track and one sound track on one clock. `track` is the number of the sound track where there are several.

    Sound that starts before the picture or outlasts it is kept: the first or last picture stands still for that long, as in a player.
    A recording without a picture has one moment, its start, and no size.
    """

    threads = 8  # of a decoder. Each holds a few frames, and while other work goes on, as in a run, 4 are as fast
    offset = 0.0  # these three are others where only a part of the video is measured: see part.py
    whole = property(lambda self: self)
    part = property(lambda self: (0.0, self.duration_ms))

    def __init__(self, path: Path, track: int | None = None):
        """`track` is the sound track to read, counted from 1. Without it: the one a player starts with, or the next one if that is silent."""
        self.path = Path(path)
        self.warnings: list[str] = []
        self.damaged = False  # whether some of the picture data could not be read
        self.shifts = [0.0]
        try:
            box = av.open(str(self.path))
        except av.InvalidDataError:
            raise ValueError(self._why_not()) from None
        with box:
            if box.format.name == "image2" or box.format.name.endswith("_pipe"):
                raise ValueError("it is a single picture, not a video. Open it directly")
            pictures = [s for s in box.streams.video if not s.disposition & Disposition.attached_pic]  # a cover is no film
            self.has_picture = bool(pictures)
            if not pictures:
                if not box.streams.audio:
                    raise ValueError("it has neither a picture nor a sound track")
                self._only_sound(box, track)
                return
            stream = _usual(pictures)
            self.picture = stream.index
            self.stretch = float(stream.sample_aspect_ratio or 1)
            self._choose_sound(box.streams.audio, track)
            stated = float(stream.average_rate or 0)
            self.times, last, heard = self._timing(box, stream)
            promised = 0.0
            if not box.format.flags & Flags.ts_discont.value:  # those have no header to promise anything
                if stream.duration:
                    promised = float(((stream.start_time or 0) + stream.duration) * stream.time_base) * 1000
                elif box.duration and all(s.type in ("video", "audio") for s in box.streams):
                    promised = box.duration / 1000
        gaps = np.diff(self.times)
        gaps = gaps[gaps > 0] if gaps.any() else np.array([last or 1000 / 30])
        middle = float(np.median(gaps))
        steady = np.abs(gaps - middle) < 0.4 * middle
        self.frame_ms = float(gaps[steady].mean()) if steady.any() else middle  # some boxes round times to whole ms, so one gap alone is off
        self.fps = 1000 / self.frame_ms
        if abs(stated - self.fps) < 0.002 * self.fps:
            self.fps, self.frame_ms = stated, 1000 / stated
        if (~steady).mean() > 0.02:
            self.warnings.append(f"Variable frame rate: gaps run from {gaps.min():.0f} to {gaps.max():.0f} ms. Times are the file's own.")
        self._set_clock(max(self.frame_ms, last), heard, promised)
        with av.open(str(self.path)) as box:
            first = next(self._decoded(box, self.picture), None)
        if not first:
            raise ValueError("none of its pictures can be read, the data is damaged")
        self.width, self.height = self._shown(first)
        if first.interlaced_frame:
            self.warnings.append("The video is marked as interlaced: a frame may hold two moments, which gives moving edges a comb.")

    def _only_sound(self, box, track: int | None) -> None:
        self.picture, self.width, self.height, self.frame_ms, self.fps = None, 0, 0, 40.0, 25.0
        self.counted = self.jumps = False
        self._choose_sound(box.streams.audio, track)
        heard = [(p.pts * (tick := float(p.time_base) * 1000), (p.pts + (p.duration or 0)) * tick) for p in self._packets(box, self.sound) if p.size and p.pts is not None and not p.is_discard]
        if not heard:
            raise ValueError("it holds no sound")
        self.times, self.keys, self.doors = np.zeros(1), np.zeros(1), [Door(0, 0, 0)]
        sound = box.streams[self.sound]  # an encoder's lead-in comes before its start
        self.origin = float(sound.start_time * sound.time_base) * 1000 if sound.start_time else min(a for a, _ in heard)
        self.duration_ms, self.picture_ms = float(max(b for _, b in heard) - self.origin), 0.0

    def _why_not(self) -> str:
        with self.path.open("rb") as f:
            head = f.read(12)
        if not head:
            return "it is empty"
        if head[4:8] == b"ftyp":
            return "its index is missing. It was cut off, or it is still being written: then try again when it is done"
        return "it is not a video file, or it is damaged"

    def _choose_sound(self, tracks, wanted: int | None) -> None:
        self.has_audio = bool(tracks)
        self.sound = self.track = None
        if wanted is not None and not 1 <= wanted <= len(tracks):
            raise ValueError(f"it has no sound track {wanted}, it has {len(tracks)}")
        if not tracks:
            return
        chosen = tracks[wanted - 1] if wanted else _usual(tracks)
        why = ""
        if not wanted and len(tracks) > 1 and self._silent(chosen.index) and (loud := next((t for t in tracks if not self._silent(t.index)), None)):
            chosen, why = loud, ", because the one a player starts with is silent"
        self.sound = chosen.index
        if len(tracks) > 1:
            self.track = tracks.index(chosen) + 1
            named = ", ".join(" ".join([str(n), *(name for name in (t.language, t.metadata.get("title")) if name and name != "und")]) for n, t in enumerate(tracks, 1))
            self.warnings.append(f"The file has {len(tracks)} sound tracks: {named}. Only track {self.track} was measured{why}. For another one: pavfmt VIDEO --sound N.")

    def _silent(self, track: int) -> bool:
        plain = av.AudioResampler(format="flt")
        with av.open(str(self.path)) as box:
            return all(np.abs(part.to_ndarray()).max(initial=0) < 0.001 for frame in self._decoded(box, track) for part in plain.resample(frame))

    def _timing(self, box, stream) -> tuple[np.ndarray, float, tuple[float, float]]:
        """Read from packets, without decoding, in ms: when each frame is shown, how long the last one stays, from when to when there is sound."""
        rows, heard = [], []
        for p in self._packets(box, self.picture, self.sound, joints=bool(box.format.flags & Flags.ts_discont.value)):
            if not p.size:
                continue
            tick = float(p.time_base) * 1000
            stays = (p.duration or 0) * tick
            if p.stream.index == self.picture:
                if not rows and p.has_sidedata("encryption_info"):
                    raise ValueError("it is copy-protected, so its pictures cannot be read")
                rows.append((p.pts, p.dts, p.is_keyframe, stays, p.is_discard))
            elif p.pts is not None and not p.is_discard:
                heard.append((p.pts * tick, p.pts * tick + stays))
        begin = next((i for i, r in enumerate(rows) if r[2]), 0)  # nothing can be shown before the first key frame
        rows = [r for r in rows[begin:] if not r[4]]
        if not rows:
            raise ValueError("it holds no pictures")
        # AVI stores an order and no times, and what is made of that goes wrong. Frames without times are counted as they come.
        alike = len({r[0] for r in rows}) < len(rows) / 2  # most carry the time of another
        self.counted = box.format.name == "avi" or alike or any(r[0] is None for r in rows)
        ordered = not alike and all(r[1] is not None for r in rows)
        tick = float(stream.time_base) * 1000
        if self.counted and not ordered:
            begin = next((r[0] for r in rows if r[0] is not None), 0) * tick
            step = rows[0][3] if rows[0][3] >= 4 else 40
            times = begin + np.arange(len(rows)) * step
            self.warnings.append(f"The file does not say when its frames are shown. They are told as evenly spaced, {1000 / step:g} a second.")
        else:
            times = np.array([r[self.counted] * tick for r in rows])
        shown = np.sort(times) if self.counted else np.unique(times)  # where recordings overlap, the later frame covers the earlier
        self.covered = len(times) - len(shown)  # frames that nobody sees, because another has the same time
        self.jumps = len(self.shifts) == 1 and not self.counted
        doors = [Door(int(np.searchsorted(shown, t)), r[0], min(x for x in r[:2] if x is not None)) for t, r in zip(times, rows) if r[2] and self.jumps]
        self.doors = [Door(0, 0, 0), *sorted(d for d in doors if d.index)]  # the first is the start of the file
        ends = (min(a for a, _ in heard), max(b for _, b in heard)) if heard else (shown[0], shown[0])
        return shown, rows[int(times.argmax())][3], ends

    def _set_clock(self, last: float, heard: tuple[float, float], promised: float) -> None:
        """Zero is the first shown frame, or the sound before it."""
        begin, end = self.times[0], self.times[-1] + last
        if promised > 1.05 * max(end, heard[1]) + 200:
            self.warnings.append(f"The file breaks off: it should last {(promised - begin) / 1000:.1f} s, only {(end - begin) / 1000:.1f} s can be read.")
        self.origin = heard[0] if begin - heard[0] > HOLD else begin
        self.duration_ms = float((heard[1] if heard[1] - end > HOLD else end) - self.origin)
        self.picture_ms = float(end - self.origin)  # when the last picture is over
        if self.origin < begin:
            self.warnings.append(f"The sound starts {(begin - self.origin) / 1000:.2f} s before the picture. The first frame is told as if it stood there from the start.")
            self.times[0] = self.origin
        if heard[1] - end > HOLD:
            self.warnings.append(f"The picture ends at {(end - self.origin) / 1000:.2f} s and the sound goes on to {self.duration_ms / 1000:.2f} s. The last frame is told as standing still until then.")
        self.times = self.times - self.origin
        self.keys = self.times[[d.index for d in self.doors]]

    def _packets(self, box, *tracks: int | None, joints: bool = False) -> Iterator:
        """Packets of these tracks in file order. `joints` looks for places where recordings were stuck together.

        There the file's times start again, or jump far ahead, and here the clock goes on from where it was.
        """
        if not joints and len(self.shifts) == 1:
            yield from _on_time(box.demux([box.streams[t] for t in tracks if t is not None]))
            return
        part, before, ends = defaultdict(int), {}, {}
        for p in _on_time(box.demux([box.streams[t] for t in (self.picture, self.sound) if t is not None])):
            track = p.stream.index
            if p.dts is not None:
                tick = float(p.time_base) * 1000
                now = p.dts * tick + self.shifts[part[track]]
                if track in ends and (now < before[track] - 100 or now > max(ends.values()) + 10_000):
                    part[track] += 1
                    if part[track] == len(self.shifts):  # the first track to get there sets the clock for both
                        self.shifts.append(ends[track] - p.dts * tick)
                    now = p.dts * tick + self.shifts[part[track]]
                before[track], ends[track] = now, now + (p.duration or 0) * tick
                shift = round(self.shifts[part[track]] / tick)
                p.pts, p.dts = p.pts + shift if p.pts is not None else None, p.dts + shift
            if track in tracks:
                yield p

    def _decoded(self, box, track: int, packets: Iterator | None = None) -> Iterator:
        """Decoded frames in order, without what is damaged."""
        packets = packets or self._packets(box, track)
        while True:
            try:
                packet = next(packets, None)
                if not packet:
                    return
                yield from packet.decode()
            except av.FFmpegError:
                self.damaged |= track == self.picture  # damaged sound leaves a hole, which `audio` sees

    def note(self, warning: str) -> None:
        if warning not in self.warnings:
            self.warnings.append(warning)

    def frames(
        self,
        start: float = 0,
        end: float = float("inf"),
        width: int | None = None,
        fmt: str = "rgb24",
        pick: set[int] | dict[int, set[int | None]] | None = None,
    ) -> Iterator[Frame]:
        """Every shown frame in [start, end) ms, upright, or only the indexes in `pick`.

        `width` scales by area averaging and keeps the shape. When `pick` gives the widths each frame is wanted in,
        `image` holds one picture for each.
        """
        box = None
        try:
            spans = [(start, end)] if pick is None else self._spans(pick, start, end)
            while spans:
                (a, b), *spans = spans
                first = int(np.searchsorted(self.times, a - 0.01))
                box, found = self._reach(box, first, pick)
                for index, frame in found:
                    if index < first:
                        continue
                    if self.times[index] >= b - 0.01:
                        break
                    if isinstance(pick, dict) and index in pick:
                        yield Frame(index, float(self.times[index]), {w: self._pixels(frame, w, fmt) for w in pick[index]})
                    elif pick is None or index in pick:
                        yield Frame(index, float(self.times[index]), self._pixels(frame, width, fmt))
                if spans and len(self.doors) == 1:  # nobody can jump in this file, as has just been seen: the rest in one go
                    spans = [(spans[0][0], spans[-1][1])]
        finally:
            if box:
                box.close()

    def _spans(self, pick: Iterable[int], start: float, end: float) -> list[tuple[float, float]]:
        """The stretches of [start, end) that hold the frames in `pick`, without what comes after the last of them and before the next key frame."""
        at = np.array(sorted(pick), int)
        at = at[(self.times[at] > start - 0.01) & (self.times[at] < end - 0.01)]
        doors = np.array([d.index for d in self.doors])
        group = np.searchsorted(doors, at, "right")
        passed = np.diff(group)
        near = np.split(at, np.flatnonzero((passed > 1) | (passed > 0) & (doors[group[1:] - 1] - at[:-1] > JUMP)) + 1)
        return [(self.times[part[0]], self.times[part[-1]] + 0.02) for part in near if len(part)]

    def _open(self):
        box = av.open(str(self.path))
        code = box.streams[self.picture].codec_context
        code.thread_type, code.thread_count = "AUTO", self.threads
        return box

    def _reach(self, box, first: int, pick: Iterable[int] | None = None) -> tuple:
        """The open file, and (index, decoded frame) from a place in it no later than frame `first`."""
        near, back = sum(d.index <= first for d in self.doors), 1
        while True:
            door = self.doors[max(0, near - back)]
            if not box or not door.index:
                box = self._open()
            frames = self._from(box, door, pick)
            found = next(frames, None)
            if not door.index or found and found[0] <= first:
                return box, chain([found] if found else [], frames)
            back *= 2  # where the picture is renewed in stripes, no frame is whole for a while after the door: begin further back

    def _from(self, box, door: Door, pick: Iterable[int] | None = None) -> Iterator:
        """(index, decoded frame) from a key frame on. The first door is the start of a file just opened.
        With `pick`, frames that no other frame is built from may be missing."""
        stream, packets = box.streams[self.picture], None
        if door.index:
            box.seek(door.aim, stream=stream, backward=True)
            if not (packets := self._after(box, door)):  # this kind of file cannot be jumped in
                self.doors = self.doors[:1]
                yield from self._from(self._open(), self.doors[0], pick)
                return
            packets = takewhile(lambda _: index >= door.index or next(fed) < WAIT, packets)
        tick, index, fed = float(stream.time_base) * 1000, door.index - 1, count()
        if pick is not None and not self.counted and stream.codec_context.name != "libdav1d":  # that one asks only once what to leave out
            packets = self._lean(stream, packets or self._packets(box, self.picture), pick)
        for frame in self._decoded(box, self.picture, packets):
            if self.counted:
                index += 1
            elif frame.pts is None:
                continue
            else:
                index = self._index(frame.pts * tick)
            if 0 <= index < len(self.times):
                yield index, frame

    def _index(self, ms: float) -> int:
        """The frame shown at a time of the file's own clock."""
        return int(np.searchsorted(self.times, ms - self.origin + 0.01, "right")) - 1

    def _lean(self, stream, packets: Iterator, pick: Iterable[int]) -> Iterator:
        """The packets, with the decoder told to leave out every frame that is not wanted and that no other is built from.
        That is a third of the work."""
        tick = float(stream.time_base) * 1000
        for p in packets:
            stream.codec_context.skip_frame = "DEFAULT" if p.pts is None or self._index(p.pts * tick) in pick else "NONREF"
            yield p

    def _after(self, box, door: Door) -> Iterator | None:
        """Packets from the key frame on. Transport streams land near it, on any frame."""
        packets = self._packets(box, self.picture)
        for p in packets:
            if p.pts == door.mark:
                return chain([p], packets)
            if p.dts is not None and p.dts > door.aim + 1:
                return None
        return None

    def _shown(self, frame) -> tuple[int, int]:
        """Width and height of a frame when it stands upright and its pixels are square."""
        size = round(frame.width * self.stretch), frame.height
        return size[::-1] if _turn(frame)[0] else size

    def _pixels(self, frame, width: int | None, fmt: str) -> np.ndarray:
        w, h = own = self.width, self.height
        if width:
            ratio = min(1, width / w)
            w, h = (max(2, round(side * ratio / 2) * 2) for side in own)
        inner = w, h
        if (size := self._shown(frame)) != own:
            self.note(f"The picture changes from {own[0]}x{own[1]} to {size[0]}x{size[1]} on the way. All is told in the first size.")
            scale = min(w / size[0], h / size[1])
            inner = tuple(max(2, round(side * scale)) for side in size)
        turned, across, down = _turn(frame)
        space = Colorspace.ITU709 if frame.colorspace == 2 and frame.height >= 720 else None
        hdr = frame.color_trc in HDR
        video = {"dst_colorspace": Colorspace.ITU709} if fmt == "yuv420p" else {}  # the colours every player expects
        # planes of different sizes can be neither turned nor framed: that is done in RGB
        first = "rgb24" if hdr or video and (turned or across < 0 or down < 0 or inner != (w, h)) else fmt
        size = inner[::-1] if turned else inner
        if fmt == "gray" and not hdr and frame.format.name in PLANAR:
            image = _luma(frame, size)
        else:
            threads = 0 if width else 2  # all there are only pay where it shrinks: in full size they take up to four times the CPU
            image = frame.reformat(*size, first, src_colorspace=space, interpolation=Interpolation.AREA, threads=threads, **(video if first == fmt else {})).to_ndarray()
        if hdr:
            image = _to_sdr(image, frame.color_trc)
        image = (image.swapaxes(0, 1) if turned else image)[::down, ::across]
        if inner != (w, h):  # another shape: bars beside it, as in a player
            x, y = (w - inner[0]) // 2, (h - inner[1]) // 2
            image = np.pad(image, ((y, h - inner[1] - y), (x, w - inner[0] - x), *[(0, 0)] * (image.ndim - 2)))
        image = np.ascontiguousarray(image)
        return image if fmt == first else av.VideoFrame.from_ndarray(image, "rgb24").reformat(format=fmt, **video).to_ndarray()

    def audio(self, rate: int, channels: int, start: float = 0, end: float | None = None, mend: bool = True) -> np.ndarray:
        """Sound in [start, end) ms as float32 (n, channels). Sample 0 is heard at `start` on the picture's clock.

        Two channels can be added without losing what they hold in opposite phase, unless they are wanted as the file has them: not `mend`.
        """
        end = self.duration_ms if end is None else min(end, self.duration_ms)
        total = round((end - start) * rate / 1000)
        if not self.has_audio:
            return np.zeros((total, channels), np.float32)
        with av.open(str(self.path)) as box:
            stream = box.streams[self.sound]
            if start > 1000 and self.jumps:
                box.seek(int((start + self.origin - 500) / 1000 / stream.time_base), stream=stream, backward=True)
            at, kind, out = None, None, room((total, 1), np.float32)
            holes: list[str] = []
            for frame in chain(self._decoded(box, self.sound), [None]):
                if frame:
                    if kind is None:
                        sides = min(frame.layout.nb_channels, 2)
                        out = room((total, sides), np.float32)
                    if kind != (kind := (frame.format.name, frame.layout.name, frame.sample_rate)):
                        resampler = av.AudioResampler(format="flt", layout=("mono", "stereo")[sides - 1], rate=rate)
                    if frame.pts is not None:
                        due = round((float(frame.pts * frame.time_base) * 1000 - self.origin - start) * rate / 1000)
                        if at is None or abs(due - at) > DRIFT * rate / 1000:  # the first one, or some of the sound before it is missing
                            if at is not None and due - at > rate / 10:  # less is a recorder's clock running late
                                holes.append("-".join(f"{(i * 1000 / rate + start) / 1000:.2f}" for i in (at, due)))
                            at = due
                if at is None:
                    if not frame:
                        break
                    at = 0
                if at >= total:
                    break
                for part in resampler.resample(frame):
                    block = part.to_ndarray().reshape(-1, sides)
                    low, high = max(at, 0), min(at + len(block), total)
                    if high > low:
                        out[low:high] = block[low - at : high - at]
                    at += len(block)
        if holes:
            self.note(f"The sound is missing or damaged at {', '.join(holes[:6])}{' and more' if len(holes) > 6 else ''} s. It is silent there in every measurement.")
        if out.shape[1] == 1:
            return np.broadcast_to(out, (total, channels))
        if mend:
            _agree(out, rate)
        return out if channels == 2 else out.sum(1, keepdims=True) * np.float32(0.5**0.5)


def _on_time(packets: Iterable) -> Iterator:
    """The packets, with times put back that ran over. What lies before the start of the clock in an Ogg file cut without encoding stands there as 2 ** 58 less a little."""
    real = lambda t: t - (1 << round(log2(t))) if t is not None and t > 1 << 53 else t  # no clock counts that far
    for p in packets:
        if max(p.pts or 0, p.dts or 0) > 1 << 53:
            p.pts, p.dts = real(p.pts), real(p.dts)
        yield p


def _usual(tracks):
    """The track a player starts with."""
    return next((t for t in tracks if t.disposition & Disposition.default), tracks[0])


def _turn(frame) -> tuple[bool, int, int]:
    """How to put a frame upright: whether rows and columns change places, then the step along each row and along each column, 1 or -1."""
    if "DISPLAYMATRIX" not in frame.side_data:
        return False, 1, 1
    a, b, c, d = np.frombuffer(frame.side_data["DISPLAYMATRIX"], np.int32)[[0, 1, 3, 4]].tolist()
    turned = abs(b) > abs(a)
    return turned, -1 if (c if turned else a) < 0 else 1, -1 if (b if turned else d) < 0 else 1


def _agree(sound: np.ndarray, rate: int) -> None:
    """Lets the right channel follow the left at the times and pitches where the two are in opposite phase, so that adding them keeps what they hold.

    One microphone wired with crossed poles does this: heard on two speakers, gone in mono. Ordinary stereo stays as it is, sample for sample.
    """
    hop, long = rate // 50, 30 * rate
    window = np.sin(np.pi * (np.arange(2 * hop) + 0.5) / (2 * hop)).astype(np.float32)
    change = room((len(sound),), np.float32)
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


def _luma(frame, size: tuple[int, int]) -> np.ndarray:
    """The grey picture a frame holds anyway, scaled. Turning its colours into grey costs ten times as much."""
    plane = frame.planes[0]
    luma = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)[: frame.height, : frame.width]
    luma = cv2.resize(luma, size, interpolation=cv2.INTER_AREA) if size != (frame.width, frame.height) else luma.copy()
    return luma if frame.color_range == 2 or frame.format.name.startswith("yuvj") else cv2.LUT(luma, STUDIO)


def early(frames: Iterator[Frame]) -> Iterator[Frame]:
    """The same frames, each decoded while the one before is worked on."""
    with ThreadPoolExecutor(1) as aside:
        coming = aside.submit(next, frames, None)
        while frame := coming.result():
            coming = aside.submit(next, frames, None)
            yield frame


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
