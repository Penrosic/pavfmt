"""Writing a new video or recording from an old one: the frames and the sound that stay, with captions drawn in if asked."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from av.filter import Graph

from .media import HDR, Media, early
from .pack import Pack, stamp, write

FILMS, SOUNDS = (".mp4", ".mov", ".mkv"), {".m4a": "aac", ".mp3": "libmp3lame", ".wav": "pcm_s16le"}  # what can be written, and how
HERTZ = 48000
CLOSER = 1.12  # times as large: enough to look like a second camera, too little to cost sharpness


def made(pack: Path) -> dict:
    """What was written from this pack, each file with its size and time. The list may come from a stranger: one that is none is empty."""
    try:
        found = json.loads((pack / "made.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def free(path: Path, pack: Path, ours: bool = False) -> None:
    """Stop where writing would cost somebody his work.

    What pavfmt made itself from this `pack`, and nobody has changed since, gives way to the next try. Nothing else does. `ours`: a folder in the pack where only pavfmt writes, so what is not listed comes from an earlier version."""
    if path.exists() and (known := made(pack).get(str(path.resolve()))) != stamp(path) and not (ours and known is None):
        raise SystemExit(f"{path} is there already, and pavfmt did not make it, or somebody has changed it since. Give another name or folder: nothing is overwritten.")


@contextmanager
def new(path: Path, known: Iterable[str], pack: Path, ours: bool = False) -> Iterator[Path]:
    """A place to write to that gets its right name when all is done: whoever stops it finds no half file. Only where that is `free`."""
    free(path, pack, ours)
    if path.suffix.lower() not in known or not path.parent.is_dir():
        raise SystemExit(f"Cannot save as {path}. Give a name that ends in {' or '.join(known)}, in a folder that is there.")
    part = path.with_name(f"{path.stem}.part{path.suffix}")
    yield part
    part.replace(path)
    write(pack / "made.json", json.dumps(made(pack) | {str(path.resolve()): stamp(path)}))


def film(media: Media, rate: Fraction, parts: Iterable[tuple[int, int]], sound: Iterator[np.ndarray], path: Path, captions: Path | None = None, closer: Callable[[float], tuple[float, float] | None] = lambda ms: None) -> None:
    """The stretches of `media` given as frames at a steady `rate`, each with its piece of `sound`.

    `closer` tells for a moment of the video around which point the picture is enlarged, from 0 to 1 across and down, or None."""
    wanted = [np.clip(np.searchsorted(media.times, (np.arange(a, b) + 0.5) * 1000 / float(rate)) - 1, 0, None) for a, b in parts]
    frames = early(media.frames(pick={int(i) for part in wanted for i in part}, width=media.width, fmt="yuv420p"))  # with a width both sides become even
    shown, coming, at = None, next(frames, None), 0
    high, wide = coming.image.shape
    high = high * 2 // 3
    graph = drawing(captions, wide, high, rate) if captions else None
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as box:
        picture = box.add_stream("libx264", rate, options={"crf": "18", "preset": "veryfast"}, pix_fmt="yuv420p", width=wide, height=high)
        code = picture.codec_context
        code.colorspace = code.color_primaries = code.color_trc = code.color_range = 1  # BT.709, 16 to 235
        track = Track(box) if media.has_audio else None
        for part, piece in zip(wanted, sound):
            if track:
                track.add(piece)
            for index in part:
                while coming and coming.index <= index:
                    shown, coming = coming, next(frames, None)
                now = shown or coming
                point = closer(now.ms)
                frame = av.VideoFrame.from_ndarray(enlarged(now.image, high, *point) if point else now.image, "yuv420p")
                frame.pts, frame.time_base = at, 1 / rate
                at += 1
                if graph:
                    graph.push(frame)
                    frame = graph.pull()
                box.mux(picture.encode(frame))
        box.mux(picture.encode(None))
        if track:
            track.end()


def enlarged(image: np.ndarray, high: int, x: float, y: float) -> np.ndarray:
    """A yuv420p picture `CLOSER` to what lies at this point, which stays where it is."""
    wide, out = image.shape[1], np.empty_like(image)
    colour = image[high:].reshape(2, high // 2, wide // 2)
    shown = [(image[:high], out[:high]), *zip(colour, out[high:].reshape(2, high // 2, wide // 2))]
    for plane, new in shown:
        h, w = plane.shape
        move = np.float64([[1 / CLOSER, 0, (1 - 1 / CLOSER) * x * (w - 1)], [0, 1 / CLOSER, (1 - 1 / CLOSER) * y * (h - 1)]])
        new[:] = cv2.warpAffine(plane, move, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return out


def drawing(captions: Path, wide: int, high: int, rate: Fraction) -> Graph:
    graph = Graph()
    steps = [graph.add_buffer(width=wide, height=high, format="yuv420p", time_base=1 / rate), graph.add("ass", filename=str(captions)), graph.add("buffersink")]
    for one, other in zip(steps, steps[1:]):
        one.link_to(other)
    graph.configure()
    return graph


def hdr(media: Media) -> str:
    """What to tell of a film made from this one."""
    with av.open(str(media.path)) as box:
        bright = box.streams[media.picture].codec_context.color_trc in HDR
    return "\nThe original is HDR, the new one is not. To keep it, work in an editing program." if bright else ""


def with_chapters(pack: Pack, rows: list[tuple[float, str]], path: Path) -> None:
    """A copy of a video or recording with chapters in it, each (ms, title). Nothing is encoded again."""
    video, length = pack.media.path, pack.timeline["source"]["duration"]
    with new(path, {video.suffix.lower()}, pack.folder) as part, av.open(str(video)) as old, av.open(str(part), "w") as box:
        tracks = {s.index: box.add_stream_from_template(s) for s in old.streams if s.type in ("video", "audio", "subtitle")}
        ends = [*(at for at, _ in rows[1:]), length]
        box.set_chapters([{"id": n, "start": round(at), "end": round(end), "time_base": Fraction(1, 1000), "metadata": {"title": title}} for n, ((at, title), end) in enumerate(zip(rows, ends))])
        for packet in old.demux([old.streams[i] for i in tracks]):
            if packet.dts is not None:
                packet.stream = tracks[packet.stream.index]
                box.mux(packet)


class Track:
    """A sound track that is being written."""

    def __init__(self, box, codec: str = "aac"):
        self.box, self.at = box, 0
        self.stream = box.add_stream(codec, HERTZ, layout="stereo", **({} if codec == "pcm_s16le" else {"bit_rate": 192_000}))

    def add(self, piece: np.ndarray) -> None:
        if len(piece):
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(piece.T), "fltp", "stereo")
            frame.rate, frame.pts = HERTZ, self.at
            self.at += len(piece)
            self.box.mux(self.stream.encode(frame))

    def end(self) -> None:
        self.box.mux(self.stream.encode(None))
