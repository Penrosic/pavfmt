"""Writing a new video or recording from an old one: the frames and the sound that stay, with captions drawn in if asked."""

from __future__ import annotations

import json
import re
import shutil
import sys
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from fractions import Fraction
from itertools import count, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
from av.filter import Graph
from av.subtitles.subtitle import SubtitleSet

from . import lettering
from .media import HDR, Media, early
from .pack import Pack, stamp, write

FILMS, SOUNDS = (".mp4", ".mov", ".mkv"), {".m4a": "aac", ".mp3": "libmp3lame", ".wav": "pcm_s16le"}  # what can be written, and how
TRACKS = {".mp4": "mov_text", ".m4v": "mov_text", ".mov": "mov_text", ".mkv": "srt", ".webm": "webvtt"}  # captions that players switch on and off
THREE = dict(zip("en de es fr it pt nl pl ru uk ja zh ko ar hi tr sv da no fi cs el he id vi th hu ro".split(), "eng deu spa fra ita por nld pol rus ukr jpn zho kor ara hin tur swe dan nor fin ces ell heb ind vie tha hun ron".split()))
STYLES = b"[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,0\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
STAND_INS = ("Liberation Sans", "Arimo", "DejaVu Sans", "Noto Sans")  # for a font that is not installed. The first two are as wide as Arial
HERTZ = 48000
FADE = 10  # ms in which two pieces of sound melt together
CLOSER = 1.12  # times as large: enough to look like a second camera, too little to cost sharpness


def made(pack: Path) -> dict:
    """What was written from this pack, each file with its size and time. The list may come from a stranger: one that is none is empty."""
    try:
        found = json.loads((pack / "made.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def listed_as(path: Path, pack: Path) -> str:
    """The name of a file in that list. One in the pack goes by its place there: a pack that was moved still knows its own."""
    at, home = path.resolve(), pack.resolve()
    return at.relative_to(home).as_posix() if at.is_relative_to(home) else str(at)


def note(path: Path, pack: Path) -> None:
    write(pack / "made.json", json.dumps(made(pack) | {listed_as(path, pack): stamp(path)}))


def untouched(path: Path, pack: Path | None) -> bool:
    """Whether pavfmt wrote this file from this pack, and nobody has changed it since."""
    return bool(pack) and made(pack).get(listed_as(path, pack)) == stamp(path)


def free(path: Path, pack: Path, ours: bool = False) -> None:
    """Stop where writing would cost somebody his work.

    What pavfmt made itself from this `pack`, and nobody has changed since, gives way to the next try. Nothing else does. `ours`: a folder in the pack where only pavfmt writes, so what is not listed comes from an earlier version."""
    if path.exists() and not untouched(path, pack) and not (ours and listed_as(path, pack) not in made(pack)):
        raise SystemExit(f"{path} is there already, and pavfmt did not make it, or somebody has changed it since. Give another name or folder: nothing is overwritten.")


def spot(path: Path, pack: Path | None) -> Path:
    """This name, or where the file that has it may hold somebody's work the next one: talk.srt, talk-2.srt. For places nobody chose: there a refusal would leave him without what he asked for."""
    names = (path.with_stem(f"{path.stem}-{n}") if n > 1 else path for n in count(1))
    return next(name for name in names if not name.exists() or untouched(name, pack))


def put(path: Path, text: str, pack: Path) -> Path:
    """A text in the pack, at its `spot`, and the name it got."""
    same = path.is_file() and path.read_bytes() == text.encode()  # of an earlier version, or put back by somebody: nothing is lost
    to = path if same else spot(path, pack)
    write(to, text)
    note(to, pack)
    return to


def stays(path: Path, got: Path) -> list[str]:
    """What to tell when a file kept its name."""
    return [f"{path.name} was there already and may hold somebody's work, so it stays as it is: the new one is {got.name}."] if got != path else []


@contextmanager
def new(path: Path, known: Iterable[str], pack: Path | None, ours: bool = False) -> Iterator[Path]:
    """A place to write to that gets its right name when all is done: whoever stops it finds no half file. Only where that is `free`."""
    free(path, pack, ours)
    if path.suffix.lower() not in known:
        raise SystemExit(f"Cannot save as {path}. Give a name that ends in {' or '.join(known)}.")
    if not path.parent.is_dir():
        raise SystemExit(f"Cannot save as {path}: there is no folder {path.parent}. Name one that is there, such as that of the video.")
    part = next(p for n in count(1) if not (p := path.with_name(f"{path.stem}.part{n}{path.suffix}")).exists())
    try:
        yield part
    except BaseException:
        with suppress(OSError):
            part.unlink(missing_ok=True)
        raise
    part.replace(path)
    if pack:
        note(path, pack)


def film(media: Media, rate: Fraction, parts: Iterable[tuple[int, int]], sound: Iterator[np.ndarray], path: Path, captions: Path | None = None, closer: Callable[[float], tuple[float, float] | None] = lambda ms: None) -> None:
    """The stretches of `media` given as frames at a steady `rate`, each with its piece of `sound`.

    `closer` tells for a moment of the video around which point the picture is enlarged, from 0 to 1 across and down, or None."""
    wanted = [np.clip(np.searchsorted(media.times, (np.arange(a, b) + 0.5) * 1000 / float(rate)) - 1, 0, None) for a, b in parts]
    frames = early(media.frames(pick={int(i) for part in wanted for i in part}, width=media.width, fmt="yuv420p"))  # with a width both sides become even
    shown, coming, at = None, next(frames, None), 0
    high, wide = coming.image.shape
    high = high * 2 // 3
    graph = drawing(captions, wide, high, rate) if captions else None
    with av.open(str(path), "w", options={} if path.suffix.lower() == ".mkv" else {"movflags": "+faststart"}) as box:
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
    with TemporaryDirectory() as folder:
        told = {"filename": str(with_fonts(captions, Path(folder))), "fontsdir": folder} if sys.platform == "linux" else {"filename": str(captions)}
        steps = [graph.add_buffer(width=wide, height=high, format="yuv420p", time_base=1 / rate), graph.add("ass", **told), graph.add("buffersink")]
        for one, other in zip(steps, steps[1:]):
            one.link_to(other)
        graph.configure()
    return graph


def with_fonts(captions: Path, folder: Path) -> Path:
    """A copy of the captions in `folder` that names fonts of this computer, with their files beside it. On Linux PyAV's filter finds no installed font by itself, and then draws nothing without a word."""
    told, families = captions.read_text("utf-8-sig", errors="replace"), {}
    for one in lettering.faces():
        if not (name := lettering.face(*one).getname()[0] or ".").startswith("."):  # a font the system keeps for itself
            families.setdefault(name, []).append(one)
    rows = re.findall(r"^Dialogue:(?:[^,\n]*,){9}(.*)", told, re.M)
    letters = {c for row in rows for c in re.sub(r"\{.*?\}|\\[Nnh]", "", row) if unicodedata.category(c)[0] in "LN"}

    def has_all(family: str) -> bool:
        font = lettering.face(*families[family][0])
        none = bytes(font.getmask("\U0010ffff"))
        return all(bytes(font.getmask(c)) != none for c in letters)

    def there(asked: re.Match) -> str:
        family = next((name for name in (asked[2], *STAND_INS, *sorted(families)) if name in families and has_all(name)), None)
        if not family:
            raise SystemExit("No font on this computer has all letters of these captions, so they cannot be drawn. Install one that has them, such as the package fonts-dejavu or fonts-noto, or use --track: then the player draws them.")
        for file, _ in families[family]:
            shutil.copy(file, folder)
        return asked[1] + family

    copy = folder / "captions.ass"
    copy.write_text(re.sub(r"(^Style:[^,\n]*,\s*|\\fn)([^,\\}\n]+)", there, told, flags=re.M), "utf-8")
    return copy


def left_behind(media: Media, seen: bool = True) -> str:
    """What to tell of a film, or with `seen` off of a recording, made from this one: what it has no more."""
    with av.open(str(media.path)) as box:
        bright = seen and box.streams[media.picture].codec_context.color_trc in HDR
        tracks = len(box.streams.audio)
    which = f"number {media.track}" if (media.track or 1) > 1 else "the first"
    told = ["The original is HDR, the new one is not. To keep it, work in an editing program."] if bright else []
    told += [f"The original has {tracks} sound tracks, and only {which} is in the new one."] if tracks > 1 else []
    return "".join(f"\n{line}" for line in told)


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


def with_captions(pack: Pack, cues: list[tuple[float, float, str]], language: str, path: Path) -> None:
    """A copy of a video with captions, each (start, end, text), as a track of their own that players switch on and off. Nothing is encoded again."""
    media = pack.media
    own_ending = media.path.suffix.lower()
    if own_ending not in TRACKS:
        raise SystemExit(f"A file that ends in {own_ending} holds no captions as a track. Without --track they are drawn into the picture.")
    ending = path.suffix.lower()
    with new(path, [*dict.fromkeys((own_ending, ".mkv"))], pack.folder) as part, av.open(str(media.path)) as old, av.open(str(part), "w") as box:
        kinds = ("video", "audio", *(("subtitle",) if ending == own_ending else ()))  # captions that were in it have another form there
        tracks = {s.index: box.add_stream_from_template(s) for s in old.streams if s.type in kinds}
        own = box.add_stream(TRACKS[ending])
        own.codec_context.subtitle_header = STYLES
        own.time_base = own.codec_context.time_base = Fraction(1, 1000)
        own.metadata["language"] = THREE.get(language, language if len(language) == 3 else "und")
        ends = [*(a for a, *_ in cues[1:]), float("inf")]  # one at a time
        waiting = [(round(a + media.origin), round(min(b, c) - a), text) for (a, b, text), c in zip(cues, ends)]

        def add(until: float) -> None:
            while waiting and waiting[0][0] <= until:
                at, lasts, text = waiting.pop(0)
                text = text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", "\\N")  # these would be read as commands
                packet = own.codec_context.encode_subtitle(SubtitleSet.create(text=f"0,0,Default,,0,0,0,,{text}".encode(), start=0, end=lasts, pts=at * 1000))
                packet.pts = packet.dts = at
                packet.duration, packet.time_base, packet.stream = lasts, Fraction(1, 1000), own
                box.mux(packet)

        for packet in old.demux([old.streams[i] for i in tracks]):
            if packet.dts is not None:
                add(float(packet.dts * packet.time_base) * 1000)
                packet.stream = tracks[packet.stream.index]
                box.mux(packet)
        add(float("inf"))


def pieces(whole: np.ndarray, rate: Fraction, kept: list[tuple[int, int]]) -> Iterator[np.ndarray]:
    """The sound of the frames that stay, piece by piece. Two pieces melt into one another for 10 ms, so that no join clicks."""
    half = HERTZ * FADE // 2000
    places = [(round(a * HERTZ / rate), min(len(whole), round(b * HERTZ / rate))) for a, b in kept]
    rise = ((np.arange(2 * half) + 0.5) / (2 * half)).astype(np.float32)[:, None]
    joins = [whole[b - half : b + half] * (1 - rise) + whole[c - half : c + half] * rise for (_, b), (c, _) in pairwise(places)]
    for n, (a, b) in enumerate(places):
        piece = whole[a:b].copy()
        if n and len(piece) > half:
            piece[:half] = joins[n - 1][half:]
        if n < len(joins) and len(piece) > half:
            piece[-half:] = joins[n][:half]
        yield piece


def recording(sound: Iterable[np.ndarray], path: Path) -> None:
    """The sound alone as a file."""
    with av.open(str(path), "w") as box:
        track = Track(box, SOUNDS[path.suffix.lower()])
        for piece in sound:
            track.add(piece)
        track.end()


class Track:
    """A sound track that is being written."""

    def __init__(self, box, codec: str = "aac"):
        self.box, self.at = box, 0
        self.stream = box.add_stream(codec, HERTZ, layout="stereo", **({} if codec == "pcm_s16le" else {"bit_rate": 192_000}), options={"aac_coder": "fast"} if codec == "aac" else {})

    def add(self, piece: np.ndarray) -> None:
        if len(piece):
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(piece.T), "fltp", "stereo")
            frame.rate, frame.pts = HERTZ, self.at
            self.at += len(piece)
            self.box.mux(self.stream.encode(frame))

    def end(self) -> None:
        self.box.mux(self.stream.encode(None))
