"""Some stretches of a video as a new one, and nothing else touched: the beginning off, a piece out of the middle."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

from .export import Edit
from .film import FILMS, HERTZ, SOUNDS, film, left_behind, new, pieces, recording
from .pack import Pack
from .tidy import SoundEdit
from .times import read, told, when, within

EDGE = 60  # ms. Words are measured to about this


def trim(pack: Pack, stays: list[str], without: list[str], save: Path) -> str:
    source = pack.timeline["source"]
    if stays and without:
        raise SystemExit("Say what stays or, with --without, what goes: not both.")
    if not stays and not without:
        raise SystemExit("Say which stretches stay, such as 0:10-0:45 1:20-end, or which go: --without 1:00-1:30")
    seen = source.get("picture", True)
    edit = Edit(pack) if seen else SoundEdit(pack)
    count = edit.whole // edit.fill
    ms = lambda frame: float(frame / edit.own * 1000)
    spans = [stretch(given, ms(count)) for given in stays or without]
    if any(b > c for (_, b), (c, _) in pairwise(spans)):
        raise SystemExit("The stretches have to come in the order of the video, and none twice.")
    edges = [min(round(float(at / 1000 * edit.own)), count) for span in spans for at in span]
    if without:
        edges = [0, *edges, count]
    kept = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b > a]
    if not kept:
        raise SystemExit("Nothing would be left.")
    if save.suffix.lower() in SOUNDS and not pack.media.has_audio:
        raise SystemExit(f"{source['file']} has no sound.")
    first, last = kept[0][0], kept[-1][1]
    sound = pieces(pack.media.audio(HERTZ, 2, ms(first), ms(last)), edit.own, [(a - first, b - first) for a, b in kept])
    with new(save, (*FILMS, *SOUNDS) if seen else tuple(SOUNDS), pack.folder) as part:
        if save.suffix.lower() in SOUNDS:
            recording(sound, part)
        else:
            film(pack.media, edit.own, kept, sound, part)
    said = [f"{save} is {told(ms(sum(b - a for a, b in kept)))} long: {', '.join(f'{told(ms(a))}-{told(ms(b))}' for a, b in kept)} of {source['file']}, which is as it was.{left_behind(pack.media, seen and save.suffix.lower() in FILMS)}"]
    words = [e for e in pack.timeline["events"] if e["kind"] == "word"]
    if not words and pack.media.has_audio and "speech" not in source.get("measured", ["speech"]):
        said.append("Whether an edge falls into a word is not known: this video is not measured.")
    for at in (ms(frame) for span in kept for frame in span if 0 < frame < count):
        if hit := next((w for w in words if w["start"] + EDGE < at < w["end"] - EDGE), None):
            said.append(f"{told(at)} cuts a spoken word in two: “{hit['data']['text'].strip(' .,;:!?')}”, said from {told(hit['start'])} to {told(hit['end'])}.")
    return "\n".join(said)


def stretch(given: str, length: float) -> tuple[float, float]:
    """From when to when, in ms. `start` and `end` are those of the video."""
    a, b = read(given, length) or when(given)
    if a == b:
        raise SystemExit(f"A stretch needs a start and an end, such as 0:10-0:45, not {given}.")
    return within(a, b, length)
