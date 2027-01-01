"""The edit as files for editing programs: the video cut where it was cut, with a marker for everything that was measured.

A time becomes a frame once, in whole numbers, and that frame ends one clip and starts the next, so no gap can appear.
Dissolves, texts and speed changes are in the picture already. They are markers, because as effects they would happen twice.
"""

from __future__ import annotations

import re
import textwrap
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from math import floor
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, indent, tostring

import av
import numpy as np

from .brief import many, shots_of, span, tell
from .pack import Pack, write

NTSC = Fraction(1000, 1001)
TIMELINES = [24 * NTSC, Fraction(24), Fraction(25), 30 * NTSC, Fraction(30), Fraction(50), 60 * NTSC, Fraction(60)]  # what all three programs take
MARKED = {"speed": "speed", "transition": "join", "text": "text", "speech": "said", "effect": "sound", "beat": "beat"}  # the first names a shared marker
CROWDED = 500  # markers. Beyond this only the first beat of each bar gets one


def frame(ms: float, rate: Fraction) -> int:
    """The frame of a steady video closest to a time."""
    return floor(Fraction(round(ms * 10), 10_000) * rate + Fraction(1, 2))


def rates(fps: float, times: np.ndarray) -> tuple[Fraction, int, bool]:
    """Frames a second of the file, how many frames of the timeline each of them fills, and whether the file's frames fit that rate."""

    def off(rate: Fraction) -> float:
        places = times / 1000 * float(rate)
        return float(np.abs(places - np.rint(places)).max())

    own = min(Fraction(round(fps)), round(fps * 1.001) * NTSC, key=lambda rate: abs(rate - Fraction(fps)))
    if own and off(own) < 0.25:
        return own, next((k for k in range(1, 61) if own * k in TIMELINES), 1), True
    if off(best := min(TIMELINES, key=off)) < 0.25:  # a gif at 12.5, which no file can say, is every other frame of 25
        return best, 1, True
    return min(TIMELINES, key=lambda rate: abs(rate - Fraction(fps))), 1, False


def first_frame(code: str, rate: Fraction) -> int:
    """The frame number a timecode stands for. With a semicolon it skips labels: 2 a minute at 29.97, except every tenth."""
    hours, minutes, seconds, frames = map(int, re.split("[:;.]", code))
    minutes, base = 60 * hours + minutes, round(rate)
    skipped = base // 15 * (minutes - minutes // 10) if ";" in code else 0
    return (60 * minutes + seconds) * base + frames - skipped


class Edit:
    """The video on whole frames: `clips` as (name, first frame, first frame after), `markers` as (frame, end, name, comment)."""

    def __init__(self, pack: Pack):
        media, timeline = pack.media, pack.timeline
        self.path, self.name, self.size = media.path.resolve(), media.path.stem, (media.width, media.height)
        self.own, self.fill, self.steady = rates(media.fps, media.times)
        self.rate = self.own * self.fill
        self.length = max(frame(media.times[-1], self.own) + 1, frame(media.duration_ms, self.own)) * self.fill  # the last picture may stand, or sound go on
        with av.open(str(self.path)) as box:
            self.code = box.streams[media.picture].metadata.get("timecode") or box.metadata.get("timecode") or "00:00:00:00"
            sound = box.streams[media.sound].codec_context if media.has_audio else None
            self.channels, self.hertz = (sound.channels, sound.sample_rate) if sound else (0, 0)
            self.before = sum(s.codec_context.channels for s in box.streams.audio if sound and s.index < media.sound)  # channels of the tracks ahead of it
        middles = {e["start"]: (e["start"] + e["end"]) / 2 for e in timeline["events"] if e["kind"] == "transition" and "fade" not in e["data"]["type"]}
        shots = shots_of(timeline)
        if part := timeline["source"].get("part"):  # the rest of the video stays in one piece on either side
            shots = [{"id": "not measured", "start": 0}, *shots, {"id": "not measured", "start": part[1]}]
        edges = [0, *(frame(middles.get(s["start"], s["start"]), self.own) * self.fill for s in shots[1:]), self.length]
        self.clips = [(s["id"], a, b) for s, a, b in zip(shots, edges, edges[1:]) if b > a]
        self.markers, self.counts = self.mark(timeline["events"])

    def mark(self, events: list[dict]) -> tuple[list[tuple[int, int, str, str]], Counter]:
        """One marker a frame, because some programs keep only one."""
        found = [e for kind in MARKED for e in events if e["kind"] == kind and e["data"].get("role") != "scene"]
        at = defaultdict(list)
        for e in found if len(found) <= CROWDED else [e for e in found if e["kind"] != "beat" or e["data"].get("down")]:
            at[min(frame(e["start"], self.rate), self.length - 1)].append(e)
        rows = []
        for start, here in sorted(at.items()):
            lines = [tell(e) if e["kind"] == "beat" else f"{MARKED[e['kind']]}: {tell(e)}" for e in here]
            name = textwrap.shorten(lines[0], 60, placeholder=" …") + (f" +{len(here) - 1}" if len(here) > 1 else "")
            end = min(frame(here[0]["end"], self.rate), self.length)
            rows.append((start, end, name, " · ".join(f"{span(e)} {line}" for e, line in zip(here, lines))))
        return rows, Counter(e["kind"] for here in at.values() for e in here)


def tree(root: Element, kind: str) -> str:
    indent(root)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE {kind}>\n{tostring(root, "unicode")}\n'


def premiere(edit: Edit) -> str:
    """Final Cut Pro 7 XML, version 4: what Premiere Pro and DaVinci Resolve import."""

    def put(parent: Element, tag: str, value=None, **attributes) -> Element:
        made = SubElement(parent, tag, attributes)
        made.text = None if value is None else str(value)
        return made

    def put_rate(parent: Element, rate: Fraction) -> None:
        made = put(parent, "rate")
        put(made, "timebase", round(rate))
        put(made, "ntsc", "TRUE" if rate.denominator > 1 else "FALSE")

    def put_code(parent: Element, rate: Fraction, code: str) -> None:
        made = put(parent, "timecode")
        put_rate(made, rate)
        put(made, "string", code)
        put(made, "frame", first_frame(code, rate))
        put(made, "displayformat", "DF" if ";" in code else "NDF")

    def put_picture(parent: Element, rate: Fraction) -> None:
        made = put(parent, "samplecharacteristics")
        put_rate(made, rate)
        put(made, "width", edit.size[0])
        put(made, "height", edit.size[1])
        put(made, "pixelaspectratio", "square")

    def put_sound(parent: Element) -> None:
        made = put(parent, "samplecharacteristics")
        put(made, "depth", 16)
        put(made, "samplerate", edit.hertz)

    def put_file(parent: Element) -> None:
        """Described once, referred to after that."""
        made = put(parent, "file", id="file-1")
        if root.find(".//pathurl") is not None:
            return
        put(made, "name", edit.path.name)
        put(made, "pathurl", _local(edit.path))
        put_rate(made, edit.own)
        put(made, "duration", edit.length // edit.fill)
        put_code(made, edit.own, edit.code)
        media = put(made, "media")
        put_picture(put(media, "video"), edit.own)
        if edit.channels:
            audio = put(media, "audio")
            put_sound(audio)
            put(audio, "channelcount", edit.channels)

    root = Element("xmeml", version="4")
    sequence = put(root, "sequence", id="sequence-1")
    put(sequence, "name", edit.name)
    put(sequence, "duration", edit.length)
    put_rate(sequence, edit.rate)
    put_code(sequence, edit.rate, "00:00:00:00")
    media = put(sequence, "media")
    video, audio = put(media, "video"), put(media, "audio")
    put_picture(put(video, "format"), edit.rate)
    if edit.channels:
        put_sound(put(audio, "format"))
    lanes = [("video", 1), *(("audio", n + 1) for n in range(edit.channels))]
    for kind, lane in lanes:
        track = put(video if kind == "video" else audio, "track")
        for n, (name, start, end) in enumerate(edit.clips, 1):
            clip = put(track, "clipitem", id=f"{kind}{lane}-{n}")
            put(clip, "name", name)
            put(clip, "duration", edit.length // edit.fill)
            put_rate(clip, edit.own)
            put(clip, "start", start)
            put(clip, "end", end)
            put(clip, "in", start // edit.fill)
            put(clip, "out", end // edit.fill)
            put_file(clip)
            if kind == "audio":
                source = put(clip, "sourcetrack")
                put(source, "mediatype", "audio")
                put(source, "trackindex", edit.before + lane)
            for other, index in lanes if len(lanes) > 1 else []:
                link = put(clip, "link")
                put(link, "linkclipref", f"{other}{index}-{n}")
                put(link, "mediatype", other)
                put(link, "trackindex", index)
                put(link, "clipindex", n)
        if kind == "audio":
            put(track, "outputchannelindex", lane)
    for start, end, name, comment in edit.markers:
        marker = put(sequence, "marker")
        put(marker, "name", name)
        put(marker, "comment", comment)
        put(marker, "in", start)
        put(marker, "out", end if end > start + 1 else -1)
    return tree(root, "xmeml")


def _local(path: Path) -> str:
    """The form Premiere writes itself. A file on another computer keeps its name in front."""
    host, rest = path.as_uri().removeprefix("file://").split("/", 1)
    return f"file://{host or 'localhost'}/{rest.replace(':', '%3A')}"


def final_cut(edit: Edit) -> str:
    """FCPXML 1.10: what Final Cut Pro imports. All its times are fractions that fall on a frame."""
    origin = first_frame(edit.code, edit.own) / edit.own

    def seconds(frames: int, start: Fraction = Fraction(0)) -> str:
        time = start + frames / edit.rate
        return f"{time.numerator}/{time.denominator}s" if time.denominator > 1 else f"{time.numerator}s"

    root = Element("fcpxml", version="1.10")
    resources = SubElement(root, "resources")
    size = {"width": str(edit.size[0]), "height": str(edit.size[1])}
    SubElement(resources, "format", id="r1", frameDuration=seconds(1), **size)
    if edit.fill > 1:
        SubElement(resources, "format", id="r2", frameDuration=seconds(edit.fill), **size)
    own = "r2" if edit.fill > 1 else "r1"
    sound = {"hasAudio": "1", "audioSources": "1", "audioChannels": str(edit.channels), "audioRate": str(edit.hertz)} if edit.channels else {}
    whole = {"start": seconds(0, origin), "duration": seconds(edit.length)}
    asset = SubElement(resources, "asset", id="r3", name=edit.name, format=own, hasVideo="1", videoSources="1", **whole, **sound)
    SubElement(asset, "media-rep", kind="original-media", src=edit.path.as_uri())
    event = SubElement(SubElement(root, "library"), "event", name=edit.name)
    sequence = SubElement(SubElement(event, "project", name=edit.name), "sequence", format="r1", duration=whole["duration"], tcStart="0s", tcFormat="NDF")
    spine = SubElement(sequence, "spine")
    for name, start, end in edit.clips:
        place = {"offset": seconds(start), "start": seconds(start, origin), "duration": seconds(end - start)}
        SubElement(spine, "asset-clip", ref="r3", name=name, format=own, tcFormat="DF" if ";" in edit.code else "NDF", **place)
    starts = [start for _, start, _ in edit.clips]
    for start, _, name, comment in edit.markers:  # a marker counts in the time of the file, inside its clip
        SubElement(spine[bisect_right(starts, start) - 1], "marker", start=seconds(start, origin), duration=seconds(1), value=name, note=comment)
    return tree(root, "fcpxml")


def subtitles(events: list[dict], line: int, most: int) -> str:
    """The spoken words in pieces of up to `most` characters, in lines of `line`. A piece lasts from its first word to its last."""
    pieces, spoken = [], sorted((e for e in events if e["kind"] == "word"), key=lambda e: e["start"])
    starts = [e["start"] for e in spoken]
    for said in (e for e in events if e["kind"] == "speech"):
        own = lambda e: e["data"].get("speaker") == said["data"].get("speaker")
        words = list(filter(own, spoken[bisect_left(starts, said["start"]) : bisect_left(starts, said["end"])]))
        glue = "" if "".join(w["data"]["text"] for w in words) == said["data"]["text"] else " "
        text = lambda some: glue.join(w["data"]["text"] for w in some)
        left = [w for w in words if not w["data"].get("doubt")]
        while left:
            n = 1
            while n < len(left) and len(text(left[: n + 1])) <= most and left[n]["start"] - left[n - 1]["end"] < 700:
                n += 1
            if n < len(left):  # better to stop at a comma than in the middle of a thought
                n = next((k for k in range(n, n // 2, -1) if re.search(r"[^\w\s'’-]$", left[k - 1]["data"]["text"])), n)
            pieces.append((left[0]["start"], left[n - 1]["end"], textwrap.fill(text(left[:n]), line)))
            left = left[n:]
    pieces.sort()
    ends = [min(end, after[0]) for (_, end, _), after in zip(pieces, [*pieces[1:], (float("inf"),)])]  # two voices may overlap
    return "\n".join(f"{n}\n{_clock(start)} --> {_clock(end)}\n{text}\n" for n, ((start, _, text), end) in enumerate(zip(pieces, ends), 1))


def _clock(ms: float) -> str:
    seconds, ms = divmod(round(ms), 1000)
    return f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02},{ms:03}"


def export(given: str) -> str:
    pack = Pack.open(given)
    if not pack.timeline["source"].get("picture", True):
        raise SystemExit(f"{pack.timeline['source']['file']} has no picture, so it has no cuts to hand on.")
    edit, events = Edit(pack), pack.timeline["events"]
    line = 42 if edit.size[0] > edit.size[1] else 24
    made = {
        ".xml": ("Premiere Pro and DaVinci Resolve", premiere(edit)),
        ".fcpxml": ("Final Cut Pro", final_cut(edit)),
        ".srt": ("subtitles", subtitles(events, line, 2 * line)),
        ".words.srt": ("one word at a time", subtitles(events, line, 0)),
    }
    made = {edit.name + ending: file for ending, file in made.items() if file[1]}
    for name, (_, text) in made.items():
        write(pack.folder / "export" / name, text)
    names = {"speed": "speed change", "transition": "join", "text": "text", "speech": "sentence", "effect": "sound effect", "beat": "beat"}
    told = ", ".join(many(edit.counts[kind], name) for kind, name in names.items() if edit.counts[kind])
    lines = [
        f"In {pack.folder / 'export'}: {', '.join(f'{name} ({what})' for name, (what, _) in made.items())}.",
        f"{many(len(edit.clips), 'clip')} at {float(edit.rate):.5g} frames a second. {many(len(edit.markers), 'marker')} for {told or 'nothing'}.",
    ]
    if edit.counts["beat"] < sum(e["kind"] == "beat" for e in events):
        lines.append("There are too many beats to mark them all: only the first of each bar is.")
    if edit.counts["transition"] or edit.counts["speed"]:
        lines.append("Joins and speed changes are in the picture already, so they are markers and not effects. A join that takes time is cut in its middle.")
    if not edit.steady:
        lines.append("The video has no steady frame rate that the programs know. Each cut is on the closest frame, and a program may still show one frame of the shot before.")
    if any(e["kind"] == "word" for e in events):
        lines.append('A name or term is misheard? Do not mend each file: pavfmt words PACK "Kettleby" puts it right in the whole pack, then export again.')
    lines.append(f"The files point to {edit.path}. If it moves, link it again in the program.")
    return "\n".join(lines)
