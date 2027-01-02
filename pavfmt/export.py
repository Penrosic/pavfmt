"""The edit as files for editing programs: the video cut where it was cut, with a marker for everything that was measured.

A time becomes a frame once, in whole numbers, and that frame ends one clip and starts the next, so no gap can appear.
Dissolves, texts and speed changes are in the picture already. They are markers, because as effects they would happen twice.
"""

from __future__ import annotations

import re
import textwrap
from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from math import ceil, floor
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, indent, tostring

import av
import numpy as np

from .brief import clock, listed, many, shots_of, span, tell
from .film import free, new, put, stays
from .pack import Pack, write
from .subtitles import captions, line_of, one_by_one, spoken, srt

NTSC = Fraction(1000, 1001)
TIMELINES = [24 * NTSC, Fraction(24), Fraction(25), 30 * NTSC, Fraction(30), Fraction(50), 60 * NTSC, Fraction(60)]  # what all three programs take
MARKED = {"speed": "speed", "transition": "join", "text": "text", "speech": "said", "effect": "sound", "beat": "beat"}  # the first names a shared marker
CHOICE = {"beats": "beat", "texts": "text", "sentences": "speech", "sounds": "effect", "joins": "transition", "speed": "speed"}  # as the user names them
CROWDED = 500  # markers. Beyond this, first the beats inside the bars go, then all beats, what is said, texts


CONTROL = re.compile(r"[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def frame(ms: float, rate: Fraction) -> int:
    """The frame of a steady video closest to a time."""
    return floor(Fraction(round(ms * 10), 10_000) * rate + Fraction(1, 2))


def rates(fps: float, times: np.ndarray) -> tuple[Fraction, int | Fraction, bool]:
    """Frames a second of the file, how many frames of the timeline each of them fills, and whether the file's frames fit that rate.

    A file faster than any timeline fills less than one: a half where every other frame is on it."""

    def off(rate: Fraction) -> float:
        places = times / 1000 * float(rate)
        return float(np.abs(places - np.rint(places)).max())

    own = min(Fraction(round(fps)), round(fps * 1.001) * NTSC, key=lambda rate: abs(rate - Fraction(fps)))
    if own and off(own) < 0.25:
        return own, next((k for k in [*range(1, 61), *(Fraction(1, k) for k in range(2, 61))] if own * k in TIMELINES), 1), True
    if off(best := min(TIMELINES, key=off)) < 0.25:  # a gif at 12.5, which no file can say, is every other frame of 25
        return best, 1, True
    return min(TIMELINES, key=lambda rate: abs(rate - Fraction(fps))), 1, False


def first_frame(code: str, rate: Fraction) -> int:
    """The frame number a timecode stands for. With a semicolon it skips labels: 2 a minute at 29.97, except every tenth."""
    hours, minutes, seconds, frames = map(int, re.split("[:;.]", code))
    minutes, base = 60 * hours + minutes, round(rate)
    skipped = base // 15 * (minutes - minutes // 10) if skips(code, rate) else 0
    return (60 * minutes + seconds) * base + frames - skipped


def skips(code: str, rate: Fraction) -> bool:
    return ";" in code and rate.denominator > 1  # at 25 or 30 there is nothing to skip


def timecode(*tags: dict) -> str:
    """The time the file gives its first frame. Each container writes the name of it in its own way."""
    found = (value.strip() for tag in tags for key, value in tag.items() if key.lower() == "timecode")
    return next((code for code in found if re.fullmatch(r"\d\d(:\d\d){2}[:;.]\d\d", code)), "00:00:00:00")


class Edit:
    """The video on whole frames: `clips` as (name, first frame, first frame after, its first frame in the file), `markers` as (frame, end, name, comment).

    `kept` are the stretches of the file that stay, as frames of its own, when some of it goes. `only` names the kinds that get a marker."""

    def __init__(self, pack: Pack, kept: list[tuple[int, int]] | None = None, only: list[str] = ()):
        media, timeline = pack.media, pack.timeline
        self.path, self.name, self.size = media.path.resolve(), media.path.stem, (media.width, media.height)
        self.own, self.fill, self.steady = rates(media.fps, media.times)
        self.rate = self.own * self.fill
        self.whole = max(frame(media.times[-1], self.own) + 1, frame(media.duration_ms, self.own)) * self.fill  # the last picture may stand, or sound go on
        self.length = floor(self.whole)
        with av.open(str(self.path)) as box:
            self.code = timecode(box.streams[media.picture].metadata, box.metadata)
            sound = box.streams[media.sound].codec_context if media.has_audio else None
            self.channels, self.hertz = (sound.channels, sound.sample_rate) if sound else (0, 0)
            tracks = {s.index: s.codec_context.channels for s in box.streams.audio}
            self.before, self.behind = (sum(n for k, n in tracks.items() if sound and by * k > by * media.sound) for by in (-1, 1))  # channels of the tracks on either side of it
            self.tracks, self.track = len(tracks), media.track
        middles = {e["start"]: (e["start"] + e["end"]) / 2 for e in timeline["events"] if e["kind"] == "transition" and "fade" not in e["data"]["type"]}
        shots = shots_of(timeline)
        if part := timeline["source"].get("part"):  # the rest of the video stays in one piece on either side
            shots = [{"id": "not measured", "start": 0}, *shots, {"id": "not measured", "start": part[1]}]
        edges = [0, *(ceil(frame(middles.get(s["start"], s["start"]), self.own) * self.fill) for s in shots[1:]), self.length]
        seen = {f["target"]: f["text"] for f in pack.findings}  # what somebody wrote down about a shot is its best name
        named = lambda shot: textwrap.shorten(f"{shot} {seen.get(shot, '')}", 80, placeholder=" …")
        self.clips = [(named(s["id"]), a, b, a) for s, a, b in zip(shots, edges, edges[1:]) if b > a]
        self.wanted = [e for e in timeline["events"] if e["kind"] in ([CHOICE[name] for name in only] or MARKED) and e["data"].get("role") != "scene"]
        self.markers, self.counts = self.mark() if kept is None else ([], Counter())
        if kept is not None:
            parts = [(name, max(a, ceil(x * self.fill)), min(b, ceil(y * self.fill))) for name, a, b, _ in self.clips for x, y in kept]
            self.clips, self.length = [], 0
            for name, a, b in parts:
                if b > a:
                    self.clips.append((name, self.length, self.length + b - a, a))
                    self.length += b - a

    def mark(self) -> tuple[list[tuple[int, int, str, str]], Counter]:
        """One marker a frame, because some programs keep only one."""
        found = [e for kind in MARKED for e in self.wanted if e["kind"] == kind]
        at = defaultdict(list)
        for leaves in (lambda e: False, lambda e: e["kind"] == "beat" and not e["data"].get("down"), *(lambda e, out=out: e["kind"] in out for out in (["beat"], ["beat", "speech"], ["beat", "speech", "text"]))):
            if len(rest := [e for e in found if not leaves(e)]) <= CROWDED:
                break
        for e in rest:
            at[min(frame(e["start"], self.rate), self.length - 1)].append(e)
        rows = []
        for start, here in sorted(at.items()):
            lines = [tell(e) if e["kind"] == "beat" else f"{MARKED[e['kind']]}: {tell(e)}" for e in here]
            name = textwrap.shorten(lines[0], 60, placeholder=" …") + (f" +{len(here) - 1}" if len(here) > 1 else "")
            end = min(frame(here[0]["end"], self.rate), self.length)
            rows.append((start, end, name, " · ".join(f"{span(e)} {line}" for e, line in zip(here, lines))))
        return rows, Counter(e["kind"] for here in at.values() for e in here)


def tree(root: Element, kind: str) -> str:
    for e in root.iter():  # XML has no way to write a control sign
        e.text = e.text and CONTROL.sub(" ", e.text)
        e.attrib.update({key: CONTROL.sub(" ", value) for key, value in e.attrib.items()})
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
        put(made, "displayformat", "DF" if skips(code, rate) else "NDF")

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
        put(made, "duration", edit.whole // edit.fill)
        put_code(made, edit.own, edit.code)
        media = put(made, "media")
        put_picture(put(media, "video"), edit.own)
        if edit.channels:
            audio = put(media, "audio")
            put_sound(audio)
            put(audio, "channelcount", edit.before + edit.channels + edit.behind)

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
        for n, (name, start, end, into) in enumerate(edit.clips, 1):
            clip = put(track, "clipitem", id=f"{kind}{lane}-{n}")
            put(clip, "name", name)
            put(clip, "duration", edit.whole // edit.fill)
            put_rate(clip, edit.own)
            put(clip, "start", start)
            put(clip, "end", end)
            put(clip, "in", into // edit.fill)
            put(clip, "out", (into + end - start) // edit.fill)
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
    if edit.fill != 1:
        SubElement(resources, "format", id="r2", frameDuration=seconds(edit.fill), **size)
    own = "r2" if edit.fill != 1 else "r1"
    channels = [*range(1, edit.before + edit.channels + edit.behind + 1)]
    sound = {"hasAudio": "1", "audioSources": str(edit.tracks), "audioChannels": str(len(channels)), "audioRate": str(edit.hertz)} if edit.channels else {}
    whole = {"start": seconds(0, origin), "duration": seconds(edit.whole)}
    asset = SubElement(resources, "asset", id="r3", name=edit.name, format=own, hasVideo="1", videoSources="1", **whole, **sound)
    SubElement(asset, "media-rep", kind="original-media", src=edit.path.as_uri())
    event = SubElement(SubElement(root, "library"), "event", name=edit.name)
    sequence = SubElement(SubElement(event, "project", name=edit.name), "sequence", format="r1", duration=seconds(edit.length), tcStart="0s", tcFormat="NDF")
    spine = SubElement(sequence, "spine")
    for name, start, end, into in edit.clips:
        place = {"offset": seconds(start), "start": seconds(into, origin), "duration": seconds(end - start)}
        SubElement(spine, "asset-clip", ref="r3", name=name, format=own, tcFormat="DF" if skips(edit.code, edit.own) else "NDF", **place)
    starts = [clip[1] for clip in edit.clips]
    for start, _, name, comment in edit.markers:  # a marker counts in the time of the file, inside its clip
        n = bisect_right(starts, start) - 1
        SubElement(spine[n], "marker", start=seconds(start - starts[n] + edit.clips[n][3], origin), duration=seconds(1), value=name, note=comment)
    if edit.before + edit.behind:  # the other tracks are there, switched off
        ours = channels[edit.before : edit.before + edit.channels]
        for clip in spine:
            for some, on in ((ours, "1"), ([c for c in channels if c not in ours], "0")):
                SubElement(clip, "audio-channel-source", srcCh=", ".join(map(str, some)), enabled=on)
    return tree(root, "fcpxml")


def export(given: str, out: Path | None = None, only: list[str] = ()) -> str:
    pack = Pack.open(given)
    own = pack.folder / "export"
    out = out if out and out.resolve() != own.resolve() else None
    if not pack.timeline["source"].get("picture", True):
        raise SystemExit(f"{pack.timeline['source']['file']} has no picture, so it has no cuts to hand on. What is said as subtitles: pavfmt captions.")
    edit, events = Edit(pack, only=only), pack.timeline["events"]
    talk = spoken(events)
    made = {
        ".xml": ("Premiere Pro and DaVinci Resolve", premiere(edit)),
        ".fcpxml": ("Final Cut Pro", final_cut(edit)),
        ".srt": ("subtitles", srt(captions(talk, line_of(edit.size), pack.timeline["source"]["duration"]))),
        ".words.srt": ("one word at a time", srt(one_by_one(talk))),
    }
    made = {edit.name + ending: file for ending, file in made.items() if file[1]}
    for name in made if out else ():  # all of them or none
        free(out / name, pack.folder)
    got = {}
    for name, (_, text) in made.items():
        if out:
            out.mkdir(parents=True, exist_ok=True)
            with new(out / name, (Path(name).suffix,), pack.folder) as part:
                write(part, text)
        got[name] = out / name if out else put(own / name, text, pack.folder)
    names = {"speed": "speed change", "transition": "join", "text": "text", "speech": "sentence", "effect": "sound effect", "beat": "beat"}
    told = ", ".join(many(edit.counts[kind], name) for kind, name in names.items() if edit.counts[kind])
    told += "; what comes at the same moment shares one" * (edit.counts.total() > len(edit.markers))
    lines = [
        *(f"{got[name]} ({what})" for name, (what, _) in made.items()),
        *(line for name in made for line in stays((out or own) / name, got[name])),
        f"{many(len(edit.clips), 'clip')} at {float(edit.rate):.5g} frames a second. {many(len(edit.markers), 'marker')} for {told or 'nothing'}.",
    ]
    if edit.name + ".srt" not in made:
        lines.append("No subtitle file, because no spoken words were made out.")
    left = [name for kind, name in names.items() if edit.counts[kind] < sum(e["kind"] == kind for e in edit.wanted)]
    if left:
        only = ": of the beats only the first of each bar" if left == ["beat"] and edit.counts["beat"] else f", so there is none for {listed([f'a {name}' for name in left])}"
        lines.append(f"More than {CROWDED} markers would hide the edit{only}.")
    beats, music = ([e for e in events if e["kind"] == kind] for kind in ("beat", "music"))
    if len(beats) > 2 and max(e["end"] for e in music or beats) - beats[-1]["start"] > 3000:
        lines.append(f"The beats go from {clock(beats[0]['start'])} to {clock(beats[-1]['start'])}, {np.median(np.diff([e['start'] for e in beats])) / 1000:.2f} s apart. In the music after that none is clear enough to be marked.")
    if edit.fill < 1:
        lines.append(f"The file has {float(edit.own):.5g} frames a second, which not all three programs take as a timeline: this one shows every {1 / edit.fill}. of them, each cut on the first that belongs to the new shot.")
    if edit.before + edit.behind:
        lines.append(f"The file has {edit.tracks} sound tracks. The edit has number {edit.track or 1}, which was measured. In Final Cut Pro the others are there, switched off.")
    if edit.counts["transition"] or edit.counts["speed"]:
        lines.append("Joins and speed changes are in the picture already, so no effect is added. A join that takes time is a cut in its middle too.")
    if not edit.steady:
        lines.append("The video has no steady frame rate that the programs know. Each cut is on the closest frame, and a program may still show one frame of the shot before.")
    if any(e["kind"] == "word" for e in events):
        lines.append('A name or term is misheard? Do not mend each file: pavfmt words PACK "Kettleby" puts it right in the whole pack, then export again.')
    lines.append(f"The files point to {edit.path}. If it moves, link it again in the program.")
    return "\n".join(lines)
