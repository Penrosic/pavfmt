"""Statements of a pack that cannot both be true, found without looking at the video.

    python evals/contradictions.py PACKS ... [--again] [--show KIND] [--most 5] [--json FILE]

PACKS are packs or folders of packs. `--again` writes the brief anew with today's code and leaves the pack as it is.
`--show` lists finds of the kinds whose name holds these letters, `--show all` of all.
What the brief marks with `?` contradicts nothing. A find says that one of two statements is wrong, not which.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pavfmt.brief import SEEN, UNSURE, Brief, clock, render, shots_of, span, tell

RULES: list[tuple[str, str, object]] = []
OPPOSITE = ({"zoom_in", "zoom_out"}, {"pan_left", "pan_right"}, {"tilt_up", "tilt_down"})
ABSENT = {  # what the brief says was looked for and not found: how the line begins, and the events that would prove it wrong
    "frozen footage": ("freeze",),
    "sudden changes of playback speed": ("speed",),
    "No flash": ("flash",),
    "No dissolve": ("transition",),
    "No straight cut": ("cut",),
    "things that travel": ("move",),
    "camera movement": ("camera",),
    "Voice: no": ("word", "speech"),
    "music, and so beats": ("music", "beat", "section"),
    "sound effects": ("effect",),
    "No text on screen": ("text",),
}


def rule(kind: str, owner: str):
    def keep(find):
        RULES.append((kind, owner, find))
        return find

    return keep


class Told:
    """What one pack says for sure."""

    def __init__(self, timeline: dict, brief: str):
        self.timeline, self.source, self.sync = timeline, timeline["source"], timeline.get("sync") or {}
        self.events = sorted((e for e in timeline["events"] if e.get("conf", 1) >= UNSURE), key=lambda e: e["start"])
        self.by_id = {e["id"]: e for e in timeline["events"]}
        self.shots, self.tick, self.length = shots_of(timeline), 1000 / self.source["fps"], self.source["duration"]
        self.brief = brief
        self.not_found = brief.partition("## Looked for")[2]
        judge = Brief(timeline, [], 3, 0, self.length)
        self.seen = {e["id"]: e["track"] != "picture" or e["kind"] in ("shot", "cut") or judge.notice(e) >= SEEN and not judge.faint(e) for e in self.events}

    def of(self, *kinds: str) -> list[dict]:
        """Events the brief tells, not those it only counts."""
        return [e for e in self.events if e["kind"] in kinds and self.seen[e["id"]]]

    def inside(self, shot: dict, *kinds: str) -> list[dict]:
        return [e for e in self.of(*kinds) if shared(e, shot) > 0.5 * (e["end"] - e["start"]) > 0]

    def crossed(self, e: dict, *kinds: str) -> list[dict]:
        """Cuts and joins that this event goes on over."""
        return [c for c in self.of(*(kinds or ("cut",))) if e["start"] + 2 * self.tick < c["start"] < e["end"] - 2 * self.tick]

    def shot_lines(self):
        """Every shot of the brief with what it says of the picture, item by item."""
        for block in re.split(r"\n(?=S\d+ \d)", self.brief):
            line = re.search(r"^  picture: (.*)$", block, re.M)
            if line and (name := re.match(r"(S\d+) ([\d.]+)", block)):
                yield name[1], float(name[2]) * 1000, line[1].split(" · ")


def shared(one: dict, two: dict) -> float:
    """Time both take up, ms."""
    return min(one["end"], two["end"]) - max(one["start"], two["start"])


def together(one: dict, two: dict) -> bool:
    """At the same time for clearly more than both may be off."""
    return shared(one, two) > max(200, one.get("err", 0) + two.get("err", 0), 0.25 * min(one["end"] - one["start"], two["end"] - two["start"]))


def same_place(one: list[float] | None, two: list[float] | None, least: float = 0.6) -> bool:
    """Boxes of about one size that lie on each other."""
    if not one or not two:
        return False
    wide = min(one[0] + one[2], two[0] + two[2]) - max(one[0], two[0])
    high = min(one[1] + one[3], two[1] + two[3]) - max(one[1], two[1])
    return wide > 0 and high > 0 and wide * high > least * max(one[2] * one[3], two[2] * two[3])


def plain(text: str) -> str:
    return re.sub(r"\W+", "", text.lower())


def same_text(one: dict, two: dict) -> bool:
    a, b = plain(one["data"]["text"]), plain(two["data"]["text"])
    return len(a) > 1 and len(b) > 1 and SequenceMatcher(None, a, b).ratio() >= 0.8


def pairs(row: list[dict]):
    return ((x, y) for i, x in enumerate(row) for y in row[i + 1 :])


def name(e: dict) -> str:
    return f"{span(e)} {tell(e).split(', ')[0]}"


# Camera and things


@rule("camera goes two opposite ways at once", "PICTURE2")
def _(t):
    for x, y in pairs(t.of("camera")):
        a, b = x["data"], y["data"]
        turned = a["move"] == b["move"] == "rotate" and a.get("amount", 0) * b.get("amount", 0) < 0
        if (turned or {a["move"], b["move"]} in OPPOSITE) and together(x, y):
            yield max(x["start"], y["start"]), f"{name(x)} | {name(y)}"


@rule("one camera move told twice, with two amounts", "PICTURE2")
def _(t):
    for x, y in pairs(t.of("camera")):
        a, b = x["data"], y["data"]
        if a["move"] == b["move"] != "shake" and together(x, y) and "amount" in a and "amount" in b:
            one, two = sorted(abs(d["amount"] - ("zoom" in d["move"])) for d in (a, b))
            if (a["move"] != "rotate" or a["amount"] * b["amount"] > 0) and two > 1.25 * one:
                yield y["start"], f"{name(x)} | {name(y)}"


@rule("a hand-held camera in a picture drawn on a computer", "PICTURE2")
def _(t):
    for s in t.shots:
        if s["data"].get("made") == "graphics":
            held = [e for e in t.inside(s, "camera") if e["data"].get("made_by") == "camera"]
            if held or s["data"].get("camera") in ("sways", "drifts"):
                yield s["start"], f"{s['id']} drawn or rendered | " + (f"{name(held[0])}, made by the camera" if held else f"camera {s['data']['camera']}")


@rule("camera still, and a camera move in the same shot", "PICTURE2")
def _(t):
    for shot, at, items in t.shot_lines():
        moves = [i for i in items if re.search(r"zoom (in|out)|camera (pans|tilts)|picture (turns|shakes)", i) and "?" not in i]
        if "camera still" in items and moves:
            yield at, f"{shot}: camera still | {moves[0]}"


@rule("looked for and not found, but told", "PICTURE2")
def _(t):
    for line, kinds in ABSENT.items():
        if line in t.not_found and (found := t.of(*kinds)):
            yield found[0]["start"], f"not found: {line} | {name(found[0])}"


@rule("nothing travels inside a shot, but most of a shot is living movement", "PICTURE2")
def _(t):
    if "things that travel" in t.not_found:
        living = [s for s in t.shots if s["data"].get("living", 0) >= 0.5 and s["data"].get("movement") == "much"]
        if living:
            yield living[0]["start"], f"not found: things that travel, scale or turn | {len(living)} shots with much movement over {max(s['data']['living'] for s in living):.0%} of the picture, first {living[0]['id']}"


@rule("frozen, and moving", "PICTURE2")
def _(t):
    for still in t.of("freeze"):
        for e in t.of("camera", "move"):
            if together(still, e):
                yield still["start"], f"{span(still)} picture frozen | {name(e)}"


@rule("one thing goes two ways at once", "PICTURE2")
def _(t):
    for x, y in pairs(t.of("move")):
        a, b = x["data"], y["data"]
        if "box_from" not in a or "box_from" not in b or not together(x, y) or not (same_place(a["box_from"], b["box_from"]) or same_place(a["box_to"], b["box_to"])):
            continue
        ways = [[d["box_to"][k] + d["box_to"][k + 2] / 2 - d["box_from"][k] - d["box_from"][k + 2] / 2 for k in (0, 1)] for d in (a, b)]
        far = 0.03 * min(t.source["width"], t.source["height"])
        against = any(ways[0][k] * ways[1][k] < 0 and min(abs(ways[0][k]), abs(ways[1][k])) > far for k in (0, 1))
        sizes = [d.get("scale", 1) for d in (a, b)]
        if against or min(sizes) < 0.8 and max(sizes) > 1.25:
            yield x["start"], f"{name(x)} | {name(y)}"


@rule("grows by its scale, shrinks by its boxes", "PICTURE2")
def _(t):
    for e in t.of("move"):
        d = e["data"]
        if "scale" in d and "box_from" in d:
            a, b = d["box_from"], d["box_to"]
            inside = all(v[0] > 1 and v[1] > 1 and v[0] + v[2] < t.source["width"] - 1 and v[1] + v[3] < t.source["height"] - 1 for v in (a, b))
            drawn = (b[2] * b[3] / max(1, a[2] * a[3])) ** 0.5
            if inside and (d["scale"] > 1.15 and drawn < 0.95 or d["scale"] < 0.85 and drawn > 1.05):
                yield e["start"], f"{name(e)} | scale x{d['scale']:.2f}, but its boxes say x{drawn:.2f}"


@rule("comes twice without leaving, or leaves twice", "PICTURE2")
def _(t):
    steps = [e for e in t.of("appear", "vanish") if not e["data"].get("times") and e["data"].get("box")]
    for i, x in enumerate(steps):
        later = next((y for y in steps[i + 1 :] if same_place(x["data"]["box"], y["data"]["box"], 0.7)), None)
        if later and later["kind"] == x["kind"] and x["data"].get("colour") == later["data"].get("colour") and not t.crossed({"start": x["start"] - 3 * t.tick, "end": later["start"] + 3 * t.tick}, "cut", "transition"):
            yield later["start"], f"{name(x)} | {name(later)}"


@rule("moves on after its shot is over", "PICTURE2")
def _(t):
    for e in t.of("move", "camera"):
        for cut in t.crossed(e):
            if cut["start"] - e["start"] > 2 * e.get("err", 0) and e["end"] - cut["start"] > 2 * e.get("err", 0):
                yield e["start"], f"{name(e)} | hard cut at {clock(cut['start'])}"
                break


@rule("hard cut and another join at the same place", "PICTURE2")
def _(t):
    for join in t.of("transition"):
        for cut in t.crossed({"start": join["start"] - 4 * t.tick, "end": join["end"]}):
            yield cut["start"], f"{name(join)} | hard cut at {clock(cut['start'])}"


# Texts


@rule("leaves by a movement or a fade, and is there again", "TEXT")
def _(t):
    texts = t.of("text")
    for i, x in enumerate(texts):
        if x["data"].get("exit", "cut") in ("cut", "type"):
            continue
        for y in texts[i + 1 :]:
            if -2 * t.tick <= y["start"] - x["end"] < 700 and same_place(x["data"]["box"], y["data"]["box"], 0.4) and same_text(x, y):
                yield x["end"], f"{span(x)} “{x['data']['text'][:40]}” leaves by {x['data']['exit']} | {span(y)} “{y['data']['text'][:40]}” in the same place"
                break


@rule("one text told twice at the same time and place", "TEXT")
def _(t):
    for x, y in pairs(t.of("text")):
        a, b = plain(x["data"]["text"]), plain(y["data"]["text"])
        part = len(a) > 2 and len(b) > 2 and (a in b or b in a)
        if together(x, y) and (part or same_text(x, y)) and same_place(x["data"]["box"], y["data"]["box"], 0.25):
            yield max(x["start"], y["start"]), f"{span(x)} “{x['data']['text'][:40]}” | {span(y)} “{y['data']['text'][:40]}”"


@rule("one text told as two with hardly a gap", "TEXT")
def _(t):
    for x, y in pairs(t.of("text")):
        gap = y["start"] - x["end"]
        if -t.tick <= gap <= max(100, 2 * t.tick) and same_text(x, y) and same_place(x["data"]["box"], y["data"]["box"]) and not t.crossed({"start": x["end"] - 4 * t.tick, "end": y["start"] + 4 * t.tick}):
            yield y["start"], f"{span(x)} “{x['data']['text'][:40]}” | {span(y)} “{y['data']['text'][:40]}”"


@rule("one text that stands over a cut told as two", "TEXT")
def _(t):
    cuts = [c["start"] for c in t.of("cut")]
    for x, y in pairs(t.of("text")):
        gap = y["start"] - x["end"]
        if -t.tick <= gap <= 2 * t.tick and any(abs(c - y["start"]) <= 2 * t.tick for c in cuts) and same_text(x, y) and same_place(x["data"]["box"], y["data"]["box"]):
            yield y["start"], f"{span(x)} “{x['data']['text'][:40]}” | {span(y)} “{y['data']['text'][:40]}”, cut between"


@rule("print in the scene that stays over a cut to another view", "TEXT")
def _(t):
    for e in t.of("text"):
        if e["data"].get("role") == "scene" and (cuts := [c for c in t.crossed(e) if not c["data"].get("jump_cut")]):
            yield e["start"], f"{span(e)} “{e['data']['text'][:40]}” is print in the scene | hard cut at {clock(cuts[0]['start'])}"


@rule("one text with two roles", "TEXT")
def _(t):
    told = set()
    for x, y in pairs(t.of("text")):
        roles = {x["data"].get("role"), y["data"].get("role")}
        key = (plain(x["data"]["text"]), *sorted(map(str, roles)))
        if len(roles) == 2 and key not in told and same_text(x, y) and same_place(x["data"]["box"], y["data"]["box"]):
            told.add(key)
            yield y["start"], f"{span(x)} “{x['data']['text'][:40]}”, {x['data'].get('role')} | {span(y)} “{y['data']['text'][:40]}”, {y['data'].get('role')}"


@rule("a number that runs, but is no number or does not change", "TEXT")
def _(t):
    for e in t.of("text"):
        if counts := e["data"].get("counts"):
            ends = [str(counts.get(k, "")) for k in ("from", "to")]
            number = [re.fullmatch(r"[^\d]{0,4}\d+(?:[.,:]\d+){0,3}[^\d]{0,4}", v) for v in ends]
            if ends[0] == ends[1] or not all(number):
                yield e["start"], f"{span(e)} “{e['data']['text'][:40]}” | runs from {ends[0]} to {ends[1]}"


@rule("letters higher than the line they are in", "TEXT")
def _(t):
    for e in t.of("text"):
        if e["data"].get("height", 0) > 1.3 * e["data"]["box"][3] and e["data"]["box"][3] < e["data"]["box"][2]:
            yield e["start"], f"{span(e)} “{e['data']['text'][:40]}” letters {e['data']['height']} px high | its box is {e['data']['box'][3]:.0f} px high"


@rule("text outside the picture", "TEXT")
def _(t):
    for e in t.of("text"):
        x, y, w, h = e["data"]["box"]
        if x >= t.source["width"] or y >= t.source["height"] or x + w <= 0 or y + h <= 0:
            yield e["start"], f"{span(e)} “{e['data']['text'][:40]}” | its box {[round(v) for v in e['data']['box']]} lies outside"


# Sound


@rule("silence, and a sound in it", "SOUND")
def _(t):
    for quiet in t.of("silence"):
        for e in t.of("word", "effect", "beat"):
            inside = quiet["start"] + 60 < e["start"] and e["end"] < quiet["end"] - 60 + (e["kind"] == "beat")
            if inside or together(quiet, e) and e["kind"] != "beat":
                yield e["start"], f"{span(quiet)} silence | {name(e)}"
                break


@rule("nothing on screen to match, but the picture changes right there", "SOUND")
def _(t):
    for key in t.sync.get("unpaired_sounds", []):
        sound = t.by_id.get(key)
        if not sound or sound.get("conf", 1) < UNSURE:
            continue
        at = sound["data"].get("peak" if sound["data"].get("shape") == "whoosh" else "onset", sound["start"])
        for e in t.of("cut", "flash", "appear", "text", "move", "transition"):
            if e["kind"] == "text" and e["data"].get("role") == "scene":
                continue
            moment = min((e["start"], e["end"]) if e["kind"] == "move" else (e["start"],), key=lambda ms: abs(ms - at))
            if abs(moment - at) <= 80:
                yield at, f"{name(sound)}: nothing on screen | {name(e)}"
                break


@rule("two sounds at the same moment", "SOUND")
def _(t):
    for x, y in pairs(t.of("effect")):
        if abs(x["start"] - y["start"]) <= 30 and abs(x["data"].get("peak", x["start"]) - y["data"].get("peak", y["start"])) <= 30:
            yield x["start"], f"{name(x)} | {name(y)}"


@rule("music pulled down where there is no music", "SOUND")
def _(t):
    music = t.of("music")
    for duck in t.of("duck"):
        if sum(max(0, shared(duck, m)) for m in music) < 0.5 * (duck["end"] - duck["start"]):
            yield duck["start"], f"{name(duck)} | music {', '.join(span(m) for m in music) or 'none'}"


@rule("the gap to the picture does not fit the two times", "SOUND")
def _(t):
    for link in t.timeline.get("links", []):
        sound, seen = t.by_id.get(link["sound"]), t.by_id.get(link["picture"])
        if not sound or not seen or sound["kind"] != "effect":
            continue
        at = {"onset": sound["data"].get("onset", sound["start"]), "peak": sound["data"].get("peak", sound["start"]), "end": sound["end"]}[link["point"]]
        moments = [seen["start"], seen["end"], (seen["start"] + seen["end"]) / 2, seen["data"].get("peak", seen["start"])]
        if min(abs(at - m - link["offset"]) for m in moments) > 40:
            yield at, f"{name(sound)} {link['offset']:+.0f} ms from | {name(seen)}"


# Music


@rule("drop that is quieter than what came before", "MUSIC")
def _(t):
    parts = t.of("section")
    for before, now in zip(parts, parts[1:]):
        if now["data"].get("label") == "drop" and now["data"].get("level", 0) < before["data"].get("level", 0) - 1:
            yield now["start"], f"{clock(now['start'])} drop, {now['data']['level']:+.0f} dB | {clock(before['start'])} {before['data'].get('label') or 'part'}, {before['data']['level']:+.0f} dB"


@rule("build that leads to something quieter", "MUSIC")
def _(t):
    parts = t.of("section")
    for now, after in zip(parts, parts[1:]):
        if now["data"].get("label") == "build" and after["data"].get("level", 0) < now["data"].get("level", 0) - 1:
            yield now["start"], f"{clock(now['start'])} build, {now['data']['level']:+.0f} dB | {clock(after['start'])} {after['data'].get('label') or 'part'}, {after['data']['level']:+.0f} dB"


@rule("intro that is not first, outro that is not last", "MUSIC")
def _(t):
    for music in t.of("music"):
        parts = [s for s in t.of("section") if shared(s, music) > 0]
        for k, part in enumerate(parts):
            if part["data"].get("label") == "intro" and k or part["data"].get("label") == "outro" and k < len(parts) - 1:
                yield part["start"], f"{span(part)} {part['data']['label']} | part {k + 1} of {len(parts)} of the music {span(music)}"


@rule("even level, but its parts are far apart", "MUSIC")
def _(t):
    for music in t.of("music"):
        levels = [s["data"].get("level", 0) for s in t.of("section") if shared(s, music) > 2000]
        if "even level" in str(music["data"].get("character")) and len(levels) > 1 and max(levels) - min(levels) > 8:
            yield music["start"], f"{span(music)} music, even level | parts from {min(levels):+.0f} to {max(levels):+.0f} dB"


@rule("no clear hits, but beats that are sure", "MUSIC")
def _(t):
    for music in t.of("music"):
        beats = [b for b in t.of("beat") if music["start"] <= b["start"] <= music["end"]]
        if "no clear hits" in str(music["data"].get("character")) and len(beats) > 3:
            yield music["start"], f"{span(music)} music, no clear hits | {len(beats)} beats, {music['data'].get('tempo')} BPM"


@rule("beats or parts where there is no music", "MUSIC")
def _(t):
    music = [e for e in t.timeline["events"] if e["kind"] == "music"]  # music that is unsure is music
    lost = [e for e in t.of("beat", "section") if not any(m["start"] - 600 <= e["start"] <= m["end"] + 600 for m in music)]
    if lost:
        yield lost[0]["start"], f"{len(lost)} beats or parts, first {clock(lost[0]['start'])} | music {', '.join(span(m) for m in music) or 'none'}"


@rule("tempo and beats do not fit", "MUSIC")
def _(t):
    for music in t.of("music"):
        beats = [b["start"] for b in t.of("beat") if music["start"] - 50 <= b["start"] <= music["end"] + 50]
        gaps = [b - a for a, b in zip(beats, beats[1:])]
        if music["data"].get("tempo") and len(gaps) > 4 and not music["data"].get("tempo_range"):
            counted = 60000 / median(gaps)
            if abs(counted / music["data"]["tempo"] - 1) > 0.04:
                yield music["start"], f"{span(music)} {music['data']['tempo']:g} BPM | its beats come at {counted:.0f} a minute"


# Voices, people, how it is made


@rule("one voice says two words at once", "VOICE")
def _(t):
    last: dict[str, dict] = {}
    for word in t.of("word"):
        who = word["data"].get("speaker")
        if who in last and shared(last[who], word) > word.get("err", 20) + last[who].get("err", 20) + 40:
            yield word["start"], f"{name(last[who])} | {name(word)}, both {who}"
        last[who] = word


@rule("one sentence said by two voices", "VOICE")
def _(t):
    said = t.of("speech")
    for x, y in zip(said, said[1:]):
        a, b = x["data"], y["data"]
        open_ = not re.search(r"[.!?…।。？！:]['”\"]?$", a["text"].strip()) and b["text"][:1].islower()
        montage = t.crossed({"start": x["end"] - 300, "end": y["start"] + 300}, "cut", "transition")  # several people may finish one sentence
        if open_ and a.get("speaker") != b.get("speaker") and y["start"] - x["end"] < 600 and not montage:
            yield y["start"], f"{span(x)} {a['speaker']} “…{a['text'][-30:]}” | {span(y)} {b['speaker']} “{b['text'][:30]}…”"


@rule("nobody speaks or sings, but a sound is named a voice", "VOICE")
def _(t):
    if "Voice: no" in t.not_found:
        for e in t.of("effect", "ambience", "music"):
            voices = [x for x in e["data"].get("labels", []) if x[1] >= 0.5 and re.search(r"speech|sing|shout|choir|vocal|rap|convers|narrat|yell|chant", x[0], re.I)]
            if voices:
                yield e["start"], f"nobody speaks or sings | {name(e)}: {voices[0][0]}~{voices[0][1]:.2f}"
                break


@rule("a pause with a word in it", "VOICE")
def _(t):
    for pause in t.of("pause"):
        said = [w for w in t.of("word") if pause["start"] + 60 < (w["start"] + w["end"]) / 2 < pause["end"] - 60]
        if said:
            yield pause["start"], f"{span(pause)} pause | {name(said[0])}"


@rule("no faces, but people", "FACTS")
def _(t):
    shown = [s for s in t.shots if s["data"].get("faces") or s["data"].get("people")]
    if shown and "No faces" in t.not_found:
        yield shown[0]["start"], f"No faces | {shown[0]['id']}: {shown[0]['data'].get('faces')} faces"


@rule("one person twice in one picture", "FACTS")
def _(t):
    for s in t.shots:
        who = Counter(p["person"] for p in s["data"].get("people", []) if p.get("person"))
        if who and who.most_common(1)[0][1] > 1:
            yield s["start"], f"{s['id']}: person {who.most_common(1)[0][0]} | {who.most_common(1)[0][1]} times in the same shot"


@rule("one person or voice with two names", "FACTS")
def _(t):
    for key in ("person", "speaker"):
        known: dict = {}
        for e in t.of("name"):
            d = e["data"]
            if d.get("sure") and d.get(key):
                first = known.setdefault(d[key], e)
                if not same_text({"data": {"text": first["data"]["name"]}}, {"data": {"text": d["name"]}}):
                    yield e["start"], f"{key} {d[key]} is “{first['data']['name']}” | and “{d['name']}”"


@rule("size of the shot does not fit the face", "FACTS")
def _(t):
    for s in t.shots:
        faces = [p["box"][3] / t.source["height"] for p in s["data"].get("people", [])]
        size = s["data"].get("size", "")
        if faces and ("close-up" in size and "medium" not in size and max(faces) < 0.15 or "long shot" in size and "medium" not in size and max(faces) > 0.25):
            yield s["start"], f"{s['id']} {size} | its largest face takes {max(faces):.0%} of the height"


@rule("one view, drawn in one shot and filmed in another", "FACTS")
def _(t):
    views = defaultdict(dict)
    for s in t.shots:
        if s["data"].get("made"):
            views[s["data"].get("setup")].setdefault(s["data"]["made"], s)
    for made in views.values():
        if "graphics" in made and "scene" in made:
            one, two = made["graphics"], made["scene"]
            yield two["start"], f"{one['id']} drawn or rendered | {two['id']}, the same view, a scene"


# The words of the brief


@rule("shots, cuts and joins do not add up", "READER")
def _(t):
    if found := re.search(r"(\d+) shots? \((\d+) hard cuts?, (\d+) other joins?\)", t.brief):
        shots, cuts, joins = map(int, found.groups())
        if shots != cuts + joins + 1:
            yield 0, f"{shots} shots | {cuts} hard cuts and {joins} other joins make {cuts + joins + 1}"


@rule("the beat line counts fewer cuts than there are, without saying so", "READER")
def _(t):
    cuts, beat = re.search(r"\((\d+) hard cuts?", t.brief), re.search(r"^- Beat: (.*?of (\d+) hard cuts?[^.]*)", t.brief, re.M)
    if cuts and beat and int(beat[2]) < int(cuts[1]) and not re.search(r"while|during|where|in the music", beat[1]):
        yield 0, f"{cuts[1]} hard cuts | Beat: {beat[1][:70]}"


@rule("mean by thirds of the video is by thirds of the list", "READER")
def _(t):
    if found := re.search(r"Mean by thirds of the video: ([\d.]+), ([\d.]+), ([\d.]+) s", t.brief):
        told, true = [float(v) for v in found.groups()], []
        for k in range(3):
            own = [s["end"] - s["start"] for s in t.shots if k / 3 <= s["start"] / t.length < (k + 1) / 3]
            true.append(sum(own) / len(own) / 1000 if own else 0)
        if max(abs(a - b) for a, b in zip(told, true)) > 0.1 * max(told):
            yield 0, f"{' '.join(f'{v:.2f}' for v in told)} s | shots that begin in each third last {' '.join(f'{v:.2f}' if v else 'none' for v in true)} s"


def check(timeline: dict, brief: str) -> list[tuple[str, str, float, str]]:
    """(kind, owner, ms, the two statements) for everything that cannot be true together."""
    told = Told(timeline, brief)
    return [(kind, owner, at, text) for kind, owner, find in RULES for at, text in find(told)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("packs", type=Path, nargs="+")
    parser.add_argument("--again", action="store_true")
    parser.add_argument("--show")
    parser.add_argument("--most", type=int, default=5)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    folders = [p for given in args.packs for p in ([given] if (given / "timeline.json").is_file() else sorted(given.glob("*.pavfmt")))]
    found = {}
    for folder in folders:
        timeline = json.loads((folder / "timeline.json").read_text("utf-8"))
        text = render(timeline, []) if args.again else (folder / "brief.md").read_text("utf-8")
        found[f"{folder.parent.name}/{folder.name.split('.')[0]}"] = check(timeline, text)
    if not found:
        raise SystemExit("No packs there.")
    total, owners = Counter(f[0] for row in found.values() for f in row), {kind: owner for kind, owner, _ in RULES}
    packs = Counter(kind for row in found.values() for kind in {f[0] for f in row})
    print(f"{sum(packs.values()) / len(found):.2f} kinds of contradiction a pack: the number to bring down.")  # one cause may give a hundred finds
    print(f"{sum(total.values())} finds in {len(found)} packs. {sum(not row for row in found.values())} packs have none.")
    print(f"{'kind':68} {'helper':9} finds packs")
    for kind, n in packs.most_common():
        print(f"{kind:68} {owners[kind]:9} {total[kind]:5} {n:5}")
    print("by pack: " + ", ".join(f"{name} {len(row)}" for name, row in sorted(found.items(), key=lambda p: -len(p[1])) if row))
    for kind in [k for k, _, _ in RULES if args.show and (args.show == "all" or args.show in k)]:
        rows = [(name, at, text) for name, row in found.items() for k, _, at, text in row if k == kind]
        if rows:
            print(f"\n{kind} ({owners[kind]})")
            print("\n".join(f"  {name} {clock(at)}: {text}" for name, at, text in rows[: args.most]) + (f"\n  and {len(rows) - args.most} more" if len(rows) > args.most else ""))
    if args.json:
        args.json.write_text(json.dumps({name: [list(f) for f in row] for name, row in found.items()}, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main()
