"""How sound and picture line up. Works on finished events only, so it can be rerun after a correction.

Offsets are sound time minus picture time: negative means the sound comes first.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import defaultdict
from math import exp, lgamma, log
from statistics import median

import numpy as np

from .brief import UNSURE
from .core import Event
from .finish import SAME, blocks

REACH = 300.0  # ms around a sound in which the picture is looked at
NEAR = 150  # ms, the furthest a sound may sit from the picture event it belongs to: further away 1 link in 5 was right, nearer 7 in 10
SPILL = 1500  # ms, the furthest a new voice may sit from its cut and still be a J-cut or an L-cut

# The part of each sound that an editor lines up with the picture.
POINT = {"whoosh": "peak", "riser": "end"}

# How natural it is for a sound to belong to a picture event. 0 is most natural, in units of REACH.
UNLIKELY = {
    "whoosh": {"transition": 0, "cut": 0, "peak": 0, "zoom": 0, "appear": 0.15, "stop": 0.3, "change": 0.3},
    "riser": {"cut": 0, "transition": 0, "flash": 0, "appear": 0.15, "stop": 0.3},
    "impact": {"stop": 0, "cut": 0, "flash": 0, "appear": 0.05, "zoom": 0.05, "transition": 0.1},
    "click": {"click": 0, "change": 0, "appear": 0, "stop": 0.05, "cut": 0.15},
    "pop": {"appear": 0, "change": 0.05, "cut": 0.15, "stop": 0.1},
}


def anchors(events: list[Event]) -> list[tuple[float, str, Event]]:
    """Every picture moment a sound could belong to: (ms, what happens there, event)."""
    found = []
    for e in events:
        if e.start < 50 and e.kind in ("text", "appear", "change"):  # it was there when the video began
            continue
        if e.kind in ("cut", "flash", "appear", "change") and e.err < REACH / 2:  # what begins this vaguely lines up with nothing
            found.append((e.start, e.kind, e))
        elif e.kind == "text":
            if e.data.get("role") != "scene":  # filmed print does not arrive, the camera finds it
                found.append((e.start, "appear", e))
        elif e.kind == "transition":
            found.append(((e.start + e.end) / 2, "transition", e))
        elif e.kind == "camera" and e.end - e.start < 1000 and e.data.get("move", "").startswith("zoom"):
            found.append((e.start, "zoom", e))
        elif e.kind == "move":
            if "peak" in e.data:
                found.append((e.data["peak"], "peak", e))
            found.append((e.end, "stop", e))
    return sorted(found, key=lambda a: a[0])


def pair_effects(events: list[Event], length: float) -> list[dict]:
    """Give each sure sound effect the sure picture event it most likely belongs to, with the runners-up."""
    moments = [*anchors(events), *((e.start, "click", e) for e in events if e.kind == "click")]
    moments = sorted((m for m in moments if m[2].conf >= UNSURE), key=lambda m: m[0])
    times = [m[0] for m in moments]
    crowd = len(set(np.round(times, -1))) / max(length, 1)
    links = []
    for sound in (e for e in events if e.kind == "effect" and e.conf >= UNSURE):
        shape = sound.data.get("shape", "other")
        point = POINT.get(shape, "onset")
        at = sound.data.get(point, sound.end if point == "end" else sound.start)
        if row := sound.data.get("strokes"):
            at = min(row, key=lambda ms: min((abs(ms - t) for t in times), default=0))
        taste = UNLIKELY.get(shape, {})
        rated = []
        for i in range(bisect_left(times, at - REACH), len(moments)):
            when, what, event = moments[i]
            if when > at + REACH:
                break
            rated.append((abs(at - when) / REACH + taste.get(what, 0.2), at - when, what, event))
        if not rated:
            continue
        rated.sort(key=lambda r: r[0])
        cost, offset, what, event = rated[0]
        if abs(offset) > NEAR:
            continue
        others = [r for r in rated[1:] if r[0] < cost + 0.2 and abs(r[1] - offset) > 1]
        by_luck = 1 - np.exp(-crowd * 2 * abs(offset))
        links.append(
            {
                "sound": sound.id,
                "picture": event.id,
                "moment": what,
                "point": point,
                "offset": round(offset),
                "conf": round(float((1 - by_luck) * (0.6 if others else 1)), 2),
                "also": [{"picture": r[3].id, "moment": r[2], "offset": round(r[1])} for r in others[:3]],
            }
        )
    return links


def luck(of: int, hits: int, chance: float) -> float:
    """The chance of at least so many hits by accident. In logarithms, because an hour of video has thousands of texts."""
    if not hits or chance >= 1:
        return 1.0
    if chance <= 0:
        return 0.0
    ways = lambda k: lgamma(of + 1) - lgamma(k + 1) - lgamma(of - k + 1)
    return min(1.0, sum(exp(ways(k) + k * log(chance) + (of - k) * log(1 - chance)) for k in range(hits, of + 1)))


def beat_sync(events: list[Event], frame_ms: float) -> dict | None:
    """How cuts sit against the beat, and how likely that is to be luck."""
    found = against_beat(events, [e.start for e in events if e.kind == "cut"], frame_ms)
    return found and {"cuts": found.pop("times"), **found, "on_purpose": found["on_beat"] >= 3 and found["luck"] < 0.01}


def also_on_beat(events: list[Event], frame_ms: float) -> list[dict]:
    """What else in the picture keeps to the beat: zooms, flashes, things and texts that arrive. Only what luck does not explain."""
    cuts = np.array([e.start for e in events if e.kind in ("cut", "transition")] or [-1e9])
    moments = defaultdict(set)
    for when, what, _ in anchors(events):
        if what in ("zoom", "flash", "appear", "change", "peak") and np.abs(cuts - when).min() > 100:
            moments[what].add(round(when, -1))  # things that come together are one moment
    rows = [{"what": what, **found} for what, times in moments.items() if (found := against_beat(events, sorted(times), frame_ms))]
    return [r for r in rows if r["on_beat"] > 3 and r["luck"] * len(rows) < 0.01]


def against_beat(events: list[Event], moments: list[float], frame_ms: float) -> dict | None:
    """How many of the moments fall on a beat, how far off they are, and the chance of that many by accident."""
    beats, moments = np.array([e.start for e in events if e.kind == "beat"]), np.array(moments)
    if len(beats) < 4 or not len(moments):
        return None
    moments = moments[(moments > beats[0] - 200) & (moments < beats[-1] + 200)]
    if not len(moments):
        return None
    gaps = -(moments - beats[np.abs(moments[:, None] - beats).argmin(1)])
    near = max(1.5 * frame_ms, 45)
    hits = int((np.abs(gaps) <= near).sum())
    chance = min(1.0, 2 * near / float(np.median(np.diff(beats))))
    return {
        "times": len(moments),
        "on_beat": hits,
        "within_ms": round(near),
        "median_offset": round(float(np.median(gaps))),
        "luck": round(luck(len(moments), hits, chance), 4),
    }


def _plain(word: str) -> str:
    return re.sub(r"\W+", "", word.lower())


def caption_sync(events: list[Event]) -> dict | None:
    """How far the spoken word sits from its caption, over all words that can be matched. None when they do not agree on it."""
    spoken = sorted((e for e in events if e.kind == "word"), key=lambda e: e.start)
    starts = [e.start for e in spoken]
    gaps = []
    for text in (e for e in events if e.kind == "text" and e.data.get("role") == "caption"):
        written = text.data.get("words") or [{"text": w, "start": text.start} for w in text.data["text"].split()[:1]]
        for word in written:
            i = bisect_left(starts, word["start"] - 1000)
            while i < len(spoken) and starts[i] < word["start"] + 1000:
                if _plain(spoken[i].data["text"]) == _plain(word["text"]) != "":
                    gaps.append(starts[i] - word["start"])
                    break
                i += 1
    if len(gaps) < 3 or median(abs(g - median(gaps)) for g in gaps) > 200:
        return None
    return {"words": len(gaps), "median_offset": round(median(gaps)), "spread": round(float(np.percentile(np.abs(gaps), 90)))}


def cuts_and_voice(events: list[Event]) -> list[dict]:
    """What the voice does at each cut: silent, crossing it, or a new speaker arriving early or late."""
    talk = sorted((e for e in events if e.kind == "speech"), key=lambda e: e.start)
    words = sorted((e for e in events if e.kind == "word"), key=lambda e: e.start)
    turns = [after for before, after in zip(talk, talk[1:]) if before.data.get("speaker") != after.data.get("speaker")]
    arrive = np.array([t.start for t in turns])
    word, line = (np.array([(e.start, e.end) for e in rows]).reshape(-1, 2).T for rows in (words, talk))
    rows = []
    for cut in (e for e in events if e.kind == "cut"):
        row = {"cut": cut.id}
        turn = turns[np.abs(arrive - cut.start).argmin()] if turns else None
        if turn and 80 < abs(turn.start - cut.start) < SPILL:
            offset = round(turn.start - cut.start)
            row |= {"voice": "early" if offset < 0 else "late", "offset": offset, "speech": turn.id}
        said = np.flatnonzero((word[0] + 20 < cut.start) & (cut.start < word[1] - 20))
        if len(said):
            row["inside_word"] = words[said[0]].data["text"]
        elif ((line[0] < cut.start) & (cut.start < line[1])).any():
            row["between_words"] = True
        if len(row) > 1:
            rows.append(row)
    return rows


def pair_voices(rows: list[dict]) -> list[dict]:
    """A new speaker who starts before or after the cut to them, as links: early is a J-cut, late an L-cut."""
    return [
        {"sound": r["speech"], "picture": r["cut"], "moment": "cut", "point": "onset", "offset": r["offset"], "conf": 0.8, "also": []}
        for r in rows
        if "voice" in r
    ]


def habits(links: list[dict], events: list[Event]) -> list[dict]:
    """Pairings that repeat with a steady offset. One hit is an event, three alike are a choice."""
    shape = {e.id: e.data.get("shape", "other") for e in events if e.kind == "effect"}
    groups = defaultdict(list)
    for link in links:
        if link["moment"] != "click":  # its time was taken from the sound
            groups[shape[link["sound"]], link["moment"]].append(link["offset"])
    rows = []
    for (sound, moment), offsets in groups.items():
        middle = median(offsets)
        steady = [o for o in offsets if abs(o - middle) <= 50]
        if len(steady) >= 3 and len(steady) >= 0.6 * len(offsets):
            rows.append({"shape": sound, "moment": moment, "times": len(steady), "of": len(offsets), "offset": round(middle)})
    return sorted(rows, key=lambda r: -r["times"])


def still(scan, at: float) -> bool:
    """Whether nothing in the picture changes around a moment, measured or not."""
    a, b = np.searchsorted(scan.ms, (at - REACH, at + REACH))
    return b - a > 1 and float(np.ptp(blocks(scan.luma[a:b]), 0).max()) < SAME


def join(events: list[Event], length: float, frame_ms: float, scan=None) -> tuple[list[dict], dict]:
    """The links and how sound and picture go together. Without `scan` no sound is said to be without a picture."""
    links = pair_effects(events, length)
    voices = cuts_and_voice(events)
    sync = {
        "beats": beat_sync(events, frame_ms),
        "also_on_beat": also_on_beat(events, frame_ms),
        "captions": caption_sync(events),
        "voice_at_cuts": voices,
        "habits": habits(links, events),
        "unpaired_sounds": [e.id for e in events if e.kind == "effect" and e.conf >= UNSURE and e.id not in {l["sound"] for l in links} and scan is not None and still(scan, e.start)],
    }
    return links + pair_voices(voices), sync
