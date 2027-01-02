"""What several videos have in common, and where one more leaves it.

The video is the unit: whatever repeats inside one video is one witness, so a long one cannot outvote the rest.
A habit is something that goes together more often than luck explains, in video after video.
"""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations
from math import exp, log, sqrt
from pathlib import Path
from random import Random
from statistics import mean, median, stdev
from typing import NamedTuple

from .brief import Brief, colour, ease, many, shots_of, tell as tell_event
from .core import Event
from .links import POINT, anchors, luck
from .pack import Pack
from .times import told

ONE = 95  # of 100 groups of unrelated videos that lie further apart: then it is one style
REACH = 150  # ms, how close two things must be to go together
LUCK = 0.05  # how often a thing may look like a habit by accident
SHIFTS = [way * by for by in (430, 610, 790, 1010, 1270) for way in (-1, 1)]  # ms. Moved this far, only accidents still meet
SURE = [6.31, 2.92, 2.35, 2.13, 2.02, 1.94, 1.89, 1.86, 1.83]  # Student's t for 90%, by videos beyond the first
STAGE = {"Cutting": "shots", "Movement": "motion", "Text": "text", "Faces": "people", "Voice": "speech", "Music": "music", "Effects": "sound"}
SOUND = ("Voice", "Music", "Effects")


class Number(NamedTuple):
    """`near` is how far from the middle still counts as the same: a share of the value, or plain units if `scale` is None.
    `scale` is added before shares are taken, so that 0 and 1 a minute are close."""

    group: str
    label: str
    unit: str
    digits: int
    near: float
    scale: float | None = 0


NUMBERS = {
    "shot": Number("Cutting", "middle shot", " s", 2, 0.3),
    "long": Number("Cutting", "9 in 10 shots under", " s", 2, 0.4),
    "even": Number("Cutting", "shots within a quarter of the middle one", "%", 0, 15, None),
    "last": Number("Cutting", "last third of the shots against the first", "x", 2, 0.4),
    "wait": Number("Cutting", "longest wait for anything new", " s", 1, 0.4, 0.5),
    "hard": Number("Cutting", "straight cuts", "% of all joins", 0, 10, None),
    "jump": Number("Cutting", "jump cuts", "% of cuts", 0, 15, None),
    "join": Number("Cutting", "other joins last", " s", 2, 0.4),
    "still": Number("Movement", "shots with a still camera", "%", 0, 15, None),
    "zooms": Number("Movement", "shots with a zoom made in the edit", "%", 0, 15, None),
    "zoom": Number("Movement", "zoom", "x", 2, 0.05, None),
    "moves": Number("Movement", "things that move", " a minute", 0, 0.5, 2),
    "move": Number("Movement", "a move lasts", " s", 2, 0.4),
    "words": Number("Text", "words in a caption", "", 0, 0.35),
    "caption": Number("Text", "caption letters", "% of the short side high", 1, 0.2),
    "place": Number("Text", "captions at", "% of the height", 0, 6, None),
    "sync": Number("Text", "captions after the spoken word by", " ms", 0, 50, None),
    "titles": Number("Text", "titles and labels", " a minute", 0, 0.5, 2),
    "title": Number("Text", "title letters", "% of the short side high", 1, 0.3),
    "face": Number("Faces", "shots with a face", "%", 0, 15, None),
    "pace": Number("Voice", "words a minute", "", 0, 0.12),
    "talk": Number("Voice", "somebody talks", "% of the time", 0, 15, None),
    "duck": Number("Music", "music goes down under the voice by", " dB", 0, 4, None),
    "tempo": Number("Music", "tempo", " BPM", 0, 0.06),
    "music": Number("Music", "music", "% of the time", 0, 15, None),
    "loud": Number("Effects", "loudness", " LUFS", 1, 2, None),
    "effects": Number("Effects", "effects", " a minute", 0, 0.5, 2),
}
KINDS = {
    "joins": ("Cutting", "other joins"),
    "zoom_ease": ("Movement", "camera easing:"),
    "move_ease": ("Movement", "easing of things that move:"),
    "text_ease": ("Movement", "easing of texts that move:"),
    "captions": ("Text", "captions"),
    "colour": ("Text", "caption colour"),
    "newest": ("Text", "newest word"),
    "case": ("Text", "caption letters"),
    "caption_in": ("Text", "captions come in by"),
    "title_in": ("Text", "titles come in by"),
    "size": ("Faces", "faces mostly"),
    "voice": ("Voice", "voice"),
    "song": ("Music", "music"),
    "effect": ("Effects", "most used effect"),
}
THERE = {"Cutting": ("flash", "dissolve", "wipe", "push", "slide", "zoom", "whip", "iris", "morph"), "Movement": ("freeze", "speed change", "shake made in the edit")}
MOMENTS = {"cut": "a cut", "transition": "the middle of a slow join", "zoom": "the start of a zoom", "flash": "a flash", "appear": "something appearing"}
MOMENTS |= {"stop": "something stopping", "peak": "the fastest point of a move", "change": "a change on screen"}


class Meeting(NamedTuple):
    """How often one kind of thing met another in one video: `hits` of `of`, where luck gives each a `chance`."""

    of: int
    hits: int
    chance: float
    gap: float = 0
    share: float = 0  # of the other kind that was met

    @property
    def shown(self) -> bool:
        return luck(self.of, self.hits, self.chance) < LUCK

    @property
    def could(self) -> bool:
        return luck(self.of, self.of, self.chance) < LUCK


def gaps(times: list[float], others: list[float], reach: float) -> list[float]:
    """Each time minus the closest of the others, where one is within reach."""
    found = []
    for t in times:
        i = bisect_left(others, t)
        near = min(others[max(0, i - 1) : i + 1], key=lambda o: abs(t - o), default=float("inf"))
        found += [t - near] if abs(t - near) <= reach else []
    return found


def runs_at(t: float, events: list[dict], edge: float = 0) -> bool:
    """Is one of these, sorted by their start, going on at this moment, and for longer than `edge` on both sides?"""
    i = bisect_left(events, t - edge, key=lambda e: e["start"])
    return any(t + edge < e["end"] for e in events[max(0, i - 9) : i])


def accident(times: list[float], others: list[float], reach: float, length: float) -> float:
    """How likely one of the times meets the others by luck, judged by the room they take up and by moving the times a little."""
    covered = last = 0.0
    for o in others:
        covered += max(0, min(o + reach, length) - max(o - reach, last))
        last = max(last, o + reach)
    moved = mean(len(gaps([t + by for t in times], others, reach)) for by in SHIFTS) / len(times)
    return min(1, max(covered / length, moved))


class Video:
    """One video in numbers, kinds and meetings. What was not measured, or is not there, is left out."""

    def __init__(self, timeline: dict):
        self.source, self.numbers, self.kinds, self.meetings, self.things = timeline["source"], {}, {}, {}, Counter()
        self.name, self.length = self.source["file"], self.source["duration"]
        self.events = defaultdict(list)
        for e in sorted(timeline["events"], key=lambda e: e["start"]):
            self.events[e["kind"]].append(e)
        self.shots, self.sync, self.links = shots_of(timeline), timeline.get("sync") or {}, timeline.get("links", [])
        self.styles = Brief(timeline, [], 3, 0, float("inf")).styles
        measured = self.source.get("measured", STAGE.values())
        self.known = {group for group, stage in STAGE.items() if stage in measured and (self.source["sound"] or group not in SOUND)}
        for group in self.known:
            getattr(self, group.lower())()
        self.numbers = {name: float(value) for name, value in self.numbers.items() if value is not None}
        self.meet(timeline)

    def share(self, some: float, of: float) -> float | None:
        return 100 * some / of if of else None

    def a_minute(self, count: int) -> float:
        return count / self.length * 60_000

    def last(self, kind: str) -> list[float]:
        return [(e["end"] - e["start"]) / 1000 for e in self.events[kind]]

    def usual(self, values) -> str | None:
        """What most of them are, if there are enough to have a usual."""
        found = Counter(v for v in values if v).most_common(1)
        return found[0][0] if found and found[0][1] >= 2 else None

    def cutting(self) -> None:
        lengths = [(s["end"] - s["start"]) / 1000 for s in self.shots]
        cuts, joins = self.events["cut"], [e for e in self.events["transition"] if "fade" not in e["data"]["type"]]
        n = self.numbers
        if len(lengths) > 2:
            n["shot"], n["long"] = median(lengths), sorted(lengths)[(9 * len(lengths) - 1) // 10]
            n["even"] = self.share(sum(abs(x / n["shot"] - 1) <= 0.25 for x in lengths), len(lengths))
        if len(lengths) > 5:
            n["last"] = mean(lengths[-(len(lengths) // 3) :]) / mean(lengths[: len(lengths) // 3])
        new = sorted(e["start"] for kind in ("cut", "transition", "flash", "text", "appear", "change", "camera", "move", "effect", "speech", "word") for e in self.events[kind])
        n["wait"] = max(b - a for a, b in zip([0, *new], [*new, self.length])) / 1000
        black = [e for e in self.events["transition"] if e["data"]["type"] == "fade_in" and e["start"] > 1000]  # one join for the fade out and the fade in around it
        n["hard"] = self.share(len(cuts), len(cuts) + len(joins) + len(black))
        n["jump"] = self.share(sum(bool(e["data"].get("jump_cut")) for e in cuts), len(cuts))
        n["join"] = median((e["end"] - e["start"]) / 1000 for e in joins) if joins else None
        self.kinds["joins"] = self.usual(e["data"]["type"] for e in joins)
        self.things.update(e["data"]["type"].replace("_", " ") for e in self.events["transition"])
        self.things["flash"] = len(self.events["flash"])

    def movement(self) -> None:
        camera, moves, n = [e for e in self.events["camera"] if e["data"].get("made_by") != "camera"], self.events["move"], self.numbers
        zooms = [e for e in camera if e["data"]["move"].startswith("zoom") and e["data"].get("made_by") == "edit"]
        n["still"] = self.share(sum(s["data"].get("camera") in ("still", "sways") for s in self.shots), len(self.shots))
        n["zooms"] = self.share(sum(any(s["start"] <= z["start"] + 1 < s["end"] for z in zooms) for s in self.shots), len(self.shots))
        n["zoom"] = median(max(z["data"]["amount"], 1 / z["data"]["amount"]) for z in zooms) if zooms else None
        n["moves"], n["move"] = self.a_minute(len(moves)), median(self.last("move")) if moves else None
        named = lambda rows: (ease(e["data"]["ease"]) for e in rows if e["data"].get("ease", "too short to tell") != "too short to tell")
        texts = [e for e in moves if str(e["data"].get("what")).startswith("“")]
        self.kinds |= {"zoom_ease": self.usual(named(camera)), "text_ease": self.usual(named(texts))}
        self.kinds["move_ease"] = self.usual(named(e for e in moves if e not in texts))
        self.things |= {"freeze": len(self.events["freeze"]), "speed change": len(self.events["speed"])}
        self.things["shake made in the edit"] = sum(e["data"]["move"] == "shake" and e["data"].get("made_by") == "edit" for e in camera)

    def text(self) -> None:
        texts, side, n = [e["data"] for e in self.events["text"]], min(self.source["width"], self.source["height"]) / 100, self.numbers
        captions, titles = ([d for d in texts if d.get("role") in roles] for roles in (("caption",), ("title", "label")))
        look, title = self.styles.get("caption", {}), self.styles.get("title", {})
        n["words"], n["titles"] = look.get("words"), self.a_minute(len(titles))
        n["caption"], n["title"] = (s["height"] / side if "height" in s else None for s in (look, title))
        middles = [d["box"][1] + d["box"][3] / 2 for d in captions if "box" in d]
        n["place"] = 100 * median(middles) / self.source["height"] if look and middles else None
        n["sync"] = -self.sync["captions"]["median_offset"] if look and self.sync.get("captions") else None
        self.kinds |= {"captions": "yes" if look else "none", "colour": look.get("colour"), "newest": look.get("highlight")}
        self.kinds["case"] = ("capitals" if sum(d["text"].isupper() for d in captions) > len(captions) / 2 else "capitals and small") if look else None
        self.kinds |= {name: self.usual(d.get("enter") for d in rows) for name, rows in (("caption_in", captions), ("title_in", titles))}

    def faces(self) -> None:
        self.numbers["face"] = self.share(sum(bool(s["data"].get("faces")) for s in self.shots), len(self.shots))
        self.kinds["size"] = self.usual(s["data"].get("size") for s in self.shots)

    def voice(self) -> None:
        said = self.events["speech"]
        self.kinds["voice"] = "yes" if said else "none"
        paces = [e["data"]["wpm"] for e in said if e["data"].get("wpm")]
        self.numbers |= {"pace": median(paces) if paces else None, "talk": 100 * sum(self.last("speech")) * 1000 / self.length if said else None}

    def music(self) -> None:
        music = self.events["music"]
        self.kinds["song"] = "yes" if music else "none"
        tempos = [(e["end"] - e["start"], e["data"]["tempo"]) for e in music if e["data"].get("tempo")]
        self.numbers |= {"tempo": max(tempos)[1] if tempos else None, "music": 100 * sum(self.last("music")) * 1000 / self.length if music else None}
        self.numbers["duck"] = median(e["data"]["depth"] for e in self.events["duck"]) if self.events["duck"] else None

    def effects(self) -> None:
        shapes = [e["data"].get("shape", "other") for e in self.events["effect"]]
        self.numbers |= {"effects": self.a_minute(len(shapes)), "loud": next((e["data"].get("lufs") for e in self.events["loudness"]), None)}
        self.kinds["effect"] = self.usual(s for s in shapes if s != "other")
        self.things.update(s for s in shapes if s != "other")

    def meet(self, timeline: dict) -> None:
        """Everything that could be a habit here."""
        cuts, beats, talk = ([e["start"] for e in self.events[kind]] for kind in ("cut", "beat", "speech"))
        texts = sorted({round(e["start"], 1) for e in self.events["text"] if e["data"].get("role") != "scene"})
        near = max(1.5 * 1000 / self.source["fps"], 45)
        for name, times, others, reach in (
            ("cuts on the beat", [t for t in cuts if beats and beats[0] - 200 < t < beats[-1] + 200], beats, near),
            ("texts that arrive on the beat", texts, beats, near),
            ("texts that arrive with a cut", texts, cuts, REACH),
            ("sentences that start with a cut", talk, cuts, 2 * REACH),
        ):
            if times and others:
                found = gaps(times, others, reach)
                self.meetings[name] = Meeting(len(times), len(found), accident(times, others, reach, self.length), median(found or [0]))
        inside = [t for t in cuts if runs_at(t, self.events["speech"])]
        if inside and self.events["word"]:
            spoken = sum(max(0, w["end"] - w["start"] - 40) for w in self.events["word"]) / 1000 / sum(self.last("speech"))
            cut_off = sum(runs_at(t, self.events["word"], 20) for t in inside)
            self.meetings["cuts between words, not inside one"] = Meeting(len(inside), len(inside) - cut_off, max(0, 1 - spoken))
        moments, shapes = defaultdict(list), defaultdict(dict)
        for at, what, _ in anchors([Event(**e) for e in timeline["events"]]):
            moments[what].append(at)
        for e in self.events["effect"]:
            shape, point = e["data"].get("shape", "other"), POINT.get(e["data"].get("shape"), "onset")
            shapes[shape][e["id"]] = e["data"].get(point, e["end"] if point == "end" else e["start"])
        for shape, sounds in shapes.items():
            for moment, times in moments.items():
                met = [link for link in self.links if link["sound"] in sounds and link["moment"] == moment and abs(link["offset"]) <= REACH]
                share = len({link["picture"] for link in met}) / len(times)
                chance = accident(list(sounds.values()), times, REACH, self.length)
                self.meetings[shape, moment] = Meeting(len(sounds), len(met), chance, median([link["offset"] for link in met] or [0]), share)


# Many videos


def flat(name: str, value: float) -> float:
    """On this scale equal steps look equally big."""
    scale = NUMBERS[name].scale
    return value if scale is None else log(max(value + scale, 1e-6))


def width(name: str) -> float:
    number = NUMBERS[name]
    return number.near if number.scale is None else log(1 + number.near)


class Trait(NamedTuple):
    name: str
    values: dict[int, float]  # by place of the video
    middle: float
    holds: int  # videos near the middle
    of: int  # videos where it was measured

    @property
    def steady(self) -> bool:
        return self.holds > 1 and self.of - self.holds <= self.of // 4

    @property
    def told(self) -> str:
        n = NUMBERS[self.name]
        low, high = (f"{v:.{n.digits}f}" for v in (min(self.values.values()), max(self.values.values())))
        return f"{n.label} {self.middle:.{n.digits}f}{n.unit}" + (f" ({low} to {high})" if low != high else "")

    @property
    def free(self) -> str:
        """The same where it is no target. Without its middle: that would be read as what they share."""
        n = NUMBERS[self.name]
        low, high = (f"{v:.{n.digits}f}" for v in (min(self.values.values()), max(self.values.values())))
        return f"{n.label} {low} to {high}{n.unit}" if low != high else self.told

    @property
    def absent(self) -> bool:
        return not any(self.values.values())


def traits(videos: list[Video]) -> list[Trait]:
    rows = []
    for name, number in NUMBERS.items():
        values = {i: v.numbers[name] for i, v in enumerate(videos) if name in v.numbers}
        if len(values) > 1:
            middle = median(values.values())
            holds = sum(abs(flat(name, v) - flat(name, middle)) <= width(name) + 1e-9 for v in values.values())
            rows.append(Trait(name, values, middle, holds, sum(number.group in v.known for v in videos)))
    return rows


def kinds(videos: list[Video]) -> list[tuple[str, str, int, int]]:
    """(name, what most have, how many have it, of how many) for everything that is not a number."""
    rows = []
    for name, (group, _) in KINDS.items():
        found = Counter(v.kinds[name] for v in videos if v.kinds.get(name))
        if found and found.most_common(1)[0][1] > 1:
            rows.append((name, *found.most_common(1)[0], sum(group in v.known for v in videos)))
    return rows


def expected(trait: Trait) -> tuple[float, float]:
    """Where 9 in 10 further videos of this style should fall. The fewer there are to learn from, the wider."""
    values = [flat(trait.name, v) for v in trait.values.values()]
    n, middle = len(values), mean(values)
    reach = SURE[min(n - 2, len(SURE) - 1)] * max(stdev(values), width(trait.name) / 2) * sqrt(1 + 1 / n)
    ends, scale = (middle - reach, middle + reach), NUMBERS[trait.name].scale
    return ends if scale is None else tuple(exp(e) - scale for e in ends)


def outside(videos: list[Video], one: Video) -> tuple[list[tuple[float, Trait]], int]:
    """The numbers of one video that leave the style, furthest first, and how many were compared."""
    rows, compared = [], 0
    for trait in traits(videos):
        if (value := one.numbers.get(trait.name)) is None:
            continue
        compared += 1
        low, value, high = (round(v, NUMBERS[trait.name].digits) for v in (expected(trait)[0], value, expected(trait)[1]))
        if not low <= value <= high:
            rows.append((abs(flat(trait.name, value) - flat(trait.name, trait.middle)) / width(trait.name), trait))
    return sorted(rows, key=lambda r: -r[0]), compared


def split(videos: list[Video]) -> tuple[list[int], list[str]] | None:
    """Two styles in one pile: enough different sides of the videos part them in the same two groups."""
    n, votes = len(videos), defaultdict(lambda: defaultdict(list))
    everyone = frozenset(range(n))
    for trait in traits(videos):
        order = sorted(trait.values, key=trait.values.get)
        at = [flat(trait.name, trait.values[i]) for i in order]
        for k in range(2, n - 1) if len(order) == n else ():
            if at[k] - at[k - 1] > max(2 * width(trait.name), at[k - 1] - at[0], at[-1] - at[k]):
                side = frozenset(order[:k])
                votes[side if 0 in side else everyone - side][NUMBERS[trait.name].group].append(trait.name)
    for name, (group, _) in KINDS.items():
        found = defaultdict(set)
        for i, v in enumerate(videos):
            found[v.kinds.get(name)].add(i)
        if len(found) == 2 and None not in found and min(map(len, found.values())) > 1:
            there = "none" in found  # no voice means no captions either, so all that is or is not there counts once
            votes[frozenset(next(side for side in found.values() if 0 in side))]["" if there else group].append(name)
    side, by = max(votes.items(), key=lambda vote: len(vote[1]), default=(None, {}))
    return (sorted(side), [name for names in by.values() for name in names]) if len(by) >= (4 if n < 5 else 3) else None


def habits(videos: list[Video]) -> tuple[list, list]:
    """Meetings that luck does not explain: those of enough videos to be a habit, and those of fewer."""
    rows = []
    for name in dict.fromkeys(name for v in videos for name in v.meetings):
        could = [m for v in videos if (m := v.meetings.get(name)) and m.could]
        rows.append((name, [m for m in could if m.shown], could))
    tried = sum(len(could) > 2 for _, _, could in rows)
    sure = lambda shown, could: len(shown) > 2 and len(shown) > len(could) / 2 and tried * luck(len(could), len(shown), LUCK) < LUCK
    rows = sorted((r for r in rows if r[1]), key=lambda r: -len(r[1]) * mean(m.hits / m.of - m.chance for m in r[1]))
    some = lambda shown, could: len(shown) > 1 and len(shown) > len(could) / 2 and luck(len(could), len(shown), LUCK) < LUCK
    return [r for r in rows if sure(*r[1:])], [r for r in rows if not sure(*r[1:]) and some(*r[1:])]


def tell(name, met: list[Meeting]) -> str:
    """Every video counts the same here too, however many cuts or sounds it has."""
    shares = [100 * m.hits / m.of for m in met]
    counts = f"{median(shares):.0f}%" + (f" ({min(shares):.0f} to {max(shares):.0f})" if min(shares) < max(shares) else "") + f", luck would give {100 * median(m.chance for m in met):.0f}%"
    if isinstance(name, str):
        return f"{name}: {counts}"
    gap = median(m.gap for m in met if m.hits)
    where = "on" if abs(gap) < 17 else f"{abs(gap):.0f} ms {'after' if gap > 0 else 'before'}"
    share = median(m.share for m in met)
    return f"{'sound' if name[0] == 'other' else name[0]} {where} {MOMENTS[name[1]]}: {counts}" + (f"; {share:.0%} of those moments have one" if share < 1 else "")


def by_group(rows: list[tuple[str, str]]) -> list[str]:
    groups = defaultdict(list)
    for group, text in rows:
        groups[group].append(text)
    return [f"- {group}: {'; '.join(groups[group])}" for group in STAGE if group in groups]


# Against unrelated videos: what everybody does is no style


class Stranger(NamedTuple):
    """An unrelated video as far as a style goes. `habits`: whether each thing that could be one goes together there more often than luck explains."""

    numbers: dict[str, float]
    kinds: dict[str, str]
    things: list[str]
    habits: dict[str, bool]


@cache
def strangers() -> list[Stranger]:
    """Made by evals/strangers.py from videos of many kinds."""
    return [Stranger(*row) for row in json.loads(Path(__file__).with_name("strangers.json").read_text("utf-8"))]


@cache
def among(name: str) -> list[float]:
    return sorted(s.numbers[name] for s in strangers() if name in s.numbers)


def rank(name: str, value: float) -> float:
    """The share of unrelated videos in which this number is smaller."""
    others = among(name)
    return (bisect_left(others, value) + bisect_right(others, value)) / 2 / len(others) if others else 0.5


def spread(videos: list) -> float:
    """How far apart videos lie, from 0, over all that is known of two or more of them. Steps count by how many unrelated videos lie between."""
    rows = []
    for name in NUMBERS:
        at = [rank(name, v.numbers[name]) for v in videos if name in v.numbers]
        if len(at) > 1:
            rows.append(mean(abs(r - median(at)) for r in at) * len(at) / (len(at) - 1))
    for name in KINDS:
        found = [v.kinds[name] for v in videos if v.kinds.get(name)]
        if len(found) > 1:
            pairs = list(combinations(found, 2))
            rows.append(sum(one != two for one, two in pairs) / len(pairs) / 2)
    return mean(rows) if rows else 1


def distance(videos: list[Video], one) -> float:
    """How far one more video lies from the middle of these, over all that is known of it and of two or more of them."""
    rows = []
    for name in NUMBERS:
        at = [rank(name, v.numbers[name]) for v in videos if name in v.numbers]
        if len(at) > 1 and name in one.numbers:
            rows.append(abs(rank(name, one.numbers[name]) - median(at)))
    for name in KINDS:
        found = [v.kinds[name] for v in videos if v.kinds.get(name)]
        if len(found) > 1 and one.kinds.get(name):
            rows.append(sum(one.kinds[name] != value for value in found) / len(found) / 2)
    return mean(rows) if rows else 1


def closeness(videos: list[Video]) -> int:
    """How many of 100 groups of as many unrelated videos lie further apart than these."""
    own, draw = spread(videos), Random(1)
    return round(mean(spread(draw.sample(strangers(), min(len(videos), 20))) > own for _ in range(200)) * 100)


def key(name) -> str:
    return name if isinstance(name, str) else " ".join(name)


def rare(hits: int, of: int, name: str, has) -> tuple[bool, str]:
    """Whether `hits` of these `of` videos have something more often than unrelated ones do, and how many of those do. `has` tells it of one of them, None where it could not be."""
    found = [h for s in strangers() if (h := has(s)) is not None]
    share = (sum(found) + 1) / (len(found) + 2)
    return luck(of, hits, share) < 0.02, f"in {10 * sum(found) / max(len(found), 1):.0f} of 10 unrelated videos"


def facts(v: Video) -> str:
    """One video in a line: size, pace, what comes first, how it ends."""
    first = lambda kind: next((e["start"] for e in v.events[kind]), None)
    row = [told(v.length), f"{v.source['width']}x{v.source['height']}", many(len(v.shots), "shot") + (f", the middle one {v.numbers['shot']:.1f} s long" if "shot" in v.numbers else "")]
    row += [f"first cut at {told(cut)}"] if (cut := first("cut")) else []
    for group, kind, name in (("Voice", "speech", "words"), ("Music", "music", "music")):
        if group in v.known:
            row.append(f"no {name}" if (at := first(kind)) is None else f"{name} from {told(at)}")
    fades = any(e["data"]["type"] == "fade_out" and e["end"] > v.length - 2000 for e in v.events["transition"])
    row += ["ends with a fade out"] * fades + [f"at the end {text}" for e in v.events["ending"] if (text := tell_event(e))]
    return f"- {v.name}: {'; '.join(row)}"


def side(trait: Trait, n: int) -> str:
    """Where all videos of the group lie at one end of what unrelated videos have: which end, in words."""
    at = [rank(trait.name, v) for v in trait.values.values()]
    high = min(at) > 0.5
    tail = 1 - min(at) if high else max(at)
    if len(at) < n or 2 * tail ** len(at) > 0.02:
        return ""
    beyond = 10 * (rank(trait.name, trait.middle) if high else 1 - rank(trait.name, trait.middle))
    return f"{'more' if high else 'less'} than in {min(9, int(beyond))} of 10 unrelated videos"


def sheet(videos: list[Video]) -> str:
    n = len(videos)
    lines = [f"# Style of {n} videos", *map(facts, videos[:12]), *([f"- and {n - 12} more"] if n > 12 else []), ""]
    if parted := split(videos):
        side_a, why = parted
        sides = [[videos[i] for i in side_a], [v for i, v in enumerate(videos) if i not in side_a]]
        lines += ["**These look like two styles.** What parts them, group by group:"]
        for letter, group in zip("AB", sides):
            own = {t.name: t.told for t in traits(group)} | {name: f"{KINDS[name][1]} {value}" for name, value, *_ in kinds(group)}
            lines.append(f"- {letter}: {', '.join(v.name for v in group)}. {'; '.join(own[name] for name in why if name in own)}")
        return "\n".join([*lines, "", "A middle of both would be a style nobody used. Run `pavfmt style` on each group alone."])
    found, sorts, close = traits(videos), kinds(videos), closeness(videos)
    counted = f"{close} of 100 groups of {n} unrelated videos lie further apart"
    lines.append(f"**They have a style in common**: {counted}." if close >= ONE else f"They are somewhat alike, no more: {counted}." if close >= 80 else f"**This may not be one style**: only {counted}.")
    if n > 3 and len(odd := [i for i in range(n) if apart(videos, i)]) == 1:
        lines.append(f"{videos[odd[0]].name} is unlike the others. Leave it out for a clearer picture.")
    if n < 10:
        lines.append(f"{n} videos are few: the next one by the same maker lies outside a range given here about {round(200 / (n + 1))} times in 100.")
    rows = [t for t in found if not t.absent]
    few = lambda holds, of: f", {holds} of {of}" if holds < of else ""
    special, usual = [], []  # (group, text)
    for t in rows:
        if t.steady:
            at = side(t, n)
            (special if at else usual).append((NUMBERS[t.name].group, t.told + few(t.holds, t.of) + f": {at}" * bool(at)))
    for name, value, holds, of in sorts:
        if of - holds <= of // 4 and value not in ("yes", "none"):
            odd_one, others = rare(holds, of, name, lambda s: s.kinds.get(name) and s.kinds[name] == value)
            (special if odd_one else usual).append((KINDS[name][0], f"{KINDS[name][1]} {value}{few(holds, of)}" + f": {others}" * odd_one))
    for thing in sorted({thing for v in videos for thing, count in v.things.items() if count}):
        counts = [v.things[thing] for v in videos]
        if (hits := sum(map(bool, counts))) > 1:
            odd_one, others = rare(hits, n, thing, lambda s: thing in s.things)
            group = "Cutting" if thing in THERE["Cutting"] or "fade" in thing else "Movement" if thing in THERE["Movement"] else "Effects"
            (special if odd_one else usual).append((group, f"{thing} in {hits} of {n}, {'/'.join(map(str, counts[:12]))} times" + f": {others}" * odd_one))
    sure, maybe = habits(videos)
    line = lambda r: f"- {tell(r[0], r[2])}. In {len(r[1])} of {len(r[2])} videos" + (" with enough of both" if len(r[2]) < n else "")
    theirs = [r for r in sure if rare(len(r[1]), len(r[2]), r[0], lambda s: s.habits.get(key(r[0])))[0]]
    lines += ["", "## Habits: together more often than luck explains, and more often than in unrelated videos", *(map(line, theirs[:8]) if theirs else ["- none that can be proven" + (" with so few videos" if n < 5 else "")])]
    if common := [r for r in sure if r not in theirs]:
        lines += ["", "## Together in these videos, and in most others: no habit of theirs", *map(line, common[:5])]
    if maybe:
        lines += ["", "## Seen in two or more, too few to call a habit", *map(line, maybe[:5])]
    lines += ["", "## What sets them apart: the middle video (lowest to highest), and unrelated videos", *(by_group(special) or ["- nothing that is steady and unusual"])]
    lines += ["", "## Steady too, but so in many videos", *by_group(usual)] if usual else []
    differ = [(NUMBERS[t.name].group, t.free + (f", only in {len(t.values)} of {t.of}" if len(t.values) < t.of else "")) for t in rows if not t.steady]
    lines += ["", "## Changes from video to video: no target", *by_group(differ)] if differ else []
    once = [f"{thing} ({v.name})" for v in videos for thing, count in v.things.items() if count and not any(o.things[thing] for o in videos if o is not v)]
    lines += ["", f"In one video only: {', '.join(once[:8])}."] if once and n > 2 else []
    never = [NUMBERS[t.name].label for t in found if t.absent and t.holds == t.of] + [KINDS[name][1].rstrip(":") for name, value, holds, of in sorts if value == "none" and holds == of]
    lines += [f"In none of them: {', '.join(never)}."] if never else []
    unknown = [f"{group.lower()} ({', '.join(v.name for v in videos if group not in v.known)})" for group in STAGE if any(group not in v.known for v in videos)]
    lines += [f"Not measured, or no sound: {', '.join(unknown)}."] if unknown else []
    lines.append(f"The unrelated videos are {len(strangers())} of many kinds, most of them under a minute.")
    return "\n".join(lines)


def apart(videos: list[Video], i: int) -> bool:
    """Does one video leave the style of the others in many ways at once?"""
    rows, _ = outside(videos[:i] + videos[i + 1 :], videos[i])
    return len(rows) > 3 and len({NUMBERS[t.name].group for _, t in rows}) > 2


def check(videos: list[Video], one: Video) -> str:
    """Where one more video leaves the style, furthest first."""
    parted = split(videos)
    sides = [[videos[i] for i in parted[0]], [v for i, v in enumerate(videos) if i not in parted[0]]] if parted else [videos]
    group = min(sides, key=lambda side: len(outside(side, one)[0]))
    rows, compared = outside(group, one)
    against = f"the closer of two styles ({', '.join(v.name for v in group)})" if parted else f"the style of {len(group)} videos"
    nearer, close = sum(distance(group, s) > distance(group, one) for s in strangers()) / len(strangers()), closeness(group)
    lines = [f"# {one.name} against {against}"]
    if close < 80:
        lines.append(f"These {len(group)} videos have no style of their own: only {close} of 100 groups of unrelated videos lie further apart. So little can be said about whether one more fits.")
    outlying = len(rows) / max(compared, 1)
    word = "It fits in" if nearer >= 0.9 and outlying <= 0.2 else "It fits in part" if nearer >= 0.7 and outlying <= 0.4 else "**It does not fit in**"
    lines.append(f"{word}: {10 * nearer:.0f} of 10 unrelated videos lie further from the middle of these. {compared - len(rows)} of {compared} numbers are in their range; by luck up to {max(1, round(compared / 10))} would not be.")
    start = len(lines)
    for _, t in rows[:12]:
        n, value = NUMBERS[t.name], one.numbers[t.name]
        by = f"{value - t.middle:+.{n.digits}f}" if n.scale is None or not t.middle else f"{value / t.middle:.1f} times as much"
        low, high = expected(t)
        low, high = max(low, 0) if n.scale is not None or "%" in n.unit else low, min(high, 100) if n.unit.startswith("%") else high
        lines.append(f"- {t.told.replace(n.label, f'{n.label}: {value:.{n.digits}f} here, theirs', 1)}, {by}. Fits from {low:.{n.digits}f} to {high:.{n.digits}f}")
    for name, value, holds, of in kinds(group):
        if of - holds <= of // 4 and (own := one.kinds.get(name)) and own != value:
            lines.append(f"- {KINDS[name][1].rstrip(':')}: {own} here, theirs {value} in {holds} of {of}")
    for name, _, could in habits(group)[0]:
        met = one.meetings.get(name)
        if not met and one.known.issuperset(SOUND):
            lines.append(f"- missing: {tell(name, could)}")
        elif met and met.could and not met.shown:
            lines.append(f"- habit not kept: {met.hits} of {met.of} here. Theirs: {tell(name, could)}")
    new = [thing for thing, count in one.things.items() if count and not any(v.things[thing] for v in group)]
    lines += [f"- only here: {', '.join(new[:8])}"] if new else []
    if len(lines) == start:
        lines.append("No single thing leaves the style.")
    if one.length < 20_000:
        lines.append("It is short: one shot more or less moves these numbers a lot.")
    return "\n".join(lines)


def same_film(one: Video, two: Video) -> bool:
    """The same film in two files: as long, with as many shots, and nothing measured differs by much."""
    near = lambda a, b: abs(a - b) <= 0.03 * max(abs(a), abs(b), 1)
    return near(one.length, two.length) and len(one.shots) == len(two.shots) and len(one.numbers) > 5 and one.numbers.keys() == two.numbers.keys() and all(near(v, two.numbers[name]) for name, v in one.numbers.items())


def unfolded(given: list[str]) -> list[str]:
    """Videos and packs as they are, and for a folder the packs in it."""
    from .library import shelf

    return [found for one in given for found in ([str(pack.folder) for pack in shelf(Path(one))[0]] if Path(one).is_dir() and not Path(one, "timeline.json").is_file() else [one])]


def style(given: list[str], one: str | None = None) -> str:
    known = lambda pack: pack.timeline["source"].get("id", pack.folder)
    packs, more = {known(pack): pack for pack in map(Pack.open, given)}, Pack.open(one) if one else None
    if more:
        packs.pop(known(more), None)  # a video cannot be measured against itself
    videos, doubles = [], []
    for v in (Video(pack.timeline) for pack in packs.values()):
        doubles += [f"{v.name} is {twin.name} once more, so it was left out."] if (twin := next((o for o in videos if same_film(o, v)), None)) else []
        videos += [v] if not twin else []
    if len(videos) < 2:
        raise SystemExit("\n".join([*doubles, "A style needs two or more different videos: pavfmt style PACK PACK ..., or a folder with packs."]))
    return "\n".join([check(videos, Video(more.timeline)) if more else sheet(videos), *doubles])
