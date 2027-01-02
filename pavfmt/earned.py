"""How sure a line may be told. That is earned: people with eyes and instruments judged lines of briefs of real videos, and a line goes
without a `?` only if lines like it were right often enough.

`CASES` is written by `evals/earned.py`, which learns it from the verdicts: (right, judged) for each set of videos. One video counts for
`MOST` lines of a sort at most, so that a single odd one does not decide. What a line is like is read from the finished timeline.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from difflib import SequenceMatcher
from functools import cached_property
from math import sqrt

from .words import NO_SPACES, tokens

SURE = 0.8  # from this share of right ones on a line is told without a `?`
ENOUGH = 6  # judged lines, before a sort is left out
PULL = 4  # a sort with few cases is drawn towards the share of its whole kind, as if it had so many cases more
MOST = 4
LATE = 1000  # ms, how far a caption may be from its words
CASES: dict[str, dict[str, tuple[tuple[int, int], ...]]] = {
    "J-cut": {"": ((1.0, 1), (0.0, 1))},
    "L-cut": {"": ((2.0, 5), (2.0, 5))},
    "ambience": {"": ((6.0, 6), (4.0, 6)), "named": ((0.0, 2), (3.0, 3)), "short": ((0, 0), (1.0, 5))},
    "appear": {"": ((0, 0), (4.0, 5))},
    "beat at a cut": {"": ((7.0, 8), (2.0, 4))},
    "by hand": {"": ((1.0, 5), (3.0, 4))},
    "camera": {"": ((0, 0), (16.2, 21)), "rotate": ((0, 0), (0.0, 2)), "seen twice": ((0, 0), (11.2, 12)), "shake": ((0, 0), (0.0, 1))},
    "change": {"": ((1.0, 6), (6.0, 6))},
    "cut": {"": ((31.0, 32), (33.0, 34)), "beside a very short shot": ((3.0, 5), (5.0, 6)), "jump": ((2.0, 3), (1.0, 3))},
    "duck": {"": ((0.0, 1), (0.0, 4))},
    "effect": {"": ((10.0, 19), (5.9, 22)), "stands out": ((19.0, 19), (4.9, 6)), "under a voice": ((3.0, 19), (0, 0))},
    "faces": {"": ((1.0, 3), (0.0, 3))},
    "fade": {"": ((0, 0), (2.0, 3)), "clear": ((4.0, 5), (4.0, 4))},
    "fade of the sound": {"": ((3.0, 5), (0, 0))},
    "flash": {"": ((4.0, 8), (7.0, 8))},
    "framing": {"": ((1.0, 1), (2.0, 4))},
    "freeze": {"": ((1.0, 1), (0.0, 2))},
    "hang": {"": ((4.0, 7), (0, 0))},
    "how much moves": {"": ((14.0, 17), (16.0, 19))},
    "insert": {"": ((0, 0), (2.0, 5))},
    "join": {"": ((0.0, 4), (3.0, 9)), "clear": ((3.0, 5), (3.0, 3))},
    "link": {"": ((3.0, 17), (0.0, 2))},
    "link to a cut": {"": ((1.0, 1), (4.0, 5))},
    "may be a cut": {"": ((0, 0), (2.0, 6))},
    "maybe joins": {"": ((0, 0), (0.0, 8))},
    "maybe speed change": {"": ((0, 0), (2.0, 10))},
    "mid-word": {"": ((2.0, 3), (3.0, 3))},
    "move": {"": ((0, 0), (0.0, 3))},
    "music": {"": ((6.0, 11), (8.0, 8)), "under a voice": ((5.0, 5), (2.0, 7))},
    "no effect": {"": ((0, 0), (1.0, 2))},
    "no flash": {"": ((6.0, 6), (5.0, 7))},
    "no freeze": {"": ((6.0, 6), (12.0, 13))},
    "no speed change": {"": ((6.0, 6), (3.0, 3))},
    "no travel": {"": ((1.0, 2), (0, 0))},
    "not judged": {"": ((0.0, 1), (1.0, 2))},
    "only one": {"": ((2.0, 2), (1.0, 3))},
    "pace": {"": ((0.0, 2), (1.0, 4))},
    "person": {"": ((10.0, 11), (8.0, 9))},
    "same view": {"": ((4.0, 8), (6.0, 8))},
    "section": {"": ((11.0, 20), (6.0, 9)), "at the start": ((10.0, 10), (8.0, 9)), "under a voice": ((4.0, 10), (3.0, 17))},
    "silence": {"": ((8.0, 8), (12.0, 12))},
    "still": {"": ((8.0, 9), (7.0, 8))},
    "text": {"": ((3.7, 15), (12.9, 22)), "clear": ((16.4, 19), (14.0, 18)), "said too": ((0, 0), (10.0, 10))},
    "usual look": {"": ((0, 0), (0.0, 1))},
    "vanish": {"": ((0, 0), (4.0, 6))},
    "zoom": {"clear": ((1.0, 1), (6.7, 8))},
}


def _sum(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    return sum(right for right, _ in pairs), sum(judged for _, judged in pairs)


def share(kind: str, sort: str = "") -> float:
    """How often such lines were right, between 0 and 1. A kind that nobody judged counts as sure: its own doubt is all there is."""
    sorts = CASES.get(kind)
    if not sorts:
        return 1.0
    right, judged = _sum([pair for pairs in sorts.values() for pair in pairs])
    mine, cases = _sum(list(sorts.get(sort, ())))
    return (mine + PULL * right / max(judged, 1e-9)) / (cases + PULL)


def sure(kind: str, sort: str = "") -> bool:
    return share(kind, sort) >= SURE


def told(kind: str, sort: str = "") -> bool:
    """Whether such a line is worth telling: not if it is wrong more often than right, beyond what luck explains."""
    right, n = _sum(list(CASES.get(kind, {}).get(sort, ())))
    if n < ENOUGH:
        return True
    z, q = 1.64, right / n
    return (q + z * z / (2 * n) + z * sqrt(q * (1 - q) / n + z * z / (4 * n * n))) / (1 + z * z / n) >= 0.5


class Sorts:
    """Says of every event of a timeline what sort of line it makes, by what was measured around it: an answer to one doubt must not make another come or go."""

    def __init__(self, timeline: dict):
        self.source, self.events, answers = timeline["source"], timeline["events"], timeline.get("answers", [])
        self.settled = {a["id"] for a in answers}  # a reader has looked
        self.measured = self.events + [e for a in answers for e in a.get("gone", [])]

    @cached_property
    def words(self) -> list[dict]:
        return sorted((e for e in self.events if e["kind"] == "word"), key=lambda e: e["start"])

    @cached_property
    def shots(self) -> list[float]:
        """Where the shots begin, and where the last one ends. One with a letter behind its number was split off by a reader."""
        shots = [e for e in self.measured if e["kind"] == "shot"]
        return sorted(e["start"] for e in shots if e["id"][-1].isdigit()) + sorted(e["end"] for e in shots)[-1:]

    @staticmethod
    def _under(over: list[dict], start: float, end: float) -> float:
        """The share of a stretch that others lie over."""
        last = bisect_right(over, end, key=lambda e: e["start"])
        return sum(max(0, min(end, e["end"]) - max(start, e["start"])) for e in over[max(0, last - 400) : last]) / max(1, end - start)

    def said(self, text: str, start: float, end: float) -> bool:
        """Whether the voice says just these words at about this time: read from the picture and heard from the sound, two witnesses that fail in different ways.
        What a caption has put right is no second witness, so of such a word counts what was heard."""
        space = "" if NO_SPACES.search(text) else " "  # a caption whose spaces were not read is misread, where the script has any
        row, begins, ends = "", set(), set()
        for e in self.words[bisect_left(self.words, start - LATE, key=lambda e: e["end"]) : bisect_right(self.words, end + LATE, key=lambda e: e["start"])]:
            begins.add(len(row))
            row += "".join(word + space for word in tokens(e["data"].get("heard", e["data"]["text"])))
            ends.add(len(row))
        mine = "".join(word + space for word in tokens(text))
        return bool(mine) and any(at + len(mine) in ends and row.startswith(mine, at) for at in begins)

    @cached_property
    def twins(self) -> set[str]:
        """Texts that stand there again with a letter or two changed: one of the two is misread."""
        near, found = defaultdict(set), set()
        for e in self.measured:
            if e["kind"] == "text" and len(text := _bare(e["data"].get("misread", e["data"]["text"]))) > 3:
                near[text[:3]].add(text)
                near[text[-3:] + "$"].add(text)
        for group in near.values():
            for text in group if len(group) < 60 else ():
                if text not in found and any(o != text and abs(len(o) - len(text)) < 4 and SequenceMatcher(None, o, text).ratio() > 0.6 for o in group):
                    found.add(text)
        return found

    def of(self, e: dict) -> tuple[str, str]:
        d, kind, conf, length = e["data"], e["kind"], e.get("conf", 1), e["end"] - e["start"]
        if kind == "camera":
            return kind, d["move"] if d["move"] in ("shake", "rotate") else "seen twice" if conf >= 0.8 else ""
        if kind == "text":
            bare, (x, y, w, h) = _bare(d["text"]), d.get("box") or (1, 1, 0, 0)
            edge = min(x, y, self.source["width"] - x - w, self.source["height"] - y - h) if d.get("box") else 99
            long = sum(2 if ord(c) > 0x2E80 else 1 for c in bare) >= 6
            if conf >= 0.985 and long and length >= 1000 and edge > 0.01 * min(self.source["width"], self.source["height"]) and bare not in self.twins:
                return kind, "clear"
            return kind, "said too" if self.said(d["text"], e["start"], e["end"]) else ""
        if kind == "cut":
            at = bisect_left(self.shots, e["start"] - 1)
            near = self.shots[max(0, at - 1) : at] + self.shots[at + 1 : at + 2]
            if d.get("jump_cut") and d.get("punch_in"):
                return kind, "jump to another size"  # no judge has met one yet; by hand-made labels 18 of 18 were cuts
            return kind, "jump" if d.get("jump_cut") else "beside a very short shot" if any(abs(ms - e["start"]) < 300 for ms in near) else ""
        if kind == "transition":
            return ("fade" if str(d.get("type")).startswith("fade") else "zoom" if d.get("type") == "zoom" else "join"), "clear" if conf >= 0.9 else ""
        if kind == "effect":
            if self._under(self.words, e["start"], e["end"]) > 0.3:
                return kind, "under a voice"
            return kind, "stands out" if d.get("level", 0) >= 10 else ""
        if kind == "section":
            return kind, "under a voice" if self._under(self.words, e["start"] - 1500, e["start"] + 1500) >= 0.05 else "at the start" if e["start"] < 300 else ""
        if kind == "music":
            return kind, "under a voice" if self._under(self.words, e["start"], e["end"]) >= 0.3 else ""
        if kind == "ambience":
            return kind, "named" if d.get("labels") else "short" if length < 3000 else ""
        if kind in ("fade_in", "fade_out"):
            return "fade of the sound", ""
        return kind, ""

    def weighed(self, e: dict) -> dict:
        """The event, marked where such lines have not earned to be told as sure. Its `conf` stays: that is how well it was measured."""
        return e if e["id"] in self.settled or sure(*self.of(e)) else {**e, "unearned": True}

    def told(self, e: dict) -> bool:
        return e["id"] in self.settled or told(*self.of(e))


_last: Sorts | None = None


def sorts(timeline: dict) -> Sorts:
    """Those of a timeline, kept for the next call: the brief of a long video is written part by part."""
    global _last
    if _last is None or _last.events is not timeline["events"] or len(_last.settled) != len(timeline.get("answers", [])):
        _last = Sorts(timeline)
    return _last


def _bare(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()
