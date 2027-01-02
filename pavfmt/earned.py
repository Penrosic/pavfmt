"""How sure a line may be told. That is earned: lines of briefs of real videos were judged one by one against the video, and a line goes
without a `?` only if lines like it were right often enough.

`CASES` is written by `evals/earned.py`, which learns it from the verdicts: (right, judged) for each set of videos. One video counts for
`MOST` lines of a sort at most, so that a single odd one does not decide. What a line is like is read from the finished timeline.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left, bisect_right
from functools import cached_property
from math import sqrt

from .words import NO_SPACES, tokens

SURE = 0.65  # from this share of right ones on a line is told without a `?`. Higher, and the marks stand on right lines as often as on wrong ones
WORDS = 0.85  # the same for texts, because a wrong word is quoted on. No sort lies near it: 0.89 above, 0.80 below
ENOUGH = 6  # judged lines, before a sort is left out
PULL = 4  # a sort with few cases is drawn towards the share of its whole kind, as if it had so many cases more
MOST = 4
NEW = 0.7  # of a cut: this share of the picture is new, seen from both sides
JAPANESE = ("HIRAGANA", "KATAKANA", "KATAKANA-HIRAGANA", "FULLWIDTH", "HALFWIDTH")  # written together with Chinese characters
SIZED = ("zoom_in", "zoom_out", "forward", "back")  # camera moves told by how much larger or smaller the picture gets
PROVEN = {("cut", "another picture"), ("text", "said too"), ("camera", "large")}  # evidence of its own, so that these are sure even where the measurement itself had doubts
VOICE = 3400  # Hz: a voice and a held note mostly stay under it, what breaks, splashes or hisses does not
SMALL = 0.1  # of the short side, or of its size: a camera move that goes no further is hardly seen
LATE = 1000  # ms, how far a caption may be from its words
CASES: dict[str, dict[str, tuple[tuple[int, int], ...]]] = {
    "J-cut": {"": ((0.0, 1), (3.0, 3), (0, 0))},
    "L-cut": {"": ((2.0, 5), (0, 0), (0, 0))},
    "ambience": {"": ((3.0, 3), (4.0, 4), (2.0, 2)), "louder or softer": ((2.0, 8), (4.0, 8), (0, 0)), "named": ((3.0, 3), (0.0, 2), (1.0, 3))},
    "appear": {"": ((4.0, 5), (0.7, 5), (0, 0))},
    "beat at a cut": {"": ((2.0, 4), (6.0, 6), (2.0, 4))},
    "by hand": {"": ((3.0, 4), (2.0, 2), (1.0, 1))},
    "camera": {"": ((11.0, 14), (0, 0), (0, 0)), "large": ((26.7, 30), (22.7, 28), (19.2, 20)), "rotate": ((2.0, 3), (1.0, 1), (1.0, 1)), "seen twice": ((12.9, 17), (22.9, 28), (19.0, 21)), "shake": ((0.0, 1), (0, 0), (0, 0)), "small": ((8.2, 19), (11.8, 18), (1.0, 3))},
    "change": {"": ((6.0, 6), (0.0, 2), (2.0, 2))},
    "click": {"": ((0, 0), (0.0, 1), (0.8, 4))},
    "cut": {"": ((33.0, 34), (33.0, 34), (0, 0)), "another picture": ((246.9, 255), (55.8, 57), (61.1, 64)), "beside a very short shot": ((4.0, 5), (1.0, 5), (0, 0)), "jump": ((1.0, 3), (0.0, 1), (0, 0)), "jump to another size": ((0, 0), (1.0, 1), (0, 0)), "like what is beside it": ((25.3, 67), (8.5, 19), (4.3, 22))},
    "dissolve": {"": ((1.0, 4), (0.0, 1), (0, 0)), "clear": ((4.0, 4), (5.0, 5), (3.0, 4))},
    "duck": {"": ((0, 0), (2.0, 4), (0.0, 2))},
    "effect": {"": ((5.9, 22), (6.0, 21), (12.7, 21)), "in a restless place": ((2.0, 3), (9.5, 13), (4.0, 6)), "like a voice": ((3.0, 3), (1.0, 5), (0.5, 4)), "stands out": ((4.9, 6), (16.0, 20), (7.0, 13)), "under a voice": ((0, 0), (8.6, 15), (0, 0))},
    "faces": {"": ((0.0, 3), (3.0, 4), (0, 0))},
    "fade": {"": ((2.0, 3), (0, 0), (0.0, 2)), "clear": ((4.0, 4), (2.0, 2), (3.0, 3))},
    "fade of the sound": {"": ((0, 0), (1.0, 1), (0.0, 1))},
    "flash": {"": ((7.0, 8), (8.0, 10), (1.0, 1))},
    "framing": {"": ((2.0, 4), (2.0, 4), (2.0, 2))},
    "freeze": {"": ((0.0, 2), (0.0, 3), (0.0, 1))},
    "hang": {"": ((0, 0), (1.0, 4), (0, 0))},
    "how much moves": {"": ((16.0, 19), (6.0, 7), (4.0, 8))},
    "insert": {"": ((2.0, 5), (1.0, 3), (0.0, 1))},
    "join": {"": ((1.0, 4), (0.0, 1), (0.0, 3)), "clear": ((0, 0), (1.0, 6), (0, 0))},
    "link": {"": ((0.0, 2), (3.0, 4), (0, 0))},
    "link to a cut": {"": ((4.0, 5), (6.0, 9), (4.0, 6))},
    "may be a cut": {"": ((2.0, 6), (1.0, 7), (0.0, 1))},
    "maybe joins": {"": ((0.0, 8), (1.0, 5), (0, 0))},
    "maybe speed change": {"": ((2.0, 10), (0, 0), (0, 0))},
    "mid-word": {"": ((3.0, 3), (2.0, 3), (2.0, 3))},
    "move": {"": ((0.0, 3), (0.0, 1), (0.0, 1))},
    "music": {"": ((8.0, 8), (8.0, 8), (3.0, 5)), "under a voice": ((2.0, 7), (5.0, 5), (2.0, 5))},
    "no camera move": {"": ((0, 0), (1.0, 1), (0, 0))},
    "no effect": {"": ((1.0, 2), (0, 0), (0, 0))},
    "no flash": {"": ((5.0, 7), (9.0, 10), (7.0, 8))},
    "no freeze": {"": ((12.0, 13), (16.0, 16), (7.0, 8))},
    "no speed change": {"": ((3.0, 3), (0, 0), (0, 0))},
    "not judged": {"": ((1.0, 2), (1.0, 2), (0, 0))},
    "only one": {"": ((1.0, 3), (0.0, 3), (1.0, 1))},
    "pace": {"": ((1.0, 4), (0.0, 1), (1.0, 1))},
    "person": {"": ((8.0, 9), (10.0, 11), (6.0, 7))},
    "pointer": {"": ((0.0, 1), (0, 0), (0.0, 1))},
    "print": {"": ((5.0, 8), (2.0, 3), (2.0, 3)), "clear": ((13.0, 15), (9.0, 14), (9.0, 13)), "said too": ((0, 0), (0.0, 2), (0, 0)), "scraps": ((7.0, 18), (9.8, 20), (5.0, 11))},
    "same view": {"": ((6.0, 8), (5.0, 12), (3.0, 4))},
    "section": {"": ((6.0, 9), (1.0, 2), (9.0, 11)), "at the start": ((8.0, 9), (5.0, 5), (5.0, 6)), "under a voice": ((3.0, 17), (5.0, 9), (0, 0))},
    "silence": {"": ((12.0, 12), (5.0, 5), (6.0, 7))},
    "still": {"": ((7.0, 8), (10.0, 10), (8.0, 8))},
    "text": {"": ((25.6, 31), (18.2, 24), (15.0, 18)), "clear": ((28.6, 34), (23.7, 25), (19.0, 20)), "in a block": ((6.3, 22), (7.4, 17), (13.0, 14)), "said too": ((7.0, 7), (9.0, 9), (8.0, 8)), "scraps": ((9.4, 21), (7.9, 25), (8.0, 17))},
    "usual look": {"": ((0.0, 1), (0, 0), (0, 0))},
    "vanish": {"": ((4.0, 6), (2.0, 4), (0.0, 1))},
    "zoom": {"clear": ((6.7, 8), (3.0, 7), (0.0, 2))},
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
    return share(kind, sort) >= (WORDS if kind in ("text", "print") else SURE)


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
        self.events, answers, self.side = timeline["events"], timeline.get("answers", []), min(timeline["source"].get(side, 1) for side in ("width", "height"))
        self.settled = {a["id"] for a in answers}  # a reader has looked
        self.measured = self.events + [e for a in answers for e in a.get("gone", [])]

    @cached_property
    def words(self) -> list[dict]:
        return sorted((e for e in self.events if e["kind"] == "word"), key=lambda e: e["start"])

    @cached_property
    def music(self) -> list[dict]:
        return sorted((e for e in self.events if e["kind"] == "music"), key=lambda e: e["start"])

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
    def texts(self) -> list[dict]:
        return sorted((e for e in self.events if e["kind"] == "text" and "box" in e["data"]), key=lambda e: e["start"])

    def in_block(self, e: dict) -> bool:
        """Whether it is one of several lines of like size under each other: these are misread more often, and are mostly only a piece of what is meant."""
        if "box" not in e["data"]:
            return False
        x, y, w, h = e["data"]["box"]
        size = e["data"].get("height") or h
        for o in self.texts[: bisect_left(self.texts, e["end"], key=lambda o: o["start"])][-400:]:
            left, top, wide, high = o["data"]["box"]
            beside = min(x + w, left + wide) > max(x, left) and min(y + h, top + high) - max(y, top) <= 0.4 * min(h, high)
            if o["end"] > e["start"] and beside and abs(y + h / 2 - top - high / 2) < 2.2 * size and 0.7 < size / (o["data"].get("height") or high) < 1.45:
                return True
        return False

    def reach(self, e: dict) -> float:
        """How far a camera move goes, in short sides of the picture, or by how much of itself the picture grows or shrinks. 0 where that was not measured."""
        size = e["data"].get("grows") or e["data"].get("amount") or 0
        return max(size, 1 / size) - 1 if size and e["data"]["move"] in SIZED else abs(size) / self.side

    def large(self, e: dict) -> bool:
        """A camera move over half the picture, or to a third larger or smaller, is hardly ever a mistake, unless something large went by at the same time."""
        far = self.reach(e) >= (0.35 if e["data"]["move"] in SIZED else 0.5)
        return far and not any("or" in x["data"] and x["start"] < e["end"] and x["end"] > e["start"] for x in self.events if x["kind"] == "camera")

    def of(self, e: dict) -> tuple[str, str]:
        d, kind, conf = e["data"], e["kind"], e.get("conf", 1)
        if kind == "camera":
            if d["move"] in ("shake", "rotate"):
                return kind, d["move"]
            return kind, "large" if self.large(e) else "small" if 0 < self.reach(e) < SMALL else "seen twice" if conf >= 0.8 else ""
        if kind == "text":
            kind = "print" if d.get("role") == "scene" else kind  # on things: partly covered, bent and far away
            if self.said(d["text"], e["start"], e["end"]):
                return kind, "said too"
            if kind == "text" and self.in_block(e):
                return kind, "in a block"
            letters = sum(1 + (ord(c) > 0x2E80) for c in d["text"] if c.isalnum())
            few = letters < (4 if conf >= 0.995 else 7)
            return kind, "scraps" if (few or scraps(d["text"])) and not d.get("counts") or conf < 0.9 else "clear" if conf >= 0.995 else ""
        if kind == "cut" and ("alone" in d or "new" in d):
            return kind, "another picture" if d.get("alone") or d.get("new", 0) > NEW else "like what is beside it"
        if kind == "cut":  # of a pack from before these two were measured
            at = bisect_left(self.shots, e["start"] - 1)
            near = self.shots[max(0, at - 1) : at] + self.shots[at + 1 : at + 2]
            if d.get("jump_cut") and d.get("punch_in"):
                return kind, "jump to another size"  # no judge has met one yet; by hand-made labels 18 of 18 were cuts
            return kind, "jump" if d.get("jump_cut") else "beside a very short shot" if any(abs(ms - e["start"]) < 300 for ms in near) else ""
        if kind == "transition":
            sort = "fade" if str(d.get("type")).startswith("fade") else d.get("type") if d.get("type") in ("zoom", "dissolve") else "join"
            return sort, "clear" if conf >= (0.8 if sort == "dissolve" else 0.9) else ""
        if kind == "effect":
            if self._under(self.words, e["start"], e["end"]) > 0.3:
                return kind, "under a voice"
            if conf < 0.6 and not self._under(self.music, e["start"], e["end"]):
                return kind, "in a restless place"
            swells = d.get("shape") in ("other", "tone") and e.get("err", 0) > 5 and d.get("band", [0, 0])[1] < VOICE  # what strikes is measured to 5 ms
            return kind, "" if d.get("level", 0) < 10 else "like a voice" if swells else "stands out"
        if kind == "section":
            return kind, "under a voice" if self._under(self.words, e["start"] - 1500, e["start"] + 1500) >= 0.05 else "at the start" if e["start"] < 300 else ""
        if kind == "music":
            return kind, "under a voice" if self._under(self.words, e["start"], e["end"]) >= 0.3 else ""
        if kind == "ambience":
            return kind, "named" if d.get("labels") else "louder or softer" if d.get("step") else ""
        if kind in ("fade_in", "fade_out"):
            return "fade of the sound", ""
        return kind, ""

    def weighed(self, e: dict) -> dict:
        """The event, marked where such lines have not earned to be told as sure, or have in spite of its `conf`. That stays: it is how well it was measured."""
        if e["id"] in self.settled:
            return e
        sort = self.of(e)
        return {**e, "unearned": True} if not sure(*sort) else {**e, "unearned": False} if sort in PROVEN else e

    def told(self, e: dict) -> bool:
        return e["id"] in self.settled or told(*self.of(e))


_last: Sorts | None = None


def sorts(timeline: dict) -> Sorts:
    """Those of a timeline, kept for the next call: the brief of a long video is written part by part."""
    global _last
    if _last is None or _last.events is not timeline["events"] or len(_last.settled) != len(timeline.get("answers", [])):
        _last = Sorts(timeline)
    return _last


def scraps(text: str) -> bool:
    """Whether it looks like marks that were taken for letters: no letter at all, one letter by itself that is no word anywhere, or two scripts in one text."""
    names = {"CJK" if (name := unicodedata.name(c, "X").split()[0]) in JAPANESE else name for c in text if c.isalpha() and c not in "ªºµ"}
    return len(names) != 1 or any(len(word) == 1 and "A" <= word.upper() <= "Z" and word.upper() not in "AEIOUY" for word in re.split(r"[\s/]+", text))
