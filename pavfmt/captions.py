"""Captions that repeat the voice word for word give the wording. The voice keeps the times, and the recogniser's own wording stays as `heard`.

Works on finished events, once picture and sound are both done.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

import numpy as np

from .core import Event, Job
from .prosody import said

LATE = 1000.0  # ms, how far a caption may be from its words
SIGN = "\u3040-\u30ff\u3400-\u9fff"  # kana and Chinese characters stand without spaces, each counts by itself
SIGNS = re.compile(f"[{SIGN}]+")
STOPS = re.compile("[,.;:?!…।॥，。？！、；：،؛؟]*$")
UNIT = re.compile(rf"[{SIGN}][^\w\s]*|[^\s{SIGN}/–—]+")


@dataclass
class Unit:
    """A word, or one Chinese or Japanese character, as shown or as heard."""

    text: str
    key: str
    start: float
    end: float
    of: Event


def run(job: Job) -> None:
    job.events = correct(job.events)


def correct(events: list[Event]) -> list[Event]:
    """The events with misheard words put right."""
    heard = [u for e in ordered(events, "word") for u in units(e)]
    compared, rest = [], heard
    for shown in groups(track(events)):
        near = [u for u in rest if shown[0].start - LATE < (u.start + u.end) / 2 < shown[-1].end + LATE]
        if near:  # captions without a voice say nothing about how well they follow it
            edits = SequenceMatcher(None, [u.key for u in shown], [u.key for u in near], autojunk=False).get_opcodes()
            compared.append((shown, near, edits))
            until = max((near[d - 1].end for how, *_, d in edits if how == "equal"), default=0)
            rest = [u for u in rest if u.start >= until]
    total = sum(len(u.key) for shown, _, _ in compared for u in shown)
    same = sum(len(joined(shown[a:b])) for shown, _, edits in compared for how, a, b, _, _ in edits if how == "equal")
    if same < 0.4 * total or not total:  # they translate, shorten or say something else
        return events
    wrong: list[tuple[list[Unit], list[Unit]]] = []
    for shown, near, edits in compared:
        agreed = {id(u.of) for how, a, b, _, _ in edits if how == "equal" for u in shown[a:b]}
        for how, a, b, c, d in edits:
            if how == "equal" or how == "replace" and joined(shown[a:b]) == joined(near[c:d]):
                for u in near[c:d]:
                    u.of.data.pop("doubt", None)
            elif how == "replace":
                a, b, c, d = apart(shown, near, a, b, c, d)
                if a < b and c < d and misheard(shown[a:b], near[c:d], agreed) and unsure(near, c, d):
                    wrong.append((shown[a:b], near[c:d]))
    signs = [u.of.conf for _, heard in wrong for u in heard if SIGNS.fullmatch(u.key)]
    if signs and np.mean(signs) > 0.9:  # characters say nothing about their sound: if it is sure of those that differ, they are other words
        wrong = [(shown, heard) for shown, heard in wrong if not SIGNS.fullmatch(heard[0].key)]
    right: dict[int, list[Event]] = {}
    for shown, part in wrong:
        if not any(id(u) in right for u in part):  # two groups of captions may both reach for a word between them
            right |= {id(u): [] for u in part} | {id(part[0]): reworded(shown, part)}
    return rebuilt(events, heard, right) if right else events


def ordered(events: list[Event], kind: str) -> list[Event]:
    return sorted((e for e in events if e.kind == kind), key=lambda e: e.start)


def units(e: Event) -> list[Unit]:
    """The words or characters of a text. They share its time by their length."""
    texts = [(t, key) for t in UNIT.findall(e.data["text"]) if (key := letters(said(t) or t))]
    at = np.interp(np.cumsum([0, *(len(key) for _, key in texts)]), [0, sum(len(key) for _, key in texts)], [e.start, e.end])
    return [Unit(t, key, float(a), float(b), e) for (t, key), a, b in zip(texts, at, at[1:])]


def letters(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum() or "\u0900" <= c <= "\u0dff")  # vowel signs of India are no letters to Python


def joined(units: list[Unit]) -> str:
    return "".join(u.key for u in units)


def track(events: list[Event]) -> list[Event]:
    """The captions, and texts that take turns with them in the same place."""
    middle = lambda e: e.data["box"][1] + e.data["box"][3] / 2
    texts = ordered(events, "text")
    sure = [e for e in texts if e.data.get("role") == "caption"]
    starts = [c.start for c in sure]
    apart = lambda e, c: e.end <= c.start + 1 or e.start >= c.end - 1
    beside = lambda e, c: abs(middle(e) - middle(c)) < c.data["height"] / 2 and min(abs(e.start - c.end), abs(c.start - e.end)) < 1500
    found = []
    for e in texts:
        at = bisect_left(starts, e.start)
        near = sure[max(at - 2, 0) : at + 2]
        if e.data.get("role") == "caption" or all(apart(e, c) for c in near) and any(beside(e, c) for c in near):
            found.append(e)
    return found


def groups(shown: list[Event]) -> Iterator[list[Unit]]:
    """Captions that follow each other, up to 20 s at a time."""
    group: list[Unit] = []
    for e in shown:
        if group and (e.start - group[-1].end > LATE or e.end - group[0].start > 20000):
            yield group
            group = []
        group = group + units(e)
    if group:
        yield group


def apart(shown: list[Unit], near: list[Unit], a: int, b: int, c: int, d: int) -> tuple[int, int, int, int]:
    """Two wordings without what only the spaces make different at either end: "hesaid wrong" for "he said rung" differs in its last word only."""
    begun, ended = ({joined(u[i:k]): k for k in range(i + 1, j + 1)} for u, i, j in ((shown, a, b), (near, c, d)))
    if both := begun.keys() & ended.keys():
        a, c = (known[max(both, key=len)] for known in (begun, ended))
    begun, ended = ({joined(u[k:j]): k for k in range(i, j)} for u, i, j in ((shown, a, b), (near, c, d)))
    if both := begun.keys() & ended.keys():
        b, d = (known[max(both, key=len)] for known in (begun, ended))
    return a, b, c, d


def unsure(near: list[Unit], first: int, last: int) -> bool:
    """The recogniser had its doubts here or beside it: one word away, or a few characters."""
    around = 6 if SIGNS.fullmatch(near[first].key) else 1
    return min(u.of.conf for u in near[max(first - around, 0) : last + around]) < 0.9


def misheard(shown: list[Unit], heard: list[Unit], agreed: set[int]) -> bool:
    """Two wordings of one sound: in Chinese and Japanese as many characters in captions that agree elsewhere, in other scripts like letters or like sounds."""
    a, b = joined(shown), joined(heard)
    number = lambda units: any(c.isdigit() for u in units for c in u.text)
    if shown[0].start - LATE > heard[0].end or shown[-1].end + LATE < heard[-1].start or number(shown) != number(heard):
        return False
    if SIGNS.fullmatch(a):
        return {id(u.of) for u in shown} <= agreed and (len(a) - len(b) in (0, 1) or len(b) - len(a) == 1 and len(a) > 2)
    common = sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    if common == len(a) < 0.75 * len(b) and len(shown) == len(heard):  # much is missing and nothing else: a caption cut short
        return False
    return common >= 0.5 * max(len(a), len(b)) or SequenceMatcher(None, sound(a), sound(b), autojunk=False).ratio() > 0.8


def sound(text: str) -> str:
    """Latin letters by how they sound, roughly: Ukre and Ocri, Toja and Toya are the same."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).replace("ph", "f")
    return re.sub(r"(.)\1+", r"\1", re.sub("[aeiou]+", "a", plain.translate(str.maketrans("cqzyw", "kksjv"))))


def reworded(shown: list[Unit], heard: list[Unit], case: bool = True, stops: bool = True) -> list[Event]:
    """The shown words at the time of the voice, with the capitals (`case`) and `stops` of what was heard."""
    share = lambda units: np.cumsum([0, *(len(u.key) for u in units)]) / len(joined(units))
    at = np.interp(share(shown), share(heard), [heard[0].start, *(u.end for u in heard)])
    for i in range(1, len(shown)):  # a word begins where one was heard to begin, if that is near
        near = min((h.start for h in heard[1:]), key=lambda ms: abs(ms - at[i]), default=at[i])
        at[i] = near if abs(near - at[i]) < 150 else at[i]
    even, found = len(shown) == len(heard), []
    for i, u in enumerate(shown):
        a, b = (heard[i].start, heard[i].end) if even else (float(at[i]), float(at[i + 1]))
        old = heard[i] if even else max(heard, key=lambda h: min(b, h.end) - max(a, h.start))
        text = u.text
        if case and text != "I" and text.isupper() and not old.text.isupper():
            text = text.capitalize() if old.text[0].isupper() else text.lower()
        if stops and not STOPS.search(text)[0] and (even or u is shown[-1]):
            text += STOPS.search((old if even else heard[-1]).text)[0]
        found.append(word(old, text, a, b, 0 if even else 80, heard=old.text if even else " ".join(h.text for h in heard)))
    return found


def word(old: Unit, text: str, start: float, end: float, err: float = 0, **more) -> Event:
    kept = {k: v for k, v in old.of.data.items() if k not in ("doubt", "said", "stretch")}
    return replace(old.of, start=start, end=end, err=max(old.of.err, err), data=kept | {"text": text} | more)


def rebuilt(events: list[Event], heard: list[Unit], right: dict[int, list[Event]]) -> list[Event]:
    """The events with the right words in place of the misheard ones, and the sentences made from them."""
    touched = {id(u.of) for u in heard if id(u) in right}
    new = [w for u in heard if id(u.of) in touched for w in right.get(id(u), [word(u, u.text, u.start, u.end)])]
    events, fresh = [e for e in events if id(e) not in touched] + new, set(map(id, new))
    words = ordered(events, "word")
    starts = [w.start for w in words]
    for line in (e for e in events if e.kind == "speech"):
        mine = [w for w in words[bisect_left(starts, line.start - 1) : bisect_left(starts, line.end - 1)] if w.data.get("speaker") == line.data.get("speaker")]
        if any(id(w) in fresh for w in mine):
            line.data["text"] = ("" if line.data["language"] in ("zh", "ja") else " ").join(w.data["text"] for w in mine)
    return events
