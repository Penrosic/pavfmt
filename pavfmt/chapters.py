"""Where a video goes on to something new, for its chapters. The places are measured, the titles are for the reader to write."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import Counter
from math import log
from statistics import median
from typing import NamedTuple

from .brief import UNSURE, shots_of
from .words import tokens

LEAST, FEWEST = 10_000, 3  # ms a chapter must last, and how many there must be: video platforms take no others
NEAR = 2500  # ms. A cut or music this close to a new sentence belongs to it
LONGEST = 400  # sentences in one chapter
ONWARD = re.compile(
    r"\W*(now|ok|okay|alright|all right|right|next|first|second|third|finally|lastly|moving on|let's|another|(?:number|step|part|chapter|question|tip|lesson) \w+"
    r"|jetzt|nun|als nächstes|erstens|zweitens|drittens|kommen wir|ahora|primero|segundo|por último|maintenant|ensuite|enfin|passons)\b",
    re.I,
)


class Item(NamedTuple):
    """A sentence or a title: a chapter may begin with it. `start` and `end` in ms, `push` is how much else than words speaks for it."""

    start: float
    end: float
    text: str
    push: float
    why: list[str]
    title: str = ""


def items(timeline: dict) -> list[Item]:
    events = timeline["events"]
    talk = sorted((e for e in events if e["kind"] == "speech"), key=lambda e: e["start"])
    titles = [e for e in events if e["kind"] == "text" and e["data"].get("role") == "title" and e.get("conf", 1) >= UNSURE and sum(len(w) > 2 and w.isalpha() for w in tokens(e["data"]["text"])) > 1]
    shots = [s["start"] for s in shots_of(timeline)]
    signs = [(0.5, "a join", [e["start"] for e in events if e["kind"] == "transition"]), (1, "music begins", [e["start"] for e in events if e["kind"] == "music"])]
    gaps = [max(1.0, b["start"] - a["end"]) for a, b in zip(talk, talk[1:])]
    usual = max(500.0, median(gaps)) if gaps else 500.0
    found = []
    for e, gap in zip(talk, [1.0, *gaps]):
        push, why = [], []
        if gap > 2 * usual:
            push.append(min(log(gap / usual, 2) / 3, 1))
            why.append(f"a pause of {gap / 1000:.1f} s")
        if ONWARD.match(e["data"]["text"]):
            push.append(0.5)
            why.append("the words lead on")
        for worth, what, times in signs:
            if bisect_left(times, e["start"] - gap - NEAR) < bisect_right(times, e["start"]):
                push.append(worth)
                why.append(what)
        found.append(Item(e["start"], e["end"], e["data"]["text"], sum(push), why))
    for e in titles:
        begin = next((s for s in reversed(shots) if e["start"] - 1500 <= s <= e["start"]), e["start"])
        found.append(Item(begin, e["end"], "", 5, ["a title"], e["data"]["text"]))
    if len(found) < FEWEST:
        found += [Item(s["start"], s["end"], "", 0, ["a new shot"]) for s in shots_of(timeline)]
    return sorted(found)


def split(found: list[Item], length: float) -> list[int]:
    """Which items begin a chapter: the split under which each part says its own words over and over, and few parts are needed.

    Every part is a bag of words, and a word costs the less the more often its bag holds it. A new part costs as much as it must save.
    """
    said = [[w[:5] if w.isascii() else w for w in tokens(i.text) if len(w) > 2 or not w.isascii()] for i in found]
    spread = Counter(w for words in said for w in set(words))
    said = [[w for w in words if 1 < spread[w] <= max(8, 0.05 * len(said))] for words in said]  # words that are everywhere say nothing
    kinds, count = len({w for words in said for w in words}), sum(map(len, said))
    price = 1.5 * log(count + 10)
    least = min(max(LEAST, length / 25), 60_000)
    best, via = [0.0] + [float("inf")] * len(found), [0] * (len(found) + 1)
    for a in range(len(found)):
        if best[a] == float("inf"):
            continue
        begin = found[a].start if a else 0.0
        bag, size, same = Counter(), 0, 0.0
        for b in range(a, min(len(found), a + LONGEST)):
            for w in said[b]:
                n = bag[w]
                same += (n + 1) * log(n + 2) - n * log(n + 1)
                bag[w] = n + 1
                size += 1
            stop = found[b + 1].start if b + 1 < len(found) else length
            if stop - begin < least and (a or b + 1 < len(found)):
                continue
            cost = best[a] + size * log(size + kinds + 1) - same + price * (1 - min(found[a].push, 5) * 0.5)
            if cost < best[b + 1]:
                best[b + 1], via[b + 1] = cost, a
    begins, at = [], len(found)
    while at:
        at = via[at]
        begins.append(at)
    return begins[::-1]


def own_words(found: list[Item], begins: list[int]) -> list[list[str]]:
    """The words by which each chapter stands out from the others, as they were said."""
    bags = [Counter(w for i in found[a:b] for w in tokens(i.text) if len(w) > 3 or not w.isascii()) for a, b in zip(begins, [*begins[1:], len(found)])]
    spread = Counter(w for bag in bags for w in bag)
    return [[w for w, _ in sorted(bag.items(), key=lambda row: -row[1] * log((len(bags) + 1) / spread[row[0]])) if bag[w] > 1][:6] for bag in bags]


def chapters(timeline: dict) -> str:
    """The places with what is known of each, or nothing when there are too few."""
    source, found = timeline["source"], items(timeline)
    length = source["duration"]
    begins = split(found, length) if found else []
    if len(begins) < FEWEST:
        return ""
    stamp = (lambda ms: f"{int(ms // 3_600_000)}:{int(ms // 60_000 % 60):02}:{int(ms // 1000 % 60):02}") if length >= 3_600_000 else lambda ms: f"{int(ms // 60_000)}:{int(ms // 1000 % 60):02}"
    rows = []
    for n, (at, words) in enumerate(zip(begins, own_words(found, begins))):
        item, after = found[at], begins[n + 1] if n + 1 < len(begins) else len(found)
        said = " ".join(" ".join(i.text for i in found[at:after]).split()[:16])
        facts = [f"shown: “{item.title}”" if item.title else "", f"said: “{said} …”" if said else "", f"often: {', '.join(words)}" if words else "", f"here because of {', '.join(item.why)}" if n and item.why else ""]
        rows.append(f"{stamp(item.start if n else 0)} TITLE\n    " + " · ".join(filter(None, facts)))
    return "\n".join(
        [
            f"{len(begins)} places where {source['file']} goes on to something new. Write a title for each, and give the user the lines with a time as they stand: platforms read them from the description.",
            *rows,
            "The places come from pauses, pictures and words, not from understanding. Take one out where nothing new begins. Put one in, at the start of a sentence, where the brief shows that something does. "
            "The first stays at 0:00, and there must be at least three, each 10 s or longer.",
        ]
    )
