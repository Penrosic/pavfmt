"""The slips of somebody who talks to a camera: fillers, stutters, starts that broke off, and takes that were said again better.

Words repeated on purpose must all stay. So a place counts as sure only when the earlier words broke off or came again whole.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import NamedTuple

from .words import tokens

KINDS = {"silence": "silence", "filler": "filler", "stutter": "stutter", "start": "broken start", "take": "earlier take", "remark": "remark to oneself"}
FAR = 90  # words. A take that is said again later than that is a refrain
PAUSE = 500  # ms. Who breaks off stops for a moment
STOP = re.compile(r"[.!?…。！？।؟۔][\"'”’)»]*$")
# words after which no sentence can end: whoever stops there broke off. None that ends one in another language, such as "die" and "war"
NEVER = set(
    """a an the and or but because if my your our their every i we they he she who which than as into from really very just gonna wanna let's i'm we're you're they're he's she's it's there's i've we've i'll we'll
    der das ein eine einen dem den des und oder aber weil dass wenn ich wir mein dein sein zum zur im am vom
    el la los las un una y o pero porque que si mi tu su del al le les et ou mais parce je du des dans sur""".split()
)
# words after which hardly one does
SELDOM = NEVER | set(
    """to of at for with about its is are was were am be been can could will would should must may might have has had does don't doesn't didn't can't won't
    für mit von zu ist sind nicht en de con por para es avec est sont était pas""".split()
)
JOIN = {"and", "or", "but", "so", "because", "und", "oder", "aber", "y", "o", "pero", "et", "ou", "mais"}
# the few that people really say twice while they look for the next one. "That that", "had had" and "no, no" are none
LITTLE = set(
    """a an the and or but i we you he she they it my your his her our their to of in on at for with from is are was were if when what how this i'm it's we're they're you're he's she's that's i've we've i'll we'll you'll they'll i'd we'd which these those as about than by some into there's let's what's
    ich und oder ein eine wir zu mit auf von wie es ist el y que del con por para un una como se yo o porque si los es
    de des les le dans elle et qui c'est je du""".split()  # not "die die", "vous vous", "no no": these are said twice and meant
)
CLOSE = set("you it this that is are was were her".split())  # with a comma behind them they may end one thought and begin the next: if you want it, it is yours
LEAD = JOIN | set("that if when while as then than what how where why now who which well yeah cuz cause".split())  # behind these a thought begins: now that it, it is ours
SHORTENED = set("i he she it we they there".split())  # "you" and "that" may end one thought and begin the next: I told you you're late
SUPPOSE = set("think suppose hope guess bet wish".split())  # what follows is a thought of its own, and never an "it" or "there" that ends this one
HELPS = set("am is are was were do does did have has had can could will would shall should may might must than".split())  # so do I, older than he: with these a thought may end
WHAT = set("what all who where how why whatever".split())
TWICE = set("blah die das sie muy vous nous très ça very really so no yes yeah that had much many more long far bye ha go come knock well now there okay never again on".split())  # often said twice and meant
REMARK = re.compile(
    r"\b(let me (?:just )?(?:(?:do|try|say|start|take) (?:that|this|it|again|over)|redo)|start (?:(?:that|this|it) )?(?:again|over)|(?:do|try|say|take) (?:that|it|this|that one|this one) again|try again|one more time|once more|again from the top|from the top"
    r"|take (?:two|three|four|2|3|4)|scratch that|messed (?:it |that |this )?up|sorry(?! (?:for|to|about|that|if|i)\b)|oops|whoops|(?:hold|hang) on(?! to\b)|wait(?=,)|wait no|that(?:'s| was| is) (?:not right|wrong|terrible|bad)"
    r"|nochmal|noch einmal|von vorne|otra vez|de nuevo|encore une fois|je recommence|ancora una volta|de novo)\b",
    re.I,
)
LONGEST_REMARK = 14  # words
ASIDE = 6  # words that somebody says between two takes: where was I?
LONG = 7  # words. So many come again only when somebody says it all once more


class Slip(NamedTuple):
    """Words `first` to `stop`, the last not included."""

    first: int
    stop: int
    kind: str  # filler, stutter, start (broke off), take (said again whole), remark
    sure: bool
    again: int = 0  # the word with which it is said again


def plain(word: dict) -> str:
    return "".join(tokens(word["data"]["text"].replace("’", "'").replace("'", "_"))).replace("_", "'")


def slips(words: list[dict]) -> list[Slip]:
    found = [Slip(i, i + 1, "filler", True) for i, w in enumerate(words) if w["data"].get("filler")]
    line = Line([(i, w) for i, w in enumerate(words) if not w["data"].get("filler") and plain(w)])
    at = asked = 0
    while at < len(line.said):
        for again in line.places(at):
            kind = line.judge(at, again)
            if kind and (at >= asked or kind[1] and again <= asked):  # within a take that may stay only what surely goes
                found.append(Slip(line.at[at], line.at[again], *kind, line.at[again]))
                line.starts.add(again)
                if kind == ("take", False):
                    again, asked = at + 1, again
                break
        else:
            again = at + 1
        at = again
    taken = {i for s in found if s.sure for i in range(s.first, s.stop)}
    found += [Slip(a, b, "remark", False) for a, b in line.remarks() if a not in taken]
    return sorted(found)


def habits(words: list[dict], phrase: str) -> list[Slip]:
    """Where somebody says this between two signs, as a habit and not as a part of the sentence: "it was, you know, late", but not "you know him"."""
    want, said = tokens(phrase), [plain(w) for w in words]
    sign = lambda k: not words[k]["data"]["text"][-1].isalnum()
    here = lambda k: said[k : k + len(want)] == want and (not k or sign(k - 1) or words[k]["data"].get("speaker") != words[k - 1]["data"].get("speaker")) and sign(k + len(want) - 1)
    return [Slip(k, k + len(want), "filler", True) for k in range(len(said) - len(want) + 1) if here(k)] if want else []


class Line:
    """The talk without its fillers."""

    def __init__(self, rows: list[tuple[int, dict]]):
        self.at, self.words = [i for i, _ in rows], [w for _, w in rows]
        self.said = [plain(w) for w in self.words]
        self.starts: set[int] = set()  # words with which something is said again
        self.where: dict[str, list[int]] = {}
        for k, word in enumerate(self.said):
            self.where.setdefault(word, []).append(k)

    def places(self, at: int) -> list[int]:
        """Where the word at `at` comes again soon, said by the same voice, nearest first."""
        who = self.words[at]["data"].get("speaker")
        if self.shortened(at):
            return [at + 1]
        return [k for k in self.where[self.said[at]] if at < k <= at + FAR and self.words[k]["data"].get("speaker") == who]

    def shortened(self, at: int) -> bool:
        """Whether the next word is this one again in its short form: I I've, it it's. Not "if you want it, it's yours"."""
        one, two = self.said[at], self.said[at + 1] if at + 1 < len(self.said) else ""
        same = one in SHORTENED and two.startswith(f"{one}'") and self.words[at]["data"].get("speaker") == self.words[at + 1]["data"].get("speaker")
        return same and not self.ends(at) and (one == "i" or self.words[at]["data"]["text"][-1].isalnum())

    def named(self, at: int) -> bool:
        """Whether this "is" ends what the sentence is about: what it was was a mistake."""
        since = next((k + 1 for k in range(at - 1, max(-1, at - 9), -1) if self.ends(k)), max(0, at - 8))
        return self.said[at] in ("is", "was", "are", "were") and not WHAT.isdisjoint(self.said[since:at])

    def text(self, a: int, b: int) -> str:
        return " ".join(w["data"]["text"] for w in self.words[a:b])

    def ends(self, k: int) -> bool:
        """Whether a sentence ends with this word."""
        return STOP.search(self.words[k]["data"]["text"]) is not None and not self.words[k]["data"]["text"].endswith(("...", "…"))

    def rest(self, k: int) -> float:
        """How long it is quiet, or filled with fillers, before word `k`."""
        return self.words[k]["start"] - self.words[k - 1]["end"]

    def begins(self, k: int) -> bool:
        """Whether a thought may begin with this word: after a sign, a pause, a filler, or a start that broke off."""
        return k in self.starts or not k or not self.words[k - 1]["data"]["text"][-1].isalnum() or self.rest(k) > PAUSE / 2 or self.at[k] - self.at[k - 1] > 1

    def remark(self, a: int, b: int) -> int:
        """Where a remark to oneself begins that fills the end of this stretch, or `b`."""
        begins = [k for k in range(max(a + 1, b - LONGEST_REMARK), b) if self.ends(k - 1) or self.rest(k) > PAUSE]
        if begins and b - begins[-1] > 2 and not REMARK.search(self.text(begins[-1], b)):  # the talk has gone on since
            return b
        return next((k for k in begins if (found := REMARK.search(self.text(k, b))) and found.start() < 20), b)

    def remarks(self) -> list[tuple[int, int]]:
        """Sentences that are nothing but such a remark."""
        edges = [0, *(k for k in range(1, len(self.said)) if self.ends(k - 1) or self.rest(k) > 2 * PAUSE), len(self.said)]
        return [(self.at[a], self.at[b - 1] + 1) for a, b in zip(edges, edges[1:]) if b - a <= 9 and b > a and REMARK.match(self.text(a, b)) and b - a > 1]

    def judge(self, at: int, again: int) -> tuple[str, bool] | None:
        """What the words from `at` to `again` are, when those from `again` on say them once more, and whether that is sure."""
        if self.shortened(at):
            one, led = self.said[at], self.said[at - 1] if at else ""
            opens = self.begins(at) or led in LEAD | SUPPOSE or led == one
            return "stutter", opens or one not in ("it", "there") and led not in HELPS
        end = self.remark(at, again)
        first, mark = self.said[at:end], self.words[end - 1]["data"]["text"][-1]
        size, later = len(first), self.said[again : again + end - at + 3]
        same = next((k for k, (a, b) in enumerate(zip(first, later)) if a != b), min(size, len(later)))
        if same == size - 1 and len(later) >= size and len(first[-1]) > 2 and later[same] != first[-1] and later[same].startswith(first[-1][: max(3, len(first[-1]) - 1)]):
            same = size  # broken off inside a word
        alike = lambda: SequenceMatcher(None, first, later, False).ratio()
        whole, waited = self.ends(end - 1), self.rest(again) > PAUSE
        filled = self.at[again] - self.at[again - 1] > 1  # an "um" stands between
        halted = waited or filled
        if end < again:  # the speaker says that it went wrong
            if same > 3 or size > 2 and same >= size - 1 or alike() > 0.6 and size > 2:
                return "take" if whole else "start", True
            return ("take" if whole else "start", False) if same > 1 and size <= 10 else None
        if same == size and filled and not whole:
            return "start" if size > 1 else "stutter", True
        if size == 1:
            if first[0] in LITTLE and not whole:
                thrice = first[0] in (self.said[again + 1 : again + 2] + self.said[max(0, at - 1) : at])
                opens = thrice or self.begins(at) or self.said[at - 1] in LEAD
                return "stutter", opens or mark not in ",;:" and first[0] != "her" and not self.named(at) or first[0] not in CLOSE
            chant = self.said[max(0, at - 3) : at + 4].count(first[0]) > 3  # a crowd, a refrain, or a recogniser that got stuck
            return ("stutter", False) if mark.isalnum() and len(first[0]) > 2 and first[0].isascii() and first[0] not in TWICE and not chant else None
        if mark.isalnum() and first[-1] in JOIN and not halted:
            return None  # six over twelve and six over twelve is a half
        over = first[-1] not in NEVER and (first[0] in self.said[again + size : again + size + 1] or first[-1] in self.said[max(0, at - 1) : at])  # and over and over
        if len(set(first)) < min(size, 3) or size < 3 and over or size < 4 and any(w["data"]["text"][-1] in ",;" for w in self.words[at : end - 1]):
            return None
        if any(self.ends(k) for k in range(again, again + same - 1)):  # what do we need to do? We need to sleep
            return None
        if same == size:
            if first[-1] in SELDOM and mark != "?":
                return "start", first[-1] in NEVER or (size > 2 or self.begins(at)) and (halted or mark.isalnum())  # how small you have to be to be carried
            if size < 3:
                return ("start", False) if mark.isalnum() else None
            if not self.begins(at) or size < 4 and not self.begins(again):
                return None if whole else ("start", False)
            if not whole:
                return "start", mark not in ",;:" or waited
            goes_on = not self.ends(again + size - 1)
            return ("start" if goes_on else "take", mark != "?" and waited and size > (4 if goes_on else 7)) if size > 3 else None
        if not self.begins(at):
            return None
        long = same >= LONG and self.begins(again)
        if stop := next((k for k in range(at, end - 1) if self.ends(k)), None):
            return ("take", False) if long and end - stop - 1 <= ASIDE else None  # whatever was said between
        begun = same > 2 or same > 1 and waited and (filled or not whole)
        if mark != "?" and (first[-1] in NEVER and waited and size - same < 9 or first[-1] in SELDOM and begun and size - same < max(4, same)):
            return "start", halted and first[-1] not in JOIN and (first[-1] in NEVER and (same > 1 or size < 4 and not whole and mark not in ",;:") or same > 2 + whole)
        if not whole and waited and (same > 1 and size - same < 4 or filled and same > 2):
            return "start", same > 2 and mark not in ",;:" and size - same < 4
        if whole and mark != "?" and 2 < size < 10 and not long:
            stem = lambda some: [w.split("'")[0] for w in some[:2]]
            if first[-1] in SELDOM and any(later[k : k + 2] == first[-2:] and not self.ends(again + k + 1) for k in (1, 2)):  # And everybody, you don't. And you don't have to
                return "start", False
            if first[0] in ("if", "when", "wenn", "si", "cuando", "quand") and first[-1] in SELDOM and waited and stem(first) == stem(later):  # If you have questions, you can. If you're cold
                return "start", False
        if whole and same > 3 and waited:  # the same sentence in other words
            held = {w for w in first[same:] if len(w) > 3 or w.isdigit()} - {"that", "this", "with"}
            if len(held) > 2 and len(held & set(self.said[again + same : again + 2 * size + 8])) >= 0.7 * len(held):
                return "take", False
        return ("take", False) if long or size > 4 and same > 2 and alike() > 0.75 and first[-1] in later[-4:] else None
