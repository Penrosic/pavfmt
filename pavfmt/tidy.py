"""What could go out of a talk to a camera, and the files that take it out. It only proposes: the user says what goes.

Every cut lies on a frame, outside the words that stay, and where it is quiet: an editing program joins the sound there without a click.
"""

from __future__ import annotations

import textwrap
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterator
from fractions import Fraction
from functools import cached_property
from itertools import accumulate, pairwise
from math import ceil, floor
from pathlib import Path
from typing import NamedTuple

import av
import numpy as np

from .brief import LIMIT, UNSURE, clock, listed, many, shots_of
from .chapters import chapters
from .export import Edit, final_cut, premiere
from .hearing import butterworth, db, filtered, mel_bank, resample, runs
from .film import CLOSER, FILMS, HERTZ, SOUNDS, film, left_behind, new, pieces, put, recording, stays
from .pack import Pack, typed, wordless, write
from .slips import KINDS, STOP, Slip, habits, plain, slips
from .subtitles import captions, in_a_row, line_of, spoken, srt
from .times import on_clock, read, when
from .words import tokens

RATE, STEP = 16000, 5  # Hz, and ms between two measured levels
REST = 0.5  # s of a long pause that stay after a sentence. Inside one it is less
SAVES = 250  # ms. A pause that saves less stays as it is
MUSIC, PICTURE, SOUND = "music plays on and would jump", "something happens in the picture", "something is heard"
SHOWN = {"cut", "transition", "text"}  # events that a cut must not take out unasked
STIRS = {"appear", "vanish", "change", "move", "camera"}  # these too, where nobody is seen who may just have moved
LOUDER = 8  # dB over or under the rest of the talk that everybody hears
BEFORE, AFTER = 300, 600  # ms that stay before the first word and after the last
TRIES = 1_200_000  # ms of a talk that is written as sound unasked: an hour would take minutes
CALM = 2000  # ms that a picture stays as large as it is
NEAR = 60  # ms. Words are measured to about this
BREATH = 300  # ms around a slip that belong to it
ASKED = "part you asked for"
PAUSES = " The pauses go too: --skip silence leaves them."
BACK = set("he she it they that this these those him her them his their its there then and but so because which er sie es das dieser diese und aber él ella eso esto ellos y pero il elle ça cela ils et mais".split())  # words that point to what was said before
MANY = {ASKED: "parts you asked for", "remark": "remarks to oneself"}
HABITS = "you know", "like", "I mean", "okay", "right", "so", "well", "basically", "actually", "literally"  # what people say by habit. Who writes subtitles leaves out half of them: too few to cut them unasked


def kind(given: str) -> str:
    """A kind of cut, also as people call it."""
    word = given.lower().removesuffix("s")
    return {"pause": "silence", "um": "filler", "uh": "filler", "repeat": "take", "retake": "take"}.get(word, word)


class Cut(NamedTuple):
    """Times in ms, all on frames. It lies between the words `before` and `after`. `why` is empty for silence alone."""

    start: float
    end: float
    kinds: tuple[str, ...]
    why: str
    sure: bool
    before: int
    after: int

    def touches(self, start: float, end: float) -> bool:
        return start < self.end and end > self.start


class SoundEdit:
    """What `Edit` knows of a video, for a recording without a picture: its frames are hundredths of a second."""

    def __init__(self, pack: Pack):
        self.path, self.name = pack.media.path.resolve(), pack.media.path.stem
        self.own = self.rate = Fraction(100)
        self.fill, self.size = 1, (0, 0)
        self.whole = floor(pack.media.duration_ms / 10)


class Tidy:
    def __init__(self, pack: Pack, rest: float = REST, only: list[str] = [], skip: list[str] = [], also: list[str] = [], every: list[str] = [], keep: list[str] = []):
        """`only` and `skip` are kinds of cuts. `skip` and `also` may be times too: what stays after all, and what goes too. `every` are habits of speech that go everywhere, such as "you know". `keep`: nothing but these stretches stays, less the slips in them."""
        only, skip = ([kind(given) for given in some] for some in (only, skip))
        if wrong := [given for given in only if given not in KINDS] or [given for given in skip if given not in KINDS and not read(given)]:
            raise SystemExit(f"There is nothing called {wrong[0]} to cut. Kinds are {', '.join(KINDS)}, and --skip takes times too.")
        if not 0 <= rest <= 10:
            raise SystemExit("--pause takes seconds, such as 0.5.")
        self.events = pack.timeline["events"]
        self.words = sorted((e for e in self.events if e["kind"] == "word"), key=lambda e: e["start"])
        if not self.words:
            raise SystemExit(f"{wordless(pack.timeline)} There is nothing to tidy.")
        self.pack, self.rest = pack, rest * 1000
        self.seen = pack.timeline["source"].get("picture", True)
        self.edit = Edit(pack) if self.seen else SoundEdit(pack)
        self.length = float(self.edit.whole / self.edit.rate * 1000)
        self.kinds = [k for k in KINDS if (k in only or not only) and k not in skip]
        habit = [s for phrase in every for s in habits(self.words, phrase)]
        if lost := next((phrase for phrase in every if not habits(self.words, phrase)), ""):
            raise SystemExit(f"--every “{lost}”: nobody says that by itself, between two commas or stops. --also takes out words inside a sentence.")
        self.slips = [s for s in slips(self.words) if s.kind in self.kinds and not (s.kind != "filler" and any(h.first < s.stop and h.stop > s.first for h in habit))]
        self.slips = sorted([*self.slips, *habit])
        self.gone = {i for s in self.slips if s.sure for i in range(s.first, s.stop)}
        self.named: list[tuple[str, float, float]] = []  # stretches that go, as they were given
        self.answered: list[Cut] = []  # questions that were answered with yes
        self.dropped: list[tuple[float, float]] = []  # what lies between the stretches that alone stay
        self.left: list[tuple[float, float]] = []
        self.alone: list[Cut] = []  # the cuts without anything that was named
        self.cuts = sorted(self.propose())
        for given in skip:
            if given not in KINDS:
                self.leave(*(read(given, self.length) or when(given)), given)
        if len(skip) > sum(s in KINDS for s in skip):
            self.cuts = sorted(self.propose())
        self.alone, until = self.cuts, 0.0
        for start, end in sorted(read(given, self.length) or self.said(given) for given in keep) + [(self.length, self.length)] * bool(keep):
            if start > until:
                self.gone |= self.within(until, start)
                self.dropped.append((until, start))
            until = max(until, end)
        for given in also:
            self.take(*(read(given, self.length) or self.said(given)), given)
        if self.named or self.answered or self.dropped:
            self.cuts = sorted(self.propose())
        for given, start, end in self.named:
            if not any(c.sure and c.touches(start, end) for c in self.cuts):
                near = next((w for w in self.words if w["start"] < end and w["end"] > start), None)
                within = f" It is within “{near['data']['text']}”, {clock(near['start'])}-{clock(near['end'])}, and a word goes whole or stays." if near else ""
                raise SystemExit(f"--also {given}: nothing goes there.{within}")
        if not self.kept:
            raise SystemExit("Nothing would be left.")

    def leave(self, start: float, end: float, given: str) -> None:
        """Lets everything stay that a cut would take out at this time."""
        found = [c for c in self.cuts if c.touches(start - 11, end + 11)]
        if not found and len(self.kinds) == len(KINDS):  # else it may be one of a kind that stays anyway
            raise SystemExit(f"--skip {given}: nothing is cut there.")
        for c in found:
            self.gone -= set(range(c.before + 1, c.after))
            self.slips = [s for s in self.slips if not c.before < s.first < c.after]
            self.left.append((c.start, c.end))

    def said(self, given: str) -> tuple[float, float]:
        """From when to when these words are said, in what stays so far."""
        want, said = tokens(given), [(t, w) for i, w in enumerate(self.words) if i not in self.gone for t in tokens(w["data"]["text"])]
        found = [(said[k][1]["start"], said[k + len(want) - 1][1]["end"]) for k in range(len(said) - len(want) + 1) if want == [t for t, _ in said[k : k + len(want)]]]
        if len(found) != 1 or not want:
            times = f"said more than once: give the time, {' or '.join(f'{clock(a)}-{clock(b)}' for a, b in found[:6])}" if found else "not said like that, as measured"
            raise SystemExit(f"--also “{given}”: {times}.")
        return found[0]

    def take(self, start: float, end: float, given: str) -> None:
        """Takes out a stretch, or what was in question at this time."""
        row = next((c for c in self.alone if abs(c.start - start) < 11 and abs(c.end - end) < 11), None)  # as the list prints it: its edges may lie within a word that stays
        if row and row.sure:
            return
        if start < end and not row:
            self.gone |= self.within(start, end)
            self.named.append((given, start, end))
            return
        c = row or next((c for c in self.alone if not c.sure and c.touches(start - 11, start + 11)), None)
        if not c:
            raise SystemExit(f"--also {given}: there is no open question at that time. Give the stretch that is to go, as {clock(start)}-{clock(start + 2000)}.")
        self.gone |= set(range(c.before + 1, c.after))
        self.answered.append(c)

    def within(self, start: float, end: float) -> set[int]:
        """The words of which most lies in this stretch."""
        return {i for i, w in enumerate(self.words) if start < (w["start"] + w["end"]) / 2 < end}

    # ---- where it is quiet

    @cached_property
    def voice(self) -> np.ndarray:
        """The sound without rumble, enough of it to judge a voice."""
        size, high = 30 * HERTZ, butterworth(100, None, 2, RATE)  # half a minute at a time, with a second on each side
        part = lambda at: filtered(resample(self.whole[max(0, at - HERTZ) : at + size + HERTZ].mean(1), 1, HERTZ // RATE), high, RATE)[RATE * (at > 0) :][: 30 * RATE]
        return np.concatenate([part(at).astype(np.float32) for at in range(0, len(self.whole), size)])

    @cached_property
    def level(self) -> np.ndarray:
        """dB of every 5 ms."""
        size = RATE * STEP // 1000
        return db(np.square(self.voice[: len(self.voice) // size * size]).reshape(-1, size).mean(1))

    @cached_property
    def talk(self) -> float:
        """How loud the voice is."""
        return float(np.median(np.concatenate([self.level[int(w["start"] / STEP) : int(w["end"] / STEP) + 1] for w in self.words])))

    @cached_property
    def quiet(self) -> float:
        """dB. What is under it is heard as silence: near the quietest the room gets, or 40 dB under the voice."""
        between = np.ones(len(self.level), bool)
        for w in self.words:
            between[max(0, int(w["start"] / STEP) - 20) : int(w["end"] / STEP) + 20] = False
        room = float(np.percentile(self.level[between] if between.sum() > 40 else self.level, 20))
        return min(max(room + 6, self.talk - 40), self.talk - 15)

    def still(self, start: float, end: float) -> list[tuple[float, float]]:
        """Stretches of 20 ms or more, in ms, where it is quiet."""
        a = max(0, int(start / STEP))
        return [((a + i) * STEP, (a + j) * STEP) for i, j in runs(self.level[a : ceil(end / STEP)] < self.quiet) if j - i >= 4]

    def noise(self, start: float, end: float) -> float:
        """ms in which something is heard."""
        return end - start - sum(b - a for a, b in self.still(start, end))

    def loud(self, at: float) -> bool:
        """Whether the voice is heard at this moment."""
        return 0 < at < self.length and self.level[max(0, int(at / STEP) - 1) : int(at / STEP) + 1].max(initial=-120) > self.talk - 15

    def change(self, start: float, end: float) -> float:
        """How much the sound changes, in dB over all pitches, when what is between these two times goes."""
        size, (bank, _) = RATE // 100, mel_bank(RATE, 512, 32, 100, 7000)
        a, b = int(start * RATE / 1000), int(end * RATE / 1000)
        heard = [db(np.square(np.abs(np.fft.rfft(part * np.hanning(len(part)), 512))) @ bank.T + 1e-7) for part in (self.voice[max(0, a - size) : a], self.voice[b : b + size])]
        return float(np.abs(heard[0] - heard[1]).mean())

    @cached_property
    def usual(self) -> float:
        """The change that one in ten places inside words goes beyond."""
        inside = [at for w in self.words for at in np.arange(w["start"] + 20, w["end"] - 20, 40)]
        return float(np.percentile([self.change(at, at) for at in inside[:: len(inside) // 400 + 1]] or [0], 90))

    def frames(self, start: float, end: float) -> list[float]:
        """The times of all frames from here to there."""
        tick = float(1000 / self.edit.own)
        return [k * tick for k in range(ceil(start / tick), floor(end / tick) + 1)]

    def calm(self, start: float, end: float, near: float) -> float:
        """The frame nearest to a time at which it is quiet, or the quietest place of a stretch that never is."""
        spots = [(abs(min(max(near, a), b) - near), a, b) for a, b in self.still(start, end)]
        if spots:
            _, a, b = min(spots)
        else:
            first = max(0, int(start / STEP))
            a = b = (first + int(np.argmin(self.level[first : max(first + 1, ceil(end / STEP))]))) * STEP
        tick = float(1000 / self.edit.own)
        return min(self.frames(a, b) or self.frames(a - tick, b + tick), key=lambda t: abs(t - near))

    def edge(self, at: float, low: float, high: float) -> float:
        """The frame nearest to a time that was named, or at the edge of a word the quietest one near it."""
        tick = float(1000 / self.edit.own)
        if any(w["start"] - NEAR < at < w["end"] + NEAR for w in self.words):
            return self.calm(max(low, at - NEAR), min(high, at + NEAR), at)
        return min(self.frames(at - tick, at + tick), key=lambda t: abs(t - at))

    # ---- what goes

    def place(self, before: int, after: int, bare: bool = False, span: tuple[float, float] | None = None) -> tuple[float, float, bool] | None:
        """What to take out between two words that stay, and whether both ends of it are quiet. `before` is -1 ahead of the first word.

        `bare`: only what is said there, and nothing of the silence around it. `span`: this stretch in place of what is said."""
        inner = self.words[before + 1 : after]
        left = max((w["end"] for i, w in enumerate(self.words[max(0, before - 9) : before + 1], max(0, before - 9)) if i not in self.gone), default=0.0)  # another voice may still talk
        right = self.words[after]["start"] if after < len(self.words) else self.length
        first = inner[0]["start"] + 30 if inner else right
        last = max(w["end"] for w in inner) - 30 if inner else left
        first, last = span or (first, last)
        if bare:
            left, right = max(left, first - BREATH), min(right, last + BREATH)
        if before < 0:
            start, lead = 0.0, BEFORE
        if after == len(self.words):
            lag, end = AFTER, self.length
        if before >= 0 and after < len(self.words):
            text, rest = self.words[before]["data"]["text"], self.rest
            rest *= 1 if STOP.search(text) else 0.6 if text[-1] in ",;:，、；：،" else 0.4
            if bare or "silence" not in self.kinds:  # the longer of the two pauses was there without the slip too
                rest = max(rest, first - left, right - last)
            lag = min(first - left, rest / 2)
            lead = min(right - last, rest - lag)
            lag = min(first - left, rest - lead)
        if before >= 0:
            start = self.calm(left - 10, first, left + lag)
        if after < len(self.words):
            end = self.calm(last, right + 10, right - lead)
        clean = not (self.loud(start) or self.loud(end))
        if inner and not clean and 0 < start < end < self.length:  # words that run together: where does it sound least like a cut?
            starts = self.loud(start) and self.frames(left - 15, left + 35) or [start]
            ends = self.loud(end) and self.frames(right - 35, right + 15) or [end]
            most = 0.7 * (last - first + 60)  # of what is said must go
            pairs = [(a, b) for a in starts for b in ends]
            if after < len(self.words) and self.twin(inner[0], again := self.words[after]):  # from within a word to the same place in the same word: nothing loses an edge
                shift = again["start"] - inner[0]["start"]
                pairs += [(a, b) for a in self.frames(inner[0]["start"], inner[0]["end"] - 40) for b in self.frames(a + shift - 25, a + shift + 25) if b < again["end"] - 40]
            change, start, end = min((self.change(a, b) + 100 * (b - a < most), a, b) for a, b in pairs)
            clean = change < self.usual
        return (start, end, clean) if end > start else None

    @staticmethod
    def twin(one: dict, two: dict) -> bool:
        """The same word by the same voice."""
        return plain(one) == plain(two) and one["data"].get("speaker") == two["data"].get("speaker")

    def propose(self) -> Iterator[Cut]:
        stay = [-1, *(i for i in range(len(self.words)) if i not in self.gone), len(self.words)]
        for before, after in pairwise(stay):
            left, right = self.words[before]["end"] if before >= 0 else 0.0, self.words[after]["start"] if after < len(self.words) else self.length
            clipped = lambda some: [(max(a, left - 10), min(b, right + 10)) for a, b in some if min(b, right) - max(a, left) > 20]
            named, dropped = clipped((a, b) for _, a, b in self.named), clipped(self.dropped)
            answered = [c for c in self.answered if before <= c.before and c.after <= after]
            if named or dropped or answered:
                yield from self.as_named(before, after, named, dropped, answered)
            elif after - before > 1 or "silence" in self.kinds and not (0 <= before and after < len(self.words) and right - left < SAVES - 100):  # else nothing to win here
                yield from self.by_itself(before, after)
        for s in self.slips:
            if not s.sure and s.first not in self.gone:
                before, after = max(i for i in stay if i < s.first), min(i for i in stay if i >= s.stop)
                if found := self.place(before, after):
                    yield Cut(*found[:2], (s.kind,), self.tell(s.first - 1, s.stop, [s])[0][1], False, before, after)

    def by_itself(self, before: int, after: int) -> Iterator[Cut]:
        """What can go between two words that stay, sure or as a question."""
        if not (found := self.place(before, after)):
            return
        (start, end, clean), inner = found, after - before > 1
        parts = self.tell(before, after)
        cut = Cut(start, end, tuple(dict.fromkeys(kind for kind, _ in parts)) or ("silence",), "", True, before, after)
        if not inner and (end - start < SAVES or any(cut.touches(a, b) for a, b in self.left)):
            return
        doubt = self.doubt(cut, clean)
        if doubt == PICTURE and inner:  # the silence beside a slip may be the useful part
            a, b, clean = min(found, self.place(before, after, bare=True) or found, key=lambda f: f[1] - f[0])
            cut, doubt = cut._replace(start=a, end=b), self.doubt(cut._replace(start=a, end=b), clean, SHOWN)
        yield cut._replace(why=" · ".join(filter(None, [*(text for _, text in parts), doubt])), sure=not doubt)

    def as_named(self, before: int, after: int, named: list[tuple[float, float]], dropped: list[tuple[float, float]], answered: list[Cut]) -> Iterator[Cut]:
        """What goes between two words that stay, where something was named.

        A stretch goes as it was named, its words whole. What lies beside it goes only if it would have gone surely by itself."""
        alone = [c for c in self.alone if before <= c.before and c.after <= after]
        known = [*answered, *(c for c in alone if c.sure)]
        spans, pauses = ([(c.start, c.end) for c in known if (c.kinds == ("silence",) and c not in answered) == pause] for pause in (False, True))
        whole = []
        for a, b in named:
            for w in self.words[before + 1 : after]:
                if a < (w["start"] + w["end"]) / 2 < b:
                    a, b = min(a, w["start"]), max(b, w["end"])
                elif a < w["end"] and w["start"] < b:  # a slip in question, which stays
                    a, b = (a, w["start"]) if w["start"] > a else (w["end"], b)
            whole.append((a, b))
        some = sorted([*spans, *whole])
        near = some and self.place(before, after, span=(some[0][0], max(b for _, b in some)))
        if whole and near and all(self.silent(a, b, before, after, clean) for a, b, clean in [(near[0], some[0][0], not self.loud(near[0])), *((a, b, True) for (_, a), (b, _) in pairwise(some)), (max(b for _, b in some), near[1], not self.loud(near[1]))] if b > a):
            spans = [(min(near[0], some[0][0]), max(near[1], *(b for _, b in some)))]  # nothing but silence is beside it: as much of that stays as between any two words
        else:
            for a, b in whole:
                near = self.place(before, after, span=(a, b))
                spans.append((
                    near[0] if near and abs(near[0] - a) < NEAR else self.edge(a, a - NEAR, a + NEAR / 2),
                    near[1] if near and abs(near[1] - b) < NEAR else self.edge(b, b - NEAR / 2, b + NEAR),
                ))  # fmt: skip
            spans += pauses
        for a, b in dropped:  # the pause at the end of what stays belongs to it
            near = "silence" in self.kinds and after - before > 1 and self.place(before, after)
            spans.append((near[0] if near and near[0] >= a else self.edge(a, a, a + NEAR), near[1] if near and near[1] <= b else self.edge(b, b - NEAR, b)))
        if dropped and not whole:
            spans = [span for span in spans if span not in pauses or not any(span[0] < b and span[1] > a for a, b in spans if (a, b) not in pauses)]
        joined: list[tuple[float, float]] = []
        for a, b in sorted(span for span in spans if span[1] > span[0]):
            if joined and (a <= joined[-1][1] + NEAR or self.silent(joined[-1][1], a, before, after, True)):
                joined[-1] = joined[-1][0], max(b, joined[-1][1])
            else:
                joined.append((a, b))
        for a, b in joined:
            inside = [i for i in range(before + 1, after) if a < (self.words[i]["start"] + self.words[i]["end"]) / 2 < b]
            first = inside[0] - 1 if inside else max([before, *(i for i in range(before + 1, after) if self.words[i]["end"] <= a + NEAR)])
            parts = self.tell(first, inside[-1] + 1 if inside else first + 1)
            one = next((c for c in known if not inside and c.start <= a + NEAR and c.end >= b - NEAR), None)
            kinds = tuple(dict.fromkeys(kind for kind, _ in parts)) or (one.kinds if one else (ASKED,))
            yield Cut(a, b, kinds, " · ".join(text for _, text in parts) or ("" if one else ASKED), True, first, inside[-1] + 1 if inside else first + 1)
        yield from (c for c in alone if not c.sure and not any(c.touches(a, b) for a, b in joined))

    def silent(self, start: float, end: float, before: int, after: int, clean: bool) -> bool:
        """Whether this is a pause that would surely go by itself."""
        spared = [*self.left, *((c.start, c.end) for c in self.alone if not c.sure)]
        if "silence" not in self.kinds or any(a < end and b > start for a, b in spared) or any(w["start"] < end - NEAR / 2 and w["end"] > start + NEAR / 2 for w in self.words[before + 1 : after]):
            return False
        return not self.doubt(Cut(start, end, ("silence",), "", True, before, before + 1), clean)

    def doubt(self, cut: Cut, clean: bool, kinds: set[str] = SHOWN | STIRS) -> str:
        """Why this may be a bad cut. `kinds` are the events that it must not take out."""
        inside = [e for e in self.events if cut.start + 50 < e["start"] < cut.end - 50]
        if any(e["kind"] == "music" and e["start"] < cut.start and e["end"] > cut.end for e in self.events):
            return MUSIC
        inner = self.words[cut.before + 1 : cut.after]
        if any(e["kind"] in kinds and (e["kind"] in SHOWN or not self.faces(e["start"])) for e in inside):
            return PICTURE  # the silence after a click is the useful part of a screen recording
        stirs = [at for e in self.events if e["kind"] == "shot" for at in e["data"].get("stirs", ())]
        if STIRS <= kinds and any(cut.start + 50 < at < cut.end - 50 and not self.faces(at) for at in stirs):
            return PICTURE  # hands at work
        if inner and all(self.noise(w["start"], w["end"]) < 40 for w in inner):  # the recogniser heard it, but not then
            near = self.words[min(cut.after, len(self.words) - 1)]
            return f"nothing is heard at that time. It may come right before or within “{near['data']['text']}” at {clock(near['start'])}: if so, take it out there with --also FROM-TO"
        if inner:
            return "" if clean else "the words run together here: one may lose its edge"
        heard = not clean or self.noise(cut.start, cut.end) > max(200, 0.4 * (cut.end - cut.start)) or any(e["kind"] == "effect" and e.get("conf", 1) >= UNSURE for e in inside)
        return SOUND if heard else ""

    def faces(self, at: float) -> bool:
        """Whether somebody is seen: then what moves is mostly that person."""
        return any(s["start"] <= at < s["end"] and s["data"].get("people") for s in shots_of(self.pack.timeline))

    def tell(self, before: int, after: int, own: list[Slip] | None = None) -> list[tuple[str, str]]:
        """The kind of everything said between two words that stay, with its words."""
        quote = lambda a, b: "“" + in_a_row([w["data"]["text"] for w in self.words[a:b]]) + "”"
        found, at = [], before + 1
        for s in [s for s in self.slips if before < s.first < after and s.first in self.gone] if own is None else own:
            if s.first > at:
                found.append((ASKED, quote(at, s.first)))
            if s.first >= at:  # not a filler inside a take that goes as a whole
                again = clock(self.words[s.again]["start"]) if s.again else ""
                note = {"stutter": " said twice", "start": f" breaks off and begins again at {again}", "take": f" is said again at {again}", "remark": ", a remark to oneself?"}.get(s.kind, "")
                found.append((s.kind, quote(s.first, s.stop) + note))
                at = s.stop
        return found + ([(ASKED, quote(at, after))] if at < after else [])

    # ---- the tidied video

    @cached_property
    def kept(self) -> list[tuple[int, int]]:
        """What stays, as frames of the file."""
        edges = [0, *(round(float(t / 1000 * self.edit.own)) for c in self.cuts if c.sure for t in (c.start, c.end)), self.edit.whole // self.edit.fill]
        return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b > a]

    def then(self, ms: float) -> float:
        """Where a moment of the video is once the cuts are made. What is in a cut comes down to its join."""
        cuts, gone = self.done
        k = bisect_left(cuts, ms, key=lambda c: c.start)
        return ms - gone[k - 1] - (min(ms, cuts[k - 1].end) - cuts[k - 1].start) if k else ms

    @cached_property
    def done(self) -> tuple[list[Cut], list[float]]:
        """The cuts that are made, and how much was gone before each."""
        cuts = [c for c in self.cuts if c.sure]
        return cuts, [0.0, *accumulate(c.end - c.start for c in cuts)]

    @cached_property
    def jumps(self) -> list[tuple[float, float, tuple[float, float]]]:
        """Every second piece of a shot with a face in it, from when to when, and where the face is. Shown a little closer, its joins look like those of two cameras."""
        source, found = self.pack.timeline["source"], []
        ends = [c for c in self.cuts if c.sure and c.start > 0]
        for shot in shots_of(self.pack.timeline):
            faces = [p["box"] for p in shot["data"].get("people") or [] if p.get("box")]
            if not faces:
                continue
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            inside, near = [shot["start"], *(t for c in ends if shot["start"] < c.start and c.end < shot["end"] for t in (c.start, c.end)), shot["end"]], False
            since = shot["start"]
            for a, b in zip(inside[::2], inside[1::2]):
                if a > since and self.then(a) - self.then(since) >= CALM:  # not to and fro in every second
                    near, since = not near, a
                if near:
                    found.append((a, b, ((x + w / 2) / source["width"], (y + h / 2) / source["height"])))
        return found

    def closer(self, ms: float) -> tuple[float, float] | None:
        return next((point for a, b, point in self.jumps if a - 1 <= ms < b - 1), None)

    def after(self) -> dict:
        """The timeline of the tidied video, as far as it is known from this one."""
        left, last = [], "."
        cuts = self.done[0]
        gone = {i for c in cuts for i in range(c.before + 1, c.after)}
        out = {self.words[i]["id"] for i in gone}
        led = {self.words[i - 1]["id"] for i in gone if i and self.words[i]["data"].get("filler")}
        begun = {self.words[c.after]["id"]: self.words[c.before + 1]["start"] for c in cuts if c.before + 1 < c.after < len(self.words) and c.end > self.words[c.after]["start"]}  # joined within: it begins with what is left of the first one
        for e in self.events:
            at, end = self.then(begun.get(e["id"], e["start"])), self.then(e["end"])
            if e["id"] in out or at == end and e["end"] > e["start"]:
                continue
            e0, e1 = e["start"], e["end"]
            e = e | {"start": at, "end": end}
            if e["kind"] == "speech":
                stays = [w["data"]["text"] for w in self.words if w["id"] not in out and e0 <= w["start"] < e1 and w["data"].get("speaker") == e["data"].get("speaker")]
                if not stays:
                    continue
                e["data"] = e["data"] | {"text": in_a_row(stays)}
            if e["kind"] == "word":
                text = e["data"]["text"]
                text = text[:1].upper() + text[1:] if STOP.search(last) else text  # the middle of a sentence may begin one now
                last = text.rstrip(",") if e["id"] in led else text  # that comma belonged to the filler
                e["data"] = e["data"] | {"text": last}
            left.append(e)
        return self.pack.timeline | {"events": left, "source": self.pack.timeline["source"] | {"duration": self.then(self.length)}}

    @cached_property
    def whole(self) -> np.ndarray:
        """The sound of the whole video, in full quality."""
        return self.pack.media.audio(HERTZ, 2)

    def sound(self) -> Iterator[np.ndarray]:
        """The sound that stays, piece by piece."""
        return pieces(self.whole, self.edit.own, self.kept)

    @cached_property
    def begin(self) -> float:
        """s from the start of the file, where players begin to count, to the first frame that is shown."""
        with av.open(str(self.pack.media.path)) as box:
            return self.pack.media.origin / 1000 - (box.start_time or 0) / av.time_base

    def ffmpeg(self, sound: Path, out: Path) -> str:
        """One command that makes the same film. It counts frames from the first one shown, wherever the file's own times begin."""
        media = self.pack.media
        stays = "+".join(f"between(n,{a},{b - 1})" for a, b in self.kept)
        picture = f"[0:v]fps={self.edit.own}:start_time={self.begin:.4f},select='{stays}',setpts=N/FRAME_RATE/TB[v]"
        return f'ffmpeg -i {typed(media.path.resolve())} -i {typed(sound.resolve())} -filter_complex "{picture}" -map "[v]" -map 1:a -c:v libx264 -crf 18 -pix_fmt yuv420p -c:a copy {typed(out)}\n'

    def write_sound(self, path: Path) -> None:
        recording(self.sound(), path)


# ---- what the command prints


def listing(tidy: Tidy) -> str:
    """The talk from top to bottom with the cuts where they come."""
    lines, line, last, said = [], "", "", tidy.words
    first = {-1: "silence before the first word"}
    voices = {w["data"].get("speaker") for w in said}
    names = {e["data"]["speaker"]: e["data"]["name"] for e in tidy.events if e["kind"] == "name" and e["data"].get("speaker")}
    who = lambda w: f"{names.get(w['data'].get('speaker'), w['data'].get('speaker'))}: " if len(voices) > 1 else ""
    row = lambda sign, c: f"{sign} {clock(c.start)}-{clock(c.end)}  {(c.end - c.start) / 1000:.2f} s  {c.why or first.get(c.before) or 'silence'}"
    told: dict[int, list[Cut]] = {}
    for c in tidy.cuts:
        if c.sure:
            told.setdefault(c.before, []).append(c)
    asks = {c.before + 1: c for c in tidy.cuts if not c.sure and c.kinds != ("silence",)}
    stops = {e["end"] for e in tidy.events if e["kind"] == "speech"} | {said[c.after - 1]["end"] for c in asks.values()}
    for i in range(-1, len(said)):  # -1: before the first word
        if i >= 0 and i not in tidy.gone:
            word = said[i]["data"]["text"]
            line = (line[: -len(last)] + in_a_row([last, word]) if line.endswith(last) else f"{line} {word}") if line else f"  {clock(said[i]['start'])}{on_clock(said[i]['start'])}  {who(said[i])}{word}"
            last = word
        cuts, ask = told.get(i, []), asks.get(i + 1)
        if cuts and not cuts[0].why and line:
            line += f" [{clock(cuts[0].start)}-{clock(cuts[0].end)}]"
            cuts = cuts[1:]
        if line and (cuts or ask or i == len(said) - 1 or said[i]["end"] in stops):
            lines.append(line)
            line = ""
        lines += [row("-", c) for c in cuts]
        lines += [row("?", ask)] if ask else []
    return "\n".join(lines + staying(tidy))


def staying(tidy: Tidy) -> list[str]:
    spared = {why: [f"{clock(c.start)}-{clock(c.end)}" for c in tidy.cuts if not c.sure and c.kinds == ("silence",) and c.why == why and c.end - c.start > 500] for why in (PICTURE, SOUND, MUSIC)}
    return [f"  Silence that stays, because {why}: {', '.join(times)}" for why, times in spared.items() if times]


def summary(tidy: Tidy) -> str:
    name, sure = tidy.pack.timeline["source"]["file"], [c for c in tidy.cuts if c.sure]
    saved = sum(c.end - c.start for c in sure)
    if not sure:
        return f"{name}: {clock(tidy.length)} s, nothing that surely can go" + (", and something to decide." if any(c.kinds != ("silence",) for c in tidy.cuts) else ".")
    count = Counter(k for c in sure for k in c.kinds)
    told = listed([many(count[k], what, MANY.get(k)) for k, what in [*KINDS.items(), (ASKED, ASKED)] if count[k]])
    return f"{name}: {clock(tidy.length)} s, {clock(tidy.length - saved)} s after {many(len(sure), 'cut')}: {told}."


def wider(plan: Tidy) -> str:
    """What was named, and what went in its place, where that is more."""
    rows = []
    for given, start, end in plan.named:
        cuts = [c for c in plan.cuts if c.sure and c.touches(start, end)]
        if (first := min(c.start for c in cuts)) < start - 150 or max(c.end for c in cuts) > end + 150:
            rows.append(f"--also {given} took out {clock(first)}-{clock(max(c.end for c in cuts))}")
    return f"More went than was named, because a pause, a slip or the rest of a word beside it goes too: {', '.join(rows)}." if rows else ""


def account(plan: Tidy) -> str:
    """What went and what may still be a slip, with times, to be passed on as it stands."""
    rows = lambda cuts: [f"{clock(c.start)}-{clock(c.end)} {textwrap.shorten(c.why, 120, placeholder=' …')}" for c in cuts]
    some = lambda found: " · ".join(found[:12]) + (f" · and {len(found) - 12} more in cuts.txt" if len(found) > 12 else "") or "nothing"
    went = rows(c for c in plan.cuts if c.sure and c.why)
    left = rows(c for c in plan.cuts if not c.sure and c.kinds != ("silence",) and not plan.gone.issuperset(range(c.before + 1, c.after)))
    return f"Besides silences went: {some(went)}.\nStill in it, and maybe a slip: {some(left)}."


def pointing(plan: Tidy) -> str:
    """Pieces of a short version that begin with a word for something that was said before."""
    rows = []
    for a, b in plan.dropped:
        after = [w for i, w in enumerate(plan.words) if w["start"] > b - NEAR and i not in plan.gone][:4]
        if a and after and (tokens(after[0]["data"]["text"]) or [""])[0] in BACK:
            rows.append(f"{clock(after[0]['start'])} “{in_a_row([w['data']['text'] for w in after])}”")
    return f"Is it clear who or what is meant here, without what was before? {' · '.join(rows)}" if rows else ""


def habitual(plan: Tidy) -> str:
    """What is said by habit and still stays."""
    found = {phrase: n for phrase in HABITS if (n := sum(s.first not in plan.gone for s in habits(plan.words, phrase))) > 2}
    told = listed([f"“{phrase}” {n} times" for phrase, n in sorted(found.items(), key=lambda row: -row[1])[:4]]) if found else ""
    return f"Said by itself, maybe out of habit, and not cut: {told}. --every \"{max(found, key=found.get)}\" takes them all out." if found else ""


def faults(plan: Tidy) -> str:
    """Sentences that stay and are much louder or quieter than the rest, or distorted."""
    found = []
    for e in plan.events:
        if e["kind"] != "speech" or e["end"] - e["start"] < 800 or plan.then(e["end"]) == plan.then(e["start"]):
            continue
        own = np.concatenate([plan.level[int(w["start"] / STEP) : int(w["end"] / STEP) + 1] for w in plan.words if e["start"] <= w["start"] < e["end"]] or [plan.level[:0]])
        off = float(np.median(own)) - plan.talk if len(own) else 0
        told = [f"{abs(off):.0f} dB {'louder' if off > 0 else 'quieter'} than the rest"] if abs(off) >= LOUDER else []
        told += ["distorted: it was too loud for the microphone"] if clipped(plan.whole[int(e["start"] * HERTZ / 1000) : int(e["end"] * HERTZ / 1000)].mean(1)) else []
        if told:
            found.append(f"{clock(e['start'])}-{clock(e['end'])} {' and '.join(told)}")
    more = f"\nAnd {len(found) - 8} more." if len(found) > 8 else ""
    return "Sound that no cut mends:\n" + "\n".join(found[:8]) + more if found else ""


def clipped(sound: np.ndarray) -> bool:
    """Whether the tops of the waves are cut off: then many samples are as loud as the loudest. Otherwise the louder, the fewer."""
    sizes = np.abs(sound)
    counts = np.histogram(sizes, np.arange(0.3, 1.5, 0.1) * np.percentile(sizes, 99.9))[0]
    return any(counts[k] + counts[k + 1] > 1.2 * (counts[k - 1] + counts[k - 2] + 20) for k in range(2, len(counts) - 1))


def files(plan: Tidy) -> str:
    """Writes what makes these cuts elsewhere, and says what is what."""
    folder, name, after = plan.pack.folder / "tidy", plan.edit.name, plan.after()
    made = {
        f"{name}.srt": ("captions in the times of the new video", srt(captions(spoken(after["events"]), line_of(plan.edit.size)))),
        "chapters.txt": ("places for chapters in the new video, without titles", chapters(after)),
        f"{name}.csv": ("LosslessCut, with its smart cut on: else it cuts at key frames, seconds off", "".join(f"{float(a / plan.edit.own) + plan.begin:.3f},{float(b / plan.edit.own) + plan.begin:.3f},{n}\n" for n, (a, b) in enumerate(plan.kept, 1))),
    }
    if plan.seen:
        made |= programs(plan, folder, name)
    made = {file: (what, text) for file, (what, text) in made.items() if text}
    got = {file: put(folder / file, text, plan.pack.folder) for file, (_, text) in made.items()}
    sound = ""
    if plan.then(plan.length) < TRIES:
        plan.write_sound(folder / f"{name}.m4a")
        sound = f"{name}.m4a (how it will sound, for the user to hear first), "
    told = f"In {folder}: {sound}{', '.join(f'{got[file].name} ({what})' for file, (what, _) in made.items())}, cuts.txt (this list)." + (" It is long: --save NAME.m4a writes how it will sound." if not sound else "")
    return "\n".join([told, *(line for file in made for line in stays(folder / file, got[file]))])


def programs(plan: Tidy, folder: Path, name: str) -> dict[str, tuple[str, str]]:
    edit = Edit(plan.pack, plan.kept)
    for cut in plan.cuts:  # a marker on every join
        if cut.sure and 0 < cut.start and cut.end < plan.length:
            at = round(float(plan.then(cut.start) / 1000 * edit.rate))
            inside = ", within the voice: lay a crossfade of a frame over the sound" if plan.loud(cut.start) or plan.loud(cut.end) else ""
            edit.markers.append((at, at + 1, cut.why or "silence", f"{clock(cut.start)}-{clock(cut.end)} taken out{inside}"))
    return {
        f"{name}.xml": ("Premiere Pro and DaVinci Resolve", premiere(edit)),
        f"{name}.fcpxml": ("Final Cut Pro", final_cut(edit)),
        "ffmpeg.txt": ("the same as one ffmpeg command", plan.ffmpeg(folder / f"{name}.m4a", edit.path.with_name(f"{name}-tidy.mp4"))),
    }


def tidy(pack: Pack, rest: float, only: list[str], skip: list[str], also: list[str], save: Path | None, closer: bool = False, every: list[str] = [], keep: list[str] = []) -> str:
    plan = Tidy(pack, rest, only, skip, also, every, keep)
    text = listing(plan)
    write(pack.folder / "tidy" / "cuts.txt", f"{summary(plan)}\n{text}\n")
    if save:
        if not any(c.sure for c in plan.cuts):
            raise SystemExit("\n".join(["There is nothing to cut that is sure.", *staying(plan), *["Name with --also what shall go all the same."] * any(not c.sure for c in plan.cuts)]))
        seen = save.suffix.lower() in FILMS
        again = ", in place of the one before" if save.exists() else ""
        with new(save, (*FILMS, *SOUNDS) if plan.seen else tuple(SOUNDS), pack.folder) as part:
            if seen:
                film(pack.media, plan.edit.own, plan.kept, plan.sound(), part, closer=plan.closer if closer else lambda ms: None)
            else:
                plan.write_sound(part)
        jumps = f" {many(len(plan.jumps), 'piece')} of it {'is' if len(plan.jumps) == 1 else 'are'} shown {CLOSER - 1:.0%} closer, so that the joins look meant." if closer else ""
        if closer and not plan.jumps:
            jumps = " Nothing is shown closer: no shot with a face is joined within."
        said = in_a_row([e["data"]["text"] for e in plan.after()["events"] if e["kind"] == "word"])
        return f"{summary(plan)}\n{''.join(line + chr(10) for line in (pointing(plan), wider(plan)) if line)}Saved as {save}{again}.{jumps} {pack.media.path.name} is as it was.{left_behind(pack.media, seen)}\n{account(plan)}\nNobody has watched or heard it, and its loudness is as it was.\nNow it says, and that needs no measuring again: {textwrap.shorten(said, 3000, placeholder=' …')}\nThe same cuts: {files(plan)}"
    if len(text) > LIMIT:
        text = text[:LIMIT].rsplit("\n", 1)[0] + f"\nThe rest is in {pack.folder / 'tidy' / 'cuts.txt'}."
    made = files(plan) if any(c.sure for c in plan.cuts) else ""
    if plan.jumps:
        made += "\nThe picture jumps at the joins. With --closer every second piece of it is shown a little closer, as if by a second camera."
    return "\n\n".join(filter(None, [summary(plan) + " Nothing has been cut yet." + PAUSES * (len(plan.kinds) > 1 and any(c.sure and c.kinds == ("silence",) for c in plan.cuts)), pointing(plan), wider(plan), text, habitual(plan), faults(plan), account(plan) if only or skip or also or every or keep else "", made]))
