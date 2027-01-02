"""How somebody talks, in numbers: pace, pauses, fillers, melody, questions. What to make of them is for the reader to say."""

from __future__ import annotations

import re
from collections import Counter
from itertools import pairwise
from statistics import median, quantiles
from textwrap import shorten

from .brief import NO_SPACES, clock, listed, many
from .pack import wordless
from .slips import KINDS, slips
from .subtitles import in_a_row
from .times import on_clock, told
from .words import tokens

MINUTE = 60_000
PAUSE = 500  # ms. Shorter gaps belong to the flow
MINOR, FEW = 0.1, 20  # who says less than this share of the words, or fewer, is not judged
PIECE = 20_000  # ms over which melody is compared
FLAT = 2.0  # semitones between the lower and the upper quarter of the words: under that a voice sounds even
OFTEN = ("you know", "i mean", "kind of", "sort of", "basically", "actually", "literally", "honestly", "obviously", "just", "really", "like", "right", "okay")  # only counted: they may be meant


class Voice:
    """What one person says: `turns` are the stretches in which nobody else does."""

    def __init__(self, who: str | None, words: list[dict], lines: list[dict]):
        self.who, self.words, self.turns = who, [w for w in words if w["data"].get("speaker") == who], []
        last = None
        for w in words:
            if w["data"].get("speaker") == who:
                if last is None:
                    self.turns.append([])
                self.turns[-1].append(w)
            last = w if w["data"].get("speaker") == who else None
        self.gaps = [(a["end"], b["start"] - a["end"]) for turn in self.turns for a, b in pairwise(turn)]
        self.length = sum(t[-1]["end"] - t[0]["start"] for t in self.turns)
        self.minutes = self.length / MINUTE
        self.lines, self.everybody = [e for e in lines if e["data"].get("speaker") == who], words

    def told(self) -> list[str]:
        if sung := sum(bool(w["data"].get("sung")) for w in self.words):
            if 2 * sung > len(self.words):
                return [f"Sung: {sung} of {many(len(self.words), 'word')}. Pace and pauses of a song say nothing about how somebody talks."]
        return [line for line in (self.pace(), self.pauses(), self.fillers(), self.restarts(), self.melody(), self.questions()) if line]

    def pace(self) -> str:
        """Words a minute, with the pauses in them as a listener hears it, and without."""
        talking = self.length - sum(g for _, g in self.gaps if g >= PAUSE)
        told = f"Pace: {len(self.words) * MINUTE / self.length:.0f} {unit(self.words)}s a minute" + (f", {len(self.words) * MINUTE / talking:.0f} without the pauses." if talking < self.length else ", without a pause.")
        by = []
        for k in range(int(self.words[-1]["end"] // MINUTE) + 1):
            inside = [[w for w in t if w["start"] // MINUTE == k] for t in self.turns]
            span = sum(t[-1]["end"] - t[0]["start"] for t in inside if t)
            if span > MINUTE / 3:
                by.append(f"{k}:00 {sum(map(len, inside)) * MINUTE / span:.0f}")
        return told + (f" By minute: {', '.join(by)}." if len(by) > 1 else "")

    def pauses(self) -> str:
        begin, runs = [], []
        for turn in self.turns:
            start = turn[0]["start"]
            for a, b in pairwise(turn):
                if b["start"] - a["end"] >= PAUSE:
                    runs.append((a["end"] - start, start))
                    start = b["start"]
            runs.append((turn[-1]["end"] - start, start))
        best, at = max(runs)
        breathless = f"Longest stretch without a pause of half a second: {best / 1000:.1f} s, {clock(at)}-{clock(at + best)}{on_clock(at)}."
        long = [(g, end) for end, g in self.gaps if g >= PAUSE]
        if not long:
            return f"Pauses: none of half a second. {breathless}"
        top = listed([f"{g / 1000:.1f} s at {clock(end)}{on_clock(end)}" for g, end in sorted(long, reverse=True)[:3]])
        half = f", half of them over {median(g for g, _ in long) / 1000:.1f} s. The longest" if len(long) > 3 else ""
        return f"Pauses: {len(long)} of half a second or more{half}: {top}. {breathless}"

    def fillers(self) -> str:
        found = [w for w in self.words if w["data"].get("filler")]
        kinds = Counter(" ".join(tokens(w["data"]["text"])) for w in found)
        at = ", ".join(clock(w["start"]) for w in found[:20]) + (" …" if len(found) > 20 else "")
        often = f", {len(found) / self.minutes:.1f} a minute" if self.minutes > 0.5 else f" in {self.length / 1000:.0f} s"
        told = f"Fillers: {len(found)}{often}: {', '.join(f'{w} {n}' for w, n in kinds.most_common())}. At {at}." if found else "Fillers: none heard."
        said = " ".join(t for w in self.words for t in tokens(w["data"]["text"]))
        often = {c: n for c in OFTEN if (n := len(re.findall(rf"\b{c}\b", said))) > max(2, self.minutes)}
        return told + (f" Said often, meant or not: {', '.join(f'“{c}” {n}' for c, n in sorted(often.items(), key=lambda row: -row[1]))}." if often else "")

    def restarts(self) -> str:
        said = lambda s: in_a_row([w["data"]["text"] for w in self.words[s.first : s.stop]])
        sure, maybe = ([f"{clock(self.words[s.first]['start'])} “{shorten(said(s), 60, placeholder=' …')}” {KINDS[s.kind]}" for s in slips(self.words) if s.sure == known and s.kind not in ("filler", "remark")] for known in (True, False))
        found = [f"Begins again: {many(len(sure), 'time')}: {', '.join(sure[:12])}{' …' if len(sure) > 12 else ''}."] if sure else []
        found += [f"{'Maybe' if sure else 'Begins again, maybe'} {many(len(maybe), 'more time' if sure else 'time')}, or meant so: {', '.join(maybe[:6])}{' …' if len(maybe) > 6 else ''}."] if maybe else []
        return " ".join(found)

    def melody(self) -> str:
        """How far the pitch of the words spreads, and where it hardly does."""
        pitched = [w for w in self.words if "pitch" in w["data"]]
        if len(pitched) < FEW:
            return ""
        even: list[list[float]] = []
        for k, w in enumerate(pitched):
            near = [v for v in pitched[k : k + 120] if v["start"] < w["start"] + PIECE]
            if len(near) >= FEW and near[-1]["end"] - w["start"] > PIECE / 2 and spread(near) < FLAT:
                if even and w["start"] <= even[-1][1]:
                    even[-1][1] = near[-1]["end"]
                else:
                    even.append([w["start"], near[-1]["end"]])
        told = f"Melody: half of the words lie within {spread(pitched):.1f} semitones."
        return told + (f" Even, under {FLAT:.0f}, in {', '.join(f'{clock(a)}-{clock(b)}' for a, b in even[:8])}." if even else "")

    def questions(self) -> str:
        asked = []
        for e in self.lines:
            if e["data"]["text"].rstrip("\"”’)").endswith(("?", "？", "؟")):
                then = next((w for w in self.everybody if w["start"] >= e["end"] - 1), None)
                wait = f"{(then['start'] - e['end']) / 1000:.1f} s until {'the same voice goes on' if then['data'].get('speaker') == self.who else 'somebody else speaks'}" if then else "nobody speaks after it"
                asked.append(f"{clock(e['start'])} “{' '.join(e['data']['text'].split()[-8:])}” {wait}")
        return f"Questions: {len(asked)}. {'; '.join(asked[:12])}{' …' if len(asked) > 12 else ''}." if asked else ""


def spread(words: list[dict]) -> float:
    low, _, high = quantiles([w["data"]["pitch"] for w in words], n=4)
    return high - low


def unit(words: list[dict]) -> str:
    return "sign" if 2 * sum(NO_SPACES.search(w["data"]["text"]) is not None for w in words) > len(words) else "word"


def talk(timeline: dict) -> str:
    source, events = timeline["source"], timeline["events"]
    words, lines = (sorted((e for e in events if e["kind"] == kind), key=lambda e: e["start"]) for kind in ("word", "speech"))
    if not words:
        raise SystemExit(wordless(timeline))
    share = Counter(w["data"].get("speaker") for w in words)
    names = {e["data"]["speaker"]: f"{e['data']['name']}{'' if e['data'].get('sure') else '?'}, " for e in events if e["kind"] == "name" and e["data"].get("speaker")}
    title = lambda who: f"{names.get(who, '')}{who}, {100 * share[who] / len(words):.0f}% of the words"
    found = [f"ONLY {' to '.join(map(told, source['part']))} was measured, so this is about that part."] if "part" in source else []
    found.append(f"{source['file']}: {many(len(words), unit(words))} from {clock(words[0]['start'])} to {clock(words[-1]['end'])}, by {many(len(share), 'voice')}.")
    judged = [who for who, count in share.most_common() if count >= max(FEW, MINOR * len(words))]
    if len(words) < 5:
        found.append("Too few words to judge how anybody talks.")
    elif len(share) == 1:
        found.append("\n".join(Voice(*share, words, lines).told()))
    elif not judged:
        everybody = Voice(None, [w | {"data": {k: v for k, v in w["data"].items() if k != "speaker"}} for w in words], [])
        found.append("\n".join(["## All together", everybody.pace(), everybody.pauses(), everybody.fillers()]))
    found += ["\n".join([f"## {title(who)}", *Voice(who, words, lines).told()]) for who in judged if len(share) > 1]
    if few := [title(who) for who, _ in share.most_common() if who not in judged] if len(share) > 1 else []:
        found.append(f"Too few words to judge: {'; '.join(few)}.")
    return "\n\n".join([*found, "All of it is measured. Whether it is good or bad depends on who listens."])
