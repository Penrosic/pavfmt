"""How somebody talks, in numbers: pace, pauses, fillers, melody, questions. What to make of them is for the reader to say."""

from __future__ import annotations

import re
from collections import Counter
from itertools import pairwise
from statistics import median, quantiles

from .brief import NO_SPACES, clock, listed, many
from .slips import KINDS, slips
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
        self.minutes = max(self.length / MINUTE, 0.5)
        self.lines, self.everybody = [e for e in lines if e["data"].get("speaker") == who], words

    def told(self) -> list[str]:
        return [line for line in (self.pace(), self.pauses(), self.fillers(), self.restarts(), self.melody(), self.questions()) if line]

    def pace(self) -> str:
        """Words a minute, with the pauses in them as a listener hears it, and without."""
        talking = self.length - sum(g for _, g in self.gaps if g >= PAUSE)
        unit = "signs" if sum(NO_SPACES.search(w["data"]["text"]) is not None for w in self.words) > len(self.words) / 2 else "words"
        told = f"Pace: {len(self.words) * MINUTE / self.length:.0f} {unit} a minute" + (f", {len(self.words) * MINUTE / talking:.0f} without the pauses." if talking < self.length else ", without a pause.")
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
        breathless = f"Longest stretch without a pause of half a second: {best / 1000:.1f} s, {clock(at)}-{clock(at + best)}."
        long = [(g, end) for end, g in self.gaps if g >= PAUSE]
        if not long:
            return f"Pauses: none of half a second. {breathless}"
        top = listed([f"{g / 1000:.1f} s at {clock(end)}" for g, end in sorted(long, reverse=True)[:3]])
        return f"Pauses: {len(long)} of half a second or more, half of them over {median(g for g, _ in long) / 1000:.1f} s. The longest: {top}. {breathless}"

    def fillers(self) -> str:
        found = [w for w in self.words if w["data"].get("filler")]
        kinds = Counter(" ".join(tokens(w["data"]["text"])) for w in found)
        at = ", ".join(clock(w["start"]) for w in found[:20]) + (" …" if len(found) > 20 else "")
        told = f"Fillers: {len(found)}, {len(found) / self.minutes:.1f} a minute: {', '.join(f'{w} {n}' for w, n in kinds.most_common())}. At {at}." if found else "Fillers: none heard."
        said = " ".join(t for w in self.words for t in tokens(w["data"]["text"]))
        often = {c: n for c in OFTEN if (n := len(re.findall(rf"\b{c}\b", said))) > max(2, self.minutes)}
        return told + (f" Said often, meant or not: {', '.join(f'“{c}” {n}' for c, n in sorted(often.items(), key=lambda row: -row[1]))}." if often else "")

    def restarts(self) -> str:
        found = [f"{clock(self.words[s.first]['start'])} {KINDS[s.kind]}" for s in slips(self.words) if s.sure and s.kind != "filler"]
        return f"Begins again: {many(len(found), 'time')}, {', '.join(found[:12])}." if found else ""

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


def talk(timeline: dict) -> str:
    events, name = timeline["events"], timeline["source"]["file"]
    words, lines = (sorted((e for e in events if e["kind"] == kind), key=lambda e: e["start"]) for kind in ("word", "speech"))
    if not words:
        raise SystemExit(f"Nobody talks in {name}, as measured.")
    share = Counter(w["data"].get("speaker") for w in words)
    found = [f"{name}: {many(len(words), 'word')} from {clock(words[0]['start'])} to {clock(words[-1]['end'])}, by {many(len(share), 'voice')}."]
    for who, count in share.most_common():
        if count >= max(FEW, MINOR * len(words)) or len(share) == 1:
            title = [f"## {who}, {100 * count / len(words):.0f}% of the words"] if len(share) > 1 else []
            found.append("\n".join(title + Voice(who, words, lines).told()))
    return "\n\n".join([*found, "All of it is measured. Whether it is good or bad depends on who listens."])
