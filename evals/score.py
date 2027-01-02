"""Score timelines against the test set's truth.

    uv run python evals/score.py SET/truth PREDICTIONS [--json OUT]
    uv run python evals/score.py --self-check

PREDICTIONS holds NAME.json or the pack NAME.mp4.pavfmt/ for each clip, in the form skills/watch-video/references/timeline.md describes.
A true event counts once at most, and so does a predicted one. An event marked `optional` in the truth is not missed when absent, and more of the same inside its span is no false alarm.
A hand-labelled truth lists kinds it leaves out under `unscored`, and marks words whose time is only rough `approx`. `unknown` lists [kind, from, to]: what is told there cannot be judged, elsewhere that kind is complete.
"""

import argparse
import copy
import json
import os
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import cache
from itertools import islice, product
from pathlib import Path

import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # scipy sets 600 MB aside for its threads, none of which is used here
from scipy.optimize import linear_sum_assignment

# How far apart in ms two events may start and still be the same one. Wide enough to find them, the error is reported on its own.
REACH = {
    "cut": 100,
    "flash": 100,
    "beat": 70,
    "effect": 100,
    "word": 200,
    "pause": 200,
    "appear": 150,
    "vanish": 150,
    "change": 150,
    "freeze": 150,
}
REACH |= {"text": 400, "transition": 250, "move": 250, "camera": 400, "speed": 400, "section": 1000, "music": 2500, "speech": 500}
REACH |= {"duck": 300, "silence": 200, "fade_in": 700, "fade_out": 700}
NAMES = {"transition": "type", "camera": "move", "appear": "style", "effect": "shape", "section": "label", "text": "enter"}
SIDEWAYS = {"left": "pan_left", "right": "pan_right", "up": "tilt_up", "down": "tilt_down"}  # a camera that travels aside: the labels have no name of their own for it
CLAIMED = {"transition", "camera", "effect"}  # kinds whose name is half of what is told: a pan that is a zoom was not found
SPANS = {"transition", "camera", "move", "freeze", "speed", "text", "duck", "silence", "pause", "fade_in", "fade_out"}
LINK_REACH, SIGN_FROM = (150, 25)  # ms: how far each side of a link may be off, and the smallest offset whose sign matters


def plain(text):
    return re.sub(r"[^\w]+", " ", str(text).lower().replace("'", "")).strip()


def align(truth, guess):
    """Fewest edits between two sequences, and the pairs of places that agree."""
    cost = np.zeros((len(truth) + 1, len(guess) + 1), int)
    cost[:, 0], cost[0] = np.arange(len(truth) + 1), np.arange(len(guess) + 1)
    for i, a in enumerate(truth, 1):
        for j, b in enumerate(guess, 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (a != b), cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    i, j, same = len(truth), len(guess), []
    while i and j:
        if cost[i, j] == cost[i - 1, j - 1] + (truth[i - 1] != guess[j - 1]):
            i, j = i - 1, j - 1
            if truth[i] == guess[j]:
                same.append((i, j))
        elif cost[i, j] == cost[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return int(cost[-1, -1]), same[::-1]


def distance(a, b):
    """Fewest edits between two texts, a whole row of the table at a time in the bits of one number (Myers 1999, Hyyrö 2003). `align` also tells which places agree."""
    if not a or not b:
        return len(a) + len(b)
    where = defaultdict(int)
    for i, letter in enumerate(a):
        where[letter] |= 1 << i
    full, last = (1 << len(a)) - 1, 1 << (len(a) - 1)
    up, down, edits = full, 0, len(a)  # where the cell is one more, one less than the one above it
    for letter in b:
        same = where.get(letter, 0)
        across = (((same & up) + up) ^ up) | same
        more, less = down | ~(across | up) & full, up & across
        edits += bool(more & last) - bool(less & last)
        more, less = more << 1 | 1, less << 1
        either = same | down
        up, down = (less | ~(either | more)) & full, more & either & full
    return edits


ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}
SHORT = {"'re": ["are"], "'ll": ["will"], "'ve": ["have"], "'m": ["am"], "'d": ["would", "had"], "'s": ["is", "has", "us"]}
DEGREES = {"c": ["degreescelsius", "celsius"], "f": ["degreesfahrenheit", "fahrenheit"]}
UNITS = {"%": ["percent"], "°": ["degrees"], "km": ["kilometers", "kilometres"], "m": ["meters", "metres"], "kg": ["kilograms", "kilos"], "$": ["dollars"], "€": ["euros"], "£": ["pounds"]} | {d + k: v for k, v in DEGREES.items() for d in ("", "°")}


def cardinal(n):
    """Every way a number is said, without spaces: 2026 is two thousand twenty six, with an "and", or twenty twenty six."""
    if n < 20:
        return [ONES[n]]
    if n < 100:
        return [TENS[n // 10 - 2] + (ONES[n % 10] if n % 10 else "")]
    size, name = next(x for x in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")) if n >= x[0])
    heads, rest = [h + name for h in cardinal(n // size)] + ["a" + name] * (n // size == 1), n % size
    said = heads if not rest else [h + join + r for h in heads for r in cardinal(rest) for join in (("", "and") if rest < 100 else ("",))]
    return said + [a + b for a in cardinal(n // 100) for b in cardinal(n % 100)] * (1100 <= n < 2100 and n % 100 > 9)


@cache
def spoken_as(word, after_number=False):
    """What a written word can sound like, as letters without spaces. "10" and "ten" share one, "it's" and "it is", "55C" and "55 degrees Celsius"."""
    raw = re.sub(r"^[^\w$€£]+|[^\w%°]+$", "", word.lower().replace("’", "'"))
    forms = {re.sub(r"[^\w%°$€£]|_", "", raw)}
    if m := re.fullmatch(r"([$€£]?)(\d{1,3}(?:,\d{3})+|\d{1,12})(\.\d+)?(st|nd|rd|th)?(%|°[cf]?|[cf]|km|kg|m)?", raw):
        money, whole, part, place, unit = m.groups()
        numbers = cardinal(int(whole.replace(",", "")))
        if place:
            last = lambda n: next((n.removesuffix(k) + v for k, v in ORDINAL.items() if n.endswith(k)), n[:-1] + "ieth" if n.endswith("y") else n + "th")
            numbers = [last(n) for n in numbers]
        numbers = [n + ("point" + "".join(ONES[int(d)] for d in part[1:]) if part else "") for n in numbers]
        forms |= {n + u for n in numbers for u in UNITS.get(unit or money, [""])}
    if "'" in raw:
        for end, full in SHORT.items():
            forms |= {re.sub(r"\W", "", raw.removesuffix(end)) + f for f in full if raw.endswith(end)}
        if raw.endswith("n't"):
            forms.add({"can't": "cannot", "won't": "willnot", "shan't": "shallnot"}.get(raw, raw[:-3] + "not"))
    if after_number:
        forms |= {f for f in DEGREES.get(raw.lstrip("°"), ())} | set(UNITS.get(raw, ()))
    return frozenset(forms - {""})


def together(words, most=5):
    """(first, count, sound) for every one to `most` words in a row."""
    each = [spoken_as(w, i > 0 and (words[i - 1][-1:].isdigit() or words[i - 1].lower() == "degrees")) for i, w in enumerate(words)]
    return [(i, n, "".join(p)) for i in range(len(words)) for n in range(1, min(most, len(words) - i) + 1) for p in islice(product(*each[i : i + n]), 64)]


def hear(real, said):
    """Two rows of words laid beside each other. One word may be written as several: then none of them is wrong.

    Returns (place among `real`, kind of mistake) for every wrong, missing or invented word, and (i, count, j, count) for what is the same."""
    ones, others = ([row for row in together(side) if row[1] == 1] for side in (real, said))
    sounds = defaultdict(set)
    for j, n, sound in together(said):
        sounds[sound].add((j, n))
    equal = defaultdict(set)  # (where both end) -> how many words on each side
    for i, _, sound in ones:
        for j, n in sounds.get(sound, ()):
            equal[i + 1, j + n].add((1, n))
    sounds = defaultdict(set)
    for j, _, sound in others:
        sounds[sound].add(j)
    for i, n, sound in together(real):
        for j in sounds.get(sound, ()):
            equal[i + n, j + 1].add((n, 1))
    cost = [[*range(len(said) + 1)]]
    for i in range(1, len(real) + 1):
        row, above = [i], cost[-1]
        cost.append(row)
        for j in range(1, len(said) + 1):
            least = min(above[j - 1], above[j], row[-1]) + 1
            if (i, j) in equal:
                least = min(least, *(cost[i - a][j - b] for a, b in equal[i, j]))
            row.append(least)
    i, j, wrong, same = len(real), len(said), [], []
    while i or j:
        if pair_ := next(((a, b) for a, b in sorted(equal.get((i, j), ())) if cost[i][j] == cost[i - a][j - b]), None):
            i, j = i - pair_[0], j - pair_[1]
            same.append((i, pair_[0], j, pair_[1]))
        elif i and j and cost[i][j] == cost[i - 1][j - 1] + 1:
            i, j = i - 1, j - 1
            wrong.append((i, "misheard"))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            wrong.append((i, "missing"))
        else:
            j -= 1
            wrong.append((max(i - 1, 0), "invented"))
    return wrong, same[::-1]


def late(true, guess, side):
    """Signed error in ms. The designed edge and the visible one (2 % of the travel away from rest) are both right."""
    edges = [true[side]] + ([true["data"]["seen"][side == "end"]] if "seen" in true["data"] else [])
    return min((guess[side] - e for e in edges), key=abs)


def pair(truth, guesses, reach, cost=None):
    """One-to-one pairs of indices within `reach` with the lowest total cost."""
    if not truth or not guesses:
        return []
    far = np.array([[late(t, g, "start") for g in guesses] for t in truth])
    price = np.abs(far) / reach + (0 if cost is None else np.array([[cost(t, g) for g in guesses] for t in truth]))
    price = np.where(np.abs(far) <= reach, price, 1e6)
    return [(i, j) for i, j in zip(*linear_sum_assignment(price)) if price[i, j] < 1e6]


def middle(values):
    values = np.abs(values)
    return (
        {"n": len(values), "median": round(float(np.median(values)), 1), "p95": round(float(np.percentile(values, 95)), 1)}
        if len(values)
        else {"n": 0}
    )


def share(good, total):
    return round(100 * good / total, 1) if total else None


def unlike(true, guess):
    """Extra matching cost for events that start together: other words, another object, another name. Mostly wrong text is no match."""
    a, b = true["data"], guess["data"]
    if true["kind"] == "text":
        whole = plain(a["text"])
        off = distance(whole, plain(b.get("text", ""))) / max(len(whole), 1)
        return 2 * off if off <= 0.5 else 1e6
    box, other = a.get("box") or a.get("box_to"), b.get("box") or b.get("box_to")
    gap = np.hypot(*[(box[i] + box[i + 2] / 2 - other[i] - other[i + 2] / 2) / 500 for i in (0, 1)]) if box and other else 0
    name = NAMES.get(true["kind"])
    return min(gap, 2) + (0.3 if name and a.get(name) != b.get(name) else 0)


def same_name(true, guess):
    """Whether a report calls the event what it is. Who names nothing, or where the truth has no name for it, calls it nothing wrong."""
    name = NAMES[true["kind"]]
    a, b, *more = (SIDEWAYS.get(x, x) for x in (true["data"].get(name), guess["data"].get(name), *guess["data"].get("ways", ())))  # `ways`: "pans left or tilts up"
    return a in (b, *more) or None in (a, b) or "other" in (a, b)


def excused(true, guess):
    """Whether an optional event accounts for one more report: same kind, same name or for a text the same words, inside its span."""
    name = NAMES.get(true["kind"])
    alike = inside(guess["data"].get("text", ""), true["data"]["text"]) if true["kind"] == "text" else name not in true["data"] or true["data"][name] == guess["data"].get(name)
    reach = REACH[true["kind"]]
    return alike and true["start"] - reach <= guess["start"] <= max(true["end"], true["start"] + reach)


def inside(part, text):
    """Whether nearly all letters of one text stand in another, in order and close together."""
    a, b = plain(part).replace(" ", ""), plain(text).replace(" ", "")
    if len(a) < 4:
        return bool(a) and f" {plain(part)} " in f" {plain(text)} "
    blocks = [m for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks() if m.size > 1]
    return bool(blocks) and sum(m.size for m in blocks) >= 0.8 * len(a) and blocks[-1].b + blocks[-1].size - blocks[0].b <= 1.5 * len(a) + 2


def regrouped(kind, real, said, found):
    """Words that were told in other portions than in the truth: a block line by line, or two sentences as one. That is no mistake.

    Returns hits for true events nobody was paired with, and which reports are no false alarm."""
    reach, pairs, fine = REACH[kind], dict(found), set()
    together = lambda t, g: g["start"] - reach < t["end"] and t["start"] - reach < g["end"]
    hits = []
    for i, t in enumerate(real):
        parts = [j for j, g in enumerate(said) if j not in pairs.values() and together(t, g) and inside(g["data"].get("text", ""), t["data"]["text"])]
        fine.update(parts)
        if i in pairs:
            continue
        parts.sort(key=lambda j: (said[j]["data"].get("box") or [0, 0])[1] if kind == "text" else said[j]["start"])
        early = [j for j in parts if said[j]["start"] <= min((said[k]["start"] for k in parts), default=0) + 2 * reach]
        whole = " ".join(said[j]["data"]["text"] for j in parts)
        if parts and inside(t["data"]["text"], whole) and abs(min(said[j]["start"] for j in early) - t["start"]) <= reach:
            first = min((said[j] for j in early), key=lambda g: g["start"])
            hits.append((i, {**first, "end": max(said[j]["end"] for j in parts), "data": {**first["data"], "text": whole, "box": None}}))
            continue
        for j, g in enumerate(said):  # told as one with something else
            if abs(g["start"] - t["start"]) <= reach and inside(t["data"]["text"], g["data"].get("text", "")):
                hits.append((i, {**g, "data": {**g["data"], "text": t["data"]["text"], "box": None}}))
                fine.add(j)
                break
    return hits, fine


def judged(truth, guess):
    """kind -> (hits as (true, told) pairs, missed, false, whether the truth has none of it), for every kind the truth speaks of."""
    unknown = truth.get("unknown", ())  # [kind, from, to]: what is told of this kind there is neither right nor wrong. Elsewhere the truth has all of it
    left_out, found = set(truth.get("unscored", ())) - {kind for kind, *_ in unknown}, {}
    for kind in ({e["kind"] for side in (truth, guess) for e in side["events"]} & set(REACH)) - left_out:
        real = [s for e in truth["events"] if e["kind"] == kind for s in strokes(e)]
        said = [s for e in guess["events"] if e["kind"] == kind for s in strokes({"data": {}, **e})]
        if kind == "word":  # by what they say, in their order: times of published subtitles are too rough to tell words apart
            real, said = spoken(truth), spoken(guess, unknown)
            groups = hear(*([e["data"]["text"] for e in side] for side in (real, said)))[1]
            pairs = [(i + k, j + min(k, b - 1)) for i, a, j, b in groups for k in range(a)]
        else:
            pairs = pair(real, said, REACH[kind], lambda t, g: unlike(t, g) + 5 * bool(t["data"].get("optional")) if same_name(t, g) else 1e6) if kind in CLAIMED else []  # the right name first, and events that count before doubtful ones
            i_left, j_left = ([n for n in range(len(side)) if n not in {p[k] for p in pairs}] for k, side in enumerate((real, said)))
            pairs += [(i_left[i], j_left[j]) for i, j in pair([real[i] for i in i_left], [said[j] for j in j_left], REACH[kind], unlike if kind != "beat" else None)]
        spare = {i for i, e in enumerate(real) if e["data"].get("optional")}
        more, fine = regrouped(kind, real, said, pairs) if kind in ("text", "speech") else ([], {j + k for _, _, j, b in groups for k in range(b)} if kind == "word" else set())
        hits = [(real[i], said[j]) for i, j in pairs if i not in spare] + [(real[i], g) for i, g in more if i not in spare]
        met = {i for i, _ in (*pairs, *more)}
        missed = [t for i, t in enumerate(real) if i not in spare and i not in met]
        taken = {j for _, j in pairs} | fine  # an optional event that was told by another name is no invention either
        filmed = kind == "text" and truth.get("labelled") == "by hand"  # nobody lists every sign and every brand that gets into a filmed picture
        cannot_tell = lambda g: filmed and g["data"].get("role") in ("scene", "mark") or any(k == kind and a - REACH[kind] <= g["start"] and g["end"] <= b + REACH[kind] for k, a, b in unknown)
        false = [g for j, g in enumerate(said) if j not in taken and not any(excused(real[i], g) for i in spare) and not cannot_tell(g)]
        found[kind] = hits, missed, false, not real
    return found


def score(pairs):
    """`pairs` maps a clip to (truth, prediction). Returns one report over all clips."""
    kinds = sorted({e["kind"] for t, _ in pairs.values() for e in t["events"]} & set(REACH))
    tally = {k: Counter() for k in kinds}
    starts, ends, named, wrong = defaultdict(list), defaultdict(list), defaultdict(Counter), defaultdict(Counter)
    more = defaultdict(list)
    count = Counter()
    for truth, guess in pairs.values():
        for kind, (hits, missed, false, clean) in judged(truth, guess).items():
            if kind not in tally:
                continue
            row = tally[kind]
            row["found"] += len(hits)
            row["true"] += len(hits) + len(missed)
            row["said"] += len(hits) + len(false)
            if clean:
                row["false alarms"] += len(false)
            for t, g in hits:
                starts[kind].append(late(t, g, "start"))
                if kind in SPANS:
                    ends[kind].append(late(t, g, "end"))
                name = NAMES.get(kind)
                if name and name in t["data"]:
                    right = t["data"][name] == g["data"].get(name)
                    named[kind][right] += 1
                    if not right:
                        wrong[kind][f"{t['data'][name]} as {g['data'].get(name)}"] += 1
                compare(kind, t["data"], g["data"], more, count)
            if kind == "text":
                count["characters"] += sum(len(plain(t["data"]["text"])) for t in missed)
                count["character edits"] += sum(len(plain(t["data"]["text"])) for t in missed)
        left_out = set(truth.get("unscored", ()))
        for kind in tally:
            tally[kind]["clean clips"] += kind not in left_out and not any(e["kind"] == kind for e in truth["events"])
        if "word" not in left_out:
            words(truth, guess, more, count)
        links(truth, guess, count, more)
    report = {}
    for kind, row in tally.items():
        found, real, said = row["found"], row["true"], row["said"]
        line = {"true": real, "said": said, "found": found, "recall": share(found, real), "precision": share(found, said)}
        line["f1"] = share(2 * found, real + said)
        line["start_error_ms"] = middle(starts[kind])
        if kind in SPANS:
            line["end_error_ms"] = middle(ends[kind])
        if kind in named:
            line["named_right"] = share(named[kind][True], sum(named[kind].values()))
            line["named_wrong"] = dict(wrong[kind].most_common(5))
        line["false_alarms_where_absent"] = f"{row['false alarms']} in {row['clean clips']} clips"
        report[kind] = line
    return {"clips": len(pairs), "events": report, "detail": detail(more, count)}


def compare(kind, a, b, more, count):
    """What else can be checked once a true event and a predicted one are paired."""
    if kind == "text":
        whole = plain(a["text"])
        count["characters"] += len(whole)
        count["character edits"] += distance(whole, plain(b.get("text", "")))
        if "words" in a:
            mine = [(plain(w["text"]), w["start"]) for w in b.get("words") or []]
            _, same = align([plain(w["text"]) for w in a["words"]], [w for w, _ in mine])
            count["caption words"] += len(a["words"])
            count["caption words found"] += len(same)
            more["caption_word_ms"] += [mine[j][1] - a["words"][i]["start"] for i, j in same]
        if a.get("box") and b.get("box"):
            more["text_box_overlap"].append(overlap(a["box"], b["box"]))
    if kind == "move" and "ease" in a:
        count["eases"] += 1
        count["eases right"] += a["ease"] == b.get("ease")
        if a["ease"] != b.get("ease"):
            more["ease_wrong"].append(f"{a['ease']} as {b.get('ease')}")
        if a.get("overshoot") or b.get("overshoot"):
            more["overshoot_points"].append((b.get("overshoot") or 0) - a.get("overshoot", 0))
    if kind == "music":
        count["tempos"] += 1
        ratio = (b.get("tempo") or 1e-9) / a["tempo"]
        count["tempos right"] += abs(ratio - 1) <= 0.02
        count["tempos right or doubled or halved"] += min(abs(ratio / r - 1) for r in (0.5, 1, 2)) <= 0.02
        more["tempo_bpm"].append((b.get("tempo") or 0) - a["tempo"])
        if "key" in a:
            count["keys"] += 1
            count["keys right"] += a["key"] in (b.get("key"), b.get("or_key"))  # the same notes: which is home cannot be told
    if kind == "beat" and "down" in a:
        count["beats"] += 1
        count["downbeats right"] += bool(a["down"]) == bool(b.get("down"))
    if kind == "effect":
        for name, part in (("effect_peak_ms", "peak"), ("effect_pan", "pan"), ("effect_level_db", "level")):
            if part in a and part in b:
                more[name].append(b[part] - a[part])
    if kind == "duck" and "depth" in b:
        more["duck_depth_db"].append(abs(b["depth"]) - a["depth"])


def strokes(e: dict) -> list[dict]:
    """A row of strokes as so many events: a line that claims 45 is right or wrong 45 times."""
    times = e.get("data", {}).get("times")
    return [e] if not times else [{**e, "id": f"{e.get('id')}.{n}" if n else e.get("id"), "start": t, "end": t + e["end"] - times[-1]} for n, t in enumerate(times)]


def overlap(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    return both / (a[2] * a[3] + b[2] * b[3] - both)


def spoken(side, unknown=()):
    """The words of a timeline in their order, without those told where the truth does not know."""
    found = (e for e in side["events"] if e["kind"] == "word" and not any(k == "word" and a <= e["start"] <= b for k, a, b in unknown))
    return sorted(({"data": {}, **e} for e in found), key=lambda e: e["start"])


def words(truth, guess, more, count):
    """Word error rate over the whole clip, spoken and sung words apart, and timing of the words that were heard right. What is sung, the truth says (`sung`)."""
    real, said = spoken(truth), spoken(guess, truth.get("unknown", ()))
    wrong, same = hear(*([e["data"]["text"] for e in side] for side in (real, said)))
    sung = lambda i: i < len(real) and bool(real[i]["data"].get("sung"))
    for i, e in enumerate(real):
        count["sung words" if sung(i) else "spoken words"] += 1
    for i, _ in wrong:
        count["sung edits" if sung(i) else "word edits"] += 1
    for i, a, j, b in same:
        count["sung words heard" if sung(i) else "words heard"] += a
        count["fillers heard"] += sum(bool(e["data"].get("filler")) for e in real[i : i + a])
        if real[i]["data"].get("approx"):
            continue
        more["word_start_ms"].append(said[j]["start"] - real[i]["start"])
        more["word_end_ms"].append(said[j + b - 1]["end"] - real[i + a - 1]["end"])
    count["fillers"] += sum(bool(e["data"].get("filler")) for e in real)


def links(truth, guess, count, more):
    """A link is found when both its sound and its picture moment are. Sounds that belong to nothing seen must stay unlinked."""

    def ends(side, row):
        by_id = {e["id"]: e for e in side["events"]}
        sound = by_id[row["sound"]]
        heard = sound["end"] if row.get("point") == "end" else sound["data"].get(row.get("point"), sound["start"])
        return heard, heard - row["offset"]

    real = [(x, *ends(truth, x)) for x in truth["links"]]
    said = [(x, *ends(guess, x)) for x in guess.get("links", [])]
    count["links"] += len(real)
    count["links said"] += len(said)
    if real and said:
        gaps = np.array([[max(abs(a[1] - b[1]), abs(a[2] - b[2])) for b in said] for a in real])
        for i, j in zip(*linear_sum_assignment(np.minimum(gaps, 1e6))):
            if gaps[i, j] <= LINK_REACH:
                a, b = real[i][0]["offset"], said[j][0]["offset"]
                count["links found"] += 1
                more["link_offset_ms"].append(b - a)
                if abs(a) >= SIGN_FROM:
                    count["signs"] += 1
                    count["signs right"] += np.sign(a) == np.sign(b)
    alone = [
        e["start"]
        for e in truth["events"]
        if e["kind"] == "effect" and e["data"].get("offscreen") and e["id"] not in {x["sound"] for x in truth["links"]}
    ]
    count["sounds with no picture"] += len(alone)
    count["sounds with no picture, linked anyway"] += sum(any(abs(heard - a) <= 100 for _, heard, _ in said) for a in alone)


def detail(more, count):
    out = {name: middle(values) for name, values in more.items() if name not in ("ease_wrong", "text_box_overlap")}
    for name, good, total in (
        ("ease_right", "eases right", "eases"),
        ("text_character_error", "character edits", "characters"),
        ("caption_words_found", "caption words found", "caption words"),
        ("word_error", "word edits", "spoken words"),
        ("words_heard", "words heard", "spoken words"),
        ("sung_word_error", "sung edits", "sung words"),
        ("sung_words_heard", "sung words heard", "sung words"),
        ("fillers_heard", "fillers heard", "fillers"),
        ("tempo_right", "tempos right", "tempos"),
        ("tempo_right_or_octave", "tempos right or doubled or halved", "tempos"),
        ("key_right", "keys right", "keys"),
        ("downbeat_right", "downbeats right", "beats"),
        ("link_recall", "links found", "links"),
        ("link_precision", "links found", "links said"),
        ("lead_or_lag_right", "signs right", "signs"),
        ("lonely_sounds_linked_anyway", "sounds with no picture, linked anyway", "sounds with no picture"),
    ):
        out[name] = share(count[good], count[total])
    out["ease_wrong"] = dict(Counter(more["ease_wrong"]).most_common(8))
    out["text_box_overlap"] = round(float(np.mean(more["text_box_overlap"])), 3) if more["text_box_overlap"] else None
    return out


def load(truths, predictions):
    pairs = {}
    for path in sorted(truths.glob("*.json")):
        found = [p for p in (predictions / path.name, *predictions.glob(f"{path.stem}.*/timeline.json")) if p.exists()]
        guess = json.loads(found[0].read_text(encoding="utf-8")) if found else {"events": [], "links": []}
        if not found:
            print(f"{path.stem}: no prediction, everything in it counts as missed")
        pairs[path.stem] = json.loads(path.read_text(encoding="utf-8")), guess
    return pairs


def show(report):
    print(
        f"{report['clips']} clips\n{'kind':<12}{'true':>6}{'said':>6}{'recall':>8}{'prec':>7}{'F1':>7}{'median':>8}{'p95':>7}{'named':>7}  false alarms where absent"
    )
    for kind, r in report["events"].items():
        ms = r["start_error_ms"]
        cells = [r["true"], r["said"], r["recall"], r["precision"], r["f1"], ms.get("median"), ms.get("p95"), r.get("named_right")]
        text = ["-" if v is None else str(v) for v in cells]
        print(
            f"{kind:<12}{text[0]:>6}{text[1]:>6}{text[2]:>8}{text[3]:>7}{text[4]:>7}{text[5]:>8}{text[6]:>7}{text[7]:>7}  {r['false_alarms_where_absent']}"
        )
    for name, value in report["detail"].items():
        print(f"{name}: {value}")


def self_check(truths=None):
    def event(id, track, kind, start, end=None, **data):
        return {"id": id, "track": track, "kind": kind, "start": start, "end": start if end is None else end, "data": data}

    clip = {
        "events": [
            event("cut1", "picture", "cut", 1000),
            event("cut2", "picture", "cut", 1066),
            event("move1", "picture", "move", 2000, 2600, ease="out", box_to=[0, 0, 10, 10], seen=[2003, 2437]),
            event(
                "text1",
                "text",
                "text",
                500,
                1500,
                text="two words",
                box=[0, 0, 10, 10],
                words=[{"text": "two", "start": 500}, {"text": "words", "start": 700}],
            ),
            event("word1", "voice", "word", 520, 700, text="two"),
            event("word2", "voice", "word", 700, 1000, text="words"),
            event("music1", "music", "music", 0, 4000, tempo=120, key="A minor"),
            event("effect1", "sound", "effect", 2500, 2900, shape="impact", peak=2520, pan=0, level=6),
            event("effect2", "sound", "effect", 3500, 3600, shape="tone", peak=3510, pan=0, level=6, offscreen=True),
        ],
        "links": [{"sound": "effect1", "picture": "move1", "moment": "stop", "point": "onset", "offset": -100}],
    }
    for one, two in (("kitten", "sitting"), ("", "abc"), ("same", "same"), ("flaw of a long line", "lawn off a longer lie"), ("東京タワー", "東京の塔")):
        assert distance(one, two) == distance(two, one) == align(one, two)[0], (one, two)
    empty = {"events": [], "links": []}
    sets = {"built-in": {"a": (clip, clip), "b": (empty, empty)}}
    if truths:
        sets["set"] = {name: (t, t) for name, (t, _) in load_truth(truths).items()}
    for name, pairs in sets.items():
        report = score(pairs)
        for kind, line in report["events"].items():
            assert line["recall"] in (100, None) and line["precision"] in (100, None), (name, kind, line)
            assert line["start_error_ms"].get("p95", 0) == 0 and line.get("named_right", 100) == 100, (name, kind, line)
        d = report["detail"]
        assert d["word_error"] == d["text_character_error"] == d["lonely_sounds_linked_anyway"] == 0, d
        assert d["link_recall"] == d["link_precision"] == d["lead_or_lag_right"] == d["ease_right"] == d["tempo_right"] == 100, d

        shifted = {n: (t, copy.deepcopy(g)) for n, (t, g) in pairs.items()}
        for _, guess in shifted.values():
            for e in guess["events"]:
                e["start"], e["end"] = e["start"] + 20, e["end"] + 20
        report = score(shifted)
        for kind in {"cut", "effect", "word"} & set(report["events"]):
            line = report["events"][kind]
            assert line["recall"] == 100 and line["start_error_ms"]["median"] == 20, (name, kind, line)

    # One report must not count for two close cuts, and an invented event must cost precision.
    wrong = copy.deepcopy(clip)
    wrong["events"] = [e for e in wrong["events"] if e["id"] != "cut2"] + [event("cut3", "picture", "cut", 3000)]
    wrong["events"][1]["data"]["ease"] = "linear"
    wrong["events"][2]["data"]["text"] = "nothing alike"
    wrong["events"][3]["data"]["text"] = "too"
    wrong["events"][5]["data"]["tempo"] = 60
    wrong["links"][0]["offset"] = 40
    report = score({"a": (clip, wrong), "b": (empty, {"events": [event("cut1", "picture", "cut", 10)]})})
    cut, d = report["events"]["cut"], report["detail"]
    assert (cut["recall"], cut["found"], cut["said"]) == (50, 1, 3) and cut["false_alarms_where_absent"] == "1 in 1 clips", cut
    assert report["events"]["text"]["recall"] == 0, report["events"]["text"]
    assert (d["ease_right"], d["word_error"], d["tempo_right"], d["tempo_right_or_octave"], d["lead_or_lag_right"]) == (0, 50, 0, 100, 0), d
    assert score({"a": (clip, empty)})["events"]["cut"]["recall"] == 0
    maybe = {"events": [event("beat1", "music", "beat", 500, optional=True)], "links": []}
    for at, false in ((505, 0), (495, 0), (900, 1)):  # an optional beat is no false alarm when it is heard a little late or early
        heard = {"events": [event("beat1", "music", "beat", at)], "links": []}
        assert score({"a": (maybe, heard)})["events"]["beat"]["said"] == false, at
    # A block told line by line, and a sentence told as two, are right. What is told where the truth is not known is neither right nor wrong.
    line = lambda text, at, y=0: event("text1", "text", "text", at, 3000, text=text, box=[0, y, 9, 9])
    block = {"events": [line("first line second line", 1000)], "links": []}
    hits, missed, false, _ = judged(block, {"events": [line("first line", 1000), line("second line", 1100, 20), line("nonsense", 1000)]})["text"]
    assert len(hits) == 1 and not missed and [g["data"]["text"] for g in false] == ["nonsense"]
    shake = lambda at: event("camera1", "picture", "camera", at, at + 500, move="shake")
    some = {"events": [shake(1000)], "links": [], "unscored": ["camera"], "unknown": [["camera", 3000, 5000]]}
    hits, _, false, _ = judged(some, {"events": [shake(1000), shake(3200), shake(7000)]})["camera"]
    assert len(hits) == 1 and [g["start"] for g in false] == [7000]
    for one, two, edits in (
        ("it is ten", "it's 10", 0), ("we have liftoff at 55C", "we have lift off at 55 degrees Celsius", 0), ("in 2026 we can't", "in twenty twenty six we cannot", 0), ("the 21st of May", "the twenty-first of May", 0),
        ("cost 1,200 dollars", "cost $1,200", 0), ("55 °C", "fifty five degrees Celsius", 0), ("25% of it", "twenty five percent of it", 0), ("25% of it", "25 of it", 1), ("it's eleven", "it is twelve", 1), ("ten men", "two men", 1),
        ("go now", "go on now please", 2), ("its tail", "it is tail", 2), ("50 years", "15 years", 1), ("", "hello", 1), ("東 京 へ", "東 京 に", 1),
    ):
        assert len(hear(one.split(), two.split())[0]) == len(hear(two.split(), one.split())[0]) == edits, (one, two, hear(one.split(), two.split()))
    song = {"events": [event(f"word{i}", "voice", "word", 1000 * i, text=w, **({"sung": True} if i > 1 else {})) for i, w in enumerate(("say", "ten", "la", "li", "lo"))], "links": []}
    heard = {"events": [event(f"word{i}", "voice", "word", 5000 + 10 * i, text=w) for i, w in enumerate(("say", "10", "la", "lu"))], "links": []}
    d, (hits, missed, false, _) = score({"a": (song, heard)})["detail"], judged(song, heard)["word"]
    assert (d["word_error"], d["sung_word_error"], d["sung_words_heard"]) == (0, 66.7, 33.3) and len(hits) == 3 and len(missed) == 2 and [g["data"]["text"] for g in false] == ["lu"], d
    # Two moves at once: each report goes to the one it names, though the other is nearer. A report with a wrong name is paired last.
    move = lambda n, at, way: event(f"camera{n}", "picture", "camera", at, at + 900, move=way)
    hits, missed, false, _ = judged({"events": [move(1, 1000, "pan_left"), move(2, 1200, "tilt_up")]}, {"events": [move(1, 1020, "tilt_up"), move(2, 1180, "zoom_in")]})["camera"]
    assert [(t["data"]["move"], g["data"]["move"], same_name(t, g)) for t, g in hits] == [("tilt_up", "tilt_up", True), ("pan_left", "zoom_in", False)] and not missed and not false
    assert same_name(move(1, 0, "pan_left"), move(1, 0, "left")) and not same_name(move(1, 0, "pan_left"), move(1, 0, "right")) and not same_name(move(1, 0, "zoom_in"), move(1, 0, "forward"))
    doubtful = move(3, 1010, "pan_left")
    doubtful["data"]["optional"] = True
    assert len(judged({"events": [doubtful, move(1, 1200, "pan_left")]}, {"events": [move(1, 1020, "pan_left")]})["camera"][0]) == 1  # the one that counts, though the doubtful one is nearer
    # An optional event may be told by another name, or come in another way. Other words in its time are an invention all the same.
    maybe = {"events": [{**line("a sign", 1000), "data": {"text": "a sign", "enter": "cut", "optional": True}}, event("t1", "picture", "transition", 5000, 5400, type="whip", optional=True)], "links": []}
    told = [{**line(text, 1000), "data": {"text": text, "enter": enter}} for text, enter in (("a sign", "fade"), ("nonsense", "cut"))]
    found = judged(maybe, {"events": [*told, event("t1", "picture", "transition", 5000, 5400, type="dissolve")]})
    assert [g["data"]["text"] for g in found["text"][2]] == ["nonsense"] and not found["transition"][2] and not found["text"][0] and not found["text"][1]
    print("self-check passed")


def load_truth(folder):
    return {p.stem: (json.loads(p.read_text(encoding="utf-8")), None) for p in sorted(folder.glob("*.json"))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("truth", type=Path, nargs="?")
    parser.add_argument("predictions", type=Path, nargs="?")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--self-check", action="store_true", help="also checks the truth folder against itself when one is given")
    args = parser.parse_args()
    if args.self_check:
        self_check(args.truth)
    elif args.truth and args.predictions:
        result = score(load(args.truth, args.predictions))
        show(result)
        if args.json:
            args.json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    else:
        parser.error("give a truth folder and a predictions folder, or --self-check")
