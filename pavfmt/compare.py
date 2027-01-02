"""Is a copy of a video right, and if not, what has to change? And how do two different edits differ?

Works on two finished packs. Shots are paired by what they show and by their order, never by time: one shot that is too long
moves everything after it, and that is one fault, not twenty. The rest is then compared on the clock of its own shot.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from collections import defaultdict
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import cached_property, lru_cache
from itertools import pairwise, product
from math import erfc
from statistics import median, median_low

import cv2
import numpy as np

from .brief import CLEAR, STAGES, UNSURE, Brief, _covers, box, clock, colour, ease, listed, many, shots_of, span, tell
from .hearing import RATE, bridged, db, levels, mean_near, mel, rank_near, runs
from .library import path
from .links import POINT
from .look import against, sound_against
from .pack import SCHEMA, Pack, tool
from .scan import BLOCK, block_likeness, likeness, tiles
from .sheets import stands_for
from .words import tokens

MOST = 12  # faults told in full. More are only counted: fixing the first ones changes the rest
STILL = 400  # pixels, the long side of the stills that are compared
ALIKE = 0.5  # likeness from which two stills show the same picture
STEP = 50  # ms, for which the sound has one level
QUIET = -70  # dBFS. Below it nothing is heard


class Side:
    """One of the two videos. `fit` brings its times and pixels to those of the other."""

    def __init__(self, pack: Pack):
        self.pack, self.timeline, self.source = pack, pack.timeline, pack.timeline["source"]
        self.has = set(self.source.get("measured", STAGES))
        self.tick = 1000 / self.source["fps"]
        brief = Brief(self.timeline, [], 1, 0, float("inf"))
        self.notice = {e["id"]: 0 if brief.faint(e) else brief.notice(e) for e in self.timeline["events"] if e["track"] == "picture"}
        self.links = brief.links
        self.single = singly(self.timeline["events"])
        self.fit(1, 1, 1)

    def fit(self, time: float, x: float, y: float, sound: float = 1) -> None:
        """`sound` is a pace of its own for everything that is heard."""

        def moved(e: dict) -> dict:
            d, time = dict(e["data"]), self.time * (1 if e["track"] in ("picture", "text") else sound)
            d |= {k: d[k] * time for k in ("onset", "peak") if k in d and e["kind"] != "loudness"}
            d |= {k: [v * s for v, s in zip(d[k], (x, y, x, y))] for k in ("box", "box_from", "box_to") if k in d}
            d |= {"height": d["height"] * y} if "height" in d else {}
            d |= {"tempo": d["tempo"] / time} if d.get("tempo") else {}
            d |= {"amount": d["amount"] * x} if d.get("move", "").startswith(("pan", "tilt", "shake")) and "amount" in d else {}
            return e | {"start": e["start"] * time, "end": e["end"] * time, "data": d}

        self.time, self.scale, self.sound = time, (x, y), sound
        self.events = [moved(e) for e in self.single]
        self.by_id = {e["id"]: moved(e) for e in self.timeline["events"]}
        self.shots = shots_of({"events": self.events, "source": self.source | {"duration": self.source["duration"] * time}})
        self.starts = [s["start"] for s in self.shots]
        self.length = self.source["duration"] * time
        self.joins = {round(e["start"]): e for e in self.of("cut", "transition") if e["data"].get("type") != "fade_out"}

    def of(self, *kinds: str) -> list[dict]:
        return sorted((e for e in self.events if e["kind"] in kinds), key=lambda e: e["start"])

    def shot_at(self, ms: float) -> int:
        return max(0, bisect_right(self.starts, ms + 1) - 1)

    def lasts(self, k: int) -> float:
        return self.shots[k]["end"] - self.shots[k]["start"]

    def join(self, k: int) -> dict:
        """The cut or transition that shot k begins with."""
        return self.joins.get(round(self.starts[k])) or {"id": "", "kind": "cut", "start": self.starts[k], "end": self.starts[k], "data": {}}

    @cached_property
    def tokens(self) -> list[set]:
        """Words said or shown in each shot."""
        found = [set() for _ in self.shots]
        for e in self.of("word", "text"):
            found[self.shot_at(e["start"])] |= set(plain(e["data"]["text"]).split())
        return found

    @cached_property
    def stills(self) -> np.ndarray | None:
        """One picture of each shot in colour, (n, h, w, 3), or None when neither the pack nor the video has them."""
        shots, w, h = shots_of(self.timeline), self.source["width"], self.source["height"]
        size = [round(STILL * side / max(w, h)) for side in (w, h)]
        drawn = {p["start"]: p for p in self.timeline.get("pictures", []) if p["kind"] == "stills"}
        drawn = [drawn.get(round(s["start"], 1)) for s in shots]
        files = [p and self.pack.folder / p["file"] for p in drawn]
        if all(f and f.is_file() for f in files):
            images = [cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR) for f in files]
            self.taken = [(p.get("times") or [(s["start"] + s["end"]) / 2])[0] for p, s in zip(drawn, shots)]
        else:
            try:
                media = self.pack.media
            except SystemExit:
                return None
            wanted = [int(np.abs(media.times - ms).argmin()) for ms in stands_for(self.timeline)]
            got = {f.index: f.image[..., ::-1] for f in media.frames(width=size[0], pick=set(wanted))}
            if not got.keys() >= set(wanted):  # the file is damaged there
                return None
            images = [got[i] for i in wanted]
            self.taken = [float(media.times[i]) for i in wanted]
        return np.stack([cv2.resize(image, size, interpolation=cv2.INTER_AREA) for image in images])


@dataclass
class Fault:
    thing: tuple[str, str]  # kind and name of what is wrong
    rank: int  # causes before what they cause, then what a viewer notices first
    size: float  # how many times over its limit
    kind: str
    amount: float  # faults of one kind and amount are told once
    at: float
    text: str
    sure: bool = True
    where: tuple = ()  # moments of the original, a box and a letter height: frames that look the same there acquit
    heard: tuple = ()  # stretches of the original, start and end: sound that is the same there acquits
    because: tuple = ()  # faults that would explain this one
    always: bool = False  # it is there all the time: one moment that looks the same acquits
    again: Callable | None = None  # looks at the two frames itself, puts the numbers right and says whether it is a fault


@lru_cache(100_000)
def plain(text: str) -> str:
    return " ".join(tokens(text))


def singly(events: list[dict]) -> list[dict]:
    """A number that jumps as one text for each value. A little noise decides whether a pack has it so, or as one chain, or its last value twice."""
    found, parts = [], []
    for e in events:
        counts = e["data"].get("counts") or {}
        stays = counts.get("stays", ())
        edges = [e["start"], *(start for _, start, _ in stays[1:]), e["end"]]
        head, _, rest = e["data"].get("text", "").partition(f"{counts.get('from')} → ")
        if len(stays) < 2 or not rest or any(abs(start - a) > 100 or b - end > 100 for (_, start, end), (a, b) in zip(stays[:-1], pairwise(edges))):  # between its stops it runs
            found.append(e)
            continue
        tail, look = rest.rpartition("→ ")[2].removeprefix(counts["to"]), {k: v for k, v in e["data"].items() if k not in ("counts", "words", "enter", "exit")}
        parts += [e | {"id": f"{e['id']}.{n}", "start": a, "end": b, "data": look | {"text": head + value + tail}} for n, ((value, *_), (a, b)) in enumerate(zip(stays, pairwise(edges)))]
    for part in parts:
        twice = [k for k, e in enumerate(found) if e["kind"] == "text" and plain(e["data"]["text"]) == plain(part["data"]["text"]) and e["start"] <= part["end"] and e["end"] >= part["start"] and _covers(e["data"].get("box"), part["data"].get("box") or [0] * 4)]
        if twice:
            e = found[twice[0]]
            found[twice[0]] = e | {"start": min(e["start"], part["start"]), "end": max(e["end"], part["end"])}
        else:
            found.append(part)
    return found


def short(e: dict) -> str:
    """What a movement is, as the beginning of a sentence."""
    text = tell(e).split(", ")[0]
    return text[0].upper() + text[1:]


def seconds(ms: float) -> str:
    return f"{abs(ms) / 1000:.2f} s"


def when(ms: float) -> str:
    return f"{seconds(ms)} {'late' if ms > 0 else 'early'}"


@lru_cache(100_000)
def likened(one: str, two: str) -> float:
    """How alike two texts are, 0 to 1."""
    rated = SequenceMatcher(None, one, two)
    return 1.0 if one == two else 0.0 if rated.real_quick_ratio() < 0.75 or rated.quick_ratio() < 0.75 else rated.ratio()


def middle(b: list[float]) -> np.ndarray:
    return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])


def around(one: list[float], two: list[float]) -> list[float]:
    """The box that holds both."""
    x, y = min(one[0], two[0]), min(one[1], two[1])
    return [x, y, max(one[0] + one[2], two[0] + two[2]) - x, max(one[1] + one[3], two[1] + two[3]) - y]


def displaced(start: float, long: float, now: float, held: float) -> float:
    """How far a box moved along one side. Its edges are measured roughly, so both edges and the middle must agree."""
    gaps = now - start, now + held - start - long, now + held / 2 - start - long / 2
    return min(gaps, key=abs) if len(set(np.sign(gaps))) == 1 else 0.0


def looks_same(one: np.ndarray | None, two: np.ndarray | None, graded: bool = False) -> bool:
    """The same picture down to its two least alike blocks, in every colour. What encoding does to a flat place, a few levels, is no difference.

    With `graded` the light of the two is known to differ, and only the shapes count.
    """
    if one is None or two is None or abs(np.subtract(one.shape, two.shape)).max() > 2:
        return False
    h, w = np.minimum(one.shape, two.shape)[:2]
    one, two = (image[:h, :w].transpose(2, 0, 1) for image in (one, two))
    gap = tiles(one) - tiles(two)
    found = np.where(gap.std(2) < 9, 1, block_likeness(one, two))
    lowest = np.sort(found[~np.isnan(found)])[:2]
    shifted = np.sort(np.abs(gap.mean(2)), axis=None)[-4:]  # light or colour that is another one in whole blocks
    return bool((graded or shifted.mean() < 12) and (not len(lowest) or lowest.mean() > 0.75))


def spread(image: np.ndarray, free: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    """What hangs together with `seed`, x and y, in nearly one colour from cell to cell, within `free`."""
    mask = np.pad(~free, 1, constant_values=True).astype(np.uint8)
    cv2.floodFill(image.copy(), mask, seed, (0, 0, 0), (32,) * 3, (32,) * 3, 8 | cv2.FLOODFILL_MASK_ONLY | 2 << 8)
    return mask[1:-1, 1:-1] == 2


def other_colours(one: np.ndarray | None, two: np.ndarray | None, share: float = 0.3) -> bool:
    """Is a good part of this place of another colour? What lies under it, such as footage that was shot again, may differ in detail."""
    if one is None or two is None:
        return True
    cells = [max(1, round(side / BLOCK)) for side in one.shape[1::-1]]
    one, two = (cv2.resize(image, cells, interpolation=cv2.INTER_AREA).astype(np.int16) for image in (one, two))
    return bool((np.abs(one - two).reshape(-1, 3).max(1) > 15).mean() > share)


def sounds_same(one: np.ndarray, two: np.ndarray, louder: float) -> bool:
    """The same sound in every band. Encoding again moves none by more than 3 dB for 15 ms, and a click that is missing under music moves some by 5 or more."""
    if len(one) != len(two) or len(one) < 4800:
        return False
    one, two = (db(mel(sound, bands=24)[0]) for sound in (one, two))
    loud = np.maximum(one, two - louder) > max(one.max(), two.max() - louder) - 45
    gaps = [np.where(loud[2:-2], two[2 + lag : len(two) - 2 + lag] - louder - one[2:-2], 0) for lag in range(-2, 3)]
    return bool(min(np.abs(mean_near(gap, 3)).max() for gap in gaps) < 4.5)


def lab(code: str) -> np.ndarray:
    code = {"white": "#ffffff", "black": "#000000"}.get(code, code)
    rgb = np.float32([[[int(code[i : i + 2], 16) / 255 for i in (1, 3, 5)]]])
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0, 0]


def align(cost: np.ndarray, alone: float = 0.5) -> list[tuple[int | None, int | None]]:
    """Pair two rows in order at the lowest total cost. `alone` is the cost of one left without a partner."""
    n, m = cost.shape
    best = np.zeros((n + 1, m + 1))
    best[:, 0], best[0] = np.arange(n + 1) * alone, np.arange(m + 1) * alone
    for i in range(n):
        for j in range(m):
            best[i + 1, j + 1] = min(best[i, j] + cost[i, j], best[i, j + 1] + alone, best[i + 1, j] + alone)
    row, i, j = [], n, m
    while i or j:
        if i and j and best[i, j] == best[i - 1, j - 1] + cost[i - 1, j - 1]:
            i, j = i - 1, j - 1
            row.append((i, j))
        elif i and best[i, j] == best[i - 1, j] + alone:
            i -= 1
            row.append((i, None))
        else:
            j -= 1
            row.append((None, j))
    return row[::-1]


def usual(gap: np.ndarray) -> np.ndarray:
    """Differences of level, each as most of the second around it have it: a sound that is a little late or missing does not count."""
    return rank_near(gap, 9, 19)


def slope(x: np.ndarray, y: np.ndarray, apart: float) -> float | None:
    """How steeply y climbs over x: the median of all pairs of points at least `apart`. 400 of the points are enough, and all pairs of a long talk fill the memory."""
    x, y = x[:: len(x) // 400 + 1], y[:: len(x) // 400 + 1]
    far = np.abs(x[:, None] - x) > apart
    return float(np.median((y[:, None] - y)[far] / (x[:, None] - x)[far])) if far.any() else None


def match(a: list, b: list, cost, reach: float | None = None) -> tuple[list[tuple], list, list]:
    """Pair two sets, cheapest first. A cost of 1 or more is no pair. Returns the pairs and what is left of each.

    With `reach` they are events in the order of time, and those further apart in ms are never a pair.
    """
    starts = [y["start"] for y in b] if reach is not None else []
    near = lambda x: range(bisect_left(starts, x["start"] - reach), bisect_right(starts, x["start"] + reach)) if starts else range(len(b))
    rated = sorted((c, i, j) for i, x in enumerate(a) for j in near(x) if (c := cost(x, b[j])) < 1)
    pairs, left, right = [], dict(enumerate(a)), dict(enumerate(b))
    for _, i, j in rated:
        if i in left and j in right:
            pairs.append((left.pop(i), right.pop(j)))
    return pairs, list(left.values()), list(right.values())


class Check:
    """What is wrong with the copy `b` of `a`."""

    def __init__(self, a: Side, b: Side):
        self.a, self.b = a, b
        self.faults: list[Fault] = []
        self.things: dict[str, set[str]] = defaultdict(set)  # everything that was compared, by kind
        self.shift: dict[int, float] = {}  # by shot of the original: how much later its partner starts
        self.partner: dict[str, dict] = {}  # by event of the original
        self.told: list[tuple[float, float, list[float], Fault]] = []  # when and where something is wrong already
        self.louder = np.zeros((2, 0))  # moments of the original, and how many dB louder the copy is there
        self.same_rate = abs(a.tick - b.tick) < 0.01
        self.frame = max(a.tick, b.tick)
        self.near = self.frame * (0.6 if self.same_rate else 1.05)  # cuts are exact to the frame
        self.short = min(a.source["width"], a.source["height"])
        self.pictures = a.stills is not None and b.stills is not None
        self.pair()

    def judge(self, thing: tuple[str, str], gap: float, limit: float, rank: int, kind: str, at: float, text: str, conf: float = 1, amount: float = 0, **more) -> Fault | None:
        """A difference above the measuring error is a fault. The thing counts as compared either way."""
        self.things[thing[0]].add(thing[1])
        if abs(gap) <= limit:
            return None
        self.faults.append(Fault(thing, rank, abs(gap) / limit, kind, amount or gap, at, text, conf >= UNSURE, **more))
        return self.faults[-1]

    # Which shot is which

    @cached_property
    def alike(self) -> np.ndarray:
        """How much the pictures of every two shots are alike, 0 to 1. Without pictures their main colours have to do, which never make them the same."""
        if not self.pictures:
            one, two = (np.array([lab((s["data"].get("colours") or ["#808080"])[0]) for s in side.shots]) for side in (self.a, self.b))
            return 0.45 * np.clip(1 - np.linalg.norm(one[:, None] - two, axis=2) / 40, 0, 1)
        return self.liken(self.a.stills, self.b.stills)

    @staticmethod
    def liken(one: np.ndarray, two: np.ndarray) -> np.ndarray:
        """How much each picture of the one row is like each of the other."""
        size = [BLOCK * max(1, round(12 * side / STILL)) for side in one.shape[2:0:-1]]
        one, two = (np.stack([cv2.resize(image, size, interpolation=cv2.INTER_AREA) for image in row]) for row in (one, two))
        grey = [np.stack([cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]) for images in (one, two)]
        found = np.stack([likeness(np.repeat(image[None], len(two), 0), grey[1]) for image in grey[0]])
        tint = np.abs(one.mean((1, 2))[:, None] - two.mean((1, 2))).max(2)  # plain pictures have nothing but their colour
        return np.where(np.isnan(found), np.clip(1 - tint / 40, 0, 1), found)

    def same_moment(self) -> None:
        """Takes each still of the copy where that of its original was taken, counted from the start of the shot or from its end: in a drawing or a long take the picture is another one a second later."""
        a, b, wanted = self.a, self.b, defaultdict(set)
        try:
            film = b.pack.media
        except SystemExit:
            return
        for i, j in self.pairs.items():
            for ms in (b.starts[j] + a.taken[i] - a.starts[i], b.shots[j]["end"] + a.taken[i] - a.shots[i]["end"]):
                if b.starts[j] - 1 <= ms < b.shots[j]["end"] - 1 and abs(ms - b.taken[j]) > 0.5 * self.frame:  # a flash lasts one frame
                    wanted[int(np.abs(film.times - ms).argmin())].add((i, j))
        for frame in film.frames(width=b.stills.shape[2], pick=set(wanted)) if wanted else ():
            image = cv2.resize(frame.image[..., ::-1], b.stills.shape[2:0:-1], interpolation=cv2.INTER_AREA)
            for i, j in wanted[frame.index]:
                if (found := self.liken(a.stills[i : i + 1], image[None])[0, 0]) >= self.alike[i, j]:  # a shot that was cut shorter has lost this moment
                    self.alike[i, j], b.stills[j] = found, image

    def pair(self) -> None:
        a, b = self.a, self.b
        said = np.array([[len(x & y) / len(x | y) if x | y else 0 for y in b.tokens] for x in a.tokens])
        same = np.maximum(self.alike, 0.8 * said) if self.pictures else np.minimum(1, self.alike + 0.55 * said)
        one, two = (np.log([max(s.lasts(k), 1) for k in range(len(s.shots))]) for s in (a, b))
        row = align(0.8 * (1 - same) + 0.2 * np.minimum(1, np.abs(one[:, None] - two)))
        # a shot that got a stranger for a partner may have its own somewhere else
        strangers = [(i, j) for i, j in row if i is None or j is None or same[i, j] < ALIKE]
        ones, twos = [i for i, _ in strangers if i is not None], [j for _, j in strangers if j is not None]
        self.moved = dict(match(ones, twos, lambda i, j: 1 - self.alike[i, j] if self.alike[i, j] > 0.7 else 1)[0])
        gone, come = set(self.moved), set(self.moved.values())
        self.row = []
        for i, j in row:
            self.row += [(i, j)] if i not in gone and j not in come else [(x, y) for x, y in ((i, None), (None, j)) if (x, y) != (None, None)]
        for k, (i, j) in enumerate(self.row):  # of a shot that something short has split the first part is the partner, however long the second is
            if self.pictures and i is not None and j is not None:
                first = k
                while first and self.row[first - 1][0] is None:
                    first -= 1
                if parts := [n for n in range(first, k) if self.row[n][1] not in come and self.runs_on(j, self.row[n][1])]:
                    self.row[parts[0]], self.row[k] = (i, self.row[parts[0]][1]), (None, j)
        self.pairs = {i: j for i, j in self.row if i is not None and j is not None}
        self.origin = {j: i for i, j in (self.pairs | self.moved).items()}
        if self.pictures:
            self.same_moment()
            same = np.maximum(self.alike, 0.8 * said)
        self.known = sum(same[i, j] >= ALIKE for i, j in self.pairs.items()) + len(self.moved)
        self.other = {i for i, j in self.pairs.items() if self.pictures and self.alike[i, j] < ALIKE and not self.framing(i, j)}

    @property
    def replaced(self) -> bool:
        """So many other pictures that somebody meant it."""
        return len(self.other) >= max(2, 0.7 * len(self.pairs))

    def framing(self, i: int, j: int) -> tuple[float, float, float] | None:
        """How the copy frames the same picture: times larger, then pixels to the right and down. None when it is another picture."""
        finder = cv2.SIFT_create(500)
        (one, of), (two, to) = (finder.detectAndCompute(cv2.cvtColor(s.stills[k], cv2.COLOR_BGR2GRAY), None) for s, k in ((self.a, i), (self.b, j)))
        if min(len(one), len(two)) < 2:
            return None
        near = [m[0] for m in cv2.BFMatcher().knnMatch(of, to, k=2) if m[0].distance < 0.75 * m[1].distance]
        if len(near) < 12:
            return None
        ends = np.float32([one[m.queryIdx].pt for m in near]), np.float32([two[m.trainIdx].pt for m in near])
        step, inside = cv2.estimateAffinePartial2D(*ends, ransacReprojThreshold=2)
        if step is None or inside.sum() < max(12, 0.4 * len(near)):
            return None
        centre = np.array(self.a.stills.shape[2:0:-1]) / 2
        right, down = (step[:, :2] @ centre + step[:, 2] - centre) * max(self.a.source["width"], self.a.source["height"]) / STILL
        return float(np.hypot(step[0, 0], step[1, 0])), float(right), float(down)

    @property
    def is_copy(self) -> bool:
        """The same pictures, or other pictures cut to the same times."""
        counts = len(self.a.shots), len(self.b.shots)
        steady = sum(abs(self.a.lasts(i) - self.b.lasts(j)) <= 2 * self.frame for i, j in self.pairs.items())
        return self.known >= 0.4 * min(counts) or min(counts) >= 4 and steady >= 0.7 * max(counts)

    # Whole video

    def basics(self) -> None:
        a, b = self.a.source, self.b.source
        x, y = a["width"] / b["width"], a["height"] / b["height"]
        self.same_shape = abs(x / y - 1) < 0.02
        shape = "" if self.same_shape else ", another shape: places and sizes were not compared"
        self.judge(("basics", "size"), x * y - 1, 0.01, 0, "size", 0, f"The picture is {b['width']}x{b['height']}: make it {a['width']}x{a['height']}{shape}.")
        self.judge(("basics", "rate"), b["fps"] / a["fps"] - 1, 0.005, 0, "rate", 0, f"It runs at {b['fps']:g} frames a second: make it {a['fps']:g}.")
        text = "The sound track is missing." if a["sound"] else "The original has no sound track: take the sound out."
        self.judge(("basics", "sound"), bool(a["sound"]) - bool(b["sound"]), 0.01, 0, "sound", 0, text)
        self.b.fit(1 / self.speed(), x, y)

    def speed(self) -> float:
        """How many times longer everything takes in the copy, when all of it runs too fast or too slow."""
        a, b = self.a, self.b
        points = [(a.starts[i], b.starts[j]) for i, j in self.pairs.items() if i not in self.other] + [(a.length, b.length)]
        points += [(x["start"], y["start"]) for x, y in self.words()[0]]
        one, two = np.array(sorted(points)).T
        if len(points) < 5 or not (rate := slope(one, two, 1000)):
            return 1
        fits = lambda r: np.mean(np.abs(two - r * one - np.median(two - r * one)) < 1.5 * self.frame + 30)
        if fits(rate) < 0.8 or fits(1) > 0.5:
            rate = 1
        fast = f"{1 / rate:.2f}x too fast: slow it down to {rate:.3f}x" if rate < 1 else f"{rate:.2f}x too slow: speed it up to {rate:.3f}x"
        text = f"All of it runs {fast}, picture and sound ({b.length / 1000:.2f} s, should be {a.length / 1000:.2f})."
        if not self.judge(("basics", "speed"), rate - 1, 0.01, 0, "speed", 0, text):
            return 1
        self.near += self.frame / 2
        self.same_rate = False
        return rate

    # Shots

    def shots(self) -> None:
        """Find where the copy leaves the clock of the original, and which shot did it."""
        a, b = self.a, self.b
        level = due = 0.0
        last, lone, steps, debt = None, [], [], None
        for i, j in [*self.row, (len(a.shots), len(b.shots))]:
            if j is None or i is None:
                due += b.lasts(j) if i is None else -a.lasts(i)
                lone.append((i, j))
                continue
            end = i == len(a.shots)
            late = b.length - a.length if end else b.starts[j] - a.starts[i]
            soft = not end and {a.join(i)["kind"], b.join(j)["kind"]} != {"cut"}
            limit = self.near + self.frame * soft
            step, rest = late - level, late - level - due
            filled = bool(lone) and abs(step) <= limit and last is not None  # the shot before took the time of the missing one
            told = [None if filled and x is None and (self.runs_on(last, y) or self.as_there(y, level)) else self.lone(x, y, last, filled) for x, y in lone]
            if filled:
                rest = 0
            if debt and not lone and abs(rest + debt[1]) <= limit:  # the shot after it gave or took the time, and is back on the clock now
                fault, _, k, n = debt
                put = f"take it out and start {b.shots[n]['id']} at {clock(a.starts[k])}" if fault.kind == "added" else f"cut to it at {clock(fault.at)}: your {b.shots[n]['id']} starts too early"
                fault.text = f"{fault.text.rsplit(': ', 1)[0]}: {put}."
                rest = 0
                level = late
            debt = (told[0], due, i, j) if len(told) == 1 and told[0] and told[0].kind in ("added", "gone") and not filled and not end else None
            if last is not None:
                steps.append((last, i, j, rest, limit))
            if abs(rest) > limit or lone:
                level = late
            if not end:
                self.shift[i] = late
            last, lone, due = j, [], 0.0
        for i, j in self.moved.items():
            self.shift[i] = b.starts[j] - a.starts[i]
            self.lone(i, j, None, False)
        self.reach = 20_000 + max(map(abs, self.shift.values()), default=0)  # further apart nothing is the same thing, whatever moved
        self.lengths(steps)
        for i, j in self.pairs.items():
            self.joins(i, j)
            self.partner[a.join(i)["id"]] = b.join(j)
            if i in self.other:
                self.things["shots"].add(b.shots[j]["id"])
            elif self.pictures:
                self.grade(i, j)
                self.place(i, j)

    def runs_on(self, last: int, j: int) -> bool:
        """Is shot j of the copy only the rest of its shot `last`, which something short has split?"""
        return self.pictures and self.liken(self.b.stills[last : last + 1], self.b.stills[j : j + 1])[0, 0] > 0.7

    def as_there(self, j: int, by: float) -> bool:
        """Does the original show at this moment what shot j of the copy shows? Then a cut was seen where a camera only moved fast. The copy is `by` late there."""
        if not self.pictures:
            return False
        try:
            film = self.a.pack.media
        except SystemExit:
            return False
        at, size = int(np.abs(film.times - self.b.taken[j] + by).argmin()), self.a.stills.shape[2:0:-1]
        return any(self.liken(cv2.resize(f.image[..., ::-1], size, interpolation=cv2.INTER_AREA)[None], self.b.stills[j : j + 1])[0, 0] > 0.7 for f in film.frames(width=size[0], pick={at}))

    def lone(self, i: int | None, j: int | None, last: int | None, filled: bool) -> Fault | None:
        """A shot that only one of the two has, or both in different places."""
        a, b = self.a, self.b
        before = f" your {b.shots[last]['id']}" if last is not None else ""
        if i is not None and j is not None:
            ahead = (self.pairs | self.moved).get(i - 1)
            place = "first" if not i else f"after your {b.shots[ahead]['id']}" if ahead is not None else f"after {a.shots[i - 1]['id']} of the original"
            text = f"{b.shots[j]['id']} ({span(b.shots[j])}) is in the wrong place: it comes {place}. Move it to {clock(a.starts[i])}."
            return self.judge(("shots", b.shots[j]["id"]), 2, 1, 1, "moved", b.starts[j], text)
        elif i is not None and i not in self.moved:
            s = a.shots[i]
            how = f"cut to it at {clock(s['start'])}, where{before} runs on" if filled else f"put it after{before}" if before else "put it first"
            looks = ", ".join(dict.fromkeys(colour(c) for c in s["data"].get("colours", [])[:2]))
            return self.judge(("shots", f"missing {i}"), 2 + a.lasts(i) / 1000, 1, 1, "gone", s["start"], f"{s['id']} of the original is missing ({span(s)}, {looks}): {how}.")
        elif j is not None and j not in self.origin:
            how = f"take it out and let{before} run on" if filled else "take it out"
            return self.judge(("shots", b.shots[j]["id"]), 2 + b.lasts(j) / 1000, 1, 1, "added", b.starts[j], f"{b.shots[j]['id']} ({span(b.shots[j])}) is not in the original: {how}.")

    def lengths(self, steps: list[tuple]) -> None:
        a, b = self.a, self.b
        back = False
        for k, (last, i, j, rest, limit) in enumerate(steps):
            thing = ("shots", b.shots[last]["id"])
            if back:  # this one only made up for the cut before it
                back = False
                self.things["shots"].add(thing[1])
                continue
            end, after = i == len(a.shots), steps[k + 1] if k + 1 < len(steps) else None
            now, goal = (b.length, a.length) if end else (b.starts[j], a.starts[i])
            frames = f" ({many(round(abs(rest) / self.frame), 'frame')})" if abs(rest) < 4.5 * self.frame else ""
            if after and abs(rest) > limit and abs(rest + after[3]) <= after[4]:
                back = True
                self.judge(thing, rest, limit, 4, "cut", now, f"The cut to {b.shots[j]['id']} is {when(rest)}{frames}: move it from {clock(now)} to {clock(goal)}.")
                continue
            later = sum(s[1] < len(a.shots) for s in steps[k:])
            what, act = ("too long", "earlier") if rest > 0 else ("too short", "later")
            fits = f" The {many(later, 'cut')} after it then {'fits' if later == 1 else 'fit'}." if later else ""
            if rest < -limit and last in self.origin and self.headless(i := self.origin[last], rest):
                first = a.starts[i]
                self.judge(thing, rest, limit, 2, "length", b.starts[last], f"The first {seconds(rest)}{frames} of {thing[1]} are missing: put {clock(first)}-{clock(first - rest)} of the original before it, at {clock(b.starts[last])}.{fits}")
                continue
            self.judge(thing, rest, limit, 2, "length", now, f"{thing[1]} is {seconds(rest)}{frames} {what}: end it {seconds(rest)} {act}, at {clock(now - rest)} and not {clock(now)}.{fits}")

    def headless(self, i: int, rest: float) -> bool:
        """Did shot i lose its beginning and not its end? Then what is said or written in it comes earlier by just as much, and is from now on compared so."""
        a, b = self.a, self.b
        if rest > -250:  # words are not known that well
            return False
        by = [y["start"] - x["start"] for x, y in self.words()[0] if a.shot_at(x["start"]) == i]
        if len(by) < 4:
            one, two = ({plain(e["data"]["text"]): e["start"] for e in side.of("text")} for side in (a, b))
            by = [two[text] - start for text, start in one.items() if text in two and a.shot_at(start) == i]
        if len(by) < 4 or abs(median(by) - self.shift.get(i, 1e9) - rest) > 100:
            return False
        first, stop, kept = a.starts[i], a.starts[i] - rest, []
        for e in a.events:
            if e["kind"] in ("shot", "cut", "transition") or not first <= e["start"] < stop:
                kept.append(e)
            elif e["end"] > stop:  # it is there when the copy begins
                kept.append(e | {"start": stop, "data": {k: v for k, v in e["data"].items() if k != "enter"}})
        a.events, self.shift[i] = kept, self.shift[i] + rest
        return True

    def joins(self, i: int, j: int) -> None:
        if not i or not j:
            return
        x, y = self.a.join(i), self.b.join(j)
        name, conf = self.b.shots[j]["id"], min(x.get("conf", 1), y.get("conf", 1))
        one, two = (tell(e | {"conf": 1}) if e["kind"] == "transition" else "hard cut" for e in (x, y))
        long, held = x["end"] - x["start"], y["end"] - y["start"]
        if self.judge(("joins", name), one != two, 0.2, 3, "join", y["start"], f"{name} begins with a {two}: make it a {one}{f' over {seconds(long)}' if long else ''}.", conf):
            return
        limit = x.get("err", 0) + y.get("err", 0) + self.frame
        self.judge(("joins", name), held - long, limit, 4, "join length", y["start"], f"The {two} to {name} takes {seconds(held)}: make it {seconds(long)}.", conf)

    def grade(self, i: int, j: int) -> None:
        """Light and colour of a shot, over its whole still so that a caption does not count."""
        one, two = (cv2.cvtColor(np.float32(s.stills[k]) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3) for s, k in ((self.a, i), (self.b, j)))
        if len(one) != len(two):
            return
        name, at, more = self.b.shots[j]["id"], self.b.starts[j], {"where": self.where(self.a.shots[i])}  # a still may show a flash that the other missed
        light = float(np.median(two[:, 0]) - np.median(one[:, 0]))
        flat = [cv2.cvtColor(s.stills[k], cv2.COLOR_BGR2YUV).reshape(-1, 3).astype(np.float32) for s, k in ((self.a, i), (self.b, j))]
        was, now = (float(np.hypot(p[:, 1] - 128, p[:, 2] - 128).mean()) for p in flat)  # saturation is a factor on U and V
        now = min(now, now * flat[0][:, 0].mean() / max(1, flat[1][:, 0].mean()), key=lambda v: abs(v - was))  # a darker lamp takes as much colour as light
        tint = np.median(two[:, 1:] - one[:, 1:], 0)
        text = f"{name} is {abs(light):.0f}% too {'bright: lower' if light > 0 else 'dark: raise'} its brightness by {abs(light):.0f}%."
        found = self.judge(("shots", name), light, 4, 7, "light", at, text, **more)
        text = f"{name} has {'too much' if now > was else 'too little'} colour: saturation x{(was + 0.1) / (now + 0.1):.2f}."
        if not self.judge(("shots", name), now - was, 2 + 0.12 * was, 7, "saturation", at, text, amount=now / (was + 0.1), **more) and not found:
            k = int(np.abs(tint).argmax())
            way = (("green", "red"), ("blue", "yellow"))[k][int(tint[k] > 0)]
            self.judge(("shots", name), float(tint[k]), 4, 7, f"tint {way}", at, f"{name} is too {way}: take {abs(tint[k]):.0f}% of it out.", **more)

    def place(self, i: int, j: int) -> None:
        """Is the picture as large and where it should be? Only for shots whose picture stands still."""
        moves = [s.notice[e["id"]] for s, k in ((self.a, i), (self.b, j)) for e in s.of("camera") if s.shot_at((e["start"] + e["end"]) / 2) == k]
        found = self.framing(i, j) if self.same_shape and max(moves, default=0) < CLEAR and self.alike[i, j] < 0.97 else None
        grow, right, down = found or (1, 0, 0)
        off = max(abs(right), abs(down)) / self.short / 0.015
        act = [f"scale it x{1 / grow:.2f}"] if abs(grow - 1) > 0.02 else []
        act += [f"move it {abs(right):.0f} px {'left' if right > 0 else 'right'} and {abs(down):.0f} px {'up' if down > 0 else 'down'}"] if off > 1 else []
        name = self.b.shots[j]["id"]
        self.judge(("shots", name), max(off, abs(grow - 1) / 0.02), 1, 6, "framing", self.b.starts[j], f"The picture of {name} is framed differently: {', then '.join(act)}.", amount=grow, where=self.where(self.a.shots[i]))

    def parts(self, i: int, j: int) -> None:
        """Where a shot looks different all the time: something is missing there, or too much, or has another colour."""
        shot, name = self.a.shots[i], self.b.shots[j]["id"]
        if self.a.stills.shape[1:] != self.b.stills.shape[1:] or any(f.thing == ("shots", name) and f.kind in ("light", "saturation", "framing") for f in self.faults):
            return  # then all of it does
        h, w = self.a.stills.shape[1:3]
        cells = [round(side / 10) for side in (w, h)]
        one, two = (cv2.resize(s.stills[k], cells, interpolation=cv2.INTER_AREA).astype(np.float32) for s, k in ((self.a, i), (self.b, j)))
        change = np.abs(two - one - np.median(two - one, (0, 1))).max(2)
        scale = [self.a.source["width"] / cells[0], self.a.source["height"] / cells[1]]
        for _ in range(3):  # the clearest few
            y, x = np.unravel_index(change.argmax(), change.shape)
            if change[y, x] < 22:
                return
            # what was added has one colour in the copy, what is missing has one in the original
            patch = max((spread(side, change > max(15, 0.33 * change[y, x]), (int(x), int(y))) for side in (one, two)), key=np.sum)
            clear = patch & (change > 0.7 * change[y, x])  # at its edge both colours mix
            change[cv2.dilate(patch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
            if patch.sum() < 2:
                continue
            (top, left), (low, right) = np.argwhere(patch).min(0), np.argwhere(patch).max(0) + 1
            place = [left * scale[0], top * scale[1], (right - left) * scale[0], (low - top) * scale[1]]
            was, now = ("#%02x%02x%02x" % tuple(np.median(side[clear], 0).astype(int)[::-1]) for side in (one, two))
            known = tuple(f for start, end, where, f in self.told if start < shot["end"] and end > shot["start"] and _covers(where, place))
            text = f"{name} looks different at {box(place)}: yours is {colour(now)} ({now}), the original {colour(was)} ({was})."
            there = next((f for f in self.faults if f.kind.startswith("part") and f.thing != ("shots", name) and _covers(f.where[1], place)), None)  # a mark over the whole film has another colour over every shot
            kind, amount = (there.kind, there.amount) if there else (f"part {box([v / 50 for v in place])}", 0)
            found = self.judge(("shots", name), float(patch.mean()), 0.0005, 6, kind, self.b.starts[j], text, amount=amount, where=(*self.where(shot)[:1], place, None), always=True, because=known)
            if found and not known:
                self.told.append((shot["start"] - 100, shot["end"] + 100, place, found))

    # What happens inside the shots

    def late(self, x: float, y: float, reach: float = 60) -> float:
        """How much `y` comes after its time `x`. A thing may ride on its shot or on the clock of the whole video."""
        ride = [self.shift[i] for i in range(self.a.shot_at(x - reach), self.a.shot_at(x + reach) + 1) if i in self.shift]
        return min((y - x - s for s in (0, *ride)), key=abs)

    def back(self, y: dict) -> dict:
        """An event of the copy on the clock of the original."""
        by = self.shift.get(self.origin.get(self.b.shot_at(y["start"])), 0)
        return y | {"start": y["start"] - by, "end": y["end"] - by}

    def lost(self, x: dict) -> bool:
        """It belongs to a shot that is missing or shows something else, which has been told."""
        i = self.a.shot_at(x["start"])
        return i not in self.shift or i in self.other and self.within(x, self.a.shots[i])

    def foreign(self, y: dict) -> bool:
        j = self.b.shot_at(y["start"])
        i = self.origin.get(j)
        return i is None or i in self.other and self.within(y, self.b.shots[j])

    def within(self, e: dict, shot: dict) -> bool:
        """Part of the picture of its shot. So is print that is there as long as the shot, unless all pictures were replaced on purpose."""
        whole = max(abs(e["start"] - shot["start"]), abs(e["end"] - shot["end"])) < 2 * self.frame
        return e["track"] == "picture" or e["track"] == "text" and whole and not self.replaced

    def mark(self, fault: Fault | None, *events: dict) -> None:
        """What else is off at this time and place comes from this fault. A text moves for a while before it can be read."""
        for e in events if fault else ():
            self.told.append((e["start"] - 700, e["end"] + 100, e["data"].get("box_to") or e["data"].get("box") or [0, 0, 1e6, 1e6], fault))

    def causes(self, *events: dict) -> tuple:
        places = [(e["start"], e["data"].get("box_to") or e["data"].get("box")) for e in events]
        found = [f for start, end, where, f in self.told for at, place in places if place and start <= at <= end and _covers(where, place)]
        return (*found, *(f for start, end, _, f in self.told if f.kind.startswith("freeze") for e in events if e["kind"] == "camera" and start <= e["end"] and end >= e["start"]))

    def texts(self) -> None:
        def cost(x: dict, y: dict) -> float:
            gap = abs(self.late(x["start"], y["start"]))
            alike = likened(plain(x["data"]["text"]), plain(y["data"]["text"]))
            if alike >= 0.75:
                return 1 - alike + min(0.5, gap / 10000)
            return 0.6 + gap / 2500 if _covers(x["data"].get("box"), y["data"].get("box") or [0] * 4) else 1

        pairs, gone, added = match(self.a.of("text"), self.b.of("text"), cost, self.reach)
        for x in gone:
            if not self.lost(x):
                d = x["data"]
                looks = [f"at {box(d['box'])}"] if "box" in d else []
                looks += [f"letters {d['height']:.0f} px high"] if "height" in d else []
                looks += [d["colour"]] if "colour" in d else []
                looks += [f"entering by {d['enter']}"] if d.get("enter") else []
                text = f"Text “{d['text']}” is missing: show it {span(x)} {', '.join(looks)}."
                self.mark(self.judge(("texts", x["id"]), 2 + (x["end"] - x["start"]) / 1000, 1, 3, "text gone", x["start"], text, x["conf"], where=self.where(x)), x)
        for y in added:
            if not self.foreign(y):
                text = f"Text “{y['data']['text']}” ({span(y)}) is not in the original: take it out."
                self.mark(self.judge(("texts", f"added {y['id']}"), 2, 1, 3, "text added", y["start"], text, y["conf"], where=self.where(self.back(y))), y)
        for x, y in pairs:
            self.partner[x["id"]] = y
            self.text(x, y)

    @staticmethod
    def where(e: dict, *moments: float) -> tuple:
        """The frames that show whether something is there: early, in the middle and late, or at the moments given."""
        d = e["data"]
        place = around(d["box_from"], d["box_to"]) if "box_from" in d and "box_to" in d else d.get("box")
        return moments or tuple(e["start"] + share * (e["end"] - e["start"]) for share in (0.15, 0.5, 0.85)), place, d.get("height")

    def text(self, x: dict, y: dict) -> None:
        d, e, thing = x["data"], y["data"], ("texts", x["id"])
        at, conf, name = y["start"], min(x["conf"], y["conf"]), f"Text “{e['text']}”"
        named = f"{name} ({clock(at)})"
        both = {"box": around(d["box"], e["box"])} if "box" in d and "box" in e else {}  # one of the two packs may have it in the wrong place
        middle = self.where(x | {"data": d | both}, (x["start"] + x["end"]) / 2)
        one, two = (plain(v["text"]).replace(" ", "") for v in (d, e))
        self.mark(self.judge(thing, one != two, 0.25, 3, "wording", at, f"{named} should read “{d['text']}”.", conf, where=middle), x, y)
        limit = x["err"] + y["err"] + self.frame / 10
        first, last = self.late(x["start"], y["start"]), self.late(x["end"], y["end"])
        between = lambda moment, late: self.where(x, moment + late * 0.3, moment + late * 0.7)  # one shows it, the other not yet
        if min(abs(first), abs(last)) > limit and abs(first - last) <= limit:
            self.judge(thing, first, limit, 5, "text time", at, f"{name} is {when(first)}: show it {span(x)}, not {span(y)}.", conf, where=between(x["start"], first))
        else:
            self.judge(thing, first, limit, 5, "text start", at, f"{name} comes {when(first)}: start it at {clock(x['start'])}, not {clock(at)}.", conf, where=between(x["start"], first))
            self.judge(thing, last, limit, 5, "text end", y["end"], f"{name} leaves {when(last)}: end it at {clock(x['end'])}, not {clock(y['end'])}.", conf, where=between(x["end"], last))
        if self.same_shape and "box" in d and "box" in e and one == two:
            right, down = (displaced(d["box"][k], d["box"][k + 2], e["box"][k], e["box"][k + 2]) for k in (0, 1))
            whole = middle[0], None, max(d.get("height", 0) / 2, 2 * BLOCK)  # the frame, not the box: a box can be wrong in either pack
            found = self.judge(thing, max(right, down, key=abs), 0.012 * self.short, 6, "text place", at, "", conf, where=whole)
            if found:
                self.mark(found, x, y)
                self.relocate(found, named, e["box"], right, down)
            grow = min(d["box"][2] / max(1, e["box"][2]), d.get("height", 1) / max(1, e.get("height", 1)), key=lambda r: abs(r - 1))  # both have to say so
            text = f"{named} is too {'small' if grow > 1 else 'large'}: scale it x{grow:.2f}, letters {d.get('height', 0):.0f} px high."
            self.mark(self.judge(thing, grow - 1, 0.06, 6, "text size", at, text, conf, amount=grow, where=middle), x, y)
        if d.get("colour") and e.get("colour"):  # the newest word of a caption may be told as its colour or as its highlight
            gap = min(float(np.linalg.norm(lab(p) - lab(q))) for p in (d["colour"], d.get("highlight")) for q in (e["colour"], e.get("highlight")) if p and q)
            self.mark(self.judge(thing, gap, 20, 6, "text colour", at, f"{named} is {colour(e['colour'])}: make it {colour(d['colour'])} ({d['colour']}).", conf, where=middle), x, y)
        for side, word, moment, way in (("enter", "comes", x["start"], 1), ("exit", "leaves", x["end"], -1)):
            if d.get(side) and e.get(side):
                self.judge(thing, d[side] != e[side], 0.5, 6, f"text {side}", at, f"{named} {word} by {e[side]}: make it {d[side]}.", conf, where=self.where(x, moment + 70 * way, moment + 200 * way))

    def relocate(self, fault: Fault, name: str, now: list[float], right: float, down: float, *frames: np.ndarray) -> bool:
        """Say how far a text has to go. In the frames of both it is found again to the pixel. False when it does not have to go at all."""
        if frames:
            one, two = frames
            size = one.shape[1] / self.a.source["width"]
            x, y, w, h = (max(0, round(v * size)) for v in now)
            part = two[y : y + h, x : x + w]
            if part.size and part.shape[0] <= one.shape[0] and part.std() > 5:
                _, sure, _, (left, top) = cv2.minMaxLoc(cv2.matchTemplate(one, part, cv2.TM_CCOEFF_NORMED))
                if sure > 0.7:
                    right, down = (x - left) / size, (y - top) / size
        far = 0.006 * self.short
        move = [f"{abs(down):.0f} px {'up' if down > 0 else 'down'}"] if abs(down) > far else []
        move += [f"{abs(right):.0f} px {'left' if right > 0 else 'right'}"] if abs(right) > far else []
        fault.amount, fault.size = down + right, max(abs(right), abs(down)) / (2 * far)
        fault.text = f"{name} is in the wrong place: move it {' and '.join(move)}, to {box([now[0] - right, now[1] - down, *now[2:]])}."
        fault.again = lambda *frames: self.relocate(fault, name, now, right, down, *frames)
        return bool(move) and fault.size > 1

    def movements(self) -> None:
        for kinds in (("flash", "freeze", "speed"), ("camera",), ("move",), ("appear", "vanish", "change")):  # a stop breaks off the moves around it
            pairs, gone, added = match(self.a.of(*kinds), self.b.of(*kinds), self.apart, self.reach)
            for x, y in pairs:
                self.partner[x["id"]] = y
                if max(self.a.notice[x["id"]], self.b.notice[y["id"]]) >= CLEAR and not self.lost(x):
                    self.movement(x, y)
            for x in gone:
                if self.a.notice[x["id"]] >= CLEAR and not self.lost(x):
                    text = f"Missing at {span(x)}: {tell(x)}."
                    self.mark(self.judge(("movements", x["id"]), self.a.notice[x["id"]] + 1, 1, 5, f"{x['kind']} gone", x["start"], text, x["conf"], where=self.where(x), because=self.causes(x)), x)
            for y in added:
                if self.b.notice[y["id"]] >= CLEAR and not self.foreign(y):
                    text = f"Not in the original, at {span(y)}: {tell(y)}."
                    self.mark(self.judge(("movements", f"added {y['id']}"), self.b.notice[y["id"]] + 1, 1, 5, f"{y['kind']} added", y["start"], text, y["conf"], where=self.where(self.back(y)), because=self.causes(y)), y)

    def apart(self, x: dict, y: dict) -> float:
        d, e = x["data"], y["data"]
        if x["kind"] != y["kind"] or d.get("move") != e.get("move"):
            return 1
        gap = abs(self.late((x["start"] + x["end"]) / 2, (y["start"] + y["end"]) / 2))
        one, two = (v.get("box_to") or v.get("box") for v in (d, e))
        apart = np.abs(middle(one) - middle(two)).max() / self.short if one and two and self.same_shape else 0
        return gap / max(800, 2 * (x["end"] - x["start"])) + 2 * apart

    def veil(self, side: Side, e: dict) -> float:
        """How long a transition hides where this movement begins."""
        join = side.join(side.shot_at(e["start"]))
        return join["end"] - join["start"] if e["start"] <= join["end"] + self.frame else 0

    def movement(self, x: dict, y: dict) -> None:
        d, e, thing = x["data"], y["data"], ("movements", x["id"])
        name, at = f"{short(y)} ({span(y)})", y["start"]
        more = {"conf": min(x["conf"], y["conf"]), "where": self.where(x), "because": self.causes(x, y)}
        limit = x["err"] + y["err"] + self.frame + max(self.veil(self.a, x), self.veil(self.b, y))
        long, held = x["end"] - x["start"], y["end"] - y["start"]
        first, last = self.late(x["start"], y["start"]), self.late(x["end"], y["end"])
        found = self.judge(thing, held - long, max(limit, 0.15 * long), 5, f"{x['kind']} length", at, f"{name} takes {seconds(held)}: make it {seconds(long)}, {span(x)}.", **more)
        found = found or self.judge(thing, min(first, last, key=abs), limit, 5, f"{x['kind']} time", at, f"{name} is {when(first)}: start it at {clock(x['start'])}.", **more)
        if "amount" in d and "amount" in e and d["move"] != "shake":
            one, two = (abs(v["amount"] - 1) if "zoom" in v["move"] else v["amount"] for v in (d, e))
            text = f"{name}, which is too {'much' if two > one else 'little'}. It should be: {tell(x).split(', ')[0]}."
            self.judge(thing, two - one, 0.12 * one + (0.01 if "zoom" in d["move"] else 5), 5, "camera amount", at, text, **more)
        if "box_from" in d and "box_from" in e and self.same_shape:
            one, two = (middle(v["box_to"]) - middle(v["box_from"]) for v in (d, e))
            text = f"{name} takes another way. It should be: {box(d['box_from'])} → {box(d['box_to'])}."
            found = self.judge(thing, float(np.linalg.norm(two - one)), 0.05 * self.short + 0.1 * float(np.linalg.norm(one)), 5, "way", at, text, **more) or found
        if d.get("curve") and e.get("curve"):
            text = f"{name} moves with {ease(e['ease'])}: make it {ease(d['ease'])} ({d['ease']})."
            self.judge(thing, d["ease"] != e["ease"] and not set(d["curve"]) & set(e["curve"]), 0.5, 6, f"ease {d['ease']}", at, text, **more)
        self.mark(found, x, y)

    # Sound

    def words(self) -> tuple[list[tuple], list[tuple]]:
        """Words that both say, and the stretches that differ, as (words of the original, words of the copy)."""
        a, b = ([e for e in side.of("word") if not e["data"].get("doubt") and plain(e["data"]["text"])] for side in (self.a, self.b))
        blocks = SequenceMatcher(None, *([plain(e["data"]["text"]) for e in row] for row in (a, b)), autojunk=False).get_opcodes()
        pairs = [p for tag, i, k, j, l in blocks if tag == "equal" for p in zip(a[i:k], b[j:l])]
        return pairs, [(a[i:k], b[j:l]) for tag, i, k, j, l in blocks if tag != "equal"]

    def sound(self) -> None:
        """Voice, music and effects each keep one clock. If all of them are off by the same time, that is one fault."""
        self.drift()
        words, differ = self.words()
        for one, two in differ:
            one, two = [x for x in one if not self.lost(x)], [y for y in two if not self.foreign(y)]
            should, said = (" ".join(e["data"]["text"] for e in row) for row in (one, two))
            if not one + two or plain(said).replace(" ", "") == plain(should).replace(" ", ""):
                continue
            at = (two or one)[0]["start"]
            text = f"The voice says “{said}” at {clock(at)}: it should say “{should}”." if one and two else f"“{should}” is not said: it belongs at {clock(at)}." if one else f"“{said}” at {clock(at)} is not said in the original."
            for e in one or two:
                self.things["words"].add(e["id"] if one else f"added {e['id']}")
            self.judge(("words", (one or two)[0]["id"]), 1 + len(one) + len(two), 1, 3, "words", at, text, min(e["conf"] for e in one + two), heard=self.hear(*(one or [self.back(e) for e in two])))
        effects, gone, added = self.same_effects()
        self.partner |= {x["id"]: y for x, y in effects}
        groups = {
            "voice": [(x["start"], y["start"], x["err"] + y["err"]) for x, y in words],
            "music": self.beats(),
            "effects": [(self.point(x), self.point(y), x["err"] + y["err"]) for x, y in effects],
        }
        off = {name: self.offset(row) for name, row in groups.items() if row}
        for name in [n for n in off if len(groups[n]) == 1]:  # one sound is a group only together with others
            off[name] *= any(len(groups[n]) > 1 and ms and abs(ms - off[name]) < 40 for n, ms in off.items())
        moved = [ms for ms in off.values() if ms]
        act = lambda ms: f"{seconds(ms)} {'earlier' if ms > 0 else 'later'}"
        if len(moved) == len(off) > 1 and max(moved) - min(moved) < 40:
            ms = median(moved)
            self.judge(("basics", "sound time"), ms, 12, 2, "sound time", 0, f"All sound is {when(ms)} against the picture: move the sound track {act(ms)}.")
        else:
            for name, ms in off.items():
                beat = " The cuts then sit on the beat as in the original." if name == "music" and (self.a.timeline["sync"].get("beats") or {}).get("on_purpose") else ""
                self.judge(("basics", f"{name} time"), ms, 12, 2, "sound time", 0, f"The {name} {'are' if name == 'effects' else 'is'} {when(ms)}: move all of it {act(ms)}.{beat}")
        for x, y in words:
            late = self.late(x["start"], y["start"], 300) - off["voice"]
            text = f"“{y['data']['text']}” is said {when(late)}: it belongs at {clock(x['start'])}, not {clock(y['start'])}."
            self.judge(("words", x["id"]), late, x["err"] + y["err"] + 40, 5, "word", y["start"], text, heard=self.hear(x))
        self.effects(effects, gone, added, off.get("effects", 0))
        self.music()
        self.levels({0.0, *off.values()})

    def drift(self) -> None:
        """Sound that runs a little faster or slower than the picture. It takes minutes to be noticed, and is one fault, not one for each word."""
        row = [(x["start"], y["start"]) for x, y in self.words()[0]]
        row += [(self.point(x), self.point(y)) for x, y in self.same_effects()[0]]
        x, y = np.array(sorted(row) or [(0, 0)]).T
        shots = [self.a.shot_at(ms) for ms in x]
        late = y - x - [self.shift.get(i, 0) for i in shots]
        if len(x) < 8 or x[-1] - x[0] < 120_000 or (rate := slope(x, late, 60_000)) is None:
            return
        level = lambda rest: np.mean(np.abs(rest - np.median(rest)) < 45)
        if level(late - rate * x) < 0.8 or level(late) > 0.6:
            return
        pace = {i: self.b.lasts(j) / max(self.a.lasts(i), 1) - 1 for i, j in self.pairs.items()}
        along = level(late - [pace.get(i, 0) * (ms - self.a.starts[i]) for i, ms in zip(shots, x)]) > 0.6  # the picture of a long take runs away as well
        end = rate * self.a.length
        text = f"The sound runs {abs(rate):.2%} too {'slow' if rate > 0 else 'fast'}, {when(end)} at the end: change its length by x{1 / (1 + rate):.4f}."
        if along or self.judge(("basics", "sound speed"), rate, 0.0002, 2, "sound speed", 0, text):
            self.b.fit(self.b.time, *self.b.scale, 1 / (1 + rate))

    @staticmethod
    def point(e: dict) -> float:
        """The part of a sound that an editor lines up with the picture."""
        part = POINT.get(e["data"].get("shape"), "onset")
        return e["data"].get(part, e["end"] if part == "end" else e["start"])

    def same_effects(self) -> tuple[list[tuple], list, list]:
        """Pairs of effects. All of them may be late by the same time: then those close together only find their own partners when that is known."""
        one, two = self.a.of("effect"), self.b.of("effect")
        slip = 0.0
        for ride in (lambda x: 0, lambda x: self.shift.get(self.a.shot_at(x), 0)):
            gaps = [self.point(y) - self.point(x) - ride(self.point(x)) for x in one for y in two if x["data"].get("shape") == y["data"].get("shape")]
            gaps = np.sort([g for g in gaps if abs(g) < 1000])
            votes = np.searchsorted(gaps, gaps + 30) - np.arange(len(gaps))  # how many agree to 30 ms
            if len(gaps) and votes.max() >= max(2, 0.7 * min(len(one), len(two))):
                first = min(np.flatnonzero(votes == votes.max()), key=lambda i: abs(gaps[i]))
                slip = float(np.median(gaps[first : first + votes[first]]))
                break

        def cost(x: dict, y: dict) -> float:
            d, e = x["data"], y["data"]
            gap = abs(self.late(self.point(x), self.point(y) - slip, 300))
            return gap / 1000 + 0.4 * (d.get("shape") != e.get("shape")) + min(0.3, abs(d.get("level", 0) - e.get("level", 0)) / 60)

        return match(one, two, cost, self.reach)

    def offset(self, row: list[tuple]) -> float:
        """How late a whole group of sounds is, or 0. It follows the picture or its own clock, whichever explains it better."""
        found = []
        for ride in (lambda x: 0, lambda x: self.shift.get(self.a.shot_at(x), 0)):
            late = [y - x - ride(x) for x, y, _ in row]
            ms, limit = median(late), max(median(err for *_, err in row), 12)
            found.append((-np.mean([abs(g - ms) <= limit for g in late]), abs(ms), ms if abs(ms) > limit else 0.0))
        share, _, ms = min(found)
        return ms if share <= -0.7 else 0.0

    def effects(self, pairs: list[tuple], gone: list, added: list, off: float) -> None:
        for x in gone:
            if not self.lost(x):
                self.judge(("sound effects", x["id"]), 3, 1, 3, "effect gone", x["start"], f"Sound missing at {clock(self.point(x))}: {tell(x)}, {self.beside(x)}.", x["conf"], heard=self.hear(x))
        for y in added:
            if not self.foreign(y):
                self.judge(("sound effects", f"added {y['id']}"), 2, 1, 3, "effect added", y["start"], f"Sound at {clock(self.point(y))} is not in the original: {tell(y)}.", y["conf"], heard=self.hear(self.back(y)))
        for x, y in pairs:
            link = self.a.links.get(x["id"], {"picture": ""})
            own, seen = self.a.by_id.get(link["picture"]), self.partner.get(link["picture"])
            late, limit = self.late(self.point(x), self.point(y), 300) - off, max(x["err"] + y["err"], self.frame / 2) + 5
            if own and seen:  # it may go along with its picture, whose times are only as good as they were measured
                rough = limit + own.get("err", 0) + seen.get("err", 0)
                along = min((self.point(y) - self.point(x) - off - seen[k] + own[k] for k in ("start", "end")), key=abs)
                late, limit = min((late, limit), (along, rough), key=lambda pair: abs(pair[0]) / pair[1])
            shape = "sound" if y["data"].get("shape") == "other" else y["data"].get("shape")
            text = f"The {shape} at {clock(self.point(y))} is {when(late)}: move it to {clock(self.point(x))}, {self.beside(x)}."
            self.judge(("sound effects", x["id"]), late, limit, 4, "effect time", y["start"], text, min(x["conf"], y["conf"]), heard=self.hear(x))

    def beside(self, x: dict) -> str:
        """Where the original has this sound, against its picture."""
        link = self.a.links.get(x["id"])
        if not link:
            return "with nothing on screen"
        picture = self.a.by_id[link["picture"]]
        what = {"cut": "the cut", "transition": f"the middle of the {tell(picture)}", "stop": "the thing stops", "peak": "the thing is fastest"}.get(link["moment"], f"the {picture['kind']}")
        return f"{abs(link['offset']):.0f} ms {'after' if link['offset'] > 0 else 'before'} {what}" if abs(link["offset"]) >= 10 else f"exactly on {what}"

    def beats(self) -> list[tuple]:
        """Each beat of the original with the nearest one of the copy, where the tempo is the same."""
        a, b = self.a.of("beat"), self.b.of("beat")
        one, two = (next((e["data"].get("tempo") for e in side.of("music")), None) for side in (self.a, self.b))
        if min(len(a), len(b)) < 4 or not one or not two or abs(one / two - 1) > 0.02:
            return []
        times, row = np.array([e["start"] for e in b]), []
        for x in a:
            goals = {x["start"], x["start"] + self.shift.get(self.a.shot_at(x["start"]), 0)}
            near = min((float(times[np.abs(times - goal).argmin()]) for goal in goals), key=lambda t: abs(self.late(x["start"], t, 0)))
            row.append((x["start"], near, x["err"] + b[0]["err"]))
        return row

    def music(self) -> None:
        one, two = self.a.of("music"), self.b.of("music")
        for x in one[len(two) :]:
            self.judge(("music", x["id"]), 8, 1, 3, "music", x["start"], f"Music is missing {span(x)}: {tell(x)}.", x["conf"], heard=self.hear(x))
        for y in two[len(one) :]:
            self.judge(("music", f"added {y['id']}"), 8, 1, 3, "music", y["start"], f"Music at {span(y)} is not in the original.", y["conf"], heard=self.hear(self.back(y)))
        for x, y in zip(one, two):
            d, e, thing = x["data"], y["data"], ("music", x["id"])
            if d.get("tempo") and e.get("tempo"):
                rate = min((d["tempo"] / e["tempo"] * k for k in (1, 2, 0.5)), key=lambda r: abs(r - 1))
                self.judge(thing, rate - 1, 0.012, 3, "tempo", y["start"], f"The music runs at {e['tempo']:g} BPM: it should be {d['tempo']:g} (x{rate:.3f}).", heard=self.hear(x))
            keys = [{v["key"], v.get("or_key", v["key"])} for v in (d, e) if v.get("key")]
            if len(keys) == 2:
                self.judge(thing, not keys[0] & keys[1], 0.5, 6, "key", y["start"], f"The music is in {e['key']}, the original in {d['key']}: is it the same piece?", heard=self.hear(x))
        apart = lambda p, q: abs(self.late((p["start"] + p["end"]) / 2, (q["start"] + q["end"]) / 2, 300)) / 1500
        for x in match(self.a.of("duck"), self.b.of("duck"), apart, self.reach)[1]:
            if not self.lost(x) and x["data"].get("depth", 0) >= 8:
                self.judge(("music", x["id"]), 2, 1, 6, "duck", x["start"], f"The music does not make room for the voice at {span(x)}: pull it down {x['data']['depth']:.0f} dB.", x["conf"], heard=self.hear(x))
        one, two = self.lufs
        if one is not None and two is not None:
            text = f"The whole sound is {abs(two - one):.1f} dB too {'loud' if two > one else 'quiet'}: {two:.1f} LUFS, should be {one:.1f}."
            self.judge(("basics", "loudness"), two - one, 1.5, 8, "loudness", 0, text)

    def sides(self) -> None:
        """Left and right the other way round, or one sound on both sides where the original has two. Told from what differs between them, second by second."""
        rate, slip = 4000, 80  # samples a second, and those the two may be apart
        if abs(self.b.time - 1) > 0.01:
            return
        try:
            one, two = (side.pack.media.audio(rate, 2, 0, min(side.source["duration"], 600_000)) for side in (self.a, self.b))
        except SystemExit:
            return
        if one.shape[1] < 2 or two.shape[1] < 2:
            return
        loud = [float(np.square(side).mean()) for side in (one, two)]
        if min(loud) < 1e-10:
            return
        apart, like, left = [(side[:, 0] - side[:, 1]) * (loud[0] / power) ** 0.5 for side, power in zip((one, two), loud)], [], []  # the copy as loud as the original
        for start in range(0, len(one) - rate, rate):
            x = apart[0][start : start + rate]
            if np.square(x).mean() < max(1e-8, 0.003 * np.square(one[start : start + rate]).mean()):  # hardly two sides
                continue
            went = round(self.shift.get(self.a.shot_at(1000 * start / rate + 500), 0) * rate / 1000)  # with its shot, or it stayed where it was
            near = [apart[1][start + by - slip : start + by + rate + slip] for by in {0, went} if start + by >= slip and start + by + rate + slip <= len(two)]
            if near:
                fits = np.concatenate([np.correlate(y, x, "valid") for y in near]) / (np.square(x).sum() + 1e-12)  # 1: the same, -1: the other way round
                like.append(float(fits[np.abs(fits).argmax()]))
                left.append(max(float(np.square(y).mean()) for y in near) / float(np.square(x).mean()))
        if len(like) < 5:
            return
        swapped, gone = np.median(like) < -0.4, np.median(left) < 0.05
        text = "Left and right are the wrong way round: swap the two sides of the sound." if swapped else "The sound is the same on both sides, and the original has two different ones: export it in stereo."
        self.judge(("basics", "sides"), float(swapped or gone), 0.5, 4, "sides", 0, text)

    @cached_property
    def loud(self) -> list[np.ndarray]:
        """How loud each of the two is in every step of its own time, or nothing when a video is gone."""
        try:
            return [np.maximum(levels(side.pack.media.audio(RATE, 1), STEP), QUIET) for side in (self.a, self.b)]
        except SystemExit:
            return []

    def exchanged(self) -> bool:
        """Is it the sound of something else? Then it gets loud and soft at other times, whatever its level and however late it is, and says other words."""
        if not self.loud or abs(self.b.time - 1) > 0.01 or len(self.words()[0]) > 0.3 * min(len(side.of("word")) for side in (self.a, self.b)) > 0:
            return False
        a, b = self.loud
        like, far = [], 2000 // STEP
        for by in range(-far, far + 1):
            x, y = a[max(0, -by) :], b[max(0, by) :]
            x, y = x[: len(y)], y[: len(x)]
            both = (x > a.max() - 45) & (y > b.max() - 45)  # a hole is a fault of its own
            if both.sum() * STEP > 5000 and min(x[both].std(), y[both].std()) > 1:  # of a steady hum nobody can tell
                like.append(np.corrcoef(x[both], y[both])[0, 1])
        return bool(like) and max(like) < 0.5

    def levels(self, off: set[float]) -> None:
        """Where the copy is louder or quieter for a while. `off` is how late its groups of sounds are."""
        if not self.loud or abs(self.b.time - 1) > 0.01:
            return
        self.things["basics"].add("level")
        if (rows := self.steps(off)) is None:
            return
        ms, one, two, by = rows
        gap = usual(two - one)
        whole = 0.0 if np.mean(np.abs(gap) < 1.5) > 0.25 else float(np.median(gap))  # a quarter at the right level is no accident
        self.louder = ms, gap
        others, found = [f for f in self.faults if f.heard and f.kind != "duck"], []
        for way in (1, -1):
            for i, k in runs(bridged(way * (gap - whole) > 3, 8)):
                if (k - i) * STEP < 700:
                    continue
                start, end = ms[i] - STEP / 2, ms[k - 1] + STEP / 2
                now, last = start + by[i], end + by[k - 1]
                ends = last > self.b.length - 150 or k == len(ms) and len(self.b.shots) - 1 in self.origin  # after it nothing can be heard
                place = f"from {clock(now)} to {'the end' if ends else clock(last)}"
                place += f" ({clock(start)}-{clock(end)} in the original)" if abs(by[i]) > self.near else ""
                much, was, has = two[i:k] - one[i:k] - whole, np.median(one[i:k]), np.median(two[i:k])
                if min(was, has) < QUIET + 5 and max(was, has) > QUIET + 10:
                    text = f"There is {'' if way > 0 else 'no '}sound {place}: the original has {'none' if way > 0 else 'some'} there."
                elif np.ptp(np.percentile(much, [20, 80])) < 4:
                    text = f"The sound is {abs(np.median(much)):.0f} dB too {'loud' if way > 0 else 'quiet'} {place}{', on top of the whole' if whole else ''}: {'lower' if way > 0 else 'raise'} it there."
                else:
                    text = f"The sound is about {abs(np.median(much)):.0f} dB too {'loud' if way > 0 else 'quiet'} {place}, but not evenly: something in it is {'too much' if way > 0 else 'missing'} or has another level."
                because = tuple(f for f in others if min(end, max(v for _, v in f.heard)) - max(start, min(u for u, _ in f.heard)) > (end - start) / 2)
                found.append(self.judge(("basics", "level"), float(np.median(much)), 2, 4, "level", float(now), text, because=because))
        for f in self.faults:
            if f.kind == "loudness" and not whole:
                f.because += tuple(filter(None, found))

    def steps(self, off: set[float]) -> np.ndarray | None:
        """Every step in which one of the two can be heard: its time, the level of both, and how much later the copy has it."""
        one, two = self.loud
        ms, pace = (np.arange(len(one)) + 0.5) * STEP, self.b.time * self.b.sound
        rides = np.array([self.shift.get(self.a.shot_at(t), np.nan) for t in ms])
        heard, rows = [np.percentile(side, 95) - 35 for side in (one, two)], []
        for ride in np.unique(np.round(rides[~np.isnan(rides)], -1)):  # shots that moved by the same time
            k, tries = np.flatnonzero(np.round(rides, -1) == ride), []
            for stays, late in product((0, 1), off):  # the sound has moved with them, or clearly fits better where it was
                by = late + (0 if stays else float(np.median(rides[k])))
                there = np.interp((ms[k] + by) / pace, (np.arange(len(two)) + 0.5) * STEP, two, np.nan, np.nan)
                kept = (one[k] > heard[0]) & ~np.isnan(there) | (there > heard[1])
                if kept.any():
                    gap = (there - one[k])[kept]
                    tries.append((float(np.abs(gap - usual(gap)).mean()) + 0.3 * stays, abs(by), np.stack([ms[k][kept], one[k][kept], there[kept], np.full(len(gap), by)])))
            rows += [min(tries, key=lambda t: t[:2])[2]] if tries else []
        rows = np.concatenate(rows, 1) if rows else np.zeros((4, 0))
        return rows[:, np.argsort(rows[0])] if rows.shape[1] >= 20 else None

    @cached_property
    def lufs(self) -> list[float | None]:
        return [next((e["data"]["lufs"] for e in side.of("loudness") if "lufs" in e["data"]), None) for side in (self.a, self.b)]

    # Proof

    def prove(self) -> None:
        """Acquit what the videos do not confirm: at the moment and place in question both look or sound the same."""
        if abs(self.b.time - 1) > 0.01:  # nothing sounds the same at another speed, and no two frames of a moving camera are the same one, so nothing about them can be proved
            self.blind.append("effects and levels of the sound, camera moves and stops until the speed is right")
            for f in [f for f in self.faults if f.heard or f.kind.startswith(("camera", "freeze"))]:
                self.faults.remove(f)
                self.things[f.thing[0]].discard(f.thing[1])
        if not any(f.where or f.heard for f in self.faults):
            return
        try:
            films = self.a.pack.media, self.b.pack.media
        except SystemExit:
            self.blind.append("doubtful places in the videos themselves, because one is gone")
            return
        same = self.seen_same([f for f in self.faults if f.where], *films) | self.heard_same([f for f in self.faults if f.heard], *films)
        self.faults = [f for f in self.faults if id(f) not in same]

    def heard_same(self, asked: list[Fault], one, two) -> set[int]:
        pace = self.b.time * self.b.sound
        whole = self.lufs[1] - self.lufs[0] if None not in self.lufs else 0
        ms, gap = self.louder

        def same(start: float, end: float) -> bool:
            start, end, k = max(0, start), min(end, self.a.length), self.a.shot_at((start + end) / 2)
            if start >= end:  # the original is over by then
                return False
            near = gap[(ms > start - 300) & (ms < end + 300)]
            louder = float(np.median(near)) if len(near) else whole
            tries = [(0.0, start, end)]
            if k in self.shift:  # with its shot, as far as the shots around it moved by the same time: beyond that something was cut out or put in
                by, first, last = self.shift[k], k, k
                together = lambda i: i in self.shift and abs(self.shift[i] - by) < 2
                while together(first - 1):
                    first -= 1
                while together(last + 1):
                    last += 1
                tries.append((by, max(start, self.a.starts[first]), min(end, self.a.shots[last]["end"])))
            sound = lambda film, start, long: film.audio(48000, 1, start, start + long)[:, 0]
            return any(sounds_same(sound(one, a, b - a), sound(two, (a + by) / pace, b - a), louder) for by, a, b in tries if a + by >= 0 and b + by <= self.b.length)

        return {id(f) for f in asked if all(same(*stretch) for stretch in f.heard)}

    @staticmethod
    def hear(*events: dict) -> tuple:
        """The stretches that show whether two sounds are the same: all of a short one, three pieces of a long one."""
        start, end = min(e["start"] for e in events), max(e["end"] for e in events)
        if end - start <= 1500:
            return ((start - 50, max(end, start + 50) + 50),)
        return tuple((start + share * (end - start) - 250, start + share * (end - start) + 250) for share in (0.15, 0.5, 0.85))

    def seen_same(self, asked: list[Fault], *films) -> set[int]:
        cuts = []
        for side, film in zip((self.a, self.b), films):
            wanted = defaultdict(list)
            for n, f in enumerate(asked):
                for m, ms in enumerate(f.where[0]):
                    if side is self.b:
                        ms += self.shift.get(self.a.shot_at(ms), 0)
                    wanted[int(np.abs(film.times * side.time - ms).argmin())].append((n, m))
            found, picks = {}, sorted(wanted)
            jumps = [k for k in range(1, len(picks)) if film.times[picks[k]] - film.times[picks[k - 1]] > 3000]
            for first, stop in pairwise([0, *jumps, len(picks)] if picks else []):  # reading on is cheaper than jumping only for a few seconds
                for frame in film.frames(film.times[picks[first]] - 1, film.times[picks[stop - 1]] + 1, pick=set(picks[first:stop])):
                    found |= {(n, m): self.crop(side, frame.image, *asked[n].where[1:]) for n, m in wanted[frame.index]}
            cuts.append(found)
        same, graded = set(), {f.thing[1] for f in self.faults if f.kind in ("light", "saturation") or f.kind.startswith("tint")}
        for n, f in enumerate(asked):
            k = self.a.shot_at(f.where[0][0])
            light = f.thing[0] != "shots" and k in self.pairs and self.b.shots[self.pairs[k]]["id"] in graded
            frames = [(cuts[0].get((n, m)), cuts[1].get((n, m))) for m in range(len(f.where[0]))]
            if f.again and all(image is not None for image in frames[0]):
                same |= set() if f.again(*frames[0]) else {id(f)}
            elif any(not other_colours(*pair) for pair in frames) if f.always else all(looks_same(*pair, light) or f.thing[0] == "movements" and f.where[1] and not other_colours(*pair, 0.05) for pair in frames):
                same.add(id(f))
        return same

    def crop(self, side: Side, image: np.ndarray, place: list[float] | None, tall: float | None) -> np.ndarray:
        """That part of a frame, as large in both videos: letters up to two blocks high, other things up to fifteen blocks long."""
        h, w = image.shape[:2]
        fx, fy = w / self.a.source["width"], h / self.a.source["height"]
        if not place:  # a mark in the corner does not make another picture of the frame
            image, edge = image.copy(), 0.05 * self.short
            for x, y, wide, high in (f.where[1] for f in self.faults if f.kind.startswith("part")):
                image[max(0, round((y - edge) * fy)) : round((y + high + edge) * fy), max(0, round((x - edge) * fx)) : round((x + wide + edge) * fx)] = 0
        x, y, wide, high = place or (0, 0, self.a.source["width"], self.a.source["height"])
        part = image[max(0, round(y * fy)) : max(1, round((y + high) * fy)), max(0, round(x * fx)) : max(1, round((x + wide) * fx))]
        scale = min(2 * BLOCK / (tall or max(wide, high) / 7.5), 1, self.b.source["width"] / self.a.source["width"])  # never larger than it was filmed
        size = [max(BLOCK, round(length * scale / f)) for length, f in ((part.shape[1], fx), (part.shape[0], fy))]
        return cv2.resize(part, size, interpolation=cv2.INTER_AREA) if part.size else np.zeros((BLOCK, BLOCK, 3), np.uint8)

    # Telling it

    def run(self) -> str:
        self.basics()
        self.shots()
        both = self.a.has & self.b.has
        if "text" in both:
            self.texts()
        for i, j in self.pairs.items():
            if self.pictures and i not in self.other:
                self.parts(i, j)
        if "motion" in both:
            self.movements()
        if self.a.source["sound"] and self.b.source["sound"]:
            if self.exchanged():
                self.judge(("basics", "sound"), 1, 0.5, 0, "sound", 0, "All of the sound is another one, from beginning to end: put the sound of the original under the picture.")
                self.blind.append("what is said and heard, because the sound is another one")
            else:
                self.sound()
                self.sides()
        self.prove()
        left = {id(f) for f in self.faults}
        self.faults = [f for f in self.faults if not any(id(c) in left for c in f.because)]
        return self.report()

    @cached_property
    def blind(self) -> list[str]:
        """What was not measured in one of the two."""
        found = [STAGES[s] for s in STAGES if s not in self.a.has & self.b.has and (self.a.source["sound"] or s not in ("speech", "music", "sound"))]
        return found + ([] if self.pictures else ["the pictures themselves"])

    def grouped(self) -> list[Fault]:
        """The same fault on three things or more is told once."""
        rows, groups = [], defaultdict(list)
        for f in sorted((f for f in self.faults if f.sure), key=lambda f: f.at):
            groups[f.kind].append(f)
        for kind, group in groups.items():
            while group:
                usual = median_low(f.amount for f in group)
                alike = [f for f in group if abs(f.amount - usual) <= 0.35 * abs(usual)]
                group = [f for f in group if f not in alike]
                if len(alike) < 3 or kind in ("gone", "added", "moved", "length", "cut", "words", "text gone", "text added", "wording"):
                    rows += alike
                    continue
                one = next(f for f in alike if f.amount == usual)
                others = [clock(f.at) for f in alike if f is not one]
                times = ", ".join(others[:8]) + (" and on" if len(others) > 8 else "")
                rows.append(replace(one, size=sum(f.size for f in alike), text=f"{one.text} The same for {len(others)} more, at {times}."))
        return sorted(rows, key=lambda f: (f.rank, -f.size))

    def report(self) -> str:
        a, b = self.a, self.b
        for i in () if self.replaced else self.other:
            one, two = a.shots[i], b.shots[self.pairs[i]]
            text = f"{two['id']} ({span(two)}) shows another picture than {one['id']} of the original."
            self.judge(("shots", two["id"]), 3, 1, 1, "picture", two["start"], text)
        rows = self.grouped()
        unsure = [f for f in self.faults if not f.sure]
        self.numbered = rows[:MOST] + unsure[:4]
        wrong = {f.thing for f in self.faults}
        fit = {kind: (sum((kind, n) not in wrong for n in names), len(names)) for kind, names in self.things.items()}
        good, all_ = map(sum, zip(*fit.values()))
        name = f"{b.source['file']} (the copy) against {a.source['file']} (the original)"
        if rows:
            lines = [f"{name}: {len(rows)} to fix, {good} of {all_} things fit."]
            if any(abs(s) > self.near for s in self.shift.values()):
                lines.append("Times to change to are the original's: they hold once the lines above them are done.")
            lines += [f"{n}. {f.text}" for n, f in enumerate(rows[:MOST], 1)]
            lines += [f"And {len(rows) - MOST} smaller ones. Fix these first, then compare again."] if len(rows) > MOST else []
        else:
            lines = [f"{name}: {'the same as far as it was measured' if self.blind else 'same'}. All {good} things fit within the measuring error."]
        if self.replaced:
            lines.append(f"{len(self.other)} of {len(self.pairs)} shots show other pictures. Right if you replaced the footage.")
        if unsure:
            doubts = [f"{n}. {f.text}" for n, f in enumerate(self.numbered, 1) if not f.sure]
            lines.append(f"Too poorly measured to be sure, look yourself: {' '.join(doubts)}" + (f" And {len(unsure) - 4} more." if len(unsure) > 4 else ""))
        lines.append(f"Fit: {', '.join(f'{n} of {of} {kind}' for kind, (n, of) in fit.items())}. Not compared: {', '.join([*self.blind, *(['how loud it is from moment to moment'] if self.a.source['sound'] and self.b.source['sound'] and not self.loud else []), 'fonts', 'fine detail', *(['single frames that are lost or shown twice'] if self.pictures else []), 'how loud each effect is and what it is like'])}.")
        if self.numbered:
            more = "" if len(rows) > MOST or len(unsure) > 4 else "Nothing else differs in what was compared, so the two briefs add nothing. "
            lines.append(f"{more}To see a fault, the original above the copy: this command with --show 1{', or --show 1,2' if len(self.numbered) > 1 else ''}.")
        else:
            lines.append("There is nothing to fix in what was compared, and the two briefs add nothing.")
        return "\n".join(lines)

    # Showing it

    def show(self, n: int) -> str:
        """Fault n as a picture: the moments that show it in both videos, or the sound of both."""
        if not 0 < n <= len(self.numbered):
            raise SystemExit(f"There is no fault {n}: {f'the numbers go to {len(self.numbered)}' if self.numbered else 'nothing is wrong'}.")
        f, sides, name = self.numbered[n - 1], (self.a.pack, self.b.pack), f"against_{self.a.pack.folder.stem.replace('.', '_')}_{n}"
        if f.heard or f.kind in ("level", "loudness", "sound", "sound time", "sound speed"):
            return f"{n}. {f.text}\n{sound_against(sides, self.stretches(f), name)}"
        place, whole = f.where[1] if f.where else None, (self.a.source["width"], self.a.source["height"])
        if place and place[2] * place[3] < 0.2 * whole[0] * whole[1]:  # close up, with as much around it
            edge = 0.5 * max(place[2:])
            left, top = (max(0, place[k] - edge) for k in (0, 1))
            right, low = (min(whole[k], place[k] + place[k + 2] + edge) for k in (0, 1))
            boxes = [[round(v / s) for v, s in zip((left, top, right - left, low - top), (x, y, x, y))] for x, y in ((1, 1), self.b.scale)]
        else:
            boxes = [None, None]
        pairs = [(x, None if y is None else y / self.b.time) for x, y in self.moments(f)]
        return f"{n}. {f.text}\n{against(sides, pairs, boxes, name)}"

    def stretches(self, f: Fault) -> tuple[tuple[float, float], tuple[float, float]]:
        """Up to ten seconds of sound in which a fault is heard, in the original and, beside the same pictures, in the copy."""
        first = next((e["start"] for kind in ("effect", "word", "beat") for e in self.a.of(kind)[:: -1 if f.kind == "sound speed" else 1]), 0)
        if f.kind == "level":
            first = self.back({"start": f.at, "end": f.at})["start"]
        start, end = (min(u for u, _ in f.heard), max(v for _, v in f.heard)) if f.heard else (first, first + 6000)
        by = self.shift.get(self.a.shot_at(start), 0)
        start = max(0, -by, start - 2000)
        end = max(start + 1000, min(start + 10_000, end + 2000, max(self.a.length, self.b.length - by)))
        return (start, end), (max(0, start + by) / self.b.time, (end + by) / self.b.time)

    def moments(self, f: Fault) -> list[tuple[float | None, float | None]]:
        """Times of the original and of the copy that belong together and show a fault of the picture. None: there is no such moment."""
        a, b, two = self.a, self.b, 2 * self.frame
        along = lambda ms: (ms, ms + self.shift[a.shot_at(ms)] if a.shot_at(ms) in self.shift else None)
        inside = lambda s: [s["start"] + share * (s["end"] - s["start"]) for share in (0.15, 0.5, 0.85)]
        if f.where:
            times = f.where[0]
            return [along(ms) for ms in (np.linspace(min(times), max(times), 5) if f.thing[0] == "movements" else times)]
        if f.kind == "gone":
            s = a.shots[a.shot_at(f.at)]
            return [along(ms) for ms in (s["start"] - two, *inside(s), s["end"] + two) if 0 <= ms < a.length]
        if f.thing[0] in ("shots", "joins"):
            j = next(j for j, s in enumerate(b.shots) if s["id"] == f.thing[1])
            s, i = b.shots[j], self.origin.get(j)
            if i is None:  # added
                back = lambda ms: (ms - self.shift[k] if (k := self.origin.get(b.shot_at(ms))) is not None else None, ms)
                return [back(ms) for ms in (s["start"] - two, *inside(s), s["end"] + two) if 0 <= ms < b.length]
            if f.kind in ("length", "cut"):  # the end of this shot in the one and in the other, both on its own clock
                by = self.shift[i]
                ends = a.shots[i]["end"], s["end"] - by
                return [(ms, ms + by) for ms in np.linspace(min(ends) - two, max(ends) + two, 5) if ms < a.length and ms + by < b.length]
            if f.thing[0] == "joins":
                x, y = a.join(i), b.join(j)
                return [(x["start"] + ms, y["start"] + ms) for ms in np.linspace(-two, max(x["end"] - x["start"], y["end"] - y["start"]) + two, 5)]
            return [along(ms) for ms in inside(a.shots[i])]
        return [(share * a.length, share * b.length) for share in (0.1, 0.5, 0.9)]


def compare(one: Pack, two: Pack, *show: int) -> str:
    """What differs. With numbers of faults to `show` these as pictures instead, 0 for all of them."""
    for pack in (one, two):
        pack.need_picture("Two versions are compared by their shots. What is said in each, as text: pavfmt captions FILE --as txt")
    made = [(p.timeline["version"], p.timeline["source"].get("tool")) for p in (one, two)]
    if made[0] != made[1]:
        again = [f"`pavfmt {path(p.places[0])} --again`" if p.places else f"{p.timeline['source']['file']}, whose video is gone" for p, by in zip((one, two), made) if by != (SCHEMA, tool())]
        raise SystemExit(f"The two were measured by different versions of pavfmt, which would show as faults. Measure again what is old, then compare: {listed(again)}.")
    check = Check(Side(one), Side(two))
    if not show:
        return check.run() if check.is_copy else beside(check)
    if not check.is_copy:
        raise SystemExit("These are two different edits, so there is no fault to show. Without --show they are set side by side in a table.")
    check.run()
    return "\n".join(map(check.show, range(1, max(1, min(len(check.numbered), MOST)) + 1) if 0 in show else show))


def beside(check: Check) -> str:
    """Two edits that share no pictures: only what differs by more than the scatter inside each of them."""
    a, b = check.a, check.b
    brief = [Brief(side.timeline, [], 1, 0, side.length) for side in (a, b)]
    differs, alike, close = [], [], []

    def row(name: str, values: list, tell, real: bool | None) -> None:
        """`real` is None when the two are too near each other, or too few, to say."""
        told = ["none" if v is None else tell(v) for v in values]
        if told[0] == told[1]:
            real = False
        {True: differs, False: alike, None: close}[real].append((name, *told))

    def number(name: str, values: list, tell, least: float) -> None:
        if values != [None, None]:
            row(name, values, tell, None in values or bool(abs(values[0] - values[1]) > least))

    def counted(name: str, *kinds: str, keep=lambda e: True) -> None:
        """How often a minute. A difference is real when chance gives one as large less than once in a hundred."""
        n = [sum(map(keep, side.of(*kinds))) for side in (a, b)]
        if any(n):
            rate = [60000 * k / side.length for k, side in zip(n, (a, b))]
            real = chance(*n, a.length / (a.length + b.length)) < 0.01
            row(f"{name} a minute", rate, lambda v: f"{v:.0f}", True if real else False if abs(rate[0] - rate[1]) < 0.15 * max(rate) else None)

    first = lambda side, *kinds, keep=lambda e: True: next((e["start"] for e in side.of(*kinds) if keep(e)), None)
    number("length", [a.length, b.length], seconds, 500)
    row("picture", [s.source for s in (a, b)], lambda s: f"{s['width']}x{s['height']}, {s['fps']:g} fps", True)
    for name, kinds in (("first cut", ("cut", "transition")), ("first text", ("text",)), ("first word", ("word",)), ("first sound effect", ("effect",))):
        number(name, [first(side, *kinds) for side in (a, b)], clock, 300)
    number("first face", [first(side, "shot", keep=lambda e: e["data"].get("faces")) for side in (a, b)], clock, 300)
    lengths = [[side.lasts(k) for k in range(len(side.shots))] for side in (a, b)]
    middles = [median(x) for x in lengths]
    luck = shuffled(*lengths) if min(map(len, lengths)) >= 5 else 1
    row("median shot", middles, seconds, True if luck < 0.01 else False if abs(middles[0] - middles[1]) < 0.15 * max(middles) else None)
    counted("joins that are not hard cuts", "transition")
    counted("zooms", "camera", keep=lambda e: "zoom" in e["data"]["move"])
    counted("texts", "text", keep=lambda e: e["data"].get("role") != "scene")
    counted("words", "word")
    counted("sound effects", "effect")
    for role in ("caption", "title"):
        looks = [x.styles.get(role) for x in brief]
        if any(looks):
            place = lambda v: f"{many(round(v['signs']), 'character') if 'signs' in v else many(round(v['words']), 'word')} at a time, {v.get('colour', '')}" + (f", letters {v['tall']:.1%} of the height, at {v['at']:.0%} of it" if "at" in v else "")
            for v, side in zip(looks, (a, b)):
                if v and "middle" in v and "height" in v:
                    v |= {"at": v["middle"] / side.source["height"], "tall": v["height"] / side.source["height"]}
            row(f"{role}s", looks, place, True)
    number("voices", [len(x.speakers) or None for x in brief], str, 0)
    music = [next(iter(side.of("music")), {"data": {}})["data"] for side in (a, b)]
    number("music, beats a minute", [d.get("tempo") for d in music], lambda v: f"{v:g}", 2)
    beats = [(side.timeline.get("sync") or {}).get("beats") for side in (a, b)]
    if any(beats):
        row("cuts on the beat", beats, lambda v: f"{v['on_beat']} of {v['cuts']}" + ("" if v["on_purpose"] else ", may be luck"), None if all(beats) and beats[0]["on_purpose"] == beats[1]["on_purpose"] else True)
    loud = [next((e["data"].get("lufs") for e in side.of("loudness")), None) for side in (a, b)]
    number("loudness", loud, lambda v: f"{v:.0f} LUFS", 2)
    lines = [f"Not a copy: {check.known} of {many(len(b.shots), 'shot')} of {b.source['file']} are in {a.source['file']}. How the two edits differ:"]
    lines += [f"| | {a.source['file']} | {b.source['file']} |", "|---|---|---|", *(f"| {' | '.join(r)} |" for r in differs)]
    lines += [f"About the same: {', '.join(f'{n} ({x})' if x == y else f'{n} ({x}, {y})' for n, x, y in alike)}."] if alike else []
    lines += [f"Too few or too near to tell: {', '.join(f'{n} ({x}, {y})' for n, x, y in close)}."] if close else []
    return "\n".join(lines)


def chance(one: int, two: int, share: float) -> float:
    """How likely two counts lie at least this far from what the lengths of the two videos alone would give."""
    n = one + two
    far = max(0, abs(one - n * share) - 0.5) / (n * share * (1 - share)) ** 0.5
    return erfc(far / 2**0.5)


def shuffled(one: list[float], two: list[float]) -> float:
    """How often dealing all values anew to the two sides moves their middles as far apart."""
    rng, both, n = np.random.default_rng(0), np.log(np.maximum(one + two, 1)), len(one)
    apart = lambda x: abs(np.median(x[:n]) - np.median(x[n:]))
    return float(np.mean([apart(rng.permutation(both)) >= apart(both) - 1e-9 for _ in range(2000)]))
