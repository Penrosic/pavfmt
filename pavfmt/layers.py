"""The measured edit as things to draw: what was laid over the picture, with its moves, and the shots below it."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING

import numpy as np

from .brief import shots_of, spring, swung

if TYPE_CHECKING:
    from .standin import Look, Plate
    from .pack import Pack

AROUND = 15_000  # ms before and after the stretch in which things count that hide what is behind others
LAID = ("title", "caption", "label", "mark")  # texts that somebody put over the picture


# Curves, as player/motion.js has them


def hows(d: dict) -> list[str]:
    """The curves of a move that fit it about as well, in the words the player knows, the likeliest first."""
    kind, names = d.get("ease"), d.get("curve") or ["cubic"]
    if kind in ("in", "out", "in-out"):
        return [f"{kind} {name}" for name in sorted(names, key=lambda name: (name != "cubic", abs(names.index(name) - len(names) // 2)))]
    if kind == "overshoot":
        return [f"overshoot {d.get('overshoot', 10):.3g}"]
    if kind == "spring":
        over, likeliest = spring(d)
        return [f"spring {over:.3g} {swings:g}" for swings in sorted({likeliest, *(spring({"curve": [name]})[1] for name in names)}, key=lambda swings: swings != likeliest)]
    return ["linear"]


def ease(how: str, p: float) -> float:
    kind, *by = how.split()
    if kind in ("in", "out", "in-out"):
        n = {"sine": 1.6, "quad": 2, "cubic": 3, "quart": 4, "expo": 6}[by[0]]
        return p**n if kind == "in" else 1 - (1 - p) ** n if kind == "out" else (2 * p) ** n / 2 if p < 0.5 else 1 - (2 - 2 * p) ** n / 2
    if kind == "overshoot":
        back = _back(float(by[0]))
        return 1 + (back + 1) * (p - 1) ** 3 + back * (p - 1) ** 2
    if kind == "spring":
        over, swings = map(float, by)
        return swung(over, swings, p)
    return p


@cache
def _back(over: float) -> float:
    """The number that makes the usual curve go this many percent past its end."""
    s = np.linspace(0, 20, 2001)
    return float(np.interp(over / 100, 4 * s**3 / (27 * (s + 1) ** 2), s))


def share(t: float, start: float, end: float) -> float:
    return min(1.0, max(0.0, (t - start) / (end - start))) if end > start else float(t >= start)


@dataclass
class Layer:
    """Something that is drawn live. Its box is where it rests, in pixels of the video. Times are ms."""

    event: dict
    start: float
    end: float
    box: list[float]
    rest: float  # a moment at which it stands still and whole
    moves: list[dict] = field(default_factory=list)  # start, end, ease, and from, to as (x, y, scale, turn) away from the rest
    enter: dict | None = None
    exit: dict | None = None
    camera: bool = False  # it is fixed to the picture, which the edit enlarges or moves
    image: np.ndarray | None = None  # the cut-out, RGBA in pixels of the film
    seat: list[float] = field(default_factory=list)  # the box of the small cut-out it was tried with
    marks: np.ndarray | None = None  # where it has ink, over `box`
    corner: np.ndarray | None = None  # of the ink, in pixels of the film
    words: dict = field(default_factory=dict)  # what the scene says of a text
    spoken: list[dict] = field(default_factory=list)  # its words with their times, where they come one by one
    plates: dict[str, Plate] = field(default_factory=dict)  # what is behind it in each shot
    sources: dict[str, list[Look]] = field(default_factory=dict)  # the frames that showed it
    grounds: dict[str, np.ndarray] = field(default_factory=dict)  # its colour, where all around the layer is of one and nothing ever showed what is behind
    look: Look | None = None  # the frame on which it rests
    good: bool = True  # it can be drawn live

    @property
    def text(self) -> bool:
        return self.event["kind"] == "text"

    def pose(self, t: float, curves: dict[float, str] | None = None) -> np.ndarray:
        """Where it is at t, as (x, y, scale, turn) away from its rest. `curves`: others to try, by the start of the move."""
        at = np.array([0.0, 0, 1, 0])
        for n, m in enumerate(self.moves):
            if n and t < m["start"]:
                break
            at = np.add(m["from"], np.subtract(m["to"], m["from"]) * ease((curves or {}).get(m["start"], m["ease"]), share(t, m["start"], m["end"])))
        return at

    def there(self, t: float) -> float:
        """How much of it is to be seen, 0 to 1."""
        if not self.start - 1 < t < self.end - 1:
            return 0.0
        seen = 1.0
        if self.enter and self.enter["style"] != "cut":
            seen *= share(t, self.start, self.start + self.enter["lasts"])
        if self.exit and self.exit["style"] != "cut":
            seen *= 1 - share(t, self.end - self.exit["lasts"], self.end)
        return seen

    def blurred(self, t: float) -> bool:
        """Whether it comes out of a blur at t, or goes into one. Its letters then reach further."""
        sides = (self.enter, t, self.start + (self.enter or {}).get("lasts", 0)), (self.exit, self.end - (self.exit or {}).get("lasts", 0), t)
        return any(how and how["style"] == "blur" and early < late for how, early, late in sides)

    def matrix(self, t: float, view: np.ndarray, pose=None) -> np.ndarray:
        """Takes its place at rest to its place at t. `view` is what the edit's camera does then."""
        dx, dy, scale, turn = self.pose(t) if pose is None else pose
        cx, cy = self.box[0] + self.box[2] / 2, self.box[1] + self.box[3] / 2
        c, s = scale * np.cos(np.radians(turn)), scale * np.sin(np.radians(turn))
        own = np.array([[c, -s, cx + dx - c * cx + s * cy], [s, c, cy + dy - s * cx - c * cy], [0, 0, 1]])
        return view @ own if self.camera else own


def shift(by) -> np.ndarray:
    return np.array([[1, 0, by[0]], [0, 1, by[1]], [0, 0, 1]], float)


def middle(b: list[float]) -> np.ndarray:
    return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])


def overlap(a: list[float], b: list[float]) -> float:
    """Share of the smaller box that lies in the other."""
    w, h = (max(0, min(a[i] + a[i + 2], b[i] + b[i + 2]) - max(a[i], b[i])) for i in (0, 1))
    return w * h / max(1, min(a[2] * a[3], b[2] * b[3]))


def same_place(a: list[float], b: list[float]) -> bool:
    w, h = (max(0, min(a[i] + a[i + 2], b[i] + b[i + 2]) - max(a[i], b[i])) for i in (0, 1))
    return w * h > 0.5 * (a[2] * a[3] + b[2] * b[3] - w * h)


# What is there to draw


class Scene:
    """The measured edit from `start` to `end`, as layers over shots."""

    def __init__(self, pack: Pack, start: float, end: float):
        self.pack, self.start, self.end = pack, start, end
        self.source = pack.timeline["source"]
        self.size = self.source["width"], self.source["height"]
        self.tick = 1000 / self.source["fps"]
        self.events = [e for e in pack.timeline["events"] if e["start"] < end + AROUND and max(e["end"], e["start"] + 1) > start - AROUND]
        self.whole = shots_of(pack.timeline)
        self.shots = [s for s in self.whole if s["start"] < end - 1 and s["end"] > start + 1]
        self.cameras = [e for e in self.events if e["kind"] == "camera" and "part" not in e["data"] and any(s["start"] - 1 <= e["start"] < s["end"] for s in self.shots)]
        self.left: list[dict] = []  # moves that stay in the film
        found = self.texts()
        found += self.things()
        self.layers = [x for x in found if x.start < end - 1 and x.end > start + 1 and worth(x)]
        self.others = [x for x in found if x not in self.layers]  # not in the stretch, but they hide what is behind those that are

    def of(self, *kinds: str, around: bool = False) -> list[dict]:
        """Events of the stretch, or also those a little before and after it."""
        return [e for e in self.events if e["kind"] in kinds and (around or e["start"] < self.end - 1 and max(e["end"], e["start"] + 1) > self.start)]

    def shot_at(self, t: float) -> dict:
        return next((s for s in reversed(self.whole) if s["start"] <= t + 0.5), self.whole[0])

    def view(self, t: float) -> np.ndarray:
        """What the edit's zooms and turns do to the picture at t."""
        shot, m = self.shot_at(t), np.eye(3)
        for e in self.cameras:
            if shot["start"] - 1 <= e["start"] < shot["end"] and (move := camera_move(e)) and "shake" not in move:
                x, y, scale, turn = np.add(move["from"], np.subtract(move["to"], move["from"]) * ease(move["ease"], share(t, move["start"], move["end"])))
                c, s = scale * np.cos(np.radians(turn)), scale * np.sin(np.radians(turn))
                m = m @ shift(np.add(move["at"], (x, y))) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ shift(np.negative(move["at"]))
        return m

    def texts(self) -> list[Layer]:
        found = []
        self.taken = set()  # moves that belong to a text
        for e in self.of("text", around=True):
            d, shot, last = e["data"], self.shot_at(e["start"]), self.shot_at(e["end"] - 1)
            comes, goes = e["start"] > shot["start"] + 100, e["end"] < shot["end"] - 100
            if d.get("role") not in LAID and not (d.get("role") == "ui" and (comes or goes)) or "counts" in d or "scrolls" in d:
                continue
            into, out = ({"style": d.get(side, "cut"), "lasts": d.get(f"{side}_ms", 0)} for side in ("enter", "exit"))
            for t in self.of("transition", around=True):  # it lies above the picture now, so it has to go dark with it
                fades, near = t["data"].get("type"), 5 * self.tick
                if fades == "fade_in" and into["style"] == "cut" and abs(t["start"] - e["start"]) < near:
                    into = {"style": "fade", "lasts": t["end"] - e["start"]}
                if fades == "fade_out" and out["style"] == "cut" and abs(t["end"] - e["end"]) < near:
                    out = {"style": "fade", "lasts": e["end"] - t["start"]}
            layer = Layer(e, e["start"], e["end"], list(d["box"]), 0, enter=into, exit=out)
            for m in self.of("move", "appear", "vanish", "change", around=True):
                own = m["data"].get("what") == f"“{d['text']}”"
                places = [m["data"][k] for k in ("box_from", "box_to", "box") if k in m["data"]]
                near = all(overlap(p, d["box"]) > 0.7 and p[2] < 2 * d["box"][2] and p[3] < 2.5 * d["box"][3] for p in places)
                if m["end"] < shot["start"] + 1 or m["start"] > last["end"] - 1:
                    continue  # of a picture before or after
                if not (own or near) or not e["start"] - 250 < max(m["start"], m["end"] - 1) < e["end"] + 250:
                    continue
                self.taken.add(m["id"])
                if m["kind"] != "move" or "times" in m["data"]:
                    continue
                a, b = m["data"]["box_from"], m["data"]["box_to"]
                leaves = m["end"] > e["end"] - 2 * self.tick
                step = move_of(m, a if leaves else b)
                if leaves:
                    layer.exit, layer.end = None, max(layer.end, m["end"])
                elif m["start"] < e["start"] + into["lasts"]:
                    if into["style"] in ("pop", "slide") and m["start"] > e["start"] + 3 * self.tick:
                        continue  # only the last bit of how it comes
                    layer.enter, layer.start = ({**into, "lasts": min(into["lasts"], 250)} if into["style"] == "fade" else None), min(layer.start, m["start"])
                layer.moves.append(step)
            begun = max([layer.start + into["lasts"], *(m["end"] for m in layer.moves if m["end"] < layer.end - self.tick)])
            done = min([layer.end - out["lasts"], *(m["start"] for m in layer.moves if m["start"] > begun)])
            here = self.shots[0]["start"] + 2 * self.tick, self.shots[-1]["end"] - 2 * self.tick
            if begun < here[1] and done > here[0]:
                begun, done = max(begun, here[0]), min(done, here[1])
            words = [w for w in d.get("words") or [] if w["start"] < self.end]
            if words and max(w["start"] for w in words) < done - 2 * self.tick:  # one that comes when the text leaves was misread
                layer.spoken = words
            layer.rest = (max([begun, *(w["start"] for w in layer.spoken)]) + done) / 2
            found.append(layer)
        return found

    def things(self) -> list[Layer]:
        """Moves, arrivals and changes, chained where one thing does several."""
        open_: list[Layer] = []
        found: list[Layer] = []
        rows = sorted((e for e in self.of("move", "appear", "vanish", "change", around=True) if e["id"] not in self.taken), key=lambda e: (e["start"], e["kind"] == "appear"))
        for e in rows:
            d, shot = e["data"], self.shot_at(e["start"])
            if e.get("conf", 1) < 0.6 or any(k in d for k in ("times", "light", "turns")) or overlap(d.get("box") or d["box_to"], [0, 0, *self.size]) < 0.02:
                continue
            open_ = [x for x in open_ if x.end > e["start"] - 1]
            known = next((x for x in reversed(open_) if same_place(x.now, d.get("box_from") or d["box"])), None)
            if e["kind"] == "move":
                arrives = next((a for a in rows if a["kind"] == "appear" and abs(a["end"] - e["end"]) < 2 * self.tick and same_place(a["data"]["box"], d["box_to"])), None)
                if known and not arrives:
                    turned = known.moves[-1]["to"][3] if known.moves else 0
                    known.moves.append(move_of(e, known.box, turned))
                    known.now = d["box_to"]
                    if overlap(d["box_to"], [0, 0, *self.size]) < 0.05:
                        known.end = e["end"]
                    continue
                outside = overlap(d["box_from"], [0, 0, *self.size]) < 0.3
                layer = Layer(e, e["start"] if arrives or outside else shot["start"], shot["end"], list(d["box_to"]), e["end"] + 2 * self.tick, [move_of(e, d["box_to"])])
                if arrives and arrives["data"]["style"] == "fade":
                    layer.enter = {"style": "fade", "lasts": min(arrives["end"] - arrives["start"], 400)}
                if overlap(d["box_to"], [0, 0, *self.size]) < 0.05:  # it only leaves
                    layer.box, layer.moves, layer.rest, layer.end = list(d["box_from"]), [move_of(e, d["box_from"])], e["start"] - 2 * self.tick, e["end"]
                layer.now = d["box_to"]
            elif e["kind"] == "vanish":
                known = known or next((x for x in reversed(open_) if x.moves and abs(x.moves[-1]["end"] - e["start"]) < 3 * self.tick and overlap(x.now, d["box"]) > 0.7), None)
                if known:
                    known.end = e["start"]
                    if d["style"] == "fade":
                        known.exit = {"style": "fade", "lasts": 200}
                    continue
                layer = Layer(e, shot["start"], e["start"], list(d["box"]), e["start"] - 4 * self.tick, exit={"style": d["style"] if d["style"] == "wipe" else "cut", "lasts": 0})
                layer.now = d["box"]
            else:
                if any(abs(m["end"] - e["end"]) < 2 * self.tick and same_place(m["data"]["box_to"], d["box"]) for m in rows if m["kind"] == "move"):
                    continue  # the move tells how it came
                if known and e["kind"] == "change":
                    known.end = e["start"]
                style = d.get("style", "cut") if d.get("style") != "slide" else "cut"  # without a move nobody knows from where
                layer = Layer(e, e["start"], shot["end"], list(d["box"]), e["end"] + 2 * self.tick, enter={"style": style, "lasts": e["end"] - e["start"], **({"way": d["direction"]} if "direction" in d else {}), **({"ease": hows(d)[0]} if "ease" in d else {})})
                layer.now = d["box"]
            layer.rest = min(layer.rest, layer.end - self.tick)
            open_.append(layer)
            found.append(layer)
        return found


def worth(x: Layer) -> bool:
    """Is there something in it that anybody would change? A single letter is a piece of a word that was not read, and what is gone at once is a spark."""
    return sum(c.isalnum() for c in x.event["data"]["text"]) > 1 if x.text else x.end - x.start >= 300


def move_of(e: dict, rest: list[float], turned: float = 0) -> dict:
    """A move as steps away from the place at rest. `turned`: by earlier moves."""
    d, ends = e["data"], []
    for key in ("box_from", "box_to"):
        b = d[key]
        ends.append([*(middle(b) - middle(rest)), (b[2] * b[3] / max(1, rest[2] * rest[3])) ** 0.5, turned])
    ends[1][3] += d.get("rotate", 0)
    return {"start": e["start"], "end": e["end"], "from": ends[0], "to": ends[1], "ease": hows(d)[0], "curves": hows(d)}


def camera_move(e: dict) -> dict | None:
    """A camera event as a move about a point."""
    d, amount = e["data"], e["data"].get("amount", 0)
    kind, *way = d["move"].split("_")
    base = {"start": e["start"], "end": e["end"], "from": [0, 0, 1, 0], "to": [0, 0, 1, 0], "ease": hows(d)[0], "at": d.get("centre") or [0, 0]}
    if kind == "zoom" and amount:
        # the centre of a zoom is told where it is, so the smaller picture is the whole one
        base["to" if way == ["in"] else "from"] = [0, 0, amount, 0]
    elif kind in ("pan", "tilt"):  # the picture goes against the camera
        base["to"] = [{"left": amount, "right": -amount}.get(way[0], 0), {"up": amount, "down": -amount}.get(way[0], 0), 1, 0]
    elif kind == "rotate":
        base["to"] = [0, 0, 1, amount]
    elif kind == "shake":
        return {"start": e["start"], "end": e["end"], "shake": amount}
    else:
        return None
    return base


