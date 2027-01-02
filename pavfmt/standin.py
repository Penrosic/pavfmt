"""The original without what was laid over it, and what was laid over it as cut-outs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from statistics import median

import av
import cv2
import numpy as np

from .layers import Layer, Scene, hows, shift
from .lettering import Print, choose, gap, ink_of, letter_colour
from .motion import fit_ease
from .scan import SHORT, THUMB, _fit, _View, chain

LARGE = 1920  # pixels, the long side of the film
NEAR = 960  # the long side of the frames that layers are tried on
FEW = 240  # pixels along the long side on which a layer is compared
EXPLAINED = 0.5  # of what a layer changes in the picture must be right when it is drawn again
STILL = 7  # levels a background may differ from itself and still be the same
TICKS = 90  # of the film's clock in one ms


class Screen:
    """Where things are on frames of one size."""

    def __init__(self, scene: Scene, long: int):
        w, h = scene.size
        self.scene = scene
        self.k = min(1, long / max(w, h))  # pixels here for one pixel of the video
        self.width, self.height = (round(side * self.k / 2) * 2 for side in (w, h))

    def path(self, step: np.ndarray, small: tuple[int, int]) -> np.ndarray:
        """A camera step that was measured on the small picture, as a transform of this one."""
        by = self.width / small[0]
        cx, cy = (self.width - 1) / 2, (self.height - 1) / 2
        c, s = np.exp(step[2]) * np.cos(step[3]), np.exp(step[2]) * np.sin(step[3])
        return np.array([[c, -s, cx + step[0] * by - c * cx + s * cy], [s, c, cy + step[1] * by - s * cx - c * cy], [0, 0, 1]])

    def place(self, layer: Layer, t: float, pose=None) -> np.ndarray:
        """Takes the layer's place at rest to its place at t."""
        k = np.diag([self.k, self.k, 1])
        return k @ layer.matrix(t, self.scene.view(t), pose) @ np.linalg.inv(k)

    def box(self, layer: Layer, t: float, pad: float = 0, pose=None) -> tuple[int, int, int, int]:
        """What it covers of the frame at t, as x, y, width and height in whole pixels. `pad` is in pixels of the video."""
        x0, y0, x1, y1 = bounds(self.place(layer, t, pose), [v * self.k for v in layer.box], pad * self.k)
        x0, x1 = (int(np.clip(v, 0, self.width)) for v in (x0, np.ceil(x1)))
        y0, y1 = (int(np.clip(v, 0, self.height)) for v in (y0, np.ceil(y1)))
        return x0, y0, x1 - x0, y1 - y0


    def draw(self, layer: Layer, t: float, box: tuple[int, int, int, int], pose=None) -> np.ndarray:
        """The cut-out as it lies in this box of the frame at t."""
        x, y, w, h = box
        size = np.diag([layer.box[2] * self.k / layer.image.shape[1], layer.box[3] * self.k / layer.image.shape[0], 1])
        put = shift((-x, -y)) @ self.place(layer, t, pose) @ shift((layer.box[0] * self.k, layer.box[1] * self.k)) @ size
        return cv2.warpAffine(layer.image, put[:2].astype(np.float32), (w, h), flags=cv2.INTER_LINEAR)


class Plate:
    """The picture behind a layer, in the place it has on the first frame that was looked at in the shot."""

    def __init__(self, corner: np.ndarray, size: tuple[int, int]):
        w, h = size
        self.corner, self.image, self.known, self.rough = corner, np.zeros((h, w, 3), np.uint8), np.zeros((h, w), bool), []

    def find(self, image: np.ndarray, free: np.ndarray, path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Its part of a frame, and where nothing covers that."""
        across = (path @ shift(self.corner))[:2].astype(np.float32)
        size = self.image.shape[1::-1]
        clear = cv2.warpAffine(free, across, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        return cv2.warpAffine(image, across, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), clear

    def add(self, seen: np.ndarray, clear: np.ndarray) -> bool:
        """Take what is not known yet. Says whether that was anything."""
        if (both := clear & self.known).sum() > 200:
            self.rough.append(float(np.median(gap(seen, self.image)[both])))
        fresh = clear & ~self.known
        self.image[fresh] = seen[fresh]
        self.known |= clear
        return bool(fresh.any())

    def fill(self, colour: np.ndarray) -> None:
        """Where nobody ever saw what is behind, it is of this colour."""
        self.image[~self.known] = colour
        self.known[:] = True

    def done(self) -> bool:
        """Close the gaps. False when too little was ever seen, or when it is never twice the same."""
        if self.known.mean() < 0.3 or self.rough and median(self.rough) > STILL:
            return False
        if not self.known.all():
            self.image = cv2.inpaint(self.image, (~self.known).astype(np.uint8), 3, cv2.INPAINT_TELEA)
        return True

    def at(self, path: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        """What lies in this box of a frame. `path` takes the first frame to that one."""
        x, y, w, h = box
        across = (np.linalg.inv(path @ shift(self.corner)) @ shift((x, y)))[:2].astype(np.float32)
        return cv2.warpAffine(self.image, across, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


class Look:
    """One frame of a shot: when, the picture, and what takes the first one to it."""

    def __init__(self, index: int, ms: float, image: np.ndarray, step: np.ndarray, path: np.ndarray):
        self.index, self.ms, self.image, self.step, self.path = index, ms, image, step, path


class Film:
    """Finds out what each layer looks like and what is behind it, and writes the film without them.

    Everything is tried on small frames first. Large ones are only read where a cut-out or its background comes from.
    """

    def __init__(self, scene: Scene):
        self.scene, self.media = scene, scene.pack.media
        self.near, self.full = Screen(scene, NEAR), Screen(scene, LARGE)
        self.wide = None if (self.full.width, self.full.height) == scene.size else self.full.width  # a frame that keeps its size costs far less to read
        by = min(1, SHORT / min(self.near.width, self.near.height))
        self.small = round(self.near.width * by), round(self.near.height * by)
        self.thumb = tuple(round(side * THUMB / min(self.small) / 2) * 2 for side in self.small)
        self.mixed = [(e["start"], e["end"]) for e in scene.of("transition")] + [(e["start"] - scene.tick, e["end"] + scene.tick) for e in scene.of("flash")]
        self.seen: dict[str, tuple[list[_View], list[Look]]] = {}
        for shot in scene.shots:
            self.try_out(shot)
        self.cut_out()

    def index(self, t: float) -> int:
        return max(0, int(np.searchsorted(self.media.times, t + 0.5, side="right")) - 1)

    def view(self, image: np.ndarray) -> _View:
        return _View(cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), self.small, interpolation=cv2.INTER_AREA), self.thumb)

    def step(self, shot: dict, t: float, view: _View) -> np.ndarray | None:
        """What takes the first looked-at frame of the shot to this one. None when nobody can tell."""
        views, looks = self.seen[shot["id"]]
        near = min(range(len(looks)), key=lambda n: abs(looks[n].ms - t))
        step = self.between(shot, views[near], view)
        return None if step is None else chain([looks[near].step, step])

    def between(self, shot: dict, one: _View, two: _View) -> np.ndarray | None:
        """The camera's step between two frames, where it is known to move. On a plain page a large title would be taken for it."""
        d = shot["data"]
        moves = any(e["start"] < shot["end"] - 1 and e["end"] > shot["start"] + 1 for e in self.scene.cameras)
        if not moves and ("sway" not in d or d.get("made") in ("graphics", "page")):
            return np.zeros(4)
        step, trust = _fit(one, two)
        return step if trust > 0.5 else np.zeros(4) if stays(one.image, two.image) else None

    def lasts(self, layer: Layer, t: float) -> bool:
        """Is anything of it on screen, or might be? What comes little by little has begun before it is seen."""
        early, late = (150 if side and side["style"] in ("fade", "type") else self.scene.tick * 0.6 for side in (layer.enter, layer.exit))
        return layer.start - early < t < layer.end + late

    # Trying layers on small frames

    def try_out(self, shot: dict) -> None:
        scene, tick = self.scene, self.scene.tick
        a, b = shot["start"], shot["end"] - 1  # also outside the stretch: a text may be whole only there
        layers = [x for x in scene.layers if x.start < b and x.end > a]
        if not layers:
            return
        all_ = layers + scene.others
        times = [*np.linspace(a, b, 8), *(x.rest for x in layers)]
        for x in layers:
            into, out = (how["lasts"] if how else 0 for how in (x.enter, x.exit))
            times += [x.start - 170, x.start - 2 * tick, x.end + tick, x.end + 170, *np.linspace(x.start + into, x.end - out, 4)[1:-1]]
            stands = [x.start, *(v for m in x.moves for v in (m["start"], m["end"])), x.end]
            times += [(v + w) / 2 for v, w in zip(stands[::2], stands[1::2]) if w - v > 3 * tick]
            times += [m["start"] + (m["end"] - m["start"]) * p for m in x.moves for p in (0.4, 0.8)]
        views, looks = [], []
        for f in self.media.frames(width=self.near.width, pick={self.index(t) for t in times if a <= t <= b}):
            view = self.view(f.image)
            step = self.between(shot, views[-1], view) if looks else np.zeros(4)
            if step is not None:
                step = chain([looks[-1].step, step]) if looks else step
                views.append(view)
                looks.append(Look(f.index, f.ms, f.image, step, self.near.path(step, self.small)))
        self.seen[shot["id"]] = views, looks
        for x in layers:
            self.back(x, shot, looks, all_)
        drop = [x for x in layers if a <= x.rest <= b and not self.fits(x, shot, looks)]
        while True:  # what stays in the picture may hide another, which then must stay there too
            for x in drop:
                scene.layers.remove(x)
                scene.left.append(x.event)
            layers = [x for x in layers if x not in drop]
            drop = [x for x in layers if x.image is not None and not self.free_to_see(x, shot, looks, layers)]
            if not drop:
                break
        for look in looks:
            look.image = None

    def margin(self, layer: Layer) -> float:
        """How far its outline, shadow or ground may reach over the box, in pixels of the video."""
        return layer.words.get("reach", 0.9 * layer.event["data"]["height"]) if layer.text else 6

    def room(self, screen: Screen, layer: Layer, looks: list[Look]) -> Plate | None:
        """An empty plate that holds every place the layer takes while these frames are shown."""
        times = [x.ms for x in looks if self.lasts(layer, x.ms)] or [looks[0].ms]
        times += [t for m in layer.moves for t in np.linspace(m["start"], m["end"], 16) if looks[0].ms <= t <= looks[-1].ms]  # also where it swings past its end
        ends = []
        for t in times:
            step = min(looks, key=lambda x: abs(x.ms - t)).step
            ends.append(bounds(np.linalg.inv(screen.path(step, self.small)) @ screen.place(layer, t), [v * screen.k for v in layer.box], (self.margin(layer) + 8) * screen.k))
        ends = np.array(ends)
        w, h = screen.width, screen.height
        x0, y0 = np.maximum(np.floor(ends[:, :2].min(0)), (-w // 4, -h // 4)).astype(int)
        x1, y1 = np.minimum(np.ceil(ends[:, 2:].max(0)), (w * 5 // 4, h * 5 // 4)).astype(int)
        return Plate(np.array([x0, y0], float), (x1 - x0, y1 - y0)) if x1 - x0 > 1 and y1 - y0 > 1 else None

    def free(self, screen: Screen, t: float, layers: list[Layer]) -> np.ndarray:
        """255 where no layer covers the frame."""
        mask = np.full((screen.height, screen.width), 255, np.uint8)
        for x in layers:
            if self.lasts(x, t):
                left, top, w, h = screen.box(x, t, self.margin(x))
                mask[top : top + h, left : left + w] = 0
        return mask

    def back(self, layer: Layer, shot: dict, looks: list[Look], layers: list[Layer]) -> None:
        """What is behind a layer: each pixel from the nearest moment at which nothing covered it."""
        if not (plate := self.room(self.near, layer, looks)):
            return
        used = []
        for x in sorted(looks, key=lambda x: max(layer.start - x.ms, x.ms - layer.end, 0) or 1e6):
            if any(a - 1 < x.ms < b + 1 for a, b in self.mixed):
                continue
            if plate.add(*plate.find(x.image, self.free(self.near, x.ms, layers), x.path)):
                used.append(x)
            if plate.known.all() and len(plate.rough) > 2:
                break
        if plate.known.mean() < 0.3 and layer.text and (colour := self.ground(layer, looks)) is not None:
            layer.grounds[shot["id"]] = colour
            plate.fill(colour)
        if plate.done():
            layer.plates[shot["id"]] = plate
            layer.sources[shot["id"]] = used

    def ground(self, layer: Layer, looks: list[Look]) -> np.ndarray | None:
        """What is behind a text that is there all the time, where all around it is of one colour."""
        rest = min(looks, key=lambda x: abs(x.ms - layer.rest), default=None)
        return rest and even(rest.image, self.near.box(layer, rest.ms, 0.3 * layer.event["data"]["height"]))

    def fits(self, layer: Layer, shot: dict, looks: list[Look]) -> bool:
        """Cut it out where it rests. Is the original there again when it is drawn from the numbers?"""
        rest = min(looks, key=lambda x: abs(x.ms - layer.rest), default=None)
        if not rest or abs(rest.ms - layer.rest) > 3 * self.scene.tick:
            return False
        layer.rest, layer.look = rest.ms, rest
        plate = layer.plates.get(shot["id"])
        if not plate:
            return layer.text and self.steady(layer, looks)
        told = list(layer.box)
        if not self.cut(layer, self.near, rest.image, plate.at(rest.path, (0, 0, self.near.width, self.near.height))):
            return False
        if layer.moves:
            self.settle(layer, shot, looks)
        self.arrive(layer, shot)
        if not layer.text:
            self.goes(layer, shot, looks)
            self.fade(layer, shot)
        tries = [(self.explained(layer, shot, looks), False)]
        if self.scene.cameras:
            on_screen = layer.box
            layer.camera, layer.box = True, unseen(layer.box, self.scene.view(rest.ms))
            tries.append((self.explained(layer, shot, looks) - 0.02, True))
            layer.box = on_screen
        score, layer.camera = max(tries)
        layer.seat = unseen(layer.box, self.scene.view(rest.ms)) if layer.camera else layer.box
        layer.box = told
        return score > EXPLAINED

    def cut(self, layer: Layer, screen: Screen, image: np.ndarray, behind: np.ndarray, corner: tuple[int, int] = (0, 0)) -> bool:
        """Its picture with a mask, from how the frame differs from what is behind it. The box becomes that of the cut-out."""
        x, y, w, h = screen.box(layer, layer.rest, self.margin(layer))
        if w < 4 or h < 4:
            return False
        part = np.s_[y - corner[1] : y - corner[1] + h, x - corner[0] : x - corner[0] + w]
        new = gap(image[part], behind[part]).astype(np.float32)
        rim = np.concatenate([new[:3].ravel(), new[-3:].ravel(), new[:, :3].ravel(), new[:, -3:].ravel()])
        low = 2 + 2 * min(2.0, float(np.percentile(rim, 20)))  # around the thing nothing is new, but for noise
        alpha = np.clip((new - low) / min(14, max(3, 0.5 * float(np.percentile(new, 90)))), 0, 1)
        alpha = alpha if layer.text else solid(alpha)
        layer.image = np.dstack([image[part], (alpha * 255).astype(np.uint8)])
        layer.box = [v / screen.k for v in (x, y, w, h)]
        return alpha.mean() > 0.02

    def lay(self, layer: Layer, off: Callable[[list[float]], float], tries: list[list[float]]) -> tuple[float, list[float]]:
        """The pose that is least `off`, from the best of some tries on, and how far it is off then."""
        low, best = min((off(pose), pose) for pose in tries)
        for step in (8, 4, 2, 1, 0.5):
            for _ in range(8):
                near = [[best[0] + i * step, best[1] + j * step, best[2] * (1 + 2 * g * step / max(layer.box[2:])), best[3]] for i, j, g in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
                good, pose = min((off(p), p) for p in near)
                if good >= low:
                    break
                low, best = good, pose
        return low, best

    def settle(self, layer: Layer, shot: dict, looks: list[Look]) -> None:
        """Put the places between moves right: the cut-out is laid on the picture where it stands still."""
        times = [-np.inf, *(v for m in layer.moves for v in (m["start"], m["end"])), np.inf]
        size = None
        for n, (a, b) in enumerate(zip(times[::2], times[1::2])):
            told = list(layer.moves[n]["from"] if n < len(layer.moves) else layer.moves[-1]["to"])
            still = [x for x in looks if a + self.scene.tick < x.ms < b - self.scene.tick and layer.there(x.ms) == 1]
            _, _, w, h = self.near.box(layer, layer.rest, 0, told)
            if still and w * h > 0.8 * layer.box[2] * layer.box[3] * (self.near.k * told[2]) ** 2:
                look = still[len(still) // 2]
                _, best = self.lay(layer, lambda pose: self.apart(layer, shot, look, pose)[0], [told[:2] + [scale] + told[3:] for scale in (told[2], size or 1.0, 1.0)])
                size = best[2]
            else:  # nobody sees it there: what is nearly straight and nearly of one size was meant to be
                long = 0.05 * max(layer.box[2:]) if told[2] < 0.6 else 0.03 * max(abs(told[0]), abs(told[1]))  # a small one grows about its middle
                best, size = [*(v if abs(v) > long else 0.0 for v in told[:2]), told[2] if abs(told[2] - 1) > 0.05 else 1.0, told[3]], None
            if n < len(layer.moves):
                layer.moves[n]["from"] = best
            if n:
                layer.moves[n - 1]["to"] = best
        for m in layer.moves:  # of the curves that fitted as well, the one that is right on these frames
            on_way = [x for x in looks if m["start"] < x.ms < m["end"]]
            if on_way and len(m["curves"]) > 1:
                m["ease"] = min(m["curves"], key=lambda curve: sum(self.apart(layer, shot, x, layer.pose(x.ms, {m["start"]: curve}))[0] for x in on_way))

    def arrive(self, layer: Layer, shot: dict) -> None:
        """What pops or slides in is often told without a move. From where, and on which curve, shows when it is followed from its rest outwards."""
        for side in ("enter", "exit"):
            how_ = getattr(layer, side)
            if not how_ or how_["style"] not in ("pop", "slide"):
                continue
            into = side == "enter"
            edge = layer.start if into else layer.end
            a, b = (edge - self.scene.tick / 2, edge + how_["lasts"] + 3 * self.scene.tick) if into else (edge - how_["lasts"] - 3 * self.scene.tick, edge)
            if any(m["start"] < b and m["end"] > a for m in layer.moves):
                continue
            setattr(layer, side, None)
            bare = next(iter(layer.sources[shot["id"]]), None)
            pose, rows = [0.0, 0.0, 1.0, 0.0], []
            for f in sorted(self.media.frames(max(a, shot["start"]), min(b, shot["end"]), self.near.width), key=lambda f: f.ms, reverse=into) if bare else ():
                step = self.step(shot, f.ms, self.view(f.image))
                if step is None:
                    break
                look = Look(f.index, f.ms, f.image, step, self.near.path(step, self.small))
                w, h = layer.box[2:]
                tries = [[*pose[:2], pose[2] * 1.12**n, 0.0] for n in range(-10, 11)] if how_["style"] == "pop" else [[pose[0] + w * x, pose[1] + h * y, pose[2], 0.0] for n in range(-10, 11) for x, y in ((n / 8, 0), (0, n / 3))]
                off, found = self.lay(layer, self.whole(layer, look, bare), [pose, *tries])
                if off > 0.8:
                    break
                pose = found
                rows.append((f.ms, *pose[:3], (1 - off) ** 2))  # how well it lies there says how far to trust it
            rows = np.array(sorted(rows))
            half = max(layer.box[2:]) / 2
            if len(rows) < 4 or np.ptp(rows[:, 1:4] * (1, 1, half), 0).max() < 0.03 * half:
                setattr(layer, side, how_ if layer.text and len(rows) < 4 else {"style": "cut", "lasts": 0})
                continue
            near = edge - self.scene.tick, edge + 0.1 * self.scene.tick  # it was not there on the frame before, or is not on the last one
            fit = fit_ease(rows[:, 0], rows[:, 1:4] * (1, 1, half), *((edge, edge + how_["lasts"]) if into else (edge - how_["lasts"], edge)), **{"begins" if into else "ends": near}, weight=rows[:, 4])
            ends = [[*fit[k][:2].tolist(), max(0.0, float(fit[k][2]) / half), 0.0] for k in ("from", "to")]
            ends[1 if into else 0] = [0.0, 0.0, 1.0, 0.0]
            away = ends[0 if into else 1]
            if max(abs(away[0]), abs(away[1])) < 0.1 * half:  # it grows about its middle
                away[:2] = [0.0, 0.0]
            layer.moves.append({"start": fit["start"], "end": fit["end"], "from": ends[0], "to": ends[1], "ease": hows({"ease": fit["ease"], "curve": fit["alike"], "overshoot": 100 * fit["overshoot"]})[0]})
            layer.moves.sort(key=lambda m: m["start"])

    def fade(self, layer: Layer, shot: dict) -> None:
        """How long a thing takes to come or go is told for all it does at once. How dense it is on each frame tells its fade alone."""
        for side in ("enter", "exit"):
            told = getattr(layer, side)
            if not told or told["style"] != "fade":
                continue
            into = side == "enter"
            a, b = (layer.start - 60, layer.start + told["lasts"] + 60) if into else (layer.end - told["lasts"] - 60, layer.end + 60)
            setattr(layer, side, None)
            rows = []
            for f in self.media.frames(max(a, shot["start"]), min(b, shot["end"]), self.near.width):
                step = self.step(shot, f.ms, self.view(f.image))
                if step is not None:
                    rows.append((f.ms, self.dense(layer, shot, Look(f.index, f.ms, f.image, step, self.near.path(step, self.small)))))
            part = [(t, v) for t, v in rows if 0.1 < v < 0.9]
            setattr(layer, side, told)
            if len(part) > 1:
                slope, zero = np.polyfit(*zip(*part), 1)
                if slope * (1 if into else -1) > 0:
                    began, over = sorted((-zero / slope, (1 - zero) / slope))
                    told["lasts"] = over - began
                    layer.start, layer.end = (max(began, shot["start"]), layer.end) if into else (layer.start, min(over, shot["end"]))

    def dense(self, layer: Layer, shot: dict, look: Look) -> float:
        """How much of the layer is mixed into a frame, 0 to 1."""
        x, y, w, h = self.near.box(layer, look.ms, 2)
        if w < 4 or h < 4:
            return 0.0
        behind = layer.plates[shot["id"]].at(look.path, (x, y, w, h)).astype(np.float32)
        full = self.near.draw(layer, look.ms, (x, y, w, h))
        over = full[..., 3] > 128
        new = (full[..., :3].astype(np.float32) - behind)[over]
        return float(((look.image[y : y + h, x : x + w] - behind)[over] * new).sum() / max(1.0, float((new * new).sum())))

    def goes(self, layer: Layer, shot: dict, looks: list[Look]) -> None:
        """Nobody told of its end, but from some moment on the picture is as it was before it came: there it ended."""
        later = [x for x in looks if x.ms > layer.rest]
        gone = [after > before for after, before, _ in (self.apart(layer, shot, x) for x in later)]
        n = next((n for n, two in enumerate(pairwise(gone)) if all(two)), None)
        if n is None:
            return
        low, high = later[n - 1].index if n else layer.look.index, later[n].index
        while high - low > 1:
            half = (low + high) // 2
            f = next(self.media.frames(width=self.near.width, pick={half}), None)
            step = f and self.step(shot, f.ms, self.view(f.image))
            if step is None:
                break
            after, before, _ = self.apart(layer, shot, Look(half, f.ms, f.image, step, self.near.path(step, self.small)))
            low, high = (low, half) if after > before else (half, high)
        layer.end = float(self.media.times[high])

    def whole(self, layer: Layer, look: Look, bare: Look) -> Callable[[list[float]], float]:
        """What share of the difference between two frames is left when the layer is drawn over the one without it, by its pose."""
        screen = self.near
        by = min(1, FEW / max(screen.width, screen.height))
        size = tuple(max(2, round(side * by)) for side in (screen.width, screen.height))
        less = shift([(by - 1) / 2] * 2) @ np.diag([by, by, 1])  # pixels are counted from their middles
        small = lambda image: cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        draw = lambda image, m: cv2.warpAffine(image, m[:2].astype(np.float32), size, flags=cv2.INTER_LINEAR, borderMode=mode)
        mode = cv2.BORDER_REPLICATE
        real, behind = small(look.image), draw(small(bare.image), less @ look.path @ np.linalg.inv(less @ bare.path))
        mode = cv2.BORDER_CONSTANT
        cut = cv2.resize(layer.image, None, fx=min(1, 2 * by), fy=min(1, 2 * by), interpolation=cv2.INTER_AREA)
        x, y, w, h = (v * screen.k for v in layer.box)
        w, h = w / cut.shape[1], h / cut.shape[0]
        seat = shift((x + (w - 1) / 2, y + (h - 1) / 2)) @ np.diag([w, h, 1])
        before = max(1.0, float(gap(real, behind).mean()))

        def off(pose: list[float]) -> float:
            drawn = draw(cut, less @ screen.place(layer, look.ms, pose) @ seat)
            dense = drawn[..., 3].astype(np.float32) / 255
            return float(gap(real, cv2.blendLinear(drawn[..., :3].copy(), behind, dense, 1 - dense)).mean()) / before

        return off

    def apart(self, layer: Layer, shot: dict, look: Look, pose=None, over: list[Layer] | None = None) -> tuple[float, float, float]:
        """How far a frame is from the layer drawn over what is behind it, and from that alone, in levels, and the share of pixels that are wrong then.
        Those that lie under other layers, `over`, do not count."""
        screen = self.near
        x, y, w, h = screen.box(layer, look.ms, 2, pose)
        if w < 4 or h < 4:
            return 255.0, 0.0, 1.0
        less = np.diag([min(1, FEW / max(w, h))] * 2 + [1.0])  # a large thing shows as well on fewer pixels
        w, h = (max(2, round(side * less[0, 0])) for side in (w, h))
        here = less @ shift((-x, -y))
        size = np.diag([layer.box[2] * screen.k / layer.image.shape[1], layer.box[3] * screen.k / layer.image.shape[0], 1])
        put = here @ screen.place(layer, look.ms, pose) @ shift((layer.box[0] * screen.k, layer.box[1] * screen.k)) @ size
        drawn = cv2.warpAffine(layer.image, put[:2].astype(np.float32), (w, h), flags=cv2.INTER_LINEAR)
        plate = layer.plates[shot["id"]]
        behind = cv2.warpAffine(plate.image, (here @ look.path @ shift(plate.corner))[:2].astype(np.float32), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        real = cv2.warpAffine(look.image, here[:2].astype(np.float32), (w, h), flags=cv2.INTER_LINEAR)
        dense = np.float32(drawn[..., 3] * (layer.there(look.ms) / 255))
        before, after = gap(real, behind), gap(real, cv2.blendLinear(drawn[..., :3].copy(), behind, dense, 1 - dense))
        there = (before > 6) | (dense > 0.2)
        if over:
            there &= cv2.warpAffine(self.free(screen, look.ms, over), here[:2].astype(np.float32), (w, h), flags=cv2.INTER_NEAREST) > 0
        if not there.any():
            return 0.0, 0.0, 0.0
        return float(after[there].mean()), float(before[there].mean()), float((after[there] > np.maximum(25, 0.5 * before[there])).mean())

    def explained(self, layer: Layer, shot: dict, looks: list[Look]) -> float:
        """Share of what it changes in the picture that is right when it is drawn, in the middle of all moments looked at."""
        found = []
        for x in looks:
            moving = any(m["start"] < x.ms < m["end"] for m in layer.moves)
            if layer.there(x.ms) < (1 if layer.text else 0.05) or layer.text and layer.spoken and x.ms < layer.rest - 1 and not moving:
                continue
            after, before, _ = self.apart(layer, shot, x)
            found.append(1 - after / max(3, before))
        return median(found) if found else 0.0

    def free_to_see(self, layer: Layer, shot: dict, looks: list[Look], layers: list[Layer]) -> bool:
        """Does nothing that stays in the picture ever lie over it? Live layers are drawn above all of that."""
        if shot["id"] not in layer.plates:
            return False  # all the time something lies over it there, or it hides its own ground
        box, layer.box = layer.box, layer.seat
        over = [x for x in layers if x is not layer]
        wrong = [self.apart(layer, shot, x, over=over)[2] for x in looks if layer.there(x.ms) == 1 and layer.rest <= x.ms < self.scene.end and not any(m["start"] < x.ms < m["end"] for m in layer.moves)]
        layer.box = box
        return max(wrong, default=0) < min(wrong, default=0) + 0.12

    def steady(self, layer: Layer, looks: list[Look]) -> bool:
        """Do its letters stand in the same place on other frames too? Asked where what is behind it is never to be seen."""
        x, y, w, h = self.near.box(layer, layer.rest)
        if w < 4 or h < 4:
            return False
        cut = lambda look: look.image[y : y + h, x : x + w]
        rgb = letter_colour(cut(layer.look), layer.event["data"].get("colour"))
        inks = [ink_of(cut(look), rgb) > 0.5 for look in looks if layer.there(look.ms) == 1 and (look.ms >= layer.rest or not layer.spoken)]
        mine = ink_of(cut(layer.look), rgb) > 0.5
        return median((ink & mine).sum() / max(1, (ink | mine).sum()) for ink in [*inks, mine]) > 0.5

    # Taking them from large frames

    def cut_out(self) -> None:
        """The same in full size: what is behind each layer that is left, then its cut-out, or the font it is set in."""
        scene, screen = self.scene, self.full
        scene.layers = [x for x in scene.layers if x.look]
        wanted: dict[int, list[tuple[Layer, str, Look]]] = defaultdict(list)
        for x in scene.layers:
            x.plates = {shot: plate for shot in x.sources if (plate := self.room(screen, x, self.seen[shot][1]))}
            for shot in x.plates:
                for look in x.sources[shot]:
                    wanted[look.index].append((x, shot, look))
        parts = {}  # only the parts that are needed: whole frames would fill the memory
        for f in self.media.frames(width=self.wide, pick={*wanted, *(x.look.index for x in scene.layers)}):
            for x, shot, look in wanted[f.index]:
                parts[id(x), shot, f.index] = x.plates[shot].find(f.image, self.free(screen, look.ms, scene.layers + scene.others), screen.path(look.step, self.small))
            for x in scene.layers:
                if x.look.index == f.index:
                    left, top, w, h = screen.box(x, x.rest, 2.5 * self.margin(x))
                    parts[id(x)] = (left, top), f.image[top : top + h, left : left + w].copy()
        prints = []
        for x in scene.layers:
            for shot in list(x.plates):
                for look in x.sources[shot]:  # the nearest first
                    if found := parts.pop((id(x), shot, look.index), None):
                        x.plates[shot].add(*found)
                if shot in x.grounds:
                    x.plates[shot].fill(x.grounds[shot])
                if not x.plates[shot].done():
                    del x.plates[shot]
            plate, x.good = x.plates.get(scene.shot_at(x.rest)["id"]), False
            if id(x) in parts:
                (left, top), image = parts.pop(id(x))
                behind = plate and plate.at(screen.path(x.look.step, self.small), (left, top, image.shape[1], image.shape[0]))
                if x.text:
                    prints.append(Print(x, image, behind, (left, top), screen.k))
                else:
                    x.good = plate is not None and self.cut(x, screen, image, behind, (left, top))
        choose([p for p in prints if p.words])
        for p in prints:
            p.layer.good = bool(p.words) and p.write(scene.size[0])
        for x in list(scene.layers):
            if not x.good:
                scene.layers.remove(x)
                scene.left.append(x.event)
        for x in scene.layers:
            if not x.text:
                self.without_texts(x)
        for x in scene.layers:
            if x.camera:
                x.box = unseen(x.box, scene.view(x.rest))

    def without_texts(self, thing: Layer) -> None:
        """Texts that are drawn live must not be on the cut-out of a card as well."""
        left, top = (round(v * self.full.k) for v in thing.box[:2])
        ink = np.zeros(thing.image.shape[:2], np.uint8)
        for x in self.scene.layers:
            if x.text and self.lasts(x, thing.rest):
                put = shift((-left, -top)) @ self.full.place(x, thing.rest) @ shift(x.corner)
                mask = cv2.warpAffine(x.marks.astype(np.uint8) * 255, put[:2].astype(np.float32), ink.shape[::-1])
                ink |= cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=max(2, round(x.words["bold"] * self.full.k)))
        if ink.any():
            thing.image[..., :3] = cv2.inpaint(thing.image[..., :3].copy(), (ink > 60).astype(np.uint8), 4, cv2.INPAINT_TELEA)

    # Writing

    def clean(self, image: np.ndarray, t: float) -> np.ndarray:
        """The frame without the layers."""
        shot, screen = self.scene.shot_at(t), self.full
        layers = [x for x in self.scene.layers if self.lasts(x, t) and x.start < shot["end"] - 1 and x.end > shot["start"] + 1]
        if not layers:
            return image
        step = self.step(shot, t, self.view(image)) if shot["id"] in self.seen else None
        out, letters, spots = image.copy(), np.zeros(image.shape[:2], np.uint8), []
        for layer in layers:
            x, y, w, h = screen.box(layer, t, self.margin(layer) + 3)
            if w < 2 or h < 2:
                continue
            plate, now = layer.plates.get(shot["id"]), out[y : y + h, x : x + w]
            behind = ink = None
            if layer.text:
                put = shift((-x, -y)) @ screen.place(layer, t) @ shift(layer.corner)
                ink = cv2.warpAffine(layer.marks.astype(np.uint8) * 255, put[:2].astype(np.float32), (w, h)) > 60
                soft = 0.5 * layer.event["data"]["height"] if layer.blurred(t) else 0
                ink = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, round((layer.words["bold"] + soft) * screen.k)))
            if plate and step is not None:
                behind = plate.at(screen.path(step, self.small), (x, y, w, h))
                edge = np.ones((h, w), bool)
                edge[3:-3, 3:-3] = False
                off = gap(now, behind)
                shade = np.abs(np.median(now[edge].astype(np.int16) - behind[edge], 0)).max()  # a card may have come under it meanwhile
                stirs = ink is not None and "ground" not in layer.words and (off[ink == 0] > 3 * STILL).mean() > 0.02  # or something moves between its letters: then that moment shows something else
                if shade < 2.5 and np.median(off[edge]) <= STILL and not stirs:
                    now[:] = behind
                    continue
            if ink is None:
                if behind is not None:
                    covered = cv2.dilate(screen.draw(layer, t, (x, y, w, h))[..., 3], np.ones((5, 5), np.uint8)) > 0
                    now[covered] = behind[covered]
            else:
                letters[y : y + h, x : x + w] |= ink
                spots.append(np.s_[y : y + h, x : x + w])
        for spot in spots:  # all of them at once: else the colour of a line close by runs into the gap
            out[spot] = cv2.inpaint(out[spot], letters[spot], 4, cv2.INPAINT_TELEA)
        return out

    def write(self, path: Path) -> None:
        scene, media = self.scene, self.media
        frames = ((f.ms - scene.start, self.clean(f.image, f.ms)) for f in media.frames(scene.start, scene.end, self.wide))
        sound = media.audio(48000, 2, scene.start, scene.end) if media.has_audio else None
        encode(path, (self.full.width, self.full.height), media.fps, frames, sound, "19")


def encode(path: Path, size: tuple[int, int], fps: float, frames: Iterable[tuple[float, np.ndarray]], sound: np.ndarray | None, loss: str = "16") -> None:
    """An mp4 of frames with their times in ms, and of sound at 48 kHz. `loss`: lower is better and larger."""
    clock, (w, h) = Fraction(1, 1000 * TICKS), size
    with av.open(str(path), "w", format="mp4", options={"movflags": "faststart"}) as box:
        video = box.add_stream("libx264", rate=max(1, round(fps)), width=w // 2 * 2, height=h // 2 * 2, pix_fmt="yuv420p")
        video.codec_context.options = {"crf": loss, "preset": "veryfast", "g": "24", "x264-params": "colorprim=bt709:transfer=bt709:colormatrix=bt709"}
        video.codec_context.time_base = clock
        track = box.add_stream("aac", rate=48000, layout="stereo", bit_rate=160_000) if sound is not None else None
        for ms, image in frames:
            frame = av.VideoFrame.from_ndarray(image, "rgb24").reformat(w // 2 * 2, h // 2 * 2, "yuv420p", dst_colorspace="ITU709", threads=1)
            frame.pts, frame.time_base = round(ms * TICKS), clock
            box.mux(video.encode(frame))
        box.mux(video.encode())
        if track:
            for n in range(0, len(sound), 1024):
                part = av.AudioFrame.from_ndarray(np.ascontiguousarray(np.clip(sound[n : n + 1024], -1, 1).T), "fltp", "stereo")
                part.sample_rate, part.pts = 48000, n
                box.mux(track.encode(part))
            box.mux(track.encode())


def stays(one: np.ndarray, two: np.ndarray) -> bool:
    """Does most of what is to be seen in one picture stand in the same place in the other? Then the camera stood still, though much came or went."""
    ink = cv2.morphologyEx(one, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 20
    same = cv2.absdiff(one, two) < 10
    return float((same[ink] if ink.sum() > 50 else same).mean()) > 0.5  # where hardly anything is to be seen, all of it counts


def even(image: np.ndarray, box: tuple[int, int, int, int], rim: int = 6) -> np.ndarray | None:
    """The one colour all around a box, if there is one."""
    x, y, w, h = box
    part = image[max(0, y - rim) : y + h + rim, max(0, x - rim) : x + w + rim]
    edge = np.ones(part.shape[:2], bool)
    edge[min(y, rim) : min(y, rim) + h, min(x, rim) : min(x, rim) + w] = False
    if edge.sum() < 100:
        return None
    colour = np.median(part[edge], 0)
    return colour if np.percentile(np.abs(part[edge] - colour).max(1), 95) <= STILL else None


def bounds(m: np.ndarray, box: list[float], pad: float = 0) -> np.ndarray:
    """Left, top, right and bottom of a box after a transform."""
    x, y, w, h = box
    corners = m @ np.array([[x, x + w, x, x + w], [y, y, y + h, y + h], [1, 1, 1, 1]], float)
    return np.array([*(corners[:2].min(1) - pad), *(corners[:2].max(1) + pad)])


def unseen(box: list[float], view: np.ndarray) -> list[float]:
    """The box as it was before the camera of the edit."""
    left, top, right, bottom = bounds(np.linalg.inv(view), box)
    return [left, top, right - left, bottom - top]


def solid(alpha: np.ndarray) -> np.ndarray:
    """A cut-out without specks and without holes where the thing has the colour of what is behind it."""
    block = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx((alpha > 0.3).astype(np.uint8), cv2.MORPH_OPEN, block)
    outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = cv2.drawContours(np.zeros_like(mask), [c for c in outlines if cv2.contourArea(c) > 0.02 * mask.size], -1, 1, cv2.FILLED)
    return np.where(cv2.erode(filled, block) > 0, 1, alpha * cv2.dilate(filled, block))
