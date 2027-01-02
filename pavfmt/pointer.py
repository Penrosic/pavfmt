"""The mouse pointer of a screen recording: where it goes, where it rests and what it clicks."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import islice, pairwise
from typing import TYPE_CHECKING, NamedTuple

import cv2
import numpy as np

from .brief import UNSURE
from .core import Event
from .media import early

if TYPE_CHECKING:
    from .core import Job
    from .media import Media
    from .scan import Scan

STILL = 4  # px, by which a pointer at rest may seem to move
LATER = 10_000  # ms in which it may still come, when nothing else is clicked
ANSWER = 1500  # ms within which what changes is the answer to a click
SETTLED = 250  # ms after it came to rest in which a button may still light up because the pointer is over it
REST = 200  # ms it has to stay at a place to rest there
LARGE = 1080  # short side at which the pointer is read
STEP = 70  # ms between two looks: a hand that moves takes a pointer clear of its old place
CALM = 6  # mean change of the picture between two looks, in grey levels, that a page with a person beside it stays under
TALL = 34  # px in the small picture, the largest pointer
ARROW = np.array([(0, 0), (0, 16.4), (3.8, 12.9), (6.2, 18.6), (8.9, 17.5), (6.5, 11.9), (11.6, 11.9)]) / 18.6
HAND = np.array(
    [(27, 4), (30, 0), (36, 0), (40, 5), (40, 28), (47, 24), (52, 29), (60, 26), (64, 31), (70, 29), (76, 35), (76, 72), (70, 88), (58, 98)]
    + [(38, 99), (26, 92), (2, 60), (2, 52), (10, 50), (20, 56), (27, 63)]
) / 99  # fmt: skip
BAR = np.array([(0, 0), (0.42, 0), (0.42, 0.12), (0.28, 0.12), (0.28, 0.88), (0.42, 0.88), (0.42, 1), (0, 1), (0, 0.88), (0.14, 0.88), (0.14, 0.12), (0, 0.12)])
SHAPES = {"arrow": ARROW, "hand": HAND, "bar": BAR}  # bar: over a text or a field
LIKE = {"arrow": 0.45, "hand": 0.38, "bar": 0.38}  # how well a drawn shape must fit what was seen. The other two only count beside an arrow
TIP = {"arrow": (0.0, 0.0), "hand": (0.33, 0.0), "bar": (0.21, 0.5)}  # the point that clicks, in heights
WRITING = 4  # small texts a screen has at least: recordings of one had 7 and more, a drawn film without a mouse up to one
CLEAR = 0.8  # how well a look may fit the page where it is not, and still be no piece of a letter: arrows of recordings 0.60 to 0.72, what fits letters 0.84 and more
NOISE = 6  # grey levels: what changes less, from one coding of a still page to the next, makes no pointer where none was
TILE = 160  # px: a lost pointer is looked for in tiles of the picture
TRIED = 4  # ways in which a group of looks is told from the rest


class Sprite(NamedTuple):
    """How a pointer looks: its pixels, which of them count, and the point in it that clicks."""

    shape: str
    look: np.ndarray
    mask: np.ndarray
    tip: tuple[float, float]
    least: float = 0.65  # a fit from which it is the pointer and nothing else on the page


class Fit(NamedTuple):
    fit: float
    x: float
    y: float
    shape: str
    size: float


class Place(NamedTuple):
    ms: float
    x: float
    y: float
    shape: str  # empty while nothing known is seen there
    size: float = 1.0  # as the page is enlarged


class Cut(NamedTuple):
    """Something that came to a place, with what is around it."""

    part: np.ndarray
    stays: bool  # and not only on its way, where an edit may blur it
    x: int  # in `part`
    y: int
    sprite: Sprite


def draw(shape: str, height: float, dark: bool, slim: float = 1) -> Sprite:
    """A pointer with a rim of the other tone."""
    return _drawn(shape, round(height * 2) / 2, dark, slim)


@lru_cache(2000)
def _drawn(shape: str, height: float, dark: bool, slim: float) -> Sprite:
    """Drawn large and made small."""
    fine, room = 6, 2
    outline = SHAPES[shape] * (slim, 1)
    size = [int(np.ceil(v * height)) + 2 * room for v in outline.max(0)]
    points = [((outline * height + room) * fine).round().astype(np.int32)]
    body, rim = (np.zeros((size[1] * fine, size[0] * fine), np.uint8) for _ in range(2))
    cv2.fillPoly(body, points, 1)
    cv2.polylines(rim, points, True, 1, max(1, round(height * fine / 15)))
    tone = np.where(rim > 0, 255.0 * dark, 255.0 * (1 - dark)) * (body | rim)
    share, tone = (cv2.resize(x.astype(np.float32), size, interpolation=cv2.INTER_AREA) for x in (body | rim, tone))
    tip = tuple(v * height + room for v in TIP[shape])
    return Sprite(shape, tone / np.maximum(share, 1e-3), (share > 0.6).astype(np.float32), tip)


def around(here: Place, reach: float) -> tuple[float, float, float, float]:
    return here.x - reach, here.y - reach, here.x + reach, here.y + reach


def covers(box: tuple, here: Place, ratio: float) -> bool:
    """Whether a box in the small picture holds the place."""
    x, y, w, h = box
    return x - 2 < here.x / ratio < x + w + 2 and y - 2 < here.y / ratio < y + h + 2


def sized(sprite: Sprite, by: float) -> Sprite:
    if by == 1:
        return sprite
    look, mask = (cv2.resize(x, None, fx=by, fy=by, interpolation=cv2.INTER_LINEAR) for x in (sprite.look, sprite.mask))
    return sprite._replace(look=look, mask=(mask > 0.5).astype(np.float32), tip=(sprite.tip[0] * by, sprite.tip[1] * by))


def match(image: np.ndarray, sprite: Sprite, box: tuple[float, float, float, float]) -> tuple[float, float, float]:
    """How well the sprite fits where it fits best with its tip inside `box` (x0, y0, x1, y1), 0..1, and where its tip is then."""
    (tall, wide), (tx, ty) = sprite.look.shape, sprite.tip
    x0, y0 = max(0, int(box[0] - tx)), max(0, int(box[1] - ty))
    part = image[y0 : int(box[3] - ty) + tall + 1, x0 : int(box[2] - tx) + wide + 1]
    if part.shape[0] < tall or part.shape[1] < wide:
        return 0.0, 0.0, 0.0
    if (part.shape[0] - tall) * (part.shape[1] - wide) < 1500:  # many times faster than OpenCV, which prepares for large pictures
        on = sprite.mask > 0
        under = np.lib.stride_tricks.sliding_window_view(part, (tall, wide))[:, :, on].astype(np.float32)
        under -= under.mean(2, keepdims=True)
        look = sprite.look[on] - sprite.look[on].mean()
        fit = under @ look / np.sqrt((under * under).sum(2) * (look @ look) + 1)
    else:
        fit = cv2.matchTemplate(part.astype(np.float32), sprite.look, cv2.TM_CCOEFF_NORMED, mask=sprite.mask)
        fit[~(np.abs(fit) <= 1.001)] = 0  # plain ground
    _, best, _, (x, y) = cv2.minMaxLoc(fit)
    return float(best), x0 + x + tx, y0 + y + ty


def changed(one: np.ndarray, two: np.ndarray, lively: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Small things that are not where they were, as boxes in the small picture. None when much changes at once."""
    on = ((cv2.absdiff(one, two) > 12) & ~lively).astype(np.uint8)
    if not on.any() or on.mean() > 0.03:
        return []
    count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(on, np.ones((3, 3), np.uint8)))
    boxes = [tuple(map(int, row[:4])) for row in stats[1:]]
    return boxes if count <= 9 and max(max(b[2:]) for b in boxes) <= TALL else []


def fresh(image: np.ndarray, before: np.ndarray, reach: int) -> list[tuple[int, int, int, int]]:
    """The tiles of the picture in which the tip of a pointer no larger than `reach` can be that was not in the picture `before`: near them something has changed."""
    near = cv2.dilate((cv2.absdiff(image, before) > NOISE).astype(np.uint8), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8))
    down, across = (np.linspace(0, side, max(1, side // TILE) + 1).astype(int).tolist() for side in image.shape)
    return [(x0, y0, x1, y1) for y0, y1 in pairwise(down) for x0, x1 in pairwise(across) if near[y0:y1, x0:x1].any()]


def near(a: tuple, b: tuple) -> bool:
    return abs(a[0] - b[0]) < 2 and abs(a[1] - b[1]) < 2


def alike(a: tuple, b: tuple) -> bool:
    return abs(a[2] - b[2]) < 4 and abs(a[3] - b[3]) < 4


def hops(seen: dict[int, list], lag: int) -> list[tuple[int, tuple]]:
    """(frame, box) of every thing that goes from place to place and keeps its size: where it came to at one look it is gone from at the next."""
    found = []
    for i, now in seen.items():
        for box in seen.get(i - lag, ()):
            if any(near(box, old) and alike(box, old) for old in now) and all(any(alike(box, other) and not near(box, other) for other in boxes) for boxes in (now, seen[i - lag])):
                found.append((i - lag, box))
    return found


class Hunt:
    """Finds the pointer in a video and follows it."""

    def __init__(self, media: Media, scan: Scan):
        self.media, self.scan = media, scan
        self.width = round(media.width * min(1, LARGE / min(media.width, media.height)))
        self.lag = max(1, round(STEP / media.frame_ms))
        self.looks = range(self.lag, len(scan.ms), self.lag)
        self.small, self.first = scan.window(0, scan.ms[min(len(scan.ms), 600) - 1] + 1)[2], 0
        self.ratio = self.width / self.small.shape[2]
        self.seen: dict[int, list] = {}  # what changed since the look before, for every look at which something did
        self.busy: set[int] = set()  # looks at which too much changed to tell things apart
        self._watch()

    def _watch(self) -> None:
        calm = [self.scan.diff[i - self.lag + 1 : i + 1].sum() < CALM for i in self.looks]
        if np.mean(calm or [False]) < 0.1:
            return  # no screen but something filmed
        pairs = [i for i in self.looks if self.scan.change[i - self.lag + 1 : i + 1].max() >= 0.5]
        sample = pairs[:: max(1, len(pairs) // 150)]
        often = sum(((cv2.absdiff(*self._two(i)) > 12).astype(np.float32) for i in sample), np.zeros((1, 1), np.float32)) / max(1, len(self.looks) * len(sample) / max(1, len(pairs)))
        self.lively = lively = cv2.dilate((often > 0.3).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0  # somebody who talks beside the page
        for i in pairs:
            one, two = self._two(i)
            if boxes := changed(one, two, lively):
                self.seen[i] = boxes
            elif ((cv2.absdiff(one, two) > 12) & ~lively).any():
                self.busy.add(i)

    def _small(self, i: int) -> np.ndarray:
        """A frame as the scan saw it. Longer videos are read again, a stretch at a time."""
        if not self.first <= i < self.first + len(self.small):
            self.first = max(0, i - self.lag)
            self.small = self.scan.window(self.scan.ms[self.first], self.scan.ms[min(len(self.scan.ms), self.first + 600) - 1] + 1)[2]
        return self.small[i - self.first]

    def _two(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return self._small(i - self.lag), self._small(i)

    def frames(self, picks: set[int]):
        return early(self.media.frames(pick=picks, fmt="gray", width=self.width))

    def sprites(self) -> list[Sprite]:
        """What the pointer looks like, learned from where it was on its way: first as an arrow, then its other shapes. Nothing when what moves has no such shape."""
        found = hops(self.seen, self.lag)
        if len(found) < 3:
            return []
        quiet = [i for i in self.seen if not {i + self.lag, i + 2 * self.lag} & (self.seen.keys() | self.busy) and i + self.lag < len(self.scan.ms)]
        stops = [(i + self.lag, i - self.lag, box) for i in quiet for box in self.seen[i] if any(alike(box, b) for _, b in found)]
        ways = [(i, i - self.lag, box) for i, box in found]
        looks = [(stays, *look) for stays, some in ((True, stops), (False, ways)) for look in some[:: max(1, len(some) // 30)]]
        cuts, pages = self._cuts(looks)
        known, tall = [], float(np.median([box[3] - 1.5 for _, box in found])) * self.ratio
        drawn = [draw(shape, tall * size, dark) for shape in TIP for dark in (False, True) for size in np.geomspace(0.75, 1.25, 7) if tall * size >= 8]
        while len(cuts) >= 3 and len(known) < 4:
            few = cuts[:: -(-len(cuts) // 10)]
            tried = [(c.sprite, 0.85) for c in few] + [(s, 0.66) for s in drawn]
            tried.sort(key=lambda t: len(self._same(*t, few)), reverse=True)
            groups = list(islice(filter(None, (self._group(*t, cuts) for t in tried)), TRIED))  # what looks like no pointer is passed over
            if not known:  # a clear arrow goes before the rest: a bar fits its edge too, and would take its looks away
                groups = [g for g in groups if g[0].shape == "arrow" and chance(g[0], pages) < CLEAR] or groups
            sprite, group = max(groups, key=lambda g: sum(1 + 3 * c.stays for c, _, _ in g[1]), default=(None, ()))
            if len(group) < 3:
                break
            if not known or known[0].shape != sprite.shape or self._same(known[0], 0.6, [c for c, _, _ in group]):
                known.append(sprite._replace(least=chance(sprite, pages) + 0.03))
            taken = {id(c) for c, _, _ in group}
            cuts = [c for c in cuts if id(c) not in taken]
        return known if any(s.shape == "arrow" for s in known) else []

    def _group(self, sprite: Sprite, least: float, cuts: list[Cut]) -> tuple[Sprite, list] | None:
        """A pointer as this video shows it, and where it was seen on its way."""
        group, dx, dy = self._same(sprite, least, cuts), 0.0, 0.0
        if len(group) > 2 and not sprite.shape:
            if not (found := name(learn(sprite, self._hits(group)))):
                return None
            sprite, dx, dy = found
        group = [(c, x + dx, y + dy) for c, x, y in group]
        for _ in range(2):  # those at which it half hides, or stands between two pixels, are known once its look is
            if len(group) < 3:
                return None
            sprite = learn(sprite, self._hits(group))
            group = self._same(sprite, 0.7, cuts)
        return sprite, group

    @staticmethod
    def _hits(group: list[tuple[Cut, float, float]]) -> list[tuple[np.ndarray, float, float]]:
        stay = [g for g in group if g[0].stays]
        return [(c.part, x, y) for c, x, y in (stay if len(stay) > 2 else group)]

    def follow(self, sprites: list[Sprite]) -> list[Place]:
        """Where the pointer is at every look at which something changed."""
        arrows, tall = [s for s in sprites if s.shape == "arrow"], next(s.mask.any(1).sum() for s in sprites if s.shape == "arrow")
        others = [s for s in sprites if s.shape != "arrow"] + [draw("hand", tall * size, False) for size in (1, 1.1, 1.2, 1.3)]
        places, here, seen, lost, searched = [], None, 0, -1e9, None  # each part of the picture as it was when no pointer was found in it
        for f in self.frames({0} | self.seen.keys() | self.busy):
            boxes = self.seen.get(f.index, ())
            if here and here.shape and boxes and not any(covers(b, here, self.ratio) for b in boxes):
                seen = f.index
                continue  # something else changed
            # an edit that zooms in on the page may take the pointer with it or not
            old = [here, *self._carried(here, seen, f.index)] if here else []
            there = [tuple(v * self.ratio for v in (x - 3, y - 3, x + w, y + 0.6 * h)) for x, y, w, h in boxes]
            fit = self._best(f.image, sprites, old, [], 3, 0.6)
            if fit.fit < 0.8:
                fit = max(fit, self._best(f.image, arrows, old, there, 60))
            if not fit.fit:  # over a link it is a hand
                fit = self._best(f.image, others, old, there, 25)
            if not fit.fit and f.ms - lost > 300:  # it went while much else changed
                lost = f.ms
                searched = np.zeros_like(f.image) if searched is None else searched
                fit = self._best(f.image, [s._replace(least=s.least + 0.08) for s in arrows], [], where := fresh(f.image, searched, max(max(s.look.shape) for s in arrows)), 0)
                for x0, y0, x1, y1 in where if not fit.fit else ():
                    searched[y0:y1, x0:x1] = f.image[y0:y1, x0:x1]
            if fit.fit:
                here = Place(f.ms, *fit[1:])
            elif old:
                moved = [b for b in boxes if 0.3 * tall < max(b[2:]) * self.ratio < 2.2 * tall and not covers(b, here, self.ratio)]
                went = {"x": (moved[0][0] + 1) * self.ratio, "y": (moved[0][1] + 1) * self.ratio} if len(moved) == 1 and len(boxes) == 2 else {}
                here = old[-1]._replace(ms=f.ms, shape="", **went)
            seen = f.index
            if here:
                places.append(here)
        return places

    def _carried(self, here: Place, since: int, now: int) -> list[Place]:
        """The place after what the camera did meanwhile, if it did."""
        steps = self.scan.step[since + 1 : now + 1]
        if abs(steps[:, 2].sum()) < 0.005 and abs(here.size - 1) < 0.02:
            return []
        scale = self.width / self.media.width
        cx, cy, x, y, size = self.width / 2, self.media.height * scale / 2, here.x, here.y, here.size
        for dx, dy, log, _ in steps:
            x, y, size = cx + (x - cx) * np.exp(log) + dx * scale, cy + (y - cy) * np.exp(log) + dy * scale, size * np.exp(log)
        return [here._replace(x=x, y=y, size=float(size))]

    @staticmethod
    def _best(image: np.ndarray, sprites: list[Sprite], old: list[Place], boxes: list, reach: float, least: float | None = None) -> Fit:
        """The best fit near the places where it was, or in the boxes, in every size it may have."""
        sizes = [1.0 if abs(p.size - 1) < 0.03 else round(p.size / 0.04) * 0.04 for p in old]
        tries = [(size, around(p, reach)) for size, p in zip(sizes, old)] + [(size, box) for box in boxes for size in set(sizes or [1.0])]
        fits = [Fit(*match(image, sized(s, size), box), s.shape, size) for s in sprites for size, box in tries]
        limits = [least or s.least for s in sprites for _ in tries]
        return max((f for f, limit in zip(fits, limits) if f.fit >= limit), default=Fit(0, 0, 0, "", 1))

    def rests(self, places: list[Place]) -> list[Event]:
        """One event for every place at which the pointer stays, with how it came there and when something changed meanwhile."""
        runs: list[list[Place]] = []
        for p in places:
            if runs and abs(p.x - runs[-1][-1].x) < STILL and abs(p.y - runs[-1][-1].y) < STILL:
                runs[-1].append(p)
            else:
                runs.append([p])
        found, came = [], None
        for run, after in zip(runs, [*runs[1:], None]):
            first, left = run[0], after[0].ms - self.lag * self.media.frame_ms if after else self.media.duration_ms
            if left - first.ms < REST:
                continue
            known = [p for p in run if p.shape]
            last = known[-1] if known else run[-1]
            at = [round(last.x * self.media.width / self.width), round(last.y * self.media.width / self.width)]
            way = {"from": came.data["place"], "left": round(came.end)} if came else {}
            sure = 2 * len(known) >= len(run) or bool(first.shape) and (not after or bool(after[0].shape))  # else it was lost there. What lights up under it may hide it, but it came and went
            shape = {"shape": last.shape} if sure else {}
            came = Event("picture", "pointer", first.ms, left, 0.95 if sure else 0.5, STEP / 2, "pointer", {"place": at, **shape, **way})
            came.data["stirs"] = self._stirs(last, first.ms + SETTLED, left - STEP)
            found.append(came)
        return found

    def _stirs(self, here: Place, start: float, end: float) -> list[dict]:
        """When something begins to change while the pointer stands still, whether it is under it or a line of help just below, and how much of the picture it is."""
        ms, found, last = self.scan.ms, [], -1e9
        x, y = round(here.x / self.ratio), round(here.y / self.ratio)
        for i in sorted(self.seen.keys() | self.busy):
            if not start < ms[i] <= end:
                continue
            if ms[i] - last > 2.5 * STEP:
                before = self._small(i - self.lag)
                first = next((j for j in range(i - self.lag + 1, i) if ((cv2.absdiff(before, self._small(j)) > 12) & ~self.lively).any()), i)
                on = (cv2.absdiff(before, self._small(i)) > 12) & ~self.lively
                down, across = np.nonzero(on)
                hint = down.size and y + 2 < down.min() < y + 16 and np.ptp(down) < 16 and across.min() - 12 < x < across.max() + 12
                if on.mean() < 0.01 and np.abs(self.media.keys - ms[first]).min(initial=1e9) < 1:
                    continue  # a key frame draws the same picture afresh
                under = on[max(0, y - 2) : y + 3, max(0, x - 3) : x + 3].any()
                box = [int(v) for v in (across.min(), down.min(), across.max() + 1, down.max() + 1)] if down.size else [0, 0, 0, 0]
                found.append({"at": round(float(ms[first])), "under": bool(under), "share": round(float(on.mean()), 4), "hint": bool(hint), "box": box})
                found[-1]["scrolls"] = scrolled(before, self._small(min(i + 2 * self.lag, len(ms) - 1)), box)
            last = ms[i]
        return found

    def _cuts(self, looks: list[tuple[bool, int, int, tuple]]) -> tuple[list[Cut], list[np.ndarray]]:
        """What came to a box at each look (whether it stays, the frame, one before it came, the box), and a few whole pages."""
        wanted: dict[int, list[int]] = {}
        for n, (_, i, before, _) in enumerate(looks):
            wanted.setdefault(i, []).append(n)
            wanted.setdefault(before, []).append(n)
        parts: dict[tuple[int, int], np.ndarray] = {}  # only these are kept: a hundred pages would fill the memory
        pages, few = [], set(sorted(wanted)[:: -(-len(wanted) // 5)])
        for f in self.frames(set(wanted)):
            pages += [f.image] if f.index in few else []
            for n in wanted[f.index]:
                x, y, w, h = (v * self.ratio for v in looks[n][3])
                edge = 16 + 0.6 * h
                parts[n, f.index] = f.image[max(0, int(y - edge)) : int(y + h + edge), max(0, int(x - edge)) : int(x + w + edge)].copy()
        cuts = [self._cut(parts[n, i], parts[n, before], box, stays) for n, (stays, i, before, box) in enumerate(looks) if (n, i) in parts and (n, before) in parts]
        return [c for c in cuts if c], pages

    def _cut(self, part: np.ndarray, before: np.ndarray, box: tuple, stays: bool) -> Cut | None:
        """The thing that came to this box: what was not there before, and what that encloses."""
        x, y, w, h = (v * self.ratio for v in box)
        edge = 16 + 0.6 * h
        x0, y0 = (int(v - max(0, int(v - edge))) for v in (x, y))
        new = (cv2.absdiff(part, before)[y0 : int(y0 + h + self.ratio), x0 : int(x0 + w + self.ratio)] > 24).astype(np.uint8)
        new = cv2.morphologyEx(new, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if new.sum() < 30:
            return None
        rims, _ = cv2.findContours(new, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(new, rims, -1, 1, -1)
        x, y, w, h = cv2.boundingRect(new)
        look = part[y0 + y : y0 + y + h, x0 + x : x0 + x + w].astype(np.float32)
        return Cut(part, stays, x0 + x, y0 + y, Sprite("", look, new[y : y + h, x : x + w].astype(np.float32), (0.0, 0.0)))

    def _same(self, sprite: Sprite, least: float, cuts: list[Cut]) -> list[tuple[Cut, float, float]]:
        """The places among `cuts` where this sprite is seen, with its tip."""
        tall, wide = sprite.look.shape
        across, down = (size / 2 if tip > size / 5 else 0 for tip, size in zip(sprite.tip, (wide, tall)))  # the tip of a hand is not at its left end, and that of a bar in its middle
        fits = [(c, *match(c.part, sprite, (c.x - 8, c.y - 8, c.x + 8 + across, c.y + 8 + down))) for c in cuts]
        return [(c, x, y) for c, fit, x, y in fits if fit > least]


def chance(sprite: Sprite, pages: list[np.ndarray]) -> float:
    """How well the sprite fits where it is not, as at letters, which are like a small pointer: the second best place on a page."""
    tall = int(sprite.mask.any(1).sum())

    def second(page: np.ndarray) -> float:
        page = page.copy()
        for _ in range(2):
            fit, x, y = match(page, sprite, (0, 0, page.shape[1], page.shape[0]))
            page[int(max(0, y - 3)) : int(y + tall + 3), int(max(0, x - tall / 2)) : int(x + tall)] = np.median(page)
        return fit

    with ThreadPoolExecutor(3) as pool:
        return float(np.clip(np.median(list(pool.map(second, pages))), 0.6, 0.85))


def scrolled(before: np.ndarray, now: np.ndarray, box: list[int]) -> bool:
    """Whether what is in the box only went up or down."""
    x0, y0, x1, y1 = box
    if y1 - y0 < 40 or x1 - x0 < 20:
        return False
    third = (y1 - y0) // 3
    fit = cv2.matchTemplate(before[y0:y1, x0:x1], now[y0 + third : y1 - third, x0:x1], cv2.TM_CCOEFF_NORMED)
    return fit.max() > 0.9 and fit[third, 0] < fit.max() - 0.05  # what stands between two places that change fits where it was


def name(sprite: Sprite) -> tuple[Sprite, float, float] | None:
    """The pointer this looks like, and where its tip is in it. Nothing when it looks like none."""
    (tall, wide), room = sprite.look.shape, 8
    ground = np.median(sprite.look[sprite.mask == 0]) if (sprite.mask == 0).any() else 128
    look = np.pad(np.where(sprite.mask > 0, sprite.look, ground), room, constant_values=ground)
    solid, best = np.pad(sprite.mask, room) > 0, (0.0,)
    for shape, (across, down) in TIP.items():
        for height in np.geomspace(0.85, 1.12, 7) * tall:
            for slim in (1, 0.85, 0.72) if shape == "arrow" else (1,):
                x, y = room + across * height, room + down * height
                for dark in (False, True):
                    drawn = draw(shape, height, dark, slim)
                    fit, tx, ty = match(look, drawn, (x - 2, y - 2, x + 2, y + 2))
                    if not fit:
                        continue
                    left, top = round(tx - drawn.tip[0]), round(ty - drawn.tip[1])
                    under = np.zeros(look.shape, bool)
                    part = under[max(0, top) :, max(0, left) :][: drawn.mask.shape[0], : drawn.mask.shape[1]]
                    part[:] = drawn.mask[: part.shape[0], : part.shape[1]] > 0
                    both = (under & solid).sum() / (under | solid).sum()
                    best = max(best, (fit * both, tx - room, ty - room, shape, height, dark, slim))
    if len(best) < 2 or best[0] < LIKE[best[3]]:
        return None
    return draw(*best[3:]), best[1], best[2]


def learn(sprite: Sprite, hits: list[tuple[np.ndarray, float, float]]) -> Sprite:
    """The sprite as this video shows it: what is the same wherever it stood."""
    (tall, wide), (tx, ty) = sprite.look.shape, sprite.tip
    crops = []
    for image, x, y in hits:
        x, y = round(x - tx), round(y - ty)
        if x >= 0 and y >= 0 and y + tall <= image.shape[0] and x + wide <= image.shape[1]:
            crops.append(image[y : y + tall, x : x + wide].astype(np.float32))
    return sprite._replace(look=np.median(crops, 0).astype(np.float32)) if crops else sprite


def run(job: Job) -> None:
    """Where the pointer rests. Nothing where no pointer is seen."""
    hunt = Hunt(job.media, job.scan)
    if sprites := hunt.sprites():
        job.events += hunt.rests(hunt.follow(sprites))


def clicks(job: Job) -> None:
    """What was clicked: where a click is heard while the pointer rests, or where the picture answers it. And what came of it."""
    texts = [e for e in job.of("text") if e.data.get("role") != "scene"]
    page = [e for e in texts if e.data.get("role") == "ui"]
    page = page if len(page) >= WRITING else []
    rests, sure = job.of("pointer"), []  # sure: those of a real pointer, for a drawing has strokes like an arrow too
    typed = [(e.start - 300, e.start + e.data.get("enter_ms", 0) + 300) for e in texts if e.data.get("enter") == "type"]
    cleared = [e.end for e in texts if e.data.get("enter") == "type"]  # a typed line that goes was deleted or sent with a key
    runs = [(s["at"] - 400, s["at"] + 400) for rest in rests for s in rest.data.get("stirs", []) if s["scrolls"]]
    heard = [e.start for e in job.of("effect") if e.data.get("shape") == "click" and not any(a < e.start < b for a, b in typed)]
    parts = np.split(np.array(heard), np.flatnonzero(np.diff(heard) > 600) + 1)
    heard = [float(t) for part in parts if len(part) < 3 for t in part]  # more in a row are keys
    links = [e.start for e in texts if re.match(r"(https?://|www\.)", e.data["text"]) and "box" in e.data and e.data["box"][1] > 0.95 * job.media.height]  # a browser tells at its foot where a link leads
    found = []
    for rest in rests:
        stirs, on_page = rest.data.pop("stirs", []), any(e.start < rest.end and e.end > rest.start for e in page)
        beats = blinking(stirs)
        mine = [t for t in heard if rest.start - 2 * STEP < t < rest.end + 2 * STEP]
        made = [(t, True, 0.95) for t in mine]
        for s in stirs:
            t = s["at"]
            if rest.conf < UNSURE or s["hint"] or s["scrolls"] or t in beats or any(abs(t - at) < 250 for at in links) or any(a < t < b for a, b in runs) or any(abs(t - end) < 250 for end in cleared) or any(-700 < t - other < (ANSWER if loud else 700) for other, loud, _ in made):
                continue  # the answer to a click that is known, or to none
            hand, fresh = rest.data.get("shape") == "hand", t - rest.start < 4000
            conf = 0.9 if s["under"] and s["share"] < 0.15 else 0.8 if hand else 0.5 if fresh else 0
            if conf < 0.9 and (len(heard) > 1 or not on_page):  # where clicks can be heard, a silent one is none. Without a page only what answers under the pointer counts
                continue
            if before := [b for b in stirs if b["at"] < t and any(abs(b["at"] - other) < 50 for other, *_ in made)]:
                if not same_box(before[-1]["box"], s["box"]):
                    continue  # a late answer to the click before
                conf = min(conf, 0.5)  # the same again
            if conf:
                made.append((t, False, conf))
        if on_page or made:
            sure.append(rest)
        for t, loud, conf in sorted(made):
            if found and loud and found[-1].data["heard"] and t - found[-1].start < 400 and found[-1].data["place"] == rest.data["place"]:
                found[-1].data["double"] = True
                continue
            found.append(Event("picture", "click", t, t, conf, 20 if loud else STEP, "pointer", {"place": rest.data["place"], "heard": loud, "stirs": stirs}))
            if rest.conf < UNSURE:
                found[-1].data["about"] = True
    rests = sure if page or not sure else rests  # what clicked once on a map is the pointer all the time
    job.events[:] = [e for e in job.events if e.kind != "pointer" or any(e is r for r in rests)]
    for click, after in zip(found, [*found[1:], None]):
        click.data |= target(click.data["place"], [e for e in texts if e.start - 50 <= click.start < e.end + 50])
        click.data |= outcome(job, click.start, after.start if after else job.media.duration_ms, click.data.pop("stirs"))
    for rest in rests:
        rest.data |= target(rest.data["place"], [e for e in texts if e.start < rest.end and e.end > rest.start])
    job.events += found
    ways = [(r.data["from"], r.data["place"], r.data["left"], r.start) for r in rests if "from" in r.data]
    job.events[:] = [e for e in job.events if not (e.kind in ("move", "appear", "vanish", "change") and "what" not in e.data and explained(e, ways, job.media.height))]


def blinking(stirs: list[dict]) -> set[int]:
    """The times at which the same place changes again and again and evenly, such as a mark where one types or a clock: nobody clicks like that."""
    found: set[int] = set()
    for s in stirs:
        times = [other["at"] for other in stirs if same_box(other["box"], s["box"])]
        gaps = np.diff(times)
        beat = np.median(gaps) if len(gaps) else 0
        off = np.abs(gaps - beat * np.maximum(1, np.round(gaps / max(beat, 1))))  # one is missed when something else changes with it
        if len(gaps) >= 3 and np.mean(off < min(2 * STEP, beat / 5)) >= 0.75:
            found.update(times)
    return found


def target(at: list[int], texts: list[Event]) -> dict:
    """The words under the pointer, or the only ones near."""
    def gap(e: Event) -> tuple[float, float]:
        x, y, w, h = e.data["box"]
        tall = max(e.data.get("height", h), 1)
        return max(x - at[0], at[0] - x - w, 0) / tall, max(y - at[1], at[1] - y - h, 0) / tall

    def line(e: Event) -> str:  # texts that stand one under the other may be told as one
        lines, (_, y, _, h) = e.data["text"].split(" / "), e.data["box"]
        return lines[int(np.clip((at[1] - y) / max(h, 1) * len(lines), 0, len(lines) - 1))]

    close = sorted((max(across / 3, down), across + down, line(e)) for e in texts if "box" in e.data for across, down in [gap(e)])
    close = [c for c in close if len(c[2].strip()) > 1]  # a single letter is mostly the mark of where one types
    if close and close[0][0] <= 1:
        return {"on": close[0][2]}
    far = sorted((reach, text) for _, reach, text in close)
    return {"near": far[0][1]} if far and far[0][0] < 10 and (len(far) < 2 or far[1][0] > 1.6 * far[0][0]) else {}


def outcome(job: Job, start: float, end: float, stirs: list) -> dict:
    """What changes first after a click, and when. And what comes later without another click, as when something was loading."""
    texts = [e for e in job.of("text") if e.data.get("role") != "scene"]
    known = {line for e in texts if e.start < start - 30 for line in e.data["text"].split(" / ")}
    groups: list[tuple[float, list[Event]]] = []
    for e in (e for e in texts if start - 30 <= e.start < min(end, start + LATER) and not known.issuperset(e.data["text"].split(" / "))):
        if groups and e.start < groups[-1][0] + 200:
            groups[-1][1].append(e)
        else:
            groups.append((e.start, [e]))

    def words(e: Event) -> str:
        counts = e.data.get("counts", {})
        return str(counts["from"]) if "from" in counts else " / ".join(line for line in e.data["text"].split(" / ") if line not in known)

    def largest(group: list[Event], most: int) -> list[str]:
        return [words(e) for e in sorted(group, key=lambda e: -e.data.get("height", 1) * min(len(words(e)), 9) ** 0.5)[:most]]

    soon = min(end, start + ANSWER)
    first = next((s for s in stirs if start - 30 <= s["at"] < soon), None)
    found = {"after": None}
    if groups and groups[0][0] < soon and not (first and groups[0][0] > first["at"] + 250):  # what answers first is the answer
        found = {"after": round(max(0, groups[0][0] - start)), "shows": largest(groups.pop(0)[1], 2)}
    elif first:
        found = {"after": round(max(0, first["at"] - start)), "changes": "most of the picture" if first["share"] > 0.3 else "something there" if first["under"] else "something elsewhere"}
    later = [(at, group) for at, group in groups if group[0].data.get("enter") != "type"]
    if later and found["after"] is None:
        return {"after": round(later[0][0] - start), "shows": largest(later[0][1], 2)}
    return found | ({"then": [round(later[0][0] - start), *largest(later[0][1], 1)]} if later else {})


def same_box(a: list[int], b: list[int]) -> bool:
    return all(abs(x - y) < 6 for x, y in zip(a, b))


def explained(e: Event, ways: list[tuple], height: int) -> bool:
    """Whether a moving thing is the pointer itself."""
    boxes = [e.data[k] for k in ("box_from", "box_to", "box") if k in e.data]
    if not boxes or max(max(b[2:]) for b in boxes) > height / 12:
        return False
    for one, two, left, came in ways:
        if e.start > came + 300 or e.end < left - 300:
            continue
        low, high = [min(p) - height / 15 for p in zip(one, two)], [max(p) + height / 15 for p in zip(one, two)]
        if all(low[k] <= b[k] + b[k + 2] / 2 <= high[k] for b in boxes for k in (0, 1)):
            return True
    return False
