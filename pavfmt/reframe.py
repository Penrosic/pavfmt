"""A version of a video in another shape: what each shot has to keep, where its crop goes, and how to make it."""

from __future__ import annotations

import json
import os
import re
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from fractions import Fraction
from pathlib import Path
from string import ascii_lowercase
from threading import local
from typing import NamedTuple

import av
import cv2
import numpy as np
from av.filter import Graph

from . import models
from .brief import clock, listed, many, shots_of
from .film import free, new
from .media import Media, _turn
from .pack import Pack, Planned, typed, write
from .people import FIND, MAYBE, SIDE, SURE, _near
from .sheets import CUT, Cell, frame_at, save, shape_for, sheet

LOOK = 200  # ms from one look at a shot to the next
LOOKS = 3000  # in a whole video, so that a long one takes minutes and not hours
SMALL = 160  # long side of the pictures on which movement is followed
CELL = 5  # pixels of those, one cell of the map of what draws the eye
WORKERS = 4
SOFT = 600  # ms a crop takes to get going, and to stop
FASTEST = 1.2  # of its own width a second that a crop may move
TURN = 1200  # ms that somebody has to talk before the crop goes to him
FOOT = 0.14  # of the new picture, below the words of a caption: there the apps lay their own
SPELL = 1500  # ms, the shortest stretch of a shot that is shown in a way of its own
STEP = 1.15  # from one length of what is shown to the next: few lengths, so that the shots of one video look alike
SMALLEST = 22  # px, the lowest letters that can be read on a phone when the short side of the picture is 1080
READ = 0.02  # of the short side of the picture that letters need to be there to be read
MOST = 24  # cells on a sheet
LINES = 60  # shots that are told one by one
PLAYS = "aac", "mp3", "mp3float"  # sound that an .mp4 can hold and everything plays
FACE = 16  # numbers of one face: the look, its box, five landmarks, how sure
THINGS = "hr16/yolox-onnx", "yolox_nano.onnx", "a124b32c3b7c5cebda1c7cd96178f0f9d2050125"  # the file of its makers, unchanged
THING = 0.3  # how sure that there is something, people included. What it is is often wrong in drawn films, where it is not


class Seen(NamedTuple):
    """What was looked at: the time of each look, all faces in source pixels with the number of their look first, a map for each look of what draws the eye, and where nobody's face is seen the people and things: their look, box and how sure."""

    ms: np.ndarray
    faces: np.ndarray
    maps: np.ndarray
    things: np.ndarray = np.zeros((0, 6))


def watch(media: Media, shots: list[dict]) -> Seen:
    """Look at every shot a few times a second, each time at two frames, so that movement shows."""
    gap = max(LOOK, media.duration_ms / LOOKS)
    apart = max(1, round(60 / media.frame_ms))
    later: dict[int, list[int]] = {}  # frames, and the looks they end
    for s in shots:
        first, stop = np.searchsorted(media.times, [s["start"] - 0.5, s["end"] - 0.5])
        last = max(stop - 1, first)
        for i in {round(at) for at in np.linspace(first, max(last - apart, first), max(1, round((s["end"] - s["start"]) / gap)) + 1)}:
            later.setdefault(min(i + apart, last), []).append(i)
    firsts = {i for begun in later.values() for i in begun}
    ratio = min(1, SIDE / max(media.width, media.height))
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # it warns about a GPU nobody asked for
    model, own, seek = str(models.fetch(*FIND)), local(), models.session(models.fetch(*THINGS), 1).run

    def look(one: np.ndarray, two: np.ndarray, seeks: bool) -> tuple[list, np.ndarray, np.ndarray]:
        if not hasattr(own, "finder"):
            own.finder = cv2.FaceDetectorYN.create(model, "", (320, 320), MAYBE, 0.3, 50)
            own.flow = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        own.finder.setInputSize(one.shape[1::-1])
        rows = own.finder.detect(one[..., ::-1].copy())[1]
        scale = media.width / one.shape[1]
        faces = [] if rows is None else [np.r_[row[:14] * scale, row[14]] for row in rows]
        seeks &= not any(face[14] > SURE for face in faces)
        return faces, _draws(one, two, own.flow), _things(seek, one) * (scale, scale, scale, scale, 1) if seeks else np.zeros((0, 5))

    begun, ms, work = {}, [], []
    with ThreadPoolExecutor(WORKERS) as pool:
        for frame in media.frames(width=round(media.width * ratio), pick=firsts | later.keys()):
            if frame.index in firsts:
                begun[frame.index] = frame
            for first in later.get(frame.index, ()):
                if one := begun.pop(first, None):  # a damaged frame is not there
                    ms.append(one.ms)
                    work.append(pool.submit(look, one.image, frame.image, len(ms) % 2 == 1))
            if len(work) > 4 * WORKERS:
                work[-4 * WORKERS].result()  # keeps decoding from running far ahead
    done = [job.result() for job in work]
    faces, things = ([np.r_[n, row] for n, found in enumerate(done) for row in found[k]] for k in (0, 2))
    return Seen(np.array(ms), np.array(faces).reshape(-1, FACE), np.array([m for _, m, _ in done]), np.array(things).reshape(-1, 6))


def _things(seek, image: np.ndarray) -> np.ndarray:
    """People and things in a picture: box and how sure, for each."""
    side = 416
    ratio = side / max(image.shape[:2])
    wide, high = round(image.shape[1] * ratio), round(image.shape[0] * ratio)
    page = np.full((side, side, 3), 114, np.uint8)
    page[:high, :wide] = cv2.resize(image, (wide, high))
    found = seek(None, {"images": page[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
    steps = [(step, *np.mgrid[: side // step, : side // step]) for step in (8, 16, 32)]
    step = np.concatenate([np.full(x.size, s) for s, _, x in steps])
    middle = np.stack([np.concatenate([x.ravel() for *_, x in steps]), np.concatenate([y.ravel() for _, y, _ in steps])], 1)
    sure = found[:, 4] * found[:, 5:].max(1)
    size = np.exp(found[:, 2:4]) * step[:, None]
    boxes = np.c_[(found[:, :2] + middle) * step[:, None] - size / 2, size] / ratio
    keep = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), sure.tolist(), THING, 0.45), int).ravel()
    return np.c_[boxes, sure][keep]


def _small(image: np.ndarray) -> tuple[int, int]:
    h, w = image.shape[:2]
    scale = SMALL / max(w, h)
    return max(1, round(w * scale / CELL)) * CELL, max(1, round(h * scale / CELL)) * CELL


def _draws(one: np.ndarray, two: np.ndarray, flow) -> np.ndarray:
    """A coarse map, 0 to 255, of what draws the eye: most of all what moves otherwise than the picture, then skin, then a colour that its surroundings do not have."""
    one, two = (cv2.resize(x, _small(x), interpolation=cv2.INTER_AREA) for x in (one, two))
    grey, later = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (one, two))
    went = flow.calc(grey, later, None)
    h, w = grey.shape
    grid = np.stack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)), 2)
    points = grid[2::CELL, 2::CELL].reshape(-1, 2)
    camera, _ = cv2.estimateAffinePartial2D(points, points + went[2::CELL, 2::CELL].reshape(-1, 2), ransacReprojThreshold=0.7)
    own = went - (grid @ camera[:, :2].T + camera[:, 2] - grid).astype(np.float32) if camera is not None else went
    moves = np.minimum(np.linalg.norm(own, axis=2) / 1.5, 1)
    moves *= cv2.blur(cv2.absdiff(grey, later), (5, 5)) > 2  # flat parts seem to move with what is beside them
    lab = cv2.cvtColor(one, cv2.COLOR_RGB2LAB).astype(np.float32)
    near = cv2.GaussianBlur(lab, (0, 0), 2)
    red, yellow = near[..., 1] - 128, near[..., 2] - 128
    skin = (red > 6) & (red < 45) & (yellow > 2) & (yellow < 45)
    stands = np.minimum(np.linalg.norm(near - cv2.GaussianBlur(lab, (0, 0), 16), axis=2) / 40, 1)
    both = (2 * moves + skin + 0.25 * stands).astype(np.float32)
    return (cv2.resize(both, (w // CELL, h // CELL), interpolation=cv2.INTER_AREA) * 78).astype(np.uint8)


# Where the crop goes. All of it in one direction: a crop is as large as its shape allows, so it can slide only one way.


def calm(low: np.ndarray, high: np.ndarray, wish: float) -> np.ndarray:
    """The path between two walls that moves least and slowest: still where it can be, else straight from wall to wall, as a string that is pulled tight."""
    lowest, highest = np.maximum.accumulate(low), np.minimum.accumulate(high)
    shut = np.flatnonzero(lowest > highest)
    if not len(shut):
        return np.full(len(low), np.clip(wish, lowest[-1], highest[-1]))
    first = shut[0]
    rising = low[first] > highest[first - 1]  # it starts from the wall that it will have to leave
    here = highest[first - 1] if rising else lowest[first - 1]
    at = np.flatnonzero((high if rising else low)[:first] == here)[-1]
    path = np.empty(len(low))
    path[: at + 1] = here
    while at < len(low) - 1:
        ahead = np.arange(1, len(low) - at)
        down, up = (low[at + 1 :] - here) / ahead, (high[at + 1 :] - here) / ahead
        most, least = np.minimum.accumulate(up), np.maximum.accumulate(down)
        shut = np.flatnonzero(least > most)
        stop = shut[0] if len(shut) else len(ahead)
        if not len(shut) and least[-1] <= 0 <= most[-1]:
            path[at:] = here
            break
        bends = up if (down[stop] > most[stop - 1] if len(shut) else most[-1] < 0) else down
        corner = int(np.flatnonzero(bends[:stop] == (bends[:stop].min() if bends is up else bends[:stop].max()))[-1]) + 1
        slope = bends[corner - 1]
        path[at : at + corner + 1] = here + slope * np.arange(corner + 1)
        at, here = at + corner, here + slope * corner
    return path


def follow(low: np.ndarray, high: np.ndarray, wish: float, gap: float, fastest: float) -> np.ndarray:
    """A calm path that also starts and stops softly, `gap` ms from point to point. Walls it would have to race for give way until it is no faster than `fastest` a second."""
    for reach in range(max(1, round(SOFT / gap)), 0, -1):  # as softly as the walls allow
        near, far = -_least(-low, reach), _least(high, reach)  # what is inside these walls stays inside the real ones when it is smoothed
        if (near <= far).all():
            break
    window = np.hanning(2 * reach + 3)[1:-1]
    for give in np.linspace(0, 1, 21) * (high.max() - low.min()):
        middle, shut = (near + far) / 2, near - far > 2 * give
        path = calm(np.where(shut, middle, near - give), np.where(shut, middle, far + give), wish)
        path = np.convolve(np.pad(path, reach, "edge"), window / window.sum(), "valid")
        if np.abs(np.diff(path)).max(initial=0) <= fastest * gap / 1000:
            break
    return path


def _least(row: np.ndarray, reach: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(np.pad(row, reach, constant_values=np.inf), 2 * reach + 1).min(1)


# What a shot has to keep


class Person(NamedTuple):
    """One box for each look at a shot, NaN where the face has not been seen for a while, the share of the shot it is there, and the middle of its eyes and of its mouth."""

    box: np.ndarray
    stays: float
    eyes: np.ndarray
    mouth: np.ndarray


def people(faces: np.ndarray, count: int, reach: int) -> list[Person]:
    """Everybody whose face is in a shot. Up to `reach` looks without it he has only turned away."""
    found: list[list[np.ndarray]] = []
    for row in faces:
        near = [f for f in found if f[-1][0] < row[0] and (_near(f[-1][1:], row[1:]) or row[0] - f[-1][0] < 3 and _hurries(f[-1], row))]
        if near:
            min(near, key=lambda f: abs(f[-1][1:3] - row[1:3]).sum()).append(row)
        else:
            found.append([row])
    told = []
    for rows in map(np.array, found):
        if rows[:, 15].max() < SURE or len(rows) < min(3, count):
            continue
        looks = np.arange(count)
        row = np.stack([np.interp(looks, rows[:, 0], rows[:, k]) for k in range(FACE - 1)], 1)
        box = row[:, 1:5].copy()
        box[np.abs(looks[:, None] - rows[:, 0]).min(1) > reach] = np.nan
        inside = np.isfinite(box[:, 0]) & (looks >= rows[0, 0]) & (looks <= rows[-1, 0])
        told.append(Person(box, float(inside.mean()), (row[:, 5:7] + row[:, 7:9]) / 2, (row[:, 11:13] + row[:, 13:15]) / 2))
    return told


def _beside(one: dict, two: dict) -> bool:
    """Whether two texts stand on one plate: at the same time, and no further apart than their letters are high, or a few letters in a line."""
    (x, y, w, h), (a, b, c, d) = one["data"]["box"], two["data"]["box"]
    high = max(one["data"]["height"], two["data"]["height"])
    across, down = max(x - a - c, a - x - w), max(y - b - d, b - y - h)
    return one["start"] < two["end"] and two["start"] < one["end"] and across < 8 * high and down < 1.5 * high


def _hurries(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether a face is the same one a look or two later, though it went further than its own width."""
    return bool(np.abs(a[1:3] - b[1:3]).max() < 1.2 * (b[0] - a[0]) * max(a[4], b[4]) and 0.7 < a[4] / b[4] < 1.4)


def head(box: np.ndarray, axis: int, room: float, hair: float = 1) -> tuple[np.ndarray, np.ndarray]:
    """From where to where a head goes. What the finder calls a face ends at the brow and the ears: hair and chin come on top, as far as `room` allows.
    Of a face that is larger than that only the middle counts."""
    at, size = box[:, axis], box[:, axis + 2]
    before, after = (0.35, 0.15) if axis else (0.2 * hair, 0.2 * hair)
    share = np.clip((room - size) / ((before + after) * size), 0, 1)
    over = np.maximum(size - room, 0) / 2
    return at + over - share * before * size, at + size - over + share * after * size


class Span(NamedTuple):
    """Something to keep: where it begins and ends at each look, along the way the crop can slide. NaN while it is not there."""

    low: np.ndarray
    high: np.ndarray
    what: str
    face: bool = False
    letters: float = 0  # how high they are
    when: tuple[float, float] = (0, 0)  # of a text, ms
    rows: tuple[float, float] = (0, 0)  # from where to where it goes across that way


def joined(spans: list[Span], count: int) -> tuple[np.ndarray, np.ndarray]:
    """The stretch that holds all of them at each look."""
    if not spans:
        return np.full(count, np.nan), np.full(count, np.nan)
    return np.fmin.reduce([s.low for s in spans]), np.fmax.reduce([s.high for s in spans])


def main_ones(seen: list[Person]) -> list[int]:
    """Whom the shot is about: those who stay and are not much smaller than the largest of them."""
    tall = [np.nanmedian(p.box[:, 3]) if p.stays >= 0.5 else 0 for p in seen]
    return [k for k, h in enumerate(tall) if h and h >= 0.55 * max(tall)]


class Shot:
    """One shot, and the line along which a crop of it can slide: `start` and `length` of the picture in it, without bars."""

    def __init__(self, shot: dict, texts: list[dict], seen: Seen, size: tuple[int, int], target: tuple[int, int]):
        self.id, self.begin, self.end, self.size = shot["id"], shot["start"], shot["end"], size
        self.area = shot["data"].get("area") or [0, 0, *size]
        ratio, (x, y, w, h) = target[0] / target[1], self.area
        self.axis = int(w / h < ratio)
        self.start, self.length, across = (y, h, w / ratio) if self.axis else (x, w, h * ratio)
        self.least = min(across, self.length)  # of a crop that fills the new picture
        looks = np.flatnonzero((seen.ms >= self.begin - 0.5) & (seen.ms < self.end - 0.5))
        self.ms = seen.ms[looks] if len(looks) else np.array([self.begin])
        self.count, self.gap = len(self.ms), float(np.diff(self.ms).mean()) if len(self.ms) > 1 else LOOK
        faces = seen.faces[np.isin(seen.faces[:, 0], looks)].copy()
        faces[:, 0] -= looks[0] if len(looks) else 0
        self.people = people(faces, self.count, max(1, round(800 / self.gap)))
        self.main = main_ones(self.people)
        room = self.length if self.axis else 0.85 * self.least  # ears may go, the top of a head may not
        self.faces = [Span(*head(p.box, self.axis, room), "face", True) for p in self.people]
        self.close = [Span(*head(p.box, self.axis, room, 0.3), "face", True) for p in self.people]  # with less hair: better than a smaller picture
        self.bare = [Span(p.box[:, self.axis], p.box[:, self.axis] + p.box[:, self.axis + 2], "face", True) for p in self.people]
        read = [e for e in texts if self.reads(e)]
        read += [e for e in texts if e not in read and self.reads(e, 0.6 * READ) and any(_beside(e, r) for r in read)]  # small print of a plate
        self.texts = [self.text(e) for e in read]
        signs = [e for e in texts if e["data"]["role"] == "scene" and e["data"]["height"] >= 2.5 * READ * min(size) and e["conf"] >= 0.9 and "box" in e["data"]]  # large words that stand in the scene, filmed or set there
        self.marks = [self.text(e) for e in texts if e not in read and e["data"].get("box") and (e["data"]["role"] != "scene" or e in signs) and e["conf"] >= 0.6 and e["start"] < self.end - 300 and e["end"] > self.begin + 300]
        self.subtitled = bool(read) and (bool(self.main) or all(e["data"]["role"] == "caption" for e in read)) and shot["data"].get("made") not in ("page", "graphics")  # words laid over a picture that stands without them
        things = seen.things[np.isin(seen.things[:, 0], looks)].copy()
        things[:, 0] -= looks[0] if len(looks) else 0
        things = np.array([*things, *((k, *e["data"]["box"], 1) for e in signs for k in np.flatnonzero((self.ms >= e["start"]) & (self.ms < e["end"])))]).reshape(-1, 6)
        self.pull = self.profile(seen.maps[looks], things)

    def part(self, start: float, end: float) -> Shot:
        """A stretch of it, about the same people."""
        new, on = copy(self), (self.ms >= start - 0.5) & (self.ms < end - 0.5)
        on[np.abs(self.ms - start).argmin()] |= not on.any()
        cut = lambda spans: [s._replace(low=s.low[on], high=s.high[on]) for s in spans]
        new.begin, new.end, new.ms, new.count, new.pull = start, end, self.ms[on], int(on.sum()), self.pull[on]
        new.people = [p._replace(box=p.box[on], eyes=p.eyes[on], mouth=p.mouth[on]) for p in self.people]
        new.faces, new.close, new.bare, new.marks = map(cut, (self.faces, self.close, self.bare, self.marks))
        new.main = [k for k in self.main if np.isfinite(new.faces[k].low).any()]
        new.texts = [t for t in cut(self.texts) if np.isfinite(t.low).any() and t.when[0] < end - 200 and t.when[1] > start + 200]
        return new

    def reads(self, e: dict, least: float = READ) -> bool:
        """Whether this is there to be read: set into the picture and not filmed, large enough, there for a moment, not running through, and no mark at the edge."""
        d, short = e["data"], min(self.size)
        large = d["height"] >= 2.5 * READ * short and e["start"] >= self.begin - 1 and e["end"] <= self.end + 1  # one that runs over a cut belongs to the other shot
        there = min(e["end"], self.end) - max(e["start"], self.begin)
        if "box" not in d or d["role"] in ("scene", "mark") or "scrolls" in d or e["conf"] < 0.6 or there < min(60 if large else 300, 0.7 * (self.end - self.begin)) or d["height"] < least * short:
            return False
        middle = [(d["box"][k] + d["box"][k + 2] / 2 - self.area[k]) / self.area[k + 2] for k in (0, 1)]
        return d["height"] >= 2.5 * READ * short or all(0.07 < m < 0.93 for m in middle)

    def text(self, e: dict) -> Span:
        air = 0.4 * e["data"]["height"]  # letters that touch the edge look cut off
        at, size, side = e["data"]["box"][self.axis] - air, e["data"]["box"][self.axis + 2] + 2 * air, e["data"]["box"][1 - self.axis]
        there = (self.ms >= e["start"] - self.gap / 2) & (self.ms < e["end"] + self.gap / 2)
        return Span(np.where(there, at, np.nan), np.where(there, at + size, np.nan), e["data"]["text"], letters=e["data"]["height"], when=(e["start"], e["end"]), rows=(side - air, side + e["data"]["box"][3 - self.axis] + air))

    def profile(self, maps: np.ndarray, things: np.ndarray) -> np.ndarray:
        """How much draws the eye up to each place along the line, 0 to 1, at each look: what moves or stands out, and far more the people and things, the large ones and those that move. Faces of those who only pass count as well."""
        place = np.linspace(0, self.size[self.axis], maps.shape[2 - self.axis] + 1) if len(maps) else np.array([0, self.size[self.axis]])
        rows = maps.sum(1 + self.axis, dtype=float) + 1e-6 if len(maps) else np.ones((self.count, 1))
        fields = [np.linspace(0, side, count + 1)[1:] - side / count / 2 for side, count in zip(self.size, maps.shape[:0:-1])]
        for k in np.unique(things[:, 0]).astype(int):
            counts = np.zeros(rows.shape[1])
            for x, y, w, h, sure in things[things[:, 0] == k, 1:]:
                across, down = (np.flatnonzero((at > a) & (at < a + size)) for at, a, size in zip(fields, (x, y), (w, h)))
                on = (across, down)[self.axis]
                if len(across) and len(down):
                    counts[on] += sure * np.sqrt(w * h) * (0.3 + maps[k][np.ix_(down, across)].mean() / 255) / len(on)
            rows[k] += 6 * things[things[:, 0] == k, 5].max() ** 2 * counts / max(counts.sum(), 1e-9) * rows[k].sum()  # what is only perhaps there counts little
        rows = np.stack([rows[max(0, k - 2) : k + 3].mean(0) for k in range(self.count)]) + 1e-6
        middle = (place[1:] + place[:-1]) / 2
        rows[:, (middle < self.start) | (middle > self.start + self.length)] = 0
        for k, face in enumerate(self.faces):
            if k not in self.main:
                on = (middle > face.low[:, None]) & (middle < face.high[:, None])
                rows += on / np.maximum(on.sum(1), 1)[:, None] * rows.sum(1)[:, None]
        total = np.pad(np.cumsum(rows, 1), ((0, 0), (1, 0))) / rows.sum(1)[:, None]
        self.grid = np.linspace(self.start, self.start + self.length, 129)
        return np.stack([np.interp(self.grid, place, row) for row in total])

    def must(self) -> list[Span]:
        return [self.faces[k] for k in self.main] + self.texts

    def fits(self, spans: list[Span], window: float) -> bool:
        low, high = (side.clip(self.start, self.start + self.length) for side in joined(spans, self.count))
        return not np.isfinite(low).any() or np.nanpercentile(high - low, 95) <= window + 1

    def slide(self, window: float, keep: list[Span]) -> tuple[np.ndarray, str]:
        """Where a window of this length begins at each look, and why there."""
        room = self.length - window
        if room < 1:
            return np.full(self.count, self.start), "all"
        low, high = joined(keep, self.count)
        first, last = (np.where(np.isnan(wall), free, wall) for wall, free in ((high - window, self.start), (low, self.start + room)))
        tight = first > last  # it does not all go in: then its middle counts
        first, last = (np.where(tight, (first + last) / 2, wall).clip(self.start, self.start + room) for wall in (first, last))
        if faces := [s for s in keep if s.face]:
            return self.on_faces(window, faces, first, last), "face"
        return self.on_pull(window, first, last), "text" if keep else "move"

    def on_faces(self, window: float, faces: list[Span], first: np.ndarray, last: np.ndarray) -> np.ndarray:
        """Still with the faces near the middle if they let it, else after them."""
        low, high = joined(faces, self.count)
        begin = (low + high) / 2 - (0.42 if self.axis else 0.5) * window
        there = np.flatnonzero(np.isfinite(begin))
        begin = np.interp(np.arange(self.count), there, begin[there])
        lowest, highest = np.percentile((begin - window / 4).clip(first, last), 97), np.percentile((begin + window / 4).clip(first, last), 3)
        if lowest <= highest:
            return np.full(self.count, np.median(begin).clip(lowest, highest))
        path = follow((begin - 0.15 * window).clip(first, last), (begin + 0.15 * window).clip(first, last), np.median(begin), self.gap, FASTEST * window)
        return path if np.ptp(path) > 0.08 * window else np.full(self.count, np.median(path))

    def on_pull(self, window: float, first: np.ndarray, last: np.ndarray) -> np.ndarray:
        """Still where it holds most of what draws the eye, a little rather in the middle. After it only where no such place is good enough."""
        room = self.length - window
        begins = np.linspace(self.start, self.start + room, 65)
        held = lambda a, b: np.stack([np.interp(begins + b * window, self.grid, row) - np.interp(begins + a * window, self.grid, row) for row in self.pull])
        holds = (held(0, 1) + held(0.25, 0.75)) / 2  # near its edge is less good than in its middle
        holds += 0.3 * (1 - np.abs(begins - self.start - room / 2) / self.length)
        holds[(begins < first[:, None] - 1) | (begins > last[:, None] + 1)] *= 0.01
        share = holds / holds.max(1, keepdims=True)
        good = (share >= 0.8).mean(0)
        best = np.lexsort((share.mean(0), good.round(2)))[-1]
        if good[best] >= 0.9:
            return np.full(self.count, begins[best])
        near = [np.flatnonzero(np.diff(np.r_[False, row >= 0.92, False])).reshape(-1, 2) for row in share]  # from where to where it is about as good
        walls = [next(begins[[a, b - 1]] for a, b in spans if a <= row.argmax() < b) for spans, row in zip(near, share)]
        return follow(*np.array(walls).T, begins[best], self.gap, FASTEST * window)

    def windows(self) -> list[float]:
        """Lengths of what may be shown: a crop that fills the new picture, then ever longer ones, which leave some of it free, up to the whole picture."""
        steps = int(np.log(self.length / self.least) / np.log(STEP) + 0.5)
        return [self.least, *(self.least * STEP**k for k in range(1, steps)), *[self.length] * (steps > 0)]

    def halves(self) -> list[list[Span]]:
        """The people in two groups that stay apart, parted where the widest gap is between them."""
        faces = sorted((self.faces[k] for k in self.main), key=lambda f: np.nanmedian(f.low))
        gaps = [np.nanpercentile(b.low, 5) - np.nanpercentile(a.high, 95) for a, b in zip(faces, faces[1:])]
        cut = int(np.argmax(gaps)) + 1 if gaps else 0
        return [faces[:cut], faces[cut:]] if cut and max(gaps) > 0 else []


def spells(shot: Shot) -> list[tuple[float, float]]:
    """The stretches of a shot that are shown each in its own way: a table or a name that is up for a while needs a smaller picture, the rest of the shot does not."""
    whole, rest, wide = [(shot.begin, shot.end)], shot.must(), []
    for t in sorted(shot.texts, key=lambda t: t.when[1] - t.when[0]):  # those that are up for the shortest time go first
        if shot.fits(rest, shot.least):
            break
        rest = [s for s in rest if s is not t]
        wide.append(t)
    if not wide or not shot.fits(rest, shot.least):
        return whole
    for t in reversed(wide):  # one that does no harm on its own stays
        if shot.fits([*rest, t], shot.least):
            rest.append(t)
    wide = [t for t in wide if not any(t is s for s in rest)]
    found: list[list[float]] = []
    for start, end in sorted(t.when for t in wide):
        start, end = (shot.begin if start < shot.begin + SPELL else start), (shot.end if max(end, start + SPELL / 2) > shot.end - SPELL else max(end, start + SPELL / 2))
        if found and start < found[-1][1] + SPELL:
            found[-1][1] = max(found[-1][1], end)
        else:
            found.append([start, end])
    if len(found) > 2 or sum(b - a for a, b in found) > (shot.end - shot.begin) / 2:
        return whole
    edges = sorted({shot.begin, shot.end, *(edge for spell in found for edge in spell)})
    return list(zip(edges, edges[1:]))


def talker(media: Media, shot: Shot, words: list[tuple[float, float]]) -> int | None:
    """Who of the people in a shot talks: whose mouth changes much more than his eyes do while words are heard, and nobody else's. None when that is not sure."""
    first, stop = np.searchsorted(media.times, [shot.begin - 0.5, shot.end - 0.5])
    step = max(1, round(70 / media.frame_ms))
    pick = {i for i in range(first, stop, step) if any(a <= media.times[i] <= b for a, b in words)}
    if len(pick) * step * media.frame_ms < 1200:
        return None
    ratio = min(1, SIDE / max(media.width, media.height))
    change = np.full((len(shot.main), 2, len(pick)), np.nan)
    before: dict[tuple[int, int], np.ndarray] = {}
    last = -step
    for n, frame in enumerate(media.frames(width=round(media.width * ratio), fmt="gray", pick=pick)):
        scale = frame.image.shape[1] / media.width
        near = {} if frame.index - last > step else before  # words with a gap between them: the frames before and after it are not neighbours
        before, last = {}, frame.index
        for k, who in enumerate(shot.main):
            person, look = shot.people[who], int(np.abs(shot.ms - frame.ms).argmin())
            wide = person.box[look, 2] * scale
            if not wide > 24:  # too small to see a mouth, or not there
                continue
            for part, (at, w, h) in enumerate(((person.mouth, 0.6, 0.45), (person.eyes, 0.8, 0.4))):
                middle = [np.interp(frame.ms, shot.ms, at[:, axis]) * scale for axis in (0, 1)]
                patch = cv2.getRectSubPix(frame.image, (round(w * wide), round(h * wide)), middle)
                patch = before[k, part] = cv2.resize(patch, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
                if (k, part) in near:
                    change[k, part, n] = _differs(near[k, part], patch)
    there = np.isfinite(change[:, 0]).mean(1) > 0.5
    lively = np.array([np.nanmean(mouth) / (np.nanmean(eyes) + 0.01) if ok else 0 for ok, (mouth, eyes) in zip(there, change)])
    best = int(lively.argmax())
    others = np.delete(lively, best).max(initial=0)
    return shot.main[best] if there.all() and lively[best] > 1.6 and others < min(1.4, lively[best] / 1.4) else None


def _differs(one: np.ndarray, two: np.ndarray) -> float:
    """How much a small picture changes, apart from a shift of all of it, against how much there is to see in it."""
    (x, y), _ = cv2.phaseCorrelate(one, two)
    along = cv2.warpAffine(one, np.float32([[1, 0, np.clip(x, -3, 3)], [0, 1, np.clip(y, -3, 3)]]), one.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    return float(min(np.abs(side - two)[3:-3, 3:-3].mean() for side in (one, along)) / (two.std() + 8))


# The plan


class Pane(NamedTuple):
    """A piece of the old picture and where it goes in the new one. `path` has the top left corner of the piece: rows of ms, x, y."""

    size: tuple[int, int]
    place: tuple[int, int, int, int]
    path: np.ndarray

    @property
    def moves(self) -> bool:
        return len(self.path) > 1


class Way(NamedTuple):
    """How one shot is shown: crop, fit (smaller, as large as all that has to stay lets it be), whole or halves."""

    shot: Shot
    way: str
    panes: list[Pane]
    why: str
    keeps: list[Span]
    asked: bool = False


def even(n: float) -> int:
    return max(2, 2 * round(n / 2))


def shape(to: str) -> tuple[int, int]:
    """Width and height of the new video. Its short side is 1080, which is what the platforms take."""
    found = re.fullmatch(r"(\d+(?:\.\d+)?)[:x/](\d+(?:\.\d+)?)", to.strip())
    ratio = float(found[1]) / float(found[2]) if found and float(found[2]) else 0
    if not 1 / 3 <= ratio <= 3:
        raise SystemExit(f"--to {to} is no shape. Give width and height, such as 9:16, 4:5, 1:1 or 16:9.")
    return (1080, even(1080 / ratio)) if ratio < 1 else (even(1080 * ratio), 1080)


def called(to: str) -> str:
    """A shape in the name of a file: 9x16, also for 1080x1920."""
    wide, high = map(Fraction, re.split("[:x/]", to.strip()))
    small = wide / high
    return f"{small.numerator}x{small.denominator}" if small.denominator < 50 else f"{float(wide):g}x{float(high):g}"


def corners(path: np.ndarray, off: float = 0.5) -> np.ndarray:
    """The rows of a path that are needed to draw it with straight lines, no more than `off` pixels beside it."""
    if len(path) < 3:
        return path
    line = path[0] + (path[-1] - path[0]) * ((path[:, :1] - path[0, 0]) / max(path[-1, 0] - path[0, 0], 1e-9))
    far = np.abs(path - line)[:, 1:].max(1)
    k = int(far.argmax())
    return path[[0, -1]] if far[k] <= off else np.vstack([corners(path[: k + 1], off)[:-1], corners(path[k:], off)])


def pane(shot: Shot, window: float, begins: np.ndarray, target: tuple[int, int]) -> Pane:
    """A window of the shot as large as the new picture takes it, in its middle."""
    x, y, w, h = shot.area
    size = (even(w), even(window)) if shot.axis else (even(window), even(h))
    scale = min(target[0] / size[0], target[1] / size[1])
    wide, high = (min(even(s * scale), t) for s, t in zip(size, target))
    fills = window <= shot.least + 1
    place = (0, 0, *target) if fills else (even((target[0] - wide) / 2) if wide < target[0] else 0, even((target[1] - high) / 2) if high < target[1] else 0, wide, high)
    other = np.full(len(begins), x if shot.axis else y, float)
    path = np.stack([shot.ms, *((other, begins) if shot.axis else (begins, other))], 1)
    return Pane(size, place, settled(path, size, shot.size))


def settled(path: np.ndarray, size: tuple[int, int], whole: tuple[int, int]) -> np.ndarray:
    """A path inside the picture. One that stands still is one row, on an even pixel, where the colours are."""
    path[:, 1:] = path[:, 1:].clip(0, [max(0, w - s) for w, s in zip(whole, size)])
    if np.ptp(path[:, 1:], axis=0).max() < 1:
        return np.array([[path[0, 0], *(2 * np.floor(path[0, 1:] / 2))]])
    return corners(path)


def halves(shot: Shot, groups: list[list[Span]], target: tuple[int, int]) -> list[Pane]:
    """Two groups of people one above the other. Each half ends before the other group begins, so that nobody is there twice. None where that leaves a half too little room."""
    x, y, w, h = shot.area
    wide, high = target[0], even(target[1] / 2)
    end, start = np.nanpercentile(joined(groups[0], shot.count)[1], 95), np.nanpercentile(joined(groups[1], shot.count)[0], 5)
    between, most = (end + start) / 2, min(h * wide / high, start - x, x + w - end)
    need = max(np.nanpercentile(np.subtract(*joined(g, shot.count)[::-1]), 95) for g in groups)
    if need > most + 1:
        return []
    width = min(most, max(need, min(between - x, x + w - between)))
    size = even(width), min(even(width * high / wide), even(h))
    panes = []
    for n, group in enumerate(groups):
        begins = shot.slide(width, group)[0]
        begins = np.maximum(begins, between if width <= x + w - between else end) if n else np.minimum(begins, (between if width <= between - x else start) - width)
        rows = [p.box[:, 1] + p.box[:, 3] / 2 for p, face in zip(shot.people, shot.faces) if any(face is g for g in group)]
        top = np.clip(np.nanmedian(rows) - 0.42 * size[1], y, y + h - size[1])
        path = np.stack([shot.ms, begins, np.full(shot.count, top)], 1)
        panes.append(Pane(size, (0, n * high, wide, high), settled(path, size, shot.size)))
    return panes


def decide(shot: Shot, target: tuple[int, int], asked: str | None = None, talks: int | None = None) -> Way:
    """The best way to show a shot, or the one that was asked for. `talks`: who of its people does, when that is sure."""
    windows = shot.windows()
    keep = shot.must()
    if talks is not None and not asked and not shot.fits(keep, windows[0]) and shot.fits(alone := [shot.faces[talks], *shot.texts], windows[0]):
        keep = alone
    if not shot.axis and not shot.fits(keep, windows[0]) and shot.fits(closer := [next((c for f, c in zip(shot.faces, shot.close) if f is s), s) for s in keep], windows[0]):
        keep, shot.faces = closer, shot.close
    window = next((w for w in windows if shot.fits(keep, w)), windows[-1])
    groups = shot.halves() if not shot.axis and target[1] >= target[0] else []
    panes = halves(shot, groups, target) if groups else []
    if asked and re.fullmatch(r"\d+(\.\d+)?", asked):
        return aimed(shot, target, float(asked))
    way = asked or ("crop" if window == windows[0] else "halves" if panes and not shot.texts and window > 1.5 * windows[0] else "fit")
    if way in ("fit", "words") and (not asked or way == "words"):
        if split := captioned(shot, target):
            return split._replace(asked=bool(asked))
        if asked:
            raise SystemExit(f"{shot.id} cannot be shown with its words below: that needs words in one band in the lower part, and nobody behind them.")
    if way == "halves":
        if not panes:
            raise SystemExit(f"{shot.id} cannot be shown in halves: that needs two people, or two groups, with room between them, and a new picture that is not wide.")
        return Way(shot, way, panes, "", shot.texts + sum(groups, []), bool(asked))
    if way == "whole":
        window = windows[-1]
    elif way == "fit":
        window = max(window, windows[1]) if len(windows) > 1 else window
    elif window > windows[0]:  # a crop was asked for and does not hold all: who talks first, then the larger faces, then the texts that still go in
        window, left, keep = windows[0], keep, []
        for span in sorted(left, key=lambda s: (talks is None or s is not shot.faces[talks], not s.face, -np.nanmedian(s.high - s.low))):
            if shot.fits([*keep, span], window):
                keep.append(span)
    begins, why = shot.slide(window, keep)
    why = "talks" if talks is not None and len(shot.main) > 1 and way == "crop" and sum(s.face for s in keep) == 1 else why
    return Way(shot, way, [pane(shot, window, begins, target)], why, keep, bool(asked))


def captioned(shot: Shot, target: tuple[int, int]) -> Way | None:
    """People in a crop above, and below it the strip of the picture that holds the words, as wide as the new one. Only where words in one band are all that keeps a shot from a crop."""
    x, y, w, h = shot.area
    faces = [shot.faces[k] for k in shot.main]
    wide = [t for t in shot.texts if not shot.fits([*faces, t], shot.least)]
    if shot.axis or not wide or target[1] < 1.2 * target[0]:
        return None
    top, low = min(t.rows[0] for t in shot.texts), max(t.rows[1] for t in shot.texts)
    left, right = max(x, min(np.nanmin(t.low) for t in shot.texts)), min(x + w, max(np.nanmax(t.high) for t in shot.texts))
    under = top > y + 0.55 * h  # else they stand above everybody, or in the middle of the picture
    chins = [np.nanpercentile(shot.people[k].box[:, 1] + shot.people[k].box[:, 3], 90) for k in shot.main]
    if low - top > 0.3 * h or not under or max(chins, default=0) > top + 2:
        return None
    strip = even(right - left), even(min(low, y + h) - top)
    high = even(strip[1] * target[0] / strip[0])
    above = even(target[1] * (1 - FOOT) - high)
    window = (top - y) * target[0] / above
    if not shot.fits(faces, window):
        return None
    begins, why = shot.slide(window, faces)
    picture = np.stack([shot.ms, begins, np.full(shot.count, y, float)], 1)
    words = np.stack([shot.ms, np.full(shot.count, left, float), np.full(shot.count, top, float)], 1)
    size = even(window), even(top - y)
    panes = [Pane(size, (0, 0, target[0], above), settled(picture, size, shot.size)), Pane(strip, (0, above, target[0], high), settled(words, strip, shot.size))]
    return Way(shot, "words", panes, why, [*faces, *shot.texts])


def turns(media: Media, shot: Shot, said: list[dict], words: list[dict]) -> list[tuple[float, float, float]]:
    """Who of the people in a shot talks when: from, to, and the middle of the face, in turns long enough to look at somebody. None when voices and mouths cannot be joined."""
    if len(shot.main) < 2:
        return []
    inside = lambda e: e["start"] < shot.end - 1 and e["end"] > shot.begin + 1
    voices = {v: talker(media, shot, [(e["start"], e["end"]) for e in words if inside(e) and e["data"].get("speaker") == v]) for v in {e["data"].get("speaker") for e in said if inside(e)}}
    found: list[list] = []
    for e in sorted(filter(inside, said), key=lambda e: e["start"]):
        who = voices[e["data"].get("speaker")]
        if who is None or found and found[-1][1] == who or e["end"] - e["start"] < TURN and found:
            continue  # nobody knows who that was, the same goes on, or it was only a word in between
        found.append([max(shot.begin, e["start"]), who])
    if len({who for _, who in found}) < 2:
        return []
    found[0][0] = shot.begin
    ends = [*(start for start, _ in found[1:]), shot.end]
    return [(start, end, float(np.nanmedian(shot.faces[who].low + shot.faces[who].high) / 2)) for (start, who), end in zip(found, ends)]


def aimed(shot: Shot, target: tuple[int, int], middle: float) -> Way:
    """A crop on the face nearest to a place, or on the place itself when no face is there."""
    near = sorted((abs(np.nanmedian(f.low + f.high) / 2 - middle), n) for n, f in enumerate(shot.faces))
    if near and near[0][0] < 0.3 * shot.least:
        keep = [shot.faces[near[0][1]]]
        begins, why = shot.slide(shot.least, keep)
    else:
        begin = np.clip(middle - shot.least / 2, shot.start, shot.start + shot.length - shot.least)
        begins, why, keep = np.full(shot.count, begin), "asked", []
    return Way(shot, "crop", [pane(shot, shot.least, begins, target)], why, keep, True)


def alike(ways: list[Way], target: tuple[int, int]) -> list[Way]:
    """Shots that are shown smaller get the same size where theirs are nearly the same, so that the picture does not jump at every cut."""
    sizes: list[float] = []
    for length in sorted({w.panes[0].size[w.shot.axis] for w in ways if w.way == "fit"}, reverse=True):
        if not sizes or length * STEP**2.1 < sizes[-1]:
            sizes.append(length)
    done = []
    for w in ways:
        if w.way == "fit":
            window = min(s for s in sizes if s >= w.panes[0].size[w.shot.axis])
            w = w._replace(panes=[pane(w.shot, min(window, w.shot.length), w.shot.slide(min(window, w.shot.length), w.keeps)[0], target)])
        done.append(w)
    return done


# How it is made: one chain of filters, which ffmpeg runs as it is printed, and which pavfmt runs itself for --out


def number(n: float) -> str:
    return f"{n:.3f}".rstrip("0").rstrip(".")


def added(terms: list[str]) -> str:
    """A sum in brackets in brackets: ffmpeg refuses one of more than a hundred terms in a row."""
    half = len(terms) // 2
    return "+".join(terms) if len(terms) < 9 else f"({added(terms[:half])}+{added(terms[half:])})"


def over_time(rows: list[tuple[float, float, np.ndarray]]) -> str:
    """A place as ffmpeg works it out for each frame. Each row is from when to when, in s, and the corners of the path: s and place."""
    told: list[list] = []
    for start, end, path in rows:
        value = added([number(path[0, 1]), *(f"{number(two - one)}*clip((t-{number(a)})/{number(b - a)},0,1)" for (a, one), (b, two) in zip(path, path[1:]) if two != one)])
        if told and told[-1][2] == value and abs(told[-1][1] - start) < 1e-6:
            told[-1][1] = end
        else:
            told.append([start, end, value])
    if len({value for _, _, value in told}) == 1:
        return told[0][2]
    return added([f"between(t,{number(a)},{number(b)})*({value})" for a, b, value in told])


def during(rows: list[tuple[float, float, np.ndarray]]) -> str:
    spans: list[list[float]] = []
    for start, end, _ in rows:
        if spans and abs(spans[-1][1] - start) < 1e-6:
            spans[-1][1] = end
        else:
            spans.append([start, end])
    return added([f"between(t,{number(a)},{number(b)})" for a, b in spans])


class Kind(NamedTuple):
    """What the filters and the new file have to know of the old one."""

    deep: bool  # more than 8 bits, as HDR has
    combed: bool  # interlaced: two moments in one frame
    upright: list[str]  # filters that put it upright. ffmpeg does so by itself
    plays: bool  # its sound can stay as it is
    ground: str = ""  # a colour for what lies under a smaller picture, as ffmpeg writes it. Else a blurred copy of it


def painted(ground: str) -> str:
    """A colour as people write it, for the filters. Nothing for the blurred copy."""
    from PIL import ImageColor

    try:
        return "" if ground == "blur" else "0x%02x%02x%02x" % ImageColor.getrgb(ground)[:3]
    except ValueError:
        raise SystemExit(f"{ground} is no colour. Give one such as black, white or #1a2b3c, or blur for a blurred copy of the picture.") from None


def kind_of(media: Media) -> Kind:
    with av.open(str(media.path)) as box:
        plays = media.has_audio and box.streams[media.sound].codec_context.name in PLAYS
        frame = next(media._decoded(box, media.picture))
    turned, across, down = _turn(frame)
    return Kind(frame.format.components[0].bits > 8, frame.interlaced_frame, ["transpose=0"] * turned + ["vflip"] * (down < 0) + ["hflip"] * (across < 0), plays)


def chains(ways: list[Way], media: Media, kind: Kind, target: tuple[int, int], begin: float) -> list[tuple[list[str], list[str], list[str]]]:
    """The filters that make the new picture, as (what goes in, filters, what comes out). `begin`: s on the file's clock at which our clock starts."""
    whole, half = (media.width, media.height), media.frame_ms / 2
    colours = f"format=yuv420p{'10le' if kind.deep else ''}"
    first = ["bwdif=mode=send_frame:deint=interlaced"] * kind.combed + kind.upright
    if media.stretch != 1:
        first += [f"scale={whole[0]}:{whole[1]}:flags=lanczos", "setsar=1"]
    uses: dict[tuple, list] = {}
    for w in ways:
        for p in w.panes:
            path = p.path * (0.001, 1, 1) + (begin, 0, 0)
            uses.setdefault((p.place, p.size, p.moves), []).append(((w.shot.begin - half) / 1000 + begin, (w.shot.end - half) / 1000 + begin, path))
    parts = []
    for (place, size, moves), rows in uses.items():
        grow = place[2] / size[0], place[3] / size[1]
        x, y = (over_time([(a, b, path[:, [0, k]] * (1, grow[k - 1] if moves else 1)) for a, b, path in rows]) for k in (1, 2))
        if moves:  # enlarged first, so that it goes by steps of the new picture's pixels and not of the old one's
            large = [even(side * g) for side, g in zip(whole, grow)]
            steps = [f"scale={large[0]}:{large[1]}:flags=lanczos", colours.replace("420", "444"), f"crop={place[2]}:{place[3]}:x='{x}':y='{y}'"]
        else:
            steps = [f"crop={size[0]}:{size[1]}:x='{x}':y='{y}'", f"scale={place[2]}:{place[3]}:flags=lanczos"]
        parts.append((place, rows, [*steps, colours, "setsar=1"]))
    full = [n for n, (place, _, _) in enumerate(parts) if place == (0, 0, *target)]
    bare = not full or any(sum(p.place[2] * p.place[3] for p in w.panes) < target[0] * target[1] for w in ways)
    if len(parts) == 1 and not bare:
        return [(["in"], first + parts[0][2], ["out"])]
    if bare:  # a small, blurred copy of the middle of the picture lies under what does not fill the new one
        small = even(target[0] / 8), even(target[1] / 8)
        look = [f"drawbox=color={kind.ground}:t=fill"] if kind.ground else ["gblur=sigma=5", "lutyuv=y=val*0.7"]
        under = [f"scale={small[0]}:{small[1]}:force_original_aspect_ratio=increase", f"crop={small[0]}:{small[1]}", *look, f"scale={target[0]}:{target[1]}:flags=bicubic", colours, "setsar=1"]
    else:
        under = parts.pop(full[0] if full else 0)[2]
    names = [f"p{n}" for n in range(len(parts))]
    lines = [(["in"], [*first, f"split={len(parts) + 1}"], ["u0", *names])]
    lines.append((["u0"], under, ["b0"]))
    for n, (place, rows, steps) in enumerate(parts):
        lines.append(([names[n]], steps, [f"q{n}"]))
        last = n == len(parts) - 1
        lines.append(([f"b{n}", f"q{n}"], [f"overlay={place[0]}:{place[1]}:format=auto:enable='{during(rows)}'"], ["out" if last else f"b{n + 1}"]))
    return lines


def written(lines: list[tuple[list[str], list[str], list[str]]]) -> str:
    """The chains as ffmpeg reads them."""
    label = lambda names: "".join(f"[{n}]" for n in names if n not in ("in", "out"))
    return ";".join(label(a) + ",".join(filters) + label(b) for a, filters, b in lines)


def built(lines: list[tuple[list[str], list[str], list[str]]], frame, tick) -> Graph:
    """The same chains, ready to take frames like this one."""
    graph = Graph()
    ends = {"in": (graph.add_buffer(width=frame.width, height=frame.height, format=frame.format, time_base=tick), 0)}
    for inputs, filters, outputs in lines:
        into = [ends[name] for name in inputs]
        for text in filters:
            name, _, options = text.partition("=")
            node = graph.add(name, options or None)
            for n, (before, pad) in enumerate(into):
                before.link_to(node, pad, n)
            into = [(node, 0)]
        ends |= {name: (node, n) for n, name in enumerate(outputs)}
    node, pad = ends["out"]
    node.link_to(graph.add("buffersink"), pad, 0)
    graph.configure()
    return graph


def start_of(media: Media) -> float:
    """s on the file's own clock that a player takes for its beginning. That is not always the first picture: the sound may come a little before it."""
    with av.open(str(media.path)) as box:
        return (box.start_time or 0) / 1_000_000 if media.jumps else media.origin / 1000


class Sound:
    """The sound track on its way into the new file: packet by packet as it is, or as AAC where an .mp4 that plays everywhere cannot hold it."""

    def __init__(self, media: Media, old, new, start: float):
        self.media, self.old, self.new, self.start = media, old, new, start
        track = old.streams[media.sound]
        self.copied = track.codec_context.name in PLAYS
        if self.copied:
            self.track, self.coming = new.add_stream_from_template(track), self.packets()
        else:
            rate = track.rate if track.rate in (32000, 44100, 48000) else 48000
            self.plain = av.AudioResampler("fltp", "mono" if track.channels == 1 else "stereo", rate)
            self.track, self.coming = new.add_stream("aac", rate=rate, layout=self.plain.layout, bit_rate=256_000), self.encoded()
        self.next = next(self.coming, None)
        self.how = "the sound is copied as it is" if self.copied else f"the sound is encoded again as AAC, because an .mp4 with {track.codec_context.name} does not play everywhere"

    def until(self, seconds: float) -> None:
        """Write what is heard up to a time, so that picture and sound lie side by side in the file."""
        while self.next and float(self.next.dts * self.next.time_base) <= seconds:
            self.new.mux(self.next)
            self.next = next(self.coming, None)

    def packets(self):
        for p in self.media._packets(self.old, self.media.sound):
            if p.size and p.dts is not None:
                shift = round(self.start / p.time_base)
                p.pts, p.dts, p.stream = p.pts - shift, p.dts - shift, self.track
                yield p

    def encoded(self):
        for frame in self.media._decoded(self.old, self.media.sound):
            if frame.pts is not None:
                frame.pts -= round(self.start / frame.time_base)
            for part in self.plain.resample(frame):
                yield from self.track.encode(part)
        for part in self.plain.resample(None):
            yield from self.track.encode(part)
        yield from self.track.encode(None)


def film(ways: list[Way], media: Media, target: tuple[int, int], out: Path, ground: str = "") -> str:
    """Make the new video: every frame at its own time, and the sound as it is in the file. Says what became of the sound."""
    kind, start = kind_of(media)._replace(ground=ground), start_of(media)
    begin = media.origin / 1000 - start
    ends = [w.shot.end - media.frame_ms / 2 for w in ways]
    part = out.with_name(f"{out.name}.{os.getpid()}.part")  # the same may be asked for twice at once
    try:
        with av.open(str(part), "w", format="mp4", options={"movflags": "+faststart"}) as new, media._open() as box, av.open(str(media.path)) as heard:
            tick = box.streams[media.picture].time_base
            options = {"crf": "17", "preset": "veryfast"} | ({"x265-params": "log-level=error"} if kind.deep else {})
            picture = new.add_stream("libx265" if kind.deep else "libx264", rate=Fraction(media.fps).limit_denominator(1001), options=options)
            code = picture.codec_context
            code.width, code.height = target
            code.pix_fmt = "yuv420p10le" if kind.deep else "yuv420p"
            code.time_base = tick
            if kind.deep:
                code.codec_tag = "hvc1"  # the name under which players from Apple take it
            sound = Sound(media, heard, new, start) if media.has_audio else None
            graph, now, usual = None, -1, None

            def pictures(frame) -> None:
                graph.vpush(frame)
                while True:
                    try:
                        shown = graph.vpull()
                    except (BlockingIOError, EOFError):  # it waits for the next frame, or there is none
                        return
                    shown.pict_type = 0
                    if sound:
                        sound.until(float(shown.pts * tick))
                    new.mux(picture.encode(shown))

            for index, frame in media._from(box, media.doors[0]):
                if not usual:
                    usual = {"width": frame.width, "height": frame.height, "format": frame.format.name}
                    for name in ("color_range", "colorspace", "color_primaries", "color_trc"):
                        setattr(code, name, getattr(frame, name))
                elif (frame.width, frame.height, frame.format.name) != tuple(usual.values()):
                    frame = frame.reformat(**usual)
                k = min(bisect_right(ends, media.times[index]), len(ways) - 1)
                if k != now:
                    if graph:
                        pictures(None)
                    graph, now = built(chains([ways[k]], media, kind, target, begin), frame, tick), k
                frame.pts, frame.time_base = round((media.times[index] / 1000 + begin) / tick), tick
                pictures(frame)
            pictures(None)
            new.mux(picture.encode(None))
            if sound:
                sound.until(float("inf"))
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    return sound.how if sound else "the video has no sound"


# What the reader gets


WAYS = "auto", "crop", "fit", "whole", "halves", "words", "talks"


def wishes(given: list[str], shots: list[dict], before: dict[str, str], length: int) -> dict[str, str]:
    """What was asked for, by shot: S03=fit, S01-S06=whole, all=crop, S04=1240. `before` is what an earlier call asked for, `length` that of the side along which a crop goes."""
    names = [s["id"] for s in shots]
    exact = {name.upper(): name for name in names}
    asked = dict(before)
    for wish in filter(None, ",".join(given).split(",")):
        which, _, way = wish.partition("=")
        first, last = (exact.get(name, name) for name in which.upper().partition("-")[::2])
        way = way.lower()
        if last in names and first in names[names.index(last) :]:
            first, last = last, first
        if which.lower() == "all":
            chosen = names
        elif first in names and (last or first) in names:
            chosen = names[names.index(first) : names.index(last or first) + 1]
        else:
            raise SystemExit(f"--set {wish}: there is no shot {which}. They are {names[0]} to {names[-1]}, or all.")
        if way not in WAYS and not re.fullmatch(r"\d+(\.\d+)?", way):
            raise SystemExit(f"--set {wish}: give crop, fit, whole, halves, words, talks, auto, or the middle of the crop in pixels of the video, such as {first}=640.")
        if way not in WAYS and float(way) > length:
            raise SystemExit(f"--set {wish}: the picture ends at {length}. Give the middle of the crop in pixels of the video.")
        asked |= dict.fromkeys(chosen, way)
    return {name: way for name, way in asked.items() if way != "auto" and name in names}


def quoted(text: str) -> str:
    return f"“{text if len(text) <= 28 else text[:26].rstrip() + '…'}”"


def named(spans: list[Span]) -> str:
    faces, texts = sum(s.face for s in spans), list(dict.fromkeys(quoted(s.what) for s in spans if not s.face))
    more = [f"{len(texts) - 2} more texts"] if len(texts) > 3 else texts[2:]
    return listed([many(faces, "face")] * (faces > 0) + texts[:2] + more) if spans else ""


def shown(way: Way, span: Span) -> bool:
    """Whether all of something is in the new picture nearly all the time it is there."""
    shot, whole = way.shot, np.zeros(way.shot.count, bool)
    for p in way.panes:
        begin = np.interp(shot.ms, p.path[:, 0], p.path[:, 1 + shot.axis])
        whole |= (span.low.clip(shot.start) >= begin - 4) & (span.high.clip(None, shot.start + shot.length) <= begin + p.size[shot.axis] + 4)
    return whole[np.isfinite(span.low)].mean() >= 0.9


def lost(way: Way) -> list[Span]:
    """What should be in the picture and is not, or not all of it."""
    shot = way.shot
    return [s for s in [*(shot.bare[k] for k in shot.main), *shot.texts] if np.isfinite(s.low).any() and not shown(way, s)]


def drawn(way: Way) -> float:
    """The share of all that draws the eye in a shot that is in its new picture."""
    shot, held = way.shot, 0.0
    for p in way.panes:
        begin = np.interp(shot.ms, p.path[:, 0], p.path[:, 1 + shot.axis])
        held += np.mean([np.interp(at + p.size[shot.axis], shot.grid, row) - np.interp(at, shot.grid, row) for at, row in zip(begin, shot.pull)])
    return min(held, 1.0)


def unsure(way: Way) -> bool:
    return way.why == "move" and way.way == "crop" and not way.asked


def told(way: Way, target: tuple[int, int]) -> str:
    """One shot in a line."""
    shot, first = way.shot, way.panes[0]
    side = "width" if shot.axis else "height"
    low, high = joined(shot.must(), shot.count)
    size = f"{np.nanpercentile(high - low, 95):,.0f} px" if np.isfinite(low).any() else ""
    if way.way == "crop":
        middles = [round(row[1 + shot.axis] + first.size[shot.axis] / 2) for row in first.path]
        least, most = min(middles), max(middles)
        ahead = ("down" if shot.axis else "right") if middles[-1] > middles[0] else "up" if shot.axis else "left"
        where = f"still at {least}" if least == most else f"glides {ahead}, {middles[0]} → {middles[-1]}" if {middles[0], middles[-1]} == {least, most} else f"follows {'up and down' if shot.axis else 'left and right'}, {least} to {most}"
        on = {"face": named([s for s in way.keeps if s.face]), "talks": "the face that talks", "text": named(way.keeps), "asked": "the place you gave", "all": "nothing is lost"}
        text = f"crop, {where}: {on.get(way.why) or f'no face or text, holds {drawn(way):.0%} of what moves or stands out'}"
    elif way.way == "words":
        letters = min(s.letters for s in shot.texts) * way.panes[1].place[2] / way.panes[1].size[0]
        text = f"crop with the words in a strip below it: {named(way.keeps)}. Letters end up {letters:.0f} px high" + ", too small for a phone" * (letters < SMALLEST)
    elif way.way == "halves":
        text = f"two halves, one above the other: {many(len(shot.main), 'face')}, {size} apart"
    else:
        text = f"{'whole picture' if first.size[shot.axis] >= shot.length - 2 else 'smaller'}, {height(way, target):.0%} of the {side}" + (f": {named(shot.must())} need {size} of the {'height' if shot.axis else 'width'}" if size else "")
        letters = min((s.letters for s in shot.texts), default=99) * first.place[2] / first.size[0]
        text += f". Letters end up {letters:.0f} px high, too small for a phone" * (letters < SMALLEST)
    line = f"{shot.id} {clock(shot.begin)}-{clock(shot.end)} s {'? ' * unsure(way)}{text}{' (as asked)' * way.asked}"
    kept = [shot.bare[k] for k in shot.main if any(shot.faces[k] is s for s in way.keeps)]
    large = lambda s: any(s is face for face in kept) and np.nanmedian(s.high - s.low) > 0.85 * first.size[shot.axis]
    gone = lost(way)
    if any(map(large, gone)):
        line += ". The face is larger than the crop"
    if rest := [s for s in gone if not large(s)]:
        line += f". Cut off: {named(rest)}"
    return line


def height(way: Way, target: tuple[int, int]) -> float:
    """How much of the new picture is filled, along the side where it can be less than all."""
    return sum(p.place[3 - way.shot.axis] for p in way.panes) / target[1 - way.shot.axis]


def sheets(ways: list[Way], media: Media, file: Path, new: bool = False) -> list[str]:
    """Every shot with what is kept of it: what falls away is dark. A long shot, and one whose crop moves, is there several times. `new`: the same moments in the video that was made."""
    wanted: dict[int, Way] = {}
    rows = []
    for w in ways:
        count = max(3 if any(p.moves for p in w.panes) or unsure(w) and w.shot.end - w.shot.begin > 2000 else 1, min(4, round((w.shot.end - w.shot.begin) / 8000)))
        rows += [(w, at) for at in (np.linspace(0.02, 0.98, count) if count > 1 else (0.5,))]
    if len(rows) > 4 * MOST:  # first those that need a look
        rows = sorted(rows, key=lambda r: r[0].way == "crop" and not unsure(r[0]))[: 4 * MOST]
    for w, at in rows:
        wanted[frame_at(media, w.shot.begin + at * (w.shot.end - w.shot.begin))] = w
    w, h, cols = shape_for(min(max(len(rows), 6), MOST), media.width / media.height)
    cells = []
    for frame in media.frames(width=w - 2, pick=set(wanted)):
        way, image = wanted[frame.index], frame.image
        if not new:
            scale, image = image.shape[1] / media.width, (image * 0.3).astype(np.uint8)
            for p in way.panes:
                x, y = (round(np.interp(frame.ms, p.path[:, 0], p.path[:, k]) * scale) for k in (1, 2))
                right, low = (min(round(a + s * scale), side) for a, s, side in zip((x, y), p.size, image.shape[1::-1]))
                image[y:low, x:right] = frame.image[y:low, x:right]
                cv2.rectangle(image, (x, y), (right - 1, low - 1), CUT, 2)
        name = way.shot.id.rstrip(ascii_lowercase)  # S01b is a part of S01 that a reader split off
        cells.append(Cell(frame.ms, image, int(name[1:]), False, f"{way.shot.id} " * (name != way.shot.id) + {"fit": "smaller"}.get(way.way, way.way) + " ?" * unsure(way)))
    lines = []
    for n in range(0, len(cells), MOST):
        name = file.with_name(f"{file.name}{f'-{n // MOST + 1}' if len(cells) > MOST else ''}.webp")
        lines.append(f"{name} · {save(sheet(cells[n : n + MOST], w, h, cols), name):,} tokens")
    return lines


def seen_before(pack: Pack) -> Seen:
    """What was looked at, kept in the pack: another shape or another wish needs no second look."""
    file, mark = pack.folder / "reframe" / "seen.npz", pack.timeline["source"].get("id", "")
    shots = shots_of(pack.timeline)
    edges = np.array([s["start"] for s in shots])
    try:
        with np.load(file) as kept:
            if str(kept["mark"]) == mark and np.array_equal(kept["edges"], edges):
                return Seen(kept["ms"], kept["faces"], kept["maps"], kept["things"])
    except (OSError, ValueError, KeyError):
        pass
    seen = watch(pack.media, shots)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, mark=mark, edges=edges, **seen._asdict())
    return seen


def verdict(ways: list[Way], target: tuple[int, int]) -> str:
    """Whether it works, in a sentence, and what stands in the way."""
    length = lambda some: sum(w.shot.end - w.shot.begin for w in some)
    some = lambda found: ", ".join(list(dict.fromkeys(w.shot.id for w in found))[:12]) + " and more" * (len(found) > 12)
    share = length([w for w in ways if height(w, target) >= 0.8]) / length(ways)
    doubts = [w for w in ways if unsure(w)]
    word = "Works badly" if share <= 0.4 else "Works in part" if share <= 0.9 else "May work" if length(doubts) > 0.5 * length(ways) else "Works"
    counts = {"cropped": "crop", "cropped, with the words in a strip below": "words", "smaller, on a blurred copy of itself": "fit whole", "in two halves, one above the other": "halves"}
    told = [f"{n} {words}" for words, kinds in counts.items() if (n := sum(w.way in kinds.split() for w in ways))]
    shots = len({w.shot.id for w in ways})
    lines = [f"{word}: {share:.0%} of the time the picture fills the new one or nearly. Of {many(shots, 'shot')}{f', shown in {len(ways)} stretches' if len(ways) > shots else ''}: {', '.join(told)}."]
    if doubts:
        lines.append(f"{many(len(doubts), 'crop')} with ?: neither a face nor words say what matters there. Look at the sheet, and move those that miss it.")
    marks = list(dict.fromkeys(quoted(s.what) for w in ways for s in w.shot.marks if np.isfinite(s.low).any() and not shown(w, s)))
    if marks:
        lines.append(f"Out of the picture in some shots: {listed(marks[:4])}{' and more' if len(marks) > 4 else ''}. Say so if it is a logo or a credit that has to stay.")
    if cut := dict.fromkeys(w.shot.id for w in ways if w.way == "crop" and lost(w)):
        lines.append(f"People or words are cut off in {len(cut)} of them. Smaller, all of it is kept: --set {' '.join(f'{shot}=fit' for shot in cut)}")
    small = [w for w in ways if w.way in ("fit", "whole") and not w.asked and w.shot.texts]
    if over := [w for w in small if w.shot.subtitled and w.shot.fits([w.shot.faces[k] for k in w.shot.main], w.shot.least)]:
        lines.append(f"Only the words over the picture do not go into a crop in {some(over)}. From a copy of the video without them these would be crops, with the words set anew.")
    if laid := [w for w in small if not w.shot.subtitled and w.shot.fits([w.shot.faces[k] for k in w.shot.main], w.shot.least)]:
        lines.append(f"The words are the picture in {some(laid)}: a title, a page or a screen. No crop holds them. For a good version in this shape they have to be laid out anew.")
    return "\n".join(lines)


def saved(way: Way) -> dict:
    return {
        "shot": way.shot.id, "start": round(way.shot.begin, 1), "end": round(way.shot.end, 1), "way": way.way, "asked": way.asked, "unsure": unsure(way),
        "keeps": [s.what for s in way.keeps], "cut_off": [s.what for s in lost(way)],
        "panes": [{"size": p.size, "place": p.place, "path": p.path.round(2).tolist()} for p in way.panes],
    }  # fmt: skip


def reframe(pack: Pack, to: str = "9:16", given: list[str] = (), out: Path | None = None, ground: str | None = None, now: bool = False) -> str:
    """Plan the video in another shape, and make it when `out` is given and its plan was shown before, or `now`: many want to decide first."""
    pack.need_picture("There is nothing to cut to another shape.")
    target, media, shots = shape(to), pack.media, shots_of(pack.timeline)
    if abs(media.width / media.height * target[1] / target[0] - 1) < 0.02:
        return f"{pack.timeline['source']['file']} ({media.width}x{media.height}) is {to} already."
    plan, mark = pack.folder / "reframe" / f"{called(to)}.json", pack.timeline["source"].get("id", "")
    before = json.loads(plan.read_text("utf-8")) if plan.is_file() else {"asked": {}}
    if before.get("id", mark) != mark:  # the video was changed: what was asked for were shots of the old one
        before["asked"] = {}
    ground = ground or before.get("ground", "blur")
    paint = painted(ground)
    wide = media.width * target[1] > media.height * target[0]
    asked = wishes(given, shots, before["asked"], media.width if wide else media.height)
    if out:
        out = out if out.suffix.lower() == ".mp4" else out.with_name(out.name + ".mp4")
        free(out, pack.folder)
    made = before.get("id") == mark and before.get("made", False)
    making = out and (now or made or before.get("id") == mark and before["asked"] == asked and before.get("ground") == ground)
    seen = seen_before(pack)
    events = pack.timeline["events"]
    texts = [e for e in events if e["kind"] == "text"]
    words = [(e["start"], e["end"]) for e in events if e["kind"] == "word"]
    ways, mute = [], []
    for s in shots:
        whole = Shot(s, texts, seen, (media.width, media.height), target)
        if asked.get(s["id"]) == "talks":
            if found := turns(media, whole, [e for e in events if e["kind"] == "speech"], [e for e in events if e["kind"] == "word"]):
                ways += [aimed(whole.part(start, end), target, middle) for start, end, middle in found]
                continue
            mute.append(s["id"])
            del asked[s["id"]]
        for shot in [whole] if s["id"] in asked else [whole.part(*spell) for spell in spells(whole)]:
            torn = len(shot.main) > 1 and not shot.fits(shot.must(), shot.least)
            ways.append(decide(shot, target, asked.get(shot.id), talker(media, shot, words) if torn else None))
    refused = f"{', '.join(mute)} cannot go from one who talks to the next: that needs two people in the picture who both talk for a while, and whose mouths can be seen."
    if mute and out:
        raise SystemExit(f"{refused} Nothing was made.")
    ways = alike(ways, target)
    keeps = f"{media.height * target[0] / target[1]:.0f} of {media.width} px of the width" if wide else f"{media.width * target[1] / target[0]:.0f} of {media.height} px of the height"
    lines = [f"{pack.timeline['source']['file']} ({media.width}x{media.height}) as {to} ({target[0]}x{target[1]}). A crop keeps {keeps}.", verdict(ways, target), *([f"{refused} That wish is dropped, and the plan is made without it."] if mute else []), ""]
    rows = [told(w, target) for w in ways]
    write(plan.with_suffix(".txt"), "\n".join([*lines, *rows]) + "\n")
    if len(rows) > LINES:
        rows = [row for row, w in zip(rows, ways) if w.way != "crop" or unsure(w) or lost(w)][:LINES] + [f"The other shots are not told here. All {len(rows)}: {plan.with_suffix('.txt')}"]
    change = f"Another way for a shot: --set S01=crop, fit (smaller, {'above and below' if wide else 'left and right of'} it a blurred copy of itself), whole, halves, words (a strip with them below), talks (from one who talks to the next), auto, or a number, the middle of the crop in px. Several at once: --set S01-S03=fit S05=640. Under a smaller picture: --ground black, or any colour. They are remembered."
    if making:
        with new(out, (".mp4",), pack.folder) as part:
            how = film(ways, media, target, part, paint)
        after = [f"Made {out}: {target[0]}x{target[1]}, every frame at its old time, {how}.", "Moments of the new video. Open them before you hand it over:", *sheets(ways, Media(out), plan.with_name(f"{plan.stem}-made"), True), change]
    else:
        after = ["What is kept of each shot, the rest is dark. Open it before you say that it works:", *sheets(ways, media, plan.with_suffix("")), change, *commands(pack, ways, to, target, plan, paint, out)]
    write(plan, json.dumps({"id": mark, "to": to, "size": target, "ground": ground, "asked": asked, "made": bool(made or making), "shots": [saved(w) for w in ways]}, ensure_ascii=False, indent=1))
    answer = "\n".join([*lines, *rows, "", *after])
    return Planned(answer) if out and not making else answer


def commands(pack: Pack, ways: list[Way], to: str, target: tuple[int, int], plan: Path, paint: str, out: Path | None = None) -> list[str]:
    """How to make the video: with pavfmt, or with ffmpeg."""
    media = pack.media
    name = out or f"{media.path.stem}-{plan.stem}.mp4"
    ours = f"Nothing is made yet. Did the user say “first”, “before you make it”, “only tell me” or “I decide”? Then stop here and answer. Else make it: pavfmt reframe {typed(pack.folder)} --to {to} --out {typed(name)}"
    if not media.jumps:  # ffmpeg counts the time of such a file in its own way
        return [ours]
    kind = kind_of(media)._replace(upright=[], ground=paint)
    graph = written(chains(ways, media, kind, target, media.origin / 1000 - start_of(media)))
    how, file = f'-vf "{graph}"', plan.with_suffix(".ffmpeg.txt")
    if len(graph) > 6000:  # a shell takes no longer line
        write(plan.with_suffix(".filter"), graph)
        how = f'-/filter:v {typed(plan.with_suffix(".filter"))}'
    sound = f" -map 0:{media.sound} -c:a {'copy' if kind.plays else 'aac -b:a 256k'}" if media.has_audio else ""
    code = "libx265 -tag:v hvc1" if kind.deep else "libx264"
    write(file, f'ffmpeg -i {typed(media.path)} -map 0:{media.picture}{sound} {how} -fps_mode passthrough -c:v {code} -crf 17 -preset veryfast -movflags +faststart {typed(name)}\n')
    return [f"As a command for ffmpeg 7 or newer: {file}", ours]
