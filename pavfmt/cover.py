"""Covering a part of the picture: where it is frame by frame, also while the page scrolls or zooms, and the video in which it is blurred."""

from __future__ import annotations

import re
from itertools import groupby
from typing import TYPE_CHECKING, NamedTuple

import av
import cv2
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from .media import Media
    from .text import Reader

WIDTH = 960  # px at which things are followed
ALIKE = 0.85  # from here on it is the same thing, 1 is the same picture: another word in the same letters comes to 0.8
SURE = 0.9  # the same, where much more is looked through
LOST = 1000  # ms for which a thing that is not found stays covered where it was last
AGAIN = 200  # ms until one that is long lost is looked for again
SPARE = 120  # ms covered before and after
ZOOMS = 0.98, 1.02, 0.95, 1.05, 0.9, 1.11


class Place(NamedTuple):
    ms: float
    x: float
    y: float
    w: float
    h: float
    seen: bool = True  # else it was not found in this frame, and this is where it was last or must have come by


def follow(media: Media, things: list[tuple[float, float, list[float], str]]) -> list[list[Place]]:
    """Where each thing is in every frame in which it is seen. A thing is (from ms, to ms, the box of its line, the text in it to cover). Without a text the whole box."""
    width = min(WIDTH, media.width)
    tracks = _begin(media, things, width)
    for way in (1, -1):  # on from where it was read, then back from there
        left = [track.towards(way) for track in sorted(tracks, key=lambda track: way * track.begin)]
        while left:
            for ms, picture in _pictures(media, left[0].begin, way, width):
                left = [track for track in left if way * (ms - track.begin) <= 0 or track.see(ms, picture)]
                if not left or all(way * (ms - track.begin) < 0 for track in left):
                    break
            else:
                break
    return [track.places(media) for track in tracks]


def _pictures(media: Media, begin: float, way: int, width: int) -> Iterator[tuple[float, np.ndarray]]:
    """Every frame from `begin` on, or back to the start, a second at a time."""
    if way > 0:
        yield from ((f.ms, _soft(f.image)) for f in media.frames(begin, width=width, fmt="gray"))
    while way < 0 and begin > 0:
        yield from ((f.ms, _soft(f.image)) for f in reversed(list(media.frames(max(0, begin - 1000), begin, width, "gray"))))
        begin -= 1000


def _soft(image: np.ndarray) -> np.ndarray:
    """So that a thing half a pixel further on still looks like itself."""
    return cv2.GaussianBlur(image, (3, 3), 0)


def _begin(media: Media, things: list, width: int) -> list[_Track]:
    """How each thing looks and where it is at a moment at which it can be read there."""
    from .text import Reader

    reader, out = Reader(), []
    for start, end, box, part in things:
        when = [min(int(np.searchsorted(media.times, ms)), len(media.times) - 1) for ms in (start + 200, (start + end) / 2, max(start, end - 200))]
        seen = {f.index: f for f in media.frames(pick={i: {None, width} for i in when}, fmt="bgr24")}
        frames = [seen[i] for i in when if i in seen]
        for frame in frames:
            if spot := part and _written(reader, frame.image[None], box, part):
                break
        else:
            frame, spot = frames[0], box
        x, y, w, h = (width / media.width * v for v in spot)
        edge = 0.25 * h
        rows, cols = (slice(max(0, int(at - edge)), int(at + long + edge) + 1) for at, long in ((y, h), (x, w)))
        out.append(_Track(_soft(cv2.cvtColor(frame.image[width], cv2.COLOR_BGR2GRAY))[rows, cols], frame.ms, cols.start, rows.start, (start, end), media.width / width))
    return out


def _written(reader: Reader, bgr: np.ndarray, near: list[float], part: str) -> list[float] | None:
    """The box of a part of a text, read anew in one picture: the page may have moved on since the line was read."""
    from .text import LINES, READ

    wanted = re.sub(r"\s", "", part).lower()
    lines = [cv2.boundingRect(corners) for corners in reader.find(bgr, min(1, LINES / min(bgr.shape[:2])))]
    lines = [(max(0, x), max(0, y), w, h) for x, y, w, h in lines]
    for x, y, w, h in sorted(lines, key=lambda line: abs(line[0] - near[0]) + abs(line[1] - near[1])):
        text, _, at = reader.read([bgr[y : y + h, x : x + w]], READ)[0]
        letters = [(sign, where) for sign, where in zip(text.lower(), at) if not sign.isspace()]
        if (first := "".join(sign for sign, _ in letters).find(wanted)) >= 0:
            a, b = letters[first][1], letters[first + len(wanted) - 1][1]
            spare = (b - a) / max(1, len(wanted) - 1)  # from the middle of a letter to its edge, and as much again
            return [x + max(0, a - spare) * w, y, min(1, b + spare) * w - max(0, a - spare) * w, h]
    return None


class _Track:
    """Looks for one thing in frame after frame: near where it was going, then larger or smaller, then anywhere."""

    def __init__(self, look: np.ndarray, begin: float, x: int, y: int, read: tuple[float, float], scale: float):
        self.first, self.begin, self.read, self.scale = look, begin, read, scale  # px of the video per px here
        self.found = [Place(begin, x, y, look.shape[1], look.shape[0])]  # in order of time

    def towards(self, way: int) -> _Track:
        self.way, self.look, self.tried = way, self.first, self.begin
        self.last = self.before = next(p for p in self.found if p.ms == self.begin)
        return self

    def see(self, ms: float, picture: np.ndarray) -> bool:
        """False once it is gone for good."""
        last, before, lost = self.last, self.before, abs(ms - self.last.ms)
        best, now = 0.0, last
        if lost < LOST:
            near = Place(ms, 2 * last.x - before.x, 2 * last.y - before.y, last.w**2 / before.w, last.h**2 / before.h)  # it goes on as it went
            reach = 12 + abs(last.x - before.x) + abs(last.y - before.y)
            best, now = self._near(picture, near, reach)
            if best < SURE:
                best, now = max([(best, now), *(found for by in ZOOMS if (found := self._near(picture, near, reach, by))[0] > SURE)])
        if best < ALIKE and (lost < LOST or abs(ms - self.tried) >= AGAIN):
            self.tried = ms
            best, now = self._anywhere(picture, last._replace(ms=ms))
        if best >= ALIKE:
            self.found.insert(len(self.found) if self.way > 0 else 0, now)
            self.last, self.before = now, last
            if abs(now.w / self.look.shape[1] - 1) > 0.1 and min(now.x, now.y) >= 0 and now.x + now.w < picture.shape[1] and now.y + now.h < picture.shape[0]:
                self.look = picture[round(now.y) : round(now.y + now.h), round(now.x) : round(now.x + now.w)]  # larger letters are not the small ones enlarged
            return True
        return lost < LOST or self.read[0] < ms < self.read[1]

    def _sized(self, place: Place) -> np.ndarray:
        size = round(place.w), round(place.h)
        return self.look if size == self.look.shape[::-1] else cv2.resize(self.look, size, interpolation=cv2.INTER_LINEAR)

    def _near(self, picture: np.ndarray, near: Place, reach: float, zoom: float = 1) -> tuple[float, Place]:
        """In a part of the picture. What is beyond its edge is left out of the comparison."""
        w, h = near.w * zoom, near.h * zoom
        reach += abs(zoom - 1) * near.w
        x, y = near.x + (near.w - w) / 2, near.y + (near.h - h) / 2
        look = self._sized(near._replace(w=w, h=h))
        (top, bottom), (left, right) = ((int(np.clip(-at, 0, size)), int(np.clip(side - at, 0, size))) for at, size, side in zip((y, x), look.shape, picture.shape))
        y0, x0 = (max(0, int(at + cut - reach)) for at, cut in ((y, top), (x, left)))
        part = picture[y0 : max(0, int(y + bottom + reach) + 1), x0 : max(0, int(x + right + reach) + 1)]
        like, x, y = _fit(part, look[top:bottom, left:right])
        return like, Place(near.ms, x + x0 - left, y + y0 - top, w, h)

    def _anywhere(self, picture: np.ndarray, now: Place) -> tuple[float, Place]:
        """In the whole picture, and half out of it at each edge."""
        look = self._sized(now)
        h, w = look.shape
        up, aside = h // 2, w // 2
        tries = [(picture, look, 0, 0), (picture[:h], look[up:], 0, -up), (picture[-h:], look[: h - up], 0, picture.shape[0] - h)]
        tries += [(picture[:, :w], look[:, aside:], -aside, 0), (picture[:, -w:], look[:, : w - aside], picture.shape[1] - w, 0)]
        for part, piece, dx, dy in tries:
            like, x, y = _fit(part, piece)
            if like > SURE:
                return like, now._replace(x=x + dx, y=y + dy)
        return 0, now

    def places(self, media: Media) -> list[Place]:
        """Every frame from the first to the last time it is seen, in px of the video, and on to where it has left the picture if it was on its way."""
        rows = [Place(p.ms, *(self.scale * v for v in p[1:5])) for p in self.found]
        known, at = {round(p.ms) for p in rows}, [p.ms for p in rows]
        missed = [ms for ms in media.times if self.read[0] <= ms <= self.read[1] and round(ms) not in known]  # it was read there, so it is there
        held = [Place(float(ms), *(float(np.interp(ms, at, side)) for side in zip(*(p[1:5] for p in rows))), False) for ms in missed]
        before, after = (any(p.ms < at[0] for p in held), any(p.ms > at[-1] for p in held))
        return [*([] if before else self._on(rows, media, -1)[::-1]), *sorted([*rows, *held]), *([] if after else self._on(rows, media, 1))]

    @staticmethod
    def _on(rows: list[Place], media: Media, way: int) -> list[Place]:
        """Where it was before the first place in which it was found, or goes after the last."""
        last, before = rows[-1 if way > 0 else 0], rows[max(-4, -len(rows)) if way > 0 else min(3, len(rows) - 1)]
        speed = [(a - b) / (last.ms - before.ms) if last != before else 0 for a, b in ((last.x, before.x), (last.y, before.y))]
        out = []
        for ms in way * np.arange(1, 1 + LOST / media.frame_ms) * media.frame_ms:
            place = last._replace(ms=last.ms + ms, x=last.x + speed[0] * ms, y=last.y + speed[1] * ms)
            if not (-place.w < place.x < media.width and -place.h < place.y < media.height):
                return out  # it has left
            if 0 <= place.ms < media.duration_ms:
                out.append(place)
        return [place for place in out if abs(place.ms - last.ms) <= SPARE]


def _fit(picture: np.ndarray, look: np.ndarray) -> tuple[float, int, int]:
    """Where a piece fits best, and how well, 0 to 1. A text whose colours have turned round, as in a page that goes dark or a row that is chosen, is the same text."""
    if min(look.shape) < 4 or look.shape[0] > picture.shape[0] or look.shape[1] > picture.shape[1] or look.std() < 2:
        return 0, 0, 0
    least, like, turned, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(picture, look, cv2.TM_CCOEFF_NORMED))
    return (-least, *turned) if -least > like else (like, x, y)


def unseen(places: list[Place]) -> list[tuple[float, float]]:
    """From when to when a thing could not be followed, where that is long enough to be looked at."""
    runs = [list(run) for seen, run in groupby(places, key=lambda p: p.seen) if not seen]
    return [(run[0].ms, run[-1].ms) for run in runs if run[-1].ms - run[0].ms >= AGAIN]


def same(one: list[Place], two: list[Place]) -> bool:
    """Whether two things are one that was read twice."""
    there = {round(p.ms): p for p in one}
    both = [(there[round(p.ms)], p) for p in two if round(p.ms) in there]
    return len(both) > 0.5 * min(len(one), len(two)) and bool(np.median([abs(a.x - b.x) + abs(a.y - b.y) for a, b in both]) < 12)


class Covered:
    """A video whose frames come with these places blurred, so that nothing can be worked out from what is left."""

    def __init__(self, media: Media, covers: list[list[Place]]):
        self.media, self.paths = media, []
        for places in covers:
            spare = max(8, 0.3 * max(p.h for p in places))
            w, h = (max(sizes) + 2 * spare for sizes in ([p.w for p in places], [p.h for p in places]))
            self.paths.append((w, h, *np.array([(p.ms, p.x + p.w / 2, p.y + p.h / 2) for p in places]).T))

    def __getattr__(self, name: str):
        return getattr(self.media, name)

    def frames(self, *args, **more) -> Iterator:
        for frame in self.media.frames(*args, **more):
            image = frame.image.copy()
            high, wide = image.shape[0] * 2 // 3, image.shape[1]
            for w, h, ms, x, y in self.paths:
                if ms[0] - SPARE <= frame.ms <= ms[-1] + SPARE:
                    left, top = np.interp(frame.ms, ms, x) - w / 2, np.interp(frame.ms, ms, y) - h / 2
                    for plane, part in ((image[:high], 1), *((half, 2) for half in image[high:].reshape(2, high // 2, wide // 2))):  # the colours have half the size
                        _blur(plane[max(0, int(top / part)) : max(0, int((top + h) / part) + 1), max(0, int(left / part)) : max(0, int((left + w) / part) + 1)])
            yield frame._replace(image=image)


def _blur(part: np.ndarray) -> None:
    if part.size:
        h, w = part.shape
        few = cv2.resize(part, (max(2, round(w / h / 2)), 2), interpolation=cv2.INTER_AREA)
        part[:] = cv2.resize(few, (w, h), interpolation=cv2.INTER_LINEAR)


def save(media: Media, covers: list[list[Place]], mute: list[tuple[float, float]], path: Path, pack: Path) -> None:
    """A new video, or recording, in which these places are blurred and these stretches are silent, and that carries nothing else."""
    from .export import frame, rates
    from .film import FILMS, HERTZ, SOUNDS, Track, film, new

    sound = np.array(media.audio(HERTZ, 2)) if mute else media.audio(HERTZ, 2)
    for start, end in mute:
        sound[max(0, round((start - SPARE) * HERTZ / 1000)) : round((end + SPARE) * HERTZ / 1000)] = 0
    if not media.has_picture:
        with new(path, SOUNDS, pack) as part, av.open(str(part), "w") as box:
            track = Track(box, SOUNDS[path.suffix.lower()])
            track.add(sound)
            track.end()
        return
    rate = rates(media.fps, media.times)[0]
    count, step = max(frame(media.times[-1], rate) + 1, frame(media.duration_ms, rate)), round(5 * rate)
    parts = [(a, min(a + step, count)) for a in range(0, count, step)]
    place = lambda n: round(n * HERTZ / rate)
    with new(path, FILMS, pack) as part:
        film(Covered(media, covers), rate, parts, (sound[place(a) : place(b)] for a, b in parts), part)
