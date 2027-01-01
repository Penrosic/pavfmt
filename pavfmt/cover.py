"""Covering a part of the picture: where it is frame by frame, also while the page scrolls or zooms, and the ffmpeg command that blurs it."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import av
import cv2
import numpy as np

from .pack import typed

if TYPE_CHECKING:
    from collections.abc import Iterator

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
        rows = [Place(p.ms, *(self.scale * v for v in p[1:])) for p in self.found]
        return [*self._on(rows, media, -1)[::-1], *rows, *self._on(rows, media, 1)]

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
    """Where a piece fits best, and how well, 0 to 1."""
    if min(look.shape) < 4 or look.shape[0] > picture.shape[0] or look.shape[1] > picture.shape[1] or look.std() < 2:
        return 0, 0, 0
    _, like, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(picture, look, cv2.TM_CCOEFF_NORMED))
    return like, x, y


def same(one: list[Place], two: list[Place]) -> bool:
    """Whether two things are one that was read twice."""
    there = {round(p.ms): p for p in one}
    both = [(there[round(p.ms)], p) for p in two if round(p.ms) in there]
    return len(both) > 0.5 * min(len(one), len(two)) and bool(np.median([abs(a.x - b.x) + abs(a.y - b.y) for a, b in both]) < 12)


def command(media: Media, covers: list[list[Place]], mute: list[tuple[float, float]]) -> str:
    """The ffmpeg command that blurs these places so that nothing can be worked out from what is left, and silences these stretches."""
    with av.open(str(media.path)) as box:
        shift = media.origin / 1000 - (box.start_time or 0) / 1e6  # ffmpeg counts from the start of the file
    steps, now = [], "0:v"
    if covers and abs(media.stretch - 1) > 0.001:
        steps, now = [f"[0:v]scale={media.width}:{media.height},setsar=1[v]"], "v"
    for n, places in enumerate(covers):
        spare = max(8, 0.3 * max(p.h for p in places))
        w, h = (round(max(sizes) + 2 * spare) // 2 * 2 for sizes in ([p.w for p in places], [p.h for p in places]))
        w, h = min(w, media.width), min(h, media.height)
        corners = [(p.ms / 1000 + shift, p.x + p.w / 2 - w / 2, p.y + p.h / 2 - h / 2) for p in places]
        corners = _bends(corners)
        x, y = (_path([(row[0], row[axis]) for row in corners]) for axis in (1, 2))
        a, b = corners[0][0] - SPARE / 1000, corners[-1][0] + SPARE / 1000
        steps.append(f"[{now}]split[a{n}][b{n}];[b{n}]crop={w}:{h}:'{x}':'{y}',scale={max(2, round(w / h / 4) * 2)}:2:flags=area,scale={w}:{h}:flags=bilinear[c{n}]")
        steps.append(f"[a{n}][c{n}]overlay=x='{x}':y='{y}':enable='between(t,{max(0, a):.2f},{b:.2f})'[v{n}]")
        now = f"v{n}"
    picture = f' -filter_complex "{";".join(steps)}" -map "[{now}]" -map 0:a?' if covers else " -c:v copy"
    sound = ' -af "' + ",".join(f"volume=0:enable='between(t,{a / 1000 + shift:.2f},{b / 1000 + shift:.2f})'" for a, b in mute) + '"' if mute else " -c:a copy" if media.has_audio else ""
    path = media.path.resolve()
    if path.drive == Path.cwd().drive:
        path = Path(os.path.relpath(path))
    return f'ffmpeg -i {typed(path)}{picture}{sound} {typed(path.with_name(path.stem + "-covered" + path.suffix))}'


def _bends(rows: list[tuple[float, float, float]], off: float = 2) -> list[tuple[float, float, float]]:
    """The corners of a path: between them it runs straight and evenly, to within `off` px."""
    if len(rows) < 3:
        return rows
    (t0, *one), (t1, *two) = rows[0], rows[-1]
    apart = [max(abs(at - a - (b - a) * (t - t0) / (t1 - t0)) for at, a, b in zip(row, one, two)) for t, *row in rows]
    k = int(np.argmax(apart))
    return [rows[0], rows[-1]] if apart[k] <= off else [*_bends(rows[: k + 1], off)[:-1], *_bends(rows[k:], off)]


def _path(rows: list[tuple[float, float]]) -> str:
    """A path as ffmpeg works it out from the time t."""
    parts = [f"{rows[0][1]:.0f}"]
    for (t0, a), (t1, b) in zip(rows, rows[1:]):
        if abs(b - a) >= 1:
            parts.append(f"{b - a:+.0f}*clip((t-{t0:.3f})/{t1 - t0:.3f},0,1)")
    return "".join(parts)
