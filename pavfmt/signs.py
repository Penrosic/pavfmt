"""The page of signs: lettering that is too small on the pages of frames, doubtful or not read at all, cut out of its sharpest frame and enlarged, each sign once.

A reader makes out more from the letters as they look than from a text that was misread, and a sign takes a tenth of the room of its frame.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from math import ceil
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import text
from .brief import clock
from .sheets import CUT, DARK, READABLE, TILE, font, write

WIDE, MOST = 39 * TILE, 600  # px across, and tokens of a page at the most
LINE, TALL, GROWS = 21, 12, 3  # px that a line gets, tiles that a sign is high at the most, and how far it is enlarged
SURE = 0.97  # a text below it is misread so often that its letters are shown
FAINT = 9  # px: lower lines stay unreadable when they are enlarged
NOTE = 12  # px of the times


class Sign(NamedTuple):
    start: float
    end: float
    ms: float  # the frame it is cut from
    box: tuple[float, float, float, float]  # left, top, right, bottom, with what is shown around it
    tall: float  # px of a line
    conf: float
    text: str = ""  # as far as it was read


def _together(boxes: np.ndarray, tall: list[float]) -> list[list[int]]:
    """Lines that make one sign: beside each other in a row, or one under the other, and about as high."""
    groups = [{n} for n in range(len(boxes))]
    for n, (ax, ay, aX, aY) in enumerate(boxes):
        for k, (bx, by, bX, bY) in enumerate(boxes[:n]):
            h = min(tall[n], tall[k])
            row = min(aY, bY) - max(ay, by) > 0.5 * h and max(ax, bx) - min(aX, bX) < 1.2 * h
            under = -0.4 * h < max(ay, by) - min(aY, bY) < 0.9 * h and min(aX, bX) - max(ax, bx) > 0.3 * min(aX - ax, bX - bx)
            if (row or under) and max(tall[n], tall[k]) < 1.7 * h and groups[n] is not groups[k]:
                groups[n] |= groups[k]
                for m in groups[k]:
                    groups[m] = groups[n]
    return [sorted(g) for g in {id(g): g for g in groups}.values()]


def signs(timeline: dict, start: float, end: float, scale: float) -> list[Sign]:
    """The signs of a stretch that `scale`, that of the pages of frames, makes too small, or whose text is doubtful. Captions that are sure stay words."""
    plain = lambda e: e["kind"] == "text" and e["conf"] >= SURE
    there = [e for e in timeline["events"] if e["track"] == "text" and e["kind"] in ("text", "gap") and {"box", "height"} <= e["data"].keys() and e["start"] < end and e["end"] > start]
    there = [e for e in there if not (plain(e) and e["data"].get("role") == "caption")]
    left = np.array([not plain(e) or e["data"]["height"] * scale < READABLE for e in there], bool)
    # Each box is true in the frame it was read in, and that of a laid-on text as long as it stands: print in the scene moves with the camera.
    read = np.array([e["data"].get("best", e["start"]) for e in there], float)
    rests = np.array([e["data"].get("role", "scene") != "scene" and "path" not in e["data"] for e in there], bool)
    true = (read[:, None] == read) | rests & (read[:, None] >= [e["start"] for e in there]) & (read[:, None] < [e["end"] for e in there])
    found = []
    while left.any():
        most = np.where(left, true[:, left].sum(1), -1).argmax()  # its frame holds most of them
        here, ms = np.flatnonzero(true[most]), float(read[most])
        boxes = np.array([(x, y, x + w, y + h) for x, y, w, h in (there[n]["data"]["box"] for n in here)], float)
        tall = [there[n]["data"]["height"] for n in here]
        for group in _together(boxes, tall):
            mine = [there[here[k]] for k in group if left[here[k]]]
            if mine:
                sure, line = min(e["conf"] for e in mine), float(np.median([tall[k] for k in group]))
                # what was read of a doubtful one, or of print in the scene, may be a piece of it
                aside, above = (2.5 * line, 1.2 * line) if sure < SURE or not rests[here[group]].all() else (0.35 * line,) * 2
                inner = (*boxes[group, :2].min(0).tolist(), *boxes[group, 2:].max(0).tolist())
                words = " ".join(there[here[k]]["data"].get("text", "") for k in group)
                found.append((inner, Sign(min(e["start"] for e in mine), max(e["end"] for e in mine), ms, tuple(v + d for v, d in zip(inner, (-aside, -above, aside, above))), line, sure, words)))
        left[here] = False
    shown: list[Sign] = []
    for inner, sign in sorted(found, key=lambda f: f[0][1] - f[0][3]):  # a line that is seen beside a larger sign needs no place of its own
        if not any(s.ms == sign.ms and s.box[0] <= inner[0] and s.box[1] <= inner[1] and s.box[2] >= inner[2] and s.box[3] >= inner[3] for s in shown):
            shown.append(sign)
    return sorted(shown)


def unread(reader: text.Reader, frame: np.ndarray, ms: float, timeline: dict, scale: float) -> list[Sign]:
    """Print in a frame that no text tells, because nobody could read it well enough, and that `scale` makes too small for the page of frames."""
    by = min(1.0, text.LINES / min(frame.shape[:2]))
    bgr = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), None, fx=by, fy=by, interpolation=cv2.INTER_AREA)
    lines = [text._upright(bgr, corners) for corners in reader.find(bgr, min(1.0, max(0.5, text.SIDE / max(bgr.shape[:2]))))]
    near = [e for e in timeline["events"] if e["kind"] == "text" and "box" in e["data"] and e["start"] - 500 <= ms <= e["end"] + 500]
    at = [e["data"]["box"] for e in near if e["data"].get("role", "scene") != "scene" and "path" not in e["data"] or abs(ms - e["data"].get("best", e["start"])) < 100]
    kept = []
    for (words, sure, _), (crop, box) in zip(reader.read([crop for crop, _ in lines], text.DRAFT) if lines else [], lines):
        x, y, right, bottom = box / by
        high, letters = min(crop.shape[:2]), sum(map(str.isalnum, words))
        if high < FAINT or high / by * scale >= READABLE or not letters or sure < (0.3 if letters > 2 else 0.6):
            continue
        covered = any(min(right, a + w) - max(x, a) > 0.5 * (right - x) and min(bottom, b + h) - max(y, b) > 0.5 * (bottom - y) for a, b, w, h in at)
        if not covered and not any(_alike(words, e["data"]["text"], 0.6) for e in near):
            kept.append(((x, y, right, bottom), high / by, words, sure))
    if not kept:
        return []
    boxes, tall, read, conf = zip(*kept)
    found = []
    for group in _together(np.array(boxes), tall):
        line, words = float(np.median([tall[n] for n in group])), " ".join(read[n] for n in group)
        if max(conf[n] for n in group) >= 0.5 and sum(map(str.isalnum, words)) >= 3:  # texture often looks like a letter or two
            x, y, right, bottom = np.array([boxes[n] for n in group]).T
            around = (float(x.min() - line), float(y.min() - 0.6 * line), float(right.max() + line), float(bottom.max() + 0.6 * line))
            found.append(Sign(ms, ms, ms, around, line, float(np.mean([conf[n] for n in group])), words))
    return found


def _alike(one: str, two: str, least: float) -> bool:
    one, two = (re.sub(r"[\W_]+", "", t).lower() for t in (one, two))
    less, more = sorted((one, two), key=len)
    return len(less) > 3 and (less in more or SequenceMatcher(None, one, two, autojunk=False).ratio() >= least)


def meet(seen: list[tuple[Sign, np.ndarray]], sign: Sign, picture: np.ndarray, before: float) -> None:
    """Adds unread print to what was `seen`, or lengthens that of the frame `before`: the better read picture of the two stays."""
    for n, (old, shown) in enumerate(seen):
        if old.end == before and _alike(old.text, sign.text, 0.6):
            best, kept = (sign, picture) if sign.conf > old.conf else (old, shown)
            seen[n] = best._replace(start=old.start, end=sign.end), kept
            return
    seen.append((sign, picture))


def cut(frame: np.ndarray, sign: Sign) -> np.ndarray:
    """The sign, each line about `LINE` px high."""
    high, wide = frame.shape[:2]
    x, y, right, bottom = map(round, sign.box)
    part = frame[max(0, y) : min(high, bottom), max(0, x) : min(wide, right)]
    if not part.size:
        return part
    by = min(GROWS, LINE / sign.tall, (WIDE - 110) / part.shape[1], (TALL * TILE - 2) / part.shape[0])
    return cv2.resize(part, None, fx=by, fy=by, interpolation=cv2.INTER_AREA if by < 1 else cv2.INTER_CUBIC)


class _Piece(NamedTuple):
    sign: Sign
    picture: np.ndarray
    times: str
    high: int  # tiles
    worth: float
    ink: np.ndarray  # small, grey, of one strength: two are as alike as their product is near 1


def _piece(sign: Sign, picture: np.ndarray) -> _Piece:
    ink = cv2.resize(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY), (96, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    ink -= ink.mean()
    worth = (0.3 + sign.conf) * min(15, sum(map(str.isalnum, sign.text)) or 8) * min(sign.tall, 20) / picture.size**0.5  # many letters in little room, not icons and blurs
    return _Piece(sign, picture, clock(sign.start) + f"-{clock(sign.end)}" * (sign.end > sign.start), ceil((picture.shape[0] + 1) / TILE), worth, ink / max(float(np.linalg.norm(ink)), 1e-6))


def _same(a: _Piece, b: _Piece) -> bool:
    """One sign that is seen again. Two that look alike may hold other numbers, or two captions of one length."""
    if re.findall(r"\d", a.sign.text) == re.findall(r"\d", b.sign.text) and _alike(a.sign.text, b.sign.text, 0.85) and len(a.sign.text) == len(b.sign.text):
        return True
    shape = lambda p: p.picture.shape[1] / p.picture.shape[0]
    if not 0.8 < shape(a) / shape(b) < 1.25 or a.ink @ b.ink < 0.8:
        return False
    one, two = a.sign.text, b.sign.text
    return not (one and two) or re.findall(r"\d", one) == re.findall(r"\d", two) and SequenceMatcher(None, one, two, autojunk=False).ratio() >= 0.5


def board(pieces: list[tuple[Sign, np.ndarray]], most: int = MOST) -> Image.Image | None:
    """The signs on one page, in yellow from when to when each stands. Those that come again are shown once; what does not fit is left out, the least readable first."""
    shown: list[_Piece] = []
    for sign, picture in sorted(pieces, key=lambda p: p[0].start):
        if picture.size and min(picture.shape[:2]) >= 6:
            piece = _piece(sign, picture)
            shown += [piece] * (not any(_same(piece, old) for old in shown))
    shown.sort(key=lambda p: -p.worth)
    count, more = 0, len(shown)
    while count < more:
        half = (count + more + 1) // 2
        count, more = (half, more) if _shelves(shown[:half])[1] * (WIDE // TILE) <= most else (count, half - 1)
    if not count:
        return None
    spots, high = _shelves(shown[:count])
    page = Image.new("RGB", (WIDE, high * TILE), DARK)
    draw = ImageDraw.Draw(page)
    for piece, x, y in spots:
        used = write(draw, (x, y * TILE + 7), piece.times, NOTE, CUT)
        page.paste(Image.fromarray(piece.picture), (x + int(used) + 4, y * TILE + 1))
    return page


def _shelves(shown: list[_Piece]) -> tuple[list[tuple[_Piece, int, int]], int]:
    """Where each goes, x in px and y in tiles: high ones first, low ones under each other beside them. And how many tiles high it all gets."""
    spots, shelves = [], []  # a shelf: top, tiles high, px used, columns of [x, width, tiles used]
    for piece in sorted(shown, key=lambda p: (-p.high, p.sign.start)):
        need, high = int(font(NOTE, piece.times).getlength(piece.times)) + piece.picture.shape[1] + 14, piece.high
        for top, tall, _, columns in shelves:
            if column := next((c for c in columns if c[1] >= need and tall - c[2] >= high), None):
                spots.append((piece, column[0], top + column[2]))
                column[2] += high
                break
        else:
            shelf = next((s for s in shelves if s[2] + need <= WIDE and s[1] >= high), None)
            if not shelf:
                shelves.append(shelf := [sum(s[1] for s in shelves), high, 0, []])
            spots.append((piece, shelf[2], shelf[0]))
            shelf[3].append([shelf[2], need, high])
            shelf[2] += need
    return spots, sum(s[1] for s in shelves)
