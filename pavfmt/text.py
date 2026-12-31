"""Words on screen: what they say, where, how they look, and the exact frame each one arrives and leaves.

Letters are strong thin strokes. Frames are read only when strokes come or go, then every line is followed back and
forth from the frame it was read in by comparing its pixels, which gives times exact to the frame.
"""

from __future__ import annotations

import re
from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from functools import cache, cached_property

import cv2
import numpy as np
import yaml

from . import models
from .core import Event, Job
from .media import Frame, Media
from .scan import warp

DETECT = "PaddlePaddle/PP-OCRv6_tiny_det_onnx", "2ba1506c0380b8f0b03dd142459aac66d4421f6c"
DRAFT = "PaddlePaddle/PP-OCRv6_tiny_rec_onnx", "2612ab37152ae0a677521bae4e1e3d4fb4cf7c30"
READ = "PaddlePaddle/PP-OCRv6_small_rec_onnx", "b8f84f0b80c529de40b4fbb3544b84fa7233a513"
READ_HINDI = "PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx", "251aec19e36739540d35e2cc943f6aa7503b98e5"
THREADS = 2  # four are a third faster and cost a third more CPU
SIDE = 960  # longest side the line finder sees, or half size if that is more
GATE = 270  # short side strokes are compared at
FOLLOW = 540  # short side small lines are followed at. Letters of READABLE px or more in the scan's copies need no more
READABLE = 2.5
QUIET = 2.2  # largest change of a 15 px block between two frames that still leaves every letter as it was
SURE = 0.8
CROWD = 50  # lines read in one frame
LABELS = 100  # small interface texts told for a minute of video
FULL = 15  # small lines on screen from which on only what stays and reads well is kept
WIDE = "\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff"  # scripts written without spaces: each sign counts as a word
WORD = re.compile(rf"[{WIDE}]|[^\s{WIDE}]+")


@dataclass
class Line:
    """One line of text as read in one frame. Boxes are x0, y0, x1, y1 in source pixels."""

    frame: int
    box: np.ndarray
    text: str
    conf: float
    at: list[float]  # x of each letter's middle
    ink: np.ndarray  # grey letters 32 px high, to recognise the same picture again
    crop: np.ndarray  # what the reader saw, 48 px high
    edge: tuple[float, float]  # x where the crop starts and ends
    tilt: float = field(default=0, kw_only=True)  # degrees off level
    found: np.ndarray | None = field(default=None, kw_only=True)  # box as the finder gave it
    sign: np.ndarray | None = field(default=None, kw_only=True)
    colour: tuple[int, int, int] = (255, 255, 255)
    height: float = 0
    mask: np.ndarray | None = None  # letters 1, rest 0, over the box
    tints: list[tuple[int, int, int]] = field(default_factory=list)  # colour of each word
    bright: bool = True  # lighter than what is behind
    flat: float = 0  # how much the letters' brightness varies

    @property
    def tall(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def middle(self) -> np.ndarray:
        return (self.box[:2] + self.box[2:]) / 2

    def words(self) -> list[tuple[str, np.ndarray]]:
        """Each word with its box."""
        found = []
        for hit in WORD.finditer(self.text):
            a, b = hit.span()
            x0 = self.box[0] if a == 0 else (self.at[a - 1] + self.at[a]) / 2
            x1 = self.box[2] if b >= len(self.at) else (self.at[b - 1] + self.at[b]) / 2
            found.append((hit[0], np.array([x0, self.box[1], x1, self.box[3]])))
        return found


Reading = tuple[str, float, np.ndarray]  # text, confidence, middle of each letter as a share of the width


class Reader:
    warning = ""
    vain = 0  # lines the Hindi reader could not read either, in a row

    @cached_property
    def finder(self):
        return models.session(models.fetch(DETECT[0], "inference.onnx", DETECT[1]), THREADS)

    @staticmethod
    @cache
    def net(repo: str, revision: str):
        known = yaml.load(models.fetch(repo, "inference.yml", revision).read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        letters = ["", *map(str, known["PostProcess"]["character_dict"]), " "]
        return models.session(models.fetch(repo, "inference.onnx", revision), THREADS), letters

    def find(self, bgr: np.ndarray, ratio: float) -> list[np.ndarray]:
        """Corners of every line, clockwise from the top left, seen at `ratio` of full size."""
        h, w = bgr.shape[:2]
        size = [max(32, round(side * ratio / 32) * 32) for side in (w, h)]
        x = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        heat = self.finder.run(None, {self.finder.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0]
        shapes, _ = cv2.findContours((heat > 0.2).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for shape in shapes:
            centre, (bw, bh), angle = cv2.minAreaRect(shape)
            if min(bw, bh) < 3:
                continue
            x0, y0, sw, sh = cv2.boundingRect(shape)
            inside = np.zeros((sh, sw), np.uint8)
            cv2.drawContours(inside, [shape - [x0, y0]], -1, 1, -1)
            if cv2.mean(heat[y0 : y0 + sh, x0 : x0 + sw], inside)[0] < 0.45:
                continue
            grow = 1.4 * bw * bh / (bw + bh)
            corners = cv2.boxPoints((centre, (bw + grow, bh + grow), angle))
            corners = np.roll(corners, -int(corners.sum(1).argmin()), 0) * np.float32([w / size[0], h / size[1]])
            found.append(corners)
        return found

    def read(self, crops: list[np.ndarray], model: tuple[str, str]) -> list[Reading]:
        """Text, confidence and the middle of each letter as a share of the width."""
        net, letters = self.net(*model)
        widths = [max(48, min(3200, round(48 * c.shape[1] / c.shape[0]))) for c in crops]
        found: list = [None] * len(crops)
        order = np.argsort(widths)
        for part in (order[i : i + 6] for i in range(0, len(order), 6)):
            wide = max(160, *(widths[i] for i in part))
            x = np.zeros((len(part), 3, 48, wide), np.float32)
            for row, i in enumerate(part):
                x[row, :, :, : widths[i]] = (cv2.resize(crops[i], (widths[i], 48)).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)
            chances = net.run(None, {net.get_inputs()[0].name: x})[0]
            for row, i in enumerate(part):
                best, sure = chances[row].argmax(1), chances[row].max(1)
                keep = np.flatnonzero((best != 0) & np.append(True, best[1:] != best[:-1]))
                text = "".join(letters[k] for k in best[keep])
                at = (keep + 0.5) / len(best) * wide / widths[i]
                left = len(text) - len(text.lstrip())
                text = text.strip()
                found[i] = text, float(sure[keep].mean()) if len(keep) else 0.0, at[left : left + len(text)]
        return found


def run(job: Job) -> None:
    cv2.setNumThreads(THREADS)  # more only wait for each other on pictures this small
    reader = Reader()
    places = stroke_changes(job)
    moments = reading_frames(places.sum((1, 2)), job.media.frame_ms)
    tracks = link(job, look(job, reader, moments, places), moments)
    short = min(job.media.width, job.media.height)
    tracks = fair_copy(reader, thin_out(tracks, short, job.media.frame_ms), short)
    if reader.warning:
        job.warnings.append(reader.warning)
    follow(job, tracks)
    settle(tracks)
    events = group(job, tracks)
    roles(job, events)
    share_highlight(events)
    events = clocks(tidy(events, short), job, reader)
    room = round(LABELS * max(1, job.media.duration_ms / 60_000))
    small = sorted((e for e in events if e.data["role"] == "ui"), key=lambda e: -e.data["height"] * (e.end - e.start))
    if extra := {id(e) for e in small[room:]}:
        events = [e for e in events if id(e) not in extra]
        job.warnings.append(f"{len(extra)} small labels on crowded screens are left out: the largest and longest-lived {room} are kept.")
    explain(job, events)
    job.events += events
    if not events:
        job.absent.append(f"No text on screen: {len(moments)} frames were read, one after every change of strokes.")


# When to read


def _only(media: Media, wanted: list[int], width: int | None = None, fmt: str = "rgb24") -> Iterator[Frame]:
    """The frames asked for, in order, without decoding the stretches between key frames that hold none of them."""
    keys = np.searchsorted(media.times, media.keys - 0.01)
    group = np.searchsorted(keys, wanted, side="right")
    runs = [[wanted[0]]] if wanted else []
    for i, before, after in zip(wanted[1:], group, group[1:]):
        if after - before > 1:
            runs.append([])
        runs[-1].append(i)
    for run in runs:
        yield from media.frames(media.times[run[0]] - 0.02, media.times[run[-1]] + 0.02, width, fmt, set(run))


def _strokes(luma: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    bright = cv2.morphologyEx(luma, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(luma, cv2.MORPH_BLACKHAT, kernel)
    return cv2.threshold(cv2.max(bright, dark), 34, 1, cv2.THRESH_BINARY)[1]


def stroke_changes(job: Job) -> np.ndarray:
    """For each frame, the places that gained or lost strokes since the one before, camera movement aside."""
    media, scan = job.media, job.scan
    if scan.small is not None:
        pictures = enumerate(scan.small)
    else:
        width = round(media.width * min(1, GATE / min(media.width, media.height)))
        pictures = ((f.index, f.image) for f in media.frames(width=width, fmt="gray"))
    found, before, grow = None, None, np.ones((3, 3), np.uint8)
    for i, picture in pictures:
        h, w = picture.shape
        if found is None:
            found = np.zeros((len(media.times), h // 9, w // 9), bool)
        if before is not None and scan.change[i] < QUIET:
            continue
        now = _strokes(picture)
        wide = cv2.dilate(now, grow)
        if before is not None:
            step = scan.step[i] * (w / media.width, w / media.width, 1, 1)
            if np.abs(step[:2]).max() > 0.7 or abs(step[2]) > 0.003:
                before = [warp(b, step, cv2.BORDER_CONSTANT) for b in before]
            fresh = (now & (1 - before[1])) | (before[0] & (1 - wide))
            places = cv2.resize(np.float32(fresh), found.shape[:0:-1], interpolation=cv2.INTER_AREA) > 0.14
            if places.sum() >= 2:
                found[i] = places
        before = now, wide
    return found


def reading_frames(changes: np.ndarray, frame_ms: float) -> list[int]:
    """One frame for each stretch without a change, and one now and then where nothing ever holds still."""
    longest, least, wait = round(500 / frame_ms), max(2, round(65 / frame_ms)), max(2, round(50 / frame_ms))
    moved = np.flatnonzero(changes[1:] >= 2) + 1
    busy = longest * (1 if len(moved) > 0.5 * len(changes) else 3)  # in a screen recording what moves is read once it stops
    edges = [0, *moved, len(changes)]
    reads = []
    for a, b in zip(edges, edges[1:]):
        if b - a >= least:
            reads += [min(a + wait, b - 1), *range(a + wait + 4 * longest, b, 4 * longest)] + ([b - 1] if b - a > longest else [])
        elif not reads or a - reads[-1] >= busy:
            reads.append(a)
    return sorted({int(r) for r in reads})


# Reading


def look(job: Job, reader: Reader, moments: list[int], places: np.ndarray) -> dict[int, list[Line]]:
    """Every line in the frames asked for. After a full look only the parts whose strokes changed are looked at again,
    and a line that looks like one read before is not read again."""
    media, found = job.media, {}
    known: list[Line] = []
    read: dict[int, deque[Line]] = {}
    asked, whole = -1, -(10**9)
    picture = inside_bars(job, 0, media.duration_ms)
    for frame in _only(media, moments):
        bgr = frame.image[..., ::-1]
        areas = _areas(places[asked + 1 : frame.index + 1].any(0), known, bgr.shape)
        share = sum(np.prod(a[2:] - a[:2]) for a in areas) / np.prod(picture[2:] - picture[:2])
        patience = 4000 if areas else 1900  # a still picture is looked at whole once, in case a part was read half faded
        overdue = (frame.index - whole) * media.frame_ms > patience
        if overdue and whole >= 0 and job.scan.small is not None:
            # A periodic full read repairs a partial first look. Where the
            # screen held, existing line crops are still the same evidence.
            gap = cv2.absdiff(job.scan.small[whole], job.scan.small[frame.index])
            if cv2.countNonZero(cv2.threshold(gap, 8, 1, cv2.THRESH_BINARY)[1]) < gap.size * 0.01:
                changed = cv2.resize(gap, places.shape[:0:-1], interpolation=cv2.INTER_AREA) > 3
                areas = _areas(changed | places[asked + 1 : frame.index + 1].any(0), known, bgr.shape)
                overdue = False
                whole = frame.index
        if whole < 0 or share > 0.6 or overdue:
            areas, whole = [picture], frame.index
        asked = frame.index
        corners_here: list[np.ndarray] = []
        for k, area in enumerate(areas):
            more, areas[k] = _search(reader, bgr, area, picture, known)
            corners_here += [c for c in more if not any(_overlap(_bounds(c), _bounds(o)) > 0.5 for o in corners_here)]
        fresh, lines = [], [replace(k, frame=frame.index) for k in known if not any(_touch(k.box, a) for a in areas)]
        for corners in _worth_reading(corners_here, min(bgr.shape[:2])):
            crop, box = _upright(bgr, corners)
            tilt = float(np.degrees(np.arctan2(*(corners[1] - corners[0])[::-1])))
            ink = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (max(16, round(32 * crop.shape[1] / crop.shape[0])), 32))
            if twin := _seen_before(ink, box, known, read):
                move = np.tile((box[:2] + box[2:] - twin.found[:2] - twin.found[2:]) / 2, 2)
                if np.abs(move).max() < 3:
                    move = np.zeros(4)
                there = {"box": twin.box + move, "found": twin.found + move, "at": [x + move[0] for x in twin.at]}
                lines.append(replace(twin, frame=frame.index, ink=ink, edge=(twin.edge[0] + move[0], twin.edge[1] + move[0]), **there))
            else:
                fresh.append((crop, box, ink, tilt))
        for (crop, box, ink, tilt), (text, conf, at) in zip(fresh, _draft(reader, [f[0] for f in fresh])):
            seen = cv2.resize(crop, (max(48, round(48 * crop.shape[1] / crop.shape[0])), 48))
            letters_at = list(box[0] + at * (box[2] - box[0]))
            line = _measured(Line(frame.index, box, text, conf, letters_at, ink, seen, (box[0], box[2]), found=box, sign=_sign(ink), tilt=tilt), crop)
            read.setdefault(ink.shape[1] // 8, deque(maxlen=40)).append(line)
            lines.append(line)
        known = lines
        found[frame.index] = [line for line in lines if _believable(line)]
    return found


def _worth_reading(found: list[np.ndarray], short: int) -> list[np.ndarray]:
    """Charts and maps hold hundreds of tiny, often turned labels: texture, not text to read. In a crowd only lines of
    some size are read, and only a few turned ones."""
    if len(found) <= CROWD // 2:
        return found
    turned = np.abs([np.degrees(np.arctan2(*(c[1] - c[0])[::-1])) for c in found]) > 8
    tall = np.array([np.linalg.norm(c[3] - c[0]) for c in found])
    order = [k for k in np.lexsort((-tall, turned)) if tall[k] > 0.023 * short]
    level = sum(not turned[k] for k in order)
    return [found[i] for i in sorted(order[: min(CROWD, max(level, 8))])]


def _seen_before(ink: np.ndarray, box: np.ndarray, known: list[Line], read: dict[int, deque[Line]]) -> Line | None:
    here = next((k for k in known if _overlap(k.found, box) > 0.6 and _alike(k.ink, ink) > 0.9), None)
    if here:
        return here
    slot, sign = ink.shape[1] // 8, _sign(ink)
    for line in (x for k in (slot, slot - 1, slot + 1) for x in reversed(read.get(k, ()))):
        if float(line.sign @ sign) < 0.9 or abs(line.ink.shape[1] - ink.shape[1]) > 3:
            continue
        same_look = abs(line.found[3] - line.found[1] - box[3] + box[1]) < 3 and abs(float(line.ink.mean()) - float(ink.mean())) < 5
        if same_look and _alike(line.ink, ink) > 0.95:
            return line
    return None


def _sign(ink: np.ndarray) -> np.ndarray:
    """A few numbers that are close for pictures that are alike."""
    few = cv2.resize(ink, (16, 4), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    few -= few.mean()
    return few / (np.linalg.norm(few) + 1e-3)


def _bounds(corners: np.ndarray) -> np.ndarray:
    return np.array([*corners.min(0), *corners.max(0)])


def _search(reader: Reader, bgr: np.ndarray, area: np.ndarray, picture: np.ndarray, known: list[Line]) -> tuple[list[np.ndarray], np.ndarray]:
    """Lines in an area, which grows when one of them is cut off by its edge."""
    ratio = min(1, max(0.5, SIDE / max(bgr.shape)))
    for _ in range(3):
        if np.prod(area[2:] - area[:2]) == 0:
            return [], area
        found = [c + np.float32(area[:2]) for c in _joined(reader.find(bgr[area[1] : area[3], area[0] : area[2]], ratio))]
        wider = area.astype(float)
        for corners in found:
            tall = np.linalg.norm(corners[3] - corners[0])
            for k, reach in enumerate((*(corners.min(0) - area[:2]), *(area[2:] - corners.max(0)))):
                if reach < 0.35 * tall:
                    wider[k] += -3 * tall if k < 2 else 3 * tall
        wider = np.array([*np.maximum(wider[:2], picture[:2]), *np.minimum(wider[2:], picture[2:])]).astype(int)
        if (np.abs(wider - area) < 8).all():
            break
        area = _whole_lines(np.array([*np.minimum(wider[:2], area[:2]), *np.maximum(wider[2:], area[2:])]), known, bgr.shape)
    return found, area


def inside_bars(job: Job, start: float, end: float) -> np.ndarray:
    """The part of the frame that is picture and not plain bars, as x0, y0, x1, y1."""
    media = job.media
    a, b = np.searchsorted(media.times, (start, end))
    part = job.scan.luma[a : max(b, a + 1)]
    low, high = part.min(0).astype(int), part.max(0).astype(int)
    box = []
    for axis, side in ((0, media.width), (1, media.height)):
        busy = np.flatnonzero(high.max(axis) - low.min(axis) > 8)
        cell = side / part.shape[2 - axis]
        box.append((max(0, (busy[0] - 1) * cell), min(side, (busy[-1] + 2) * cell)) if len(busy) else (0, side))
    return np.array([box[0][0], box[1][0], box[0][1], box[1][1]]).round().astype(int)


def _joined(found: list[np.ndarray]) -> list[np.ndarray]:
    """Pieces of one line that the finder split, for instance where a word has another colour, put together again."""
    level = [c for c in found if abs(c[1][1] - c[0][1]) < 0.07 * abs(c[1][0] - c[0][0])]
    rest = [c for c in found if not any(c is x for x in level)]
    boxes: list[np.ndarray] = []
    for box in sorted((np.array([*c.min(0), *c.max(0)]) for c in level), key=lambda b: b[0]):
        tall = box[3] - box[1]
        for k, left in enumerate(boxes):
            other = left[3] - left[1]
            shared = min(left[3], box[3]) - max(left[1], box[1])
            if shared > 0.7 * max(tall, other) and -0.5 * tall < box[0] - left[2] < 0.3 * tall:
                boxes[k] = np.array([*np.minimum(left[:2], box[:2]), *np.maximum(left[2:], box[2:])])
                break
        else:
            boxes.append(box)
    return rest + [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) for x0, y0, x1, y1 in boxes]


def _areas(places: np.ndarray, known: list[Line], shape: tuple[int, ...]) -> list[np.ndarray]:
    """The parts to look at again: each group of changed places, with room for the rest of the line, whole lines only."""
    cell = np.array([shape[1] / places.shape[1], shape[0] / places.shape[0]])
    near = cv2.dilate(places.astype(np.uint8), np.ones((3, 7), np.uint8))
    areas: list[np.ndarray] = []
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(near)[2][1:]:
        rows, cols = np.nonzero(places[y : y + h, x : x + w])
        box = np.array([*(x + cols.min(), y + rows.min()) * cell, *(x + cols.max() + 1, y + rows.max() + 1) * cell])
        room = 0.04 * min(shape[:2])
        area = _whole_lines(box + (-2 * room, -room, 2 * room, room), known, shape)
        while (hit := next((a for a in areas if _touch(a, area)), None)) is not None:
            areas = [a for a in areas if a is not hit]
            area = np.array([*np.minimum(area[:2], hit[:2]), *np.maximum(area[2:], hit[2:])])
        areas.append(area)
    return areas


def _whole_lines(area: np.ndarray, known: list[Line], shape: tuple[int, ...]) -> np.ndarray:
    for line in known + known:
        if _touch(line.box, area):
            area = np.array([*np.minimum(area[:2], line.box[:2] - 0.3 * line.tall), *np.maximum(area[2:], line.box[2:] + 0.3 * line.tall)])
    return np.array([*np.floor(area[:2]).clip(0), *np.minimum(np.ceil(area[2:]), shape[1::-1])]).astype(int)


def _touch(a: np.ndarray, b: np.ndarray) -> bool:
    return bool((np.minimum(a[2:], b[2:]) > np.maximum(a[:2], b[:2])).all())


def _draft(reader: Reader, crops: list[np.ndarray]) -> list[Reading]:
    """A quick reading, good enough to follow a text. The few largest that make no sense get the better readers."""
    found = reader.read(crops, DRAFT) if crops else []
    lost = [i for i, (_, conf, _) in enumerate(found) if conf < 0.6 and crops[i].shape[1] > 1.3 * crops[i].shape[0]]
    lost = sorted(lost, key=lambda i: -crops[i].shape[0])[: 3 if len(crops) <= CROWD // 2 else 0]
    for i, better in zip(lost, _fair(reader, [crops[i] for i in lost])):
        if better[1] > found[i][1]:
            found[i] = better
    return found


def _fair(reader: Reader, crops: list[np.ndarray]) -> list[Reading]:
    """The best reading there is. After a dozen lines in vain, the Hindi reader is kept for large letters."""
    found = reader.read(crops, READ) if crops else []
    lost = [i for i, (_, conf, _) in enumerate(found) if conf < 0.7 and crops[i].shape[1] > 1.3 * crops[i].shape[0]]
    if reader.vain >= 12:
        lost = [i for i in lost if crops[i].shape[0] > 45]
    if reader.warning or not lost:
        return found
    try:
        other_readings = reader.read([crops[i] for i in lost], READ_HINDI)
    except models.Unavailable as error:
        reader.warning = f"Could not check uncertain print in Devanagari: {error}"
        return found
    for i, other in zip(lost, other_readings):
        reader.vain += 1
        if other[1] > max(0.85, found[i][1]):
            found[i], reader.vain = other, 0
    return found


def thin_out(tracks: list[Track], short: int, frame_ms: float) -> list[Track]:
    """Where a screen is full of small print, keep what was read well and stayed."""
    small = [t for t in tracks if t.full.height < 0.03 * short]
    kept = []
    for track in tracks:
        track.crowd = sum(o.lines[0].frame <= track.lines[0].frame < o.after for o in small)
        line = track.full
        flits = (track.after - track.lines[0].frame) * frame_ms < 400
        if track.crowd > FULL and line.height < 0.03 * short and (line.conf < 0.9 or flits):
            continue
        kept.append(track)
    return kept


def _settled(line: Line, short: int) -> bool:
    """Whether the quick reader is good enough here: sure, and with its spaces in place."""
    return line.conf > (0.99 if line.height > 0.02 * short else 0.94) and (" " in line.text or len(line.text) < 5)


def fair_copy(reader: Reader, tracks: list[Track], short: int) -> list[Track]:
    """Read each text once more with the better model, and drop what stays in doubt."""
    kept, drafts = [], [t.full for t in tracks]
    open_ = [d for t, d in zip(tracks, drafts) if not _settled(d, short) and not (t.crowd > FULL and d.height < 0.03 * short)]
    better = dict(zip(map(id, open_), _fair(reader, [d.crop for d in open_])))
    for track, line in zip(tracks, drafts):
        edge = np.subtract(line.at, line.edge[0]) / max(line.edge[1] - line.edge[0], 1)
        text, conf, at = better.get(id(line)) or (line.text, line.conf, edge)
        agree = SequenceMatcher(None, _plain(text), _plain(line.text)).ratio()
        votes = [SequenceMatcher(None, _plain(x.text), _plain(line.text)).ratio() for x in track.lines if len(x.text) >= 0.8 * len(line.text)]
        if conf >= line.conf - 0.05 and text:
            line.text, line.conf, line.at = text, conf, list(line.edge[0] + at * (line.edge[1] - line.edge[0]))
        line.conf *= min(1, 0.3 + 0.75 * agree) * min(1, 0.4 + 0.65 * float(np.mean(votes)))
        track.best = _spaced(line)
        if bare := line.text.strip(" ■█▌▮•●"):  # a typing cursor or a bullet is not a letter
            start = line.text.index(bare)
            line.text, line.at = bare, line.at[start : start + len(bare)]
        line.text = re.sub(r"(?<=\w)[·•](?=\w)", " ", line.text)  # the gap between outlined words
        letters = sum(c.isalnum() for c in line.text)
        big = line.height > 0.04 * short
        if line.conf > (SURE if letters > 7 else 0.95) or (line.conf > 0.6 and (letters > 7 or big)) and (big or line.conf > 0.7):
            kept.append(track)
    _name_or_ai([t.full for t in kept])
    return kept


def _name_or_ai(lines: list[Line]) -> None:
    """In most sans-serif faces "AI" and "Al" look the same. Where the last letter stands above the A it is an l."""
    open_ = []
    for line in lines:
        for hit in re.finditer(r"\bAl\b", line.text):
            k = hit.start()
            taller = False
            if line.mask is not None and len(line.at) == len(line.text):
                x = (np.array(line.at[k : k + 2]) - line.box[0]).astype(int)
                reach = max(1, int(0.12 * line.height))
                tops = [np.flatnonzero(line.mask[:, max(0, c - r) : c + r + 1].any(1))[:1] for c, r in zip(x, (3 * reach, reach))]
                taller = all(len(t) for t in tops) and tops[0][0] - tops[1][0] > max(1.5, 0.025 * line.height)
            if not taller:
                line.text = line.text[: k + 1] + "I" + line.text[k + 2 :]
                if re.match(r"\s+[A-Z][a-z]", line.text[k + 2 :]):
                    open_.append(line)
    if not any(re.search(r"\bAI\b(?!\s+[A-Z][a-z])", line.text) for line in lines):
        for line in open_:
            line.conf = min(line.conf, 0.75)


def _spaced(line: Line) -> Line:
    """Put back the spaces the reader dropped, where the ink has a gap much wider than between letters."""
    if line.mask is None or len(line.text) < 4 or len(line.at) != len(line.text):
        return line
    blank = ~line.mask.any(0)
    gaps = []
    for a, b in zip(line.at, line.at[1:]):
        run = best = 0
        for empty in blank[max(0, int(a - line.box[0])) : max(0, int(b - line.box[0])) + 1]:
            run = run + 1 if empty else 0
            best = max(best, run)
        gaps.append(best)
    wide = max(0.22 * line.height, 3 * float(np.median(gaps)))
    text, at = line.text[0], [line.at[0]]
    for i, gap in enumerate(gaps):
        if gap > wide and line.text[i].isalnum() and line.text[i + 1].isalnum():
            text += " "
            at.append((line.at[i] + line.at[i + 1]) / 2)
        text += line.text[i + 1]
        at.append(line.at[i + 1])
    line.text, line.at = text, at
    return line


def _believable(line: Line) -> bool:
    letters = sum(c.isalnum() for c in line.text)
    if letters < 3:  # texture often looks like a letter or two
        return letters > 0 and line.conf > 0.95 and line.flat < 8 and line.height > 0.35 * line.tall
    return line.conf >= 0.6


def _upright(bgr: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The line turned level, and its box."""
    h, w = bgr.shape[:2]
    x0, y0 = np.floor(corners.min(0)).clip(0, (w - 2, h - 2))
    x1, y1 = np.ceil(corners.max(0)).clip((x0 + 2, y0 + 2), (w, h))
    box = np.array([x0, y0, x1, y1])
    along = corners[1] - corners[0]
    if abs(np.degrees(np.arctan2(along[1], along[0]))) < 4:
        return bgr[int(y0) : int(y1), int(x0) : int(x1)], box
    wide, tall = max(2, int(np.linalg.norm(along))), max(2, int(np.linalg.norm(corners[3] - corners[0])))
    target = np.float32([[0, 0], [wide, 0], [wide, tall], [0, tall]])
    return cv2.warpPerspective(bgr, cv2.getPerspectiveTransform(corners.astype(np.float32), target), (wide, tall)), box


def _measured(line: Line, crop: np.ndarray) -> Line:
    """Fit the box to the ink, and take the letters' colour and height."""
    if crop.shape[0] > 90 and crop.shape[1] == round(line.box[2] - line.box[0]):  # large letters need no more than this
        half = _measured(replace(line, box=line.box / 2, at=[x / 2 for x in line.at]), cv2.resize(crop, (crop.shape[1] // 2, crop.shape[0] // 2), interpolation=cv2.INTER_AREA))
        if half.mask is None:
            return replace(half, box=line.box, at=line.at, height=2 * half.height)
        mask = cv2.resize(half.mask, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        return replace(half, box=half.box * 2, at=line.at, height=2 * half.height, mask=mask)
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    reach = max(3, int(grey.shape[0] * 0.45) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (reach, reach))
    edge = cv2.copyMakeBorder(grey, reach, reach, reach, reach, cv2.BORDER_REPLICATE)
    sides = [cv2.morphologyEx(edge, op, kernel)[reach:-reach, reach:-reach] for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT)]
    masks = [(side > max(20, 0.5 * np.percentile(side, 95))).astype(np.uint8) for side in sides]
    near = np.ones((3, 3), np.uint8)
    rims = [cv2.dilate(m, near) & (1 - m) for m in masks]
    # An outline touches the picture on one side and the letter on the other, a letter touches only its outline.
    held = [(rims[i] & masks[1 - i]).sum() / max(rims[i].sum(), 1) for i in (0, 1)]
    power = [float((side * mask).sum()) for side, mask in zip(sides, masks)]
    rim = np.concatenate([crop[:2].reshape(-1, 3), crop[-2:].reshape(-1, 3)])
    apart = [float(np.abs(np.median(crop[m > 0], 0) - np.median(rim, 0)).max()) if m.any() else 0.0 for m in masks]
    flat = [float(np.abs(grey[m > 0] - np.median(grey[m > 0])).mean()) if m.any() else 99 for m in masks]
    if min(apart) < 40 and max(apart) > 1.8 * min(apart) + 20:
        best = int(apart[1] > apart[0])  # one side has the colour of what surrounds the line
    elif min(power) > 0.3 * max(power):  # letters with an outline: light inside dark, unless all signs say otherwise
        best = int(held[1] > held[0] + 0.2 and flat[1] < 0.5 * flat[0])
    else:
        best = int(power[1] > power[0])
    solid, line.bright = masks[best] > 0, best == 0
    rows, cols = np.flatnonzero(solid.mean(1) > 0.006), np.flatnonzero(solid.any(0))
    if len(rows) < 3 or len(cols) < 2:
        line.height = line.tall / 1.5
        return line
    core = sides[best] >= 0.8 * np.percentile(sides[best][solid], 90)  # past the soft rim of each stroke
    line.colour = tuple(int(c) for c in np.median(crop[core], axis=0)[::-1])
    line.flat = float(np.abs(grey[core] - np.median(grey[core])).mean())
    above = any(c.isupper() or c.isdigit() or c in "bdfhijklt&!?@#%/()" for c in line.text)
    below = any(c in "gjpqy@(),;/" for c in line.text)
    line.height = float((rows[-1] - rows[0] + 1) / ((1 if above else 0.74) + (0.27 if below else 0)))
    if crop.shape[1] == round(line.box[2] - line.box[0]):
        x, y = line.box[:2]
        for _, word in line.words():
            part = slice(max(0, int(word[0] - x)), max(1, int(word[2] - x)))
            own = core[:, part]
            line.tints.append(tuple(int(c) for c in np.median(crop[:, part][own], axis=0)[::-1]) if own.any() else line.colour)
        line.box = np.array([x + cols[0], y + rows[0], x + cols[-1] + 1, y + rows[-1] + 1])
        line.mask = solid[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].astype(np.uint8)
    return line


def _alike(one: np.ndarray, two: np.ndarray) -> float:
    """Likeness of the least alike stretch of two lines, so one changed digit in a long line counts."""
    if abs(one.shape[1] - two.shape[1]) > 0.08 * one.shape[1] + 6:
        return 0.0
    two = cv2.copyMakeBorder(two, 3, 3, 6, 6 + max(0, one.shape[1] - two.shape[1]), cv2.BORDER_REPLICATE)
    x, y = cv2.minMaxLoc(cv2.matchTemplate(two, one, cv2.TM_CCOEFF_NORMED))[3]
    there = two[y : y + one.shape[0], x : x + one.shape[1]].astype(np.float32)
    parts = max(1, one.shape[1] // 40)
    a, b = ([p - p.mean() for p in np.array_split(x.astype(np.float32), parts, 1)] for x in (one, there))
    drawn = [(p, q) for p, q in zip(a, b) if max((p * p).mean(), (q * q).mean()) > 25]
    return min((float((p * q).sum() / np.sqrt((p * p).sum() * (q * q).sum() + 1)) for p, q in drawn), default=1.0)


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    w, h = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    both = max(w, 0) * max(h, 0)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both + 1e-9)


# From lines in single frames to texts over time


@dataclass
class Track:
    """The same line in all the frames it was read in, then when each word of it came and when it left."""

    lines: list[Line]
    before: int = 0  # last frame read without it
    after: int = 0  # first frame read without it
    first: int = 0
    last: int = 0  # the frame after the last one that shows it
    words: list[tuple[str, int]] = field(default_factory=list)
    enter: str = "cut"
    power: dict[int, float] = field(default_factory=dict)  # strength of the line in each frame before it was read
    exit: str = "cut"
    best: Line | None = None
    crowd: int = 0  # small lines on screen with it

    @property
    def full(self) -> Line:
        """The reading most frames agree on, among the longest ones."""
        if self.best:
            return self.best
        longest = max(len(line.text) for line in self.lines)
        votes: dict[str, float] = {}
        for line in self.lines:
            if len(line.text) >= 0.8 * longest:
                votes[line.text] = votes.get(line.text, 0) + line.conf**4
        best = max(votes, key=votes.get)
        return max((line for line in self.lines if line.text == best), key=lambda line: line.conf)


def _plain(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def _flipped(one: Line, two: Line) -> bool:
    """Light letters became dark ones or the other way round, so it is another text. A lit word or a fade is not."""
    light, dark = sorted((np.dot(one.colour, (0.3, 0.6, 0.1)), np.dot(two.colour, (0.3, 0.6, 0.1))), reverse=True)
    return one.bright != two.bright and light - dark > 100


def _same(old: Line, new: Line) -> str:
    """`same` text, `grown` by letters at its end, or nothing."""
    a, b = _plain(old.text), _plain(new.text)
    if not a or not b or not 0.5 < old.height / max(new.height, 1) < 2:
        return ""
    if _flipped(old, new):
        return ""
    near = np.abs(old.middle - new.middle)
    row = near[1] < 0.6 * max(old.tall, new.tall)
    if a == b:
        return "same" if near.max() < max(4 * new.tall, 80) or len(a) > 5 else ""
    if not row:
        return ""
    starts = abs(old.box[0] - new.box[0]) < 0.8 * new.tall or near[0] < 0.8 * new.tall
    if starts and len(b) > len(a) and SequenceMatcher(None, a, b[: len(a)]).ratio() > 0.8:
        return "grown"
    if starts and len(a) > len(b) and SequenceMatcher(None, b, a[: len(b)]).ratio() > 0.8 and len(b) > 1:
        return "shrunk"
    alike = SequenceMatcher(None, a, b).ratio()
    unsure = min(old.conf, new.conf) < 0.9 or _alike(old.ink, new.ink) > (0.8 if alike > 0.75 else 0.93)
    return "same" if alike > 0.6 and unsure and _overlap(old.box, new.box) > 0.4 else ""


def link(job: Job, seen: dict[int, list[Line]], moments: list[int]) -> list[Track]:
    done: list[Track] = []
    live: list[Track] = []
    missed: dict[int, int] = {}
    for place, moment in enumerate(moments):
        lines = list(seen.get(moment, []))
        pairs = [(np.abs(t.lines[-1].middle - line.middle).sum(), k, i) for k, t in enumerate(live) for i, line in enumerate(lines) if _same(t.lines[-1], line)]
        used_t, used_l = set(), set()
        for _, k, i in sorted(pairs):
            if k not in used_t and i not in used_l:
                used_t.add(k), used_l.add(i)
                live[k].lines.append(lines[i])
                missed.pop(id(live[k]), None)
        still = []
        for k, track in enumerate(live):
            if k not in used_t:
                if id(track) not in missed:
                    track.after = moment
                missed[id(track)] = missed.get(id(track), 0) + 1
                if missed[id(track)] > 1:
                    done.append(track)
                    continue
            still.append(track)
        before = moments[max(0, place - 2)] if place else 0
        live = still + [Track([line], before=before) for i, line in enumerate(lines) if i not in used_l]
    for track in live:
        if id(track) not in missed:
            track.after = len(job.media.times)
    return done + live


# Exact times


def follow(job: Job, tracks: list[Track]) -> None:
    """Find the frame each word arrives and each line leaves. Large letters are followed in the scan's copies, small ones
    in one more pass over the frames that matter."""
    media, small = job.media, job.scan.small
    total = len(media.times)
    reach = round(1500 / media.frame_ms)
    cuts = [int(np.searchsorted(media.times, e.start - 1)) for e in job.of("cut")]
    still = job.scan.change < QUIET
    work = []
    for track in tracks:
        lines = track.lines
        work.append((max(track.before, lines[0].frame - reach), lines[0].frame, track, None, lines[0]))
        for old, new in zip(lines, lines[1:]):
            if len(_plain(new.text)) > len(_plain(old.text)) and _same(old, new) == "grown":
                work.append((max(old.frame, new.frame - reach), new.frame, track, old, new))
        early = [x for x in lines if x.frame <= lines[0].frame + 2 * reach]
        whole = max(len(x.text) for x in early)
        rest = max((x for x in early if len(x.text) >= whole - 1), key=lambda x: (x.conf > SURE, x.frame))
        if track.crowd <= FULL or track.full.height > 0.03 * min(media.width, media.height):
            work.append((max(track.before, lines[0].frame - reach), rest.frame, track, "enter", rest))
        # The last reading can itself be part of a slide, or copied from an
        # earlier frame when a slow fade did not trigger another full read.
        last = lines[-1]
        if len(lines) > 1 and lines[-2].text == last.text and last.frame - lines[-2].frame <= 2 * reach:
            last = lines[-2]
        work.append((last.frame, min(track.after + 1, lines[-1].frame + 2 * reach, total - 1), track, "leave", last))
        track.last = track.after
    work.sort(key=lambda w: w[1])

    ratio = media.width / small.shape[2] if small is not None else 0
    closer = []
    for a, b, track, how, line in work:
        if not ratio or line.height / ratio < READABLE:
            closer.append((a, b, track, how, line))
        elif not Follower(track, line, {i: small[i] for i in range(a, b + 1)}, ratio, cuts, still).settle(how):
            if line.height > 0.018 * min(media.width, media.height):  # how small print came in is not worth another decode
                closer += [w for w in work if w[2] is track and w[3] != "leave"]
    closer = deque(sorted(closer, key=lambda w: w[1]))
    width = min(media.width, round(media.width * FOLLOW / min(media.width, media.height)))
    needed = {i for a, b, *_ in closer for i in range(a, b + 1)}
    held: dict[int, np.ndarray] = {}
    for frame in _only(media, sorted(needed), width, "gray"):
        held[frame.index] = frame.image
        while closer and closer[0][1] <= frame.index:
            a, b, track, how, line = closer.popleft()
            Follower(track, line, {i: held[i] for i in range(a, b + 1) if i in held}, media.width / width, cuts, still).settle(how, True)
        oldest = min((w[0] for w in closer), default=frame.index)
        for i in [i for i in held if i < oldest]:
            del held[i]

    for track in tracks:
        line, frames = track.full, range(track.first, min(track.last, total))
        lit = ratio and line.height / ratio >= READABLE and line.mask is not None and len(WORD.findall(line.text)) > 1
        if lit and len({f for _, f in track.words}) <= 1 and 6 <= len(frames) < 8000 / media.frame_ms:
            glow = Glow(track, line, ratio)
            for i in frames:
                glow.look(i, small[i])
            glow.settle()


def _there(like: float, strength: float) -> bool:
    """Other words in the same place are strong but not alike. The same words fading are alike but weak."""
    return like > (0.5 if strength < 0.5 else 0.78) and strength > 0.12


def _gradual(power: dict[int, float]) -> bool:
    """Whether the strength climbed in more than one step."""
    climbs = [i for i in sorted(power) if i - 1 in power and power[i] - power[i - 1] > 0.05]
    return any(b - a <= 3 for a, b in zip(climbs, climbs[1:]))


class Glow:
    """The words of a line that is there all at once, watched for one after another lighting up."""

    def __init__(self, track: Track, line: Line, ratio: float):
        self.track, self.words = track, line.words()
        self.start, self.end = track.lines[0].frame, track.after
        self.levels: dict[int, list[float]] = {}
        self.parts = []
        for _, box in self.words:
            x0, y0, x1, y1 = (int(v) for v in np.round(box / ratio))
            left, right = (int(v) for v in np.clip(box[[0, 2]] - line.box[0], 0, line.mask.shape[1]))
            left = min(left, line.mask.shape[1] - 1)  # a letter can be placed just past the ink
            ink = line.mask[:, left : max(right, left + 1)]
            size = max(1, x1 - x0), max(1, y1 - y0)
            share = cv2.resize(ink * 255, size, interpolation=cv2.INTER_AREA)
            self.parts.append((x0, y0, share > 200, share < 40))

    def look(self, frame: int, image: np.ndarray) -> None:
        if self.start <= frame < self.end:
            row = []
            for x0, y0, ink, rest in self.parts:
                view = image[y0 : y0 + ink.shape[0], x0 : x0 + ink.shape[1]]
                ink, rest = ink[: view.shape[0], : view.shape[1]], rest[: view.shape[0], : view.shape[1]]
                row.append([float(view[m].mean()) if m.any() else 0.0 for m in (ink, rest)])
            self.levels[frame] = row

    def settle(self) -> None:
        """Each word is lit from the frame its letters, or the patch behind them, stop looking like the other words."""
        frames = sorted(f for f in self.levels if self.track.first <= f < self.track.last)
        if len({f for _, f in self.track.words}) > 1 or len(frames) < 6:
            return
        for side in (0, 1):
            level = np.array([self.levels[f] for f in frames])[..., side]
            usual = np.median(level, axis=1, keepdims=True) if len(self.words) > 2 else np.median(level)
            lit = np.abs(level - usual) > 10
            first = [int(np.argmax(col)) if col.any() else -1 for col in lit.T]
            came = [f for f in first if f >= 0]
            held = [int(col.sum()) for col in lit.T if col.any()]
            if len(came) >= max(2, 0.6 * len(first)) and min(held) >= 3 and all(b > a for a, b in zip(came, came[1:])) and (lit.sum(1) <= max(1, len(first) // 2)).mean() > 0.6:
                times, last = [], self.track.first
                for f in first:
                    last = frames[f] if f > 0 else last
                    times.append(last)
                self.track.words = [(w, f) for (w, _), f in zip(self.words, times)]
                return
        self.fill(frames)

    def fill(self, frames: list[int]) -> None:
        """Words that turn from dim to bright and stay so, one after another."""
        level = np.array([[ink for ink, _ in self.levels[f]] for f in frames])
        if len(level) < 10:
            return
        total = np.vstack([np.zeros(level.shape[1]), np.cumsum(level, axis=0)])
        at = np.arange(3, len(level) - 2)
        step = (total[at + 3] - total[at] - total[at] + total[at - 3]) / 3
        size, when = step.max(0), at[step.argmax(0)]
        sure = size > 0.6 * max(25, np.median(size))
        if sure.mean() >= 0.75 and (np.diff(when[sure]) >= 0).all() and np.ptp(when) >= 5 and len(set(when[sure].tolist())) > sure.sum() / 2:
            times = np.interp(np.arange(len(when)), np.flatnonzero(sure), when[sure])
            self.track.words = [(w, frames[int(t)]) for (w, _), t in zip(self.words, times)]


def settle(tracks: list[Track]) -> None:
    """A text cannot start under the one it replaces. Then what grew in strength faded in."""
    for track in tracks:
        read = track.lines[0].frame
        for old in tracks:
            if old is not track and track.first < old.last <= read and old.lines[0].frame < read and _overlap(old.full.box, track.full.box) > 0.2:
                track.first = old.last
        track.words = [(w, max(f, track.first)) for w, f in track.words]
        if track.enter != "cut":
            continue
        rise, longest = [], []
        for i in sorted(i for i in track.power if i >= track.first - 1):
            rise = [*rise, i] if rise and rise[-1] == i - 1 and track.power[i] > track.power[i - 1] + 0.02 else [i]
            longest = max(longest, rise, key=len)
        if len(longest) >= 4 and longest[0] <= track.first and track.power[longest[-1]] - track.power[longest[0]] > 0.5:
            track.enter = "fade"


class Follower:
    """One line compared with itself over a run of frames."""

    def __init__(self, track: Track, line: Line, frames: dict[int, np.ndarray], ratio: float, cuts: list[int], still: np.ndarray):
        self.track, self.line, self.ratio, self.frames, self.still = track, line, ratio, frames, still
        self.home = self.frames[line.frame]
        self.box = self._cells(line.box, 2)
        self.letters = self.bare = np.ones(self.home.shape, np.uint8)
        if line.mask is not None:
            x0, y0, x1, y1 = self._cells(line.box, 0)
            self.letters[:] = 0
            self.letters[y0:y1, x0:x1] = cv2.resize(line.mask * 255, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) > 60
            self.bare = self.letters
            self.letters = cv2.dilate(self.letters, np.ones((3, 3), np.uint8))
        self.power: dict[int, float] = {}
        self.under = self._bare_picture(cuts)

    def _bare_picture(self, cuts: list[int]) -> np.ndarray | None:
        """What lies under the text: the far end of the window, or of the shot, when the text is not there."""
        low, high, here = min(self.frames), max(self.frames), self.line.frame
        if here > low:
            far = max([low, *(c for c in cuts if low < c <= here)])
        else:
            far = min([high, *(c - 1 for c in cuts if here < c <= high)])
        if far == here or far not in self.frames or self.find(self.frames[far], self.box, np.zeros(2), 5)[0] > 0.78:
            return None
        return self.frames[far]

    def _cells(self, box: np.ndarray, pad: int) -> tuple[int, int, int, int]:
        h, w = self.home.shape
        x0, y0, x1, y1 = box / self.ratio
        x0, y0 = int(np.clip(x0 - pad, 0, w - 4)), int(np.clip(y0 - pad, 0, h - 4))
        return x0, y0, int(np.clip(np.ceil(x1 + pad), x0 + 4, w)), int(np.clip(np.ceil(y1 + pad), y0 + 4, h))

    @staticmethod
    def _cut(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        return image[box[1] : box[3], box[0] : box[2]]

    def find(self, image: np.ndarray, box, shift, reach: int, scale: float = 1) -> tuple[float, float, np.ndarray]:
        """How alike the letters in `box` are to the picture near where they should be, how strong they are next to the
        original, and how far from home they were found."""
        h, w = image.shape
        patch, mask = self._cut(self.home, box), self._cut(self.letters, box)
        x, y = box[0] + round(shift[0]), box[1] + round(shift[1])
        if scale != 1:
            size = max(4, round(patch.shape[1] * scale)), max(4, round(patch.shape[0] * scale))
            x, y = x + (patch.shape[1] - size[0]) // 2, y + (patch.shape[0] - size[1]) // 2
            patch, mask = cv2.resize(patch, size, interpolation=cv2.INTER_AREA), cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        left, top = max(0, -x), max(0, -y)  # what sticks out of the frame cannot be compared
        patch, mask = patch[top : max(0, h - y), left : max(0, w - x)], mask[top : max(0, h - y), left : max(0, w - x)]
        if patch.shape[0] < 4 or patch.shape[1] < 4 or patch.size < 0.25 * scale**2 * self._cut(self.letters, box).size:
            return 0.0, 0.0, np.array(shift, float)
        x, y = x + left, y + top
        x0, y0 = max(0, x - reach), max(0, y - reach)
        area = image[y0 : max(0, min(h, y + patch.shape[0] + reach)), x0 : max(0, min(w, x + patch.shape[1] + reach))]
        if area.shape[0] < patch.shape[0] or area.shape[1] < patch.shape[1]:
            return 0.0, 0.0, np.array(shift, float)
        px, py = cv2.minMaxLoc(cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED))[3]
        ink = mask > 0
        if ink.sum() < 6:
            ink = np.ones_like(ink)
        there = area[py : py + patch.shape[0], px : px + patch.shape[1]][ink].astype(np.float32)
        here = patch[ink].astype(np.float32)
        there, here = there - there.mean(), here - here.mean()
        both = float((there * here).sum())
        like = both / (np.sqrt(float((there**2).sum() * (here**2).sum())) + 1e-6)
        return like, both / (float((here**2).sum()) + 1e-6), np.array([shift[0] + x0 + px - x, shift[1] + y0 + py - y], float)

    def cover(self, image: np.ndarray, box, shift: np.ndarray) -> float | None:
        """How far the picture has gone from what lies under the text to the text, 0 to 1. None when that is unknown."""
        if self.under is None or np.abs(shift).max() > 1.5:
            return None
        ink = self._cut(self.letters, box) > 0
        home, under, now = (self._cut(x, box)[ink].astype(np.float32) for x in (self.home, self.under, image))
        way = home - under
        if len(way) < 6 or np.abs(way).mean() < 0.25 * max(20.0, 2 * float(home.std())):
            return None  # it was there already
        return float(((now - under) * way).sum() / (way * way).sum())

    def there(self, image: np.ndarray, box, shift: np.ndarray, reach: int) -> tuple[bool, float, float, np.ndarray]:
        """Whether the letters in a box are there, how alike and how strong they are, and where."""
        like, strength, place = self.find(image, box, shift, reach)
        share = self.cover(image, box, place)
        if share is not None and share < 0.15:
            return False, like, share, place  # what looks alike is the picture itself
        return _there(like, strength), like, strength if share is None else share, place

    def settle(self, how, close: bool = False) -> bool:
        """Do one piece of work. False when it takes a closer look to tell."""
        if how == "leave":
            self.leave()
            return True
        if how == "enter":
            return self.enter(close)
        words = self.line.words()
        known = len(_plain(how.text)) if how else 0
        count, fresh = 0, []
        for word, box in words:
            count += len(_plain(word))
            if count > known or not _plain(word):
                fresh.append((word, box))
        arrivals = self.arrivals([box for _, box in fresh])
        if how is None:
            self.track.words = [(w, f) for (w, _), f in zip(fresh, arrivals)]
            self.track.first = min(arrivals)
        else:
            typed = [w for w, _ in fresh]
            if self.track.words and _plain(how.text) and fresh and count - known < sum(len(_plain(w)) for w in typed):
                fresh, arrivals = fresh[1:], arrivals[1:]  # the rest of a word that had already begun
            self.track.words += [(w, f) for (w, _), f in zip(fresh, arrivals)]
        return True

    def arrivals(self, boxes: list[np.ndarray]) -> list[int]:
        """First frame from which each box stays filled up to the frame it was read in."""
        cells = [self._cells(b, 1) for b in boxes]
        first, open_ = [self.line.frame] * len(boxes), set(range(len(boxes)))
        shift = np.zeros(2)
        for i in sorted((i for i in self.frames if i < self.line.frame), reverse=True):
            if self.still[i + 1] and all(first[k] == i + 1 for k in open_):
                for k in open_:
                    first[k] = i
                continue
            image = self.frames[i]
            like, _, place = self.find(image, self.box, shift, 5)
            if like > 0.6:
                shift = place
            for k in list(open_):
                if self.there(image, cells[k], shift, 2)[0]:
                    first[k] = i
                elif first[k] - i > 1:
                    open_.discard(k)
            if not open_:
                break
        return first

    def enter(self, close: bool) -> bool:
        """How the line came in, judged from a frame in which it had settled."""
        track, read = self.track, self.track.lines[0].frame
        if close and (way := self.reveal()):
            track.first, track.enter = min(track.first, way[0]), way[1]
            return True
        words = self.line.words()
        parts = [self._cells(w[1], 1) for w in (words[0], words[-1])] if len(words) > 1 else [self.box]
        if len({f for _, f in track.words}) <= 1:
            parts[0] = self.box
        power = [self.strengths(p) for p in parts]
        # Sung lines fill with light from the first word on. Only a fade lifts the last word too.
        track.power, still = power[-1], self.line.frame
        while power[0].get(still - 1, 0) > 0.9:
            still -= 1
        earlier = self.moving(still) if still <= read + 6 else None
        if not close and not (earlier and earlier[0] == "slide"):
            if self._grew_by_letters() or any(_gradual(part) for part in power):
                return False  # it did not come at once
        if earlier:
            track.enter, track.first = earlier
        return True

    def _grew_by_letters(self) -> bool:
        """Whether an earlier reading ends in the middle of a word of this one."""
        whole = self.line.text
        for early in self.track.lines:
            k = len(early.text)
            if early.frame < self.line.frame and k < len(whole) and whole[k - 1].isalnum() and whole[k].isalnum() and self.line.words()[0][0].isascii():
                return True
        return False

    def strengths(self, box) -> dict[int, float]:
        """How strong a part of the line is in each frame, from the one it was read in back to the last without it."""
        found, shift, gone = {}, np.zeros(2), 0
        for i in sorted((i for i in self.frames if i < self.line.frame), reverse=True):
            if self.still[i + 1] and i + 1 in found:
                found[i] = found[i + 1]
                continue
            there, like, found[i], place = self.there(self.frames[i], box, shift, 5)
            shift = place if like > 0.6 else shift
            gone = 0 if there else gone + 1
            if found[i] < 0.05 or gone > 6:
                break
        return found

    def moving(self, still: int) -> tuple[str, int] | None:
        """Follow the line back from where it settled, by place and by size."""
        shift, speed, scale, extreme, start = np.zeros(2), np.zeros(2), 1.0, 1.0, still
        far = round(0.12 * max(self.home.shape))
        for i in sorted((i for i in self.frames if i < still), reverse=True):
            image = self.frames[i]
            like, strength, place = self.find(image, self.box, shift + speed, far if start == still else max(12, far // 2), scale)
            if like > 0.95 and strength > 0.85 and np.abs(place - shift).max() <= 1 and scale == 1:
                start = i
                continue
            if like > 0.75 and strength > 0.3 and np.abs(place - shift).max() > 1:
                speed, shift = place - shift, place
            else:
                like, size = self.size(image, shift, scale * np.arange(0.4 if start == still else 0.7, 1.3, 0.025))
                if like < 0.7:
                    break
                scale = size
            start = i
            extreme = max(extreme, scale, key=lambda k: abs(k - 1))
        if np.abs(shift).max() * self.ratio > 0.3 * self.line.tall:
            return "slide", start
        return ("pop", start) if abs(extreme - 1) > 0.07 else None

    def size(self, image: np.ndarray, shift: np.ndarray, sizes: np.ndarray) -> tuple[float, float]:
        """The scale at which the line fits best, looked for in a copy no larger than it needs to be."""
        view = self
        if self.box[3] - self.box[1] > 28:
            size = self.home.shape[1] // 2, self.home.shape[0] // 2
            image, shift = cv2.resize(image, size, interpolation=cv2.INTER_AREA), shift / 2
            if not hasattr(self, "half"):
                self.half = Follower.__new__(Follower)
                self.half.home = cv2.resize(self.home, size, interpolation=cv2.INTER_AREA)
                self.half.letters = cv2.resize(self.letters, size, interpolation=cv2.INTER_NEAREST)
                self.half.box = tuple(v // 2 for v in self.box)
            view = self.half
        return max((view.find(image, view.box, shift, 2, k)[0], k) for k in sizes if 0.15 < k < 2)

    def reveal(self) -> tuple[int, str] | None:
        """Letters that come one after another are typed when each is whole at once, wiped when it is uncovered."""
        x0, y0, x1, y1 = self.box
        ink = self._cut(self.letters, self.box) > 0
        home = self._cut(self.home, self.box).astype(np.float32)
        cols = np.flatnonzero(ink.any(0))
        frames = sorted((i for i in self.frames if i <= self.line.frame), reverse=True)
        if len(cols) < 12 or len(frames) < 4:
            return None
        depth = max(20.0, float(np.percentile(home[ink], 90) - np.percentile(home[ink], 10)))
        came, waiting = np.full(len(cols), self.line.frame), np.ones(len(cols), bool)
        for i in frames:
            if self.still[i + 1 if i < len(self.still) - 1 else i] and i < self.line.frame:
                came[came == i + 1] = i
                continue
            gap = np.abs(self.frames[i][y0:y1, x0:x1] - home) * ink
            waiting &= gap.sum(0)[cols] / ink.sum(0)[cols] < 0.3 * depth
            came[waiting] = i
            if not waiting.any():
                break
        told = came > frames[-1]  # the others look the same with and without the text
        if told.mean() < 0.4:
            return None
        cols, came = cols[told], cv2.medianBlur(came[told].astype(np.uint16).reshape(-1, 1), 5).ravel().astype(int)
        early, late = np.percentile(came, (4, 96))
        if late - early < 3 or np.corrcoef(cols, came.clip(early, late))[0, 1] < 0.9:
            return None
        starts = cols + x0
        within = [came[(starts >= b[0] / self.ratio) & (starts < b[2] / self.ratio)] for w, b in self.line.words() if len(w) > 2]
        if within and np.median([np.ptp(np.percentile(w, (15, 85))) if len(w) else 0 for w in within]) <= 1 < len(self.line.words()):
            return None  # word by word
        jumps = np.flatnonzero(np.diff(came) > 0)
        blank = np.flatnonzero(~self.bare[y0:y1, x0:x1].any(0))
        between = [len(blank) > 0 and np.abs(blank - (cols[k] + cols[k + 1]) / 2).min() <= 1.5 for k in jumps]
        steps = np.unique(came.clip(early, late))
        steady = len(steps) > 0.75 * (steps[-1] - steps[0] + 1)  # a wipe moves in every frame, typing waits between letters
        return int(early), "wipe" if steady and np.mean(between) < 0.6 else "type"

    def leave(self) -> None:
        shift, speed = np.zeros(2), np.zeros(2)
        last, gone, drops, strength = self.line.frame, 0, 0, 1.0
        reach = max(12, round(0.08 * max(self.home.shape)))
        for i in sorted(i for i in self.frames if i > self.line.frame):
            image = self.frames[i]
            if not gone and not shift.any() and (self.still[i] or
                    cv2.norm(self._cut(image, self.box), self._cut(self.home, self.box), cv2.NORM_INF) < 4):
                last = i
                continue
            found, like, level, place = self.there(image, self.box, shift + speed, 5)
            if not found and not gone:
                found, like, level, place = self.there(image, self.box, shift + speed, reach)
            if found or like > 0.8 and drops >= 2 and level > 0.04:
                drops = drops + 1 if level < strength - 0.02 else 0 if level > strength + 0.02 else drops
                speed, shift, strength = place - shift, place, level
                last, gone = i, 0
            else:
                gone += 1
                if gone > 2:
                    break
        if np.abs(shift).max() * self.ratio > 0.3 * self.line.tall:
            self.track.exit = "slide"
        elif drops >= 3 and strength < 0.45:
            self.track.exit = "fade"
        self.track.last = last + 1


# Events


def group(job: Job, tracks: list[Track]) -> list[Event]:
    """One event for what a viewer would call one text."""
    ends = np.append(job.media.times, job.media.duration_ms)
    blocks: list[list[Track]] = []
    for track in _whole(tracks, round(1000 / job.media.frame_ms), 0.03 * min(job.media.width, job.media.height)):
        home = next((b for b in blocks if _continues(b[-1], track, round(1000 / job.media.frame_ms))), None)
        home.append(track) if home else blocks.append([track])
    events = []
    cuts = [int(np.searchsorted(job.media.times, e.start - 1)) for e in job.of("cut")]
    for block in blocks:
        lines = [t.full for t in block]
        box = np.array([*np.min([x.box[:2] for x in lines], 0), *np.max([x.box[2:] for x in lines], 0)])
        text = " ".join(x.text for x in lines)
        start, end = float(ends[min(t.first for t in block)]), float(ends[min(max(t.last for t in block), len(ends) - 1)])
        data = {"text": text, "box": [round(float(v), 1) for v in (*box[:2], *(box[2:] - box[:2]))], "height": round(np.median([x.height for x in lines]))}
        data |= {"colour": _colour(max(lines, key=lambda x: len(x.text)).colour), "enter": block[0].enter, "exit": block[-1].exit}
        if lit := next(filter(None, map(_highlight, block)), None):
            data["colour"], data["highlight"] = map(_colour, lit)
        words = [w for t in block for w in _timed(t)]
        spread = max(f for _, f in words) - min(f for _, f in words) if words else 0
        if spread > (0 if block[0].enter in ("cut", "type") else 3) and block[0].enter not in ("wipe", "slide", "pop"):
            data["words"] = [{"text": w, "start": float(ends[f]), "end": end} for w, f in words]
        if any(_filmed(job, t, cuts) for t in block):
            data["role"] = "scene"
        sure = min(x.conf for x in lines)
        events.append(Event("text", "text", start, end, sure, job.media.frame_ms / 2, "text", data))
    return sorted(events, key=lambda e: e.start)


def _filmed(job: Job, track: Track, cuts: list[int]) -> bool:
    """Whether the text is part of what was filmed: it stands askew, or goes where the camera takes it."""
    if abs(np.median([line.tilt for line in track.lines])) > 4:
        return True
    two = track.lines[-1]
    one = next(line for line in track.lines if line.text == two.text)  # a line that grows moves its middle by itself
    if track.crowd > 4 or any(one.frame < c <= two.frame for c in cuts):
        return False  # what goes along on a full screen is scrolled
    middle = np.array([job.media.width, job.media.height]) / 2
    at = complex(*(one.middle - middle))
    for dx, dy, grow, turn in job.scan.step[one.frame + 1 : two.frame + 1]:
        at = at * np.exp(grow + 1j * turn) + complex(dx, dy)
    carried = np.array([at.real, at.imag]) + middle - one.middle
    went = (two.found[:2] + two.found[2:] - one.found[:2] - one.found[2:]) / 2
    far = np.abs(carried).max()
    return bool(far > max(6, 0.01 * 2 * middle.min()) and np.abs(went - carried).max() < 0.5 * far)


def _highlight(track: Track) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
    """The colour of the words and that of the one word that stands out, when most readings show one."""
    found, tried = [], 0
    for line in track.lines:
        tints = np.array(line.tints)
        if len(tints) < 2:
            continue
        tried += 1
        usual = np.median(tints[:-1] if len(tints) < 4 else tints, axis=0)  # with few words the newest is the odd one
        odd = np.abs(tints - usual).max(1) > 70
        if 0 < odd.sum() <= len(tints) / 2:
            found.append((usual, tints[odd][-1]))
    if len(found) <= tried / 2 or not found:
        return None
    return tuple(tuple(int(c) for c in np.median([f[k] for f in found], axis=0)) for k in (0, 1))


def _whole(tracks: list[Track], bridge: int, small: float) -> list[Track]:
    """Join the pieces of a text that the reader lost for a moment. Only faint small print gets lost for longer."""
    found: list[Track] = []
    pieces = [(t, next((w for w in tracks if w is not t and _piece_of(t, w)), None)) for t in tracks]
    for piece, whole in pieces:
        if whole and piece.first < whole.first <= piece.last + 2:
            whole.first, whole.enter = piece.first, piece.enter
    tracks = [t for t, whole in pieces if not whole]
    for track in sorted(tracks, key=lambda t: (t.first, round(t.full.middle[1] / 20), t.full.box[0])):
        line = track.full
        for old in found:
            other = old.full
            near = np.abs(other.middle - line.middle).max() < 0.6 * max(line.tall, other.tall)
            a, b = _plain(other.text), _plain(line.text)
            gap = track.first - old.last
            shared = min(old.last, track.last) - max(old.first, track.first)
            together = shared > 0.5 * min(old.last - old.first, track.last - track.first) and _overlap(other.box, line.box) > 0.6
            lost = gap <= (4 if a == b else 2) or (len(other.text) > 5 and other.height < small and gap < bridge)
            # Two readings of one place at one time are one text, whatever they say.
            if near and (together or lost and not _flipped(other, line) and SequenceMatcher(None, a, b).ratio() > 0.85):
                old.best = max(old.full, track.full, key=lambda x: x.conf)
                old.lines, old.last = old.lines + track.lines, max(old.last, track.last)
                break
        else:
            found.append(track)
    return found


def _piece_of(part: Track, whole: Track) -> bool:
    """A scrap of a longer line, read while that line was fading, covered or on the move."""
    a, b = part.full, whole.full
    shared_time = min(part.last, whole.last) - max(part.first, whole.first)
    if len(a.text) >= len(b.text) or shared_time < 0.5 * max(part.last - part.first, 1):
        return False
    shared = np.minimum(a.box[2:], b.box[2:] + 5) - np.maximum(a.box[:2], b.box[:2] - 5)
    covered = np.prod(shared.clip(0)) > 0.7 * np.prod(a.box[2:] - a.box[:2])
    return bool(covered and (_plain(a.text) in _plain(b.text) or a.conf < 0.95))


def _continues(one: Track, two: Track, pause: int = 30) -> bool:
    """Whether a line is the next line, or the rest of the same line, of one text."""
    a, b = one.full, two.full
    if not 0.87 < a.height / max(b.height, 1) < 1.15 or np.abs(np.subtract(a.colour, b.colour)).max() > 60:
        return False
    if abs(one.last - two.last) > 3 or not one.first - 2 <= two.first < one.last:
        return False
    if two.first - max([one.first, *(f for _, f in one.words)]) > pause:
        return False  # one text does not wait that long for its next line
    if abs(a.middle[1] - b.middle[1]) < 0.3 * a.height:
        return 0 <= b.box[0] - a.box[2] < 1.1 * a.height
    lined = min(abs(a.box[0] - b.box[0]), abs(a.middle[0] - b.middle[0])) < 0.6 * a.height
    return lined and -0.2 * a.height < b.box[1] - a.box[3] < 1.1 * a.height


def _timed(track: Track) -> list[tuple[str, int]]:
    """The words of the final text, each with the frame it came in."""
    found, at, frame = [], 0, track.first
    for word in WORD.findall(track.full.text):
        rest = [(SequenceMatcher(None, _plain(w), _plain(word)[: max(1, len(_plain(w)))]).ratio(), -k, f) for k, (w, f) in enumerate(track.words[at : at + 3])]
        if rest and max(rest)[0] > 0.6:
            _, k, frame = max(rest)
            at += 1 - k
        found.append((word, max(frame, found[-1][1]) if found else frame))
    return found


def _colour(rgb: tuple[int, int, int]) -> str:
    if min(rgb) > 225:
        return "white"
    return "black" if max(rgb) < 16 else "#{:02x}{:02x}{:02x}".format(*rgb)


def roles(job: Job, events: list[Event]) -> None:
    """Say what each text is for: caption, title, ui, label or mark. What was filmed with the scene is told already."""
    media = job.media
    short = min(media.width, media.height)
    cuts = [e.start for e in job.of("cut")]
    shots = [(e.start, e.end) for e in job.of("shot")] or [(0.0, media.duration_ms)]
    for e in events:
        d = e.data
        x, _, w, _ = d["box"]
        size = d["height"] / short
        long = e.end - e.start
        crowd = sum(min(o.end, e.end) - max(o.start, e.start) > 0.5 * long and o.data["height"] < 0.06 * short for o in events if o is not e)
        crossed = sum(e.start + 1 < c < e.end - 1 for c in cuts)
        turns = sum(_takes_turns(o, e, short) for o in events if o is not e)
        fills = any(abs(e.start - a) < 2 * media.frame_ms and abs(e.end - b) < 2 * media.frame_ms for a, b in shots)
        if "role" in d and crowd <= FULL:
            continue
        if size < 0.03 and crowd < 4 and (crossed >= 2 or long > 0.9 * media.duration_ms > 4000):
            d["role"] = "mark"
        elif d["enter"] == "type" and size > 0.032 and len(d["text"].split()) > 2:
            d["role"] = "caption" if d["box"][1] > 0.6 * media.height else "title"
        elif size < 0.06 and crowd >= 4:
            d["role"] = "ui"
        elif size > 0.032 and (turns >= 5 or (turns >= 2 and size < 0.1)):
            d["role"] = "caption"
        elif size < 0.045 and not (len(d["text"]) > 12 and abs(x + w / 2 - media.width / 2) < 0.03 * media.width and size > 0.035):
            d["role"] = "label"
        elif fills and len(shots) > 1 and abs(x + w / 2 - media.width / 2) > 0.15 * media.width:
            d["role"] = "label"  # part of the scene: it comes and goes with the shot and sits where the scene put it
        else:
            d["role"] = "title"


def tidy(events: list[Event], short: int) -> list[Event]:
    """Drop small print that flits by, and tell the rows of a full screen as one text per column."""
    kept: list[Event] = []
    rows = [e for e in events if e.data["role"] == "ui"]
    for e in sorted(events, key=lambda e: (e.start, e.data["box"][1])):
        d = e.data
        if d["role"] in ("ui", "label") and d["height"] < 0.035 * short and e.end - e.start < 500:
            continue
        beside = [o for o in rows if o is not e and o.start <= e.start + 1 and o.end >= e.end - 1]
        above = next((k for k in kept if d["role"] == "ui" and len(beside) >= 8 and _next_row(k, e)), None)
        if not above:
            kept.append(e)
            continue
        a, b = above.data["box"], d["box"]
        x, y = min(a[0], b[0]), min(a[1], b[1])
        above.data["box"] = [x, y, round(max(a[0] + a[2], b[0] + b[2]) - x, 1), round(max(a[1] + a[3], b[1] + b[3]) - y, 1)]
        above.data["text"] += " / " + d["text"]
        above.conf = min(above.conf, e.conf)
    return kept


CLOCK = re.compile(r"(?:\d{1,2}:)?\d{1,2}:[0-5]\d")


def _ticks(job: Job, reader: Reader, event: Event) -> list[list]:
    """Read just the digits again at local changes missed by the whole-frame stroke gate."""
    frames = job.scan.small
    if frames is None:
        return []
    a, b = np.searchsorted(job.media.times, [event.start - 0.01, event.end - 0.01])
    x, y, w, h = np.array(event.data["box"]) * frames.shape[2] / job.media.width
    area = frames[a:b, max(0, round(y) - 3) : round(y + h) + 3, max(0, round(x) - 3) : round(x + w) + 3]
    if not area.size:
        return []
    steps = [0]
    for i, image in enumerate(area):
        gap = cv2.absdiff(image, area[steps[-1]])
        if np.count_nonzero(gap > 55) > 0.01 * gap.size:
            steps.append(i)
    if len(steps) < 2 or len(steps) > 2 + (event.end - event.start) / 100:
        return []
    crops = [cv2.cvtColor(area[i], cv2.COLOR_GRAY2BGR) for i in steps]
    readings = reader.read(crops, READ)
    return [[round(float(job.media.times[a + i]), 1), value] for i, (value, sure, _) in zip(steps, readings)
            if sure > 0.8 and CLOCK.fullmatch(value)]


def clocks(events: list[Event], job: Job | None = None, reader: Reader | None = None) -> list[Event]:
    """Group consecutive clock readings at one place. Never interpolate a digit."""
    groups: list[list[Event]] = []
    for e in sorted(events, key=lambda e: e.start):
        if not CLOCK.fullmatch(e.data["text"]):
            continue
        box = np.array(e.data["box"])
        for group in reversed(groups):
            last = group[-1]
            if e.start <= last.end + 500 and np.abs(box - last.data["box"]).max() < box[3] / 2:
                group.append(e)
                break
        else:
            groups.append([e])
    merged = set()
    for group in groups:
        first, last = group[0], group[-1]
        ticks = _ticks(job, reader, replace(first, end=last.end)) if job and reader else []
        if len(ticks) < 2:
            ticks = [[e.start, e.data["text"]] for e in group]
        ticks = [row for i, row in enumerate(ticks) if not i or row[1] != ticks[i - 1][1]]
        values = [sum(int(v) * 60**k for k, v in enumerate(reversed(t.split(":")))) for _, t in ticks]
        change = np.diff(values)
        if len(change) and (np.all(change > 0) or np.all(change < 0)):
            first.end = last.end
            first.data.update(text=ticks[0][1], clock=ticks, exit=last.data.get("exit", "cut"))
            merged.update(id(e) for e in group[1:])
    return [e for e in events if id(e) not in merged]


def _next_row(above: Event, below: Event) -> bool:
    a, b = above.data, below.data
    together = above.data["role"] == "ui" and abs(above.start - below.start) < 120 and abs(above.end - below.end) < 120
    left = abs(a["box"][0] - b["box"][0]) < 1.2 * b["height"] and 0.7 < a["height"] / max(b["height"], 1) < 1.43
    return together and left and -0.5 * b["height"] < b["box"][1] - a["box"][1] - a["box"][3] < 4 * b["height"]


def share_highlight(events: list[Event]) -> None:
    """A caption of one word that wears the colour other captions keep for their newest word is lit, not of another style."""
    captions = [e.data for e in events if e.data["role"] == "caption"]
    styles = Counter((d["colour"], _rgb(d["highlight"])) for d in captions if "highlight" in d)
    if styles:
        (usual, lit), _ = styles.most_common(1)[0]
        for d in captions:
            if "highlight" not in d and np.abs(np.subtract(_rgb(d["colour"]), lit)).max() < 40:
                d["colour"], d["highlight"] = usual, d["colour"]


def _rgb(colour: str) -> tuple[int, ...]:
    named = {"white": (255, 255, 255), "black": (0, 0, 0)}
    return named.get(colour) or tuple(int(colour[k : k + 2], 16) for k in (1, 3, 5))


def _takes_turns(one: Event, two: Event, short: int) -> bool:
    """Captions follow one another in one place and one size."""
    a, b = one.data, two.data
    apart = [abs(a["box"][k] + a["box"][k + 2] / 2 - b["box"][k] - b["box"][k + 2] / 2) for k in (0, 1)]
    gap = max(two.start - one.end, one.start - two.end)
    return apart[0] < 0.12 * short and apart[1] < 0.08 * short and 0.75 < a["height"] / max(b["height"], 1) < 1.33 and -100 < gap < 4000


def explain(job: Job, events: list[Event]) -> None:
    """Things that appeared, left, changed or moved and turn out to be a text: tell them once, by what they say."""
    near = 3.2 * job.media.frame_ms

    def tells(text: Event, e: Event) -> bool:
        leaving = e.kind == "move" and text.data.get("exit") == "slide" and abs(e.end - text.end) <= near
        box = e.data.get("box") or e.data.get("box_from" if leaving else "box_to")
        if not box:
            return False
        a, b = (np.array([x, y, x + w, y + h]) for x, y, w, h in (text.data["box"], box))
        if e.kind != "move":  # what motion boxes is rough: whole tiles around the letters
            a = a + 0.5 * text.data["height"] * np.array([-1, -1, 1, 1])
        both = np.prod(np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None))
        if both < 0.5 * np.prod(b[2:] - b[:2]) or np.prod(b[2:] - b[:2]) < 0.02 * np.prod(a[2:] - a[:2]):
            return False
        if e.kind == "move":
            return text.start - near <= e.end and e.start <= text.end + near and both > 0.4 * np.prod(a[2:] - a[:2])
        moments = [text.start, text.end, *(w["start"] for w in text.data.get("words", ()))]
        return any(abs(e.start - m) <= near or abs(e.end - m) <= near for m in moments)

    told = []
    for e in job.of("appear", "vanish", "change", "move"):
        text = next((t for t in events if tells(t, e)), None)
        if text and e.kind == "move":
            e.data["what"] = f"“{text.data['text']}”"
        elif text:
            told.append(id(e))
    job.events[:] = [e for e in job.events if id(e) not in told]
