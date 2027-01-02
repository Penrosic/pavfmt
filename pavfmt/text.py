"""Words on screen: what they say, where, how they look, and the exact frame each one arrives and leaves.

Letters are strong thin strokes. Frames are read only when strokes come or go, then every line is followed back and
forth from the frame it was read in by comparing its pixels, which gives times exact to the frame.
"""

from __future__ import annotations

import copy
import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from functools import cache, cached_property, lru_cache, wraps
from hashlib import sha256
from itertools import pairwise, takewhile
from unicodedata import normalize

import cv2
import numpy as np
import yaml

from . import models
from .core import Event, Job, _scan
from .media import early
from .pack import Kept, tool
from .scan import warp

DETECT = "PaddlePaddle/PP-OCRv6_tiny_det_onnx", "2ba1506c0380b8f0b03dd142459aac66d4421f6c"
DRAFT = "PaddlePaddle/PP-OCRv6_tiny_rec_onnx", "2612ab37152ae0a677521bae4e1e3d4fb4cf7c30"
READ = "PaddlePaddle/PP-OCRv6_small_rec_onnx", "b8f84f0b80c529de40b4fbb3544b84fa7233a513"
READ_HINDI = "PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx", "251aec19e36739540d35e2cc943f6aa7503b98e5"
KEPT = 120_000  # ms, in longer videos what was read is kept as it comes: a run that is cut off need not read it again
PARTS = 3  # stretches of a video read side by side
HELD = 200_000_000  # bytes of whole frames kept at once
THREADS = 2  # four are a third faster and cost a third more CPU
SIDE = 960  # longest side the line finder sees, or half size if that is more
SMALL = 0.018  # of the short side: how letters no taller than this came and went is not worth a close look
LINES = 1080  # short side texts are read at. Four times the pixels cost four times as much and read no more
GATE = 270  # short side strokes are compared at
FOLLOW = 540  # short side small lines are followed at. Letters of READABLE px or more in the scan's copies need no more
READABLE = 2.5
FAINT = 9  # px: lower lines stay unreadable when they are enlarged
QUIET = 2.2  # largest change of a 15 px block between two frames that still leaves every letter as it was
SURE = 0.8
LATIN = str.maketrans("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧΛ∧АВЕКМНОРСТУХаеорсух", "ABEZHIKMNOPTYXAAABEKMHOPCTYXaeopcyx")  # Greek and Cyrillic letters, a sign of logic, and what they look like
VAIN = 4  # lines in a row the Hindi reader could not read either, before it is kept for large letters
CROWD = 50  # lines read in one frame
LABELS = 100  # small interface texts told for a minute of video
FULL = 15  # small lines on screen from which on only what stays and reads well is kept
WIDE = "\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff"  # scripts written without spaces: each sign counts as a word
WORD = re.compile(rf"[{WIDE}]|[^\s{WIDE}]+")
NUMBER = re.compile(r"\d(?:[\d.,:]*\d)?")
FORM = re.compile(r"\d+([.,]\d+)?|\d{1,3}([.,]\d{3})+([.,]\d+)?|\d+(:\d\d)+([.,:]\d+)?")  # how a number or a clock is written
SENSE = re.compile(rf"[^{WIDE}]*[^\W\d_{WIDE}]{{4}}[^{WIDE}]*|[^a-zA-Z]*[\u3040-\u30ff][^a-zA-Z]*|[{WIDE}\s]{{5,}}")  # four letters of a word, Japanese syllables, a row of Chinese signs. Nonsense mixes digits, letters and single signs
LOST = 400  # ms a line can go unread, twice or more, and still be the same one
PAUSE = 10_000  # ms between two captions of one lane
WORD_SIGN = re.compile("(?![\u4e00\u53e3])[\u3400-\u9fff\uf900-\ufaff\uac00-\ud7a3]")  # a word by itself in Chinese, Japanese or Korean. A line and a box are too often read as one
PASSING = 5000  # ms between two looks at one line that runs through the picture, at the most
TICK = 1100  # ms a number that runs shows one value at most. Slower ones are texts that follow each other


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

    @property
    def places(self) -> list[float]:
        """x of each letter's middle, evenly spread where it is not known."""
        return self.at if len(self.at) == len(self.text) else list(np.linspace(self.box[0], self.box[2], 2 * len(self.text) + 1)[1::2])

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


def answered_once(form):
    """A model is not asked again about the very pictures an earlier run has asked about before it was cut off. `form` makes its answer of what the file holds."""

    def of(work):
        @wraps(work)
        def ask(self, given, *how):
            if not self.kept:
                return work(self, given, *how)
            key = sha256(repr((tool(), work.__name__, *how)).encode())
            for picture in given if isinstance(given, list) else [given]:
                key.update(repr(picture.shape).encode())
                key.update(np.ascontiguousarray(picture))
            if (answer := self.kept.known.get(key.hexdigest())) is None:
                answer = json.loads(told := json.dumps(work(self, given, *how), default=lambda array: array.tolist()))
                self.kept.add(key.hexdigest(), told)
            return form(answer)

        return ask

    return of


class Reader:
    vain = 0  # lines the Hindi reader could not read either, in a row
    hopeless = 0  # lines none of the better readers could read, in a row

    def __init__(self, kept: Kept | None = None):
        self.kept = kept
        self.warnings: list[str] = []
        self.glimpsed: list[float] = []  # when there was something like small print that could not be read
        self.found: list[tuple[float, list[tuple[np.ndarray, str, float]]]] = []  # of each frame looked at: box, text and confidence of every line, told later or not
        self.asked: list[tuple[float, np.ndarray, np.ndarray, Reading]] = []  # when, where and what the better readers were asked, and their answer

    @cached_property
    def finder(self):
        return models.session(models.fetch(DETECT[0], "inference.onnx", DETECT[1]), THREADS)

    @cache
    def net(self, repo: str, revision: str):
        listed = models.fetch(repo, "inference.yml", revision).read_text("utf-8")
        known = yaml.load(listed, getattr(yaml, "CSafeLoader", yaml.SafeLoader))  # the loader in Python takes seconds for 18,000 letters
        letters = ["", *map(str, known["PostProcess"]["character_dict"]), " "]
        return models.session(models.fetch(repo, "inference.onnx", revision), THREADS), letters

    def again(self) -> Reader:
        """The same models for another stretch of the video. What it reads must not hang on what the others happened to read first."""
        other = copy.copy(self)
        other.net, other.asked, other.glimpsed, other.found, other.vain, other.hopeless = self.net, [], [], [], VAIN // 2, 0
        return other

    @answered_once(lambda answer: [np.float32(corners) for corners in answer])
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

    @answered_once(lambda answer: [(text, sure, np.array(at)) for text, sure, at in answer])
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


def ahead(job: Job) -> Reader:
    """A reader with its models loaded, while the pictures are still being read."""
    reader = Reader(Kept(job.out / ".work" / "read.jsonl") if job.media.duration_ms > KEPT else None)
    reader.finder, reader.net(*DRAFT), reader.net(*READ)
    return reader


def run(job: Job, read: Callable[[Job, Reader], list[Event]] | None = None) -> None:
    """All the texts of the video, or what `read` finds of them."""
    by, reader = min(job.media.width, job.media.height) / LINES, job.once(ahead)
    reader.warnings = job.warnings
    try:
        events = (read or texts)(smaller(job, by) if by > 1 else job, reader)
    finally:
        if reader.kept:
            reader.kept.close()
    for e in events if by > 1 else ():
        e.data["box"], e.data["height"] = [round(v * by, 1) for v in e.data["box"]], round(e.data["height"] * by)
        if "scrolls" in e.data:
            e.data["scrolls"]["per_second"] = round(e.data["scrolls"]["per_second"] * by)
        if "path" in e.data:
            e.data["path"] = [[ms, round(x * by), round(y * by)] for ms, x, y in e.data["path"]]
    job.events += events


class Smaller:
    """A video as if it had been filmed `by` times smaller. All but the size of its pictures is its own."""

    def __init__(self, media, by: float):
        self.media, self.width, self.height = media, round(media.width / by), round(media.height / by)

    def __getattr__(self, name: str):
        return getattr(self.media, name)

    def frames(self, start: float = 0, end: float = float("inf"), width: int | None = None, fmt: str = "rgb24", pick=None):
        return self.media.frames(start, end, width or self.width, fmt, pick)


def smaller(job: Job, by: float) -> Job:
    view, scan = copy.copy(job), copy.copy(job.scan)
    view.media = scan.media = Smaller(job.media, by)
    scan.step = job.scan.step / (by, by, 1, 1)
    view.made = job.made | {_scan: scan}
    return view


def texts(job: Job, reader: Reader) -> list[Event]:
    moments, lines = look_all(job, reader)
    page = page_steps(job, lines, moments)
    tracks = count(job, reader, roll(job, link(job, lines, moments, page)))
    short = min(job.media.width, job.media.height)
    tracks = fair_copy(reader, thin_out(tracks, short, job.media.frame_ms), short)
    strange = [t for t in tracks if not (t.counts or t.rolls) and _strange(t.full.box, t.full.text, t.full.conf, short)]
    tracks = [t for t in tracks if not any(t is o for o in strange)]
    follow(job, tracks, page)
    settle(job, tracks)
    scroll(job, tracks, page)
    tracks = lay(job, tracks)
    events = group(job, tracks)
    roles(job, events)
    one_role(events)
    share_highlight(events)
    events = tidy(one_sign(events, [e.start for e in job.of("cut")]), short)
    room = round(LABELS * max(1, job.media.duration_ms / 60_000))
    small = sorted((e for e in events if e.data["role"] == "ui"), key=lambda e: -e.data["height"] * (e.end - e.start))
    if extra := {id(e) for e in small[room:]}:
        events = [e for e in events if id(e) not in extra]
        job.warnings.append(f"{len(extra)} small labels on crowded screens are left out: the largest and longest-lived {room} are kept.")
    if not events:
        job.absent.append(_nothing_read(len(moments), [ms + job.media.offset for ms in reader.glimpsed]))
    large = [(ms, [x for x in lines if _strange(*x, short)]) for ms, lines in reader.found]
    large += [(float(job.media.times[x.frame]), [(x.box, t.full.text, 1)]) for t in strange for x in t.lines]  # one of them is enough: it stood among the texts
    rest = [(ms, [x for x in lines if not _strange(*x, short)]) for ms, lines in reader.found]
    return events + lettering(job, large, events) + unread(rest, events, job.media.frame_ms)


def _strange(box: np.ndarray, words: str, conf: float, short: int) -> bool:
    """Lettering as large as a title, and yet read with doubt and as no word: a brush, or a script that no reader here knows."""
    wide, high = box[2:] - box[:2]
    return bool(high > 0.06 * short and wide > 1.3 * high and 0.3 < conf < (0.6 if SENSE.fullmatch(words) else SURE))


def lettering(job: Job, seen: list[tuple[float, list[tuple[np.ndarray, str, float]]]], events: list[Event]) -> list[Event]:
    """Large lettering that could not be read, as gaps: a reader with eyes can read it. Lines close to each other are one place, and it lasts from
    the first look that saw one to the look that sees none. Two lines must have been read as surely as four letters are: leaves, bricks and
    drawings hardly ever are, and a row of round things is read as zeros."""
    looks, cuts, found = defaultdict(list), [e.start for e in job.of("cut")], []
    for ms, lines in seen:
        looks[ms] += lines
    for start, after in pairwise([*sorted(looks), job.media.duration_ms]):
        shot = bisect_right(cuts, start + 1)
        end = min([after, *cuts[shot : shot + 1]])
        for (x0, y0, x1, y1), words, conf in looks[start]:
            room = y1 - y0
            near = lambda x, y, w, h: max(x, x0) < min(x + w, x1) + room and max(y, y0) < min(y + h, y1) + room
            old = next((e for e in found if e.end >= start and e.data["shot"] == shot and near(*e.data["box"])), None)
            if old:
                x, y, w, h = old.data["box"]
                x0, y0, x1, y1 = min(x, x0), min(y, y0), max(x + w, x1), max(y + h, y1)
            else:
                old = Event("text", "gap", start, end, by="text", data={"what": "large lettering, not read, perhaps by hand or in another script", "box": [0] * 4, "shot": shot, "looks": set(), "sure": 0})
                found.append(old)
            if (x1 - x0) * (y1 - y0) > 1.02 * old.data["box"][2] * old.data["box"][3]:  # more of it than in the looks before
                old.data |= {"box": [round(float(v), 1) for v in (x0, y0, x1 - x0, y1 - y0)], "height": round(float(room)), "best": round(start, 1)}
            old.end = max(old.end, end)
            old.data["looks"].add(start)
            if conf > 0.55 and sum(2 if re.match(f"[{WIDE}]", c) else c.isalnum() for c in words) > 3 and 2 * len(re.findall("[0OoQDCGe@]", words)) < len(words):
                old.data["sure"] += 2 if conf == 1 else 1
    told = lambda e, o: min(e.end, o.end) - max(e.start, o.start) > 0.5 * (e.end - e.start) and _overlap(*(np.array([x, y, x + w, y + h]) for x, y, w, h in (e.data["box"], o.data["box"]))) > 0.3
    kept = [e for e in found if e.data["sure"] > 1 and len(e.data["looks"]) > 1 and e.end - e.start >= LOST and not any(told(e, o) for o in events)]
    for e in kept:
        del e.data["shot"], e.data["looks"], e.data["sure"]
    return kept


def unread(seen: list[tuple[float, list[tuple[np.ndarray, str, float]]]], events: list[Event], frame_ms: float) -> list[Event]:
    """Print that was found and that no text tells: where it stands in its best frame, and how long it was seen. A reader with eyes may make it out."""
    from .signs import alike, together

    found: list[Event] = []
    begins, ends = np.array([e.start for e in events]) - 2000, np.array([e.end for e in events]) + 2000
    before = -1.0
    for ms, lines in seen:
        near = [events[n] for n in np.flatnonzero((begins <= ms) & (ms <= ends))]
        known = {w for e in near for w in re.findall(r"\w{3,}", e.data["text"].lower())}
        told = [np.array([a, b, a + w, b + h]) for e in near if e.start - 500 <= ms <= e.end + 500 and e.data["role"] != "scene" and "path" not in e.data or abs(ms - e.data["best"]) < 100 for a, b, w, h in [e.data["box"]]]
        letters = lambda words: sum(map(str.isalnum, words))
        rest = [(box, words, conf) for box, words, conf in lines if box[3] - box[1] >= FAINT and letters(words) and conf >= (0.3 if letters(words) > 2 else 0.6)]
        rest = [x for x in rest if not any(_covered(x[0], box) > 0.5 for box in told) and not any(alike(x[1], e.data["text"], 0.6) for e in near) and not _mostly(x[1], known)]
        for group in together(np.array([x[0] for x in rest]), [x[0][3] - x[0][1] for x in rest]) if rest else []:
            boxes, read, sure = zip(*(rest[n] for n in group))
            words, conf = " ".join(read), min(0.9, float(np.mean(sure)))  # no second look agreed
            if max(sure) < 0.5 or letters(words) < 3:  # texture often looks like a letter or two
                continue
            x0, y0, x1, y1 = *np.min(boxes, 0)[:2], *np.max(boxes, 0)[2:]
            data = {"text": words, "box": [round(float(v), 1) for v in (x0, y0, x1 - x0, y1 - y0)], "height": round(float(np.median([b[3] - b[1] for b in boxes]))), "best": round(ms, 1)}
            x, y, w, h = data["box"]
            stays = lambda a, b, c, d: min(a + c, x + w) - max(a, x) > 0.5 * min(c, w) and min(b + d, y + h) - max(b, y) > 0.5 * min(d, h)
            lately = takewhile(lambda e: e.start > ms - 60_000, reversed(found))
            old = next((e for e in lately if (e.end == before + frame_ms or stays(*e.data["box"])) and alike(e.data["text"], words, 0.6)), None)
            if not old:
                found.append(Event("text", "unread", ms, ms + frame_ms, conf, by="text", data=data))
            else:
                old.end = ms + frame_ms
                if conf > old.conf:
                    old.conf, old.data = conf, data
        before = ms
    return found


def _mostly(line: str, known: set[str]) -> bool:
    """Whether at least half of its letters are in words that are known, or nearly so."""
    words = re.findall(r"\w+", line.lower())
    return sum(len(w) for w in words if w in known or any(_near(w, k) for k in known)) * 2 >= sum(map(len, words))


@lru_cache(20_000)
def _near(one: str, two: str) -> bool:
    return len(one) > 2 and 2 * abs(len(one) - len(two)) <= min(len(one), len(two)) and SequenceMatcher(None, one, two, autojunk=False).ratio() >= 0.7


def _nothing_read(looks: int, glimpsed: list[float]) -> str:
    """What can be said when no text was read: not that there is none."""
    told = f"No text could be read in {looks} frames, one after every change of strokes."
    if len(glimpsed) < 3:
        return told + " Very small or faint print may be there all the same."
    some = ", ".join(f"{ms / 1000:.1f}" for ms in glimpsed[:: -(-len(glimpsed) // 6)])
    return told + f" Something like very small or faint print shows in {len(glimpsed)} of them, as at {some} s: look there."


# When to read


def _strokes(luma: np.ndarray) -> list[np.ndarray]:
    """Light and dark strokes, kept apart: with its outline, one letter covers the same ground as another."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    sides = (cv2.morphologyEx(luma, side, kernel) for side in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT))
    return [cv2.threshold(side, 34, 1, cv2.THRESH_BINARY)[1] for side in sides]


def _changed(one: np.ndarray, two: np.ndarray) -> float:
    """The largest mean change of a block of 15 px. Noise does not add up in it, a slow fade does."""
    gap = cv2.absdiff(one, two).astype(np.float32)
    return float(cv2.resize(gap, (max(1, gap.shape[1] // 15), max(1, gap.shape[0] // 15)), interpolation=cv2.INTER_AREA).max())


def stroke_changes(job: Job, start: int = 0, end: int | None = None) -> np.ndarray:
    """For each frame from `start` on, the places that gained or lost strokes since the one before, camera movement aside."""
    media, scan = job.media, job.scan
    span = range(start, len(media.times) if end is None else end)
    if scan.small is not None:
        pictures = ((i, scan.small[i]) for i in span)
    else:
        width = round(media.width * min(1, GATE / min(media.width, media.height)))
        pictures = ((f.index, f.image) for f in media.frames(width=width, fmt="gray", pick=span))
    found, before, last, drift, near, single = None, None, None, 0.0, np.ones((3, 3), np.uint8), []
    for i, picture in pictures:
        h, w = picture.shape
        if found is None:
            found = np.zeros((len(span), h // 9, w // 9), bool)
        drift += scan.change[i]
        if before and (drift < QUIET or scan.change[i] < QUIET and _changed(picture, last) < QUIET):
            continue
        drift, now = 0.0, _strokes(picture)
        if before:
            step = scan.step[i] * (w / media.width, w / media.width, 1, 1)
            moves = np.abs(step[:2]).max() > 0.7 or abs(step[2]) > 0.003
            rests = np.abs(step[:2]).max() < 0.1 and abs(step[2]) < 0.0005
            fresh = np.zeros_like(picture)
            for old, new in zip(before, now):
                old = warp(old, step, cv2.BORDER_CONSTANT) if moves else old
                fresh = cv2.max(fresh, cv2.max(cv2.subtract(new, cv2.dilate(old, near)), cv2.subtract(old, cv2.dilate(new, near))))
                if rests:  # nothing drifts, so no room is needed, and a 2 that becomes a 3 would hide in it
                    other = cv2.threshold(cv2.absdiff(picture, last), 60, 1, cv2.THRESH_BINARY)[1]
                    fresh = cv2.max(fresh, cv2.min(other, cv2.max(old, new)))
            places = cv2.resize(np.float32(fresh), found.shape[:0:-1], interpolation=cv2.INTER_AREA) > 0.14
            if places.sum() >= 2:
                found[i - start] = places
            elif places.any():
                single.append((i - start, *(int(v[0]) for v in np.nonzero(places))))
        before, last = now, picture
    for i, y, x in _creeping(single, round(500 / media.frame_ms)):
        found[i, y, max(0, x - 1) : x + 1] = True
    return np.zeros((len(span), 1, 1), bool) if found is None else found


def _creeping(single: list[tuple[int, int, int]], pause: int) -> list[tuple[int, int, int]]:
    """Of changes in one place alone those that go on along a row: small letters that are typed. A cursor that blinks stays where it is."""
    def goes_on(a: tuple[int, int, int], b: tuple[int, int, int]) -> bool:
        return 0 < abs(a[0] - b[0]) <= pause and abs(a[1] - b[1]) <= 1 and 0 < abs(a[2] - b[2]) <= 4

    return [a for k, a in enumerate(single) if sum(goes_on(a, b) for b in single[max(0, k - 8) : k + 9]) > 1]


def reading_frames(places: np.ndarray, frame_ms: float) -> list[int]:
    """One frame for each stretch without a change, and one now and then where nothing ever holds still."""
    longest, least, wait = max(1, round(500 / frame_ms)), max(2, round(65 / frame_ms)), max(2, round(50 / frame_ms))
    changes = places.sum((1, 2))
    moved = np.flatnonzero(changes[1:] >= 2) + 1
    edges = [0, *moved, len(changes)]
    reads = []
    long = [b - a >= least for a, b in zip(edges, edges[1:])]
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        if long[k]:
            reads += [min(a + wait, b - 1), *range(a + wait + 4 * longest, b, 4 * longest)] + ([b - 1] if b - a > longest else [])
        elif not reads or a - reads[-1] >= longest:
            reads.append(a)
        elif k < len(long) - 1 and long[k - 1] and long[k + 1] and (places[a] & places[b]).sum() > 0.5 * max(changes[a], changes[b]):
            reads.append(a)  # it came and went in one place, with stillness on both sides
    return sorted({int(r) for r in reads})


# Reading


def _parts(total: int, cuts: list[int]) -> list[int]:
    """Where stretches of a video part, about as long as each other, each at a cut. Within a shot what is known of its lines must not be lost."""
    near = [min((c for c in cuts if abs(c - total * k / PARTS) < total / (2 * PARTS)), key=lambda c: abs(c - total * k / PARTS), default=0) for k in range(1, PARTS)]
    return sorted({0, *near, total})


def look_all(job: Job, reader: Reader) -> tuple[list[int], dict[int, list[Line]]]:
    """The frames worth reading and the lines in them. Stretches of the video are read side by side. They part at cuts: all is new there anyway."""
    total = len(job.media.times)
    cuts = [int(np.searchsorted(job.media.times, e.start - 1)) for e in job.of("cut")]
    edges = _parts(total, cuts)

    def part(start: int, end: int) -> tuple[list[int], dict[int, list[Line]], Reader]:
        places, own = stroke_changes(job, start, end), reader.again()
        moments = [start + i for i in reading_frames(places, job.media.frame_ms)]
        return moments, look(job, own, moments, places, start), own

    with ThreadPoolExecutor(1 if job.alone else PARTS) as pool:
        parts = list(pool.map(part, edges, edges[1:]))
    for *_, own in parts:
        reader.glimpsed += own.glimpsed
        reader.found += own.found
    return [m for moments, *_ in parts for m in moments], {frame: lines for _, seen, _ in parts for frame, lines in seen.items()}


def look(job: Job, reader: Reader, moments: list[int], places: np.ndarray, start: int = 0) -> dict[int, list[Line]]:
    """Every line in the frames asked for. `places` begins with frame `start`. After a full look only the parts whose strokes changed are looked at again,
    and a line that looks like one read before is not read again."""
    media, found = job.media, {}
    known: list[Line] = []
    outside: list[Line] = []  # lines that a scroll took over the edge, where they would be now
    read: dict[int, deque[Line]] = {}
    asked, whole = start - 1, -(10**9)
    picture = inside_bars(job, 0, media.duration_ms)
    for frame in early(media.frames(pick=set(moments))):
        bgr = frame.image[..., ::-1]
        steps = job.scan.step[asked + 1 : frame.index + 1]
        changed = places[asked + 1 - start : frame.index + 1 - start]
        drawn = _drawn(job.scan, frame.index)
        if page := _carried(known, outside, steps, bgr) if drawn else None:
            known, outside, lost = page
            areas = [_whole_lines(a, known, bgr.shape) for a in lost] + _areas(_places_now(changed, steps, bgr.shape), known, bgr.shape)
        else:
            areas = _areas(changed.any(0), known, bgr.shape)
            longer = [_went_on(job, k, asked, frame.index) for k in known if drawn and asked >= start]
            areas += [_whole_lines(box, known, bgr.shape) for box in longer if box is not None and not any(_covered(box, a) > 0.99 for a in areas)]
        areas += [_whole_lines(k.box, [k], bgr.shape) for k in known if _ran_on(k, bgr) and not any(_touch(k.box, a) for a in areas)]
        share = sum(np.prod(a[2:] - a[:2]) for a in areas) / np.prod(picture[2:] - picture[:2])
        patience = 4000 if areas else 1900  # a still picture is looked at whole once, in case a part was read half faded
        if whole < 0 or share > 0.6 or (frame.index - whole) * media.frame_ms > patience:
            areas, whole = [picture], frame.index
        asked = frame.index
        corners_here: list[np.ndarray] = []
        for k, area in enumerate(areas):
            more, areas[k] = _search(reader, bgr, area, picture, known)
            corners_here = _once(corners_here + more)
        fresh, lines = [], [replace(k, frame=frame.index) for k in known if not any(_touch(k.box, a) for a in areas)]
        corners_here = [c for c in corners_here if not any(_covered(_bounds(c), x.found) > 0.7 for x in outside)]  # what is left of them at the edge
        for corners in _worth_reading(corners_here, min(bgr.shape[:2])):
            tilt = float(np.degrees(np.arctan2(*(corners[1] - corners[0])[::-1])))
            for crop, box in _rows(*_upright(bgr, corners)):
                ink = _inked(crop)
                if twin := _seen_before(ink, box, known, read):
                    move = np.tile((box[:2] + box[2:] - twin.found[:2] - twin.found[2:]) / 2, 2)
                    if np.abs(move).max() < 3:
                        move = np.zeros(4)
                    there = {"box": twin.box + move, "found": twin.found + move, "at": [x + move[0] for x in twin.at]}
                    lines.append(replace(twin, frame=frame.index, ink=ink, edge=(twin.edge[0] + move[0], twin.edge[1] + move[0]), **there))
                else:
                    fresh.append((crop, box, ink, tilt))
        for (crop, box, ink, tilt), (text, conf, at) in zip(fresh, _draft(reader, [f[0] for f in fresh], [f[1] for f in fresh], frame.ms)):
            seen = cv2.resize(crop, (max(48, round(48 * crop.shape[1] / crop.shape[0])), 48))
            letters_at = list(box[0] + at * (box[2] - box[0]))
            line = _measured(Line(frame.index, box, text, conf, letters_at, ink, seen, (box[0], box[2]), found=box, sign=_sign(ink), tilt=tilt), crop)
            read.setdefault(ink.shape[1] // 8, deque(maxlen=40)).append(line)
            lines.append(line)
        if any(line.conf < 0.6 and line.tall < 0.03 * min(bgr.shape[:2]) for line in lines):
            reader.glimpsed.append(frame.ms)
        known = lines = _labelled(lines, known)
        found[frame.index] = [line for line in lines if _believable(line) or _may_count(line)]
        reader.found.append((frame.ms, [(line.box, line.text, line.conf) for line in lines]))
    return found


def _places_now(places: np.ndarray, steps: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Where something changed since the look before. A page that scrolls has carried it on since."""
    changed = places.any(0)
    cell = np.array([shape[1] / places.shape[2], shape[0] / places.shape[1]])
    for i in np.flatnonzero(places.any((1, 2))):
        rows, cols = np.nonzero(places[i])
        x, y = (np.column_stack([cols, rows]) + 0.5 + steps[i + 1 :, :2].sum(0) / cell).astype(int).T
        seen = (x >= 0) & (y >= 0) & (x < places.shape[2]) & (y < places.shape[1])
        changed[y[seen], x[seen]] = True
    return changed


def _drawn(scan, frame: int) -> bool:
    """Whether a frame shows a screen or a drawn picture, where a page can scroll, and not film."""
    return not _footage((scan.luma if scan.small is None else scan.small)[frame])


def _carried(known: list[Line], outside: list[Line], steps: np.ndarray, bgr: np.ndarray) -> tuple[list[Line], list[Line], list[np.ndarray]] | None:
    """The lines where a page that scrolls has taken them since the look before, those it has taken over the edge, and the places of those that
    are not where they should be. What is laid over the page stays where it was. None when that is most of them: then no page scrolls."""
    way = steps[:, :2].sum(0)
    if not known or np.abs(way).max() < 1 or not _straight(steps)[np.abs(steps[:, :2]).max(1) > 0.5].all():
        return None
    (h, w), kept, gone, lost, along, stay = bgr.shape[:2], [], [], [], 0, 0
    for line in known + outside:
        goal = line.found + np.tile(way, 2)
        if abs(line.tilt) >= 4:  # its picture was turned level, so it cannot be compared in place
            (kept if (goal > 0).all() and goal[2] < w and goal[3] < h else gone).append(_put(line, goal))
            continue
        for box, room in ((goal, 0.02 * np.abs(way).max() + 3), (line.found, 0)):
            if (place := _at(line, box, room, bgr)) is not None:
                kept.append(_put(line, place))
                went = np.abs(place - line.found).max() > max(1.5, np.abs(place - goal).max())
                along, stay = along + went, stay + (not went)
                break
        else:
            if (goal > -1).all() and goal[2] < w + 1 and goal[3] < h + 1:  # where it stood, `places` tells what came instead
                lost.append(goal)
            else:
                gone.append(_put(line, goal))
    if not along and not stay:  # nothing is where it was nor where it should be: all is new
        return [], gone[-200:], [np.array([0, 0, w, h])]
    return (kept, gone[-200:], lost) if along > 2 or along > stay else None


def _at(line: Line, box: np.ndarray, room: float, bgr: np.ndarray) -> np.ndarray | None:
    """The box within `room` of this one in which the line stands, whole and with the same letters."""
    (h, w), tall = bgr.shape[:2], box[3] - box[1]
    x0, y0, x1, y1 = np.array([*np.floor(box[:2] - room), *np.ceil(box[2:] + room)]).clip(0, (w, h, w, h)).astype(int)
    scale = line.ink.shape[0] / tall
    if min(x1 - x0, y1 - y0) < 4 or (y1 - y0) * scale < line.ink.shape[0] - 1 or (x1 - x0) * scale < line.ink.shape[1] - 1:
        return None  # not whole in the picture
    size = max(line.ink.shape[1], round((x1 - x0) * scale)), max(line.ink.shape[0], round((y1 - y0) * scale))
    near = cv2.resize(cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), size)
    _, _, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(near, line.ink, cv2.TM_CCOEFF_NORMED))
    if _alike(line.ink, near[y : y + line.ink.shape[0], x : x + line.ink.shape[1]]) < 0.8:  # letters between two pixels look a little softer
        return None
    return np.array([x0 + x / scale, y0 + y / scale, x0 + x / scale + box[2] - box[0], y0 + y / scale + tall])


def _put(line: Line, place: np.ndarray) -> Line:
    """The same line with the finder's box at another place, in another size if the picture grew."""
    grow = (place[2] - place[0]) / (line.found[2] - line.found[0])
    if abs(grow - 1) < 0.01 and np.abs(place[:2] - line.found[:2]).max() < 1.5:
        return line
    x, y = (lambda v, to=to, of=of: to + (np.asarray(v) - of) * grow for to, of in zip(place, line.found[:2]))
    box = np.array([x(line.box[0]), y(line.box[1]), x(line.box[2]), y(line.box[3])])
    return replace(line, box=box, found=np.asarray(place, float), at=list(x(line.at)), edge=tuple(x(line.edge)), height=line.height * grow)


def _once(found: list[np.ndarray]) -> list[np.ndarray]:
    """Lines without those that are another one again, or a part of it."""
    order = sorted(found, key=lambda c: np.ptp(c[:, 0]), reverse=True)
    boxes, kept = np.array([_bounds(c) for c in order]).reshape(-1, 4), []
    sizes, tall = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1), boxes[:, 3] - boxes[:, 1]
    for k, a in enumerate(boxes):
        b = boxes[kept]
        both = np.prod((np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2])).clip(0), axis=1)
        again = both > 0.5 * np.maximum(sizes[k] + sizes[kept] - both, 1)
        if not (again | (both > 0.8 * sizes[k]) & (tall[kept] < 1.6 * tall[k])).any():
            kept.append(k)
    return [order[k] for k in kept]


def _labelled(lines: list[Line], before: list[Line]) -> list[Line]:
    """A number read by itself, where one with words beside it stood before, gets its words back."""
    for old in before:
        hits = list(NUMBER.finditer(old.text))
        if len(hits) != 1 or not re.search(r"[^\W\d]", old.text) or len(old.at) != len(old.text):
            continue
        a, b = hits[0].span()
        left, right = old.at[a] - old.tall, old.at[b - 1] + old.tall
        for new in lines:
            level = abs(new.middle[1] - old.middle[1]) < 0.4 * old.tall
            if level and NUMBER.fullmatch(new.text) and left < new.box[0] and new.box[2] < right:
                words = _around(old.text).replace("0", "")
                box = np.array([*np.minimum(old.box[:2], new.box[:2]), *np.maximum(old.box[2:], new.box[2:])])
                whole = replace(new, text=old.text[:a] + new.text + old.text[b:], at=[*old.at[:a], *new.at, *old.at[b:]], box=box, mask=None, tints=[])
                rest = [x for x in lines if x is not new and not (_overlap(x.box, old.box) > 0.2 and _around(x.text) == words)]
                lines = [*rest, whole]
                break
    return lines


def _went_on(job: Job, line: Line, before: int, now: int) -> np.ndarray | None:
    """The place of a line with all that is new right behind it since an earlier frame. A small letter that is typed is too little to show up as a
    change of strokes."""
    small = job.scan.small
    if small is None or abs(line.tilt) >= 4:
        return None
    scale = small.shape[2] / job.media.width
    x0, y0, y1 = (line.box[[2, 1, 3]] * scale).clip(0).astype(int)
    old, seen = small[before, y0 : y1 + 1, x0:], small[now, y0 : y1 + 1, x0:]
    new = np.flatnonzero(cv2.blur(cv2.absdiff(old, seen), (3, 3)).max(0) > 12) if seen.size else []  # cv2 gives None for an empty picture
    near = 3 * (line.box[3] - line.box[1]) * scale
    if not len(new) or new[0] > near:
        return None
    last = new[np.append(np.diff(new) > near, True).argmax()]
    return np.array([*line.box[:2], (x0 + last + 1) / scale, line.box[3]])


def _ran_on(line: Line, bgr: np.ndarray) -> bool:
    """Whether a number became another one. In small print that is too little to show up as a change of strokes."""
    if abs(line.tilt) >= 4 or not NUMBER.search(line.text):
        return False
    x0, y0, x1, y1 = (int(v) for v in line.found.clip(0, [*bgr.shape[1::-1]] * 2))
    return _alike(line.ink, _inked(bgr[y0:y1, x0:x1])) < 0.9


def _inked(crop: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (max(16, round(32 * crop.shape[1] / crop.shape[0])), 32))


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


def _as_long(old: np.ndarray, new: np.ndarray) -> bool:
    """Whether two boxes hold one line from its first to its last letter: while somebody types, each look finds a letter more."""
    return _overlap(old, new) > 0.6 and np.abs(old - new)[[0, 2]].max() < 0.4 * (new[3] - new[1])


def _seen_before(ink: np.ndarray, box: np.ndarray, known: list[Line], read: dict[int, deque[Line]]) -> Line | None:
    here = next((k for k in known if _as_long(k.found, box) and _alike(k.ink, ink) > 0.9), None)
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


def _one_script(text: str) -> str:
    """Letters that only look like Latin ones, in words that have Latin letters, as what they stand for. Each letter keeps its place."""
    text = "".join(chr(ord(c) - 0xFEE0) if "！" <= c <= "～" and (c.isalnum()) else c for c in text)
    return re.sub(r"\S+", lambda word: word[0].translate(LATIN) if re.search("[A-Za-z]", word[0]) else word[0], text)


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


def _draft(reader: Reader, crops: list[np.ndarray], boxes: list[np.ndarray], ms: float) -> list[Reading]:
    """A quick reading, good enough to follow a text. The few largest that make no sense get the better readers, whose
    answer holds for that place for a while: print that moves with the picture looks new at every look."""
    found = reader.read(crops, DRAFT) if crops else []
    lost = [i for i, (_, conf, _) in enumerate(found) if conf < 0.6 and crops[i].shape[1] > 1.3 * crops[i].shape[0]]
    lost = sorted(lost, key=lambda i: -crops[i].shape[0])[: 3 if len(crops) <= CROWD // 2 else 0]
    reader.asked = [known for known in reader.asked if ms - known[0] < 2000]
    better = {i: next((r for _, box, ink, r in reader.asked if _overlap(box, boxes[i]) > 0.4 and _alike(ink, _inked(crops[i])) > 0.5), None) for i in lost}
    fresh = [i for i in lost if not better[i] and (reader.hopeless < 2 * VAIN or crops[i].shape[0] > 45)]
    for i, reading in zip(fresh, _fair(reader, [crops[i] for i in fresh])):
        better[i] = reading
        reader.hopeless = reader.hopeless + 1 if reading[1] < 0.6 else 0
        reader.asked.append((ms, boxes[i], _inked(crops[i]), reading))
    for i, reading in better.items():
        if reading and reading[1] > found[i][1]:
            found[i] = reading
    return found


def _fair(reader: Reader, crops: list[np.ndarray]) -> list[Reading]:
    """The best reading there is. After a few lines in vain, the Hindi reader is kept for large letters."""
    found = reader.read(crops, READ) if crops else []
    lost = [i for i, (_, conf, _) in enumerate(found) if conf < 0.7 and crops[i].shape[1] > 1.3 * crops[i].shape[0]]
    if reader.vain >= VAIN:
        lost = [i for i in lost if crops[i].shape[0] > 45]
    others = models.unless_missing(reader.warnings, "Lines in Hindi were not read", lambda: reader.read([crops[i] for i in lost], READ_HINDI)) if lost else None
    for i, other in zip(lost, others or []):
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
    if re.search(f"[{WIDE}]", line.text):
        return line.conf > 0.99  # these scripts have no spaces to lose
    return line.conf > (0.99 if line.height > 0.02 * short else 0.94) and (" " in line.text or len(line.text) < 5)


def fair_copy(reader: Reader, tracks: list[Track], short: int) -> list[Track]:
    """Read each text once more with the better model, and drop what stays in doubt."""
    kept, drafts = [], [t.full for t in tracks]
    open_ = [d for t, d in zip(tracks, drafts) if not (t.counts or t.rolls or _settled(d, short) or t.crowd > FULL and d.height < 0.03 * short)]
    better = dict(zip(map(id, open_), _fair(reader, [d.crop for d in open_])))
    for track, line in zip(tracks, drafts):
        if track.counts or track.rolls:
            kept.append(track)
            continue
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
        line.text = _one_script(line.text)
        letters = sum(c.isalnum() for c in line.text)
        big = line.height > 0.04 * short
        twice = len({x.conf for x in track.lines if _plain(x.text) == _plain(line.text)}) > 1  # two looks that read the same
        if line.conf > (SURE if letters > 7 or twice and letters > 3 else 0.95) or (line.conf > 0.6 and (letters > 7 or big)) and (big or line.conf > 0.7):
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


def _may_count(line: Line) -> bool:
    """A number too unsure to be told by itself. `count` drops it unless it turns out to run."""
    line.text = _digits(line.text) if line.conf > SURE else line.text
    return line.conf > SURE and bool(re.fullmatch(r"\d\d+", line.text))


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


def _rows(crop: np.ndarray, box: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The two lines of a box in which the finder put two that stand close together: rows without a stroke run between them."""
    tall, wide = crop.shape[:2]
    if tall < 20 or wide < 1.5 * tall or wide != round(box[2] - box[0]):
        return [(crop, box)]
    strokes = np.abs(np.diff(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.int16), axis=1)).mean(1)
    full = np.flatnonzero(strokes > 0.2 * np.percentile(strokes, 90))
    gap = int(np.diff(full).argmax()) if len(full) > 1 else 0  # the widest one
    if not 0.3 * len(full) < gap + 1 < 0.7 * len(full) or full[gap + 1] - full[gap] < 2:
        return [(crop, box)]
    cut = int(full[gap] + full[gap + 1] + 1) // 2
    return [(crop[:cut], np.array([box[0], box[1], box[2], box[1] + cut])), (crop[cut:], np.array([box[0], box[1] + cut, box[2], box[3]]))]


def _measured(line: Line, crop: np.ndarray, level: bool | None = None) -> Line:
    """Fit the box to the ink, and take the letters' colour and height. A line that is not `level` keeps its box."""
    level = crop.shape[1] == round(line.box[2] - line.box[0]) if level is None else level
    if crop.shape[0] > 90:  # large letters need no more than this
        small = cv2.resize(crop, (crop.shape[1] // 2, crop.shape[0] // 2), interpolation=cv2.INTER_AREA)
        half = _measured(replace(line, box=line.box / 2, at=[x / 2 for x in line.at]), small, level)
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
    above = any(not c.islower() or c in "bdfhijklt" for c in line.text if c.isalnum() or c in "&!?@#%/()")
    below = any(c in "gjpqy@(),;/" for c in line.text)
    line.height = float((rows[-1] - rows[0] + 1) / ((1 if above else 0.74) + (0.27 if below else 0)))
    if level:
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


def _covered(a: np.ndarray, b: np.ndarray) -> float:
    """How much of the smaller box lies in the other."""
    both = np.prod((np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).clip(0))
    return float(both / max(min(np.prod(a[2:] - a[:2]), np.prod(b[2:] - b[:2])), 1))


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
    ready: int = 0  # first frame in which it is all there and at rest
    exit: str = "cut"
    back: Track | None = None  # the way it left, seen backwards
    best: Line | None = None
    crowd: int = 0  # small lines on screen with it
    counts: dict | None = None  # first and last value and speed of a number that runs
    rolls: dict | None = None  # way and speed of a line that runs through the picture
    path: list[tuple[int, float, float]] | None = None  # how far from its resting place it is at these frames, when it goes with a page that scrolls
    fixed: bool = False  # a mark that stands there through most of the video, whatever is shown
    adrift: bool = False  # it never rests in a picture that is drawn
    filmed: bool = False  # print in the scene: it comes and goes with the picture, not in a style of its own

    def _typed(self) -> Line | None:
        """The last state of a line that grew letter by letter. A cursor behind it is there in one look and gone in the next."""
        said = [line.text for line in self.lines]
        last = said[-1]
        states = [re.sub(r"\s", "", text) for k, text in enumerate(said) if text not in said[:k]]  # a space is often missed
        cursor = "lI|1"
        grew = all((len(b) >= len(a) or a[-1:] in cursor and len(b) == len(a) - 1) and b.startswith(a[:-1]) for a, b in zip(states, states[1:]) if a)
        if len(states) < 3 or not grew or len(states[-1]) < len(states[0]) + 3:
            return None
        if last and last[-1] in cursor and last[:-1] in said[said.index(last) :]:
            last = last[:-1]
        return max((line for line in self.lines if line.text == last), key=lambda line: line.conf)

    @property
    def full(self) -> Line:
        """The reading most frames agree on, among the longest ones."""
        if self.best:
            return self.best
        if typed := self._typed():
            return typed
        longest = max(len(line.text) for line in self.lines)
        votes: dict[str, float] = {}
        for line in self.lines:
            if len(line.text) >= 0.8 * longest:
                votes[line.text] = votes.get(line.text, 0) + line.conf**4
        for part in list(votes):  # a letter is sooner cut off than made up
            for whole in votes:
                sure = [line.conf for line in self.lines if line.text == whole and line.conf > 0.98]
                if part != whole and part in whole and len(sure) > 1:
                    votes[whole] += votes[part]
        best = max(votes, key=votes.get)
        return max((line for line in self.lines if line.text == best), key=lambda line: line.conf)


@lru_cache(20_000)  # every text is held against every other
def _plain(text: str) -> str:
    """Letters and digits only, without accents: the reader puts one on or leaves it out from frame to frame."""
    return "".join(c for c in normalize("NFKD", text.lower()) if c.isalnum())


def _flipped(one: Line, two: Line) -> bool:
    """Light letters became dark ones or the other way round, so it is another text. A lit word or a fade is not."""
    light, dark = sorted((np.dot(one.colour, (0.3, 0.6, 0.1)), np.dot(two.colour, (0.3, 0.6, 0.1))), reverse=True)
    return one.bright != two.bright and light - dark > 100


def _same(old: Line, new: Line) -> str:
    """`same` text, `grown` by letters at its end, or nothing."""
    a, b = _plain(old.text), _plain(new.text)
    if (digits := re.sub(r"\D", "", a)) and digits == re.sub(r"\D", "", b) and _covered(old.box, new.box) > 0.7 and SequenceMatcher(None, a, b).ratio() > 0.6:
        return "same"  # the number is the same: something passes over the words
    if not a or not b or not 0.5 < old.height / max(new.height, 1) < 2:
        return ""
    if _flipped(old, new):
        return ""
    near = np.abs(old.middle - new.middle)
    row = near[1] < 0.6 * max(old.tall, new.tall)
    if a == b:
        return "same" if near.max() < max(4 * new.tall, 80) or len(a) > 5 else ""
    if not row or _other_number(old, new):
        return ""
    starts = abs(old.box[0] - new.box[0]) < 0.8 * new.tall or near[0] < 0.8 * new.tall
    if starts and len(b) > len(a) and (SequenceMatcher(None, a, b[: len(a)]).ratio() > 0.8 or len(a) > 3 and b[1 : len(a) + 1] == a):
        return "grown"  # its first letter can be cut off while it comes in
    if starts and len(a) > len(b) and SequenceMatcher(None, b, a[: len(b)]).ratio() > 0.8 and len(b) > 1:
        return "shrunk"
    if _part_of(old, new) or _part_of(new, old):
        return "same"
    alike = SequenceMatcher(None, a, b).ratio()
    unsure = min(old.conf, new.conf) < 0.9 or _alike(old.ink, new.ink) > (0.8 if alike > 0.75 else 0.93)
    return "same" if alike > 0.6 and unsure and _overlap(old.box, new.box) > 0.4 else ""


def _part_of(part: Line, whole: Line) -> bool:
    """The part is the middle or the end of the whole, read before or after the rest was clear: its letters stand where they stand there."""
    shared = _shared(part.text, whole.text)
    if not shared or len(part.at) != len(part.text) or len(whole.at) != len(whole.text):
        return False
    a, b, size = shared
    return b > a and size >= len(part.text) - 2 and np.abs(np.subtract(part.at[a : a + size], whole.at[b : b + size])).max() < 0.5 * whole.tall


def _other_number(old: Line, new: Line) -> bool:
    """The same words around another number, and not one number misread."""
    if min(old.conf, new.conf) < SURE or _around(old.text) != _around(new.text) or re.sub(r"\D", "", old.text) == re.sub(r"\D", "", new.text):
        return False
    return _alike(old.ink, new.ink) < 0.93


def _around(text: str) -> str:
    """What stands around the numbers, each of them a 0. Marks and gaps come and go from reading to reading."""
    return re.sub(r"[^\w#%$€£¥]", "", NUMBER.sub("0", text)).lower()


def _both_places(page: np.ndarray | None, line: Line, frame: int) -> list[Line]:
    """A line where it was read, and where a scroll since then has taken it."""
    if line.found is None or page is None:
        return [line]
    way = page[line.frame + 1 : frame + 1].sum(0)
    return [line, _put(line, line.found + np.tile(way, 2))] if np.abs(way).max() > 2 else [line]


def link(job: Job, seen: dict[int, list[Line]], moments: list[int], page: np.ndarray | None = None) -> list[Track]:
    done: list[Track] = []
    live: list[Track] = []
    missed: dict[int, int] = {}
    for place, moment in enumerate(moments):
        lines = list(seen.get(moment, []))
        olds = [_both_places(page, t.lines[-1], moment) for t in live]
        pairs = [
            (near, k, i)
            for k, t in enumerate(live)
            for i, line in enumerate(lines)
            for near, old in [min(((np.abs(x.middle - line.middle).sum(), x) for x in olds[k]), key=lambda v: v[0])]
            if _same(old, line) and not any(_other_number(x, line) for x in t.lines[-3:])
        ]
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
                lost = job.media.times[min(moment, len(job.media.times) - 1)] - job.media.times[track.lines[-1].frame]
                if missed[id(track)] > 1 and lost > LOST:
                    done.append(track)
                    continue
            still.append(track)
        before = moments[max(0, place - 2)] if place else 0
        live = still + [Track([line], before=before) for i, line in enumerate(lines) if i not in used_l]
    for track in live:
        if id(track) not in missed:
            track.after = len(job.media.times)
    return done + live


def roll(job: Job, tracks: list[Track]) -> list[Track]:
    """Tell a line that runs through the picture, such as a news ticker, as one text, put together from the parts that were read."""
    strips: list[list[tuple[Line, float, Track]]] = []
    live, times = [], job.media.times
    moving = [t for t in tracks if len(t.lines) < 3 or max(abs(_went(a, b)) for a, b in [*zip(t.lines, t.lines[1:]), (t.lines[0], t.lines[-1])]) > 0.5 * t.lines[0].tall]  # what stands still is no such line
    for line, track in sorted(((x, t) for t in moving for x in t.lines), key=lambda p: p[0].frame):
        live = [s for s in live if times[line.frame] - times[s[-1][0].frame] < PASSING]
        ways = []
        for strip in live:
            old = strip[-1][0]
            level = abs(old.middle[1] - line.middle[1]) < 0.3 * line.tall and 0.75 < old.height / max(line.height, 1) < 1.33
            if level and line.frame > old.frame and (shared := _shared(old.text, line.text)):
                a, b, size = shared
                moved = np.subtract(line.places[b : b + size], old.places[a : a + size])
                grows = a == b == 0 and size > len(old.text) - 2 and abs(line.middle[0] - old.middle[0]) < abs(np.median(moved)) / 4  # a centred line, word by word
                along = sum(m for _, m, _ in strip) / max(times[old.frame] - times[strip[0][0].frame], 1) * (times[line.frame] - times[old.frame])
                astray = len(strip) > 2 and abs(float(np.median(moved)) - along) > max(line.tall, 0.5 * abs(along))  # the next copy of it
                if np.ptp(moved) < line.tall and not grows and not astray:
                    ways.append((abs(float(np.median(moved))), len(ways), strip, float(np.median(moved))))
        if ways:  # of two copies in the picture at once the nearer one is the one it was
            _, _, strip, moved = min(ways)
            strip.append((line, moved, track))
        else:
            live.append([(line, 0.0, track)])
            strips.append(live[-1])
    whole = _one_ticker([r for s in strips if len(s) > 2 and (r := _rolled(job, s))])
    parts = {id(part) for _, taken in whole for part in taken}
    for ticker, _ in whole:  # what was seen of it too briefly to tell how it goes
        line, said = ticker.full, 2 * _plain(ticker.full.text)
        for part in (t for t in moving if id(t) not in parts and ticker.first <= t.lines[0].frame <= ticker.last):
            cut = part.full.box[0] < 0.3 * line.tall or part.full.box[2] > job.media.width - 0.3 * line.tall  # its letters at the edge are misread
            if abs(part.full.middle[1] - line.middle[1]) < 0.3 * line.tall and (cut or _plain(part.full.text) in said):
                parts.add(id(part))
    return [t for t in tracks if id(t) not in parts] + [t for t, _ in whole]


def _one_ticker(found: list[tuple[Track, list[Track]]]) -> list[tuple[Track, list[Track]]]:
    """Copies of one text that follow each other through the same row, at one pace, as one text that repeats."""
    kept: list[tuple[Track, list[Track]]] = []
    for track, parts in sorted(found, key=lambda f: f[0].first):
        line, way = track.full, track.rolls
        for other, taken in kept:
            old, run = other.full, other.rolls
            row = abs(old.middle[1] - line.middle[1]) < 0.3 * line.tall and run["to"] == way["to"] and 0.8 < run["per_second"] / max(way["per_second"], 1) < 1.25
            said, more = sorted((_plain(old.text), _plain(line.text)), key=len)
            if row and track.first <= other.last and (said in more or SequenceMatcher(None, said, more, False).ratio() > 0.8):
                other.best = max(old, line, key=lambda x: len(x.text))
                other.last, other.after, other.rolls = max(other.last, track.last), max(other.after, track.after), run | {"repeats": True}
                taken += parts
                break
        else:
            kept.append((track, parts))
    return kept


def _went(old: Line, new: Line) -> float:
    """How far to the side the letters went that both readings have. The box of a line as wide as the picture never moves."""
    if not (shared := _shared(old.text, new.text)):
        return float(max((new.box - old.box)[[0, 2]], key=abs))  # one of its ends may be held by the edge of the picture
    a, b, size = shared
    return float(np.median(np.subtract(new.places[b : b + size], old.places[a : a + size])))


def _shared(one: str, two: str) -> tuple[int, int, int] | None:
    """Where the longest stretch that both texts have stands in each, and its length."""
    hit = SequenceMatcher(None, one, two, autojunk=False).find_longest_match()
    return (hit.a, hit.b, hit.size) if hit.size > 4 else None


def _rolled(job: Job, strip: list[tuple[Line, float, Track]]) -> tuple[Track, list[Track]] | None:
    """The whole line, when it moves on all the time and more or less of it is seen, and the texts it takes the place of."""
    lines, moves = [line for line, _, _ in strip], np.array([move for _, move, _ in strip[1:]])
    took = np.diff([job.media.times[x.frame] for x in lines])
    pace = moves / np.maximum(took, 1)
    if abs(moves.sum()) < 3 * lines[0].tall or (np.sign(moves) != np.sign(moves.sum())).mean() > 0.1 or took.sum() < 1500:
        return None
    if np.median(np.abs(pace - np.median(pace))) > 0.3 * abs(np.median(pace)):
        return None  # a page that is scrolled goes by fits and starts
    left, text = moves.sum() < 0, lines[0].text
    for line in lines[1:]:  # joined in the middle of what they share: letters at the edge of the picture are cut
        near = max(0, len(text) - len(line.text) - 9) if left else 0
        if shared := _shared(text[near:] if left else text[: len(line.text) + 9], line.text):
            a, b, size = shared
            a, b = near + a + size // 2, b + size // 2
            text = text[:a] + line.text[b:] if left else line.text[:b] + text[a:]
    if len(text) < 1.15 * min(len(line.text) for line in lines):
        return None  # always seen whole: it only slides
    period = next((p for p in range(8, len(text) - 7) if np.mean([x == y for x, y in zip(text, text[p:])]) > 0.85), None)
    times, wide = job.media.times, job.media.width
    first, last = lines[0], lines[-1]
    speed = moves.sum() / (times[last.frame] - times[first.frame])  # px a ms
    begun = times[first.frame] - ((wide - first.box[0]) if left else first.box[2]) / abs(speed)
    done = times[last.frame] + (last.box[2] if left else wide - last.box[0]) / abs(speed)
    box = np.array([*np.min([x.box[:2] for x in lines], 0), *np.max([x.box[2:] for x in lines], 0)])
    told = replace(max(lines, key=lambda x: x.conf), text=text[:period].strip(), at=[], box=box, mask=None, tints=[])
    way = {"to": "left" if left else "right", "per_second": round(abs(speed) * 1000), "repeats": period is not None}
    track = Track([first, last], best=told, rolls=way, enter="slide", exit="slide" if done < times[-1] else "cut")
    cuts = [0, *(int(np.searchsorted(times, e.start - 1)) for e in job.of("cut")), len(times)]
    track.first = max(int(np.searchsorted(times, begun)), max(c for c in cuts if c <= first.frame))
    track.last = min(int(np.searchsorted(times, done)), min(c for c in cuts if c > last.frame))
    track.before, track.after = track.first, track.last
    return track, [t for _, _, t in strip]


def _value(number: str) -> float:
    """What a printed number is worth, in seconds when it is a clock."""
    total = 0.0
    for part in number.split(":"):
        part = re.sub(r"[.,](?=\d{3}(?:\D|$))", "", part) if part.count(",") + part.count(".") > 1 or "," in part else part
        whole, _, rest = part.replace(",", ".").partition(".")
        total = 60 * total + float(f"{whole or 0}.{rest.replace('.', '') or 0}")
    return total


def _climb(values: list[float]) -> list[int]:
    """Places of the longest run that never falls."""
    tails: list[float] = []
    ends: list[int] = []
    before = []
    for i, v in enumerate(values):
        k = bisect_right(tails, v)
        tails[k:], ends[k:] = [v, *tails[k + 1 :]], [i, *ends[k + 1 :]]
        before.append(ends[k - 1] if k else -1)
    run, i = [], ends[-1] if ends else -1
    while i >= 0:
        run.append(i)
        i = before[i]
    return run[::-1]


def count(job: Job, reader: Reader, tracks: list[Track]) -> list[Track]:
    """Tell the values of a number that runs, such as a clock or a percentage, as one text."""
    chains: list[list[Track]] = []
    for track in sorted(tracks, key=lambda t: t.lines[0].frame):
        line = track.lines[0]
        for chain in chains:
            old = chain[-1].lines[-1]
            gap = job.media.times[line.frame] - job.media.times[old.frame]
            if 0 < gap < 2 * TICK and _other_number(old, line) and _in_place(old, line):
                chain.append(track)
                break
        else:
            chains.append([track])
    runs = [c for c in chains if len(c) > 1]
    seen = _reread(job, reader, [(c, _inside(job, c)) for c in runs])
    runs = [c for c in runs if len({t.lines[0].text for t in c} | {text for _, text, _ in seen[id(c)]}) > 2]
    for key, more in _reread(job, reader, [(c, _outside(job, c)) for c in runs]).items():
        seen[key] += more
    path: dict[int, np.ndarray] = {}  # where a followed number was
    followed: list[Track] = []
    for chain in chains:
        ran = any(chain is c for c in runs)
        whole = _counted(job, chain, seen[id(chain)]) if ran else None
        for track in [] if whole else chain:
            if _passes_by(job, track, tracks) and not _on(path, track.lines[0]):
                more = _pursued(job, reader, track)
                if whole := _counted(job, [track], more):
                    path |= {f: box for f, _, box in more}
                    followed.append(whole)
                    break
        if whole := whole or (_counted(job, chain, seen[id(chain)], steps_too=True) if ran and not _on(path, chain[0].lines[0]) else None):
            chain[:] = [whole]
    rest = [t for chain in chains for t in chain if not any(t is f for f in followed)]
    return followed + [t for t in rest if (t.counts or any(map(_believable, t.lines))) and not _on(path, t.lines[0])]


def _on(path: dict[int, np.ndarray], line: Line) -> bool:
    """Whether a line is one more reading of a number that was followed."""
    near = min(path, key=lambda f: abs(f - line.frame), default=None)
    return near is not None and abs(near - line.frame) < 15 and np.abs((path[near][:2] + path[near][2:]) / 2 - line.middle).max() < 2 * line.tall


def _passes_by(job: Job, track: Track, tracks: list[Track]) -> bool:
    """A number by itself that is soon lost again, such as the display of something held in a hand."""
    line, short, small = track.lines[0], 1000 / job.media.frame_ms, job.scan.small
    beside = sum(t.lines[0].frame <= line.frame < t.after for t in tracks)
    alone = len(_around(line.text)) < 3 and len(re.sub(r"\D", "", line.text)) > 1 and track.after - line.frame < short and beside < 5
    alone &= 8 * line.tall < min(job.media.width, job.media.height)  # else the field it is looked for in is the whole picture, and it has nowhere to go
    if not alone or small is None:
        return alone
    # A label that comes and goes is still in between. What runs, or is held in a hand, is not.
    x0, y0, x1, y1 = (int(v) for v in (line.box + line.tall * np.array([-1, -1, 1, 1])).clip(0) * small.shape[2] / job.media.width)
    around = small[line.frame : max(track.after - 1, line.frame + round(short / 3)), y0 : y1 + 1, x0 : x1 + 1]
    return sum(_changed(a, b) > QUIET for a, b in zip(around, around[1:])) > len(around) / 4


def _pursued(job: Job, reader: Reader, track: Track) -> list[tuple[int, str, np.ndarray | None]]:
    """Read such a number every tenth of a second before and after, wherever it goes, until it is lost, stands still or the shot ends."""
    media, step, around = job.media, max(1, round(100 / job.media.frame_ms)), _around(track.lines[0].text)
    cuts = [0, *(int(np.searchsorted(media.times, e.start - 1)) for e in job.of("cut")), len(media.times)]
    found = []
    ends = [(way, line, max(c for c in cuts if c <= line.frame), min(c for c in cuts if c > line.frame)) for way, line in ((-1, track.lines[0]), (1, track.lines[-1]))]
    further = lambda last, way, low, high, many: sorted({min(max(last + way * k * step, low), high - 1) for k in range(1, many + 1)}, reverse=way < 0)
    # every fetch is decoded from a key frame on: so half a second on both sides is one, and then, going back, as much as memory takes
    fetched = {i for way, line, *shot in ends for i in further(line.frame, way, *shot, 5)}
    held = {f.index: f for f in media.frames(pick=fetched)}
    for way, line, low, high in ends:
        middle, last, missed, same = line.middle, line.frame, 0, 0
        while missed < 15 and same < 15 and low <= last + way < high and (found or not missed):
            ahead = further(last, way, low, high, 5 if not found else 10 if way < 0 else 100)  # half a second first. Forward, one decode does it all
            if way < 0 and not fetched.issuperset(ahead):
                fetched = set(further(last, way, low, high, max(10, HELD // (media.width * media.height * 3))))
                held = {f.index: f for f in media.frames(pick=fetched)}
            last, missed = ahead[-1], missed + 1  # also when none of them can be decoded
            for frame in [held[i] for i in ahead if i in held] if fetched.issuperset(ahead) else early(media.frames(pick=set(ahead))):
                missed += 1
                x0, y0 = np.maximum(middle - (5 * line.tall, 4 * line.tall), 0).astype(int)
                x1, y1 = (middle + (5 * line.tall, 4 * line.tall)).astype(int)
                near = frame.image[y0:y1, x0:x1, ::-1].copy()
                crops = [_upright(near, c) for c in _joined(reader.find(near, 1))]
                crops = [(crop, box + (x0, y0, x0, y0)) for crop, box in crops if 0.6 < (box[3] - box[1]) / (line.found[3] - line.found[1]) < 1.6]
                reads = [(_digits(text), box) for (text, conf, _), (_, box) in zip(reader.read([c for c, _ in crops], DRAFT) if crops else [], crops) if conf > 0.6]
                reads = [(text, box) for text, box in reads if _around(text) == around]
                if reads:
                    text, box = min(reads, key=lambda r: np.abs((r[1][:2] + r[1][2:]) / 2 - middle).sum())
                    same = same + 1 if found and found[-1][1] == text else 0
                    middle, missed = (box[:2] + box[2:]) / 2, 0
                    found.append((frame.index, text, box))
                if missed >= 15 or same >= 15:
                    break
    return found


def _digits(text: str) -> str:
    """Letters that the reader takes for digits, where a digit stands beside them."""
    return text.translate(str.maketrans("OoQSsBIlZ", "000558112")) if any(c.isdigit() for c in text) else text


def _in_place(old: Line, new: Line) -> bool:
    """One of the ends or the middle stays where it was, and so does the size."""
    aside = min(abs(old.box[0] - new.box[0]), abs(old.box[2] - new.box[2]), abs(old.middle[0] - new.middle[0]))
    return aside < 0.5 * new.tall and abs(old.middle[1] - new.middle[1]) < 0.3 * new.tall and 0.6 < old.height / max(new.height, 1) < 1.6


def _inside(job: Job, chain: list[Track]) -> list[int]:
    """Frames between two values that were seen, where others may have shown."""
    lines, apart = [line for t in chain for line in t.lines], max(1, round(100 / job.media.frame_ms))
    pairs = [(old.frame, new.frame) for old, new in zip(lines, lines[1:]) if old.text != new.text]
    return [i for a, b in pairs for i in range(a + 1, b, max(apart, (b - a) // 20))]


def _outside(job: Job, chain: list[Track]) -> list[int]:
    """Frames before the first value that was seen and after the last."""
    first, last, reach = chain[0].lines[0].frame, chain[-1].lines[-1].frame, round(1500 / job.media.frame_ms)
    return [*range(max(chain[0].before + 1, first - reach), first), *range(last + 1, min(chain[-1].after, last + reach))]


def _reread(job: Job, reader: Reader, asked: list[tuple[list[Track], list[int]]]) -> dict[int, list[tuple[int, str, np.ndarray | None]]]:
    """Read the place of each chain in the frames asked for."""
    wanted: dict[int, list[tuple[int, np.ndarray, bool]]] = {}
    for chain, frames in asked:
        lines = [line for t in chain for line in t.lines]
        box = np.array([*np.min([x.box[:2] for x in lines], 0), *np.max([x.box[2:] for x in lines], 0)])
        grows = np.ptp([x.box[2] - x.box[0] for x in lines]) > 0.4 * lines[0].tall
        box = (box + (0.25 if grows else 0.1) * lines[0].tall * np.array([-1, -1, 1, 1])).clip(0).astype(int)
        for i in frames:
            wanted.setdefault(i, []).append((id(chain), box, grows))
    found: dict[int, list[tuple[int, str, np.ndarray | None]]] = {id(c): [] for c, _ in asked}
    crops, whose = [], []
    for frame in job.media.frames(pick=set(wanted)) if wanted else ():
        for key, (x0, y0, x1, y1), grows in wanted[frame.index]:
            around = frame.image[y0:y1, x0:x1, ::-1].copy()
            if grows:  # a shorter number leaves room, and what is seen there would be read as a digit
                lines = _joined(reader.find(around, 1 if y1 - y0 < 90 else 0.5))
                around = _upright(around, max(lines, key=cv2.contourArea))[0] if lines else None
            if around is not None:
                crops.append(around)
                whose.append((key, frame.index))
    for (key, frame), (text, conf, _) in zip(whose, reader.read(crops, DRAFT) if crops else []):
        if conf > SURE:
            found[key].append((frame, text, None))
    return found


def _counted(job: Job, chain: list[Track], more: list[tuple[int, str, np.ndarray | None]], steps_too: bool = False) -> Track | None:
    """The chain as one text, when its values climb or fall steadily, or (`steps_too`) step from one to the next in small print, as in a game."""
    around, times = _around(chain[-1].lines[0].text), job.media.times
    lines = [line for t in chain for line in t.lines if _around(line.text) == around]
    where = {f: box for f, _, box in more if box is not None}
    seen = sorted({(line.frame, line.text) for line in lines} | {(f, text) for f, text, _ in more if _around(text) == around})
    printed = np.array([NUMBER.findall(text) for _, text in seen])
    which = int(np.argmax([len(set(column)) for column in printed.T]))
    said = [str(n) for n in printed[:, which]]
    if sum(not FORM.fullmatch(n) for n in said) > 0.25 * len(said):
        return None  # a list of figures, or one number that is hard to read
    counts: dict = {}
    kept = _steady(said, [times[f] for f, _ in seen])
    if kept:
        steps = _first_seen(said, kept)
        ms, values = np.array([times[seen[k][0]] for k in steps]), np.array([_value(said[k]) for k in steps])
        rest = np.diff(ms) > max(700, 4 * np.median(np.diff(ms)))
        went, took = np.diff(values)[1:][~rest[1:]], np.diff(ms)[1:][~rest[1:]]  # the first may have been there before the text came
        went, took = (went, took) if len(went) else (np.diff(values), np.diff(ms))
        counts["per_second"] = float(f"{1000 * went.sum() / took.sum():.3g}")
        stays = [n for n in np.flatnonzero(rest) if n]
    elif steps_too and lines[0].height < 0.05 * min(job.media.width, job.media.height):
        read = {line.frame for line in lines}
        odd = {k for k in range(1, len(said) - 1) if seen[k][0] not in read and said[k - 1] != said[k] != said[k + 1]}
        kept = [k for k in range(len(said)) if k not in odd]
        steps = _first_seen(said, kept)
        stays = list(range(len(steps)))
    if not kept or len({_value(said[k]) for k in steps}) < 3:  # 0, 00 and 000 are one number, read three times
        return None
    ends = [replace(line, frame=seen[k][0], text=seen[k][1]) for line, k in ((lines[0], kept[0]), (lines[-1], kept[-1]))]
    ends = [replace(x, box=where[x.frame], found=where[x.frame], mask=None) if x.frame in where else x for x in ends]

    def turn(n: int) -> float:
        """When the value of step `n` came."""
        if not n:
            return float(times[ends[0].frame])
        old, new = (seen[k][0] for k in (kept[kept.index(steps[n]) - 1], steps[n]))
        return float(times[new if where else _border(job, replace(lines[0], frame=old), replace(lines[-1], frame=new))])

    if stays and len(steps) <= 40:
        until = [turn(n + 1) if n + 1 < len(steps) else float(times[min(max(chain[-1].after, ends[1].frame + 1), len(times) - 1)]) for n in stays]
        counts["stays"] = [[said[steps[n]], turn(n), z] for n, z in zip(stays, until)]
    inner = [line for line in lines if ends[0].frame < line.frame < ends[1].frame]
    counts = {"from": said[kept[0]], "to": said[kept[-1]]} | counts | {"which": which}
    before, after = min(chain[0].before, ends[0].frame), max(chain[-1].after, ends[1].frame + 1)
    return Track([ends[0], *inner, ends[1]], before=before, after=after, counts=counts)


def _first_seen(said: list[str], kept: list[int]) -> list[int]:
    return [k for n, k in enumerate(kept) if not n or said[k] != said[kept[n - 1]]]


def _steady(said: list[str], ms: list[float]) -> list[int] | None:
    """The readings of a number that climbs or falls all the time, and faster than one reads it. Misread ones are left out."""
    values = [_value(n) for n in said]
    up, down = _climb(values), _climb([-v for v in values])
    kept = max(up, down, key=lambda run: (len({values[k] for k in run}), len(run)))
    steps = _first_seen(said, kept)
    typed = sum(said[b].startswith(said[a]) or said[b].endswith(said[a]) for a, b in zip(steps, steps[1:]))
    if len(steps) < 3 or len(kept) < 0.7 * len(said) or typed > len(steps) / 2 or np.median(np.diff([ms[k] for k in steps])) > TICK:
        return None
    jumps = np.abs(np.diff([values[k] for k in steps]))
    return kept if jumps.max() <= 0.75 * jumps.sum() else None  # one leap and little else: two numbers, or one misread


# Exact times


def _follow_width(width: int, height: int) -> int:
    """About FOLLOW on the short side. A whole fraction: any other takes twenty times as long to make."""
    return width // max(1, round(min(width, height) / FOLLOW))


def follow(job: Job, tracks: list[Track], page: np.ndarray | None = None) -> None:
    """Find the frame each word arrives and each line leaves. Large letters are followed in the scan's copies, small ones
    in one more pass over the frames that matter."""
    media, small = job.media, job.scan.small
    total = len(media.times)
    reach, longer = max(2, round(1500 / media.frame_ms)), max(1, round(1000 / media.frame_ms))
    cuts = [int(np.searchsorted(media.times, e.start - 1)) for e in job.of("cut")]
    drift = np.cumsum(job.scan.change)
    work = []
    for track in (t for t in tracks if not t.rolls):
        lines = track.lines
        slight = track.full.height < SMALL * min(media.width, media.height)
        work.append((max(track.before, lines[0].frame - (reach // 3 if slight else reach)), lines[0].frame, track, None, lines[0]))
        for old, new in zip(lines, lines[1:]):
            if not track.counts and len(_plain(new.text)) > len(_plain(old.text)) and _same(old, new) == "grown":
                work.append((max(old.frame, new.frame - reach), new.frame, track, old, new))
        early = lines[:1] if track.counts else [x for x in lines if x.frame <= lines[0].frame + 2 * reach]
        whole = max(len(x.text) for x in early)
        rest = max((x for x in early if len(x.text) >= whole - 1), key=lambda x: (x.conf > SURE, x.frame))
        track.filmed = _filmed(job, track, cuts, page)
        if not track.filmed and not slight and (track.crowd <= FULL or track.full.height > 0.03 * min(media.width, media.height)):
            work.append((max(track.before, lines[0].frame - reach), rest.frame, track, "enter", rest))
        late = lines[-1:] if track.counts else [x for x in lines if x.frame >= lines[-1].frame - 2 * reach]
        late = [x for x in late if len(x.text) >= max(len(y.text) for y in late) - 1]
        full = [x for x in late if x.ink.std() >= 0.9 * max(y.ink.std() for y in late)][-1]  # not one already fading
        large = small is not None and full.height * small.shape[2] / media.width >= READABLE
        begin = max(lines[0].frame, full.frame - longer) if large else full.frame
        end = min(track.after + (longer // 4 if large else 1), lines[-1].frame + 2 * reach, total - 1)
        work.append((begin, end, track, "leave", full))
        track.last = track.after
    work.sort(key=lambda w: w[1])

    ratio = media.width / small.shape[2] if small is not None else 0

    def near(rows: list[tuple]) -> list[tuple]:
        """All of one text in the small copies, in its order. Gives back what has to be looked at closer."""
        closer = []
        for a, b, track, how, line in rows:
            if not ratio or line.height / ratio < READABLE:
                closer.append((a, b, track, how, line))
                continue
            follower, more = Follower(track, line, {i: small[i] for i in range(a, b + 1)}, ratio, cuts, drift, media.frame_ms), longer
            told = follower.settle(how)
            while how == "leave" and b < min(track.last, total - 1) and (more == longer or follower.held > 0.5):  # no longer read, but still there
                b, more = min(b + more, total - 1), 2 * more
                follower = Follower(track, line, {i: small[i] for i in range(a, b + 1)}, ratio, cuts, drift, media.frame_ms)
                told = follower.settle(how)
            if not told and line.height > SMALL * min(media.width, media.height):
                closer += [(a, b, *w[2:]) if w[3] == how == "leave" else w for w in rows if (w[3] == "leave") == (how == "leave")]
        return closer

    own: dict[int, list[tuple]] = {}
    for row in work:
        own.setdefault(id(row[2]), []).append(row)
    with ThreadPoolExecutor(1 if job.alone else PARTS) as pool:  # no text needs to know of another here
        closer = deque(sorted((row for rows in pool.map(near, own.values()) for row in rows), key=lambda w: w[1]))
    width = _follow_width(media.width, media.height)
    needed = {i for a, b, *_ in closer for i in range(a, b + 1)}
    held: dict[int, np.ndarray] = {}
    for frame in media.frames(width=width, fmt="gray", pick=needed):
        held[frame.index] = frame.image
        while closer and closer[0][1] <= frame.index:
            a, b, track, how, line = closer.popleft()
            Follower(track, line, {i: held[i] for i in range(a, b + 1) if i in held}, media.width / width, cuts, drift, media.frame_ms).settle(how, True)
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


def _border(job: Job, old: Line, new: Line) -> int:
    """The frame in which one line turns into the next. Lines that differ by a letter are too alike to be told apart by their looks."""
    frames, _, luma, ratio = job.scan.window(job.media.times[old.frame], job.media.times[new.frame] + 1)
    box = np.array([*np.minimum(old.box[:2], new.box[:2]), *np.maximum(old.box[2:], new.box[2:])]) / ratio
    x0, y0, x1, y1 = (int(v) for v in np.ceil(box))
    part = luma[:, y0:y1, x0:x1].astype(np.float32)
    way = part[-1] - part[0]
    if np.abs(way).max() < 1:
        return new.frame
    way[np.abs(way) < 0.5 * np.abs(way).max()] = 0
    share = ((part - part[0]) * way).sum((1, 2)) / max(float((way * way).sum()), 1)
    return int(frames[np.argmax(share > 0.5)])


def settle(job: Job, tracks: list[Track]) -> None:
    """A text cannot start under the one it replaces. Then what grew in strength faded in."""
    for track in (t for t in tracks if not t.rolls):
        read = track.lines[0].frame
        for old in tracks:
            in_place = old is not track and old.exit == "cut" and _overlap(old.full.box, track.full.box) > 0.2 and not (_begins(old.full, track.full) or _plain(old.full.text) == _plain(track.full.text))
            if in_place and track.first < old.last <= read and old.lines[0].frame < read:
                track.first = old.last
            elif in_place and old.lines[-1].frame < read < old.last:
                old.last = track.first = _border(job, old.lines[-1], track.lines[0])
        track.words = [(w, max(f, track.first)) for w, f in track.words]
        if track.enter == "cut" and (begun := _faded(track)) is not None:
            track.enter, track.first = "fade", min(track.first, begun)
    for track in tracks:
        if track.exit == "cut" and track.back and (begun := _faded(track.back)) is not None:
            track.exit, track.last = "fade", max(track.last, len(job.media.times) - begun)


def _faded(track: Track) -> int | None:
    """The first frame that shows it, when it grew in strength step by step from there. A slow fade has some frames between two steps."""
    rise, longest = [], []
    for i in sorted(i for i in track.power if i >= track.first - 1):
        near = rise and i - rise[-1] <= 8
        if near and abs(track.power[i] - track.power[rise[-1]]) <= 0.02:
            continue
        rise = [*rise, i] if near and track.power[i] > track.power[rise[-1]] else [i]
        longest = max(longest, rise, key=len)
    if len(longest) < 4 or longest[0] > track.first + 1:
        return None
    power = [track.power[i] for i in longest]
    if power[-1] - power[0] <= 0.5 or np.diff(power).max() > 0.45 * (power[-1] - power[0]):  # one jump is a cut
        return None
    first = next(i for i in sorted(track.power) if i >= longest[0] and track.power[i] > 0.04)
    while 0.02 < track.power.get(first - 1, 0) < track.power[first]:  # too faint to be told from the picture, had it not grown on
        first -= 1
    return first


def lay(job: Job, tracks: list[Track]) -> list[Track]:
    """Tell what was laid over the picture from print in the scene. The first keeps its place on the screen whatever goes on
    behind it, or moves and leaves what is behind it where it is. It is followed past cuts and pale stretches. The second goes
    where things and the camera go, and what is round it goes along: it has no style of its own, and neither has what stands
    beside it on the same board."""
    small, times = job.scan.small, job.media.times
    if small is None:
        return _lay_by_place(tracks)
    ratio, cuts, drift = job.media.width / small.shape[2], [int(np.searchsorted(times, e.start - 1)) for e in job.of("cut")], np.cumsum(job.scan.change)
    stands, over = {}, set()
    for track in tracks:
        if track.rolls or track.counts or track.path or track.last - track.first < 3:
            continue
        line = _resting(track)
        follower = Follower(track, line, {line.frame: small[line.frame]}, ratio, cuts, drift)
        stands[id(track)] = None if track.filmed or line.height / ratio < 2 else _stands(track, follower, small)
        if stands[id(track)] is False and not _goes_along(track, follower, small):
            over.add(id(track))
    for track in (t for t in tracks if t.counts and not t.filmed and len(t.lines) > 2):
        places = np.array([(x.found[:2] + x.found[2:]) / 2 if x.found is not None else x.middle for x in track.lines])
        if np.ptp(places, axis=0).max() > 0.6 * track.full.tall and _footage(small[_resting(track).frame]):
            track.filmed = True  # the display of a thing that is carried about
    sure = [t for t in tracks if stands.get(id(t))]
    for track in (t for t in tracks if stands.get(id(t)) is False and not any(_in_series(t, o) for o in sure)):
        track.filmed = id(track) not in over and track.crowd <= FULL and _footage(small[_resting(track).frame]) and _on_things(_resting(track))
        track.adrift = not track.filmed
        track.enter, track.exit = (way if way != "slide" else "cut" for way in (track.enter, track.exit))  # it never comes to rest: that is the picture moving
    for track in sure:
        board = _dull(_resting(track)) and not any(_in_series(track, o) for o in sure if o is not track) and any(o.filmed and (_beside(track, o, cuts) or _says_it_too(track, o, cuts)) for o in tracks)
        if (board or _belongs_to(track, [0, *cuts, len(small)], tracks)) and _footage(small[_resting(track).frame]):
            track.filmed, stands[id(track)] = True, None
    sure = [t for t in sure if not t.filmed]
    for track in list(tracks):  # a second text in the place of one that stands there
        if any(o is not track and _plain(track.full.text) in _plain(o.full.text) and _covered(track.full.box, o.full.box) > 0.5 and o.first <= track.first + 2 and track.last <= o.last + 2 for o in sure):
            tracks = [t for t in tracks if t is not track]
            sure = [t for t in sure if t is not track]
    for track in tracks:  # the rest of a board, or of a list that is drawn over the picture
        beside = [o for o in tracks if o is not track and (o.filmed or id(o) in over) and _beside(track, o, cuts)] if not (track.rolls or track.path or stands.get(id(track))) else []
        if beside and not any(id(o) in over for o in beside):
            if _footage(small[_resting(track).frame]):
                track.filmed = track.last - track.first < 3 or not any(track.first < c < track.last for c in cuts)
        elif beside and track.adrift is False and stands.get(id(track)) is False:
            track.filmed = False
    for track in tracks:
        if track.filmed:
            track.enter = track.exit = "cut"
            track.words = [(w, track.first) for w, _ in track.words]
            track.adrift = False
    _keep_to_shots(tracks, stands, small, ratio, cuts, drift)
    _one_card(job, tracks, stands, [0, *cuts, len(small)], round(1500 / job.media.frame_ms))
    tracks = _fixed(tracks, stands, small, ratio, cuts, drift, round(8000 / job.media.frame_ms))
    return _carried_on(tracks, stands, small, ratio, cuts, drift, round(2500 / job.media.frame_ms))


def _lay_by_place(tracks: list[Track]) -> list[Track]:
    """The same from where each look found the line. All there is for videos too long to keep small copies of."""
    for track in tracks:
        places = [(x.found[:2] + x.found[2:]) / 2 for k, x in enumerate(track.lines) if x.found is not None and (not k or x.ink is not track.lines[k - 1].ink)]
        if track.filmed or track.rolls or track.counts or len(places) < 3:
            continue
        away = np.abs(np.array(places) - np.median(places, axis=0)).max(1)
        if (away > 0.25 * _resting(track).tall).mean() > 0.4:
            track.filmed = track.crowd <= FULL and _on_things(_resting(track))
            track.adrift = not track.filmed
            track.enter, track.exit = (way if track.adrift and way != "slide" else "cut" for way in (track.enter, track.exit))
    return tracks


def _belongs_to(track: Track, edges: list[int], tracks: list[Track]) -> bool:
    """Whether a line that stands still is on a thing in a shot with a still camera: it is there just as long as the shot, in
    no series and nowhere else, and has the dull light of a thing. What is laid over stands out with all there is."""
    fills = any(abs(track.first - a) <= 2 and abs(track.last - b) <= 2 for a, b in zip(edges, edges[1:])) and len(edges) > 2
    if not fills or any(_in_series(track, o) for o in tracks if o is not track):
        return False
    return _dull(_resting(track)) and _on_things(_resting(track))


def _dull(line: Line) -> bool:
    """Whether letters and ground have the light of a thing, not the full light and dark of a graphic."""
    grey = cv2.cvtColor(line.crop, cv2.COLOR_BGR2GRAY)
    return float(np.percentile(grey, 97)) - float(np.percentile(grey, 3)) < 120


def _says_it_too(one: Track, two: Track, cuts: list[int]) -> bool:
    """Whether two lines say the same in one shot, as posters side by side do."""
    alike = SequenceMatcher(None, _plain(one.full.text), _plain(two.full.text), False).ratio() > 0.75
    return alike and not any(min(one.last, two.last) < c <= max(one.first, two.first) for c in cuts)


def _goes_along(track: Track, follower: Follower, small: np.ndarray) -> bool:
    """Whether what is round the letters moves as they do. Where it stays behind, they are drawn over it."""
    (x0, y0, x1, y1), (h, w), home = follower.box, small.shape[1:], follower.home
    room, reach, seen = max(4, (y1 - y0) // 2), max(6, int(0.06 * max(small.shape[1:]))), []
    for i in np.unique(np.linspace(track.first, min(track.last, len(small)) - 1, 14).astype(int)):
        like, _, place = follower.find(small[i], follower.box, np.zeros(2), reach)
        dx, dy = (int(v) for v in place)
        left, top, right, low = max(x0 - room, -dx, 0), max(y0 - room, -dy, 0), min(x1 + room, w, w - dx), min(y1 + room, h, h - dy)
        if like < 0.6 or max(abs(dx), abs(dy)) < 2 or right - left < 6 or low - top < 6:
            continue
        ring = np.ones((low - top, right - left), bool)
        ring[max(0, y0 - top) : y1 - top, max(0, x0 - left) : x1 - left] = False
        here, there, stayed = (v[ring].astype(np.float32) for v in (home[top:low, left:right], small[i][top + dy : low + dy, left + dx : right + dx], small[i][top:low, left:right]))
        if ring.sum() > 20 and min(v.std() for v in (here, there, stayed)) > 4:
            seen.append((np.corrcoef(here, there)[0, 1], np.corrcoef(here, stayed)[0, 1]))
    if len(seen) < 3:
        return True
    along, stayed = np.median(seen, axis=0)
    return not (along < 0.6 and stayed > along + 0.1)


def _stands(track: Track, follower: Follower, small: np.ndarray) -> bool | None:
    """Whether the line keeps its place from when it is all there until it begins to leave."""
    total, home = len(small), follower.line.frame
    begin, end = max(track.first, track.ready), min(track.last, total - track.back.ready if track.back and track.back.ready else total)
    if end - begin < max(6, 0.5 * (track.last - track.first)):  # it hardly rests: the way it came and went is all there is
        begin, end = track.first, min(track.last, total)
    asked = [i for i in np.unique(np.linspace(begin, end - 1, 14).astype(int)) if abs(i - home) > 2]
    if len(asked) < 3:
        return None
    moved = [i for i in asked if not follower.unmoved(small[i], 0.1)]  # one pixel aside shows in the letters' edges
    if len(moved) <= 0.15 * len(asked):
        return True
    reach = max(6, int(0.06 * max(small.shape[1:])))
    found = [follower.find(small[i], follower.box, np.zeros(2), reach) for i in moved]
    places = [place for like, _, place in found if like > 0.6] + [np.zeros(2)] * (len(asked) - len(moved))
    usual = np.sort(places or [np.zeros(2)], axis=0)[(max(len(places), 1) - 1) // 2]  # the line may have been read on its way there. Not a place between two
    there = [float(np.abs(place - usual).max()) for place in [p for like, _, p in found if like > 0.4] + [np.zeros(2)] * (len(asked) - len(moved))]
    near = sum(away <= 1 for away in there)
    return near >= 0.6 * len(asked) and sum(away < 0.6 for away in there) >= 0.85 * near  # a thing that is held still wanders a little all the same


def _in_series(one: Track, two: Track) -> bool:
    """Whether two lines of one size stand at one height at different times, as captions do."""
    a, b = one.full, two.full
    level = abs(a.middle[1] - b.middle[1]) < 0.2 * a.tall or abs(a.middle[0] - b.middle[0]) < 0.5 * a.tall and abs(a.middle[1] - b.middle[1]) < 2.5 * a.tall
    return bool(level and 0.88 < a.height / max(b.height, 1) < 1.14 and min(one.last, two.last) <= max(one.first, two.first) + 2)


def _there_still(follower: Follower, image: np.ndarray) -> bool:
    if follower.unmoved(image):
        return True
    like, strength, place = follower.find(image, follower.box, np.zeros(2), 1)
    return like > 0.75 and strength > 0.2 and np.abs(place).max() <= 1


def _on_things(line: Line) -> bool:
    """Whether the ground round the letters has the light and the grain of a real thing. That of a page on a screen is even."""
    grey = cv2.cvtColor(line.crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rim = np.concatenate([grey[:3].ravel(), grey[-3:].ravel()])
    return float(np.percentile(np.abs(rim - np.median(rim)), 75)) > 2.5


def _hangs_on(follower: Follower, small: np.ndarray, last: int, other: Track) -> bool:
    """Whether the letters are still a little like themselves, all in their place, until the same text is read there again:
    it was only pale against what passed behind it."""
    same = _plain(other.full.text) == _plain(follower.line.text) and _overlap(other.full.box, follower.line.box) > 0.8
    return same and float(np.median([follower.find(small[i], follower.box, np.zeros(2), 0)[0] for i in np.linspace(last + 1, other.first, 9).astype(int)])) > 0.2


def _footage(image: np.ndarray) -> bool:
    """Whether a picture was filmed: what is drawn has even areas and few shades, a camera leaves grain and shading everywhere."""
    h, w = image.shape[0] // 8, image.shape[1] // 8
    even = float((image[: 8 * h, : 8 * w].reshape(h, 8, w, 8).std((1, 3)) < 0.7).mean())
    return even < 0.35 and float(np.sort(np.bincount(image.ravel(), minlength=256))[-5:].sum()) < 0.45 * image.size


def _beside(one: Track, two: Track, cuts: list[int]) -> bool:
    """Whether two lines stand close together in the same shot at the same time."""
    a, b = one.full, two.full
    together = min(one.last, two.last) - max(one.first, two.first) > 0
    apart = np.maximum(np.maximum(a.box[:2], b.box[:2]) - np.minimum(a.box[2:], b.box[2:]), 0).max()
    return bool(together and apart < 2.5 * max(a.height, b.height) and not any(min(one.first, two.first) < c < max(one.last, two.last) for c in cuts))


def _keep_to_shots(tracks: list[Track], stands: dict, small: np.ndarray, ratio: float, cuts: list[int], drift: np.ndarray) -> None:
    """A text begins and ends with its shot, unless it was read on both sides of a cut or its letters are seen to stand on."""
    for track in (t for t in tracks if not t.rolls and not t.counts):
        line = _resting(track)
        read = track.lines[0].frame, track.lines[-1].frame
        before, after = [c for c in cuts if track.first < c <= read[0]], [c for c in cuts if read[1] < c < track.last]
        if not before and not after:
            continue
        follower = Follower(track, line, {line.frame: small[line.frame]}, ratio, cuts, drift)
        if before and not (stands.get(id(track)) and _there_still(follower, small[before[-1] - 1])):
            track.first, track.enter, track.ready = before[-1], "cut", 0
        if after and not (stands.get(id(track)) and _there_still(follower, small[after[0]])):
            track.last, track.exit, track.back = after[0], "cut", None
        track.words = [(w, max(f, track.first)) for w, f in track.words]


def _one_card(job: Job, tracks: list[Track], stands: dict, edges: list[int], wait: int) -> None:
    """The lines of a page or a card that moves or grows as a whole came and went with it, whenever each could be read. On one that is drawn a line
    can also appear later: then its place is seen without it."""
    for a, b in zip(edges, edges[1:]):
        loose = sorted((t for t in tracks if not stands.get(id(t)) and not t.rolls and not t.counts and t.enter == "cut" and a <= t.first and t.last <= b), key=lambda t: t.first)
        while loose:
            card = [t for t in loose if t.first - loose[0].first <= wait and min(t.last, loose[0].last) > t.first]
            loose = [t for t in loose if not any(t is c for c in card)]
            if sum(t.adrift or t.filmed for t in card) > 2:
                last, drawn = max(t.last for t in card), _drawn(job.scan, card[-1].first)
                for t in card:
                    t.first = max(card[0].first, _after_bare(job, t, card[0].first) if drawn else 0)
                    t.words, t.last = [(w, t.first) for w, _ in t.words], last if last - t.last <= wait else t.last
                    t.adrift = not t.filmed  # also one that was there too short to tell


def _after_bare(job: Job, track: Track, first: int) -> int:
    """The frame after the last one, of those between `first` and where the line seemed to begin, in which its place, as the camera steps carry it, is
    empty. 0 when none is."""
    small, line = job.scan.small, track.lines[0]
    ratio = job.media.width / small.shape[2]
    follower = Follower(track, line, {line.frame: small[line.frame]}, ratio, [], np.zeros(len(small)))
    x0, y0, x1, y1 = follower.box
    off = np.array([x0 + x1 - small.shape[2], y0 + y1 - small.shape[1]]) / 2  # of its middle from that of the picture
    shift, scale = np.zeros(2), 1.0
    for i in range(line.frame, first, -1):
        *way, zoom, _ = job.scan.step[i]
        scale, shift = scale / np.exp(zoom), (off + shift - np.divide(way, ratio)) / np.exp(zoom) - off
        like, strength, place = follower.find(small[i - 1], follower.box, shift, 3, scale)
        if like > 0.6:
            shift = place
        elif strength < 0.3 and i <= track.first:
            return i
    return 0


def _told_by_longer(track: Track, first: int, last: int, others: list[Track]) -> bool:
    """Whether from one frame to another mostly longer texts stand there that hold these words, as credit lines that begin alike."""
    said = _plain(track.full.text)
    longer = [o for o in others if o is not track and said in (whole := _plain(o.full.text)) and len(whole) > len(said) and _covered(track.full.box, o.full.box) > 0.5]
    return sum(max(0, min(last, o.last) - max(first, o.first)) for o in longer) > 0.5 * (last - first)


def _fixed(tracks: list[Track], stands: dict, small: np.ndarray, ratio: float, cuts: list[int], drift: np.ndarray, long: int) -> list[Track]:
    """A mark or a logo that keeps its place through several shots is one text from the first to the last frame that shows
    its letters, however seldom it could be read, and is told by what was read there most."""
    gone: set[int] = set()
    asked = np.unique(np.linspace(0, len(small) - 1, 40).astype(int))
    for track in sorted((t for t in tracks if stands.get(id(t))), key=lambda t: -sum(x.conf**4 for x in _looks(t)) * len(_plain(t.full.text))):
        line = _resting(track)
        if id(track) in gone or track.counts or len(small) < long or any(_next_number(track, o) for o in tracks if o is not track):
            continue
        follower = Follower(track, line, {line.frame: small[line.frame]}, ratio, cuts, drift)
        there = [int(i) for i in asked if follower.find(small[i], follower.box, np.zeros(2), 0)[0] > 0.6]
        if len(there) < 3:
            continue
        first, last = there[0], there[-1]
        within = sum(first <= i <= last for i in asked)
        if last - first < long or _told_by_longer(track, first, last, tracks) or len(there) < 0.75 * within or not any(first < c <= last for c in cuts) or last - first < 1.2 * (track.last - track.first):
            continue
        while first > 0 and _there_still(follower, small[first - 1]):
            first -= 1
        while last + 1 < len(small) and _there_still(follower, small[last + 1]):
            last += 1
        gone |= {id(o) for o in tracks if o is not track and id(o) not in gone and not o.filmed and _covered(o.full.box, line.box) > 0.5 and first - 5 <= o.first and o.last <= last + 6}
        if first < track.first:
            track.enter, track.ready = "cut", 0
        if last + 1 > track.last:
            track.exit, track.back = "cut", None
        track.first, track.last = min(first, track.first), max(last + 1, track.last)
        track.words = [(w, track.first) for w, _ in track.words]
        track.fixed = track.last - track.first > 0.6 * len(small)
    return [t for t in tracks if id(t) not in gone]


def _next_number(one: Track, two: Track) -> bool:
    """Whether two lines in one place are the same words round another number, as a clock a minute later. A number that runs is one text."""
    if one.counts or two.counts or one.rolls or two.rolls:
        return False
    a, b = one.full, two.full
    numbers = {re.sub(r"\D", "", x.text) for x in (a, b)}
    return len(numbers) > 1 and "" not in numbers and min(a.conf, b.conf) > SURE and _around(a.text) == _around(b.text) and _covered(a.box, b.box) > 0.6


def _looks(track: Track) -> list[Line]:
    """Its readings without those that were only carried on."""
    return [x for k, x in enumerate(track.lines) if not k or x.conf != track.lines[k - 1].conf or x.text != track.lines[k - 1].text]


def _carried_on(tracks: list[Track], stands: dict, small: np.ndarray, ratio: float, cuts: list[int], drift: np.ndarray, patience: int) -> list[Track]:
    """A graphic that stands is there as long as its letters are, also where no look could read it. What was read in its
    place meanwhile is the same text."""
    gone: set[int] = set()
    for track in sorted(tracks, key=lambda t: t.first):
        if id(track) in gone or not stands.get(id(track)):
            continue
        line = _resting(track)
        follower = Follower(track, line, {line.frame: small[line.frame]}, ratio, cuts, drift)
        last, taken, step = track.last - 1, [], max(1, patience // 25)
        other = [o for o in tracks if o is not track and _next_number(track, o)]
        limit = min((o.first for o in other if o.first >= track.lines[-1].frame), default=len(small))
        floor = max((o.last for o in other if o.lines[-1].frame <= track.lines[0].frame), default=0)
        if track.enter == "cut":  # small print is not looked for far back when it is first read
            while (seen := next((i for i in range(track.first - step, max(track.first - patience, floor) - 1, -step) if _there_still(follower, small[i])), None)) is not None:
                track.first = seen
            while track.first > floor and _there_still(follower, small[track.first - 1]):
                track.first -= 1
        while True:
            while (seen := next((i for i in range(last + step, min(last + patience, limit - 1) + 1, step) if _there_still(follower, small[i])), None)) is not None:
                last = seen
            while last >= track.last and last + 1 < limit and _there_still(follower, small[last + 1]):
                last += 1
            more = [o for o in tracks if o is not track and id(o) not in gone and track.first <= o.first <= last + patience and o.last > track.last - 2 and _overlap(o.full.box, line.box) > 0.3]
            more = [o for o in more if not _next_number(track, o) and SequenceMatcher(None, _plain(o.full.text), _plain(line.text)).ratio() > 0.7 and (o.first <= last + 2 or _hangs_on(follower, small, last, o))]
            gone |= {id(o) for o in more}
            taken += more
            track.best = max([track.full, *(o.full for o in more)], key=lambda x: (x.conf > 0.9, len(_plain(x.text)), x.conf))  # the whole line, not what was typed of it so far
            if not more or max(o.last for o in more) - 1 <= last:
                break
            last = max(o.last for o in more) - 1
        if not taken and _told_by_longer(track, track.last, last + 1, tracks):
            continue
        if last + 1 > track.last + 2 or taken:
            latest = max([track, *taken], key=lambda t: t.last)
            if last + 1 > latest.last + 2:  # it was still there when it seemed to go
                track.exit, track.back = "cut", None
            elif latest is not track:
                track.exit, track.back = latest.exit, latest.back
            track.last = max(latest.last, last + 1)
    return [t for t in tracks if id(t) not in gone]


class Follower:
    """One line compared with itself over a run of frames."""

    def __init__(self, track: Track, line: Line, frames: dict[int, np.ndarray], ratio: float, cuts: list[int], drift: np.ndarray, beat: float = 1000 / 30):
        self.track, self.line, self.ratio, self.frames, self.cuts, self.drift = track, line, ratio, frames, cuts, drift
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
        self.less: dict[int, Follower] = {}  # smaller copies to try sizes in
        self.held = 1.0  # strength in the last frame that shows it
        self.beat = beat
        self.under = self._bare_picture(cuts)

    @cached_property
    def own(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Where its letters are, how light they are, and how far that is from what is round them."""
        ink, home = self._cut(self.bare, self.box) > 0, self._cut(self.home, self.box).astype(np.float32)
        return ink, home[ink], abs(float(home[ink].mean()) - float(home[~ink].mean())) if ink.any() and not ink.all() else 0.0

    def unmoved(self, image: np.ndarray, share: float = 0.25) -> bool:
        """Whether the letters' own pixels are as they were. What moves behind them does not change them."""
        ink, light, apart = self.own
        return apart > 20 and float(np.abs(self._cut(image, self.box)[ink] - light).mean()) < share * apart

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

    def alike(self, one: int, two: int) -> bool:
        """Whether nothing much changed around the line between two frames."""
        if abs(self.drift[one] - self.drift[two]) < QUIET:
            return True
        near = abs(one - two) > 1 or self.drift[max(one, two)] - self.drift[min(one, two)] < 3 * QUIET
        return near and _changed(self._cut(self.frames[one], self.box), self._cut(self.frames[two], self.box)) < QUIET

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
        if len(way) < 6 or np.abs(way).mean() < 5:
            return None
        solid = self._cut(self.bare, box)[ink] > 0
        if 5 < solid.sum() < len(solid) - 5:  # the letters alone tell: what is behind them can be alike in both
            there = np.abs(way[solid]).mean() < 0.15 * abs(float(np.median(home[solid]) - np.median(home[~solid])))
        else:
            one, two = home - home.mean(), under - under.mean()
            there = float((one * two).sum()) > 0.78 * float(np.sqrt((one**2).sum() * (two**2).sum()))
        if there:
            return None  # already in the bare picture
        return float(((now - under) * way).sum() / (way * way).sum())

    def there(self, image: np.ndarray, box, shift: np.ndarray, reach: int) -> tuple[bool, float, float, np.ndarray]:
        """Whether the letters in a box are there, how alike and how strong they are, and where."""
        like, strength, place = self.find(image, box, shift, reach)
        share = self.cover(image, box, shift)
        if share is not None and share < 0.15:
            return False, like, share, place  # what looks alike is the picture itself
        return _there(like, strength), like, strength if share is None else share, place

    def settle(self, how, close: bool = False) -> bool:
        """Do one piece of work. False when it takes a closer look to tell."""
        if how in ("enter", "leave"):
            self.full()
        if how == "leave":
            self.frames = {i: image for i, image in self.frames.items() if i >= self.line.frame}
            self.under = self._bare_picture(self.cuts)
            self.leave()
            return self.exit(close)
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
        shift, looked = np.zeros(2), self.line.frame
        for i in sorted((i for i in self.frames if i < self.line.frame), reverse=True):
            if self.alike(i, looked) and all(first[k] == i + 1 for k in open_):
                for k in open_:
                    first[k] = i
                continue
            looked = i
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
            track.first, track.enter, track.ready = min(track.first, way[0]), way[1], way[2]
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
        rest = next((i for i in range(still, self.line.frame) if power[0].get(i, 0) > 0.97), self.line.frame)
        track.ready = rest
        self.home, self.less = self.frames[rest], {}  # where it has just come to rest the scene behind it is still that of its arrival
        moved = np.abs(track.lines[0].middle - self.line.middle).max() > 0.3 * self.line.tall
        earlier = self.moving(still) if still <= read + 6 or moved else None
        if not close and not (earlier and earlier[0] == "slide"):
            if self._grew_by_letters() or any(_gradual(part) for part in power):
                return False  # it did not come at once
        if earlier:
            track.enter = earlier[0]
        track.first = min(track.first, read, *(earlier or ())[1:])  # where its way is lost it may still have been there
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
        found, shift, gone, looked = {}, np.zeros(2), 0, self.line.frame
        for i in sorted((i for i in self.frames if i < self.line.frame), reverse=True):
            if i + 1 in found and self.alike(i, looked):
                found[i] = found[i + 1]
                continue
            looked = i
            there, like, found[i], place = self.there(self.frames[i], box, shift, 5)
            shift = place if like > 0.6 else shift
            gone = 0 if there else gone + 1
            if found[i] < 0.05 or gone > 6:
                break
        return found

    def moving(self, still: int) -> tuple[str, int] | None:
        """Follow the line back from where it settled, by place and by size."""
        shift, speed, scale, extreme, start, calm = np.zeros(2), np.zeros(2), 1.0, 1.0, still, 0.97
        far = round(0.12 * max(self.home.shape))
        for i in sorted((i for i in self.frames if i < still), reverse=True):
            image = self.frames[i]
            like, strength, place = self.find(image, self.box, shift + speed, far if start == still else max(12, far // 2), scale)
            far_on = np.abs(place - shift).max()
            moved = like > 0.75 and strength > 0.3 and far_on > 1
            if moved and (far_on < 0.3 * (self.box[3] - self.box[1]) or like > self.find(image, self.box, shift, 1, scale)[0] + 0.02):  # even letters look alike one letter on
                speed, shift = place - shift, place
            elif (place := self.head(image, shift, speed, scale)) is not None:
                speed, shift = place - shift, place
            elif like < 0.7 and (i + 1 in self.cuts or self.line.height < SMALL * self.ratio * min(image.shape)):
                break  # it came with the shot, or is small print
            elif like < calm:  # else it stands still
                seen = like
                box = tuple(int(v) for v in np.maximum(np.array(self.box) + np.tile(shift, 2), 0))
                if self._cut(image, box).size < 0.25 * self._cut(image, self.box).size:
                    break  # out of the picture
                if self.under is not None and _changed(self._cut(image, box), self._cut(self.under, box)) < QUIET:
                    break  # the bare picture
                first = abs(extreme - 1) < 0.07  # its size has not changed yet
                if first and self.edges(image, box) < 0.4 * self.edges(self.home, self.box):
                    break  # too few edges for letters
                like, strength, size = self.size(image, shift, scale * (0.4 if first else 0.7), scale * 1.3)
                if like < 0.7 and (first or scale > 1.3):  # it can slam in from far larger, faster and faster
                    like, strength, size = self.size(image, shift, scale * 1.3, scale * (3.2 if first else 1.7))
                if like < 0.7 and scale < 0.93:  # or shoot up from a third of its size
                    like, strength, size = self.size(image, shift, scale * 0.35, scale * 0.7)
                if like < 0.7 or strength < 0.3:
                    break
                if abs(size / scale - 1) < 0.015:
                    calm = seen - 0.03  # no other size fits better: not tried again until it fits worse
                scale = size
            start = i
            extreme = max(extreme, scale, key=lambda k: abs(k - 1))
        if np.abs(shift).max() * self.ratio > 0.3 * self.line.tall:
            return "slide", start
        return ("pop", start) if abs(extreme - 1) > 0.07 else None

    def head(self, image: np.ndarray, shift: np.ndarray, speed: np.ndarray, scale: float) -> np.ndarray | None:
        """Where the line is when only the end that goes first shows, because it comes out from behind something."""
        (x0, y0, x1, y1), way = self.box, int(np.abs(speed).argmax())
        if np.abs(speed).max() < 2:
            return None
        for share in (3, 6) if way == 0 else (2,):
            wide, tall = ((x1 - x0) // share, y1 - y0) if way == 0 else (x1 - x0, (y1 - y0) // share)
            left, top = x1 - wide if way == 0 and speed[0] < 0 else x0, y1 - tall if way == 1 and speed[1] < 0 else y0
            like, strength, place = self.find(image, (left, top, left + wide, top + tall), shift + speed, max(6, int(np.abs(speed).max())), scale)
            if like > 0.8 and strength > 0.5 and (place - shift)[way] * speed[way] > 0:
                return place
        return None

    def edges(self, image: np.ndarray, box) -> float:
        """How much detail there is in a part of the picture."""
        part = self._cut(image, box).astype(np.int16)
        return float(np.abs(np.diff(part, axis=1)).mean() + np.abs(np.diff(part, axis=0)).mean())

    def size(self, image: np.ndarray, shift: np.ndarray, low: float, high: float) -> tuple[float, float, float]:
        """How alike and how strong the line is at the scale it fits best, looked for in a copy no larger than needed.
        First roughly by its middle part alone, which forgives a wrong size. A long line fits only within a hundredth."""
        view, tall = self, self.box[3] - self.box[1]
        if (by := 1 if tall <= (14 if low > 1.29 else 28) else 2) > 1:
            size = self.home.shape[1] // by, self.home.shape[0] // by
            image, shift = cv2.resize(image, size, interpolation=cv2.INTER_AREA), shift / by
            view = self.less.get(by)
            if not view:
                view = self.less[by] = Follower.__new__(Follower)
                view.home = cv2.resize(self.home, size, interpolation=cv2.INTER_AREA)
                view.letters = cv2.resize(self.letters, size, interpolation=cv2.INTER_NEAREST)
                view.box = tuple(v // by for v in self.box)
        low, high, (x0, y0, x1, y1) = max(low, 0.15), min(high, 4), view.box
        part = max(x0, (x0 + x1) // 2 - 32), y0, min(x1, (x0 + x1) // 2 + 32), y1
        steps = np.geomspace(low, high, max(2, round(np.log(high / low) / 0.05) + 1))
        tried = [(view.find(image, part, shift, 2 + round(4 * abs(np.log(k))), k), k) for k in steps]  # it need not grow round its middle
        (like, _, place), rough = max(tried, key=lambda t: t[0][0])
        if like < 0.5:
            return like, 0.0, rough
        best = max((*view.find(image, view.box, place, 2, k)[:2], k) for k in rough * np.arange(0.95, 1.051, 0.0125))
        if not 0.5 < best[0] < 0.9:
            return best
        return max(best, *((*view.find(image, view.box, place, 2, k)[:2], k) for k in best[2] * np.array([0.985, 0.993, 1.007, 1.015])))

    def reveal(self) -> tuple[int, str, int] | None:
        """From when, how and until when it came. Letters that come one after another are typed when each is whole at once, wiped when it is uncovered."""
        x0, y0, x1, y1 = self.box
        ink = self._cut(self.letters, self.box) > 0
        home = self._cut(self.home, self.box).astype(np.float32)
        cols = np.flatnonzero(ink.any(0))
        frames = sorted((i for i in self.frames if i <= self.line.frame), reverse=True)
        if len(cols) < 12 or len(frames) < 4:
            return None
        depth = max(20.0, float(np.percentile(home[ink], 90) - np.percentile(home[ink], 10)))
        came, waiting = np.full(len(cols), self.line.frame), np.ones(len(cols), bool)
        looked = self.line.frame
        for i in frames:
            if i < self.line.frame and self.alike(i, looked):
                came[came == i + 1] = i
                continue
            looked = i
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
        along = 0 if late - early < 3 else np.corrcoef(cols, came.clip(early, late))[0, 1]
        if abs(along) < 0.9:
            return None
        starts = cols + x0
        within = [came[(starts >= b[0] / self.ratio) & (starts < b[2] / self.ratio)] for w, b in self.line.words() if len(w) > 2]
        cut_through = np.mean([len(w) > 0 and np.ptp(np.percentile(w, (10, 90))) >= 1 for w in within]) > 0.6 if within else False
        if within and not cut_through and np.median([np.ptp(np.percentile(w, (15, 85))) if len(w) else 0 for w in within]) <= 1 < len(self.line.words()):
            return None  # word by word
        jumps = np.flatnonzero(np.diff(came) > 0)
        blank = np.flatnonzero(~self.bare[y0:y1, x0:x1].any(0))
        between = [len(blank) > 0 and np.abs(blank - (cols[k] + cols[k + 1]) / 2).min() <= 1.5 for k in jumps]
        steps = np.unique(came.clip(early, late))
        steady = len(steps) > 0.75 * (steps[-1] - steps[0] + 1)  # a wipe moves in every frame, typing waits between letters
        slow = (late - early) * self.beat > 900 and self._grew_by_letters()
        by_letters = np.mean(between) > (0.6 if len(between) > 8 else 0.85)  # a few steps can end between letters by luck
        if along < 0 or steady and not by_letters and not slow:
            return int(early), "wipe", int(late)
        return self._past_cursor(int(early), slice(cols[0], next((k for k in blank if k > cols[0]), x1 - x0))), "type", int(late)

    def _past_cursor(self, early: int, letter: slice) -> int:
        """The first frame that shows the first letter, not a block of its colour that waits there to type it."""
        ink, solid = (self._cut(mask, self.box)[:, letter] > 0 for mask in (self.letters, self.bare))
        home = self._cut(self.home, self.box)[:, letter].astype(np.float32)
        if (~ink).sum() < 6 or not solid.any():
            return early
        for i in range(early, self.line.frame):
            gaps = self._cut(self.frames[i], self.box)[:, letter][~ink].astype(np.float32)
            if np.abs(gaps - np.median(home[solid])).mean() > np.abs(gaps - home[~ink]).mean():
                return i
        return early

    def full(self) -> None:
        """Compare with the last frame in which the line had its full strength. A slow fade goes unnoticed for a while."""
        ink = self._cut(self.bare, self.box) > 0
        rim = (cv2.dilate(self._cut(self.bare, self.box), np.ones((7, 7), np.uint8)) > 0) & (self._cut(self.letters, self.box) == 0)
        before = [i for i in sorted(self.frames) if i <= self.line.frame]
        if len(before) < 2 or not ink.any() or not rim.any():
            return
        power = [abs(float(part[ink].mean()) - float(part[rim].mean())) for part in (self._cut(self.frames[i], self.box) for i in before)]
        frame = next(i for i, p in zip(reversed(before), reversed(power)) if p >= 0.95 * max(power))
        self.line, self.home = replace(self.line, frame=frame), self.frames[frame]

    def leave(self) -> None:
        shift, last, gone, read = np.zeros(2), self.line.frame, 0, self.track.lines[-1].frame
        place = [(x.found[:2] + x.found[2:]) / 2 if x.found is not None else x.middle for x in (self.line, *self.track.lines) if x is self.line or x.frame > last]
        stayed = np.abs(np.subtract(place, place[0])).max() < 0.25 * self.line.tall
        bare, looked = 0, last
        for i in sorted(i for i in self.frames if i > self.line.frame):
            if last == i - 1 and self.alike(i, looked):
                last = i
                continue
            looked = i
            found, _, strength, place = self.there(self.frames[i], self.box, shift, 5)
            if found:
                shift, last, gone, bare, self.held = place, i, 0, 0, strength
            else:
                gone, bare = gone + 1, bare + 1 if stayed and strength < 0.12 else 0
                if gone > 2 and i > read or bare > 2:
                    break
        self.track.last = (last if bare > 2 else max(last, read)) + 1  # a reading that was only carried on proves nothing

    def exit(self, close: bool) -> bool:
        """How the line left: the way it would come in if time ran backwards."""
        track, total = self.track, len(self.drift)
        small_print = self.line.height < SMALL * self.ratio * min(self.home.shape)
        if track.filmed or small_print or track.last >= total or track.last in self.cuts:
            return True
        lines = [replace(x, frame=total - 1 - x.frame) for x in reversed(track.lines) if x.frame < track.last]
        track.back = back = Track(lines, first=total - track.last)
        frames = {total - 1 - i: image for i, image in self.frames.items()}
        drift = self.drift[-1] - self.drift[::-1]
        line = replace(self.line, frame=total - 1 - self.line.frame)
        if not Follower(back, line, frames, self.ratio, [total - c for c in self.cuts], drift, self.beat).enter(close):
            return False
        track.exit, track.last = back.enter, total - back.first
        return True


# Pages that scroll


def page_steps(job: Job, seen: dict[int, list[Line]], moments: list[int]) -> np.ndarray:
    """How far a page goes across and down with each frame. It is drawn, it slides straight along, and its lines go with it. Where only a part of
    the screen scrolls the camera steps do not tell: then the part that changes is followed by itself."""
    scan = job.scan
    steps = np.where(_straight(scan.step)[:, None], scan.step[:, :2], 0)
    cuts = [int(np.searchsorted(job.media.times, e.start - 1)) for e in job.of("cut")]
    proven = dict.fromkeys(range(len(cuts) + 1), False)
    spans: list[tuple[int, int, list[Line] | None, list[Line] | None]] = []
    for a, b in zip(moments, moments[1:]):
        one, two = ([x for x in seen.get(m, ()) if x.found is not None] for m in (a, b))
        parted = [c for c in cuts if a < c <= b]  # a page is followed up to a cut and from it on
        spans += [(a, parted[0] - 1, one, None), (parted[-1], b, None, two)] if parted else [(a, b, one, two)]
    for a, b, one, two in spans:
        if not one and not two or scan.change[a + 1 : b + 1].max(initial=0) < QUIET or not _drawn(scan, b):
            continue
        along = _along(job, one, two, steps[a + 1 : b + 1])
        if along < 3 and (more := _along(job, one, two, pane := _pane_steps(scan, a, b))) > along:
            along, steps[a + 1 : b + 1] = more, pane
        proven[bisect_right(cuts, b)] |= along > 2  # one line that moves is no page
    for k, (a, b) in enumerate(zip([0, *cuts], [*cuts, len(steps)])):
        if not proven[k]:
            steps[a:b] = 0
    return steps


def _along(job: Job, one: list[Line] | None, two: list[Line] | None, moves: np.ndarray) -> int:
    """How many lines go the way of these steps and are no longer where they were. None, when those of one look that should still be in the picture
    at the next are not where the steps take them, and none when lines only come or only go: that is a panel that slides in or out. Past a cut
    nothing is known of the other look, so it is not given."""
    far = np.cumsum(moves, axis=0)
    enough = min(8, 0.6 * np.abs(far).max())
    after, before = (np.flatnonzero(np.abs(x).max(1) > enough) for x in (far, far - far[-1]))
    if enough < 0.9 or not len(before):
        return 0
    size = np.array([job.media.width, job.media.height])

    def go(lines: list[Line], on: int, way: np.ndarray) -> int | None:
        inside = [x for x in lines if ((x.found[:2] + x.found[2:]) / 2 + way > 0).all() and ((x.found[:2] + x.found[2:]) / 2 + way < size).all()]
        return sum(_likeness(job, x, x.found + np.tile(way, 2), x.frame + on) > max(0.5, _likeness(job, x, x.found, x.frame + on)) for x in inside[:20]) if inside else None

    through = [n for n in (go(one or [], len(far), far[-1]), go(two or [], -len(far), -far[-1])) if n is not None]
    if through and not max(through):
        return 0
    counts = []
    if one is not None:
        counts.append(go(one, 1 + after[0], far[after[0]]) or 0)
    if two is not None:
        counts.append(go(two, 1 + before[-1] - len(far), far[before[-1]] - far[-1]) or 0)
    return max(counts) if all(counts) else 0


def _straight(steps: np.ndarray) -> np.ndarray:
    across, along = np.sort(np.abs(steps[:, :2]), axis=1).T
    return (across < 0.05 * along + 0.6) & (np.abs(steps[:, 2:]).max(1) < 0.002)


def _pane_steps(scan, a: int, b: int) -> np.ndarray:
    """The steps of the part of the screen that changes between two looks, as far as it slides."""
    if scan.small is None or scan.change[a + 1 : b + 1].max() < 30:
        return np.zeros((b - a, 2))
    small = scan.small[a : b + 1]
    busy = cv2.morphologyEx((np.ptp(small[:: max(1, len(small) // 8)], axis=0) > 16).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    x, y, w, h, _ = max(cv2.connectedComponentsWithStats(busy)[2][1:], key=lambda part: part[4], default=(0, 0, 0, 0, 0))
    steps = np.zeros((b - a, 2))
    if min(w, h) < 60:
        return steps
    part = np.ascontiguousarray(small[:, y : y + h, x : x + w])
    for i, (one, two) in enumerate(zip(part, part[1:])):
        if scan.change[a + 1 + i] > QUIET:
            steps[i] = np.multiply(_slid(one, two), scan.media.width / small.shape[2])
    return steps


def _slid(one: np.ndarray, two: np.ndarray) -> tuple[float, float]:
    """How far a picture slid straight across or down, by where each of its halves lies now. Nothing when neither is found again."""
    (h, w), best = one.shape, (0.8, 0.0, 0.0)
    for y, x, rows, cols in ((0, 0, h // 2, w), (h - h // 2, 0, h // 2, w), (0, 0, h, w // 2), (0, w - w // 2, h, w // 2)):
        like = cv2.matchTemplate(two, one[y : y + rows, x : x + cols], cv2.TM_CCOEFF_NORMED).ravel()
        k = int(like.argmax())
        near = like[max(0, k - 1) : k + 2]
        beside = (near[2] - near[0]) / (2 * (2 * near[1] - near[0] - near[2]) + 1e-9) if len(near) == 3 else 0.0  # the top of the curve, between two pixels
        if like[k] > best[0] + 0.01:
            best = (float(like[k]), 0.0, k + beside - y) if cols == w else (float(like[k]), k + beside - x, 0.0)
    return best[1:]


def scroll(job: Job, tracks: list[Track], steps: np.ndarray) -> None:
    """A line that goes with a page comes when the scroll brings it in and ends when it takes it out. Between it is one text that moves."""
    total = len(job.media.times)
    if np.abs(steps).sum(0).max() < 8:
        return
    shift, edges = _page(steps, tracks), [0, *(int(np.searchsorted(job.media.times, e.start - 1)) for e in job.of("cut")), total]
    stay: list[Track] = []
    for track in sorted(tracks, key=lambda t: t.first - t.last):
        lines = [x for x in track.lines if x.found is not None]
        again = any(
            o.first <= track.first and o.last >= track.last and _plain(o.full.text) in _plain(track.full.text) and any(_covered(_resting(o).box, x.box) > 0.5 for x in lines)
            for o in stay
        )
        if track.rolls or track.counts or again or not lines:
            continue
        rest = max((x for x in lines if len(x.text) >= len(track.full.text) - 1), key=lambda x: x is _resting(track), default=lines[-1])
        box, far = rest.found, 0.5 * track.full.tall
        places = np.array([x.found[:2] for x in lines if len(x.text) >= len(rest.text) - 1])
        gone = np.array([shift[x.frame] for x in lines if len(x.text) >= len(rest.text) - 1])
        if np.ptp(gone, axis=0).max() > far:
            along = np.ptp(places - gone, axis=0).max() < 0.5 * np.ptp(gone, axis=0).max()
        else:  # it was only read while the page stood, so a frame in which the page is elsewhere tells
            away = np.flatnonzero(np.abs(shift - shift[rest.frame]).max(1) > far)
            near = [away[away < lines[0].frame][-1:], away[away > lines[-1].frame][:1]]
            along = any(_likeness(job, rest, box + np.tile(shift[i] - shift[rest.frame], 2), i) > max(0.5, _likeness(job, rest, box, i)) for k in near for i in k)
        if not along:
            stay.append(track)
            continue

        def edge_of(frames: range, looked: int) -> int | None:
            """The first of these frames in which a scroll has it out of sight."""
            for i in frames:
                if _likeness(job, rest, box + np.tile(shift[i] - shift[rest.frame], 2), i) < 0.5:
                    return i if _moves(shift, i) else None
                if job.scan.small is None and (i - looked) * frames.step > 0 and not _moves(shift, i):
                    return None  # nothing but the look that missed it tells
            return None

        read, seen = lines[0].frame, lines[-1].frame
        if (i := edge_of(range(read - 1, max(e for e in edges if e <= read) - 1, -1), track.before)) is not None:
            track.first, track.enter, track.ready = i + 1, "scroll", 0
            track.words = [(w, i + 1) for w, _ in track.words]
        if (i := edge_of(range(seen + 1, min(e for e in edges if e > seen)), track.after)) is not None:
            track.last, track.exit, track.back = i, "scroll", None
        track.enter, track.exit = ("cut" if way == "slide" else way for way in (track.enter, track.exit))  # that was the page
        way = shift[track.first : max(track.last, track.first + 1)] - shift[rest.frame]
        if np.ptp(way, axis=0).max() > far:
            track.path = [(track.first + k, *map(float, way[k])) for k in _corners(way)]
            track.best = _put(track.full, track.full.found - np.tile(shift[track.full.frame], 2))  # its place on the page


def _page(steps: np.ndarray, tracks: list[Track]) -> np.ndarray:
    """How far the page has moved by each frame. The lines on it tell more exactly than the camera steps how far it went between two looks."""
    went: dict[tuple[int, int], list[np.ndarray]] = {}
    for track in tracks:
        for a, b in zip(track.lines, track.lines[1:]):
            if a.found is not None and b.found is not None and _plain(a.text) == _plain(b.text):
                went.setdefault((a.frame, b.frame), []).append(b.found[:2] - a.found[:2])
    steps = steps.copy()
    for (a, b), moves in went.items():
        told = steps[a + 1 : b + 1].sum(0)
        near = [m for m in moves if np.abs(m - told).max() < 0.1 * np.abs(told).max() + 3]
        if (axis := int(np.abs(told).argmax())) is not None and abs(told[axis]) > 8 and near:
            steps[a + 1 : b + 1, axis] *= np.median([m[axis] for m in near]) / told[axis]
    return np.cumsum(steps, axis=0)


def _likeness(job: Job, line: Line, box: np.ndarray, frame: int) -> float:
    """How much the picture at a place looks like a line, from 0 to 1. With its middle out of the picture it is not there."""
    w, h = job.media.width, job.media.height
    x, y = (box[:2] + box[2:]) / 2
    if not (0 < x < w and 0 < y < h):
        return 0.0
    small = job.scan.small
    if small is None:
        return 0.5  # too long a video to look back
    ratio = w / small.shape[2]
    cut = np.maximum([-box[0], -box[1], box[2] - w, box[3] - h], 0)  # what hangs over the edge
    here, home = ((b + (cut[0], cut[1], -cut[2], -cut[3])) / ratio for b in (box, line.found))
    size = np.maximum(np.round(here[2:] - here[:2]).astype(int), 2)
    x0, y0 = np.round(home[:2]).astype(int).clip(0)
    mine = small[line.frame, y0 : y0 + size[1], x0 : x0 + size[0]]
    x0, y0 = np.round(here[:2]).astype(int).clip(0)
    near = small[frame, max(0, y0 - 2) : y0 + size[1] + 2, max(0, x0 - 2) : x0 + size[0] + 2]
    if mine.shape[0] > near.shape[0] or mine.shape[1] > near.shape[1]:
        return 0.5
    return float(cv2.matchTemplate(near, mine, cv2.TM_CCOEFF_NORMED).max())


def _moves(shift: np.ndarray, frame: int) -> bool:
    return bool(np.ptp(shift[max(0, frame - 3) : frame + 3], axis=0).max() > 1)


def _corners(way: np.ndarray, slack: float = 3) -> list[int]:
    """The fewest points of a way between which it runs straight."""
    kept, open_ = {0, len(way) - 1}, [(0, len(way) - 1)]
    while open_:
        a, b = open_.pop()
        line = way[a] + np.linspace(0, 1, b - a + 1)[:, None] * (way[b] - way[a])
        off = np.abs(way[a : b + 1] - line).max(1)
        if b - a > 1 and off.max() > slack:
            k = a + int(off.argmax())
            kept.add(k)
            open_ += [(a, k), (k, b)]
    return sorted(kept)


# Events


def group(job: Job, tracks: list[Track]) -> list[Event]:
    """One event for what a viewer would call one text."""
    ends = np.append(job.media.times, job.media.duration_ms)
    blocks: list[list[Track]] = []
    second, small = round(1000 / job.media.frame_ms), 0.03 * min(job.media.width, job.media.height)
    for track in _whole(tracks, second, small):
        if home := next((b for b in blocks if _continues(b[-1], track, second) or _in_row(b[-1], track, small)), None):
            home.append(track)
        elif home := next((b for b in blocks if _continues(b[0], track, second, above=True)), None):
            home.insert(0, track)
        else:
            blocks.append([track])
    events = []
    cuts = [int(np.searchsorted(job.media.times, e.start - 1)) for e in job.of("cut")]
    for block in blocks:
        lines, rest = [t.full for t in block], [_resting(t) for t in block]
        box = np.array([*np.min([r.box[:2] for r in rest], 0), *np.max([r.box[2:] for r in rest], 0)])
        text = _told(block[0])
        for one, two in zip(block, block[1:]):  # cells of a row stand further apart than words
            text += ("   " if two.full.box[0] - one.full.box[2] > 1.1 * one.full.height else " ") + _told(two)
        start, end = float(ends[min(t.first for t in block)]), float(ends[min(max(t.last for t in block), len(ends) - 1)])
        data = {"text": text, "box": [round(float(v), 1) for v in (*box[:2], *(box[2:] - box[:2]))], "height": round(np.median([x.height for x in lines]))}
        data |= {"colour": _colour(max(lines, key=lambda x: len(x.text)).colour), "enter": min(block, key=lambda t: t.first).enter, "exit": block[-1].exit}
        came = max(t.ready for t in block)
        whole, gone = max(came, *(t.first for t in block)), min(t.last for t in block)
        read = [r.frame for r in sorted(rest, key=lambda r: -r.conf)]
        between = read[0] if any(t.filmed for t in block) else min((whole + gone) // 2, len(ends) - 1)  # print in film moves with the camera: its box is true only where it was read
        data["best"] = round(float(ends[next((f for f in read if whole <= f < gone), between)]), 1)
        went = min((len(ends) - 1 - t.back.ready for t in block if t.back and t.back.ready), default=len(ends) - 1)
        for way, taken in (("enter", ends[min(came, len(ends) - 1)] - start), ("exit", end - ends[went])):
            if data[way] != "cut" and taken > 0:
                data[f"{way}_ms"] = round(float(taken))
        if fills := next(filter(None, map(_fills, block)), None):
            data["fills_from"], data["colour"] = map(_colour, fills)
        if lit := next(filter(None, map(_highlight, block)), None):
            data["colour"], data["highlight"] = map(_colour, lit)
        if counts := next((t.counts for t in block if t.counts), None):
            data["counts"] = {k: v for k, v in counts.items() if k != "which"}
        if rolls := next((t.rolls for t in block if t.rolls), None):
            data["scrolls"] = rolls
        words = [w for t in block for w in _timed(t)] if not (counts or rolls) else []
        spread = max(f for _, f in words) - min(f for _, f in words) if words else 0
        if spread > (0 if block[0].enter in ("cut", "type") else 3) and block[0].enter not in ("wipe", "slide", "pop"):
            data["words"] = [{"text": w, "start": float(ends[f]), "end": end} for w, f in words]
        if path := block[0].path:
            way = [[round(float(ends[i])), round(box[0] + dx), round(box[1] + dy)] for i, dx, dy in path]
            data["path"] = way[way[0][1:] == way[1][1:] : len(way) - (way[-1][1:] == way[-2][1:])]  # before and after it stands
        if all(t.adrift for t in block):
            data["adrift"] = True
        if block[0].fixed and len(block) == 1 and len(cuts) > 1:
            data["role"] = "mark"
        if any(t.filmed for t in block):
            data["role"] = "scene"
        sure = min(x.conf for x in lines)
        events.append(Event("text", "text", start, end, sure, job.media.frame_ms / 2, "text", data))
    return sorted(events, key=lambda e: e.start)


def _resting(track: Track) -> Line:
    """The reading of the whole text at the place where it stayed longest."""
    whole = [x for x in track.lines if len(x.text) >= len(track.full.text) - 1] if not track.rolls else []
    stays = [b.frame - a.frame for a, b in zip(whole, [*whole[1:], replace(whole[-1], frame=whole[-1].frame + 1)])] if whole else []
    return whole[int(np.argmax(stays))] if whole else track.full


def _told(track: Track) -> str:
    """The text, with the first and the last value of a number that runs, and those at which it stood."""
    text = track.full.text
    if counts := track.counts:
        a, b = [hit.span() for hit in NUMBER.finditer(text)][counts["which"]]
        shown = [counts["from"], *(value for value, _, _ in counts.get("stays", ())), counts["to"]]
        shown = [v for k, v in enumerate(shown) if not k or v != shown[k - 1]]
        text = f"{text[:a]}{' → '.join(shown if len(shown) < 13 else (shown[0], shown[-1]))}{text[b:]}"
    return text


def _filmed(job: Job, track: Track, cuts: list[int], page: np.ndarray | None = None) -> bool:
    """Whether the text is part of what was filmed: it stands askew, or goes where the camera takes it."""
    if abs(np.median([line.tilt for line in track.lines])) > 4:
        return True
    two = track.lines[-1]
    one = next(line for line in track.lines if line.text == two.text)  # a line that grows moves its middle by itself
    if track.crowd > 4 or page is not None and np.abs(page[one.frame + 1 : two.frame + 1]).sum() > 1 or any(one.frame < c <= two.frame for c in cuts):
        return False  # what goes along on a full screen is scrolled
    middle = np.array([job.media.width, job.media.height]) / 2
    at = complex(*(one.middle - middle))
    for dx, dy, grow, turn in job.scan.step[one.frame + 1 : two.frame + 1]:
        at = at * np.exp(grow + 1j * turn) + complex(dx, dy)
    carried = np.array([at.real, at.imag]) + middle - one.middle
    went = (two.found[:2] + two.found[2:] - one.found[:2] - one.found[2:]) / 2
    far = np.abs(carried).max()
    return bool(far > max(6, 0.01 * 2 * middle.min()) and np.abs(went - carried).max() < 0.5 * far)


def _fills(track: Track) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
    """From which colour to which a line fills from its start on, as it is sung: once its first words have the new colour and the rest the old one, in the end all have the new."""
    looks = [np.array(x.tints, float) for x in _looks(track) if len(x.tints) > 2]
    if len(looks) < 2:
        return None
    new, shares = np.median(looks[-1], axis=0), []
    for tints in looks:
        as_new = np.abs(tints - new).max(1) < np.abs(tints - tints[-1]).max(1) if np.abs(tints[-1] - new).max() > 50 else np.ones(len(tints), bool)
        if not as_new[: as_new.sum()].all():
            return None
        shares.append((as_new.mean(), tints[-1]))
    begun = [old for share, old in shares if 0 < share < 1]
    if not begun or [share for share, _ in shares] != sorted(share for share, _ in shares) or shares[-1][0] < 1:
        return None
    return tuple(int(c) for c in begun[0]), tuple(int(c) for c in new)


def _highlight(track: Track) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
    """The colour of the words and that of the one word that stands out, when most readings show one."""
    if _fills(track):
        return None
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
    rows, tall = (np.array([v(t.full) for t in tracks]) for v in (lambda x: x.middle[1], lambda x: x.tall))
    level = [np.flatnonzero(np.abs(rows - y) < np.maximum(tall, h)) for y, h in zip(rows, tall)]  # every kind of piece lies in the row of its whole
    pieces = [(t, next((w for w in (tracks[k] for k in level[i]) if w is not t and (_piece_of(t, w) or _start_of(t, w) or _rest_of(t, w))), None)) for i, t in enumerate(tracks)]
    for piece, whole in pieces:
        if whole and piece.first < whole.first <= piece.last + 2:
            if _start_of(piece, whole):
                whole.words = piece.words + whole.words[len(piece.words) :]
            whole.first, whole.enter = piece.first, piece.enter
        if whole and _rest_of(piece, whole) and _outlives(piece, whole):
            whole.last = piece.last
            if whole.exit in ("cut", "fade"):  # what goes letter by letter gets weaker too
                whole.exit = piece.exit
    tracks = [t for t, whole in pieces if not whole]
    for track in sorted(tracks, key=lambda t: (t.first, round(t.full.middle[1] / 20), t.full.box[0])):
        line, (x, y) = track.full, track.full.middle
        for old in found:
            other = old.full
            if abs((other.box[1] + other.box[3]) / 2 - y) >= 0.6 * max(line.tall, other.tall):
                continue
            near = abs(other.middle[0] - x) < 0.6 * max(line.tall, other.tall)
            a, b = _plain(other.text), _plain(line.text)
            gap = track.first - old.last
            shared = min(old.last, track.last) - max(old.first, track.first)
            together = shared > 0.5 * min(old.last - old.first, track.last - track.first) and _overlap(other.box, line.box) > 0.6
            lost = gap <= (4 if a == b else 2) or (len(other.text) > 5 and other.height < small and gap < bridge)
            # Two readings of one place at one time are one text, whatever they say.
            if near and (together or lost and not (_flipped(other, line) or _other_number(other, line)) and SequenceMatcher(None, a, b).ratio() > 0.85):
                old.best = max(old, track, key=lambda t: (bool(t.counts), t.full.conf)).full  # what runs is told by its own line
                old.counts = old.counts or track.counts
                old.lines += track.lines
                if _outlives(track, old):
                    old.last = max(old.last, track.last)
                break
        else:
            found.append(track)
    return found


def _outlives(piece: Track, whole: Track) -> bool:
    """Whether a piece tells more about the end of a text. One that just stops does not, where the whole was seen to go."""
    return whole.exit == "cut" or piece.exit != "cut" or piece.first >= whole.last


def _piece_of(part: Track, whole: Track) -> bool:
    """A scrap of a longer line, read while that line was fading, covered or on the move."""
    a, b = part.full, whole.full
    shared_time = min(part.last, whole.last) - max(part.first, whole.first)
    if len(a.text) >= len(b.text) or shared_time < 0.5 * max(part.last - part.first, 1):
        return False
    shared = np.minimum(a.box[2:], b.box[2:] + 5) - np.maximum(a.box[:2], b.box[:2] - 5)
    covered = np.prod(shared.clip(0)) > 0.7 * np.prod(a.box[2:] - a.box[:2])
    return bool(covered and (_plain(a.text) in _plain(b.text) or a.conf < 0.95)) or _begins(a, b)


def _begins(part: Line, whole: Line) -> bool:
    """Whether a line stands where the other one starts and says the same up to its last letter, which can be cut in half."""
    a, b = _plain(part.text), _plain(whole.text)
    alike = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    level = abs(part.box[0] - whole.box[0]) < 0.5 * whole.tall and abs(part.middle[1] - whole.middle[1]) < 0.5 * whole.tall
    return len(a) < len(b) and alike >= max(2, len(a) - 1) and bool(level)


def _start_of(part: Track, whole: Track) -> bool:
    """The first words of a line that grew, when it took the better reader to see that they are."""
    return part.last - 1 <= whole.first <= part.last + 2 and len(part.words) < len(whole.words) and _same(part.full, whole.full) == "grown"


def _rest_of(part: Track, whole: Track) -> bool:
    """What is left of a line while it is wiped or typed away: some of its letters, where they were."""
    a, b = part.full, whole.full
    k = b.text.find(a.text) if len(a.text) < len(b.text) else -1
    level = abs(a.middle[1] - b.middle[1]) < 0.3 * b.height
    placed = len(a.at) == len(a.text) and len(b.at) == len(b.text)  # the letters of a text that runs through the picture stand nowhere
    there = _begins(a, b) or k >= 0 and level and (bool(whole.rolls) or placed and abs(b.at[k] - a.at[0]) < 0.5 * b.height)
    return bool(there and part.first - 8 <= whole.last < part.last and whole.first < part.first)


def _in_row(one: Track, two: Track, small: float) -> bool:
    """Whether two pieces of small print are cells of one row: side by side, there at the same time, and no further apart than columns are."""
    a, b = one.full, two.full
    together = abs(one.last - two.last) < 4 and abs(one.first - two.first) < 4
    level = abs(a.middle[1] - b.middle[1]) < 0.3 * a.height and 0.8 < a.height / max(b.height, 1) < 1.25
    return bool(together and level and a.height < small and 0 <= b.box[0] - a.box[2] < 3.5 * a.height)


def _as_tall(a: Line, b: Line) -> bool:
    """Whether the letters of two lines are of one size. A $ or a bracket is taller than they are."""
    (one, odd), (two, other) = ((min(x.height, x.box[3] - x.box[1]), re.search(r"[$§/|()\[\]{}]", x.text)) for x in (a, b))
    return any(0.87 < one * p / max(two * q, 1) < 1.15 for p in ((1, 0.8) if odd else (1,)) for q in ((1, 0.8) if other else (1,)))


def _continues(one: Track, two: Track, pause: int = 30, above: bool = False) -> bool:
    """Whether a line that came later is the next line, or the rest of the same line, of one text, or with `above` the one before it."""
    a, b = one.full, two.full
    if not _as_tall(a, b) or np.abs(np.subtract(a.colour, b.colour)).max() > 60:
        return False
    if abs(one.last - two.last) > 3 or not one.first - 2 <= two.first < one.last:
        return False
    if two.first - max([one.first, *(f for _, f in one.words)]) > pause:
        return False  # one text does not wait that long for its next line
    if above:
        a, b = b, a
    if abs(a.middle[1] - b.middle[1]) < 0.3 * a.height:
        return 0 <= b.box[0] - a.box[2] < 1.1 * a.height
    lined = min(abs(a.box[0] - b.box[0]), abs(a.middle[0] - b.middle[0]), abs(a.box[2] - b.box[2])) < 0.6 * a.height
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
        turns = 0 if _no_caption(e) else sum(_takes_turns(o, e, short) for o in events if o is not e and not _no_caption(o))
        fills = any(abs(e.start - a) < 2 * media.frame_ms and abs(e.end - b) < 2 * media.frame_ms for a, b in shots)
        if "role" in d and crowd <= FULL:
            continue
        if "scrolls" in d:
            d["role"] = "label"
        elif size < 0.03 and crowd < 4 and (crossed >= 2 or long > 0.9 * media.duration_ms > 4000):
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


def drawn(job: Job) -> None:
    """In shots that were drawn nothing stands in a scene. How a shot was made is known only at the end."""
    shots, texts = job.of("shot"), job.of("text")
    back = [e for e in texts if e.data["role"] == "scene" and (over := [s for s in shots if min(s.end, e.end) > max(s.start, e.start)]) and all(s.data.get("made") in ("graphics", "page") for s in over)]
    if not back:
        return
    others = {id(e): e.data["role"] for e in texts if not any(e is b for b in back)}
    for e in back:
        del e.data["role"]
    roles(job, texts)
    for e in texts:
        e.data["role"] = others.get(id(e), e.data["role"])


def one_role(events: list[Event]) -> None:
    """The same words in the same place are the same thing each time they show: what they were for longest."""
    for e in sorted((e for e in events if e.data["role"] != "scene"), key=lambda e: e.start - e.end):
        x, y, w, h = e.data["box"]
        here = np.array([x, y, x + w, y + h])
        for o in events:
            a, b, c, d = o.data["box"]
            if o.end - o.start < e.end - e.start and o.data["role"] != "scene" and _plain(o.data["text"]) == _plain(e.data["text"]) and _overlap(np.array([a, b, a + c, b + d]), here) > 0.8:
                o.data["role"] = e.data["role"]


def _no_caption(e: Event) -> bool:
    """Whether a text drifts with the picture or is gone before anybody could read it, as a page that is scrolled."""
    return bool(e.data.get("adrift")) or len(_plain(e.data["text"])) > 0.06 * max(e.end - e.start, 1)


def voiced(job: Job) -> None:
    """Texts that follow each other in one place and say what is being said are captions, small and crowded as they may be.
    It needs the words that were spoken, so it runs once both are known."""
    words, short = job.of("word"), min(job.media.width, job.media.height)
    lanes: list[list[Event]] = []
    open_: list[list[Event]] = []
    texts = job.of("text")
    still = [e for e in texts if not _no_caption(e)]
    for e in texts:
        e.data.pop("adrift", None)
    for e in (e for e in still if e.data["role"] != "scene"):
        open_ = [lane for lane in open_ if e.start - lane[-1].end < PAUSE]
        lane = next((lane for lane in open_ if _takes_turns(lane[-1], e, short, PAUSE)), None)
        if lane is None:
            lane = []
            lanes.append(lane), open_.append(lane)
        lane.append(e)
    for lane in (lane for lane in lanes if len(lane) > 2):
        said = {_plain(e.data["text"]) for e in lane if says(e, words)}
        if len(said) >= max(3, len(lane) / 2):
            for e in lane:
                e.data["role"] = "caption"


def says(e: Event, words: list[Event]) -> bool:
    """Whether a text says what is being said while it shows."""
    at = lambda w: w.start
    heard = _plain("".join(w.data["text"] for w in words[bisect_left(words, e.start - 1500, key=at) : bisect_left(words, e.end + 700, key=at)]))
    letters = _plain(e.data["text"])
    same = SequenceMatcher(None, letters, heard, autojunk=False).get_matching_blocks()
    return sum(m.size for m in same if m.size > 2) > 0.7 * len(letters) > 2


def one_sign(events: list[Event], cuts: list[float]) -> list[Event]:
    """Print in the scene, and what drifts about in a drawn picture, is one text from when to when it can be read in a shot,
    however often it was lost between. Bits of a word and doubtful readings are no texts."""
    signs = [e for e in events if e.data["role"] == "scene"]
    for e in events:  # a brand on many things: some of them stood so still that they passed for print laid over the film
        if e.data["role"] == "ui" and any(_plain(s.data["text"]) == _plain(e.data["text"]) and _again(_plain(e.data["text"]), s, e, cuts) for s in signs):
            e.data["role"] = "scene"
    drifts = {_plain(e.data["text"]) for e in events if e.data.get("adrift")}  # also where it stood for a moment, or only a part was read
    loose = [e for e in events if e.data["role"] == "scene" or (said := _plain(e.data["text"])) in drifts or len(said) > 2 and any(said in d for d in drifts)]
    known, before = {id(e) for e in loose}, 0
    while len(loose) != before:  # what was joined may reach further now
        before, kept = len(loose), []
        for e in sorted(loose, key=lambda e: -len(e.data["text"])):
            said, filmed = _plain(e.data["text"]), e.data["role"] == "scene"
            if len(said) < 2 and not said.isdigit() and not (WORD_SIGN.fullmatch(said) and e.conf >= 0.98) or filmed and (e.conf < 0.85 or len(said) < 3 and e.conf < 0.98):
                continue
            home = next((old for old in kept if (old.data["role"] == "scene") == filmed and _again(said, e, old, cuts)), None)
            if home:
                home.start, home.end, home.conf = min(e.start, home.start), max(e.end, home.end), max(e.conf, home.conf)
            else:
                kept.append(e)
        loose = kept
    return sorted([e for e in events if id(e) not in known] + loose, key=lambda e: e.start)


def _again(said: str, e: Event, old: Event, cuts: list[float]) -> bool:
    """Whether a text says what another one says, or a part of it, in the same shot, and is not a second one beside it."""
    whole = _plain(old.data["text"])
    if not 0.4 < e.data["height"] / max(old.data["height"], 1) < 2.5 or any(min(e.start, old.start) + 1 < c < max(e.end, old.end) - 1 for c in cuts):
        return False
    both = min(e.end, old.end) - max(e.start, old.start)
    parts = SequenceMatcher(None, said, whole, False)
    bit = len(said) < len(whole) and sum(m.size for m in parts.get_matching_blocks() if m.size > 1) > 0.8 * len(said)
    if both > 0.5 * (e.end - e.start) and not bit and e.data["role"] != "scene":
        return False  # the same word in two places at once
    (x, y, w, h), (a, b, c, d) = e.data["box"], old.data["box"]
    apart = max(max(x, a) - min(x + w, a + c), max(y, b) - min(y + h, b + d)) > h  # more than its height between them
    words, others = (set(map(_plain, WORD.findall(o.data["text"]))) for o in (e, old))
    if bit and apart and words <= others and both > 0.5 * min(e.end - e.start, old.end - old.start) and e.data["role"] != "scene":
        return False  # a label, and a sentence elsewhere that has its word
    return both > -3000 and (bit or parts.ratio() > 0.75)


def tidy(events: list[Event], short: int) -> list[Event]:
    """Drop small print that flits by and shapes that look like a letter for a moment, and tell the rows of a full screen as one text per column."""
    kept: list[Event] = []
    rows = [e for e in events if e.data["role"] == "ui"]
    for e in sorted(events, key=lambda e: (e.start, e.data["box"][1])):
        d = e.data
        brief, letters = e.end - e.start < 500, len(_plain(d["text"]))
        if brief and d["role"] in ("ui", "label") and d["height"] < 0.035 * short:
            continue
        if brief and (letters < 4 and e.conf < 0.7 or d["role"] == "scene" and (letters < 2 or letters < 4 and e.conf < 0.9)):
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


def _takes_turns(one: Event, two: Event, short: int, pause: float = 4000) -> bool:
    """Captions follow one another in one place and one size."""
    a, b = one.data, two.data
    apart = [abs(a["box"][k] + a["box"][k + 2] / 2 - b["box"][k] - b["box"][k + 2] / 2) for k in (0, 1)]
    gap = max(two.start - one.end, one.start - two.end)
    return apart[0] < 0.12 * short and apart[1] < 0.08 * short and 0.75 < a["height"] / max(b["height"], 1) < 1.33 and -100 < gap < pause


def explain(job: Job) -> None:
    """Things that appeared, left, changed or moved and turn out to be a text: tell them once, by what they say."""
    near, texts = 3.2 * job.media.frame_ms, job.of("text")

    def tells(text: Event, e: Event) -> bool:
        box = e.data.get("box") or e.data.get("box_to")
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
        text = next((t for t in texts if tells(t, e)), None)
        if text and e.kind == "move":
            e.data["what"] = f"“{text.data['text']}”"
        elif text:
            told.append(id(e))
    job.events[:] = [e for e in job.events if id(e) not in told]
