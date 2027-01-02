"""The whole stage on small drawn pictures, with a reader that knows their letters: no models, no files."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pavfmt import text
from pavfmt.media import Frame

WIDE, TALL, LETTERS = 12, 20, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def glyph(letter: str) -> np.ndarray:
    cell = np.zeros((TALL, WIDE), np.uint8)
    cv2.putText(cell, letter, (0, 15), cv2.FONT_HERSHEY_DUPLEX, 0.5, 255, 1, cv2.LINE_AA)
    return cell


GLYPHS = {letter: glyph(letter) for letter in LETTERS}


def put(image: np.ndarray, words: str, x: int, y: int) -> None:
    """Letters of one width, cut off where the picture ends."""
    line = np.hstack([GLYPHS.get(letter, np.zeros((TALL, WIDE), np.uint8)) for letter in words] or [np.zeros((TALL, 0), np.uint8)])
    line = line[max(0, -y) : max(0, image.shape[0] - y), max(0, -x) : max(0, image.shape[1] - x)]
    place = image[max(0, y) :, max(0, x) :][: line.shape[0], : line.shape[1]]
    place[line > 0] = np.maximum(place, 40 + (line * 0.8).astype(np.uint8))[line > 0]


class Drawn(text.Reader):
    """Finds rows of ink and reads them letter by letter."""

    net = finder = None

    def find(self, bgr, ratio):
        ink = (bgr[..., 0] > 110).astype(np.uint8)
        joined = cv2.dilate(ink, np.ones((3, 2 * WIDE + 5), np.uint8))
        found = []
        count, parts = cv2.connectedComponents(joined)
        for k in range(1, count):
            rows, cols = np.nonzero((parts == k) & (ink > 0))
            x0, y0, x1, y1 = cols.min() - 3, rows.min() - 3, cols.max() + 4, rows.max() + 4
            found.append(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).clip(0, None))
        return found

    def read(self, crops, model):
        def sizes(grey):  # lines come enlarged for a second reading, those with a cursor from a higher box
            return [grey] if len(grey) < 32 else [cv2.resize(grey, None, fx=h / len(grey), fy=h / len(grey), interpolation=cv2.INTER_AREA) for h in (17, 18, 25)]

        return [max(map(self.one, sizes(c[..., 0].astype(np.float32))), key=lambda found: found[1]) for c in crops]

    def together(self, crops, model):
        return *self.read(crops[:1], model)[0], 1.0

    def scripts_of(self, crop):
        return []

    def one(self, grey):
        ink = np.pad((grey - 40).clip(0), ((TALL, TALL), (WIDE, 2 * WIDE)))
        rows, cols = np.nonzero(ink > 70)
        if not len(cols):
            return "", 0.0, np.zeros(0)
        glyphs = np.float32([g.ravel() for g in GLYPHS.values()])
        glyphs /= np.linalg.norm(glyphs, axis=1, keepdims=True)
        best = ("", 0.0, [])
        for top in range(rows.min() - 6, rows.min()):
            for left in range(cols.min() - 4, cols.min() + 1):
                starts = list(range(left, cols.max(), WIDE))
                cells = np.float32([ink[top : top + TALL, x : x + WIDE].ravel() for x in starts])
                likes = cells @ glyphs.T / np.maximum(np.linalg.norm(cells, axis=1, keepdims=True), 1)
                blank = cells.max(1) < 60
                sure = float(likes.max(1)[~blank].mean()) if (~blank).any() else 0.0
                if sure > best[1]:
                    words = "".join(" " if b else LETTERS[k] for b, k in zip(blank, likes.argmax(1)))
                    best = (words, sure, [(x - WIDE / 2) / grey.shape[1] for x in starts])
        words, sure, at = best
        end = len(words.rstrip())
        return words[:end], min(0.995, sure + 0.03), np.array(at[:end])


def film(draw, frames=75, size=(180, 320), steps=None):
    """What the stage needs to know of a video, for pictures drawn by `draw(image, frame)`."""
    small = np.full((frames, *size), 40, np.uint8)
    for i, image in enumerate(small):
        image[:3, :3] = image[-3:, -3:] = 255  # no bars
        draw(image, i)
    times = np.arange(frames) * 40.0
    change = np.array([0.0] + [cv2.resize(cv2.absdiff(a, b).astype(np.float32), (32, 18), interpolation=cv2.INTER_AREA).max() for a, b in zip(small, small[1:])])
    job = SimpleNamespace(small=small, luma=small, change=change, diff=np.zeros(frames), step=np.zeros((frames, 4)) if steps is None else steps, times=times, keys=times[::25], frame_ms=40.0, width=size[1], height=size[0])
    job.duration_ms, job.events, job.absent, job.warnings, job.alone = frames * 40.0, [], [], [], True
    job.media = job.scan = job
    job.of = lambda *kinds: [e for e in job.events if e.kind in kinds]
    job.frames = lambda start=0, end=1e9, width=None, fmt="rgb24", pick=None: (Frame(i, times[i], small[i] if fmt == "gray" else np.repeat(small[i][..., None], 3, 2)) for i in (range(frames) if pick is None else sorted(pick)))
    job.window = lambda a, b: (w := np.flatnonzero((times > a - 1) & (times < b)), None, small[w], 1)
    return job


def told(draw, **more):
    job = film(draw, **more)
    return [(e.data["text"], e.start, e.end, e.data) for e in text.texts(job, Drawn()) if e.kind == "text"]


def test_the_invented_reader_reads():
    image = np.full((180, 320), 40, np.uint8)
    put(image, "HARBOUR NEWS 24", 60, 70)
    (corners,) = Drawn().find(np.repeat(image[..., None], 3, 2), 1)
    x0, y0, x1, y1 = *corners.min(0).astype(int), *corners.max(0).astype(int)
    words, sure, at = Drawn().read([np.repeat(image[y0:y1, x0:x1, None], 3, 2)], text.READ)[0]
    assert words == "HARBOUR NEWS 24" and sure > 0.95 and len(at) == len(words)


def test_a_line_that_stands_is_told():
    ((words, start, end, _),) = told(lambda image, i: put(image, "HARBOUR NEWS", 60, 70) if 10 <= i < 60 else None)
    assert (words, start, end) == ("HARBOUR NEWS", 400, 2400)


NEWS = "FERRY STRIKE ENTERS DAY 12 COUNCIL SELLS THE VELODROME "


@pytest.mark.parametrize("place", ["left", "right", "top", "bottom", "corner"])
@pytest.mark.parametrize("typed", [False, True])
def test_lines_at_every_edge_of_the_picture(place, typed):
    """A line that runs past an edge, standing or typed towards it, beside one that is whole."""
    x, y = {"left": (-30, 70), "right": (320 - 9 * WIDE + 5, 70), "top": (60, -6), "bottom": (60, 168), "corner": (320 - 9 * WIDE + 5, 166)}[place]

    def draw(image, i):
        put(image, "HARBOUR NEWS", 40, 110)
        put(image, "TO THE EDGE"[: i // 3 if typed else 99], x, y)

    assert "HARBOUR NEWS" in [words for words, *_ in told(draw)]


@pytest.mark.parametrize("shown", ["", "A", "7"])
def test_one_letter_or_none_breaks_nothing(shown):
    found = told(lambda image, i: put(image, shown, 150, 80))
    assert all(len(words) < 2 for words, *_ in found)


def test_a_line_that_is_typed_is_told_whole_with_a_cursor_that_blinks():
    def draw(image, i):
        n = min(len("BEST GLASS LAMPS"), i // 3)
        put(image, "BEST GLASS LAMPS"[:n], 40, 80)
        if i // 12 % 2:
            image[80:98, 40 + n * WIDE + 1 : 40 + n * WIDE + 3] = 240

    (found,) = [f for f in told(draw) if len(f[0]) > 3]
    assert found[0] == "BEST GLASS LAMPS" and found[2] == 3000


def test_a_line_taken_away_and_another_one_typed_are_two_texts():
    def draw(image, i):
        put(image, "SEARCH", 40, 30)
        put(image, "BEST GLASS LAMPS"[: i // 2] if i < 60 else "OAK TABLE"[: (i - 62) // 3] if i > 62 else "", 40, 80)

    found = [(words, start) for words, start, *_ in told(draw, frames=120)]
    assert [words for words, _ in found] == ["SEARCH", "BEST GLASS LAMPS", "OAK TABLE"]


@pytest.mark.parametrize("typed", [False, True])
def test_a_ticker_is_told_once_and_as_one_that_runs(typed):
    def draw(image, i):
        put(image, 3 * NEWS, 300 - 7 * i, 150)
        if typed:
            put(image, "BEST GLASS LAMPS"[: i // 4], 40, 40)

    found = told(draw, frames=150)
    runs = [data["scrolls"] for *_, data in found if "scrolls" in data]
    assert len(runs) == 1 and runs[0]["to"] == "left" and len(found) == 1 + typed


def test_a_counter_beside_a_ticker():
    def draw(image, i):
        put(image, 3 * NEWS, 300 - 7 * i, 150)
        put(image, str(1200 + 7 * i), 200, 40)

    found = told(draw, frames=150)
    assert any("counts" in data for *_, data in found) and any("scrolls" in data for *_, data in found)


def test_a_short_ticker_whose_copies_follow_each_other_is_one_text():
    """The text is shorter than the picture is wide, so its end and its next beginning are seen at once."""
    def draw(image, i):
        for copy in range(8):
            put(image, "MARKETS OPEN HIGHER", 20 - 5 * i + copy * 24 * WIDE, 150)

    ((words, _, _, data),) = told(draw, frames=150)
    assert words == "MARKETS OPEN HIGHER" and data["scrolls"]["to"] == "left"


@pytest.mark.parametrize("moves", [False, True])
def test_short_captions_that_follow_each_other_are_texts_of_their_own(moves):
    says = [("THAT GOT YOU FIRED", 0, 28), ("I GOT FIRED", 35, 53), ("BECAUSE I", 53, 60), ("WAS SET UP", 60, 77), ("CUT", 80, 92), ("CAN WE CUT", 92, 107)]
    blobs = np.random.default_rng(5).integers(0, 300, (12, 2))

    def draw(image, i):
        for k, (x, y) in enumerate(blobs if moves else ()):  # a picture behind that never holds still
            cv2.circle(image, (int(x + 3 * i * (-1) ** k) % 320, int(y) % 120), 9, 70 + 3 * k, -1)
        for words, a, b in says:
            if a <= i < b:
                put(image, words, 160 - len(words) * WIDE // 2, 140)

    found = [(words, round(start / 40), round(end / 40)) for words, start, end, _ in told(draw, frames=110)]
    assert found == says


class Foreign(Drawn):
    """Makes other nonsense of every look at the large lettering, as a reader does that does not know the script."""

    def read(self, crops, model):
        return [(f"{7171 + 13 * int(crop.mean())}三{len(crop)}", 0.68, np.linspace(0.05, 0.95, 6)) if len(crop) > 40 else super(Foreign, self).read([crop], model)[0] for crop in crops]


@pytest.mark.parametrize("typed", [False, True])
def test_large_lettering_that_cannot_be_read_is_named_and_not_told_as_digits(typed):
    def draw(image, i):
        put(image, "HARBOUR NEWS", 40, 20)
        if 20 <= i < 60:
            for x in range(60, 60 + 24 * (min(6, (i - 17) // 3) if typed else 6), 24):
                cv2.rectangle(image, (x, 90), (x + 18, 130), 220, 2)

    job = film(draw)
    found = text.texts(job, Foreign())
    (line,), (gap,) = ([e for e in found if e.kind == kind] for kind in ("text", "gap"))
    assert line.data["text"] == "HARBOUR NEWS" and "not read" in gap.data["what"]
    x, y, w, h = gap.data["box"]
    assert 800 <= gap.start <= 1200 and 2360 <= gap.end <= 2480 and abs(x - 60) < 8 and abs(y - 90) < 8 and abs(w - 138) < 16 and gap.start <= gap.data["best"] < gap.end


def test_labels_that_appear_one_by_one_on_a_page_that_moves_begin_when_they_appear():
    """The page goes down and to the right, so no line of it ever rests."""
    rows = [("HARBOUR NEWS", 0), ("FERRY STRIKE", 0), ("VELODROME", 15), ("COUNCIL SELLS", 30), ("DAY 12", 45)]

    def draw(image, i):
        for k, (words, since) in enumerate(rows):
            if i >= since:
                put(image, words, 20 + i, 10 + 24 * k + i // 2)

    steps = np.zeros((75, 4))
    steps[1:, 0], steps[2::2, 1] = 1, 1
    assert {words: start for words, start, *_ in told(draw, steps=steps)} == {words: 40.0 * since for words, since in rows}
