import av
import cv2
import numpy as np
import pytest

from pavfmt import text
from pavfmt.core import Event, Job
from pavfmt.media import Frame
from pavfmt.text import Line, Track, _alike, _continues, _spaced, reading_frames


def line(words: str, box, frame=0, conf=0.99, colour=(255, 255, 255), height=60) -> Line:
    x0, _, x1, _ = box
    at = list(x0 + (np.arange(len(words)) + 0.5) / len(words) * (x1 - x0))
    return Line(frame, np.array(box, float), words, conf, at, np.zeros((32, 64), np.uint8), np.zeros((48, 96, 3), np.uint8), (x0, x1), colour, height)


def changing(frames: int, where: dict[int, int]) -> np.ndarray:
    """For each frame the places that changed: three in a row from the column named."""
    places = np.zeros((frames, 4, 12), bool)
    for frame, column in where.items():
        places[frame, 1, column : column + 3] = True
    return places


def test_reads_once_per_still_stretch_and_catches_short_ones():
    reads = reading_frames(changing(200, {50: 0, 53: 4, 120: 0}), 1000 / 30)
    assert any(50 <= r < 53 for r in reads)
    assert any(0 <= r < 50 for r in reads) and any(120 <= r for r in reads)
    assert len(reads) < 12


def test_reads_what_shows_in_one_place_for_one_frame():
    reads = reading_frames(changing(200, {50: 2, 51: 2, 90: 2, 91: 8, 120: 2, 121: 2, 122: 2, 123: 2}), 1000 / 30)
    assert 50 in reads and not {90, 120, 121, 122} & set(reads)


def test_reads_now_and_then_when_nothing_holds_still():
    reads = reading_frames(changing(300, dict.fromkeys(range(300), 2)), 1000 / 30)
    assert 15 <= len(reads) <= 21


def test_slides_that_stand_for_seconds_are_read_once_each():
    assert reading_frames(changing(6, {3: 0}), 1000) == [2, 5]
    assert reading_frames(changing(3, {1: 0, 2: 0}), 5000) == [0, 1, 2]


def test_one_changed_digit_in_a_long_line_is_seen():
    def picture(words):
        image = np.full((32, 520), 240, np.uint8)
        cv2.putText(image, words, (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 20, 2, cv2.LINE_AA)
        return image

    assert _alike(picture("Exporting 3 files now"), picture("Exporting 3 files now")) > 0.95
    assert _alike(picture("Exporting 3 files now"), picture("Exporting 4 files now")) < 0.9


def test_a_digit_that_changes_under_a_still_camera_is_seen():
    screen = Screen("STEP 2", lambda ink, i: ink)
    for i in range(60):
        screen.small[i] = 60
        for size, shade in ((7, 0), (3, 250)):
            cv2.putText(screen.small[i], "Step 2" if i < 30 else "Step 3", (100, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.75, shade, size, cv2.LINE_AA)
    screen.change = np.append(0, np.abs(np.diff(screen.small.astype(float), axis=0)).max((1, 2)))
    screen.step = np.zeros((60, 4))
    assert np.flatnonzero(text.stroke_changes(screen).any((1, 2))).tolist() == [30]


def test_half_a_reading_does_not_join_two_numbered_texts():
    seen, noise = {}, np.random.default_rng(5)
    for frame, words in ((10, "Step 2"), (20, "Step 2'"), (30, "Step"), (40, "Step 3"), (50, "Step 3")):
        seen[frame] = [line(words, (400, 1240, 400 + 45 * len(words), 1340), frame)]
        seen[frame][0].ink = noise.integers(0, 255, (32, 81), np.uint8)
    job = type("J", (), {"media": type("M", (), {"times": np.arange(60)})})
    assert [t.full.text for t in text.link(job, seen, list(seen))] == ["Step 2", "Step 3"]


def test_two_readings_of_one_caption_are_one_text():
    def seen(one, two):
        a, b = (line(words, (300, 1240, 300 + 40 * len(words), 1330)) for words in (one, two))
        a.ink, b.ink = (np.random.default_rng(k).integers(0, 255, (32, 120), np.uint8) for k in (1, 2))
        return text._same(a, b)

    assert seen("too quiet", "to\u014d quiet") == "same" and seen("isten", "Listen to") == "grown"
    assert not seen("too quiet", "too quick") and not seen("one", "money")


def test_words_known_only_from_the_better_reading_join_the_line_they_begin():
    one = Track([line("too", (335, 1257, 479, 1341))], first=34, last=41, words=[("too", 34)], enter="pop")
    two = Track([line("too quiet", (335, 1255, 749, 1359))], first=41, last=62, words=[("too", 41), ("quiet", 41)])
    (only,) = text._whole([one, two], 30, 30)
    assert (only.first, only.enter, only.words) == (34, "pop", [("too", 34), ("quiet", 41)])


def test_a_small_number_that_ran_on_is_looked_at_again():
    def frame(words):
        image = np.full((200, 400, 3), 70, np.uint8)
        cv2.putText(image, words, (52, 121), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 2, cv2.LINE_AA)
        return image

    box = np.array([50, 102, 130, 125])
    clock = line("59:58", box)
    clock.found, clock.ink = box, text._inked(frame("59:58")[102:125, 50:130])
    assert not text._ran_on(clock, frame("59:58")) and text._ran_on(clock, frame("59:59"))
    clock.text = "words"
    assert not text._ran_on(clock, frame("59:59"))


def test_a_number_in_a_moving_hand_is_followed_from_the_one_time_it_was_read():
    class Eyes:  # a number is a patch as bright as its value
        def find(self, bgr, ratio):
            y, x = np.nonzero(bgr[..., 0])
            return [np.float32([[x.min(), y.min()], [x.max() + 1, y.min()], [x.max() + 1, y.max() + 1], [x.min(), y.max() + 1]])] if len(x) else []

        def read(self, crops, model):
            return [(str(int(c.max())).replace("5", "S"), 0.9, None) for c in crops]

    screen = Screen("", lambda ink, i: ink)
    screen.times = np.arange(120) * screen.frame_ms
    screen.small = np.zeros((120, 270, 480, 3), np.uint8)
    place = [(100 + i, 60 + i, 124 + i, 74 + i) for i in range(120)]
    for i, (x0, y0, x1, y1) in enumerate(place):
        screen.small[i, y0:y1, x0:x1] = 48 - i // 10 if 10 <= i < 100 else 0
    screen.of = lambda *kinds: [Event("picture", "cut", 100 * screen.frame_ms, 100 * screen.frame_ms)]
    once = line("42", place[60], 60)
    once.found = once.box
    still, screen.small = screen.small, np.zeros((120, 270, 480), np.uint8)
    assert not text._passes_by(screen, Track([once], before=55, after=68), [])
    screen.small, screen.frames = 5 * still[..., 0], lambda pick: (Frame(i, screen.times[i], still[i]) for i in sorted(pick))
    (one,) = text.count(screen, Eyes(), [Track([once], before=55, after=68)])
    assert (one.counts["from"], one.counts["to"]) == ("47", "39") and one.counts["per_second"] == pytest.approx(-3, rel=0.1)
    assert one.lines[0].frame <= 14 and one.lines[-1].frame >= 96 and abs(one.lines[-1].box[0] - place[one.lines[-1].frame][0]) < 3


def test_a_sure_line_is_not_read_twice_for_want_of_a_space():
    chinese, joined = line("\u7ed3\u786c\u5be8\u6253\u5446\u4ed7", (0, 0, 240, 40), conf=0.995, height=40), line("onetwothree", (0, 0, 240, 40), conf=0.995, height=40)
    assert text._settled(chinese, 1080) and not text._settled(joined, 1080)
    chinese.conf = 0.97
    assert not text._settled(chinese, 1080)


def test_the_hindi_reader_gives_up_after_a_few_lines_except_on_large_letters():
    asked = []

    class Eyes(text.Reader):
        def read(self, crops, model):
            asked.extend([model] * len(crops))
            return [("???", 0.3, np.zeros(3))] * len(crops)

    eyes, small, large = Eyes(), np.zeros((30, 200, 3), np.uint8), np.zeros((60, 400, 3), np.uint8)
    for _ in range(9):
        text._fair(eyes, [small])
    assert asked.count(text.READ_HINDI) == 4
    text._fair(eyes, [large])
    assert asked.count(text.READ_HINDI) == 5


def test_two_numbers_with_none_between_cost_no_more_reading():
    screen = Screen("", lambda ink, i: ink)
    screen.times, screen.small, asked = np.arange(600) * screen.frame_ms, np.zeros((600, 270, 480, 3), np.uint8), []
    read = screen.frames
    screen.frames = lambda pick: asked.append(len(pick)) or read(pick=pick)
    blind = type("Blind", (), {"read": lambda self, crops, model: [("", 0.0, None)] * len(crops), "find": lambda self, bgr, ratio: []})()
    pair = [numbered("1659", 100), numbered("1675", 130)]
    pair[0].before, pair[1].after = 40, 220
    assert len(text.count(screen, blind, pair)) == 2 and sum(asked) < 12


def test_a_number_in_a_stretch_that_cannot_be_decoded_is_given_up():
    screen = Screen("", lambda ink, i: ink)
    screen.times, screen.frames = np.arange(400) * screen.frame_ms, lambda pick: iter(())
    once = line("42", (100, 100, 124, 114), 200)
    once.found = once.box
    assert text._pursued(screen, None, Track([once], before=195, after=205)) == []


def test_a_line_read_while_it_is_wiped_in_or_out_leaves_no_fragments():
    whole = Track([line("TOVA QUELLER", (357, 270, 591, 293), 252)], before=228, after=348, first=238, last=349, enter="wipe", exit="wipe")
    start = Track([line("TOF", (357, 268, 417, 295), 240)], before=228, after=246, first=240, last=246)
    end = Track([line("TOVA F", (357, 267, 461, 297), 348)], before=343, after=360, first=343, last=353, exit="type")
    text.settle(None, [start, whole])
    (only,) = text._whole([start, whole, end], 24, 11)
    assert (only.first, only.last, only.enter, only.exit) == (238, 353, "wipe", "wipe")


def test_a_line_lost_for_two_quick_readings_goes_on():
    seen = {k: [line("READING CENTRE", (100, 100, 500, 140), k)] for k in (0, 10, 13, 40)} | {16: [], 19: [], 60: [], 80: [], 90: []}
    job = type("J", (), {"media": type("M", (), {"times": np.arange(100) * 1000 / 30})})
    (only,) = text.link(job, seen, sorted(seen))
    assert only.after == 60


def test_dropped_space_is_put_back():
    one = line("ABCD", (0, 0, 200, 60))
    one.mask = np.ones((60, 200), np.uint8)
    for a, b in ((48, 50), (100, 130), (152, 154)):
        one.mask[:, a:b] = 0
    one.at = [24, 75, 141, 177]
    assert _spaced(one).text == "AB CD"


def test_large_turned_letters_are_measured_on_a_small_copy(monkeypatch):
    image = np.full((900, 1600, 3), 40, np.uint8)
    cv2.putText(image, "EXIT", (150, 620), cv2.FONT_HERSHEY_DUPLEX, 14, (0, 200, 250), 40, cv2.LINE_AA)
    turned = cv2.warpAffine(image, cv2.getRotationMatrix2D((800, 450), 12, 1), (1600, 900), borderValue=(40, 40, 40))
    corners = cv2.transform(np.float32([[[130, 280], [1250, 280], [1250, 650], [130, 650]]]), cv2.getRotationMatrix2D((800, 450), 12, 1))[0]
    crop, box = text._upright(turned, corners)
    rows, whole = [], cv2.morphologyEx
    monkeypatch.setattr(cv2, "morphologyEx", lambda picture, *a: rows.append(picture.shape[0]) or whole(picture, *a))
    seen = text._measured(line("EXIT", box), crop)
    assert max(rows) < 200 and seen.height == pytest.approx(300, rel=0.12) and np.abs(np.subtract(seen.colour, (250, 200, 0))).max() < 12


def test_lines_of_one_text_join_and_others_do_not():
    above = Track([line("A hundred", (300, 1000, 760, 1070))], first=10, last=40)
    below = Track([line("percent", (340, 1090, 720, 1160))], first=10, last=40)
    later = Track([line("percent", (340, 1090, 720, 1160))], first=10, last=90)
    yellow = Track([line("percent", (340, 1090, 720, 1160), colour=(250, 220, 90))], first=10, last=40)
    assert _continues(above, below)
    assert not _continues(above, later) and not _continues(above, yellow)


def test_name_or_ai():
    lines = [line("use Al.", (0, 0, 200, 60)), line("Al Engineer", (0, 100, 300, 160))]
    text._name_or_ai(lines)
    assert [x.text for x in lines] == ["use AI.", "AI Engineer"] and lines[1].conf > 0.9
    alone = [line("Al Engineer", (0, 100, 300, 160))]
    text._name_or_ai(alone)
    assert alone[0].conf < 0.8


@pytest.fixture
def captions(tmp_path):
    """Two captions over a plain picture: one arrives word by word at frames 10 and 20, one replaces it at 40."""
    if not all(text.models.kept(repo, "inference.onnx", revision).is_file() for repo, revision in (text.READ, text.DETECT, text.DRAFT)):
        pytest.skip("model files are not on this machine")
    path = tmp_path / "a.mp4"
    with av.open(str(path), "w") as box:
        stream = box.add_stream("libx264", rate=30, options={"crf": "20"})
        stream.width, stream.height, stream.pix_fmt = 540, 960, "yuv420p"
        for i in range(70):
            image = np.full((960, 540, 3), (60, 90, 80), np.uint8)
            words = [("Hello", 100)] * (10 <= i < 40) + [("world", 272)] * (20 <= i < 40) + [("goodbye", 160)] * (40 <= i < 60)
            for word, x in words:
                cv2.putText(image, word, (x, 700), cv2.FONT_HERSHEY_DUPLEX, 1.8, (255, 255, 255), 4, cv2.LINE_AA)
            box.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        box.mux(stream.encode())
    return Job(path, tmp_path)


def test_words_that_light_up_get_their_own_times(captions, tmp_path):
    path = tmp_path / "b.mp4"
    with av.open(str(path), "w") as box:
        stream = box.add_stream("libx264", rate=30, options={"crf": "20"})
        stream.width, stream.height, stream.pix_fmt = 540, 960, "yuv420p"
        for i in range(60):
            image = np.full((960, 540, 3), (60, 90, 80), np.uint8)
            for k, (word, x) in enumerate((("one", 60), ("more", 180), ("time", 340))):
                lit = (5, 22, 41, 99)[k] <= i < (5, 22, 41, 99)[k + 1]
                cv2.putText(image, word, (x, 700), cv2.FONT_HERSHEY_DUPLEX, 1.8, (255, 220, 0) if lit else (255, 255, 255), 5, cv2.LINE_AA)
            box.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        box.mux(stream.encode())
    job = Job(path, tmp_path)
    text.run(job)
    (only,) = job.events
    assert only.data["text"] == "one more time"
    assert [round(w["start"] * 0.03) for w in only.data["words"]] == [5, 22, 41]


def test_captions_are_exact_to_the_frame(captions):
    captions.events.append(Event("picture", "appear", 40 * 1000 / 30, 40 * 1000 / 30, data={"box": [160, 650, 230, 70]}))
    text.run(captions)
    text.explain(captions)
    assert [e.kind for e in captions.events] == ["text", "text"], captions.events
    first, second = captions.events
    frame = 1000 / 30
    assert (first.data["text"], second.data["text"]) == ("Hello world", "goodbye")
    assert [round(w["start"] / frame) for w in first.data["words"]] == [10, 20]
    assert [round(v / frame) for v in (first.start, first.end, second.start, second.end)] == [10, 40, 40, 60]
    assert first.data["colour"] == "white" and first.data["enter"] == "cut"


def test_a_word_placed_past_the_ink_does_not_break_the_glow():
    one = line("one two", (100, 100, 200, 140))
    one.mask = np.ones((40, 100), np.uint8)
    one.at = [105, 120, 130, 201, 203, 205, 207]
    glow = text.Glow(Track([one], after=9), one, 2)
    glow.look(0, np.zeros((200, 200), np.uint8))
    assert len(glow.levels[0]) == 2


def test_text_that_stands_askew_or_goes_with_the_camera_was_filmed():
    class Steps:
        media = type("M", (), {"width": 1000, "height": 1000})
        scan = type("S", (), {"step": np.array([[2.0, 0, 0, 0]] * 31)})

    def seen(x, frame, tilt=0.0):
        one = line("EXIT", (x, 100, x + 200, 160), frame)
        one.found, one.tilt = one.box, tilt
        return one

    assert text._filmed(Steps, Track([seen(100, 0), seen(160, 30)]), [])
    assert not text._filmed(Steps, Track([seen(100, 0), seen(100, 30)]), [])
    assert text._filmed(Steps, Track([seen(100, 0, 12.0)]), [])


class Screen:
    """A video of 270 x 480 pixels in memory, and the text on it as it was read in its frame 20."""

    keys = np.zeros(1)
    frame_ms, width, height = 1000 / 30, 480, 270

    def __init__(self, words: str, draw, light=(60, 120)):
        ground = cv2.GaussianBlur(np.random.default_rng(1).integers(*light, (270, 480), np.uint8), (0, 0), 4)
        ink = np.zeros((270, 480), np.uint8)
        cv2.putText(ink, words, (100, 150), cv2.FONT_HERSHEY_DUPLEX, 1.3, 255, 3, cv2.LINE_AA)
        self.times = np.arange(60) * self.frame_ms
        self.small = np.stack([(ground + (250.0 - ground) * draw(ink, i) / 255).astype(np.uint8) for i in range(60)])
        gaps = np.abs(np.diff(self.small.astype(float), axis=0))
        self.change = np.append(0, [cv2.resize(g, (32, 18), interpolation=cv2.INTER_AREA).max() for g in gaps])
        x, y, w, h = cv2.boundingRect(ink)
        self.media = self.scan = self
        one = line(words, (x, y, x + w, y + h), 20, height=h)
        one.mask = (ink[y : y + h, x : x + w] > 100).astype(np.uint8)
        self.track = Track([one], before=0, after=59)

    def of(self, *kinds):
        return []

    def frames(self, width=None, fmt="rgb24", pick=()):
        yield from (Frame(i, self.times[i], self.small[i]) for i in sorted(pick))


def slid(ink, p):
    return cv2.warpAffine(ink, np.float32([[1, 0, 0], [0, 1, 160 * p]]), (480, 270))


def shrunk(ink, p):
    return cv2.warpAffine(ink, np.float32([[1 - p, 0, 220 * p], [0, 1 - p, 135 * p]]), (480, 270))


def erased(ink, p):
    return np.where(np.arange(480) < 100 + 190 * p, 0, ink)


def undone(ink, p):
    return np.where(np.arange(480) > 360 - np.floor(10 * p) * 26, 0, ink)


@pytest.mark.parametrize(
    ("style", "frames", "gone", "earliest"),
    [
        ("cut", 1, lambda ink, p: ink * (p < 1), 40),
        ("fade", 12, lambda ink, p: ink * (1 - p), 38),
        ("slide", 10, slid, 38),
        ("pop", 8, shrunk, 33),  # letters this small are lost from half their size on
        ("wipe", 10, erased, 36),
        ("type", 20, undone, 38),
    ],
)
def test_how_a_text_leaves(style, frames, gone, earliest):
    screen = Screen("GOODBYE", lambda ink, i: gone(ink, min(1, max(0, (i - 40 + frames) / frames))))
    text.follow(screen, [screen.track])
    text.settle(screen, [screen.track])
    assert (screen.track.enter, screen.track.exit) == ("cut", style)
    assert earliest <= screen.track.last <= 40


def test_a_title_that_slams_in_from_three_times_its_size_pops():
    def slam(ink, i):  # frames 10 to 16 shrink onto the place
        k = 3 - 2 * min(1, (i - 9) / 7) ** 3  # ever faster: far larger still one frame before it lands
        return cv2.warpAffine(ink, np.float32([[k, 0, 192 * (1 - k)], [0, k, 137 * (1 - k)]]), (480, 270)) if i >= 10 else 0 * ink

    screen = Screen("NO LIMITS", slam)
    screen.track.lines[0] = text.replace(screen.track.lines[0], frame=25)
    text.follow(screen, [screen.track])
    assert screen.track.enter == "pop" and 10 <= screen.track.first <= 12


def test_a_line_first_read_while_it_overshoots_is_followed_from_its_start():
    def place(i):
        return 110 * (1 - (i - 10) / 6) if i < 16 else -24 * np.sin((i - 16) / 8 * np.pi) if i < 24 else 0

    screen = Screen("FOLLOW", lambda ink, i: cv2.warpAffine(ink, np.float32([[1, 0, 0], [0, 1, place(i)]]), (480, 270)) if i >= 10 else 0 * ink)
    (home,) = screen.track.lines
    early = text.replace(home, box=home.box + (0, place(17), 0, place(17)), frame=17)
    screen.track.lines = [early, text.replace(home, frame=40)]
    text.follow(screen, [screen.track])
    assert screen.track.enter == "slide" and 10 <= screen.track.first <= 12


def test_a_text_is_there_in_every_frame_it_was_read_in():
    def place(i):  # it stands, jumps too far to be followed, drifts and stands again
        return 0 if i < 22 else 150 + 2 * min(i - 22, 8)

    screen = Screen("GEMINI", lambda ink, i: cv2.warpAffine(ink, np.float32([[1, 0, place(i) - 100], [0, 1, 0]]), (480, 270)) if 12 <= i < 50 else 0 * ink)
    (home,) = screen.track.lines
    screen.track.lines = [text.replace(home, box=home.box + (place(i) - 100, 0, place(i) - 100, 0), frame=i) for i in (15, 35)]
    text.follow(screen, [screen.track])
    text.settle(screen, [screen.track])
    assert screen.track.first <= 15 and 36 <= screen.track.last <= 50


def test_no_size_is_tried_where_the_picture_is_bare(monkeypatch):
    tried, real = [], text.Follower.size
    monkeypatch.setattr(text.Follower, "size", lambda self, *a: tried.append(1) or real(self, *a))
    screen = Screen("GOODBYE", lambda ink, i: ink * (14 <= i < 40))
    text.follow(screen, [screen.track])
    assert (screen.track.first, screen.track.last, screen.track.enter, screen.track.exit) == (14, 40, "cut", "cut") and not tried


def test_a_fade_too_slow_to_see_from_frame_to_frame_ends_when_it_is_gone():
    screen = Screen("GOODBYE", lambda ink, i: ink * min(1, max(0, (58 - i) / 38)), light=(160, 200))
    assert screen.change.max() < text.QUIET
    text.follow(screen, [screen.track])
    text.settle(screen, [screen.track])
    assert screen.track.exit == "fade" and 50 <= screen.track.last <= 58


def test_texts_that_differ_by_one_digit_meet_where_the_picture_turns():
    screen = Screen("ROOM 101", lambda ink, i: ink)
    (one,), ink = screen.track.lines, np.zeros((270, 480), np.uint8)
    cv2.putText(ink, "ROOM 102", (100, 150), cv2.FONT_HERSHEY_DUPLEX, 1.3, 255, 3, cv2.LINE_AA)
    screen.small[33:] = np.where(ink > 100, 250, 90)
    screen.window = lambda a, b: (np.arange(20, 36), None, screen.small[20:36], 1)
    two = Track([text.replace(one, frame=35, text="ROOM 102")], before=20, after=60)
    text.follow(screen, [screen.track, two])
    text.settle(screen, [screen.track, two])
    assert (screen.track.last, two.first) == (33, 33)


def test_white_letters_on_mostly_white_ground_are_told_from_the_bare_ground():
    screen = Screen("GOODBYE", lambda ink, i: ink * (i >= 14))
    letters = screen.small[20] == 250
    ground = np.where(np.random.default_rng(3).random((270, 480)) < 0.1, 40, 245).astype(np.uint8)
    bare, shown = ground, np.where(letters, 250, ground).astype(np.uint8)
    follower = text.Follower(screen.track, screen.track.lines[0], {i: shown if i >= 14 else bare for i in range(21)}, 1, [], np.arange(60) * 9.0)
    cover = [follower.cover(image, follower.box, np.zeros(2)) for image in (bare, shown)]
    assert cover == [pytest.approx(0, abs=0.01), pytest.approx(1, abs=0.01)]


def test_a_block_cursor_is_not_the_first_letter():
    def typed(ink, i):
        shown = int(np.clip((i - 26) // 2, 0, 12))  # the block waits from frame 20 on, the first letter comes at 28
        edge = 100 + 26 * shown
        out = np.where(np.arange(480) >= edge, 0, ink)
        out[120:152, edge : edge + 22] = 250 * (20 <= i < 52)
        return np.maximum(out, cv2.GaussianBlur(out, (0, 0), 3))  # letters and block glow

    screen = Screen("ONE CHAT", typed)
    (one,) = screen.track.lines
    screen.track.lines[0] = text.replace(one, frame=55)
    text.follow(screen, [screen.track])
    assert screen.track.enter == "type" and screen.track.first == 28


def test_faint_letters_on_a_loud_ground_are_not_there_before_they_come():
    ground = np.random.default_rng(4).integers(0, 2, (68, 120), np.uint8) * 200
    ground = cv2.resize(ground, (480, 270), interpolation=cv2.INTER_NEAREST)
    screen = Screen("at", lambda ink, i: ink * (i >= 14))
    letters = screen.small[20] == 250
    shown = np.where(letters, np.minimum(ground.astype(int) + 70, 235), ground).astype(np.uint8)
    screen.track.lines[0].mask = (letters[slice(*(int(v) for v in screen.track.lines[0].box[[1, 3]])), slice(*(int(v) for v in screen.track.lines[0].box[[0, 2]]))]).astype(np.uint8)
    follower = text.Follower(screen.track, screen.track.lines[0], {i: shown if i >= 14 else ground for i in range(21)}, 1, [], np.arange(60) * 9.0)
    follower.under = ground
    assert follower.cover(ground, follower.box, np.zeros(2)) == pytest.approx(0, abs=0.01)


def test_what_a_printed_number_is_worth():
    assert [text._value(n) for n in ("78", "1,250,000", "3.75", "01:05", "1:00:01", "9,5", "1.250.000")] == [78, 1250000, 3.75, 65, 3601, 9.5, 1250000]


def numbered(says: str, frame: int, frames: int = 30) -> Track:
    one = line(says, (100, 100, 100 + 40 * len(says), 160), frame)
    one.ink = np.random.default_rng(len(says) + sum(map(ord, says))).integers(0, 255, (32, 64), np.uint8)
    return Track([one, text.replace(one, frame=frame + frames - 3)], before=frame - 1, after=frame + frames)


@pytest.mark.parametrize(
    ("says", "frames", "counts"),
    [
        (["00:58", "00:59", "01:00", "01:01"], 30, {"from": "00:58", "to": "01:01", "per_second": 1.0}),
        (["19%", "22%", "71%", "25%", "28%"], 15, {"from": "19%", "to": "28%", "per_second": 4.0}),
        (["10", "9", "8"], 30, {"from": "10", "to": "8", "per_second": -1.0}),
        (["31", "45", "44", "43", "42", "41"], 15, {"from": "45", "to": "41", "per_second": -2.0}),
        (["2", "3", "45"], 15, None),
        (["Tip 1", "Tip 2", "Tip 3"], 90, None),
        (["6", "64", "640"], 5, None),
        (["Exporting 3 files", "Exporting 4 files"], 30, None),
    ],
)
def test_a_number_that_runs_is_one_text(says, frames, counts):
    screen = Screen("", lambda ink, i: ink)
    screen.times = np.arange(600) * screen.frame_ms
    screen.small = np.zeros((600, 270, 480, 3), np.uint8)
    blind = type("Blind", (), {"read": lambda self, crops, model: [("", 0.0, None)] * len(crops), "find": lambda self, bgr, ratio: []})()
    tracks = [numbered(words, 10 + k * frames, frames) for k, words in enumerate(says)]
    tracks[1].lines.insert(1, line("half read", tracks[1].lines[0].box, tracks[1].lines[0].frame + 1))
    found = text.count(screen, blind, tracks)
    if not counts:
        assert len(found) == len(says) and not any(t.counts for t in found)
        return
    (one,) = found
    assert (one.lines[0].text, one.lines[-1].text, one.after) == (counts["from"], says[-1], 10 + len(says) * frames)
    assert one.counts["per_second"] == pytest.approx(counts["per_second"], rel=0.1)
    assert text._told(one) == (f"{counts['from']} → {counts['to']}" if "%" not in says[0] else "19 → 28%")


def played(events: list[Event]) -> Job:
    job = Job.__new__(Job)
    job.events, job.media = events, type("M", (), {"width": 1920, "height": 1080})
    return job


def test_small_lines_that_say_what_is_said_are_captions():
    def shown(words, start, y=984, role="ui"):
        return Event("text", "text", start, start + 1900, data={"text": words, "box": [760, y, 400, 30], "height": 30, "role": role})

    spoken = "first we cut the clip then we add the sound and then we send it".split()
    words = [Event("voice", "word", 450 * k, 450 * k + 400, data={"text": w}) for k, w in enumerate(spoken)]
    lane = [shown("First we cut the", 0), shown("clip. Then we add", 2000), shown("the 5 sounds", 4000), shown("then we send it", 6000)]
    others = [shown("Settings", 0, 60), shown("the clip", 1000, 300), shown("Export", 2000, 60, "label")]
    text.voiced(played([*words, *lane, *others]))
    assert [e.data["role"] for e in lane] == ["caption"] * 4
    assert [e.data["role"] for e in others] == ["ui", "ui", "label"]
    for says, apart in ((["Export"] * 3, 4000), (["Chapter one", "The first mistake", "Chapter two"], 60_000)):
        named = [shown(s, apart * k) for k, s in enumerate(says)]
        words = [Event("voice", "word", e.start + 300 * k, e.start + 300 * k + 250, data={"text": w}) for e in named for k, w in enumerate(e.data["text"].split())]
        text.voiced(played([*words, *named]))
        assert [e.data["role"] for e in named] == ["ui"] * 3


def test_a_sharp_sign_without_a_number_is_no_counter():
    screen = Screen("", lambda ink, i: ink)
    screen.times, screen.small, screen.frames = np.arange(400) * screen.frame_ms, None, lambda pick: iter(())
    once = line("C#", (100, 100, 148, 130), 200)
    once.found = once.box
    assert [t.counts for t in text.count(screen, None, [Track([once], before=195, after=205)])] == [None]


def test_a_sharp_sign_is_not_mixed_up_with_a_number():
    screen = Screen("", lambda ink, i: ink)
    screen.times = np.arange(200) * screen.frame_ms
    lines = [line(words, (100, 100, 180, 160), 10 + 10 * k) for k, words in enumerate(("#5", "#6", "8 7", "#8", "#9"))]
    assert text._counted(screen, [Track(lines, before=9, after=60)], []).counts["to"] == "9"


@pytest.mark.parametrize("first", ["counter", "word"])
def test_a_counter_read_as_letters_once_stays_a_counter(first):
    counter = Track([line("12%", (100, 100, 200, 160), 10), line("97%", (100, 100, 200, 160), 60)], first=10, last=61, counts={"from": "12", "to": "97", "per_second": 50.0, "which": 0})
    word = Track([line("IOO", (100, 100, 200, 160), 40, conf=0.999)], first=11 if first == "counter" else 9, last=61)
    (one,) = text._whole([counter, word], 30, 30)
    assert text._told(one) == "12 \u2192 97%"
