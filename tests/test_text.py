import copy
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from pavfmt import models, text
from pavfmt.core import Event, Job
from pavfmt.media import Frame
from pavfmt.pack import Kept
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


def test_labels_that_show_while_the_view_moves_for_a_second_are_read():
    places = changing(300, {i: 2 for i in range(100, 170)})  # one move in a recording that mostly stands still
    reads = text.reading_frames(places, 1000 / 60)
    assert max(b - a for a, b in zip(reads, reads[1:]) if a >= 100 and b <= 170) <= 31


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


@pytest.mark.parametrize("held, fetches", [(1, 2), (200_000_000, 1)])
def test_a_number_in_a_moving_hand_is_followed_from_the_one_time_it_was_read(monkeypatch, held, fetches):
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
    asked = []
    screen.small, screen.frames = 5 * still[..., 0], lambda pick: asked.append(pick) or (Frame(i, screen.times[i], still[i]) for i in sorted(pick))
    monkeypatch.setattr(text, "HELD", held)
    (one,) = text.count(screen, Eyes(), [Track([once], before=55, after=68)])
    assert sum(max(pick) < 60 for pick in asked) == fetches  # beside the one that takes in both sides. Each is decoded from a key frame on
    assert (one.counts["from"], one.counts["to"]) == ("47", "39") and one.counts["per_second"] == pytest.approx(-3, rel=0.1)
    assert one.lines[0].frame <= 14 and one.lines[-1].frame >= 96 and abs(one.lines[-1].box[0] - place[one.lines[-1].frame][0]) < 3
    before = [Track([line(str(48 - k // 10), place[35], k)], before=k - 5, after=k + 5) for k in (25, 35, 45)]  # part of its way, read by itself
    for k, track in enumerate(before):
        track.lines[0].found, track.lines[0].ink = track.lines[0].box, np.random.default_rng(k).integers(0, 255, (32, 64), np.uint8)
    (one,) = text.count(screen, Eyes(), [*before, Track([once], before=55, after=68)])
    assert (one.counts["from"], one.counts["to"]) == ("47", "39")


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


def test_without_the_hindi_reader_all_else_is_read():
    class Eyes(text.Reader):
        def read(self, crops, model):
            if model == text.READ_HINDI:
                raise models.Missing("the model could not be fetched")
            return [("Sale", 0.6, np.zeros(4))] * len(crops)

    eyes = Eyes()
    assert [r[0] for r in text._fair(eyes, [np.zeros((30, 200, 3), np.uint8)])] == ["Sale"]
    assert eyes.warnings == ["Lines in Hindi were not read: the model could not be fetched."]


def test_two_numbers_with_none_between_cost_no_more_reading():
    screen = Screen("", lambda ink, i: ink)
    screen.times, screen.small, asked = np.arange(600) * screen.frame_ms, np.zeros((600, 270, 480, 3), np.uint8), []
    read = screen.frames
    screen.frames = lambda pick: asked.append(len(pick)) or read(pick=pick)
    blind = type("Blind", (), {"read": lambda self, crops, model: [("", 0.0, None)] * len(crops), "find": lambda self, bgr, ratio: []})()
    pair = [numbered("1659", 100), numbered("1675", 130)]
    pair[0].before, pair[1].after = 40, 220
    assert len(text.count(screen, blind, pair)) == 2 and sum(asked) < 12


def test_a_number_that_fills_the_picture_has_nowhere_to_go_and_is_not_chased():
    screen = Screen("", lambda ink, i: ink)
    screen.small = np.random.default_rng(3).integers(0, 255, (60, 270, 480), np.uint8)
    passes = lambda box: text._passes_by(screen, Track([line("42", box, 20)], before=15, after=28), [])
    assert passes((200, 100, 240, 130)) and not passes((20, 60, 460, 200))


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


def window(whole: str, left: float, frame: int, wide=480, letter=12.0) -> Track:
    """What is read of a long line whose first letter stands at `left`: the letters inside the picture, those at its edges cut and misread."""
    at = left + letter * (np.arange(len(whole)) + 0.5)
    shown = np.flatnonzero((at > 2) & (at < wide - 2))
    said = [whole[k] for k in shown]
    for k in (0, -1):
        if whole[shown[k]].isalpha() and (shown[k] != 0 or left < 0):
            said[k] = "I"
    one = line("".join(said), (max(0, at[shown[0]] - 6), 240, min(wide, at[shown[-1]] + 6), 262), frame, height=16)
    one.at, one.found = list(at[shown]), one.box
    return Track([one], before=frame - 20, after=frame + 20)


@pytest.mark.parametrize("again", [False, True])
def test_a_line_that_runs_through_the_picture_is_one_text(again):
    news = "Ferry strike enters day 12 +++ Council sells the old velodrome +++ Snow above 900 metres +++ "
    screen = Screen("", lambda ink, i: ink)
    screen.times = np.arange(1200) * screen.frame_ms
    said = news * 2 if again else news
    parts = [window(said, 480 - 4 * i, i) for i in range(30, 670 if again else 390, 30)]
    beside = Track([line("18:42", (400, 20, 460, 40), 0)], before=0, after=1200)
    rows = text.roll(screen, [*parts, beside])
    assert beside in rows and len(rows) == 2
    (one,) = [t for t in rows if t.rolls]
    assert one.full.text == news.strip() and one.rolls == {"to": "left", "per_second": pytest.approx(120, rel=0.03), "repeats": again}
    assert one.first <= 2 and one.last == pytest.approx((480 + 12 * len(said)) / 4, abs=12)


def test_a_running_line_that_is_still_coming_in_when_the_video_ends():
    screen = Screen("", lambda ink, i: ink)
    screen.times = np.arange(110) * screen.frame_ms
    (one,) = text.roll(screen, [window("Ferry strike enters day 12 +++ Council sells", 480 - 4 * i, i) for i in range(20, 101, 20)])
    assert one.full.text[:20] == "Ferry strike enters " and one.first <= 2 and one.last == 110 and one.exit == "cut"


def test_a_line_that_slides_in_whole_does_not_roll():
    screen = Screen("", lambda ink, i: ink)
    parts = [window("Follow for more", x, k) for k, x in ((0, 40), (10, 80), (20, 120), (30, 160))]
    assert text.roll(screen, parts) == parts


def test_a_part_of_a_line_is_not_a_second_line():
    def corners(x0, y0, x1, y1):
        return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])

    whole, part, other, tilted = corners(62, 649, 179, 672), corners(62, 648, 99, 672), corners(200, 649, 260, 672), corners(0, 500, 400, 700)
    assert len(text._once([part, whole, other])) == 2 and len(text._once([whole, tilted])) == 2


def test_cells_of_one_row_are_one_text_and_columns_far_apart_are_not():
    row = [Track([line(w, (x0, 239, x1, 258), height=19, colour=c)], first=138, last=360) for w, x0, x1, c in (("88-1407", 185, 280, (20, 20, 20)), ("Reykjavik", 325, 448, (20, 20, 20)), ("in customs", 493, 620, (200, 90, 0)))]
    assert text._in_row(row[0], row[1], 32) and text._in_row(row[1], row[2], 32) and not text._in_row(row[0], row[2], 32)
    later = Track([line("sent", (640, 239, 680, 258), height=19)], first=200, last=360)
    assert not text._in_row(row[2], later, 32)


def test_a_pointer_that_passes_over_a_line_with_a_number_does_not_split_it():
    plain, covered = line("Export quality: 82%", (440, 318, 640, 342), height=19), line("Expot qu Nit:82%", (440, 310, 642, 366), height=45)
    plain.ink, covered.ink = (np.random.default_rng(k).integers(0, 255, (32, 120), np.uint8) for k in (1, 2))
    assert text._same(plain, covered) == text._same(covered, plain) == "same"
    covered.text = "Expot qu Nit:63%"
    assert text._same(plain, covered) == ""


def test_a_text_is_not_pushed_back_by_a_reading_of_itself():
    early = Track([line("Follow for more", (0, 704, 1000, 994), 839)], first=823, last=831, before=806)
    late = Track([line("Follow for more", (134, 809, 946, 893), 845)], first=823, last=900, before=806)
    text.settle(None, [early, late])
    assert late.first == 823


def test_two_tight_lines_in_one_box_are_told_apart():
    def box_of(*lines, rule=False):
        crop = np.full((16 * len(lines) + 8, 150, 3), 235, np.uint8)
        for k, words in enumerate(lines):
            cv2.putText(crop, words, (4, 17 + 16 * k), cv2.FONT_HERSHEY_DUPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
        if rule:
            crop[-4:-2, 4:120] = 90
        return crop, np.array([40.0, 60.0, 190.0, 60.0 + len(crop)])

    (_, upper), (_, lower) = text._rows(*box_of("FREEDOM", "CAKES"))
    assert upper[1] == 60 and lower[3] == 100 and 74 <= upper[3] <= lower[1] + 1 <= 86
    for one in (box_of("gypsy: ij"), box_of("FREEDOM", rule=True), box_of("E = F")):
        assert len(text._rows(*one)) == 1


def test_a_short_word_read_alike_twice_is_kept():
    class Eyes(text.Reader):
        def read(self, crops, model):
            return [("Steps", 0.93, np.linspace(0.1, 0.9, 5))] * len(crops)

    def kept(*confs):
        lines = [line("Steps", (40, 40, 110, 56), 30 * k, conf, height=15) for k, conf in enumerate(confs)]
        return bool(text.fair_copy(Eyes(), [Track(lines)], 1080))

    assert kept(0.93, 0.88) and not kept(0.93) and not kept(0.93, 0.93)  # the same twice was only carried on


def test_the_better_reader_is_asked_once_for_a_place():
    asked = []

    class Eyes(text.Reader):
        def read(self, crops, model):
            asked.extend([model] * len(crops))
            return [("EX1T", 0.4, np.zeros(4)) if model == text.DRAFT else ("EXIT", 0.9, np.zeros(4))] * len(crops)

    eyes, sign = Eyes(), np.zeros((40, 160, 3), np.uint8)
    for k in range(6):  # half a second apart, moving with the picture
        assert text._draft(eyes, [sign], [np.array([100 + 8 * k, 100, 260 + 8 * k, 140])], 500.0 * k)[0][0] == "EXIT"
    text._draft(eyes, [sign], [np.array([900, 100, 1060, 140])], 2600.0)
    assert asked.count(text.READ) == 3
    other = np.random.default_rng(2).integers(0, 255, (40, 160, 3), np.uint8)
    text._draft(eyes, [other], [np.array([900, 100, 1060, 140])], 2700.0)  # the next caption in the same place
    assert asked.count(text.READ) == 4


def test_what_looks_like_a_letter_or_two_in_the_scene_for_a_moment_is_not_told():
    def told(words, role, conf=0.98, ms=300):
        data = {"text": words, "role": role, "height": 200, "box": [100, 100, 300, 200]}
        return bool(text.tidy([Event("text", "text", 1000, 1000 + ms, conf, 8, "text", data)], 1080))

    assert not told("N", "scene") and not told("JAV", "scene", 0.6)
    assert told("UP", "title") and told("M", "title") and told("IS", "scene") and told("N", "scene", ms=700) and told("STOP", "scene", 0.8)


def test_the_middle_of_a_line_read_before_the_rest_belongs_to_it():
    def said(words, x0, x1, start=0):
        one = line(words, (x0, 1090, x1, 1150), height=57)
        one.at = [x0 + (k + 0.5) * (x1 - x0) / len(words) for k in range(len(words))]
        one.ink = np.random.default_rng(len(words)).integers(0, 255, (32, 120), np.uint8)
        return one

    part, whole = said("MING SOOI", 397, 797 - 0), said("COMING SOON", 309, 797)
    assert text._same(part, whole) == text._same(whole, part) == "same"
    assert text._same(said("MING SOOI", 200, 600), whole) == ""  # other letters stand there
    assert text._same(said("Made for cats", 100, 490), said("Made for dolphins", 100, 610)) == ""


def moving(screen, by):
    """The same video with the picture behind the letters, or all of it, going aside by so many pixels a frame."""
    ground = cv2.GaussianBlur(np.random.default_rng(4).integers(0, 255, (270, 900), np.uint8), (0, 0), 3).astype(float)
    screen.small = np.stack([np.clip((ground[:, 3 * i : 3 * i + 480] - 120) * 4 + 90, 0, 200) for i in range(60)]).astype(np.uint8)
    return screen


def test_what_keeps_its_place_is_a_graphic_and_what_moves_is_print_in_the_scene():
    def told(way, grain=True, **more):
        screen = moving(Screen("EXIT", lambda ink, i: 0 * ink), 3)
        (home,) = screen.track.lines
        x0, y0, x1, y1 = (int(v) for v in home.box)
        for i in range(60):
            dx, dy = way(i)
            view = screen.small[i, y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            view[home.mask > 0] = 250
        home = text.replace(home, crop=np.random.default_rng(6).integers(60, 120, (48, 160, 3), np.uint8) // (1 if grain else 255))
        track = Track([home], first=0, last=60, enter="slide", exit="slide", **more)
        return text.lay(screen, [track])[0]

    graphic, sign = told(lambda i: (0, 0)), told(lambda i: (2 * (i - 20), (i - 20) // 4))
    assert not graphic.filmed and graphic.enter == "slide"
    assert sign.filmed and (sign.enter, sign.exit) == ("cut", "cut")
    assert not told(lambda i: (-60 + 6 * min(i, 10), 0)).filmed  # it slides in and then stays
    page = told(lambda i: (2 * (i - 20), (i - 20) // 4), grain=False)  # a page on a screen that is moved
    assert not page.filmed and (page.enter, page.exit) == ("cut", "cut")


def test_a_graphic_goes_on_while_it_is_pale_and_past_what_was_misread():
    screen = Screen("ANIMATION", lambda ink, i: ink * (0.06 if 20 < i < 34 else 1))
    (home,) = screen.track.lines
    again, bit = text.replace(home, frame=40), text.replace(home, text="ANIMATI", frame=50)
    (one,) = text.lay(screen, [Track([home], first=0, last=21), Track([again], first=34, last=45, enter="slide"), Track([bit], first=46, last=60)])
    assert (one.first, one.last, one.full.text) == (0, 60, "ANIMATION")


def test_a_graphic_is_followed_back_to_where_it_came():
    screen = Screen("ANIMATION", lambda ink, i: ink * (i >= 7))
    (home,) = screen.track.lines
    (one,) = text.lay(screen, [Track([text.replace(home, frame=40)], first=33, last=60)])
    assert (one.first, one.last) == (7, 60)
    (one,) = text.lay(screen, [Track([text.replace(home, frame=40)], first=33, last=60, enter="fade")])
    assert one.first == 33  # how it came is known


def test_print_in_the_scene_is_one_text_for_a_shot():
    def sign(words, start, end, conf=0.97, height=40):
        return Event("text", "text", start, end, conf, 8, "text", {"text": words, "role": "scene", "height": height, "box": [0, 0, 9, 9]})

    told = text.one_sign([sign("TRAINING CENTRE", 100, 2000), sign("TRAINING CENTRE", 3700, 4900), sign("CENTR", 2500, 2900), sign("12002", 600, 900, 0.61), sign("TRAINING CENTRE", 5100, 6000)], [5000.0])
    assert [(e.data["text"], e.start, e.end) for e in told] == [("TRAINING CENTRE", 100, 4900), ("TRAINING CENTRE", 5100, 6000)]


def test_what_drifts_about_is_one_text_however_often_it_was_lost():
    def logo(words, start, end, **more):
        return Event("text", "text", start, end, 0.97, 8, "text", {"text": words, "role": "label", "height": 40, "box": [0, 0, 9, 9]} | more)

    drift = {"adrift": True}
    told = text.one_sign([logo("WIKIQUOTE", 8700, 11000, **drift), logo("IKIQUO", 9200, 15000, **drift), logo("WIKIQUOTE", 15100, 16200, **drift), logo("N", 9000, 12000, **drift), logo("TIDEBOOK", 9000, 9900)], [])
    assert [(e.data["text"], e.start, e.end) for e in told] == [("WIKIQUOTE", 8700, 16200), ("TIDEBOOK", 9000, 9900)]
    assert len(text.one_sign([logo("MEDIA", 0, 5000, **drift), logo("MEDIA", 100, 5000, **drift)], [])) == 2
    label, line = logo("Harbour", 2000, 8000, box=[720, 110, 96, 20], **drift), logo("The harbour closes early", 6500, 7300, box=[580, 175, 120, 30], **drift)
    assert [(e.data["text"], e.start) for e in text.one_sign([label, line], [])] == [("Harbour", 2000), ("The harbour closes early", 6500)]  # not a piece of it: it stands elsewhere at the same time
    bit = logo("arbour", 2000, 8000, box=[720, 110, 96, 20], **drift)
    assert [(e.data["text"], e.start) for e in text.one_sign([bit, line], [])] == [("The harbour closes early", 2000)]


def test_nothing_read_is_not_nothing_there():
    assert "may be there" in text._nothing_read(179, [600.0])
    told = text._nothing_read(179, [600.0 + 1000 * k for k in range(14)])
    assert "14 of them" in told and "0.6, 3.6" in told


@pytest.mark.parametrize(("words", "share"), [("\u7ae0\u9b5a", 1), ("Sun", 1), ("27", 1), ("sun", 1 / 0.74), ("sub", 1)])
def test_only_small_letters_without_an_ascender_are_lower_than_the_line(words, share):
    crop = np.full((40, 90, 3), 20, np.uint8)
    for x in (10, 35, 60):
        crop[10:30, x : x + 4] = crop[10:14, x : x + 16] = crop[26:30, x : x + 16] = 250
    one = text._measured(line(words, (0, 0, 90, 40)), crop)
    assert one.height == pytest.approx(20 * share, abs=2)


def test_digits_uncovered_one_by_one_are_no_counter():
    assert text._steady(["2", "72", "572", "7572", "27572"], [0.0, 200.0, 400.0, 600.0, 800.0]) is None


def test_the_same_words_in_the_same_place_have_one_role():
    def label(words, start, end, role, x=1700):
        return Event("text", "text", start, end, 1, 8, "text", {"text": words, "role": role, "height": 11, "box": [x, 1005, 117, 11]})

    told = [label("ANIMATION", 0, 16000, "mark"), label("ANIMATION", 37000, 39000, "label"), label("ANIMATION", 20000, 21000, "label", x=200), label("LIVE", 30000, 31000, "label")]
    text.one_role(told)
    assert [e.data["role"] for e in told] == ["mark", "mark", "label", "label"]


def test_stretches_read_side_by_side_give_what_one_reading_gives(monkeypatch):
    class Eyes(text.Reader):
        net = finder = None

        def find(self, bgr, ratio):
            y, x = np.nonzero(bgr[..., 0] > 200)
            return [np.float32([[x.min(), y.min()], [x.max() + 1, y.min()], [x.max() + 1, y.max() + 1], [x.min(), y.max() + 1]])] if len(x) else []

        def read(self, crops, model):
            return [("WIDE" if c.shape[1] > 150 else "ONE", 0.97, np.linspace(0.1, 0.9, 4 if c.shape[1] > 150 else 3)) for c in crops]

    screen = Screen("", lambda ink, i: ink)
    screen.small = np.full((60, 270, 480), 60, np.uint8)
    for i in range(60):  # one text, then another from frame 25 on
        screen.small[i, 100:130, 100 : 300 if i >= 25 else 190 : 6] = 250
    screen.change = np.append(0, np.abs(np.diff(screen.small.astype(float), axis=0)).max((1, 2)))
    screen.frames = lambda width=None, fmt="rgb24", pick=(): (Frame(i, screen.times[i], np.repeat(screen.small[i][..., None], 3, 2)) for i in sorted(pick))
    screen.luma, screen.duration_ms = screen.small, 2000
    screen.of = lambda *kinds: [Event("picture", "cut", screen.times[25], screen.times[25])]
    assert text._parts(60, [25]) == [0, 25, 60]
    said = []
    for parts in (1, 3):
        monkeypatch.setattr(text, "PARTS", parts)
        moments, lines = text.look_all(screen, Eyes())
        said.append([(t.lines[0].text, t.lines[0].frame < 25) for t in text.link(screen, lines, moments)])
    assert said[0] == said[1] == [("ONE", True), ("WIDE", False)]


@pytest.mark.parametrize("pause, noticed", [(1, True), (30, True), (1, False), (30, False)])
def test_a_line_that_is_typed_is_read_to_its_last_letter(pause, noticed):
    """Each look finds one letter more, or the whole rest at once. Small letters are often not noticed as a change, while something else on the screen is."""
    words = "A STURDY BOAT FOR THE HARBOUR"
    screen = Screen("", lambda ink, i: ink)
    screen.small[:] = 90
    screen.small[:, :4, :4] = screen.small[:, -4:, -4:] = 240  # no bars
    shown = [len(words) if i >= 50 else min(len(words), 12 + (i // 3 if pause == 1 else 0)) for i in range(60)]
    for image, n in zip(screen.small, shown):
        cv2.putText(image, words[:n], (60, 118), cv2.FONT_HERSHEY_DUPLEX, 0.6, 240, 1, cv2.LINE_AA)

    class Eyes(text.Reader):
        net = finder = None

        def find(self, bgr, ratio):
            ink = bgr[..., 0] > 150
            ink[:4, :4] = ink[-4:, -4:] = False
            if not ink.any():
                return []
            (top, left), (low, right) = np.argwhere(ink).min(0), np.argwhere(ink).max(0)
            return [np.float32([[left - 3, top - 4], [right + 4, top - 4], [right + 4, low + 5], [left - 3, low + 5]])]

        def read(self, crops, model):
            wide = [cv2.getTextSize(words[:n], cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)[0][0] for n in range(len(words) + 1)]
            found = [words[: int(np.argmin(np.abs(np.array(wide) - c.shape[1] + 7)))] for c in crops]
            return [(t, 0.97, (np.arange(len(t)) + 0.5) / len(t)) for t in found]

    screen.luma, screen.duration_ms = screen.small, 2000
    screen.frames = lambda pick: iter([Frame(i, screen.times[i], cv2.cvtColor(screen.small[i], cv2.COLOR_GRAY2RGB)) for i in sorted(pick)])
    places = np.zeros((60, 30, 53), bool)
    places[1:, 11:14, 6:50] = noticed
    places[1:, 27:29, 20:22] = True
    looks = [4, 10, 16, 22, 28, 34, 40, 46, 58]
    seen = text.look(screen, Eyes(), looks, places)
    assert seen[58][0].text == words
    for i in looks:
        assert abs(len(seen[i][0].text) - shown[i]) <= 1


def test_nothing_comes_behind_a_line_that_ends_at_the_edge_of_the_picture():
    screen = Screen("", lambda ink, i: ink)
    assert text._went_on(screen, line("TO THE EDGE", (10, 100, screen.width, 120), 20, height=20), 0, 5) is None


def test_texts_followed_side_by_side_come_out_as_one_after_the_other():
    told = []
    for alone in (True, False):
        screen = Screen("GOODBYE", lambda ink, i: ink * (14 <= i < 40))
        screen.alone, tracks = alone, [Track([text.replace(screen.track.lines[0], frame=frame)], before=0, after=after) for frame in range(16, 30) for after in (45, 59)]
        text.follow(screen, tracks)
        told.append([(t.first, t.last, t.enter, t.exit, t.words) for t in tracks])
    assert told[0] == told[1] and {t[:2] for t in told[0]} == {(14, 40)}


def test_how_small_print_left_is_not_asked(monkeypatch):
    asked = []
    monkeypatch.setattr(text.Follower, "strengths", lambda self, box: asked.append(1) or {})
    screen = Screen("GOODBYE", lambda ink, i: ink * (14 <= i < 40))
    screen.track.lines[0].height = 4
    text.follow(screen, [screen.track])
    assert (screen.track.first, screen.track.last) == (14, 40) and not asked


def test_a_list_that_scrolls_over_a_photo_is_not_in_the_photo():
    screen = moving(Screen("EXIT", lambda ink, i: 0 * ink), 0)
    screen.small[:] = screen.small[0]  # the photo stands still, the words go up over it
    (home,) = screen.track.lines
    x0, y0, x1, y1 = (int(v) for v in home.box)
    for i in range(60):
        screen.small[i, y0 + 40 - 2 * i : y1 + 40 - 2 * i, x0:x1][home.mask > 0] = 250
    home = text.replace(home, box=home.box + (0, 0, 0, 0), crop=np.random.default_rng(6).integers(60, 120, (48, 160, 3), np.uint8))
    (one,) = text.lay(screen, [Track([home], first=5, last=45, enter="slide", exit="slide")])
    assert not one.filmed and (one.enter, one.exit) == ("cut", "cut")


def test_without_small_copies_the_places_of_the_readings_tell_what_moves():
    def told(steps):
        lines = [line("EXIT", (100 + d, 50, 200 + d, 80), 10 * k) for k, d in enumerate(steps)]
        for k, one in enumerate(lines):
            one.found, one.ink = one.box, np.full((32, 64), k, np.uint8)
            one.crop = np.random.default_rng(k).integers(60, 120, (48, 160, 3), np.uint8)
        return text._lay_by_place([Track(lines, first=0, last=50, enter="slide", exit="slide")])[0]

    assert told([0, 20, 44, 70, 95]).filmed and told([0, 20, 44, 70, 95]).enter == "cut"
    assert not told([-60, 0, 0, 1, 0]).filmed and told([-60, 0, 0, 1, 0]).enter == "slide"


def test_a_sign_in_a_still_shot_has_the_dull_light_of_a_thing():
    def track(low, high, first, last, y=50):
        crop = np.random.default_rng(3).integers(low, high, (48, 160, 3), np.uint8)
        return Track([text.replace(line("TOKUMARU", (100, y, 300, y + 30), first), crop=crop)], first=first, last=last)

    sign, title, short = track(40, 130, 0, 27), track(0, 255, 0, 27), track(40, 130, 5, 20)
    assert [text._belongs_to(t, [0, 27, 90], [t]) for t in (sign, title, short)] == [True, False, False]
    assert not text._belongs_to(sign, [0, 90], [sign]) and not text._belongs_to(sign, [0, 27, 90], [sign, track(40, 130, 30, 60)])


def test_the_better_reader_gives_up_on_scribble_but_not_on_large_letters():
    asked = []

    class Eyes(text.Reader):
        def read(self, crops, model):
            asked.extend([model] * len(crops))
            return [("?", 0.2, np.zeros(1))] * len(crops)

    eyes, rng = Eyes(), np.random.default_rng(1)
    small, large = (lambda: rng.integers(0, 255, (24, 160, 3), np.uint8)), rng.integers(0, 255, (80, 300, 3), np.uint8)
    for k in range(20):
        text._draft(eyes, [small()], [np.array([50 * k, 0, 50 * k + 160, 24])], 3000.0 * k)
    assert 4 <= asked.count(text.READ) <= 9
    before = asked.count(text.READ)
    text._draft(eyes, [large], [np.array([0, 300, 300, 380])], 90_000.0)
    assert asked.count(text.READ) == before + 1


@pytest.mark.parametrize(("size", "width"), [((1246, 720), 1246), ((1920, 1080), 960), ((1080, 1920), 540), ((480, 854), 480), ((2560, 1440), 853)])
def test_small_print_is_followed_in_a_whole_fraction_of_the_size(size, width):
    assert text._follow_width(*size) == width


def test_a_video_is_parted_at_cuts_alone():
    assert text._parts(900, [310, 590, 20]) == [0, 310, 590, 900]
    assert text._parts(900, [310]) == [0, 310, 900]
    assert text._parts(900, []) == text._parts(900, [20, 880]) == [0, 900]


def test_nothing_stands_in_a_scene_that_was_drawn():
    def said(start, role, **more):
        return Event("text", "text", start, start + 2000, 1, 8, "text", {"text": "1/15", "role": role, "height": 60, "box": [100, 100, 90, 60], "enter": "cut", "exit": "cut"} | more)

    texts = [said(0, "scene"), said(5000, "scene"), said(0, "ui", box=[600, 300, 90, 20], height=20)]
    shots = [Event("picture", "shot", 0, 4000, data={"made": "graphics"}), Event("picture", "shot", 4000, 8000, data={})]
    job = SimpleNamespace(media=SimpleNamespace(width=1920, height=1080, duration_ms=8000, frame_ms=33), of=lambda *kinds: texts if "text" in kinds else shots if "shot" in kinds else [])
    text.drawn(job)
    assert [e.data["role"] for e in texts] == ["title", "scene", "ui"]


def test_letters_typed_in_small_print_are_a_change_and_a_cursor_is_not():
    typed = [(10 + 4 * k, 7, 20 + k) for k in range(6)]
    cursor = [(200 + 15 * k, 9, 40) for k in range(6)]
    assert text._creeping(typed + cursor + [(400, 3, 5)], 30) == typed


def test_a_line_typed_a_letter_a_frame_for_a_second_is_typed():
    def draw(ink, i):  # 46 frames, two columns of letters apart by nearly nothing
        return np.where(np.arange(480) < 100 + 4 * max(0, i - 4), ink, 0)

    screen = Screen("INSTALLTHEEYES", draw)
    (home,) = screen.track.lines
    words = home.text
    screen.track.lines = [text.replace(home, text=words[:5], frame=24), text.replace(home, text=words[:9], frame=34), text.replace(home, frame=58)]
    text.follow(screen, [screen.track])
    assert screen.track.enter == "type"


def test_the_whole_line_is_told_not_what_was_typed_of_it_first():
    screen = Screen("CLAUDEEYES", lambda ink, i: np.where(np.arange(480) < (230 if i < 20 else 480), ink, 0))
    (home,) = screen.track.lines
    half = text.replace(home, text="CLAUDE", box=home.box - (0, 0, home.box[2] - 230, 0), mask=home.mask[:, : int(230 - home.box[0])], frame=10)
    (one,) = text.lay(screen, [Track([half], first=0, last=45), Track([text.replace(home, conf=0.96, frame=40)], first=20, last=60)])
    assert one.full.text == "CLAUDEEYES" and (one.first, one.last) == (0, 60)


def test_a_thing_that_is_held_still_wanders_a_little():
    def told(steps):
        screen = moving(Screen("NEWS", lambda ink, i: 0 * ink), 0)
        screen.small = np.repeat(np.full((1, 270, 480), 70, np.uint8), 60, 0)
        (home,) = screen.track.lines
        x0, y0, x1, y1 = (int(v) for v in home.box)
        for i in range(60):
            screen.small[i, y0 : y1, x0 + steps[i] : x1 + steps[i]][home.mask > 0] = 250
        track = Track([home], first=0, last=60)
        return text._stands(track, text.Follower(track, home, {20: screen.small[20]}, 1, [], np.cumsum(screen.change)), screen.small)

    assert told([0] * 60) and not told([(k // 3) % 3 - 1 for k in range(60)])


def test_a_list_of_figures_that_is_read_differently_is_no_counter():
    for said, number in (("1.2.3.4.5", False), ("3.4..5", False), ("12:07", True), ("1,250", True), ("3.5", True), ("00400", True), ("1:02:03.5", True)):
        assert bool(text.FORM.fullmatch(said)) == number


def test_a_mark_that_was_read_late_is_told_from_the_first_frame_that_shows_it():
    screen = moving(Screen("NEWS", lambda ink, i: 0 * ink), 3)
    (home,) = screen.track.lines
    x0, y0, x1, y1 = (int(v) for v in home.box)
    for i in range(4, 60):
        screen.small[i, y0:y1, x0:x1][home.mask > 0] = 250
    screen.of = lambda *kinds: [Event("picture", "cut", screen.times[30], screen.times[30])]
    bit = text.replace(home, text="N WS", conf=0.8, frame=50)
    drift, cuts = np.cumsum(screen.change), [30]
    late, other = Track([text.replace(home, frame=k, conf=0.9 + k / 1000) for k in (40, 45)], first=38, last=60), Track([bit], first=49, last=56)
    told = text._fixed([late, other], {id(late): True, id(other): True}, screen.small, 1, cuts, drift, 40)
    assert [(t.full.text, t.first, t.last) for t in told] == [("NEWS", 4, 60)]


def test_a_text_that_is_not_laid_over_begins_with_its_shot():
    screen = Screen("PAGE", lambda ink, i: ink * (i >= 24))
    (home,) = screen.track.lines
    small, drift = screen.small.copy(), np.cumsum(screen.change)
    early = Track([text.replace(home, frame=40)], first=10, last=55, enter="fade")
    text._keep_to_shots([early], {}, small, 1, [24, 50], drift)
    assert (early.first, early.last, early.enter) == (24, 50, "cut")


def test_the_lines_of_a_card_that_grows_came_together():
    def row(k, first, **more):
        return Track([line("some words", (100, 100 + 30 * k, 300, 120 + 30 * k), first + 5, height=18)], first=first, last=90, **more)

    card, later, still, glimpse = [row(k, f, adrift=True) for k, f in enumerate((31, 54, 47))], row(12, 85, adrift=True), row(3, 60), row(5, 40)
    card[0].words = [("some", 31), ("words", 52)]
    small = np.zeros((100, 480, 640), np.uint8)
    for k in range(13):
        small[:, 102 + 30 * k : 118 + 30 * k, 104:296:5] = 200  # every line stands in every frame
    job = SimpleNamespace(scan=SimpleNamespace(small=small, step=np.zeros((100, 4))), media=SimpleNamespace(width=640))
    text._one_card(job, [*card, later, still, glimpse], {id(still): True}, [0, 30, 95, 200], 45)
    assert [t.first for t in (*card, later, still, glimpse)] == [31, 31, 31, 85, 60, 31]
    assert card[0].words == [("some", 31), ("words", 31)] and glimpse.adrift and not still.adrift
    small[:45, 160:180] = 0  # but one
    card = [row(k, f, adrift=True) for k, f in enumerate((31, 54, 47))]
    text._one_card(job, card, {}, [0, 30, 95, 200], 45)
    assert [t.first for t in card] == [31, 31, 45]


def test_what_nobody_could_read_is_no_caption():
    def said(words, ms, **more):
        return Event("text", "text", 1000, 1000 + ms, 1, 8, "text", {"text": words} | more)

    assert text._no_caption(said("Priya Moorjani, computational", 170)) and text._no_caption(said("hello there", 1500, adrift=True))
    assert not text._no_caption(said("extraordinary", 250)) and not text._no_caption(said("hello there", 600))


def test_a_line_that_is_sung_fills_and_has_no_newest_word():
    def sung(*greys):
        lines = []
        for k, done in enumerate(greys):
            one = line("la la la la", (100, 50, 400, 80), 10 * k, 0.99 - k / 100)
            one.tints = [(250, 250, 250)] * done + [(140, 140, 140)] * (4 - done)
            lines.append(one)
        return Track(lines)

    assert text._fills(sung(1, 3, 4)) == ((140, 140, 140), (250, 250, 250)) and text._highlight(sung(1, 3, 4)) is None
    assert text._fills(sung(1, 4, 4)) and not text._fills(sung(1, 1, 1)) and not text._fills(sung(0, 4, 4))  # the last one fades in
    newest = sung(4, 4, 4)
    for k, one in enumerate(newest.lines):  # a word at a time has its own colour
        one.tints = [(250, 250, 250)] * 4
        one.tints[k] = (250, 200, 0)
    assert text._fills(newest) is None


def test_a_page_that_is_scrolled_by_hand_is_no_running_line():
    def strip(places):
        words = "one two three four five six seven eight nine ten"
        lines = [(line(words[3 * k : 3 * k + 24], (100, 600, 400, 620), 15 * k), float(m), None) for k, m in enumerate(places)]
        job = SimpleNamespace(media=SimpleNamespace(times=np.arange(200) * 33.3, width=1000), of=lambda *kinds: [Event("picture", "cut", 33.3 * 110, 33.3 * 110)])
        return text._rolled(job, lines)

    assert strip([0, -60, -60, -62, -58, -60]) and not strip([0, -2, -300, -4, -3, -250])
    assert strip([0, -60, -60, -62, -58, -60])[0].last <= 110


def test_what_credit_lines_have_in_common_is_no_text_of_its_own():
    def credit(words, first, last, x1=400):
        return Track([line(words, (100, 50, x1, 70), first)], first=first, last=last)

    lines = [credit("Visual Content by Ranjan", 0, 100), credit("Visual Content by Muhammad", 105, 200), credit("Visual Content by Joel", 206, 300)]
    assert text._told_by_longer(credit("Visual", 3, 40, 160), 3, 300, lines)
    assert not text._told_by_longer(credit("Visual", 3, 40, 160), 3, 900, lines) and not text._told_by_longer(lines[0], 0, 100, lines)


def test_a_clock_a_minute_later_is_another_text():
    screen = Screen("CLOCK", lambda ink, i: ink)  # the letters hardly change
    (home,) = screen.track.lines
    early, late = Track([text.replace(home, text="18:42", frame=10)], first=0, last=30), Track([text.replace(home, text="18:43", frame=40)], first=30, last=60)
    assert [(t.full.text, t.first, t.last) for t in text.lay(screen, [early, late])] == [("18:42", 0, 30), ("18:43", 30, 60)]
    late.counts = {"from": "18:43", "to": "18:50"}
    assert not text._next_number(early, late)


def test_a_quick_wipe_over_several_words_is_no_word_by_word():
    def drawn(come):
        screen = Screen("MAP OLD FERN", lambda ink, i: np.where(np.arange(480) < come(i), ink, 0))
        (home,) = screen.track.lines
        screen.track.lines = [text.replace(home, frame=30)]
        text.follow(screen, [screen.track])
        return screen.track.enter

    assert {drawn(lambda i, pace=pace: 90 + pace * max(0, i - 5)) for pace in (50, 62, 78)} == {"wipe"}


class Page:
    """A screen of 480 x 270 pixels: five lines on a page that scrolls from frame 20 to 40, under a head that stands."""

    keys, frame_ms, width, height, alone = np.zeros(1), 1000 / 30, 480, 270, False

    def __init__(self, far: int, head: int):
        page = np.full((900, 480), 235, np.uint8)
        for k in range(9):
            cv2.putText(page, f"ROW {'ABCDEFGHI'[k]} {k * 37 + 11}", (40, 60 + 60 * k), cv2.FONT_HERSHEY_DUPLEX, 0.8, 30, 2, cv2.LINE_AA)
        self.top = np.interp(np.arange(60), (20, 40), (0, far)).round().astype(int)
        self.small = np.stack([page[t : t + 270] for t in self.top])
        self.small[:, :head, :] = 90
        cv2.putText(bar := np.full((head, 480), 90, np.uint8), "LEDGER", (40, head - 8), cv2.FONT_HERSHEY_DUPLEX, 0.8, 250, 2, cv2.LINE_AA) if head else None
        if head:
            self.small[:, :head] = bar
        self.times, self.media, self.scan = np.arange(60) * self.frame_ms, self, self
        moved = np.append(0, np.diff(self.top))
        self.change, self.diff = np.where(moved, 80.0, 0), np.where(moved, 9.0, 0)
        self.step = np.zeros((60, 4))
        if not head:
            self.step[:, 1] = -moved
        self.tracks = []

    def row(self, k: int, *frames: int, before: int = 0, after: int = 60) -> Track:
        lines = [line(f"ROW {'ABCDEFGHI'[k]} {k * 37 + 11}", (40, 40 + 60 * k - self.top[i], 190, 64 + 60 * k - self.top[i]), i) for i in frames]
        for x in lines:
            x.found = x.box
        return Track(lines, before=before, after=after, first=frames[0], last=after)

    def of(self, *kinds):
        return []


def test_a_page_that_scrolls_takes_texts_out_and_brings_others_in():
    for head in (0, 30):  # the whole picture moves, or what is below a head that stands
        screen = Page(180, head)
        gone, stays, comes = screen.row(1, 2, 19, after=45), screen.row(3, 2, 19, 45), screen.row(6, 45, before=19)
        tracks = [gone, stays, comes, screen.row(2, 2, 19, after=45), screen.row(4, 45), screen.row(5, 45, before=19)]
        seen = {m: [x for t in tracks for x in t.lines if x.frame == m] for m in (2, 19, 45)}
        text.scroll(screen, tracks, text.page_steps(screen, seen, [2, 19, 45]))
        assert (stays.enter, stays.exit, [round(y) for _, _, y in (stays.path[0], stays.path[-1])]) == ("cut", "cut", [0, -180])
        assert gone.exit == "scroll" and abs(gone.last - (20 + (112 - head) / 9)) <= 1  # its middle stood 112 px below the top
        assert comes.enter == "scroll" and abs(comes.first - (20 + (412 - 270) / 9)) <= 1
        half = np.diff(screen.top, prepend=0)[20:46, None] * (0, -0.5)
        assert text._along(screen, seen[19], seen[45], 2 * half) > 2 and text._along(screen, seen[19], seen[45], half) == 0
        assert text._along(screen, [], seen[45], 2 * half) == 0  # they only come: a panel that slides in


def test_a_scroll_in_a_shot_that_is_read_once_is_followed_to_both_cuts():
    screen = Page(200, 0)
    screen.of = lambda *kinds: [Event("picture", "cut", screen.times[i], screen.times[i], 1, 1, "shots", {}) for i in (22, 38)] if "cut" in kinds else []
    rows = [screen.row(k, 30, before=10, after=50) for k in (2, 3, 4)]
    steps = text.page_steps(screen, {10: [], 30: [t.lines[0] for t in rows], 50: []}, [10, 30, 50])
    assert steps[23:38, 1].tolist() == [-10.0] * 15 and not steps[:22].any() and not steps[38:].any()
    text.scroll(screen, rows, steps)
    assert all(t.path for t in rows)


def test_a_text_laid_over_a_page_that_moves_does_not_scroll():
    screen = Page(200, 0)
    for i in range(42, 60):  # it comes when the page has just come to rest
        cv2.putText(screen.small[i], "OVERLAY", (40, 200), cv2.FONT_HERSHEY_DUPLEX, 0.8, 0, 3, cv2.LINE_AA)
    laid = Track([line("OVERLAY", (40, 180, 190, 204), 45)], before=29, after=60, first=42, last=60)
    laid.lines[0].found = laid.lines[0].box
    bar = [line("OVERLAY", (250, 180, 390, 204), i) for i in (2, 19, 45)]
    more = [text.replace(bar[0], frame=i, box=bar[0].box + (0, d, 0, d)) for i, d in ((38, 20), (45, 0))]  # read beside it as if it moved
    for x in bar + more:
        x.found = x.box
    stands, twice = Track(bar, after=60, first=0, last=60), Track(more, before=30, after=60, first=38, last=60)
    text.scroll(screen, [laid, twice, stands, screen.row(3, 2, 19, 45)], screen.step[:, :2])
    assert (laid.enter, laid.exit, laid.first, laid.last, laid.path) == ("cut", "cut", 42, 60, None)
    assert stands.path is None and twice.path is None


def test_lines_are_carried_with_the_page_between_two_looks():
    screen = Page(200, 0)
    bgr = [cv2.cvtColor(screen.small[i], cv2.COLOR_GRAY2BGR) for i in (19, 26)]
    lines = [line(f"row {k}", (40, 40 + 60 * k, 190, 64 + 60 * k), 19) for k in (0, 1, 2, 3)]
    for x in lines:
        x.found = x.box.astype(float)
        x.ink = text._inked(bgr[0][int(x.box[1]) : int(x.box[3]), 40:190])
    kept, outside, lost = text._carried(lines, [], screen.step[20:27], bgr[1])
    assert [(x.text, round(float(x.box[1]))) for x in kept] == [("row 1", 40), ("row 2", 100), ("row 3", 160)] and [x.text for x in outside] == ["row 0"] and not lost
    back, outside, _ = text._carried(kept, outside, np.array([[0, 30, 0, 0]]), cv2.cvtColor(screen.small[23], cv2.COLOR_GRAY2BGR))
    assert sorted((x.text, round(float(x.box[1]))) for x in back) == [("row 0", 10), ("row 1", 70), ("row 2", 130), ("row 3", 190)] and not outside
    still = cv2.cvtColor(screen.small[19], cv2.COLOR_GRAY2BGR)
    assert text._carried(lines, [], np.array([[0, -60, 0, 0]]), still) is None  # the camera went on and they did not
    kept, outside, _ = text._carried(lines[:2], [], screen.step[20:27], bgr[1])
    assert [x.text for x in kept] == ["row 1"] and [x.text for x in outside] == ["row 0"]  # few lines, but none that stays


def test_dropped_space_is_put_back():
    one = line("ABCD", (0, 0, 200, 60))
    one.mask = np.ones((60, 200), np.uint8)
    for a, b in ((48, 50), (100, 130), (152, 154)):
        one.mask[:, a:b] = 0
    one.at = [24, 75, 141, 177]
    assert _spaced(one).text == "AB CD"


@pytest.mark.parametrize("wide", [900, 901, 902, 903])
def test_large_letters_are_boxed_tightly_whatever_their_width(wide):
    crop = np.full((230, wide, 3), 40, np.uint8)
    cv2.putText(crop, "EXIT", (90, 180), cv2.FONT_HERSHEY_DUPLEX, 6, (250, 250, 250), 18, cv2.LINE_AA)
    rows, cols = np.nonzero(crop[..., 0] > 150)
    seen = text._measured(line("EXIT", (500, 300, 500 + wide, 530)), crop)
    true = (500 + cols.min(), 300 + rows.min(), 501 + cols.max(), 301 + rows.max())
    assert seen.mask is not None and np.abs(seen.box - true).max() <= 6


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


def test_a_4k_video_is_read_in_a_copy_and_told_in_its_own_pixels(captions, tmp_path):
    class Large:  # the same frames, four times as wide
        def __init__(self, media):
            self.media, self.width, self.height, self.asked = media, media.width * 4, media.height * 4, []

        def __getattr__(self, name):
            return getattr(self.media, name)

        def frames(self, start=0, end=float("inf"), width=None, fmt="rgb24", pick=None):
            self.asked.append(width)
            for f in self.media.frames(start, end, None, fmt, pick):
                yield Frame(f.index, f.ms, cv2.resize(f.image, (width or self.width, round((width or self.width) * self.height / self.width))))

    text.run(captions)
    small = [(e.data["text"], e.start, e.end, e.data["box"], e.data["height"]) for e in captions.events]
    large = Job(captions.media.path, tmp_path)
    large.scan.step[:, :2] *= 4
    large.media = large.scan.media = Large(large.media)
    text.run(large)
    assert max(w or 0 for w in large.media.asked) == text.LINES and None not in large.media.asked
    assert text.smaller(large, 2).scan.step == pytest.approx(large.scan.step / (2, 2, 1, 1)) and text.smaller(large, 2).scan.media.width == large.media.width / 2
    for (words, start, end, box, height), e in zip(small, large.events, strict=True):
        assert (e.data["text"], e.start, e.end) == (words, start, end)
        assert np.abs(np.multiply(box, 4) - e.data["box"]).max() < 14 and e.data["height"] == pytest.approx(4 * height, abs=6)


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
    frame_ms, width, height, alone = 1000 / 30, 480, 270, False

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
        self.step, self.diff = np.zeros((60, 4)), np.zeros(60)
        one = line(words, (x, y, x + w, y + h), 20, height=h)
        one.found = one.box
        one.mask = (ink[y : y + h, x : x + w] > 100).astype(np.uint8)
        self.track = Track([one], before=0, after=59)

    def of(self, *kinds):
        return []

    def window(self, start, end):
        within = np.flatnonzero((self.times > start - 1) & (self.times < end))
        return within, None, self.small[within] if self.small.ndim == 3 else self.small[within, ..., 0], 1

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


def test_a_line_that_turns_round_on_its_way_is_followed_past_the_turn():
    def place(i):  # it shoots past its place, stands there for a moment and comes back
        return 100 * (1 - (i - 8) / 5) - 30 if i < 13 else -30 if i < 17 else -30 + 7.5 * (i - 17) if i < 21 else 0

    screen = Screen("FOLLOW", lambda ink, i: cv2.warpAffine(ink, np.float32([[1, 0, 0], [0, 1, place(i)]]), (480, 270)) if i >= 8 else 0 * ink, light=(118, 122))
    screen.track.lines = [text.replace(screen.track.lines[0], frame=30)]
    text.follow(screen, [screen.track])
    assert screen.track.enter == "slide" and 8 <= screen.track.first <= 9


def test_an_arrival_is_compared_with_the_frame_in_which_the_line_came_to_rest():
    def slam(ink, i):
        k = 1 + 1.4 * max(0, (17 - i) / 7)
        return cv2.warpAffine(ink, np.float32([[k, 0, 192 * (1 - k)], [0, k, 137 * (1 - k)]]), (480, 270)) if i >= 10 else 0 * ink

    screen = Screen("NO LIMITS", slam)
    letters, stripes = screen.small[59] > 200, np.indices((270, 480)).sum(0) // 6 % 2 * 215
    screen.small[24:] = np.where(letters, 250, stripes)  # the scene behind it changes
    screen.track.lines = [text.replace(screen.track.lines[0], frame=k) for k in (20, 40)]
    text.follow(screen, [screen.track])
    assert screen.track.enter == "pop" and 10 <= screen.track.first <= 12


def test_a_slow_fade_out_is_followed_past_the_look_that_no_longer_reads_it():
    screen = Screen("YOUR WEEK", lambda ink, i: ink * float(np.clip((46 - i) / 24, 0, 1)))
    (home,) = screen.track.lines
    screen.track.lines, screen.track.after = [home, text.replace(home, frame=34)], 36  # taken for unchanged half way down
    text.follow(screen, [screen.track])
    text.settle(screen, [screen.track])
    assert screen.track.exit == "fade" and 44 <= screen.track.last <= 46


def test_a_fade_is_measured_from_full_strength_and_ends_where_the_picture_is_bare():
    screen = Screen("YOUR WEEK", lambda ink, i: ink * float(np.clip((44 - i) / 16, 0, 1)), light=(0, 250))  # the scene is as strong as the letters
    (home,) = screen.track.lines
    screen.track.lines, screen.track.after = [text.replace(home, frame=k) for k in (20, 40, 47)], 50  # carried on past its end
    text.follow(screen, [screen.track])
    text.settle(screen, [screen.track])
    assert screen.track.exit == "fade" and 43 <= screen.track.last <= 44
    scrap = Track([text.replace(home, text="YOUR WEEK.", conf=0.6, frame=40)], first=38, last=59)
    assert text._whole([screen.track, scrap], 30, 0)[0].last <= 44


@pytest.mark.parametrize(("way", "draw"), [("fade", lambda ink, p: ink * p), ("slide", lambda ink, p: slid(ink, 1 - p)), ("wipe", lambda ink, p: ink * (np.arange(480) < 100 + 190 * p))])
def test_how_long_a_text_takes_to_come_and_to_go(way, draw):
    screen = Screen("GOODBYE", lambda ink, i: draw(ink, float(np.clip(min((i - 4) / 10, (52 - i) / 16), 0, 1))))
    screen.times, screen.duration_ms = screen.times, 2000
    text.follow(screen, [screen.track])
    text.settle(screen, [screen.track])
    (told,) = text.group(screen, [screen.track])
    assert (told.data["enter"], told.data["exit"]) == (way, way)
    assert told.data["enter_ms"] == pytest.approx(333, abs=70) and told.data["exit_ms"] == pytest.approx(533, abs=100)


def test_how_a_text_came_is_not_judged_from_a_frame_in_which_it_fades_already():
    screen = Screen("YOUR WEEK", lambda ink, i: ink * (np.arange(480) < 100 + 22 * np.clip(i - 4, 0, 11)) * float(np.clip((50 - i) / 20, 0, 1)))
    (home,) = screen.track.lines
    screen.track.lines, screen.track.after = [text.replace(home, frame=k) for k in (20, 43)], 48
    text.follow(screen, [screen.track])
    text.settle(screen, [screen.track])
    assert (screen.track.enter, screen.track.exit) == ("wipe", "fade") and screen.track.first <= 6


def test_a_line_of_even_letters_that_is_typed_does_not_slide():
    def typed(ink, i):  # a letter every other frame, all of them alike and 20 px apart
        return np.where(np.arange(480) < 100 + 20 * max(0, (i - 2) // 2), ink, 0)

    screen = Screen("NNNNNNNN", lambda ink, i: typed(np.roll(sum(np.roll(ink * (np.arange(480) < 120), 20 * k, 1).astype(int) for k in range(8)).clip(0, 255).astype(np.uint8), 0), i))
    screen.track.lines = [text.replace(screen.track.lines[0], box=np.array([100.0, 123.0, 262.0, 151.0]), found=np.array([100.0, 123.0, 262.0, 151.0]), mask=None, frame=40)]
    text.follow(screen, [screen.track])
    assert screen.track.enter == "type"


def test_a_line_that_is_no_longer_read_but_stays_is_followed_to_its_end():
    screen = Screen("CLIENT", lambda ink, i: ink * (i < 130))
    screen.small = np.concatenate([screen.small[:20], np.repeat(screen.small[20:21], 110, 0), np.repeat(screen.small[59:] * 0 + 90, 20, 0)])
    screen.times, screen.change, screen.step = np.arange(150) * screen.frame_ms, np.append(0, np.abs(np.diff(screen.small.astype(float), axis=0)).max((1, 2))), np.zeros((150, 4))
    screen.track.after = 30
    text.follow(screen, [screen.track])
    assert screen.track.last == 130


def test_one_jump_is_no_fade():
    power = dict(zip(range(10, 18), (0.0, 0.05, 0.12, 0.28, 0.3, 0.4, 0.53, 1.0)))
    assert text._faded(Track([], first=11, power=power)) is None
    assert text._faded(Track([], first=11, power={10 + k: k / 7 for k in range(8)})) == 11


def test_a_letter_cut_off_in_most_readings_is_not_lost():
    readings = [line(words, (100, 100, 400, 150), k, 0.999) for k, words in enumerate(("unny day", "sunny day", "sunny day", "unny day", "unny day"))]
    assert Track(readings).full.text == "sunny day"
    readings = [line(words, (100, 100, 400, 150), k, conf) for k, (words, conf) in enumerate((("o stem lab", 0.9), ("stem lab", 0.97), ("stem lab", 0.97)))]
    assert Track(readings).full.text == "stem lab"  # what came on top was a doubtful mark


def test_a_title_that_grows_threefold_in_two_frames_is_seen_from_its_first():
    def grown(ink, i):
        k = {10: 0.3, 11: 0.72}.get(i, 1)
        small, out = cv2.resize(ink, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), 0 * ink
        x, y = round(220 * (1 - k)), round(137 * (1 - k))
        out[y : y + small.shape[0], x : x + small.shape[1]] = small
        return out if i >= 10 else 0 * ink

    screen = Screen("NINTH BELL", grown, light=(0, 6))
    text.follow(screen, [screen.track])
    assert (screen.track.enter, screen.track.first) == ("pop", 10)


def test_a_line_that_slides_out_from_behind_an_edge_begins_with_its_first_letters():
    def drawn(ink, i):  # it moves right, and what is left of the edge is hidden
        out = cv2.warpAffine(ink, np.float32([[1, 0, -20 * max(0, 19 - i)], [0, 1, 0]]), (480, 270))
        out[:, :100] = 0
        return out

    screen = Screen("STRIKE NOW", drawn)
    text.follow(screen, [screen.track])
    width = np.ptp(screen.track.lines[0].box[[0, 2]])
    assert screen.track.enter == "slide" and screen.track.first <= 19 - (width - 60) / 20


def test_the_place_of_a_text_is_where_it_rests():
    early, late = line("Follow", (100, 696, 900, 776), 831), line("Follow", (100, 802, 900, 882), 845)
    track = Track([early, text.replace(early, frame=839), late, text.replace(late, frame=899)], best=early)
    assert text._resting(track).box[1] == 802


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


def test_sizes_are_not_tried_again_and_again_while_nothing_gets_worse(monkeypatch):
    tried = []
    monkeypatch.setattr(text.Follower, "size", lambda self, image, shift, low, high: tried.append(1) or (0.9, 1.0, 1.0))
    screen = Screen("CLIENT", lambda ink, i: ink)
    for i in range(18):  # other light on it than later
        screen.small[i, :, ::2] = np.clip(screen.small[i, :, ::2].astype(int) - 60, 0, 255)
    one = text.Follower(screen.track, screen.track.lines[0], dict(enumerate(screen.small[:21])), 1, [], np.cumsum(screen.change))
    assert 0.5 < one.find(screen.small[10], one.box, np.zeros(2), 2)[0] < 0.97
    one.moving(20)
    assert len(tried) < 4


def test_no_size_is_tried_for_small_print(monkeypatch):
    tried, real = [], text.Follower.size
    monkeypatch.setattr(text.Follower, "size", lambda self, *a: tried.append(1) or real(self, *a))
    screen = Screen("GOODBYE", lambda ink, i: ink * (i >= 14))
    screen.small[:14] = np.random.default_rng(3).integers(0, 255, (270, 480), np.uint8)
    screen.track.lines[0].height = 4
    text.follow(screen, [screen.track])
    assert screen.track.first == 14 and not tried


def test_no_size_is_tried_in_the_shot_before(monkeypatch):
    tried, real = [], text.Follower.size
    monkeypatch.setattr(text.Follower, "size", lambda self, *a: tried.append(1) or real(self, *a))
    screen = Screen("GOODBYE", lambda ink, i: ink * (i >= 14))
    screen.small[:14] = np.random.default_rng(3).integers(0, 255, (270, 480), np.uint8)
    screen.of = lambda *kinds: [Event("picture", "cut", screen.times[14], screen.times[14])]
    text.follow(screen, [screen.track])
    assert (screen.track.first, screen.track.enter) == (14, "cut") and not tried


def test_filmed_print_has_no_style_of_its_own(monkeypatch):
    asked = []
    monkeypatch.setattr(text.Follower, "enter", lambda self, close: asked.append(1) or True)
    screen = Screen("EXIT", lambda ink, i: ink * (14 <= i < 40))
    screen.track.lines[0].tilt = 12.0
    text.follow(screen, [screen.track])
    assert screen.track.filmed and not asked and (screen.track.first, screen.track.last) == (14, 40)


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


def drawn(says: list[tuple[str, int]], height=12) -> tuple[Screen, list[Track]]:
    """A screen on which one text follows the other, each from its frame on, and the tracks of them."""
    screen, tracks = Screen("", lambda ink, i: ink), []
    screen.times = np.arange(600) * screen.frame_ms
    screen.small = np.zeros((600, 270, 480), np.uint8)
    for (words, begin), (_, end) in zip(says, [*says[1:], ("", 600)]):
        cv2.putText(screen.small[begin], words, (100, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 250, 1, cv2.LINE_AA)
        screen.small[begin:end] = screen.small[begin]
        one = line(words, (100, 136, 100 + 11 * len(words), 152), begin + 2, height=height)
        one.ink = np.random.default_rng(begin).integers(0, 255, (32, 64), np.uint8)
        tracks.append(Track([one, text.replace(one, frame=end - 2)], before=begin - 1, after=min(end + 2, 599)))
    return screen, tracks


BLIND = type("Blind", (), {"read": lambda self, crops, model: [("", 0.0, None)] * len(crops), "find": lambda self, bgr, ratio: []})()


def test_the_cut_beginning_of_the_next_copy_belongs_to_the_ticker():
    news = "Ferry strike enters day 12 +++ Council sells the old velodrome +++ "
    screen = Screen("", lambda ink, i: ink)
    screen.times = np.arange(600) * screen.frame_ms
    parts = [window(news, 480 - 4 * i, i) for i in range(30, 240, 30)]
    y0, y1 = parts[0].lines[0].box[[1, 3]]
    high = parts[0].lines[0].height
    cut = Track([line(said, (x, y0, 480, y1), 200 + 3 * k, height=high) for k, (said, x) in enumerate((("F", 468), ("Fe", 460), ("Fel", 451)))], before=190, after=220)  # "Fer", its r half outside
    clock = Track([line("18:42", (400, 20, 460, 40), 0)], before=0, after=600)
    beside = Track([line("LIVE", (300, y0, 340, y1), k, height=high) for k in (200, 203, 206)], before=190, after=220)
    rows = text.roll(screen, [*parts, cut, clock, beside])
    assert len(rows) == 3 and clock in rows and beside in rows


def test_a_latin_word_has_no_letters_of_other_scripts_that_look_like_its_own():
    assert text._one_script("HΛRBOUR M∧RKET") == "HARBOUR MARKET"
    assert text._one_script("Ηarbour Сafe ＨＡＲＢ２") == "Harbour Cafe HARB2"  # a Greek Eta, a Cyrillic Es, full-width letters
    assert text._one_script("ΑΘΗΝΑ Λ Москва µ 5Ω 東京ＴＯＷＥＲ") == "ΑΘΗΝΑ Λ Москва µ 5Ω 東京TOWER"  # words of their own scripts stay
    line_ = ["ab∧c", "x ∧ y"]
    assert [len(text._one_script(t)) for t in line_] == [4, 5]  # letter for letter: each keeps its place


def test_a_title_whose_lower_line_comes_first_is_one_text():
    def told(*lines):
        tracks = []
        for words, box, first, last in lines:
            one = line(words, box, first + 2, height=box[3] - box[1])
            tracks.append(Track([one], before=first, after=last, words=[(w, first) for w in words.split()], first=first, last=last))
        screen = Screen("", lambda ink, i: ink)
        screen.duration_ms = 2000
        return [e.data["text"] for e in text.group(screen, tracks)]

    upper, lower = ("SAILORS WITH", (140, 100, 340, 124), 8, 50), ("OVER $4T ROPE", (160, 130, 320, 160), 5, 51)
    assert told(upper, lower) == ["SAILORS WITH OVER $4T ROPE"]
    right = ("THE HARBOUR TURNS", (150, 100, 400, 124), 5, 50), ("WHAT WE KNOW", (240, 134, 401, 158), 5, 50)
    assert told(*right) == ["THE HARBOUR TURNS WHAT WE KNOW"]
    assert len(told(("SAILORS WITH", (140, 100, 340, 124), 45, 58), ("OVER THE ROPE", (160, 130, 320, 154), 5, 58))) == 2  # over a second later
    assert len(told(("ANNA BERG", (140, 100, 340, 130), 5, 50), ("Harbour master", (140, 136, 300, 156), 5, 50))) == 2  # a name and what she is


def test_a_brand_on_things_in_the_scene_is_told_once_a_shot():
    def brand(role, start, end, x, height=11, words="HARBOUR"):
        return Event("text", "text", start, end, 0.99, 8, "text", {"text": words, "role": role, "height": height, "box": [x, 500, 40, height]})

    pads = [brand("scene", 0, 4500, 397), brand("ui", 0, 6700, 426), brand("ui", 0, 8700, 460), brand("ui", 2200, 5900, 300)]
    (one,) = text.one_sign(pads, [9000.0])
    assert (one.start, one.end, one.data["role"]) == (0, 8700, "scene")
    for role, height in (("title", 60), ("label", 20)):  # what is laid over the film, such as a name plate, stays a text of its own
        assert len(text.one_sign([brand("scene", 0, 4500, 397), brand(role, 1000, 4000, 300, height)], [9000.0])) == 2
    assert len(text.one_sign([brand("scene", 0, 4500, 397), brand("ui", 9100, 9900, 426)], [9000.0])) == 2  # in the next shot


def test_readings_of_one_value_are_no_counter():
    screen, tracks = drawn([("0", 0), ("00", 90), ("000", 180)])
    screen.frames = lambda pick: iter(())
    assert not any(t.counts for t in text.count(screen, BLIND, tracks))


def typed(*states):
    """Readings of one line, a letter 11 px wide, the text and the certainty of each."""
    lines = [line(words, (40, 100, 40 + 11 * len(words), 120), 10 * k, conf, height=14) for k, (words, conf) in enumerate(states)]
    for x in lines:
        x.found, x.crop = x.box, np.full((20, 11 * len(x.text), 3), len(x.text), np.uint8)
    return Track(lines)


def test_of_a_line_that_is_typed_the_last_state_is_told():
    grown = typed(("// two", 0.95), ("//twop", 0.95), ("// two places before", 0.99), ("// two places before it is s", 0.992), ("// two places before it is show", 0.97), ("// two places before it is shown", 0.974))
    assert grown.full.text == "// two places before it is shown"
    blinks = typed(("oak ta", 0.97), ("oak table", 0.95), ("oak tablel", 0.96), ("oak table", 0.97), ("oak tablel", 0.96))
    assert blinks.full.text == "oak table"  # the cursor comes and goes
    first = typed(("near the harb", 0.97), ("near the harbol", 0.97), ("near the harbourl", 0.98), ("near the harbour", 0.97), ("near the harbourl", 0.99), ("near the harbour", 0.97))
    assert first.full.text == "near the harbour"  # it was seen with the cursor first
    for states in (("",), ("", "a", "ab", "abc", "abcd"), ("a", "ab", "abc", "abcd", ""), ("l", "", "l")):  # nothing read in between breaks nothing
        assert isinstance(typed(*((s, 0.9) for s in states)).full.text, str)
    paused = typed(("// two", 0.99), ("// two pla", 0.99), ("// two pla", 0.99), ("// two places", 0.96))
    assert paused.full.text == "// two places"
    hall = typed(("The", 0.99), ("The Ha", 0.99), ("The Hal", 0.99), ("The Hall", 0.96))
    assert hall.full.text == "The Hall"
    misread = typed(("HARBOUR NEWS", 0.99), ("HARBOUR NEWS", 0.99), ("HARBOUR NEWSI", 0.7))
    assert misread.full.text == "HARBOUR NEWS"


def test_what_is_left_of_a_ticker_belongs_to_it():
    """What runs through the picture stands nowhere, so its letters have no places."""
    news = "Ferry strike enters day 12 +++ Council sells the old velodrome"
    ticker = Track([text.replace(line(news, (0, 300, 480, 330), 10), at=[])], first=0, last=50, rolls={"to": "left"})
    left = Track([line("velodrome", (20, 301, 160, 331), 50)], first=46, last=58)
    elsewhere = Track([line("velodrome", (20, 100, 160, 130), 50)], first=46, last=58)
    assert [t.last for t in text._whole([ticker, left], 30, 10)] == [58]
    assert len(text._whole([ticker, elsewhere], 30, 10)) == 2
    runs = Track([text.replace(line("velodrome", (20, 301, 160, 331), 50), at=[])], first=46, last=58, rolls={"to": "left"})
    stands = Track([line(news, (0, 300, 480, 330), 10)], first=0, last=50)
    assert len(text._whole([stands, runs], 30, 10)) == 2


def test_a_number_that_steps_in_small_print_is_one_text_with_all_its_values():
    screen, tracks = drawn([("HP 100", 0), ("HP 83", 78), ("HP 46", 156), ("HP 58", 294)])
    screen.frames = lambda pick: iter(())
    (one,) = text.count(screen, BLIND, tracks)
    assert text._told(one) == "HP 100 → 83 → 46 → 58" and "per_second" not in one.counts
    assert [(v, round(a * 0.03)) for v, a, _ in one.counts["stays"]] == [("100", 2), ("83", 78), ("46", 156), ("58", 294)]
    screen, tracks = drawn([("notes 27", 0), ("notes 2", 90), ("notes 27", 180)])  # a letter that is read or not
    screen.frames = lambda pick: iter(())
    assert not any(t.counts for t in text.count(screen, BLIND, tracks))
    screen, tracks = drawn([("Step 1", 0), ("Step 2", 90), ("Step 3", 180)], height=40)
    screen.frames = lambda pick: iter(())
    assert len(text.count(screen, BLIND, tracks)) == 3


def test_where_a_running_number_stands_still_is_told():
    screen, tracks = drawn([(f"Label {v}%", 10 + 4 * k + 60 * (v > 91)) for k, v in enumerate(range(70, 101, 3))])
    screen.frames = lambda pick: iter(())
    (one,) = text.count(screen, BLIND, tracks)
    assert text._told(one) == "Label 70 → 91 → 100%" and one.counts["per_second"] == pytest.approx(22.5, rel=0.1)
    ((value, begin, end),) = one.counts["stays"]
    assert (value, round(begin * 0.03), round(end * 0.03)) == ("91", 38, 102)


def test_a_number_read_without_its_words_gets_them_back():
    before = [line("HP 100", (72, 649, 169, 672)), line("SCORE 00400", (532, 39, 749, 62))]
    now = [line("HP", (72, 649, 109, 672)), line("83", (133, 649, 169, 672)), line("7", (900, 300, 912, 323)), before[1]]
    assert sorted(x.text for x in text._labelled(now, before)) == ["7", "HP 83", "SCORE 00400"]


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
        (["0", "00", "0000", "000"], 15, None),  # one number, whatever its length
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


@pytest.mark.parametrize("seconds", [2, 5])
def test_slides_that_change_every_few_seconds_are_read_to_the_end(tmp_path, monkeypatch, seconds):
    if not all(text.models.kept(repo, "inference.onnx", revision).is_file() for repo, revision in (text.READ, text.DETECT, text.DRAFT)):
        pytest.skip("model files are not on this machine")
    with av.open(str(tmp_path / "a.mp4"), "w") as box:
        stream = box.add_stream("libx264", rate=25, width=640, height=360, pix_fmt="yuv420p")
        for i in range(6):
            slide = np.full((360, 640, 3), 40, np.uint8)
            cv2.putText(slide, "First topic" if i < 4 else "Next", (60, 190), cv2.FONT_HERSHEY_DUPLEX, 2.2, (240, 240, 240), 4, cv2.LINE_AA)
            frame = av.VideoFrame.from_ndarray(slide, "rgb24")
            frame.pts = i * 25 * seconds
            box.mux(stream.encode(frame))
        box.mux(stream.encode(None))
    rounds, start = [], text.Follower.__init__

    def counted(self, *given):
        rounds.append(1)
        assert len(rounds) < 60, "the same frames are followed again and again"
        start(self, *given)

    monkeypatch.setattr(text.Follower, "__init__", counted)
    job = Job(tmp_path / "a.mp4", tmp_path)
    text.run(job)
    assert [(e.data["text"], round(e.start / 1000), round(e.end / 1000)) for e in job.of("text")][0] == ("First topic", 0, 4 * seconds)


class Net:
    """Stands in for a model: a fixed answer, and how often it was asked."""

    def __init__(self, answer):
        self.answer, self.asked = np.float32(answer), 0

    def get_inputs(self):
        return [SimpleNamespace(name="x")]

    def run(self, _, given):
        self.asked += 1
        return [self.answer]


def test_what_was_read_before_a_run_was_cut_off_is_not_read_again(tmp_path, monkeypatch):
    heat = np.zeros((1, 1, 64, 96))
    heat[0, 0, 20:40, 10:80] = 0.9
    chances = np.zeros((1, 20, 4))
    chances[0, :, 0], chances[0, 4, 2], chances[0, 11, 1] = 0.6, 0.97, 0.89
    finder, net = Net(heat), Net(chances)
    monkeypatch.setattr(text.Reader, "finder", finder)
    monkeypatch.setattr(text.Reader, "net", lambda self, *_: (net, ["", "a", "b", " "]))
    picture, file = np.random.default_rng(0).integers(0, 255, (64, 96, 3), np.uint8), tmp_path / ".work" / "read.jsonl"

    def ask():
        reader = text.Reader(Kept(file))
        corners, ((words, sure, at),) = reader.find(picture, 1), reader.read([picture[:48, :60]], ("repo", "1"))
        reader.kept.close()
        return corners, words, sure, at

    text.Reader(Kept(file))
    assert not file.parent.exists()  # models that are loaded but never asked hold nothing
    first = ask()
    with file.open("a") as f:
        f.write('["half a li')
    again = ask()
    assert finder.asked == net.asked == 1 and first[1] == again[1] == "ba" and first[2] == again[2]
    assert np.array_equal(first[0], again[0]) and first[0][0].dtype == again[0][0].dtype and np.array_equal(first[3], again[3])
    other = text.Reader(Kept(file))
    other.find(picture[::-1], 1), other.find(picture, 0.5), other.read([picture[:48, :60]], ("repo", "2"))
    other.kept.close()
    assert finder.asked == 3 and net.asked == 2


def test_readers_side_by_side_write_down_every_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(text.Reader, "finder", Net(np.zeros((1, 1, 32, 32))))
    file, one = tmp_path / ".work" / "read.jsonl", text.Reader(Kept(tmp_path / ".work" / "read.jsonl"))
    pictures = [np.full((32, 32, 3), k, np.uint8) for k in range(200)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda k: copy.copy(one).find(pictures[k], 1), range(200)))
    one.kept.close()
    assert len(Kept(file).known) == 200 and len(file.read_text("utf-8").split()) >= 400
    file.unlink()  # nothing holds it any more, whoever wrote


def test_a_centred_caption_that_grows_word_by_word_does_not_roll():
    said = [" ".join("We think that people should sing more".split()[:k]) for k in range(2, 8)]
    lines = [line(w, (240 - 6 * len(w), 240, 240 + 6 * len(w), 262), 11 * k, height=16) for k, w in enumerate(said)]
    parts = [Track([one], before=one.frame - 1, after=one.frame + 11) for one in lines]
    assert text.roll(Screen("", lambda ink, i: ink), parts) == parts


def test_captions_minutes_apart_are_no_running_line():
    screen = Screen("", lambda ink, i: ink)
    screen.times = np.arange(6000) * screen.frame_ms
    said = [("and then the boat left", 400), ("under the bridge", 300), ("so the harbour closed", 200)]
    parts = [Track([line(w, (x, 240, x + 12 * len(w), 262), 2000 * k, height=16)], before=2000 * k - 1, after=2000 * k + 40) for k, (w, x) in enumerate(said)]
    assert text.roll(screen, parts) == parts


def test_the_speed_of_a_running_line_is_in_pixels_of_the_video(monkeypatch):
    media = type("M", (), {"width": 3840, "height": 2160, "picture_ms": 1000})()
    told = Event("text", "text", 0, 900, 0.9, 8, "text", {"text": "a", "box": [0, 0, 10, 10], "height": 9, "scrolls": {"to": "left", "per_second": 120, "repeats": False}})
    monkeypatch.setattr(text, "smaller", lambda job, by: job)
    monkeypatch.setattr(text, "texts", lambda job, reader: [told])
    job = type("J", (), {"media": media, "events": [], "warnings": [], "once": lambda self, make: type("R", (), {"kept": None})()})()
    text.run(job)
    assert told.data["scrolls"]["per_second"] == 240 and told.data["height"] == 18


def test_one_chinese_sign_is_a_word_and_one_letter_is_a_bit():
    def sign(words, conf, role="scene"):
        return Event("text", "text", 100, 2000, conf, 8, "text", {"text": words, "role": role, "height": 40, "box": [0, 0, 9, 9]})

    kept = lambda *signs: [e.data["text"] for e in text.one_sign(list(signs), [])]
    assert kept(sign("\u85ac", 0.99), sign("N", 0.99), sign("\u51fa", 0.9), sign("\u53e3", 0.99)) == ["\u85ac"]


def test_a_text_says_when_all_of_it_can_be_seen_best():
    screen = Screen("", lambda ink, i: ink)
    screen.duration_ms = 2000

    def track(words, y, first, read, **more):
        return Track([line(words, (100, y, 300, y + 30), read, height=30)], before=first, after=50, words=[(w, first) for w in words.split()], first=first, last=50, **more)

    def best(*tracks):
        (event,) = text.group(screen, list(tracks))
        return round(event.data["best"] / screen.frame_ms)

    assert best(track("HARBOUR NEWS", 100, 5, 20)) == 20
    assert best(track("HARBOUR NEWS", 100, 5, 8), track("FROM THE COAST", 136, 12, 30)) == 30  # at 8 the second line is not there yet
    assert 12 <= best(track("HARBOUR NEWS", 100, 5, 8), track("FROM THE COAST", 136, 12, 9)) < 50  # neither was read while both stood
    assert best(track("HARBOUR NEWS", 100, 5, 8, ready=9, filmed=True)) == 8


def test_print_that_is_found_and_not_read_is_kept_with_its_place_and_its_best_frame():
    told = Event("text", "text", 0, 5000, 0.9, data={"text": "Open daily", "box": [500, 600, 200, 20], "role": "title", "best": 40.0})
    here = lambda ms, *lines: (ms, [(np.array(box, float), words, conf) for words, box, conf in lines])
    sign, below = ("trains stop", (100, 300, 300, 320)), ("at Elm St", (100, 324, 250, 344))
    first = [(*sign, 0.5), (*below, 0.4), ("OPEN DAILY", (500, 300, 700, 320), 0.5), ("0PFN", (500, 600, 700, 620), 0.5)]  # the last two are told already, by their words and by their place
    seen = [here(1000, *first, ("qwzt", (800, 600, 900, 620), 0.2), ("tiny one", (800, 100, 900, 107), 0.5)), here(1200, (*sign, 0.55), (*below, 0.55)), here(1400), here(1600, ("trains stop", (700, 300, 900, 320), 0.5), (*sign, 0.5))]
    one, other = text.unread(seen, [told], 40)
    assert (one.kind, one.start, one.end, one.conf) == ("unread", 1000, 1640, pytest.approx(0.55)) and one.data == {"text": "trains stop at Elm St", "box": [100, 300, 200, 44], "height": 20, "best": 1200}
    assert (other.start, other.end, other.data["text"]) == (1600, 1640, "trains stop") and other.data["box"][0] == 700  # the same words in another place


def test_only_what_is_read_twice_as_surely_as_letters_is_lettering():
    job = SimpleNamespace(media=SimpleNamespace(duration_ms=6000), of=lambda *kinds: [Event("picture", "cut", 3000, 3000)])

    def places(*readings, events=()):
        looks = [(500.0 * k, [(np.array([100, 100, 400, 180]), *reading)] if reading else []) for k, reading in enumerate(readings)]
        return [(e.start, e.end, e.data) for e in text.lettering(job, looks, list(events))]

    assert places(("71\u4e09260", 0.7), ("71\u5143261", 0.6), None) == [(0, 1000, {"what": "large lettering, not read, perhaps by hand or in another script", "box": [100.0, 100.0, 300.0, 80.0], "height": 80, "best": 0.0})]
    assert not places(("71\u4e09260", 0.7), ("1ar", 0.7), ("Ha", 0.4), None)  # a drawing
    assert not places(("0O0O00", 0.7), ("0OO000", 0.7), None)  # a row of cans
    assert [times[:2] for times in places(*[("71\u4e09260", 0.7)] * 12)] == [(0, 3000), (3000, 6000)]  # each shot has its own
    over = Event("text", "text", 0, 1000, 1, 8, "text", {"text": "HARBOUR", "box": [100, 100, 300, 80], "role": "title"})
    assert not places(("71\u4e09260", 0.7), ("71\u5143261", 0.6), None, events=[over])


def test_what_is_strange():
    box = np.array([100, 100, 400, 180])
    strange = lambda words, conf, box=box: text._strange(box, words, conf, 1080)
    assert strange("71\u4e09260", 0.7) and strange("dI d\u5e02fcv ciio", 0.7) and strange("Harbour", 0.5)
    assert not strange("Harbour", 0.7) and not strange("\u304a\u8336\u3067\u3059", 0.7) and not strange("\u820a\u838a\u7279\u7d1a\u8814\u6cb9", 0.7)  # words, though doubtful
    assert not strange("71\u4e09260", 0.9) and not strange("71\u4e09260", 0.7, np.array([100, 100, 220, 130])) and not strange("71\u4e09260", 0.7, np.array([100, 100, 180, 180]))
