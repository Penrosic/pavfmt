import json
from fractions import Fraction
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from pavfmt import reframe
from pavfmt.cli import main
from pavfmt.media import Media
from pavfmt.pack import Pack
from pavfmt.reframe import Seen, Shot, built, calm, chains, decide, film, follow, kind_of, lost, over_time, shape, shown, talker, told, unsure, verdict, wishes, written

WIDE, TALL = (1920, 1080), (1080, 1920)


def face(look, x, y, size):
    """What the finder says of a face whose box begins at x, y."""
    at = [x + 0.3 * size, y + 0.4 * size, x + 0.7 * size, y + 0.4 * size, x + size / 2, y + 0.6 * size, x + 0.35 * size, y + 0.8 * size, x + 0.65 * size, y + 0.8 * size]
    return [look, x, y, size, 1.2 * size, *at, 0.95]


def words(text, x, y, w, start=0, end=4000, role="title"):
    return {"id": "text1", "kind": "text", "start": start, "end": end, "conf": 1.0, "data": {"text": text, "box": [x, y, w, 60], "height": 50, "role": role}}


def shot(faces=(), texts=(), draws=None, size=WIDE, to=TALL, looks=21, start=0, **data):
    """A shot of 4 s. `faces` has one function of the look for each person; `draws`, for each look, where along the longer side something moves."""
    cells = (18, 32) if size[0] > size[1] else (32, 18)
    maps = np.zeros((looks, *cells), np.uint8)
    for k in range(looks if draws else 0):
        at = int(draws(k) / max(size) * 32)
        maps[(k, slice(None), slice(at - 1, at + 2)) if size[0] > size[1] else (k, slice(at - 1, at + 2))] = 200
    rows = np.array([face(k, *f(k)) for k in range(looks) for f in faces]).reshape(-1, 16)
    return Shot({"id": "S01", "start": start, "end": start + 4000, "data": data}, list(texts), Seen(start + np.linspace(0, 3900, looks), rows, maps), size, to)


def test_a_path_stands_still_where_it_can_and_goes_straight_where_it_must():
    low, high = np.array([0, 10, 20, 5]), np.array([50, 40, 60, 30])
    assert calm(low, high, 27).tolist() == [27] * 4 and calm(low, high, 99).tolist() == [30] * 4
    low, high = np.r_[np.zeros(5), np.full(5, 100)], np.r_[np.full(5, 20), np.full(5, 200)]
    assert calm(low, high, 0).tolist() == [20] * 5 + [100] * 5
    up = np.linspace(0, 900, 10)
    path = calm(up - 50, up + 50, 0)
    assert (path >= up - 50.001).all() and (path <= up + 50.001).all() and np.ptp(np.diff(path)) < 1e-6 and np.diff(path)[0] < 100


def test_a_crop_goes_to_people_and_things_when_no_face_is_seen():
    maps = np.zeros((20, 18, 32), np.uint8)
    maps[:, 2:5, 2:6] = 120  # leaves that stir
    things = lambda *boxes: np.array([(k, *b) for k in range(0, 20, 2) for b in boxes], float)
    where = lambda seen: decide(Shot({"id": "S01", "start": 0, "end": 4000, "data": {}}, [], Seen(np.arange(20) * 200.0, np.zeros((0, 16)), maps, *seen), WIDE, TALL), TALL).panes[0].path[:, 1].mean() + 304
    assert where([]) < 700
    someone = (1300, 300, 200, 600, 0.9)
    assert abs(where([things(someone)]) - 1400) < 120
    assert abs(where([things(someone, (300, 700, 60, 120, 0.6), (900, 720, 50, 110, 0.6))]) - 1400) < 200  # others far away
    maps[:, 10:14, 15:18] = 250  # one of two alike moves
    assert abs(where([things((100, 600, 180, 260, 0.8), (900, 600, 180, 260, 0.8))]) - 990) < 160


def test_large_words_that_stand_in_the_scene_draw_the_crop_and_are_told_when_they_go():
    sign = words("HARBOUR", 1250, 500, 420, role="scene")
    sign["data"]["height"] = 110
    left = shot(draws=lambda k: 300)
    both = shot(draws=lambda k: 300, texts=[sign])
    ways = [decide(s, TALL) for s in (left, both)]
    assert ways[0].panes[0].path[:, 1].mean() < 300 and 1062 <= ways[1].panes[0].path[:, 1].mean() <= 1250
    wide = words("HARBOUR MASTER", 500, 500, 1300, role="scene")
    wide["data"]["height"] = 110
    assert "HARBOUR MASTER" in verdict([decide(shot(texts=[wide]), TALL)], TALL)


def test_a_title_that_is_there_for_all_of_a_very_short_shot_is_kept():
    title = words("Harbour", 700, 500, 900, start=-5000, end=9000)
    brief = Shot({"id": "S02", "start": 0, "end": 130, "data": {}}, [title], Seen(np.array([0.0]), np.zeros((0, 16)), np.zeros((1, 18, 32), np.uint8)), WIDE, TALL)
    assert [t.what for t in brief.texts] == ["Harbour"]


def test_a_crop_gets_going_and_stops_softly():
    at = np.r_[np.full(15, 300.0), np.linspace(300, 900, 20), np.full(15, 900.0)]
    path = follow(at - 90, at + 90, 300, 200, 700)
    speed = np.diff(path) / 0.2
    assert (path >= at - 90.001).all() and (path <= at + 90.001).all()
    assert speed[:8].max() == 0 == speed[-8:].max() and speed.max() < 200
    assert np.abs(np.diff(speed)).max() < 0.5 * speed.max()
    jump = np.r_[np.full(15, 0.0), np.full(15, 1300.0)]
    assert np.abs(np.diff(follow(jump - 9, jump + 9, 0, 200, 700))).max() <= 140.001


def test_one_face_is_kept_whole_and_a_still_one_by_a_crop_that_stands_still():
    way = decide(shot([lambda k: (1400 + 6 * (k % 3), 300, 200)]), TALL)
    (pane,) = way.panes
    assert (way.way, pane.moves, pane.size, pane.place) == ("crop", False, (608, 1080), (0, 0, *TALL))
    assert pane.path[0, 1] + 150 < 1400 and 1612 < pane.path[0, 1] + 608 - 150 and not lost(way)


def test_somebody_who_walks_is_followed():
    there = shot([lambda k: (300 + 55 * k, 300, 160)])
    way = decide(there, TALL)
    (pane,) = way.panes
    assert way.way == "crop" and pane.moves and not lost(way)
    x = np.interp(there.ms, pane.path[:, 0], pane.path[:, 1])
    assert np.abs(np.diff(x, 2)).max() < 30 and "glides right, " in told(way, TALL)


def test_two_people_far_apart_get_a_half_each():
    way = decide(shot([lambda k: (300, 300, 160), lambda k: (1500, 340, 160)]), TALL)
    left, right = way.panes
    assert way.way == "halves" and not lost(way)
    assert (left.place, right.place) == ((0, 0, 1080, 960), (0, 960, 1080, 960))
    assert left.path[0, 1] + left.size[0] <= right.path[0, 1] + 1  # nobody is there twice
    assert left.path[0, 2] < 300 < 500 < left.path[0, 2] + left.size[1]


def test_halves_never_show_somebody_twice():
    """Three on the left need more room than there is beside the one on the right."""
    near = shot([lambda k: (200, 300, 160), lambda k: (560, 300, 160), lambda k: (900, 300, 160), lambda k: (1500, 300, 160)])
    assert near.halves() and decide(near, TALL).way == "fit"
    with pytest.raises(SystemExit, match="room between them"):
        decide(near, TALL, "halves")
    apart = decide(shot([lambda k: (200, 300, 160), lambda k: (620, 300, 160), lambda k: (1560, 300, 160)]), TALL)
    first, second = apart.panes
    assert apart.way == "halves" and not lost(apart) and first.path[0, 1] + first.size[0] < 1560 and second.path[0, 1] > 780


def test_hair_gives_way_before_the_picture_gets_smaller():
    way = decide(shot([lambda k: (700, 300, 150), lambda k: (1140, 300, 150)]), TALL)
    assert way.way == "crop" and not lost(way)  # both faces are 590 px, with all their hair 650, and the crop holds 608


def test_a_table_that_is_up_for_a_moment_makes_only_that_moment_smaller():
    table = words("1 2 3 4 5 6 7 8 9", 300, 400, 1300, start=3000, end=3900)
    there = shot([lambda k: (1400, 300, 160)], [table])
    assert reframe.spells(there) == [(0, 3000), (3000, 4000)]
    assert reframe.spells(shot([lambda k: (1400, 300, 160)], [words("always", 300, 400, 1300)])) == [(0, 4000)]
    cells = [words(str(n), 300 + 160 * n, 400, 100, start=3000, end=3900) for n in range(8)]  # no single one is too wide
    assert reframe.spells(shot([lambda k: (900, 300, 160)], [*cells, words("TITLE", 800, 800, 300)])) == [(0, 3000), (3000, 4000)]
    assert reframe.spells(shot([lambda k: (900, 300, 160)], [words("next shot", 300, 400, 1300, start=3900, end=6000)])) == [(0, 4000)]
    assert reframe.spells(shot([lambda k: (900, 300, 160)], [words("fits", 800, 400, 300, 3000, 3900)])) == [(0, 4000)]


def test_a_stretch_of_a_shot_is_about_the_same_people():
    there = shot([lambda k: (900, 300, 160), lambda k: (1500, 300, 150) if k > 13 else (1500, 300, 1e-9)], [words("late", 300, 400, 1300, start=3000, end=3900)])
    first, last = there.part(0, 3000), there.part(3000, 4000)
    assert (first.count, last.count) == (16, 5) and first.main == [0] and not first.texts and [t.what for t in last.texts] == ["late"]
    assert decide(first, TALL).way == "crop"


def test_small_print_of_a_plate_goes_with_its_name_and_what_is_cut_is_told():
    plate = [words("Ada Example", 800, 900, 300), words("BEST 6.64", 500, 965, 120)]
    plate[1]["data"] |= {"height": 16}
    there = shot([lambda k: (900, 300, 160)], plate)
    assert [s.what for s in there.texts] == ["Ada Example", "BEST 6.64"]
    plate[1]["data"] |= {"box": [60, 200, 90, 16]}
    far = decide(shot([lambda k: (900, 300, 160)], plate), TALL)
    assert far.way == "crop" and "“BEST 6.64”" in verdict([far], TALL)


def test_the_one_who_talks_gets_the_crop_and_the_other_is_told():
    way = decide(shot([lambda k: (300, 300, 160), lambda k: (1500, 340, 160)]), TALL, talks=1)
    assert way.way == "crop" and way.panes[0].path[0, 1] > 1100
    assert told(way, TALL).endswith("the face that talks. Cut off: 1 face")
    assert verdict([way], TALL).endswith("Smaller, all of it is kept: --set S01=fit")


def test_a_caption_too_wide_for_a_crop_goes_into_a_strip_below_it():
    caption = words("nobody reads half of a sentence", 300, 900, 1300)
    way = decide(shot([lambda k: (1400, 300, 200)], [caption]), TALL)
    above, strip = way.panes
    assert way.way == "words" and not lost(way) and "in a strip below it" in told(way, TALL)
    assert above.place[:3] == (0, 0, 1080) and above.size[1] <= 880 and above.path[0, 1] < 1400 and above.path[0, 1] + above.size[0] > 1600
    assert abs(above.size[0] / above.size[1] - 1080 / above.place[3]) < 0.01  # nobody is stretched
    assert strip.place[0] == 0 and strip.place[1] == above.place[3] and strip.path[0, 1] <= 300 and strip.path[0, 1] + strip.size[0] >= 1600 and strip.path[0, 2] <= 900
    assert abs(strip.size[0] / strip.size[1] - 1080 / strip.place[3]) < 0.15 and sum(p.place[3] for p in way.panes) < 0.87 * 1920
    behind = shot([lambda k: (1400, 800, 200)], [caption])
    assert decide(behind, TALL).way == "fit"  # the words lie over the face
    with pytest.raises(SystemExit, match="words in one band"):
        decide(behind, TALL, "words")


def test_where_nobody_is_seen_the_crop_goes_to_nobody():
    said = [{"start": 0, "end": 900, "data": {"speaker": "V1"}}]
    assert reframe.turns(None, shot([]), said, said) == []


def test_the_crop_goes_from_one_who_talks_to_the_next(monkeypatch):
    two = shot([lambda k: (300, 300, 160), lambda k: (1500, 340, 160)])
    event = lambda kind, start, end, who: {"kind": kind, "start": start, "end": end, "data": {"speaker": who}}
    said = [event("speech", 100, 1500, "V1"), event("speech", 1600, 1900, "V2"), event("speech", 2000, 3900, "V2")]
    spoken = [event("word", 100, 1400, "V1"), event("word", 2000, 3800, "V2")]
    monkeypatch.setattr(reframe, "talker", lambda media, shot, words: 0 if words[0][0] < 1500 else 1)
    assert [(a, b, round(x)) for a, b, x in reframe.turns(None, two, said, spoken)] == [(0, 2000, 380), (2000, 4000, 1580)]  # one word in between is no turn
    monkeypatch.setattr(reframe, "talker", lambda *_: None)
    assert reframe.turns(None, two, said, spoken) == []


def test_words_too_wide_for_a_crop_are_shown_smaller_and_whole():
    caption = words("nobody reads half of a sentence", 500, 500, 900)
    way = decide(shot([lambda k: (860, 300, 200)], [caption]), TALL)
    assert way.way == "fit" and not lost(way) and 920 < way.panes[0].size[0] < 1200
    assert way.panes[0].place[0] == 0 and 800 < way.panes[0].place[3] < 1300
    forced = decide(way.shot, TALL, "crop")
    assert forced.way == "crop" and [s.what for s in lost(forced)] == [caption["data"]["text"]] and "(as asked)" in told(forced, TALL)


def test_marks_and_signs_do_not_hold_a_crop_back():
    sign, corner = words("BAKERY", 20, 400, 300, role="scene"), words("CHANNEL 9", 1700, 10, 200, role="label")
    way = decide(shot([lambda k: (860, 300, 200)], [sign, corner]), TALL)
    assert way.way == "crop" and not way.shot.texts
    assert "Out of the picture in some shots: “CHANNEL 9”." in verdict([way], TALL)


def test_without_a_face_it_goes_where_something_moves_and_says_that_it_is_not_sure():
    way = decide(shot(draws=lambda k: 1500), TALL)
    assert way.way == "crop" and unsure(way) and way.panes[0].path[0, 1] + 50 < 1500 < way.panes[0].path[0, 1] + 558
    assert told(way, TALL).startswith("S01 0.00-4.00 s ? crop, still at ")
    empty = decide(shot(), TALL).panes[0]
    assert abs(empty.path[0, 1] + 304 - 960) < 20


def test_a_head_is_not_cut_in_a_square_of_a_tall_video():
    way = decide(shot([lambda k: (400, 300, 260)], size=TALL, to=(1080, 1080)), (1080, 1080))
    (pane,) = way.panes
    assert pane.size == (1080, 1080) and pane.path[0, 2] <= 300 - 0.3 * 312 and not lost(way)


def test_bars_stay_out_of_the_picture():
    way = decide(shot([lambda k: (900, 400, 160)], area=[0, 140, 1920, 800]), TALL)
    assert way.panes[0].size == (450, 800) and way.panes[0].path[0, 2] == 140


def test_a_number_is_the_middle_of_the_crop_or_the_face_near_it():
    two = shot([lambda k: (300, 300, 160), lambda k: (1500, 340, 160)])
    assert abs(decide(two, TALL, "1000").panes[0].path[0, 1] + 304 - 1000) < 2
    near = decide(two, TALL, "1500")
    assert shown(near, two.faces[1]) and near.why == "face"


def test_wishes_name_shots_and_ways():
    shots = [{"id": f"S{n:02d}"} for n in range(1, 6)]
    assert wishes(["S02-S03=fit", "S05=640"], shots, {"S01": "whole"}, 1920) == {"S01": "whole", "S02": "fit", "S03": "fit", "S05": "640"}
    assert wishes(["all=auto", "s04=CROP"], shots, {"S01": "whole"}, 1920) == {"S04": "crop"}
    assert wishes(["S01=fit,S02=whole"], shots, {}, 1920) == {"S01": "fit", "S02": "whole"}
    assert wishes(["S03-S02=fit"], shots, {}, 1920) == {"S02": "fit", "S03": "fit"}
    for wrong in ("S09=fit", "S01=zoom", "S01", "S01=1921"):
        with pytest.raises(SystemExit, match="--set"):
            wishes([wrong], shots, {}, 1920)


def test_shapes():
    assert [shape(to) for to in ("9:16", "1:1", "4:5", "16:9", "1080x1920", "1.91:1")] == [TALL, (1080, 1080), (1080, 1350), WIDE, TALL, (2062, 1080)]
    assert [reframe.called(to) for to in ("9:16", "1080x1920", "1:1", "1.91:1", "16/9")] == ["9x16", "9x16", "1x1", "1.91x1", "16x9"]
    for wrong in ("tall", "9:0", "1:9"):
        with pytest.raises(SystemExit, match="9:16"):
            shape(wrong)


def test_a_mouth_that_moves_while_words_are_heard_is_told_from_one_that_does_not():
    rng = np.random.default_rng(3)
    there = shot([lambda k: (100, 100, 100), lambda k: (420, 100, 100)], size=(640, 360), to=(202, 360))
    still = rng.integers(0, 255, (360, 640), np.uint8)

    def frames(mouths):
        for i in range(0, 120, 2):
            image = still.copy()
            for x in mouths:
                image[165:195, x + 20 : x + 80] = rng.integers(0, 255, (30, 60))
            yield SimpleNamespace(index=i, ms=i * 1000 / 30, image=image)

    def who(mouths, said):
        media = SimpleNamespace(times=np.arange(120) * 1000 / 30, frame_ms=1000 / 30, width=640, height=360, frames=lambda pick, **_: (f for f in frames(mouths) if f.index in pick))
        return talker(media, there, said)

    assert who([420], [(0, 3900)]) == 1 and who([100], [(0, 3900)]) == 0
    assert who([100, 420], [(0, 3900)]) is who([], [(0, 3900)]) is who([420], [(0, 300)]) is None


def test_ffmpeg_takes_a_path_of_many_corners_through_many_shots():
    frame = av.VideoFrame(320, 180, "yuv420p")
    frame.pts, frame.time_base = 2500, Fraction(1, 10)
    path = np.stack([np.arange(600.0), np.r_[np.arange(300.0), np.arange(300.0, 0, -1)] / 3], 1)
    place = over_time([(0, 600, path), *((k, k + 1, np.array([[k, k % 7]])) for k in range(600, 900))])
    graph = built([(["in"], [f"crop=100:180:x='{place}':y='0'"], ["out"])], frame, frame.time_base)
    graph.vpush(frame)
    assert graph.vpull().width == 100
    assert eval(place.replace("between(t,", "between(250,").replace("(t-", "(250-"), {"between": lambda t, a, b: a <= t <= b, "clip": lambda v, a, b: min(max(v, a), b)}) == pytest.approx(250 / 3, abs=0.2)


@pytest.fixture
def clip(tmp_path) -> Media:
    """Two shots of five uneven frames with a white square, left in the first and right in the second, and a tone."""
    path = tmp_path / "clip.mp4"
    with av.open(str(path), "w") as box:
        v = box.add_stream("libx264", rate=25, options={"preset": "ultrafast"})
        code = v.codec_context
        code.width, code.height, code.pix_fmt, code.time_base = 320, 180, "yuv420p", Fraction(1, 1000)
        a = box.add_stream("aac", rate=48000, layout="mono")
        for i, ms in enumerate([0, 40, 80, 130, 160, 200, 240, 290, 320, 360]):
            image = np.full((180, 320, 3), 40, np.uint8)
            image[60:100, (20, 260)[i > 4] : (60, 300)[i > 4]] = 255
            frame = av.VideoFrame.from_ndarray(image, "rgb24")
            frame.pts, frame.time_base = ms, Fraction(1, 1000)
            box.mux(v.encode(frame))
        box.mux(v.encode(None))
        tone = av.AudioFrame.from_ndarray(np.sin(np.arange(19200) * 0.05, dtype=np.float32)[None], "fltp", "mono")
        tone.sample_rate = 48000
        box.mux(a.encode(tone))
        box.mux(a.encode(None))
    return Media(path)


def test_the_new_video_has_every_frame_at_its_time_and_the_same_sound(clip, tmp_path):
    looks = Seen(np.array([0.0, 100, 200, 300]), np.zeros((0, 16)), np.zeros((4, 18, 32), np.uint8))
    looks.maps[:2, :, 2:6] = looks.maps[2:, :, 26:30] = 200
    target = (108, 192)
    ways = [decide(Shot({"id": f"S0{n + 1}", "start": a, "end": b, "data": {}}, [], looks, (320, 180), target), target) for n, (a, b) in enumerate(((0, 200), (200, 400)))]
    assert "copied" in film(ways, clip, target, tmp_path / "new.mp4")
    new = Media(tmp_path / "new.mp4")
    assert (new.width, new.height) == target and np.allclose(new.times, clip.times, atol=0.02) and new.duration_ms == pytest.approx(clip.duration_ms, abs=0.1)
    assert all(f.image[64:106].max() > 200 for f in new.frames())  # the square is there from the first frame of each shot to its last
    packets = lambda media: [(p.pts, bytes(p)) for p in av.open(str(media.path)).demux(audio=0) if p.size]
    assert packets(new) == packets(clip)
    text = written(chains(ways, clip, kind_of(clip), target, 0))
    assert text.startswith("crop=102:180:x='between(t,") and text.endswith("scale=108:192:flags=lanczos,format=yuv420p,setsar=1")


def test_a_film_of_two_halves_has_both_of_them_and_nobody_is_stretched(tmp_path):
    path, target = tmp_path / "two.mp4", (180, 320)
    picture = np.full((180, 320, 3), (200, 30, 30), np.uint8)
    picture[:, 160:] = (30, 30, 200)
    for x in (60, 260):
        cv2.circle(picture, (x, 75), 20, (255, 255, 255), -1)
    with av.open(str(path), "w") as box:
        v = box.add_stream("libx264", rate=25, options={"crf": "5"})
        v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = 320, 180, "yuv420p"
        for _ in range(5):
            box.mux(v.encode(av.VideoFrame.from_ndarray(picture, "rgb24")))
        box.mux(v.encode(None))
    way = decide(shot([lambda k: (44, 55, 32), lambda k: (244, 55, 32)], size=(320, 180), to=target), target)
    assert way.way == "halves"
    film([way], Media(path), target, tmp_path / "new.mp4")
    new = next(iter(Media(tmp_path / "new.mp4").frames())).image
    for half, colour in ((new[:160], 0), (new[160:], 2)):
        assert half[150, 90, colour] > 120 > half[150, 90, 2 - colour]
        white = half.min(2) > 180
        wide, high = white.any(0).sum(), white.any(1).sum()
        assert wide > 30 and abs(wide - high) < 4


def test_a_smaller_picture_lies_on_its_blurred_copy_or_on_a_colour(clip, tmp_path):
    target = (108, 192)
    way = decide(shot(size=(320, 180), to=target), target, "whole")
    way = way._replace(shot=way.shot.part(0, 400))
    for name, ground, colour in (("blur", "blur", None), ("blue", "#2040c0", (32, 64, 192)), ("black", "black", (0, 0, 0))):
        film([way], clip, target, tmp_path / f"{name}.mp4", reframe.painted(ground))
        top = next(iter(Media(tmp_path / f"{name}.mp4").frames())).image[5:40]
        assert colour is None or np.abs(top.reshape(-1, 3).mean(0) - colour).max() < 6
    with pytest.raises(SystemExit, match="is no colour"):
        reframe.painted("blak")


def test_a_shot_that_a_reader_split_off_is_planned_and_asked_for_by_its_name(clip, tmp_path):
    parts = (("S01", 0, 200), ("S01b", 200, 300), ("S02", 300, 400))
    shots = [{"id": name, "kind": "shot", "start": a, "end": b, "data": {"n": int(name[1:3])}} for name, a, b in parts]
    assert wishes(["s01b=crop"], shots, {}, 320) == {"S01b": "crop"}
    assert wishes(["S01b-s02=fit", "S01=120"], shots, {}, 320) == {"S01": "120", "S01b": "fit", "S02": "fit"}
    ways = [decide(Shot(s, [], Seen(np.array([0.0, 100, 200, 300]), np.zeros((0, 16)), np.zeros((4, 18, 32), np.uint8)), (320, 180), (108, 192)), (108, 192)) for s in shots]
    (line,) = reframe.sheets(ways, clip, tmp_path / "9x16")
    assert (tmp_path / "9x16.webp").is_file() and "tokens" in line


def test_the_command_says_what_it_keeps_and_remembers_what_was_asked(clip, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(reframe, "watch", lambda *_: Seen(np.array([0.0, 100, 200, 300]), np.zeros((0, 16)), np.zeros((4, 18, 32), np.uint8)))
    cut = [{"id": f"S0{n + 1}", "track": "picture", "kind": "shot", "start": a, "end": b, "conf": 1, "err": 0, "by": "", "data": {"n": n + 1}} for n, (a, b) in enumerate(((0, 200), (200, 400)))]
    source = {"file": "clip.mp4", "path": "../clip.mp4", "id": "1", "duration": 400, "fps": 25, "width": 320, "height": 180, "sound": True}
    pack = Pack(tmp_path / "clip.mp4.pavfmt", {"version": 2, "source": source, "events": cut, "links": [], "absent": [], "warnings": []})
    pack.folder.mkdir()
    (pack.folder / "timeline.json").write_text(json.dumps(pack.timeline), "utf-8")
    monkeypatch.setattr("pavfmt.cli.ready", lambda _: pack)
    main(["reframe", "clip.mp4", "--set", "S02=whole"])
    said = capsys.readouterr().out
    assert "S01 0.00-0.20 s ? crop, still at 15" in said and "S02 0.20-0.40 s whole picture, 32% of the height (as asked)" in said
    assert said.splitlines()[-1].startswith("Nothing is made yet.")  # what is read last is done: one who wants to decide first must not get a film
    assert (pack.folder / "reframe/9x16.webp").is_file() and "overlay=0:656" in (pack.folder / "reframe/9x16.ffmpeg.txt").read_text("utf-8")
    main(["reframe", "clip.mp4", "--set", "S01-S02=talks"])
    said = capsys.readouterr().out
    assert "S01, S02 cannot go from one who talks to the next" in said and "S02 0.20-0.40 s ? crop" in said and "(as asked)" not in said
    with pytest.raises(SystemExit, match="S01 cannot go .* Nothing was made"):
        main(["reframe", "clip.mp4", "--set", "S01=talks", "--out", str(tmp_path / "no.mp4")])
    main(["reframe", "clip.mp4", "--set", "S02=whole"])
    main(["reframe", "clip.mp4"])
    assert "(as asked)" in capsys.readouterr().out.rpartition("(320x180) as")[2]
    main(["reframe", "clip.mp4", "--to", "16:9"])
    assert "is 16:9 already" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="is there already"):
        main(["reframe", "clip.mp4", "--out", str(clip.path)])
    new = tmp_path / "new.mp4"
    with pytest.raises(SystemExit, match="^3$"):
        main(["reframe", "clip.mp4", "--set", "S02=fit", "--out", str(new)])
    last = capsys.readouterr().out.splitlines()[-1]
    assert not new.exists() and last.startswith("Nothing is made yet.") and "--out " in last and "new.mp4" in last  # nobody has seen this plan yet
    for _ in range(2):  # the next try takes the place of the last
        main(["reframe", "clip.mp4", "--out", str(new)])
    main(["reframe", "clip.mp4", "--set", "S02=whole", "--out", str(new)])
    assert "Made " in capsys.readouterr().out.rpartition("(320x180) as")[2]  # who mends a film has seen one
    at_once = tmp_path / "at once.mp4"
    main(["reframe", "clip.mp4", "--to", "1:1", "--out", str(at_once), "--now"])
    assert at_once.is_file()
    new.write_bytes(b"cut further by somebody")
    with pytest.raises(SystemExit, match="nothing is overwritten"):
        main(["reframe", "clip.mp4", "--out", str(new)])
    assert new.read_bytes() == b"cut further by somebody"
