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
    assert np.abs(np.diff(x, 2)).max() < 30 and "glides" in told(way, TALL)


def test_two_people_far_apart_get_a_half_each():
    way = decide(shot([lambda k: (300, 300, 160), lambda k: (1500, 340, 160)]), TALL)
    left, right = way.panes
    assert way.way == "halves" and not lost(way)
    assert (left.place, right.place) == ((0, 0, 1080, 960), (0, 960, 1080, 960))
    assert left.path[0, 1] + left.size[0] <= right.path[0, 1] + 1  # nobody is there twice
    assert left.path[0, 2] < 300 < 500 < left.path[0, 2] + left.size[1]


def test_the_one_who_talks_gets_the_crop_and_the_other_is_told():
    way = decide(shot([lambda k: (300, 300, 160), lambda k: (1500, 340, 160)]), TALL, talks=1)
    assert way.way == "crop" and way.panes[0].path[0, 1] > 1100
    assert told(way, TALL).endswith("the face that talks. Cut off: 1 face")


def test_words_too_wide_for_a_crop_are_shown_smaller_and_whole():
    caption = words("nobody reads half of a sentence", 500, 900, 900)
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
    assert told(way, TALL).startswith("S01 0.00-4.00 ? crop, still at ")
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
    assert wishes(["S02-S03=fit", "S05=640"], shots, {"S01": "whole"}) == {"S01": "whole", "S02": "fit", "S03": "fit", "S05": "640"}
    assert wishes(["all=auto", "s04=crop"], shots, {"S01": "whole"}) == {"S04": "crop"}
    assert wishes(["S01=fit,S02=whole"], shots, {}) == {"S01": "fit", "S02": "whole"}
    for wrong in ("S09=fit", "S01=zoom", "S01"):
        with pytest.raises(SystemExit, match="--set"):
            wishes([wrong], shots, {})


def test_shapes():
    assert [shape(to) for to in ("9:16", "1:1", "4:5", "16:9")] == [TALL, (1080, 1080), (1080, 1350), WIDE]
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
    assert "S01 0.00-0.20 ? crop, still at 15" in said and "S02 0.20-0.40 whole picture, 32% of the height (as asked)" in said
    assert (pack.folder / "reframe/9x16.webp").is_file() and "overlay=0:656" in (pack.folder / "reframe/9x16.ffmpeg.txt").read_text("utf-8")
    main(["reframe", "clip.mp4"])
    assert "(as asked)" in capsys.readouterr().out
    main(["reframe", "clip.mp4", "--to", "16:9"])
    assert "is 16:9 already" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="is there already"):
        main(["reframe", "clip.mp4", "--out", str(clip.path)])
