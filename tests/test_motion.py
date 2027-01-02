from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from pavfmt import motion
from pavfmt.core import Job
from pavfmt.motion import Stretch, fit_ease, run

W, H = 480, 640


def textured(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    picture = sum(cv2.resize(rng.normal(size=(900 >> k, 700 >> k)), (700, 900)) * 1.6**k for k in range(2, 7))
    return np.clip((picture - picture.mean()) / picture.std() * 25 + 110, 0, 255).astype(np.uint8)


def view(picture: np.ndarray, scale: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    move = np.array([[scale, 0, W / 2 - scale * 350 + dx], [0, scale, H / 2 - scale * 450 + dy]])
    return cv2.warpAffine(picture, move, (W, H), flags=cv2.INTER_LINEAR)


def card(frame: np.ndarray, x: float, y: float, w: float = 120, h: float = 80) -> np.ndarray:
    """A bright card centred at x, y, placed to a fraction of a pixel."""
    across, down = (np.clip(np.minimum(np.arange(n) + 1, at + half) - np.maximum(np.arange(n), at - half), 0, 1) for n, at, half in ((W, x, w / 2), (H, y, h / 2)))
    cover = np.outer(down, across)
    return (frame * (1 - cover) + 240 * cover).astype(np.uint8)


def moved(path: Path, frames: list[np.ndarray], fps: int = 30) -> Job:
    with av.open(str(path), "w") as box:
        stream = box.add_stream("libx264", rate=fps, options={"crf": "18", "threads": "30"})  # else every number of processors makes another clip
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        for picture in frames:
            box.mux(stream.encode(av.VideoFrame.from_ndarray(np.dstack([picture] * 3), format="rgb24")))
        box.mux(stream.encode())
    job = Job(path, path.parent)
    run(job)
    return job


def ease_out(p: float) -> float:
    return 1 - (1 - min(max(p, 0), 1)) ** 3


@pytest.mark.parametrize("ease", ["linear", "in", "out", "in-out", "overshoot"])
def test_a_curve_is_named_and_its_ends_are_found(ease):
    curve = {
        "linear": lambda p: p,
        "in": lambda p: p**3,
        "out": ease_out,
        "in-out": lambda p: 4 * p**3 if p < 0.5 else 1 - (2 - 2 * p) ** 3 / 2,
        "overshoot": lambda p: 1 + 2.70158 * (p - 1) ** 3 + 1.70158 * (p - 1) ** 2,
    }[ease]
    ms = np.arange(0, 1500, 1000 / 30)
    noise = np.random.default_rng(1).normal(0, 0.05, len(ms))
    values = np.array([100 * curve(min(max((t - 410) / 600, 0), 1)) for t in ms])[:, None] + noise[:, None]
    fit = fit_ease(ms, values, 440, 980)
    assert fit["ease"] == ease
    assert fit["start"] == pytest.approx(410, abs=17) and fit["end"] == pytest.approx(1010, abs=17)


def test_what_speeds_up_until_it_is_cut_off_is_not_slow_at_both_ends():
    ms = np.arange(225) * 1000 / 30
    line = np.log(1 + 0.3 * (ms / 7500) ** 3)[:, None] * 135
    assert fit_ease(ms, line, 1000, ms[-1])["ease"] == "in"
    assert fit_ease(ms, line[::-1], 0, 6500)["ease"] == "out"


def test_a_card_slides_in_and_lands_on_time(tmp_path):
    ground = view(textured(1))
    frames = [card(ground, -80 + 320 * ease_out((k - 10) / 18), 300) if k > 10 else ground for k in range(45)]
    job = moved(tmp_path / "a.mp4", frames)
    move, seen = job.of("move")[0], job.of("appear")[0]
    assert len(job.of("move")) == 1 and move.data["ease"] == "out"
    assert move.end == pytest.approx(28 / 30 * 1000, abs=34)
    assert move.data["box_to"] == pytest.approx([180, 260, 120, 80], abs=6)
    assert seen.data["style"] == "slide" and not job.of("camera", "vanish")


def test_a_slow_start_out_of_sight_and_a_slow_landing_are_timed(tmp_path):
    ground, way = view(textured(1)), lambda p: 4 * p**3 if p < 0.5 else 1 - (2 - 2 * p) ** 3 / 2
    frames = [card(ground, -155 + 395 * way(np.clip((k / 30 - 0.4) / 0.7, 0, 1)), 300, 276, 80) for k in range(45)]
    (move,) = moved(tmp_path / "a.mp4", frames).of("move")
    assert move.data["ease"] == "in-out" and "scale" not in move.data
    assert (move.start, move.end) == pytest.approx((400, 1100), abs=25)
    assert move.data["box_to"] == pytest.approx([102, 260, 276, 80], abs=5)


def test_a_slow_zoom_is_the_camera_and_nothing_else(tmp_path):
    picture = textured(2)
    job = moved(tmp_path / "a.mp4", [view(picture, 1 + 0.06 * k / 59) for k in range(60)])
    (zoom,) = job.of("camera", "move", "appear", "vanish", "change")
    assert zoom.data["move"] == "zoom_in" and zoom.data["ease"] == "linear"
    assert zoom.data["amount"] == pytest.approx(1.06, abs=0.006)
    assert zoom.end - zoom.start > 1800


def test_footage_that_stops_dead_is_a_freeze(tmp_path):
    picture = textured(3)
    at = [*range(20), *[19] * 12, *range(20, 40)]
    job = moved(tmp_path / "a.mp4", [view(picture, dx=3 * k - 60) for k in at])
    (freeze,) = job.of("freeze")
    assert freeze.start == pytest.approx(19 / 30 * 1000, abs=1) and freeze.end == pytest.approx(32 / 30 * 1000, abs=1)


def test_a_still_picture_says_nothing(tmp_path):
    job = moved(tmp_path / "a.mp4", [view(textured(4))] * 30)
    assert [e.kind for e in job.events] == ["gap"]  # that speed is not read


def test_a_wide_card_is_one_thing_though_its_two_sides_come_in_apart(tmp_path):
    ground = view(textured(5))
    frames = [card(ground, -160 + 400 * ease_out((k - 10) / 24), 300, 300, 90) if k > 10 else ground for k in range(50)]
    job = moved(tmp_path / "a.mp4", frames)
    assert [e.kind for e in job.of("move", "appear", "vanish", "change")] in (["move", "appear"], ["appear", "move"])


def test_something_small_that_leaps_from_frame_to_frame_is_followed_all_the_way(tmp_path):
    ground = view(textured(6))
    way = [0, 2, 8, 22, 60, 130, 210, 290, 330, 345, 353, 356]
    job = moved(tmp_path / "a.mp4", [card(ground, 60 + way[min(max(k - 12, 0), 11)], 200, 26, 34) for k in range(40)])
    (move,) = job.of("move", "appear", "vanish", "change")
    assert move.data["box_from"] == pytest.approx([47, 183, 26, 34], abs=6) and move.data["box_to"] == pytest.approx([403, 183, 26, 34], abs=6)


def test_a_thing_that_starts_where_and_when_another_lands_is_not_one_with_it(tmp_path):
    ground = view(textured(7))
    first, second = (lambda k: 300 + 400 * (1 - ease_out((k - 8) / 14))), (lambda k: 300 + 400 * (1 - ease_out((k - 11) / 14)))
    frames = [card(card(ground, 120, first(k), 110, 90), 290, second(k), 110, 90) for k in range(50)]
    job = moved(tmp_path / "a.mp4", frames)
    assert sorted(m.data["box_to"][0] for m in job.of("move")) == pytest.approx([65, 235], abs=8)


def test_faint_dark_cards_that_fade_in_over_each_other_are_told_apart(tmp_path):
    def layers(k):
        frame = np.full((H, W), 12, np.uint8)
        for start, (x, y, w, h), level in ((10, (60, 120, 260, 240), 24), (30, (180, 220, 240, 260), 34)):
            at = np.clip((k - start) / 10, 0, 1)
            frame[y : y + h, x : x + w] = np.round(frame[y : y + h, x : x + w] * (1 - at) + level * at)
        return frame

    job = moved(tmp_path / "a.mp4", [layers(k) for k in range(60)])
    one, two = job.of("move", "appear", "vanish", "change")
    assert (one.kind, one.data["style"], two.kind, two.data["style"]) == ("appear", "fade") * 2
    assert one.start == pytest.approx(333, abs=70) and two.start == pytest.approx(1000, abs=70)
    assert one.data["box"] == pytest.approx([60, 120, 260, 240], abs=8) and two.data["box"] == pytest.approx([180, 220, 240, 260], abs=8)


def test_what_opens_is_found_while_the_page_behind_it_dims(tmp_path):
    page = view(textured(8))

    def opened(k):
        at = np.clip((k - 15) / 9, 0, 1)
        dim = page * (1 - 0.6 * at)
        sheet = slice(180, 460), slice(90, 390)
        dim[sheet] = dim[sheet] * (1 - at) + 235 * at
        return dim.astype(np.uint8)

    job = moved(tmp_path / "a.mp4", [opened(k) for k in range(45)])
    (sheet,) = job.of("move", "appear", "vanish")
    assert sheet.data["box"] == pytest.approx([90, 180, 300, 280], abs=10) and sheet.data["style"] == "fade"
    assert sheet.start == pytest.approx(500, abs=70)


def test_cells_that_touch_in_space_or_time_are_one_patch():
    mask = np.zeros((4, 6, 8), bool)
    mask[0, 0, 7] = mask[1, 1, 6] = mask[2, 0, 5] = True  # moves on by a corner each frame
    mask[0, 5, 0] = mask[1, 5, 7] = mask[2, 0, 0] = True  # the ends of rows and frames do not touch
    mask[3, 3, 2:5] = True
    numbers = motion._patches(mask)
    assert [int(numbers[at]) for at in ((0, 0, 7), (1, 1, 6), (2, 0, 5), (0, 5, 0), (1, 5, 7), (2, 0, 0), (3, 3, 4))] == [1, 1, 1, 2, 3, 4, 5]
    assert ((numbers > 0) == mask).all()
    places = motion._places(numbers * (numbers != 4))
    assert places[0] == (slice(0, 3), slice(0, 2), slice(5, 8)) and places[3] is None and places[4] == (slice(3, 4), slice(3, 4), slice(2, 5))


def test_holes_are_filled_and_bays_stay_open():
    ring = np.zeros((20, 20), bool)
    ring[2:18, 2:18] = True
    ring[6:12, 6:12] = False
    assert motion._solid(ring)[8, 8]
    ring[8:10, 12:] = False
    ring[6:12, 12:] = False
    assert not motion._solid(ring)[8, 8]


def page(*things: tuple) -> np.ndarray:
    """A dark page with flat boxes (x, y, w, h, level) on it."""
    frame = np.full((H, W), 14, np.uint8)
    for x, y, w, h, level in things:
        frame[y : y + h, x : x + w] = level
    return frame


def test_a_blinking_caret_and_a_pulsing_dot_are_told_once(tmp_path):
    caret = moved(tmp_path / "a.mp4", [page((40, 280, 200, 24, 200), *([(250, 270, 18, 40, 230)] if k // 12 % 2 == 0 else [])) for k in range(120)])
    (blink,) = caret.of("move", "appear", "vanish", "change")
    assert blink.kind == "change" and blink.data["times"] == 5 and blink.data["every"] == pytest.approx(800, abs=40)
    dots = [cv2.circle(page(), (240, 300), int(round(30 + 12 * np.sin(k / 36 * 2 * np.pi))), 200, -1, cv2.LINE_AA) for k in range(150)]
    (pulse,) = moved(tmp_path / "b.mp4", dots).of("move", "appear", "vanish", "change")
    assert pulse.data["times"] == 4 and pulse.data["every"] == pytest.approx(1200, abs=40)


def test_like_things_that_come_one_after_another_are_no_loop(tmp_path):
    job = moved(tmp_path / "a.mp4", [page(*((90, 60 + 150 * n, 300, 110, 90) for n in range(4) if k >= 10 + 10 * n)) for k in range(60)])
    assert [e.kind for e in job.of("move", "appear", "vanish", "change")] == ["appear"] * 4


def test_a_picture_that_flickers_is_told_once(tmp_path):
    picture, rng = view(textured(9)).astype(float), np.random.default_rng(1)
    light = 1 + 0.12 * np.sign(np.sin(np.arange(75) * 0.9)) * rng.uniform(0.4, 1, 75)
    job = moved(tmp_path / "a.mp4", [np.clip(picture * light[k] + rng.normal(0, 2, picture.shape), 0, 255).astype(np.uint8) for k in range(75)])
    (flicker,) = job.of("move", "appear", "vanish", "change")
    assert flicker.data["times"] > 10 and flicker.end - flicker.start > 2000
    rests = np.where((np.arange(150) // 25) % 2 == 0, np.resize(light, 150), 1)  # it rests, and starts again, with a single jump in a rest
    rests[95:] *= 1.05
    job = moved(tmp_path / "b.mp4", [np.clip(picture * rests[k] + rng.normal(0, 2, picture.shape), 0, 255).astype(np.uint8) for k in range(150)])
    assert len(job.of("move", "appear", "vanish", "change")) == 1


def test_things_that_touch_but_come_apart_in_time_are_two_and_a_wipe_is_one(tmp_path):
    def fading(k):
        first, second = (np.clip((k - at) / 6, 0, 1) for at in (15, 19))
        return page((100, 200, 130, 220, 14 + 96 * first), (232, 200, 130, 220, 14 + 96 * second))

    one, two = moved(tmp_path / "a.mp4", [fading(k) for k in range(50)]).of("move", "appear", "vanish", "change")
    assert (one.kind, two.kind) == ("appear", "appear") and two.start - one.start == pytest.approx(133, abs=40)
    job = moved(tmp_path / "b.mp4", [page((90, 200, round(300 * np.clip((k - 15) / 12, 0, 1)), 220, 110)) for k in range(50)])
    assert len(job.of("appear")) == 1


def test_stragglers_scattered_over_a_thing_do_not_split_it():
    active = np.zeros((12, 8, 8), np.float32)
    active[1:3, 1:7, 1:7] = 40
    for x, y in ((1, 1), (6, 1), (1, 6), (6, 6), (3, 4)):
        active[1:3, y, x], active[9, y, x] = 0, 40
    cells = active.any(0)
    tube = motion.Tube(1, 9, (0, 0, 48, 48), cells, 40.0)
    assert motion._staggered(SimpleNamespace(ms=np.arange(12) * 33.3, w=48, h=48, apart=lambda a, b: np.zeros((48, 48), np.uint8)), active, tube) == [tube]


def test_that_something_only_gets_busier_is_no_change_of_speed_and_what_is_not_read_is_always_named(tmp_path):
    """Footage that runs four times as fast from one moment on, and footage in which nothing happens: both say what is missing."""
    picture, (y, x) = textured(12).astype(np.float32), np.mgrid[:H, :W]
    scene = lambda clock: np.clip(view(picture) + 20 * np.sin(0.03 * x + 0.02 * y + 2 * clock), 0, 255).astype(np.uint8)
    for name, clocks in (("a", [k if k < 30 else 30 + 4 * (k - 30) for k in range(60)]), ("b", [0] * 20)):
        job = moved(tmp_path / f"{name}.mp4", [scene(clock / 30) for clock in clocks])
        assert not job.of("speed") and [e.data["what"] for e in job.of("gap") if "speed" in e.data["what"]] == ["changes of playback speed in filmed pictures, slow motion and time lapse are not read"]


def test_a_bar_that_grows_does_not_slide_and_a_flat_card_from_the_edge_does(tmp_path):
    def tall(k):
        return round(300 * ease_out((k - 15) / 18))

    (bar,) = moved(tmp_path / "a.mp4", [page((90, 500 - tall(k), 60, tall(k), 150)) for k in range(50)]).of("move", "appear", "vanish", "change", "camera")
    assert bar.kind == "appear" and (bar.data["style"], bar.data["direction"], bar.data["ease"]) == ("wipe", "up", "out")
    assert (bar.start, bar.end) == pytest.approx((500, 1100), abs=20)
    right = [round(300 * ease_out((k - 15) / 18)) for k in range(50)]
    assert moved(tmp_path / "b.mp4", [page((max(0, x - 200), 200, min(x, 200), 120, 110)) for x in right]).of("appear")[0].data["style"] == "slide"


def test_a_camera_that_sways_is_not_still_and_makes_no_move(tmp_path):
    picture = textured(14)
    swaying = [view(picture, dx=1.5 * np.sin(k / 30 * 2 * np.pi / 1.2), dy=0.8 * np.cos(k / 30 * 2 * np.pi / 1.2)) for k in range(120)]
    job = moved(tmp_path / "a.mp4", swaying)
    assert [e.kind for e in job.events] == ["gap"]
    s = motion.Stretch(job, 0, 5000)
    rest = motion._rest(s)
    assert rest["camera"] == "sways" and rest["sway"]["across"] == pytest.approx(3, abs=0.6) and rest["sway"]["every"] == pytest.approx(1200, abs=250)
    assert motion._rest(motion.Stretch(moved(tmp_path / "b.mp4", [view(picture)] * 30), 0, 1000)) == {"camera": "still"}


def test_like_cards_at_a_steady_pace_are_a_series_and_at_an_uneven_one_not():
    def cards(starts, wide=100):
        return [motion._event("appear", at, at + 300, 0.9, 16, box=[120 * n, 50, wide + n, 80], style="slide") for n, at in enumerate(starts)]

    even, uneven = cards((1000, 1083, 1167, 1250)), cards((1000, 1080, 1290, 1330))
    for events in (even, uneven):
        motion._series(events, 1000 / 60)
    assert [e.data["series"] for e in even] == [[1, 4], [2, 4], [3, 4], [4, 4]] and {e.data["gap"] for e in even} == {83}
    assert not any("series" in e.data for e in uneven)


def test_pictures_held_for_two_frames_are_told_and_film_in_a_faster_file_is_not():
    ms = np.arange(96) * 1000 / 24
    assert motion._paced(np.arange(96) % 2 == 1, ms) == {"pictures_per_second": 12.0}
    assert not motion._paced(np.arange(150) % 5 == 4, np.arange(150) * 1000 / 30)
    assert not motion._paced(np.ones(96, bool), ms) and not motion._paced(np.zeros(96, bool), ms)


def test_no_part_of_a_shot_is_left_out_beside_its_fades():
    def spans(shot, *joins):
        events = [motion._event("shot", *shot, 1, 0), *(motion._event("transition", *join, 1, 0) for join in joins)]
        job = SimpleNamespace(media=SimpleNamespace(duration_ms=9000), scan=SimpleNamespace(ms=np.arange(0, 9000, 40)), of=lambda *kinds: [e for e in events if e.kind in kinds])
        return [(a, b) for _, a, b in motion._spans(job)]

    assert spans((0, 5000), (42, 1000), (4600, 5000)) == [(1000, 4600)]
    assert spans((0, 9000), (3000, 3400)) == [(0, 3000), (3400, 9000)]
    assert spans((1000, 5000), (1000, 1500), (5000, 5600)) == [(1500, 5000)]


@pytest.mark.parametrize("fps", [1, 2, 3, 4, 5])
def test_a_small_change_in_few_frames_a_second(tmp_path, fps):
    ground = view(textured(1))
    for count in (4, 5, 6, 8):
        moved(tmp_path / f"{count}.mp4", [card(ground, 240, 300, 40, 40) if k % 2 else ground for k in range(count)], fps=fps)


def test_a_moving_camera_at_one_frame_a_second():
    s = SimpleNamespace(frame_ms=1000.0, ms=np.arange(8) * 1000.0)
    assert motion._speeds(s, np.full(8, 0.01), np.ones(8)) == []


@pytest.mark.parametrize("soft", [1, 5])  # frames each step takes
def test_a_slow_flicker_starts_with_its_first_step(tmp_path, soft):
    picture = view(textured(9)).astype(float)
    dark = lambda k: sum(np.clip((k - at) / soft, 0, 1) - np.clip((k - at - 30) / soft, 0, 1) for at in (15, 75))  # a lamp that goes out twice, a second each
    job = moved(tmp_path / "a.mp4", [(picture * (1 - 0.4 * dark(k))).astype(np.uint8) for k in range(135)])
    (flicker,) = job.of("move", "appear", "vanish", "change")
    assert flicker.start == pytest.approx(533, abs=34) and flicker.end == pytest.approx(3500 + soft * 33, abs=34) and flicker.data["times"] == 2


def test_a_clock_is_told_once_and_a_large_picture_that_changes_every_time():
    def changes(box):
        return motion._ticks([motion._event("change", at, at, 0.8, 16, box=box, style="cut") for at in (1000, 2000, 3000, 4000)], (1440, 900))

    (clock,) = changes([1347, 870, 17, 12])
    assert (clock.start, clock.end, clock.data["times"], clock.data["every"]) == (1000, 4000, 4, 1000)
    assert len(changes([100, 100, 700, 500])) == 4


def test_a_thing_over_a_still_picture_is_its_own_doing_and_over_a_moving_one_it_may_not_be(tmp_path):
    def frames(speed):
        return [card(view(textured(33), dx=speed * k - 60), 240, 300) if k >= 25 else view(textured(33), dx=speed * k - 60) for k in range(55)]

    still, moving = (moved(tmp_path / f"{n}.mp4", frames(n)).of("appear") for n in (0, 3))
    assert len(still) == 1 and "loose" not in still[0].data
    assert all(e.data.get("loose") for e in moving)


@pytest.mark.parametrize("up", [5, 20, 35])
def test_a_page_that_only_gets_brighter_keeps_its_contrast(up):
    """Seen from either side the gain is 1 give or take a rounding, and looking back must come to an end."""
    for seed in range(12):
        rng = np.random.default_rng(seed)
        ground = cv2.resize(rng.normal(0, 1, (60, 80)).astype(np.float32), (320, 240)) * rng.uniform(10, 35) + 110
        s = object.__new__(Stretch)
        s.luma, s.lights, s.moved = np.clip([ground, ground + up], 0, 255).astype(np.uint8), {}, lambda *_: 0.0
        (_, s.h, s.w), s.level, s.contrast = s.luma.shape, s.luma.mean((1, 2)), s.luma.std((1, 2))
        for one, two, more in ((0, 1, up), (1, 0, -up)):
            assert s.light(one, two) == pytest.approx((1, more), abs=0.6)


def surely(job, *kinds):
    return [e for e in job.of(*kinds) if e.conf >= 0.6]


def test_something_large_that_nods_before_a_still_wall_is_no_turn_of_the_picture(tmp_path):
    wall = np.clip(textured(41)[:H, :W].astype(float) * 0.35 + 90, 0, 255)
    head, inside = textured(42), np.zeros((900, 700), np.float32)
    cv2.ellipse(inside, (350, 450), (190, 250), 0, 0, 360, 1, -1)

    def frame(k):
        turn = cv2.getRotationMatrix2D((350, 450), 9 * np.sin(np.clip((k - 15) / 10, 0, 1) * np.pi / 2), 1)
        turn[:, 2] -= (110, 130)
        cover = cv2.warpAffine(inside, turn, (W, H))
        return (wall * (1 - cover) + cv2.warpAffine(head, turn, (W, H)) * cover).astype(np.uint8)

    assert not surely(moved(tmp_path / "a.mp4", [frame(k) for k in range(45)]), "camera")


def test_ground_that_runs_away_under_a_far_background_is_travel_and_no_zoom(tmp_path):
    far, near = textured(43), textured(44)

    def frame(k):
        picture = view(far, 1.5 - 0.001 * k)
        picture[H // 2 :] = view(near, 2.2 * 0.985**k, dx=3 * np.sin(k))[H // 2 :]
        return picture

    job = moved(tmp_path / "a.mp4", [frame(k) for k in range(60)])
    assert not [e for e in surely(job, "camera") if e.data["move"].startswith("zoom")]


def test_a_page_that_is_enlarged_inside_a_frame_that_stands_still_is_a_zoom(tmp_path):
    frame, sheet = textured(47)[:H, :W] // 3, textured(48)

    def at(k):
        picture = frame.copy()
        picture[H // 5 : -H // 5, W // 12 : -W // 12] = view(sheet, 1 + 0.5 * np.clip((k - 8) / 32, 0, 1))[H // 5 : -H // 5, W // 12 : -W // 12]
        return picture

    job = moved(tmp_path / "a.mp4", [at(k) for k in range(50)])
    (zoom,) = surely(job, "camera")
    assert not any("travel, scale" in line for line in job.absent)
    assert zoom.data["move"] == "zoom_in" and zoom.data["part"] == pytest.approx([W / 12, H / 5, W * 5 / 6, H * 3 / 5], abs=16)


def test_a_pan_that_lands_slowly_ends_where_the_way_back_begins(tmp_path):
    picture = np.hstack([textured(k) for k in (45, 46)])
    way = lambda k: 320 * (1 - np.exp(-min(k, 45) / 22)) - 200 * np.clip((k - 45) / 30, 0, 1)  # it has not come to rest yet when it turns back
    frames = [cv2.warpAffine(picture, np.float32([[1, 0, -60 - way(k)], [0, 1, -100]]), (W, H)) for k in range(80)]
    one, two = moved(tmp_path / "a.mp4", frames).of("camera")
    assert (one.data["move"], two.data["move"]) == ("pan_right", "pan_left") and one.end <= two.start + 1


def test_a_fall_that_comes_into_the_picture_late_still_starts_when_it_starts():
    ms = np.arange(5, 23) * 1000 / 30  # it falls for 600 ms from 0 on, and comes into the picture after 167
    fall = [-239.8, -235.9, -230.7, -223.6, -214.5, -203.3, -189.3, -172.6, -152.9, -129.8, -103.2, -73.0, -38.6, 0, 0, 0, 0, 0]  # px, as one was followed
    weight = np.array([0.07, 0.14, 0.23, 0.36] + [0.5] * 14)
    found = fit_ease(ms, np.array(fall)[:, None], ms[0] - 33, 600, begins=(-267, ms[0] - 1), hidden=0.25, weight=weight)
    assert found["ease"] == "in" and found["alike"] == ["cubic"] and abs(found["start"]) < 15 and abs(found["end"] - 600) < 15


def test_what_only_fades_is_told_from_what_moves_while_it_fades(tmp_path):
    wall = textured(51)[:H, :W]

    def clip(name, rise, fades):
        def frame(k):
            part = np.clip((k - 20) / 12, 0, 1)
            there = card(wall.copy(), 240, 300 + rise * (1 - part))
            return cv2.addWeighted(wall, 1 - part, there, part, 0) if fades else there if k >= 20 else wall

        job = moved(tmp_path / f"{name}.mp4", [frame(k) for k in range(60)])
        stretch = motion.Stretch(job, 0, 1e9)
        cells = np.zeros((stretch.h // motion.CELL, stretch.w // motion.CELL), bool)
        top, bottom, left, right = (round(v / stretch.ratio / motion.CELL) for v in (240, 420, 170, 310))
        cells[top:bottom, left:right] = True
        return stretch, motion.Tube(20, 32, tuple(v * motion.CELL for v in (left, top, right, bottom)), cells, 50.0)

    assert motion._only_fades(*clip("fade", 0, True), 0.91)
    assert not motion._only_fades(*clip("rise", 50, True), 1.0)
    assert not motion._only_fades(*clip("slide", 90, False), 0.8)


def test_a_card_that_rises_a_little_while_it_fades_in_still_moves(tmp_path):
    def frame(k):
        part = np.clip((k - 20) / 12, 0, 1)
        return cv2.addWeighted(textured(51)[:H, :W], 1 - part, card(textured(51)[:H, :W].copy(), 240, 300 + round(50 * (1 - part))), part, 0)

    (rise,) = moved(tmp_path / "a.mp4", [frame(k) for k in range(60)]).of("move")
    assert rise.data["box_from"][1] - rise.data["box_to"][1] == pytest.approx(50, abs=8)


def test_a_pan_past_slanted_things_turns_nothing_and_a_real_turn_is_told(tmp_path):
    far, near = textured(61), textured(62)

    def past(k):  # near things go by faster than far ones, as when a camera moves past a row of stalls
        picture = view(far, 1.3, dx=80 - 2 * k)
        for band in range(4):
            picture[H * band // 8 + H // 2 : H * (band + 1) // 8 + H // 2] = view(near, 1.3, dx=110 - (3 + band) * k)[H * band // 8 + H // 2 : H * (band + 1) // 8 + H // 2]
        return picture

    def turned(k):
        return cv2.warpAffine(far, cv2.getRotationMatrix2D((350, 450), 0.25 * k, 1.3) - np.array([[0, 0, 110], [0, 0, 130]]), (W, H))

    assert not [e for e in surely(moved(tmp_path / "past.mp4", [past(k) for k in range(45)]), "camera") if e.data["move"] == "rotate"]
    (turn,) = surely(moved(tmp_path / "turn.mp4", [turned(k) for k in range(45)]), "camera")
    assert turn.data["move"] == "rotate" and abs(turn.data["amount"]) == pytest.approx(11, abs=0.5)


def test_only_an_even_pan_has_a_constant_speed_and_no_move_ends_before_it_begins(tmp_path):
    picture = np.hstack([textured(k) for k in (63, 64)])
    for name, way in (("even", lambda k: 5 * k), ("uneven", lambda k: 5 * k + 26 * np.sin(k / 5))):
        frames = [cv2.warpAffine(picture, np.float32([[1, 0, -60 - way(k)], [0, 1, -100]]), (W, H)) for k in range(75)]
        moves = moved(tmp_path / f"{name}.mp4", frames).of("camera")
        pans = [e for e in moves if e.data["move"] == "pan_right"]
        assert pans and all(e.end > e.start for e in moves) and any(e.data["ease"] == "linear" for e in pans) == (name == "even")


def test_a_stretch_without_any_frame_has_no_motion():
    shot = SimpleNamespace(start=0.0, end=60_000.0)
    job = SimpleNamespace(media=SimpleNamespace(frame_ms=40.0), scan=SimpleNamespace(ms=np.arange(250) * 40.0), of=lambda kind: [shot] if kind == "shot" else [])
    assert [(a, b) for _, a, b in motion._spans(job)] == [(0, 30_000)]


@pytest.mark.parametrize("fps", [25, 30])
def test_a_tremble_of_one_pixel_is_no_swaying_at_any_rate(fps):
    path = np.tile(np.eye(3), (4 * fps, 1, 1))
    path[:, 0, 2] = 0.5 * (-1) ** np.arange(4 * fps)
    blank = np.zeros((4 * fps, 640, 480), np.uint8)
    s = SimpleNamespace(path=path, luma=blank, middle=np.array([240, 320, 1.0]), ms=np.arange(4 * fps) * 1000 / fps, frame_ms=1000 / fps, ratio=1, w=480)
    assert motion._rest(s) == {"camera": "still"}


def test_a_strong_shake_that_ends_where_it_began_is_told(tmp_path):
    rng = np.random.default_rng(3)
    off = np.round(rng.uniform(-22, 22, (60, 2)))
    off[0] = off[-1] = 0
    job = moved(tmp_path / "a.mp4", [view(textured(70), 1.2, dx, dy) for dx, dy in off])
    shake = [e for e in job.of("camera") if e.data["move"] == "shake"]
    assert len(shake) == 1 and shake[0].data["amount"] > 10
    assert motion._rest(Stretch(job, 0, 5000)).get("camera") != "still"


def test_a_thing_in_a_shot_too_short_to_see_the_camera_stays_as_a_guess():
    def stands(frames, at):
        ms = np.arange(frames) * 1000 / 30
        shot = type("Shot", (), {"luma": np.zeros((frames, 90, 160), np.uint8), "ms": ms, "frame_ms": 1000 / 30, "h": 90, "w": 160, "ratio": 1, "__len__": lambda _: frames})
        return motion._stands(shot(), motion._event("appear", ms[at], ms[at + 2], 0.9, 16, box=[40, 40, 20, 20]))

    assert stands(20, 12) is True and stands(12, 5) is None


def test_a_sticker_that_pops_in_in_a_short_calm_shot_is_kept_as_a_guess(tmp_path):
    ground = view(textured(81))
    job = moved(tmp_path / "a.mp4", [card(ground, 240, 300) if k >= 6 else ground for k in range(13)])
    (sticker,) = job.of("appear")
    assert "loose" not in sticker.data and sticker.conf == 0.5


@pytest.mark.parametrize("at", [4, 5, 8])
def test_a_change_of_tone_early_in_a_shot_is_told(at):
    class Shot:
        level, ms, frame_ms, h, w, ratio, size = np.where(np.arange(20) < at, 90.0, 120.0), np.arange(20) * 33.3, 33.3, 9, 16, 1.0, (16, 9)
        light, moved, __len__ = lambda *_: None, lambda *_: 0.0, lambda _: 20

    (one,) = motion._light(Shot(), np.arange(20) == at)
    assert one.start == pytest.approx(33.3 * at)


@pytest.mark.parametrize(("fit", "after", "told"), [((0.01, 119), 121.0, []), ((0.5, 0), 60.0, [0.5]), ((0.5, 60), 120.0, [])])
def test_how_bright_a_picture_gets_is_no_matter_of_its_contrast(fit, after, told):
    """Another pattern on the same ground has nothing to do with the one before, yet it is as bright."""

    class Shot:
        level, ms, frame_ms, h, w, ratio, size = np.where(np.arange(20) < 8, 120.0, after), np.arange(20) * 33.3, 33.3, 9, 16, 1.0, (16, 9)
        light, moved, __len__ = lambda _, i, j: fit if j - i > 1 else None, lambda *_: 0.0, lambda _: 20

    assert [e.data["light"] for e in motion._light(Shot(), np.arange(20) == 8)] == told


def test_a_change_of_the_whole_picture_has_the_size_of_the_video(tmp_path):
    path, page = tmp_path / "a.mp4", np.full((946, 438), 230, np.uint8)
    page[100:140, 60:300] = page[300:330, 60:360] = 40
    with av.open(str(path), "w") as box:
        stream = box.add_stream("libx264", rate=30, options={"crf": "18", "threads": "30"})
        stream.width, stream.height, stream.pix_fmt = 438, 946, "yuv420p"
        for k in range(30):
            box.mux(stream.encode(av.VideoFrame.from_ndarray(np.dstack([page if k < 15 else 255 - page] * 3), format="rgb24")))
        box.mux(stream.encode())
    job = Job(path, tmp_path)
    run(job)
    assert [e.data["box"] for e in job.of("change")] == [[0, 0, 438, 946]]


def test_somebody_large_who_ducks_before_a_still_wall_is_no_tilt(tmp_path):
    wall, man = (textured(71)[:H, :W].astype(float) - 120) / 2 + 120, textured(72)

    wide = W * 13 // 20

    def frame(k):  # the knees bend: the head goes down further than the feet
        low = np.clip((k - 20) / 5, 0, 1) - np.clip((k - 33) / 4, 0, 1)
        picture, top = wall.astype(np.uint8), round(H * 0.1 + 90 * low)
        picture[top:, :wide] = cv2.resize(man[H // 10 : H, :wide], (wide, round(H * 0.9 - 30 * low)))[: H - top]
        return picture

    assert not surely(moved(tmp_path / "a.mp4", [frame(k) for k in range(60)]), "camera")


def test_only_what_goes_as_one_was_moved_in_the_edit(tmp_path):
    far, near = textured(73), textured(74)
    way = lambda k: 40 * (1 - (1 - np.clip((k - 8) / 14, 0, 1)) ** 3)

    def shifted(k, depth):
        picture = view(far, 1.3, dy=-way(k))
        picture[H // 2 :] = view(near, 1.3, dy=-way(k) * (1 + depth))[H // 2 :]
        return picture

    (flat,) = moved(tmp_path / "flat.mp4", [shifted(k, 0) for k in range(40)]).of("camera")
    deep = moved(tmp_path / "deep.mp4", [shifted(k, 0.5) for k in range(40)]).of("camera")
    assert flat.data["made_by"] == "edit" and deep and all(e.data.get("made_by") != "edit" for e in deep)


def test_a_card_that_glides_again_and_again_over_a_page_is_followed_each_time_and_is_no_camera(tmp_path):
    page = np.full((H, W), 245, np.uint8)
    page[:40] = 50
    for row in range(5):
        cv2.putText(page, f"Order {1041 + row}", (24, 420 + 40 * row), cv2.FONT_HERSHEY_DUPLEX, 0.6, 60, 1)

    def frame(k):  # it hangs for some frames on its way, rests, and starts again from the left
        u = k % 60
        way = np.clip((u - 10) / 30, 0, 1) if u < 25 else np.clip((max(u - 6, 25) - 10) / 30, 0, 1)
        picture, x = page.copy(), round(20 + 250 * way)
        picture[120:260, x : x + 190] = 110
        cv2.putText(picture, "New order", (x + 20, 200), cv2.FONT_HERSHEY_DUPLEX, 0.9, 250, 2)
        return picture

    job = moved(tmp_path / "a.mp4", [frame(k) for k in range(180)], fps=60)
    assert not job.of("camera")
    runs = [e for e in job.of("move") if e.data["box_to"][0] > 180]
    assert len(runs) == 3 and all(e.data["box_to"][:2] == pytest.approx([270, 120], abs=6) and e.conf > 0.9 for e in runs)


def stacked(k: int, ways: tuple[int, ...]) -> np.ndarray:
    """Dim panels that overlap a little and slide to their places in 18 frames, each landing one frame after the one above it."""
    frame = np.full((H, W), 8, np.uint8)
    for i, way in enumerate(ways):
        x, y = 200 + way * min(18, max(0, 24 + i - k)), 40 + 98 * i
        cv2.rectangle(frame, (x, y), (x + 125, y + 110), 38, -1)
        cv2.rectangle(frame, (x, y), (x + 125, y + 110), 58, 2)
        cv2.putText(frame, "Plan", (x + 12, y + 48), cv2.FONT_HERSHEY_DUPLEX, 1.2, 190, 3)
    return cv2.GaussianBlur(frame, (7, 7), 1.5)


@pytest.mark.parametrize("down", [False, True])
def test_panels_that_slide_over_each_other_are_told_one_by_one_and_are_no_camera(tmp_path, down):
    job = moved(tmp_path / "a.mp4", [cv2.resize(f.T, (W, H)) if down else f for f in (stacked(k, (-8, 8, -8, 8)) for k in range(40))])
    moves = sorted(job.of("move"), key=lambda e: e.data["box_to"][0 if down else 1])
    assert len(moves) == 4 and not job.of("camera")
    for i, move in enumerate(moves):
        assert move.end == pytest.approx((24 + i) * 1000 / 30, abs=34) and move.data["ease"] == "linear"


def test_windows_that_pass_while_the_camera_pans_are_no_panels(tmp_path):
    wall = view(textured(5))
    wide = np.hstack([wall, wall[:, ::-1]])
    for x in (150, 400, 650):
        cv2.rectangle(wide, (x, 150), (x + 110, 420), 235, -1)
    job = moved(tmp_path / "a.mp4", [wide[:, round(300 * ease_out((k - 8) / 20)) :][:, :W].copy() for k in range(40)])
    assert not job.of("move") and [e.data["move"] for e in job.of("camera")] == ["pan_right"]


@pytest.mark.parametrize("ground", [np.full((H, W), 40, np.uint8), view(textured(3))], ids=["page", "photo"])
def test_something_small_on_a_long_steady_way_is_one_move(tmp_path, ground):
    job = moved(tmp_path / "a.mp4", [card(ground, 40 + 400 * np.clip((k - 15) / 180, 0, 1), 320, 30, 30) for k in range(210)])
    (move,) = job.of("move")
    assert move.start == pytest.approx(500, abs=70) and move.end == pytest.approx(6500, abs=70) and move.data["ease"] == "linear"
    assert move.data["box_from"] == pytest.approx([25, 305, 30, 30], abs=5) and move.data["box_to"] == pytest.approx([425, 305, 30, 30], abs=5)
    assert not job.of("appear", "vanish", "change", "camera")


def test_in_film_only_what_may_be_laid_over_it_is_worked_out_and_the_rest_leaves_its_times(tmp_path, monkeypatch):
    from pavfmt.things import sift

    rng, crowd = np.random.default_rng(6), textured(91)

    def frame(k):  # held by hand, somebody passes, and a card pops up at 1 s
        picture = view(crowd, 1.3, 5 * np.sin(k / 4), 4 * np.cos(k / 5)).astype(int) + rng.integers(-6, 7, (H, W))
        picture[380:600, max(0, 9 * k - 90) : 9 * k] = 230 - textured(92)[:220, max(0, 90 - 9 * k) : 90] // 3
        picture = np.clip(picture, 0, 255).astype(np.uint8)
        if k >= 30:
            picture[60:200, 120:360] = 240
            picture[106:130, 168:312] = 40
        return picture

    job = moved(tmp_path / "a.mp4", [frame(k) for k in range(50)])
    shot = motion.Event("picture", "shot", 0, job.media.duration_ms, data={"n": 1, "movement": "much"})
    worked_out, work = [], motion._parts
    monkeypatch.setattr(motion, "_parts", lambda s, tube, *more: worked_out.append(tube) or work(s, tube, *more))
    told = {}
    for name, film in (("all", lambda job: []), ("film", motion._filmed)):
        monkeypatch.setattr(motion, "_filmed", film)
        job.events, worked_out[:] = [motion.Event("picture", "shot", 0, job.media.duration_ms, data=dict(shot.data))], []
        run(job)
        sift(job)
        told[name] = [(e.kind, round(e.start), e.data["box"]) for e in job.of("appear", "vanish", "change", "move")], len(worked_out), [e.data["what"] for e in job.of("gap")]
    assert told["all"][0] == told["film"][0] and len(told["film"][0]) == 1  # the card
    assert told["film"][1] < told["all"][1] and any(what.startswith("small movements") for what in told["film"][2])


@pytest.mark.parametrize("seen", [{"camera": "still"}, {"camera": "drifts"}, {}])
def test_no_camera_movement_is_told_only_where_each_shot_was_judged(monkeypatch, seen):
    shot = motion.Event("picture", "shot", 0, 3000)
    job = SimpleNamespace(events=[shot], absent=[], media=SimpleNamespace(duration_ms=3000), of=lambda *kinds: [e for e in job.events if e.kind in kinds])
    monkeypatch.setattr(motion, "_spans", lambda job: [(shot, 0, 3000)])
    monkeypatch.setattr(motion, "_filmed", lambda job: [])
    monkeypatch.setattr(motion, "_stretch", lambda *_: ([], dict(seen)))
    motion.run(job)
    gaps = [e.data["what"] for e in job.of("gap") if "camera movement" in e.data["what"]]
    assert ("camera movement" in job.absent) == bool(seen) and len(gaps) == (not seen)
