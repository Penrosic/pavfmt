from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from test_motion import H, W, ease_out, moved, textured, view

from pavfmt import ground, motion

WALL = cv2.GaussianBlur(textured(81)[:H, :W], (0, 0), 3) // 3 + 90  # little to hold on to


def told(job) -> list[str]:
    return [e.data["move"] for e in job.of("camera")]


def passing(k: int) -> np.ndarray:
    """Something with much detail drives past a wall and fills most of the picture."""
    picture, x = WALL.copy(), round(-380 + 22 * k)
    a, b = max(0, x), min(W, x + 380)
    if a < b:
        picture[120:560, a:b] = textured(82)[100:540, a - x : b - x]
    return picture


def nodding(k: int) -> np.ndarray:
    """Somebody near a camera on a stand, never quite at rest."""
    picture, x, y = WALL.copy(), round(70 + 9 * np.sin(k / 5)), round(150 + 7 * np.sin(k / 7))
    picture[y : y + 400, x : x + 330] = textured(83)[100:500, 100:430]
    return picture


def test_what_drives_past_a_wall_is_no_camera_move(tmp_path):
    job = moved(tmp_path / "a.mp4", [passing(k) for k in range(40)])
    assert told(job) == []


def test_a_camera_on_a_stand_is_still_whoever_moves_before_it(tmp_path):
    job = moved(tmp_path / "a.mp4", [nodding(k) for k in range(50)])
    s = motion.Stretch(job, 0, 2000)
    s.settle()
    assert told(job) == [] and motion._rest(s)["camera"] == "still"


def test_equal_zooms_to_and_fro_are_each_told(tmp_path):
    picture, stand, go = textured(84), 12, 10
    size = [1.0] * stand
    for way in (1, -1, 1, -1):
        low = size[-1]
        size += [low + way * 0.5 * ease_out((k + 1) / go) for k in range(go)] + [low + way * 0.5] * stand
    job = moved(tmp_path / "a.mp4", [view(picture, z) for z in size])
    assert told(job) == ["zoom_in", "zoom_out", "zoom_in", "zoom_out"]
    assert [e.data["amount"] for e in job.of("camera")] == pytest.approx([1.5] * 4, abs=0.05)


def test_a_camera_that_follows_somebody_pans_though_he_stays_in_the_middle(tmp_path):
    wide, man = np.hstack([textured(85), textured(86)]), textured(87)

    def frame(k):
        x = 14 * k
        picture = wide[:H, x : x + W].copy()
        picture[200:520, 170:310] = man[200:520, 100:240]
        return picture

    assert told(moved(tmp_path / "a.mp4", [frame(k) for k in range(40)])) == ["pan_right"]


def test_a_card_that_lies_on_a_picture_has_no_vote_on_where_the_picture_goes():
    def frame(size):
        picture = view(textured(88), size)
        picture[110:530, 60:420] = 235
        for row in range(9):
            cv2.putText(picture, f"Setting {row} is on", (80, 150 + 42 * row), cv2.FONT_HERSHEY_DUPLEX, 1, 40, 2)
        return cv2.resize(picture, (270, 360), interpolation=cv2.INTER_AREA)

    box, grows = (0, 360, 0, 270), np.array([0, 0, np.log(1.04), 0])
    one, two = frame(1.0), frame(1.04)
    step, goes, held, *_, depth, _ = ground.look(one, two, ground.corners(one, box), grows, box)
    assert np.abs(step[:2]).max() < 0.3 and step[2] == pytest.approx(grows[2], abs=0.002)
    assert goes > 0.7 and held == 0 and depth < 0.1  # 0.5 when the card votes too
    step, goes, held, *_ = ground.look(one, one, ground.corners(one, box), grows, box)
    assert np.abs(step[:2]).max() < 0.1 and abs(step[2]) < 0.001  # nothing moves, whatever is said


def street(k: int) -> np.ndarray:
    """A camera that turns to the right and down while it walks: the houses far away go by slowly, the stalls near it fast, nothing stands still."""
    far, mid, close = (np.hstack([textured(seed), textured(seed + 1)]) for seed in (93, 95, 97))
    picture, way = np.empty((H, W), np.uint8), 7 * k
    for rows, strip, speed in ((slice(0, 210), far, 0.45), (slice(210, 430), mid, 0.7), (slice(430, H), close, 1)):
        x = round(way * speed)
        picture[rows] = strip[rows.start + x * 7 // 10 : rows.stop + x * 7 // 10, x : x + W]
    return picture


def test_a_turn_past_near_and_far_things_is_told_as_a_guess_and_never_vanishes(tmp_path):
    job = moved(tmp_path / "a.mp4", [street(k) for k in range(40)])
    told = {e.data["move"]: e for e in job.of("camera")}
    assert {"pan_right", "tilt_down"} <= told.keys() and all(e.conf < 0.6 and e.start < 300 and e.end > 1000 for e in told.values())


def test_two_witnesses_make_a_move_sure_and_one_alone_does_not():
    event = lambda move, a, b, conf: motion._event("camera", a, b, conf, 50, move=move, amount=200.0)
    s = SimpleNamespace(ms=np.arange(60) * 40.0, looks=[], size=(1920, 1080), w=480, h=270, ratio=4.0)
    path = np.column_stack([np.arange(60.0), np.zeros(60)])
    both, alone, seen_first = event("pan_right", 0, 1000, 0.7), event("tilt_up", 1200, 1800, 0.9), event("pan_left", 1900, 2300, 0.5)
    told = motion._agreed(s, [event("pan_right", 60, 1100, 0.5), seen_first], [both, alone], path)
    assert [(e.data["move"], e.conf >= 0.6) for e in told] == [("pan_right", True), ("tilt_up", False), ("pan_left", False)]


def test_what_the_ground_saw_standing_is_not_brought_back_by_the_first_witness():
    s = SimpleNamespace(ms=np.arange(60) * 40.0, size=(1920, 1080), w=480, h=270, ratio=4.0)
    path = np.column_stack([np.arange(60.0), np.zeros(60)])
    look = lambda rests: ground.Look(0, 59, 2360.0, np.zeros(4), 0.6, 0.0, rests, 1.0, 0.0, 0.0, np.zeros((0, 4)))
    passes = [motion._event("camera", 0, 1000, 0.5, 50, move="pan_left", amount=300.0)]
    for rests, told in ((0.6, 0), (0.0, 1)):
        s.looks = [look(rests)]
        s.looks[0].step = np.array([40.0, 0, 0, 0])
        assert len(motion._agreed(s, list(passes), [], path)) == told


class Frames(SimpleNamespace):
    def __len__(self):
        return len(self.ms)


def test_a_view_that_looks_to_and_fro_is_no_hand_that_sways():
    """As on a playing field: every turn is as large as the others, and none is a tremble."""
    s = Frames(ms=np.arange(160) * 40.0, w=480, h=270, moved=lambda a, b: 999)
    frames = np.arange(160)

    def told(size, wild=False):
        line = size * np.clip(np.abs((frames % 40) - 20) / 10 - 0.5, 0, 1)
        swings = np.abs(np.diff(line[motion._turns(line, 2)]))
        return motion._ways(s, "x", line, swings, 24.0, wild, True)

    assert len(told(150)) >= 6 and told(40) == []
    assert len(told(150, wild=True)) >= 6 and told(40, wild=True) == []  # also where a jerk was seen
    away = 2.0 * frames  # slowly out of the picture, no stroke of it large enough
    assert motion._ways(s, "zoom", away, np.zeros(1), 24.0, True, True) == [(0, 159)]
