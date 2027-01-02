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
