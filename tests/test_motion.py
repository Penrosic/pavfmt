from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from pavfmt.core import Job
from pavfmt.motion import fit_ease, run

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
        stream = box.add_stream("libx264", rate=fps, options={"crf": "18"})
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


def test_a_card_slides_in_and_lands_on_time(tmp_path):
    ground = view(textured(1))
    frames = [card(ground, -80 + 320 * ease_out((k - 10) / 18), 300) if k > 10 else ground for k in range(45)]
    job = moved(tmp_path / "a.mp4", frames)
    move, seen = job.of("move")[0], job.of("appear")[0]
    assert len(job.of("move")) == 1 and move.data["ease"] == "out"
    assert move.end == pytest.approx(28 / 30 * 1000, abs=34)
    assert move.data["box_to"] == pytest.approx([180, 260, 120, 80], abs=6)
    assert seen.data["style"] == "slide" and not job.of("camera", "vanish")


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
    assert not job.events


def test_overlapping_dim_panels_land_separately(tmp_path):
    def screen(i):
        image = np.full((H, W), 8, np.uint8)
        for k in range(4):
            y = 40 + 98 * k
            x = 200 + (1 if k % 2 else -1) * 8 * min(18, max(0, 24 + k - i))
            cv2.rectangle(image, (x, y), (x + 125, y + 110), 38, -1)
            cv2.rectangle(image, (x, y), (x + 125, y + 110), 58, 2)
        return cv2.GaussianBlur(image, (7, 7), 1.5)

    job = moved(tmp_path / "panels.mp4", [screen(i) for i in range(40)])
    moves = sorted(job.of("move"), key=lambda e: e.data["box_to"][1])
    assert len(moves) == 4
    for k, move in enumerate(moves):
        assert abs(move.end * 0.03 - (24 + k)) <= 1
        assert move.data["box_to"][:2] == pytest.approx([200, 40 + k * 98], abs=8)
