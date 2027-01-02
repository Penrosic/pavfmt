import warnings
from fractions import Fraction
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from pavfmt.film import film
from pavfmt.media import Media
from pavfmt.scan import Scan

W, H = 480, 640


def textured(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    picture = sum(cv2.resize(rng.normal(size=(900 >> k, 700 >> k)), (700, 900)) * 1.6**k for k in range(2, 7))
    return np.clip((picture - picture.mean()) / picture.std() * 45 + 120, 0, 255).astype(np.uint8)


def save(path, frames, fps=30):
    with av.open(str(path), "w") as box:
        stream = box.add_stream("libx264", rate=fps, options={"crf": "20", "threads": "30"})  # else every number of processors makes another clip
        stream.width, stream.height, stream.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        for picture in frames:
            box.mux(stream.encode(av.VideoFrame.from_ndarray(np.dstack([picture] * 3), format="rgb24")))
        box.mux(stream.encode())
    return Media(path)


def view(picture, scale=1.0, dx=0.0, dy=0.0):
    move = np.array([[scale, 0, W / 2 - scale * 350 + dx], [0, scale, H / 2 - scale * 450 + dy]])
    return cv2.warpAffine(picture, move, (W, H), flags=cv2.INTER_LINEAR)


def test_slow_zoom_under_a_caption_adds_up(tmp_path):
    picture = textured(1)
    frames = [view(picture, 1 + 0.05 * k / 60) for k in range(61)]
    for frame in frames:
        cv2.putText(frame, "CAPTION", (60, 400), cv2.FONT_HERSHEY_DUPLEX, 2.5, 255, 8)
    scan = Scan(save(tmp_path / "a.mp4", frames))
    assert np.exp(scan.step[:, 2].sum()) == pytest.approx(1.05, abs=0.004)
    assert np.abs(scan.step[:, :2].sum(0)).max() < 2
    assert scan.trust[1:].min() > 0.7


def test_every_step_of_a_slow_zoom_is_seen_in_a_pale_picture(tmp_path):
    pale = (textured(2) / 4 + 90).astype(np.uint8)
    scan = Scan(save(tmp_path / "a.mp4", [view(pale, 1 + 0.06 * k / 59) for k in range(60)]))
    assert np.exp(scan.step[:, 2].sum()) == pytest.approx(1.06, abs=0.004)
    assert (scan.step[1:, 2] > 0).mean() > 0.9


def test_pan_is_in_source_pixels_and_copies_are_found(tmp_path):
    picture = textured(2)
    frames = [view(picture, dx=3 * (k - k // 5)) for k in range(50)]
    scan = Scan(save(tmp_path / "a.mp4", frames))
    assert scan.step[:, 0].sum() == pytest.approx(3 * (49 - 9), abs=2)
    assert list(np.flatnonzero(scan.repeat)) == list(range(5, 50, 5))


def test_cut_breaks_trust_and_window_gives_back_the_frames(tmp_path):
    frames = [view(textured(3))] * 10 + [view(textured(4))] * 10
    scan = Scan(save(tmp_path / "a.mp4", frames))
    assert scan.trust[10] < 0.3 < 0.9 < scan.trust[11:].min()
    index, ms, luma, ratio = scan.window(200, 400, short=240)
    assert list(index) == [6, 7, 8, 9, 10, 11] and luma.shape == (6, 320, 240) and ratio == 2


def test_window_is_the_same_from_memory_and_from_the_file(tmp_path, monkeypatch):
    media = save(tmp_path / "a.mp4", [view(textured(5), dx=k) for k in range(20)])
    held = Scan(media).window(100, 401)
    monkeypatch.setattr("pavfmt.scan.KEEP", 1000)  # too long to keep
    long = Scan(media)
    again = long.window(100, 401)
    assert long.small is None
    assert list(held[0]) == list(again[0]) == list(range(3, 13)) and held[3] == again[3]
    assert (held[2] == again[2]).all()


@pytest.mark.parametrize("size", [(180, 320), (320, 180), (270, 480), (96, 128)])
def test_small_videos_are_read_at_their_own_size(tmp_path, size):
    frames = [cv2.resize(view(textured(6), dx=6 * k), size, interpolation=cv2.INTER_AREA) for k in range(20)]
    scan = Scan(save(tmp_path / "a.mp4", frames))
    assert scan.window(0, 200)[2].shape == (6, size[1], size[0]) and scan.window(0, 200)[3] == 1
    assert scan.step[:, 0].sum() == pytest.approx(6 * 19 * size[0] / W, rel=0.06)


def test_a_zoom_is_seen_in_a_96_pixel_video(tmp_path):
    frames = [cv2.resize(view(textured(7), 1 + 0.12 * k / 59), (96, 128), interpolation=cv2.INTER_AREA) for k in range(60)]
    assert np.exp(Scan(save(tmp_path / "a.mp4", frames)).step[:, 2].sum()) == pytest.approx(1.12, abs=0.015)


def test_a_quick_zoom_on_fine_print_is_measured_whole(tmp_path):
    page = np.full((900, 700), 240, np.uint8)
    for k in range(48):
        cv2.putText(page, "the quick brown fox jumps over it 0123456789"[k % 9 :], (10, 20 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 40, 1, cv2.LINE_AA)
    scan = Scan(save(tmp_path / "a.mp4", [view(page, 1.1 * 1.013**k) for k in range(20)]))
    assert np.exp(scan.step[:, 2].sum()) == pytest.approx(1.013**19, abs=0.01)


def test_a_whip_too_quick_to_track_is_measured(tmp_path):
    wide = np.hstack([textured(k) for k in (9, 10, 11)])
    frames = [wide[100 : 100 + H, x : x + W] for x in (0, 0, 0, 60, 170, 330, 530, 720, 850, 920, 940, 940)]
    assert -Scan(save(tmp_path / "a.mp4", frames)).step[:, 0].sum() == pytest.approx(940, rel=0.06)


def test_something_sliding_along_upright_stripes_is_not_the_camera(tmp_path):
    stripes = np.tile(np.repeat(np.array([40, 200, 90, 160, 60, 230, 120, 180], np.uint8), 60), (H, 1))
    frames = [stripes.copy() for _ in range(30)]
    for k, frame in enumerate(frames):
        frame[100 + 8 * k : 160 + 8 * k, 200:280] = textured(8)[:60, :80]
    assert np.abs(Scan(save(tmp_path / "a.mp4", frames)).step[:, :2].sum(0)).max() < 12


def test_frames_that_cannot_be_read_repeat_a_neighbour_and_are_told(tmp_path):
    media = save(tmp_path / "a.mp4", [view(textured(1), dx=4 * k) for k in range(30)])
    whole = media.frames
    media.frames = lambda *a, **k: (f for f in whole(*a, **k) if f.index not in (0, 1, 20, 21))
    scan = Scan(media)
    assert (scan.luma[0] == scan.luma[2]).all() and (scan.luma[21] == scan.luma[19]).all() and scan.luma[0].any()
    assert "4 of 30 frames cannot be read: 0.00-0.07, 0.67-0.73 s." in media.warnings[-1]
    media.warnings, media.damaged, media.frames = [], True, whole
    Scan(media)
    assert len(media.warnings) == 1 and "No frame is missing" in media.warnings[0]


def test_a_picture_of_a_few_pixels_is_refused_and_a_small_one_is_not(tmp_path):
    with pytest.raises(ValueError, match="2x2 pixels are too few"):
        Scan(save(tmp_path / "a.mp4", [np.full((2, 2), k, np.uint8) for k in range(3)]))
    assert Scan(save(tmp_path / "b.mp4", [np.full((10, 12), 20 * k, np.uint8) for k in range(3)])).change[1] > 10


def test_two_corners_lost_far_apart_leave_no_hole_to_measure(monkeypatch):
    points = np.float32([[0, 0], [100, 100], *([k, 95] for k in range(1, 7))])  # none of the others lies between the two
    found = np.uint8([[0], [0], *[[1]] * 6])
    monkeypatch.setattr("pavfmt.scan._View", lambda image, size: SimpleNamespace(points=points))
    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", lambda *_, **__: (points, found, None))
    frame = np.zeros((200, 200), np.uint8)
    seen = SimpleNamespace(ms=np.arange(3) * 40.0, luma=np.zeros((3, 20, 20), np.uint8), window=lambda *_: (None, None, [frame, frame]))
    with warnings.catch_warnings(action="error"):
        assert Scan.lost(seen, 1) == pytest.approx((0.25, 0.4, 0))


@pytest.mark.parametrize("name", ["new.mp4", "new.mov", "new.mkv"])
def test_a_new_video_is_written_without_a_warning(tmp_path, name):
    media = save(tmp_path / "a.mp4", [view(textured(1))] * 12)
    with warnings.catch_warnings(action="error"):
        film(media, Fraction(30), [(0, 12)], iter([None]), tmp_path / name)
    assert len(Media(tmp_path / name).times) == 12
