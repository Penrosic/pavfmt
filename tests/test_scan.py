import av
import cv2
import numpy as np
import pytest

from pavfmt.media import Media
from pavfmt.scan import Scan

W, H = 480, 640


def textured(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    picture = sum(cv2.resize(rng.normal(size=(900 >> k, 700 >> k)), (700, 900)) * 1.6**k for k in range(2, 7))
    return np.clip((picture - picture.mean()) / picture.std() * 45 + 120, 0, 255).astype(np.uint8)


def save(path, frames, fps=30):
    with av.open(str(path), "w") as box:
        stream = box.add_stream("libx264", rate=fps, options={"crf": "20"})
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


def test_window_is_the_same_from_memory_and_from_the_file(tmp_path):
    scan = Scan(save(tmp_path / "a.mp4", [view(textured(5), dx=k) for k in range(20)]))
    held = scan.window(100, 401)
    scan.small = None
    again = scan.window(100, 401)
    assert list(held[0]) == list(again[0]) == list(range(3, 13)) and held[3] == again[3]
    assert (held[2] == again[2]).all()
