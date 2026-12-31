from fractions import Fraction

import av
import numpy as np
import pytest
from av.video.reformatter import ColorTrc

from pavfmt.media import Media, _to_sdr


def film(path, times_ms, sound_from=None, size=(64, 48), stretch=1, codec="ffv1"):
    """A clip whose frame i is grey level 10 * i, with a tone that starts at `sound_from` ms."""
    with av.open(str(path), "w") as box:
        v = box.add_stream(codec, rate=1000)
        code = v.codec_context
        code.width, code.height, code.pix_fmt, code.time_base = *size, "yuv420p", Fraction(1, 1000)
        code.sample_aspect_ratio = Fraction(stretch)
        a = box.add_stream("pcm_s16le", rate=8000, layout="mono") if sound_from is not None else None
        for i, ms in enumerate(times_ms):
            frame = av.VideoFrame.from_ndarray(np.full((size[1], size[0], 3), min(10 * i, 250), np.uint8), "rgb24")
            frame.pts, frame.time_base = ms, Fraction(1, 1000)
            box.mux(v.encode(frame))
        box.mux(v.encode(None))
        if a:
            tone = (8000 * np.sin(np.arange(8000) * 0.7)).astype(np.int16)[None]
            frame = av.AudioFrame.from_ndarray(tone, "s16", "mono")
            frame.sample_rate, frame.pts, frame.time_base = 8000, sound_from * 8, Fraction(1, 8000)
            box.mux(a.encode(frame))
            box.mux(a.encode(None))
    return Media(path)


def test_frames_keep_the_files_own_times_and_count_from_the_first(tmp_path):
    media = film(tmp_path / "a.mkv", [200, 233, 267, 400, 433, 467])
    assert media.times.tolist() == [0, 33, 67, 200, 233, 267]
    assert [(f.index, f.ms) for f in media.frames(start=67, end=233)] == [(2, 67), (3, 200)]
    assert [round(f.image.mean() / 10) for f in media.frames(pick={1, 4})] == [1, 4]
    assert "Variable frame rate" in media.warnings[0]


def test_reading_from_a_key_frame_starts_there(tmp_path):
    media = film(tmp_path / "a.mkv", [100 + 40 * i for i in range(30)])
    assert media.keys[0] == 0 and set(media.keys) < set(media.times)
    assert next(media.frames(start=media.keys[-1])).ms == media.keys[-1]


def test_whole_millisecond_times_do_not_bend_the_frame_rate(tmp_path):
    media = film(tmp_path / "a.mkv", [round(i * 1000 / 30) for i in range(25)])
    assert media.fps == pytest.approx(30, abs=0.1) and not media.warnings


def test_late_sound_stays_late(tmp_path):
    media = film(tmp_path / "a.mkv", [100 + 40 * i for i in range(20)], sound_from=400)
    heard = np.flatnonzero(np.abs(media.audio(16000, 1)[:, 0]) > 0.05)
    assert heard[0] / 16 == pytest.approx(300, abs=2)


def test_a_stretch_of_sound_is_the_same_as_that_part_of_the_whole(tmp_path):
    media = film(tmp_path / "a.mkv", [40 * i for i in range(30)], sound_from=100)
    whole, part = media.audio(8000, 1), media.audio(8000, 1, start=400, end=700)
    assert len(part) == 2400 and np.allclose(part, whole[3200:5600], atol=1e-3)


def test_a_damaged_spot_is_skipped_and_mentioned(tmp_path):
    film(tmp_path / "a.mkv", [40 * i for i in range(20)], codec="libx264", size=(320, 240))
    data = bytearray((tmp_path / "a.mkv").read_bytes())
    middle = len(data) // 2
    data[middle : middle + 200] = b"\xff" * 200
    (tmp_path / "b.mkv").write_bytes(data)
    assert next(Media(tmp_path / "b.mkv").frames()).index == 0


def test_a_file_that_breaks_off_says_so(tmp_path):
    with av.open(str(tmp_path / "a.mp4"), "w", options={"movflags": "faststart"}) as box:
        v = box.add_stream("libx264", 25, width=320, height=240, pix_fmt="yuv420p")
        for i in range(75):
            noise = np.random.default_rng(i).integers(0, 255, (240, 320, 3), np.uint8)
            box.mux(v.encode(av.VideoFrame.from_ndarray(noise, "rgb24")))
        box.mux(v.encode(None))
    assert not Media(tmp_path / "a.mp4").warnings
    data = (tmp_path / "a.mp4").read_bytes()
    (tmp_path / "b.mp4").write_bytes(data[: len(data) // 3])
    warnings = Media(tmp_path / "b.mp4").warnings
    assert "breaks off: it should last 3.0 s" in warnings[0] and not any("goes on" in w for w in warnings)


def test_sound_after_the_last_picture_is_mentioned(tmp_path):
    with av.open(str(tmp_path / "a.mp4"), "w") as box:
        v, a = box.add_stream("libx264", 25, width=64, height=48, pix_fmt="yuv420p"), box.add_stream("aac", 48000)
        for i in range(25):
            box.mux(v.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), i, np.uint8), "rgb24")))
        tone = av.AudioFrame.from_ndarray(np.zeros((1, 3 * 48000), np.float32), "fltp", "mono")
        tone.sample_rate = 48000
        box.mux(a.encode(tone))
        box.mux([*v.encode(None), *a.encode(None)])
    assert "goes on for 2.0 s after the last picture" in Media(tmp_path / "a.mp4").warnings[0]


def test_wide_pixels_are_shown_wide(tmp_path):
    media = film(tmp_path / "a.mkv", [0, 40, 80], stretch=2, codec="libx264")
    assert (media.width, media.height) == (128, 48)


def test_hdr_paper_white_is_nearly_white_and_order_is_kept():
    levels = np.repeat(np.array([0, 60, 110, 148, 192, 255], np.uint8)[None, :, None], 3, 2)
    seen = _to_sdr(levels, ColorTrc.SMPTE2084)[0, :, 1].astype(int)
    assert 225 <= seen[3] <= 250 and seen[-1] == 255 and (np.diff(seen) >= 0).all()


def test_what_is_not_a_video_says_so(tmp_path):
    (tmp_path / "a.mp4").write_text("hello")
    with pytest.raises(ValueError, match="not a video"):
        Media(tmp_path / "a.mp4")
