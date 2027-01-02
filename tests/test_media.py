import re
from fractions import Fraction
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest
from av.video.reformatter import ColorTrc, Colorspace

from pavfmt.media import Media, _to_sdr, _turn, early
from pavfmt.scan import Scan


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


def test_groups_without_a_wanted_frame_are_not_decoded(tmp_path):
    media = film(tmp_path / "a.mkv", [40 * i for i in range(60)])
    whole, decoded, read = [f.image for f in media.frames()], [], media._decoded
    media._decoded = lambda *a: (decoded.append(f.pts) or f for f in read(*a))
    first, last = media.frames(pick={1: {None}, 50: {8, None}})
    assert (first.index, last.index) == (1, 50) and (first.image[None] == whole[1]).all() and (last.image[None] == whole[50]).all()
    assert last.image[8].shape[1] == 8 and len(decoded) < 30
    assert [f.index for f in media.frames(start=100, end=1000, pick={1, 5, 24, 25})] == [5, 24]


def test_frames_made_early_come_in_order_and_fail_where_they_would(tmp_path):
    media, made = film(tmp_path / "a.mkv", [40 * i for i in range(9)]), []

    def noted():
        for f in media.frames():
            made.append(f.index)
            yield f
        raise OSError("gone")

    seen = []
    with pytest.raises(OSError, match="gone"):
        for f in early(noted()):
            seen.append(f.index)
            assert len(made) <= len(seen) + 1
    assert seen == list(range(9))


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


def heard(path, sound):
    """What is read back from a clip that holds `sound`, float32 (n, channels) at 48 kHz."""
    with av.open(str(path), "w") as box:
        v, a = box.add_stream("ffv1", 10, width=16, height=16, pix_fmt="yuv420p"), box.add_stream("pcm_f32le", 48000, layout=("mono", "stereo")[sound.shape[1] - 1])
        for _ in range(len(sound) // 4800):
            box.mux(v.encode(av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), np.uint8), "rgb24")))
        frame = av.AudioFrame.from_ndarray(sound.astype(np.float32).reshape(1, -1), "flt", ("mono", "stereo")[sound.shape[1] - 1])
        frame.sample_rate = 48000
        box.mux([*a.encode(frame), *v.encode(None), *a.encode(None)])
    return Media(path)


def strength(sound, hz, rate):
    return 2 * abs(np.mean(sound * np.exp(-2j * np.pi * hz * np.arange(len(sound)) / rate)))


def test_a_voice_in_opposite_phase_is_kept_and_so_is_the_music(tmp_path):
    t = np.arange(4 * 48000) / 48000
    voice, music = 0.1 * np.sin(2 * np.pi * 700 * t) * (t > 2), 0.2 * np.sin(2 * np.pi * 200 * t)
    media = heard(tmp_path / "a.mkv", np.stack([music + voice, music - voice], 1))
    for rate, sound, whole in ((48000, media.audio(48000, 2).mean(1), 1), (16000, media.audio(16000, 1)[:, 0], 2**0.5)):
        late = sound[round(2.5 * rate) : round(3.5 * rate)]
        assert strength(late, 700, rate) == pytest.approx(0.1 * whole, rel=0.03)
        assert strength(late, 200, rate) == pytest.approx(0.2 * whole, rel=0.03)
    assert strength(media.audio(48000, 2, mend=False).mean(1), 700, 48000) < 0.001  # as one loudspeaker plays the file


def test_ordinary_stereo_is_not_touched(tmp_path):
    rng = np.random.default_rng(0)
    left, right, middle = 0.1 * rng.standard_normal((3, 2 * 48000)).astype(np.float32)
    sound = np.stack([left + middle, right + middle], 1)
    assert np.array_equal(heard(tmp_path / "a.mkv", sound).audio(48000, 2), sound)


def test_one_channel_plays_on_both_sides_at_its_own_level(tmp_path):
    sound = 0.5 * np.sin(np.arange(48000) * 0.1)[:, None].astype(np.float32)
    assert np.array_equal(heard(tmp_path / "a.mkv", sound).audio(48000, 2), np.repeat(sound, 2, 1))


def test_damaged_sound_is_silent_where_it_was_and_says_when(tmp_path):
    with av.open(str(recording(tmp_path / "a.ts", [(500, 2)]))) as whole, av.open(str(tmp_path / "b.mkv"), "w") as box:
        into = {s.index: box.add_stream_from_template(s) for s in whole.streams}
        for p in whole.demux():
            if p.dts is None:
                continue
            if p.stream.type == "audio" and 0.8 < float(p.pts * p.time_base) - 0.08 < 1.2:  # the picture starts at 0.08
                bad = av.Packet(bytes(p.size))
                bad.pts, bad.dts, bad.duration, bad.time_base = p.pts, p.dts, p.duration, p.time_base
                p, bad.stream = bad, into[p.stream.index]
            else:
                p.stream = into[p.stream.index]
            box.mux(p)
    media = Media(tmp_path / "b.mkv")
    sound = media.audio(48000, 1)[:, 0]
    assert not sound[int(0.9 * 48000) : int(1.1 * 48000)].any() and strength(sound[int(1.3 * 48000) : int(1.8 * 48000)], 500, 48000) > 0.4
    media.audio(16000, 1)
    said = [w for w in media.warnings if "sound is missing" in w]
    assert len(said) == 1 and re.search(r"at 0\.[78]\d-1\.[12]\d s", said[0])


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


def recording(path, tones, greys=range(0, 250, 10), size=(64, 48), codec="libx264", begin=(0, 0), **how):
    """A 25 fps clip whose frame i is `greys[i]`, with one sound track at 8 kHz for each entry of `tones`: (Hz or 0, seconds).

    `begin` is when the picture and the sound start, in ms.
    """
    with av.open(str(path), "w") as box:
        v = box.add_stream(codec, 25, width=size[0], height=size[1], pix_fmt="yuv420p", **how)
        tracks = [box.add_stream("mp2" if path.suffix == ".ts" else "pcm_s16le", 48000, layout="mono") for _ in tones]
        for i, grey in enumerate(greys):
            frame = av.VideoFrame.from_ndarray(np.full((size[1], size[0], 3), grey, np.uint8), "rgb24")
            frame.pts, frame.time_base = round(begin[0] / 40) + i, Fraction(1, 25)
            box.mux(v.encode(frame))
        box.mux(v.encode(None))
        for track, (hz, seconds) in zip(tracks, tones):
            sound = (16000 * np.sin(2 * np.pi * hz * np.arange(round(48000 * seconds)) / 48000)).astype(np.int16)
            for at in range(0, len(sound), 1152):
                part = av.AudioFrame.from_ndarray(sound[None, at : at + 1152], "s16", "mono")
                part.sample_rate, part.pts, part.time_base = 48000, begin[1] * 48 + at, Fraction(1, 48000)
                box.mux(track.encode(part))
            box.mux(track.encode(None))
    return path


def greys(media, *span, **how):
    return [(f.index, round(float(f.image.mean()) / 10)) for f in media.frames(*span, **how)]


def test_the_last_frame_stays_while_the_sound_goes_on(tmp_path):
    media = Media(recording(tmp_path / "a.mkv", [(500, 3)]))
    assert media.duration_ms == pytest.approx(3000, abs=30) and media.times[-1] == 960
    assert strength(media.audio(48000, 1, 2000, 2900)[:, 0], 500, 48000) > 0.4
    assert "ends at 1.00 s and the sound goes on to 3.0" in media.warnings[0]


def test_sound_before_the_picture_is_kept(tmp_path):
    media = Media(recording(tmp_path / "a.mkv", [(500, 1)], begin=(800, 0)))
    assert media.times[:3].tolist() == [0, 840, 880] and "0.80 s before the picture" in media.warnings[0]
    assert greys(media, 0, 900) == [(0, 0), (1, 1), (2, 2)] and strength(media.audio(48000, 1, 100, 700)[:, 0], 500, 48000) > 0.4


def test_a_hole_in_the_sound_does_not_move_what_comes_after(tmp_path):
    with av.open(str(tmp_path / "a.mkv"), "w") as box:
        v, a = box.add_stream("ffv1", 25, width=16, height=16, pix_fmt="yuv420p"), box.add_stream("pcm_s16le", 8000, layout="mono")
        for _ in range(50):
            box.mux(v.encode(av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), np.uint8), "rgb24")))
        for at in [*range(0, 4000, 400), *range(8000, 12000, 400)]:
            part = av.AudioFrame.from_ndarray(np.full((1, 400), 9000 if at == 8000 else 0, np.int16), "s16", "mono")
            part.sample_rate, part.pts, part.time_base = 8000, at, Fraction(1, 8000)
            box.mux(a.encode(part))
        box.mux([*v.encode(None), *a.encode(None)])
    media = Media(tmp_path / "a.mkv")
    loud = np.flatnonzero(np.abs(media.audio(16000, 1)[:, 0]) > 0.1) / 16
    assert "missing or damaged at 0.50-1.00 s" in media.warnings[-1]
    assert loud[0] == pytest.approx(1000, abs=2) and loud[-1] == pytest.approx(1050, abs=2)


def test_long_sound_is_kept_in_a_file_and_is_the_same(tmp_path, monkeypatch):
    found = Media(recording(tmp_path / "a.mkv", [(500, 1)])).audio(48000, 2)
    monkeypatch.setattr("pavfmt.media.LARGE", 1000)
    kept = Media(tmp_path / "a.mkv").audio(48000, 2)
    assert isinstance(kept.base.base, np.memmap) and np.array_equal(kept, found) and found.any()


def test_a_recorder_whose_clock_runs_late_has_no_holes(tmp_path):
    with av.open(str(tmp_path / "a.mkv"), "w") as box:
        v, a = box.add_stream("ffv1", 25, width=16, height=16, pix_fmt="yuv420p"), box.add_stream("pcm_s16le", 8000, layout="mono")
        for _ in range(100):
            box.mux(v.encode(av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), np.uint8), "rgb24")))
        for i in range(78):  # 50 ms of sound every 51 ms, a click at the start of the last
            part = av.AudioFrame.from_ndarray(np.full((1, 400), 9000 if i == 77 else 0, np.int16), "s16", "mono")
            part.sample_rate, part.pts, part.time_base = 8000, i * 408, Fraction(1, 8000)
            box.mux(a.encode(part))
        box.mux([*v.encode(None), *a.encode(None)])
    media = Media(tmp_path / "a.mkv")
    loud = np.flatnonzero(np.abs(media.audio(16000, 1)[:, 0]) > 0.1) / 16
    assert loud[0] == pytest.approx(77 * 51, abs=31) and not media.warnings


def test_a_silent_first_sound_track_is_passed_over(tmp_path):
    path = recording(tmp_path / "a.mkv", [(0, 1), (500, 1)])
    media = Media(path)
    assert media.track == 2 and media.audio(8000, 1).any() and "track 2 was measured, because" in media.warnings[0]
    assert not Media(path, 1).audio(8000, 1).any()
    for number in (0, 3):
        with pytest.raises(ValueError, match=f"no sound track {number}, it has 2"):
            Media(path, number)
    with pytest.raises(ValueError, match="no sound track 1, it has 0"):
        Media(recording(tmp_path / "b.mkv", []), 1)


def test_recordings_stuck_together_keep_one_clock_and_one_size(tmp_path):
    one = recording(tmp_path / "1.ts", [(500, 1)], [50] * 25).read_bytes()
    two = recording(tmp_path / "2.ts", [(500, 1)], [200] * 25, size=(96, 48)).read_bytes()
    (tmp_path / "a.ts").write_bytes(one + two)
    media = Media(tmp_path / "a.ts")
    assert len(media.times) == 50 and np.allclose(np.diff(media.times), 40, atol=5)
    seen = list(media.frames())
    assert [f.index for f in seen] == list(range(50)) and {f.image.shape for f in seen} == {(48, 64, 3)}
    assert seen[30].image[24].mean() > 190 and seen[30].image[1].mean() < 5  # the wider picture is fitted in, with bars
    assert any("from 64x48 to 96x48" in w for w in media.warnings)


@pytest.mark.parametrize("name, how", [("a.ts", {}), ("a.mp4", {}), ("a.mp4", {"options": {"x264-params": "intra-refresh=1:keyint=8"}}), ("a.avi", {})])
def test_reading_from_the_middle_gives_the_same_frames(tmp_path, name, how):
    path = recording(tmp_path / name, [], [5 * i for i in range(50)], **{"options": {"x264-params": "keyint=10:bframes=3:b-adapt=0"}} | how)
    media = Media(path)
    whole = greys(media)
    assert [i for i, _ in whole] == list(range(50)) and all(abs(g - i / 2) <= 1 for i, g in whole)
    for start in (media.times[10], media.times[27], media.times[45]):
        assert greys(media, start - 0.01) == [f for f in whole if media.times[f[0]] >= start - 0.01]


def test_a_stream_that_begins_between_key_frames_starts_with_the_first_whole_picture(tmp_path):
    data = recording(tmp_path / "1.ts", [], [5 * i for i in range(50)], options={"x264-params": "keyint=20:scenecut=0:bframes=0"}).read_bytes()
    (tmp_path / "a.ts").write_bytes(data[len(data) // 4 // 188 * 188 :])
    media = Media(tmp_path / "a.ts")
    assert greys(media)[0] == (0, 10) and len(media.times) == 30


def test_uneven_gaps_still_give_a_frame_rate(tmp_path):
    assert film(tmp_path / "a.mkv", [0, 10, 110]).frame_ms == pytest.approx(55)


@pytest.mark.parametrize("matrix, shown", [((1, 0, 0, 1), "ab/cd"), ((-1, 0, 0, 1), "ba/dc"), ((-1, 0, 0, -1), "dc/ba"), ((0, 1, -1, 0), "ca/db"), ((0, -1, 1, 0), "bd/ac"), ((0, 1, 1, 0), "ac/bd")])
def test_turned_and_mirrored_pictures_stand_upright(matrix, shown):
    a, b, c, d = matrix
    frame = SimpleNamespace(side_data={"DISPLAYMATRIX": (np.array([a, b, 0, c, d, 0, 0, 0, 16384], np.int32) << 16).tobytes()})
    turned, across, down = _turn(frame)
    picture = np.array([list("ab"), list("cd")])
    assert "/".join("".join(row) for row in (picture.T if turned else picture)[::down, ::across]) == shown


@pytest.mark.parametrize("matrix", [(1, 0, 0, 1), (0, 1, -1, 0), (-1, 0, 0, -1), (0, -1, 1, 0)])
def test_pictures_for_a_new_video_stand_upright_in_the_colours_of_hd(tmp_path, monkeypatch, matrix):
    image = np.zeros((48, 64, 3), np.uint8)
    image[:24, :32], image[:24, 32:], image[24:] = (200, 40, 40), (40, 60, 200), (60, 180, 60)
    with av.open(str(tmp_path / "a.mkv"), "w") as box:
        v = box.add_stream("ffv1", 25, width=64, height=48, pix_fmt="yuv420p")
        box.mux([*v.encode(av.VideoFrame.from_ndarray(image, "rgb24")), *v.encode(None)])
    media = Media(tmp_path / "a.mkv")
    a, b, c, d = matrix
    turned = _turn(SimpleNamespace(side_data={"DISPLAYMATRIX": (np.array([a, b, 0, c, d, 0, 0, 0, 16384], np.int32) << 16).tobytes()}))
    monkeypatch.setattr("pavfmt.media._turn", lambda _: turned)
    media.width, media.height = (media.height, media.width) if turned[0] else (media.width, media.height)
    seen, planes = (next(media.frames(fmt=fmt)).image for fmt in ("rgb24", "yuv420p"))
    back = av.VideoFrame.from_ndarray(planes, "yuv420p").reformat(format="rgb24", src_colorspace=Colorspace.ITU709).to_ndarray()
    assert back.shape == seen.shape and np.abs(back.astype(int) - seen).mean() < 3


def test_wide_pixels_are_shown_wide(tmp_path):
    media = film(tmp_path / "a.mkv", [0, 40, 80], stretch=2, codec="libx264")
    assert (media.width, media.height) == (128, 48)


def test_hdr_paper_white_is_nearly_white_and_order_is_kept():
    levels = np.repeat(np.array([0, 60, 110, 148, 192, 255], np.uint8)[None, :, None], 3, 2)
    seen = _to_sdr(levels, ColorTrc.SMPTE2084)[0, :, 1].astype(int)
    assert 225 <= seen[3] <= 250 and seen[-1] == 255 and (np.diff(seen) >= 0).all()


def test_a_recording_without_a_picture_keeps_the_clock_of_its_sound(tmp_path):
    tone = np.zeros((1, 16000), np.float32)
    tone[0, 8000:] = 0.5 * np.sin(np.arange(8000) * 0.7)
    for name, codec in (("a.wav", "pcm_s16le"), ("a.m4a", "aac")):
        with av.open(str(tmp_path / name), "w") as box:
            stream = box.add_stream(codec, rate=16000, layout="mono")
            resampler = av.AudioResampler(format=stream.codec_context.format, layout="mono", rate=16000)
            frame = av.AudioFrame.from_ndarray(tone, "fltp", "mono")
            frame.sample_rate, frame.pts = 16000, 0
            for part in [*resampler.resample(frame), *resampler.resample(None)]:
                box.mux(stream.encode(part))
            box.mux(stream.encode(None))
        media = Media(tmp_path / name)
        heard = np.flatnonzero(np.abs(media.audio(16000, 1)[:, 0]) > 0.2)
        assert not media.has_picture and abs(media.duration_ms - 1000) < 80 and abs(heard[0] / 16 - 500) < 5, name


def test_what_is_not_a_video_says_what_it_is(tmp_path):
    (tmp_path / "text.mp4").write_text("hello")
    (tmp_path / "empty.mp4").write_bytes(b"")
    whole = recording(tmp_path / "a.mp4", []).read_bytes()
    (tmp_path / "half.mp4").write_bytes(whole[: whole.index(b"moov") - 4])
    assert cv2.imwrite(str(tmp_path / "photo.png"), np.zeros((48, 64, 3), np.uint8))
    for name, why in {"text.mp4": "not a video", "empty.mp4": "empty", "half.mp4": "still being written", "photo.png": "single picture"}.items():
        with pytest.raises(ValueError, match=why):
            Media(tmp_path / name)


def test_a_copy_protected_file_is_refused_as_that(tmp_path):
    lock = {"encryption_scheme": "cenc-aes-ctr", "encryption_key": "76a6c65c5ea762046bd749a2e632ccbb", "encryption_kid": "a7e61c373e219033c21091fa607bf3b8"}
    with av.open(str(tmp_path / "a.mp4"), "w", options=lock) as box:
        v = box.add_stream("libx264", 25, width=64, height=48, pix_fmt="yuv420p")
        for i in range(20):
            box.mux(v.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), 10 * i, np.uint8), "rgb24")))
        box.mux(v.encode(None))
    with pytest.raises(ValueError, match="copy-protected"):
        Media(tmp_path / "a.mp4")


def test_a_file_without_one_whole_picture_is_refused(tmp_path):
    data = bytearray(recording(tmp_path / "a.mp4", [], options={"x264-params": "keyint=50"}).read_bytes())
    at = data.index(b"mdat") + 4
    data[at : data.index(b"moov") - 4] = bytes(data.index(b"moov") - 4 - at)
    (tmp_path / "b.mp4").write_bytes(data)
    with pytest.raises(ValueError, match="none of its pictures"):
        Media(tmp_path / "b.mp4")


@pytest.mark.parametrize(("pixels", "wide"), [("yuv420p", False), ("yuv420p", True), ("yuv444p", False)])
@pytest.mark.parametrize("width", [None, 160, 214])
def test_the_grey_plane_is_the_picture_in_full_range(tmp_path, pixels, wide, width):
    path = tmp_path / "a.mp4"
    grey = np.clip(np.add.outer(np.arange(240) * 0.7, np.arange(320) * 0.4), 0, 255).astype(np.uint8)
    with av.open(str(path), "w") as box:
        stream = box.add_stream("libx264", rate=30, options={"crf": "4"})
        stream.width, stream.height, stream.pix_fmt = 320, 240, pixels
        stream.codec_context.color_range = 2 if wide else 1
        for _ in range(3):
            box.mux(stream.encode(av.VideoFrame.from_ndarray(np.dstack([grey] * 3), "rgb24").reformat(format=pixels, dst_color_range=2 if wide else 1)))
        box.mux(stream.encode())
    seen = next(Media(path).frames(width=width, fmt="gray")).image
    true = cv2.resize(grey, seen.shape[::-1], interpolation=cv2.INTER_AREA).astype(int)
    assert seen.shape == (240 * (width or 320) // 320 // 2 * 2, width or 320) and np.abs(seen - true).mean() < 1.2


@pytest.mark.parametrize(("codec", "name"), [("libx264", "a.mp4"), ("libx264", "a.mkv"), ("libx264", "a.ts"), ("libx265", "a.mp4"), ("libvpx", "a.webm"), ("libvpx-vp9", "a.webm"), ("libsvtav1", "a.mp4"), ("mpeg2video", "a.mpg"), ("mpeg4", "a.avi"), ("libsvtav1", "a.webm"), ("wmv2", "a.wmv"), ("mjpeg", "a.avi"), ("prores_ks", "a.mov")])
def test_picked_frames_are_the_same_and_the_others_are_not_all_decoded(tmp_path, codec, name, monkeypatch):
    ground = np.random.default_rng(1).integers(0, 255, (180, 400, 3), np.uint8)
    with av.open(str(tmp_path / name), "w") as box:
        stream = box.add_stream(codec, rate=30, options={"g": "24"} if codec != "libx265" else {"x265-params": "keyint=24:log-level=none"})
        stream.width, stream.height, stream.pix_fmt = 320, 180, {"prores_ks": "yuv422p10le", "mjpeg": "yuvj420p"}.get(codec, "yuv420p")
        if codec in ("mpeg2video", "mpeg4"):
            stream.codec_context.max_b_frames = 2
        for i in range(70):
            box.mux(stream.encode(av.VideoFrame.from_ndarray(cv2.blur(ground[:, i : i + 320], (5, 5)), "rgb24")))
        box.mux(stream.encode())
    media, wanted = Media(tmp_path / name), {0, 7, 8, 30, 47, 48, 61, 69}
    every = {f.index: f.image for f in media.frames()}
    assert len(every) == 70
    assert [[(f.index, np.array_equal(f.image, every[f.index])) for f in media.frames(pick={i})] for i in range(1, 70, 7)] == [[(i, True)] for i in range(1, 70, 7)]
    out, real = [], Media._decoded
    monkeypatch.setattr(Media, "_decoded", lambda self, *a: (out.append(1) or f for f in real(self, *a)))
    picked = {f.index: f.image for f in media.frames(pick=wanted)}
    assert set(picked) == wanted and all(np.array_equal(picked[i], every[i]) for i in wanted)
    assert codec in ("wmv2", "mjpeg", "mpeg4") or len(out) < 60  # the frames after the last wanted one of a group are left out. Those three files say nothing of their key frames


def test_a_file_that_cannot_be_jumped_in_is_read_once_more_and_not_for_every_group(tmp_path, monkeypatch):
    media = Media(recording(tmp_path / "a.mp4", [], range(0, 250, 2), options={"x264-params": "keyint=20:scenecut=0"}))
    out, real = [], Media._decoded
    monkeypatch.setattr(Media, "_decoded", lambda self, *a: (out.append(1) or f for f in real(self, *a)))
    monkeypatch.setattr(Media, "_after", lambda *_: None)
    wanted = set(range(0, len(media.times), 20))
    assert len(wanted) > 4 and {f.index for f in media.frames(pick=wanted)} == wanted and len(out) < 1.5 * len(media.times)


@pytest.mark.parametrize("times", [[0] * 30, [0] * 20 + [40] * 10])
def test_frames_that_all_carry_one_time_are_counted(tmp_path, times):
    media = film(tmp_path / "a.mkv", times)
    assert len(media.times) == 30 and [f.index for f in media.frames()] == list(range(30))
    assert media.fps == 25 and "evenly spaced, 25 a second" in media.warnings[0]
    assert [round(f.image.mean() / 10) for f in media.frames(pick={3, 9})] == [3, 9] and Scan(media).luma[20].any()


class Wrapped:
    """A file whose first packets lie before the start of its clock, and so have times near 2 ** 58: Ogg files cut without encoding."""

    def __init__(self, box):
        self.box = box

    def __getattr__(self, name):
        return getattr(self.box, name)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.box.close()

    def demux(self, *tracks):
        for p in self.box.demux(*tracks):
            if p.pts is not None and p.pts < 200:
                p.pts, p.dts = p.pts + (1 << 58), p.dts + (1 << 58)
            yield p


def test_times_that_ran_over_are_put_back(tmp_path, monkeypatch):
    plain = film(tmp_path / "a.mkv", range(0, 1000, 40))
    seen = [(f.index, f.ms, int(f.image.mean())) for f in plain.frames()]
    opened = av.open
    monkeypatch.setattr("pavfmt.media.av.open", lambda *given: Wrapped(opened(*given)))
    odd = Media(tmp_path / "a.mkv")
    assert odd.times.tolist() == plain.times.tolist() and odd.duration_ms == plain.duration_ms
    assert [(f.index, f.ms, int(f.image.mean())) for f in odd.frames()] == seen
