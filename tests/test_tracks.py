import wave
from fractions import Fraction

import av
import numpy as np
import pytest

from pavfmt import cli, look, notes
from pavfmt.core import Job
from pavfmt.pack import Pack


@pytest.fixture()
def video(tmp_path):
    path = tmp_path / "mix.mkv"
    with av.open(str(path), "w") as out:
        v = out.add_stream("ffv1", rate=25, width=128, height=96, pix_fmt="yuv420p")
        streams = [out.add_stream("pcm_s16le", rate=48000, layout="stereo") for _ in range(3)]
        for _ in range(25):
            out.mux(v.encode(av.VideoFrame.from_ndarray(np.zeros((96, 128), np.uint8), "gray")))
        out.mux(v.encode())
        x = (9900 * np.sin(2 * np.pi * 440 * np.arange(96000) / 48000)).astype(np.int16)
        for stream, y in zip(streams, (-x, x, -x)):
            block = av.AudioFrame.from_ndarray(np.stack([x, y], 1).reshape(1, -1), "s16", "stereo")
            block.sample_rate, block.pts, block.time_base = 48000, 0, Fraction(1, 48000)
            out.mux(stream.encode(block))
            out.mux(stream.encode())
    return path


def test_opposite_channels_reach_speech_and_sheets(video):
    job = Job(video, video.parent)
    assert job.mono16.std() > 0.2
    assert job.audio.mean(1).std() > 0.2
    assert job.media.audio(48000, 1).std() > 0.2
    assert any("cancel" in w for w in job.media.warnings)


def test_tracks_and_sound_only_tail(video, monkeypatch):
    from pavfmt import music, speech, sound, people, text

    for module in (music, speech, people, text):
        monkeypatch.setattr(module, "run", lambda _: None)
    monkeypatch.setattr(sound, "name_effects", lambda *_: None)
    monkeypatch.setattr(sound, "ambience", lambda *_: [])
    brief = cli.make(video, None, True)
    pack = Pack.open(str(video))
    source = pack.timeline["source"]
    assert source["duration"] == 2000 and source["picture_duration"] == 1000
    assert source["audio_tracks"][2]["same_as"] == 1
    events = pack.timeline["events"]
    assert [e["audio"] for e in events if e["kind"] == "loudness"] == [1, 2]
    assert [e["end"] for e in events if e["kind"] == "shot"] == [1000]
    assert "Sound only" in brief and "same as track 1" in brief
    assert "Sound only" in notes.at(pack, "1.5")
    with pytest.raises(SystemExit):
        look.look(pack, "1.5")
    pics = pack.timeline["pictures"]
    assert {p["audio"] for p in pics if p["kind"] == "sound" and p["end"] == 2000} == {1, 2}
    assert all(p["end"] <= 1000 for p in pics if p["kind"] != "sound")
    for track in (1, 2):
        result = look.listen(pack, "1.2-1.7", track)
        path = next(s.split(" · ")[0] for s in result.splitlines() if ".wav" in s)
        with wave.open(path) as f:
            block = np.frombuffer(f.readframes(-1), "<i2").reshape(-1, 2)
            assert len(block) == 24000 and block.std() > 6000
            assert (block[:, 0] == (1 if track == 2 else -1) * block[:, 1]).all()
