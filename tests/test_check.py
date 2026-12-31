import numpy as np

from pavfmt.brief import STAGES
from pavfmt.check import Check, doubled
from pavfmt.pack import Pack


def event(track, kind, start, end=None, **data) -> dict:
    return {"id": f"{kind}{start}", "track": track, "kind": kind, "start": start, "end": start if end is None else end, "conf": 1, "err": 0, "data": data}


class Film:
    """Six seconds of hum."""

    def __init__(self, hole=None, louder=None):
        self.sound = np.random.default_rng(0).normal(0, 0.05, (6 * 48000, 2)).astype(np.float32)
        if hole:
            self.sound[hole[0] * 48 : hole[1] * 48] = 0
        if louder:
            self.sound[louder * 48 :] *= 8

    def audio(self, rate, channels):
        return self.sound


def told(tmp_path, media, events=(), shots=((0, 2000), (2000, 6000)), twice=(), **source) -> list[str]:
    rows = [event("picture", "shot", a, b, n=n, setup=n, brightness=40) | {"id": f"S{n:02d}"} for n, (a, b) in enumerate(shots, 1)]
    rows += [event("picture", "cut", a) for a, _ in shots[1:]]
    about = {"file": "a.mp4", "path": "a.mp4", "width": 160, "height": 90, "fps": 25, "duration": 6000, "sound": True, "measured": list(STAGES)} | source
    pack = Pack(tmp_path, {"source": about, "events": [*rows, *events], "links": [], "sync": {}, "pictures": [], "doubled": twice})
    pack.media = media
    text = Check(pack).run()
    assert "Checked: stray and black frames" in text
    return [line.split(" ", 1)[1] for line in text.splitlines() if line[0].isdigit()]


def test_a_clean_video_and_one_fault_of_each_kind(tmp_path):
    assert told(tmp_path, Film()) == []
    assert told(tmp_path, Film(), twice=[[3200, 1]]) == ["3.20 The picture stops for 1 frame while it moves: a dropped frame?"]
    hole = told(tmp_path, Film(hole=(3000, 3100)))
    assert len(hole) == 1 and "The sound is gone from 3.00 to 3.10" in hole[0]
    jump = told(tmp_path, Film(louder=2000))
    assert len(jump) == 1 and "jumps by 18 dB at the cut at 2.00" in jump[0]
    stray = told(tmp_path, Film(), shots=((0, 2000), (2000, 2040), (2040, 6000)))
    assert len(stray) == 1 and "S02 is only 1 frame long, between S01 and S03" in stray[0]


def test_doubled_frames_are_told_from_motion_that_rests_or_turns_back():
    ms, shots = np.arange(100) * 40.0, [{"start": 0, "end": 2000}, {"start": 2000, "end": 4000}]
    steady = 6 + np.sin(np.arange(100.0))
    find = lambda at, *values: doubled(ms, np.concatenate([steady[:at], values, steady[at + len(values) :]]), shots)
    assert find(0) == []
    assert find(30, 0.1) == [[1200, 1]] and find(30, 0.1, 0) == [[1200, 2]]
    assert find(30, 0.1, *[0] * 9) == []  # it stops for good
    assert find(27, 35, 27, 19, 11, 0.3, 8, 10, 9, 5) == []  # a swing turns back
    assert find(46, 5, 2, 1, 0.1, 60) == []  # it comes to rest before the cut


def test_a_stop_before_a_hit_and_a_louder_section_are_meant(tmp_path):
    assert told(tmp_path, Film(hole=(1700, 2000)), [event("sound", "effect", 2000, 2100)]) == []
    assert told(tmp_path, Film(louder=2000), [event("music", "section", 2000, 6000)]) == []


def test_texts_that_nobody_can_read(tmp_path):
    short = event("text", "text", 1000, 1200, text="four words in passing", role="title", box=[40, 40, 60, 10])
    edge = event("text", "text", 3000, 5000, text="over the edge", role="title", box=[110, 40, 50, 10])
    hindi = event("text", "text", 1000, 1500, text="हिन्दी में सीखिए", role="title", box=[40, 40, 60, 10])
    assert told(tmp_path, Film(), [hindi]) == []  # three words
    rows = told(tmp_path, Film(), [short, edge])
    assert "too short to read, 4 words need about 0.8 s" in rows[0] and "touches the right edge" in rows[1]
