from types import SimpleNamespace

import numpy as np

from pavfmt.brief import STAGES
from pavfmt.check import Check
from pavfmt.pack import Pack


def event(track, kind, start, end=None, **data) -> dict:
    return {"id": f"{kind}{start}", "track": track, "kind": kind, "start": start, "end": start if end is None else end, "conf": 1, "err": 0, "data": data}


class Film:
    """Six seconds at 25 frames a second: a bar that moves in every frame but the doubled ones, and a hum."""

    def __init__(self, doubled=(), hole=None, louder=None):
        self.times, self.doubled = np.arange(150) * 40.0, doubled
        self.sound = np.random.default_rng(0).normal(0, 0.05, (6 * 48000, 2)).astype(np.float32)
        if hole:
            self.sound[hole[0] * 48 : hole[1] * 48] = 0
        if louder:
            self.sound[louder * 48 :] *= 8

    def frames(self, width, fmt):
        for i, ms in enumerate(self.times):
            image = np.zeros((90, 160), np.uint8)
            at = 4 * (i - (i in self.doubled)) % 120
            image[:, at : at + 40] = 200
            yield SimpleNamespace(ms=ms, image=image)

    def audio(self, rate, channels):
        return self.sound


def told(tmp_path, media, events=(), shots=((0, 2000), (2000, 6000)), **source) -> list[str]:
    rows = [event("picture", "shot", a, b, n=n, setup=n, brightness=40) | {"id": f"S{n:02d}"} for n, (a, b) in enumerate(shots, 1)]
    rows += [event("picture", "cut", a) for a, _ in shots[1:]]
    about = {"file": "a.mp4", "path": "a.mp4", "width": 160, "height": 90, "fps": 25, "duration": 6000, "sound": True, "measured": list(STAGES)} | source
    pack = Pack(tmp_path, {"source": about, "events": [*rows, *events], "links": [], "sync": {}, "pictures": []})
    pack.media = media
    text = Check(pack).run()
    assert "Checked: stray and black frames" in text
    return [line.split(" ", 1)[1] for line in text.splitlines() if line[0].isdigit()]


def test_a_clean_video_and_one_fault_of_each_kind(tmp_path):
    assert told(tmp_path, Film()) == []
    assert told(tmp_path, Film(doubled=[80])) == ["3.20 The picture stops for 1 frame while it moves: a dropped frame?"]
    hole = told(tmp_path, Film(hole=(3000, 3100)))
    assert len(hole) == 1 and "The sound is gone from 3.00 to 3.10" in hole[0]
    jump = told(tmp_path, Film(louder=2000))
    assert len(jump) == 1 and "jumps by 18 dB at the cut at 2.00" in jump[0]
    stray = told(tmp_path, Film(), shots=((0, 2000), (2000, 2040), (2040, 6000)))
    assert len(stray) == 1 and "S02 is only 1 frame long, between S01 and S03" in stray[0]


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
