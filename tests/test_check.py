import tracemalloc
from types import SimpleNamespace

import numpy as np

from pavfmt.brief import STAGES
from pavfmt.check import Check
from pavfmt.pack import Pack


def event(track, kind, start, end=None, **data) -> dict:
    return {"id": f"{kind}{start}", "track": track, "kind": kind, "start": start, "end": start if end is None else end, "conf": 1, "err": 0, "data": data}


def picture(seed: int, light: float = 1, part: int = 90) -> np.ndarray:
    """Blocks of random colours. `part` is how many of the 90 rows belong to this seed, the rest are the same for all."""
    image = np.random.default_rng(0).integers(60, 255, (9, 16, 3), np.uint8).repeat(10, 0).repeat(10, 1)
    image[:part] = np.random.default_rng(seed).integers(60, 255, (9, 16, 3), np.uint8).repeat(10, 0).repeat(10, 1)[:part]
    return (image * light).astype(np.uint8)


class Film:
    """Six seconds of hum, and one picture for each stretch: (from ms, picture)."""

    def __init__(self, hole=None, louder=None, pictures=((0, picture(1)),)):
        self.times, self.pictures = np.arange(150) * 40.0, pictures
        self.sound = np.random.default_rng(0).normal(0, 0.05, (6 * 48000, 2)).astype(np.float32)
        if hole:
            self.sound[hole[0] * 48 : hole[1] * 48] = 0
        if louder:
            self.sound[louder * 48 :] *= 8

    def frames(self, start, end, width, pick):
        for i in sorted(pick):
            assert start <= self.times[i] < end
            yield SimpleNamespace(index=i, image=[image for since, image in self.pictures if since <= self.times[i]][-1])

    def audio(self, rate, channels, start, end):
        return self.sound


def test_captions_that_are_late_all_the_same(tmp_path):
    late = lambda **sync: told(tmp_path, Film(), sync={"captions": {"median_offset": -400} | sync})
    assert len(late(words=30, spread=450)) == 1
    assert late(words=4, spread=450) == [] and late(words=30, spread=900) == []  # too few, or each by another time


def told(tmp_path, media, events=(), shots=((0, 2000), (2000, 6000)), hangs=(), sync=None, **source) -> list[str]:
    shown = lambda ms: next(media.frames(ms, ms + 40, 320, {ms // 40})).image
    rows = [event("picture", "shot", a, b, n=n, setup=n, brightness=shown(a).mean() / 2.55) | {"id": f"S{n:02d}"} for n, (a, b) in enumerate(shots, 1)]
    rows += [event("picture", "cut", a) for a, _ in shots[1:]]
    about = {"file": "a.mp4", "path": "a.mp4", "width": 160, "height": 90, "fps": 25, "duration": 6000, "sound": True, "measured": list(STAGES)} | source
    pack = Pack(tmp_path, {"source": about, "events": [*rows, *events], "links": [], "sync": sync or {}, "pictures": [], "hangs": hangs})
    pack.media = media
    text = Check(pack).run()
    assert "stray and black frames" in text
    return [line.split(" ", 1)[1] for line in text.splitlines() if line[:1].isdigit()]


def test_a_clean_video_and_one_fault_of_each_kind(tmp_path):
    assert told(tmp_path, Film()) == []
    assert told(tmp_path, Film(), hangs=[[1200, 80, "ahead"], [3200, 300, "ahead"]]) == [
        "3.20 The picture hangs while something moves: 3.20 for 0.30 s, 1.20 for 0.08 s, then jumps ahead: pictures were lost. Record or export it again."
    ]
    assert told(tmp_path, Film(), hangs=[[1200, 80, "same"], [3200, 300, "ahead"]])[0].endswith("3.20 for 0.30 s, 1.20 for 0.08 s.")
    hole = told(tmp_path, Film(hole=(3000, 3100)))
    assert len(hole) == 1 and "The sound is gone from 3.00 to 3.10" in hole[0]
    jump = told(tmp_path, Film(louder=2000))
    assert len(jump) == 1 and "jumps by 18 dB at the cut at 2.00" in jump[0]
    stray = told(tmp_path, Film(pictures=((0, picture(1)), (2000, picture(2)), (2040, picture(3)))), shots=((0, 2000), (2000, 2040), (2040, 6000)))
    assert len(stray) == 1 and "S02 is only 1 frame long, between S01 and S03" in stray[0]


def test_what_was_not_measured_is_told_before_anything_else(tmp_path):
    def checked(*without, **more):
        about = {"file": "a.mp4", "path": "a.mp4", "width": 160, "height": 90, "fps": 25, "duration": 6000, "sound": True, "measured": [s for s in STAGES if s not in without]}
        shots = [event("picture", "shot", 0, 6000, n=1, setup=1, brightness=50) | {"id": "S01"}]
        pack = Pack(tmp_path, {"source": about, "events": shots, "links": [], "sync": {}, "pictures": [], "hangs": [], "flicker": []} | more)
        pack.media = Film()
        return Check(pack).run().splitlines()

    assert checked()[0] == "a.mp4: nothing looks wrong." and "Not checked" not in " ".join(checked())
    first, second, *rest = checked("text", warnings=["Measuring words on screen failed: MemoryError: too large", "Two frames share one time."])
    assert first == "a.mp4: nothing wrong in what was measured, but not all was."
    assert second.startswith("NOT CHECKED: private things on screen, texts at the edge or too short, contrast of titles and captions.")
    assert "MemoryError" in second and "share one time" not in second
    assert "private things that are said" in rest[-1] and "on screen" not in rest[-1]
    _, second, *rest = checked("speech", "people")
    assert "private things that are said" in second and "a last word that is cut off" in second and "faces" in second
    assert "private things on screen" in rest[-1]


def test_what_is_private_comes_first_and_is_never_told_whole(tmp_path, monkeypatch):
    covered = []
    monkeypatch.setattr(Check, "cover", lambda self, found: covered.extend(found) or "ffmpeg ...")
    mail = event("text", "text", 3000, 5000, text="mira@castell.example", role="ui", box=[40, 40, 60, 10])
    title = event("text", "text", 1000, 1100, text="write to hello@castell.example right now", role="title", box=[40, 20, 60, 10])
    rows = told(tmp_path, Film(hole=(2000, 2100)), [title, mail])
    assert rows[0] == "3.00 Private: an e-mail address, mi…le 3.00-5.00. Cover it." and "The sound is gone" in rows[1]
    assert len(rows) == 4 and "castell" not in " ".join(rows)
    assert [p.start for p in covered] == [3000]


def test_captions_under_the_buttons_and_flashing(tmp_path):
    low = [event("text", "text", 1000 * k, 1000 * k + 900, text=f"caption {k}", role="caption", box=[10, 140, 60, 10]) for k in range(3)]
    (row,) = told(tmp_path, Film(), low, width=90, height=160)
    assert "3 captions, the first “caption 0”, stand in the lowest fifth" in row
    assert told(tmp_path, Film(), low, height=160) == []  # no video for a phone held upright


def test_only_a_whole_other_picture_is_a_leftover(tmp_path):
    short = ((0, 2000), (2000, 2080), (2080, 6000))
    look = lambda *pictures, shots=short: told(tmp_path, Film(pictures=pictures), shots=shots)
    assert look((0, picture(1)), (2000, picture(2, part=40)), (2080, picture(3, part=40))) == []  # a cartoon goes on: most of it stays
    fade = [(k * 40, picture(1, k / 25)) for k in range(26)]
    assert look(*fade, shots=((0, 40), (40, 6000))) == []  # it comes up from black
    black = look((0, picture(1)), (2000, picture(2, 0)), (2120, picture(3)), shots=((0, 2000), (2000, 2120), (2120, 6000)))
    assert len(black) == 1 and "3 black frames between S01 and S03" in black[0]
    last = look((0, picture(1)), (5960, picture(2)), shots=((0, 5960), (5960, 6000)))
    assert len(last) == 1 and "S02 is only 1 frame long, at the end" in last[0]
    many = [(k * 80, picture(k)) for k in range(6)]
    assert len(look(*many, shots=(*((k * 80, k * 80 + 80) for k in range(5)), (400, 6000)))) == 1  # a strobe is told once


def test_a_stop_before_a_hit_and_a_louder_section_are_meant(tmp_path):
    assert told(tmp_path, Film(hole=(1700, 2000)), [event("sound", "effect", 2000, 2100)]) == []
    assert told(tmp_path, Film(louder=2000), [event("music", "section", 2000, 6000)]) == []
    restless = Film(louder=2000)
    restless.sound[1700 * 48 : 2000 * 48] *= np.geomspace(1, 0.1, 300 * 48)[:, None]  # it dies away before the cut, as in a film
    assert told(tmp_path, restless) == []


def test_texts_that_nobody_can_read(tmp_path):
    short = event("text", "text", 1000, 1200, text="four words in passing", role="title", box=[40, 40, 60, 10])
    edge = event("text", "text", 3000, 5000, text="over the edge", role="title", box=[110, 40, 50, 10])
    hindi = event("text", "text", 1000, 1500, text="हिन्दी में सीखिए", role="title", box=[40, 40, 60, 10])
    assert told(tmp_path, Film(), [hindi]) == []  # three words
    assert len(told(tmp_path, Film(), [hindi | {"end": 1100}])) == 1
    names = [event("text", "text", 5100, 5900, text=f"name {k}", role="title", box=[100, 10 * k, 60, 3]) for k in range(4)]  # a list that runs out of the picture
    rows = told(tmp_path, Film(), [short, edge, *names])
    assert len(rows) == 2
    garbled = event("text", "text", 1000, 1040, text="k@<x]3z (q", role="title", box=[40, 40, 60, 10])
    assert told(tmp_path, Film(), [garbled]) == []  # no words, so nothing anybody should have read
    assert "too short to read, 4 words need about 0.8 s" in rows[0] and "touches the right edge" in rows[1]


def test_a_damaged_frame_beside_a_short_shot_does_not_stop_the_check(tmp_path):
    class Damaged(Film):
        def frames(self, start, end, width, pick):
            yield from super().frames(start, end, width, pick - {49} or pick)  # the last frame of the first shot

    film = Damaged(pictures=((0, picture(1)), (2000, picture(2)), (2040, picture(3))))
    assert told(tmp_path, film, shots=((0, 2000), (2000, 2040), (2040, 6000))) == []


def test_a_first_frame_shorter_than_the_others_is_a_shot_too(tmp_path):
    assert told(tmp_path, Film(), shots=((0, 40), (40, 6000)), fps=10) == []


def test_the_sound_is_checked_a_minute_at_a_time(tmp_path):
    film = Film()
    film.sound = np.random.default_rng(1).normal(0, 0.05, (130 * 48000 + 77, 2)).astype(np.float32)
    levels = []
    asked = SimpleNamespace(pack=SimpleNamespace(media=film), begin=0, over=130_000, source={"duration": 130_000}, of=lambda *_: [], tell=lambda *_: None, gaps=levels.append, jumps=lambda _: None)
    tracemalloc.start()
    Check.sound(asked)
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    whole = (film.sound[: 130 * 48000].reshape(-1, 480, 2) ** 2).mean(1)
    assert np.array_equal(levels[0], 10 * np.log10(whole.mean(1) + 1e-12)) and most < 30e6, most
