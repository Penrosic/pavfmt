import tracemalloc
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from pavfmt import alike
from pavfmt.brief import STAGES
from pavfmt.check import Check
from pavfmt.media import Media, _agree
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

    path = Path("gone.mp4")

    def __init__(self, hole=None, louder=None, pictures=((0, picture(1)),)):
        self.times, self.pictures = np.arange(150) * 40.0, pictures
        self.sound = np.random.default_rng(0).normal(0, 0.05, (6 * 48000, 2)).astype(np.float32)
        if hole:
            self.sound[hole[0] * 48 : hole[1] * 48] = 0
        if louder:
            self.sound[louder * 48 :] *= 8

    def frames(self, start=0, end=6000, width=None, pick=(), fmt="rgb24"):
        for i in sorted(pick):
            assert start <= self.times[i] < end
            yield SimpleNamespace(index=i, ms=self.times[i], image=[image for since, image in self.pictures if since <= self.times[i]][-1])

    def audio(self, rate, channels, start, end, mend=True):
        if not mend:
            return self.sound
        sound = self.sound.copy()
        _agree(sound, rate)
        return sound


def test_captions_that_are_late_all_the_same(tmp_path):
    late = lambda **sync: told(tmp_path, Film(), sync={"captions": {"median_offset": -400} | sync})
    assert len(late(words=30, spread=450)) == 1
    assert late(words=4, spread=450) == [] and late(words=30, spread=900) == []  # too few, or each by another time


def told(tmp_path, media, events=(), shots=((0, 2000), (2000, 6000)), hangs=(), sync=None, doubted=(), **source) -> list[str]:
    shown = lambda ms: next(media.frames(ms, ms + 40, 320, {ms // 40})).image
    rows = [event("picture", "shot", a, b, n=n, setup=n, brightness=shown(a).mean() / 2.55) | {"id": f"S{n:02d}"} for n, (a, b) in enumerate(shots, 1)]
    rows += [event("picture", "cut", a) | {"conf": 0.5 if a in doubted else 0.9} for a, _ in shots[1:]]
    about = {"file": "a.mp4", "path": "a.mp4", "width": 160, "height": 90, "fps": 25, "duration": 6000, "sound": True, "measured": list(STAGES)} | source
    pack = Pack(tmp_path, {"source": about, "events": [*rows, *events], "links": [], "sync": sync or {}, "pictures": [], "hangs": hangs})
    pack.media = media
    told.check = Check(pack)
    text = told.check.run()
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


def test_what_is_private_comes_first_and_is_never_told_whole(tmp_path):
    mail = event("text", "text", 3000, 5000, text="mira@castell.example", role="ui", box=[40, 40, 60, 10])
    title = event("text", "text", 1000, 1100, text="write to hello@castell.example right now", role="title", box=[40, 20, 60, 10])
    rows = told(tmp_path, Film(hole=(2000, 2100)), [title, mail])
    assert rows[0] == "3.00 Private: an e-mail address, mi…le 3.00-5.00. Cover it." and "The sound is gone" in rows[1]
    assert len(rows) == 4 and "castell" not in " ".join(rows)
    assert [p.start for p in told.check.hide] == [3000] and "--save NEW.mp4" in told.check.after[1]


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


def test_black_frames_inside_a_shot(tmp_path):
    """No cut is seen there, because the same shot goes on."""
    black = [event("picture", "flash", at, at + long, colour="black") for at, long in ((2000, 120), (4000, 40))]
    film = Film(pictures=((0, picture(1)), (2000, picture(1, 0)), (2120, picture(1)), (4000, picture(1, 0)), (4040, picture(1))))
    more = [event("picture", "flash", 3000, 3080, colour="white"), event("picture", "flash", 3400, 3440, colour="black"), event("picture", "flash", 5000, 5600, colour="black")]  # one is an effect, in which something is to be seen
    (row,) = told(tmp_path, film, [*black, *more])
    assert row == "2.00 The picture is black for a moment at 2.00 (3 frames) and 4.00 (1 frame): left over from an edit? Right if it is meant to blink."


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
    assert len(told(tmp_path, Film(), [hindi | {"end": 1320}])) == 1
    names = [event("text", "text", 5100, 5900, text=f"name {k}", role="title", box=[100, 10 * k, 60, 3]) for k in range(4)]  # a list that runs out of the picture
    rows = told(tmp_path, Film(), [short, edge, *names])
    assert len(rows) == 2
    coming = event("text", "text", 1000, 1160, text="OPN EVRY DAE", role="title", box=[40, 40, 60, 10])
    there = event("text", "text", 1160, 4000, text="OPEN EVERY DAY", role="title", box=[38, 38, 66, 14])
    assert told(tmp_path, Film(), [coming, there]) == []  # it fades in, and is read before it stands
    assert len(told(tmp_path, Film(), [coming, there | {"data": there["data"] | {"box": [40, 70, 60, 10]}}])) == 1
    garbled = event("text", "text", 1000, 1040, text="k@<x]3z (q", role="title", box=[40, 40, 60, 10])
    assert told(tmp_path, Film(), [garbled]) == []  # no words, so nothing anybody should have read
    assert "too short to read, 4 words need about 1.0 s" in rows[0] and "touches the right edge" in rows[1]


def test_a_damaged_frame_beside_a_short_shot_does_not_stop_the_check(tmp_path):
    class Damaged(Film):
        def frames(self, start=0, end=6000, width=None, pick=(), fmt="rgb24"):
            yield from super().frames(start, end, width, pick - {49} or pick)  # the last frame of the first shot

    film = Damaged(pictures=((0, picture(1)), (2000, picture(2)), (2040, picture(3))))
    assert told(tmp_path, film, shots=((0, 2000), (2000, 2040), (2040, 6000))) == []


def test_a_first_frame_shorter_than_the_others_is_a_shot_too(tmp_path):
    assert told(tmp_path, Film(), shots=((0, 40), (40, 6000)), fps=10) == []


def test_the_sound_is_checked_a_minute_at_a_time(tmp_path):
    film = Film()
    film.sound = np.random.default_rng(1).normal(0, 0.05, (130 * 48000 + 77, 2)).astype(np.float32)
    levels = []
    asked = SimpleNamespace(pack=SimpleNamespace(media=film), begin=0, over=130_000, source={"duration": 130_000}, of=lambda *_: [], tell=lambda *_: None, gaps=levels.append, jumps=lambda _: None, one_sided=lambda _: None, crackles=lambda _: None)
    tracemalloc.start()
    Check.sound(asked)
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    whole = (film.sound[: 130 * 48000].reshape(-1, 480, 2) ** 2).mean(1)
    assert np.array_equal(levels[0], 10 * np.log10(whole.mean(1) + 1e-12)) and most < 30e6, most


def test_a_side_that_dies_and_sound_that_is_cut_off_at_full_scale(tmp_path):
    film = Film()
    film.sound[2000 * 48 :, 1] = 0
    (row,) = told(tmp_path, film)
    assert row.startswith("2.00 The sound is on the left only from 2.00 to 6.00")
    film.sound[:] = Film().sound
    film.sound[2000 * 48 : 4500 * 48, 1] *= 0.002  # one who only listens: his room is still heard
    assert told(tmp_path, film) == []
    film.sound[:] = np.clip(Film().sound * 2, -1, 1)
    film.sound[2000 * 48 : 4000 * 48] = np.clip(film.sound[2000 * 48 : 4000 * 48] * 9, -1, 1)
    crackle = [row for row in told(tmp_path, film, [event("music", "section", 2000, 4000)]) if "crackles" in row]
    assert len(crackle) == 1 and "from about 2 to 4 s" in crackle[0]
    film.sound[:] = np.clip(Film().sound * 18, -1, 1)  # loud all along is how it was made
    assert not [row for row in told(tmp_path, film) if "crackles" in row]


def test_a_hole_whose_edge_was_smeared_and_one_of_two_seconds(tmp_path):
    film = Film(hole=(3000, 3970))
    film.sound[2980 * 48 : 3000 * 48] *= 0.03
    assert "The sound is gone from 3.00 to 3.97" in told(tmp_path, film)[0]
    assert told(tmp_path, film, [event("sound", "effect", 3970, 4100)]) == []  # a stop that leads into a hit
    assert "The sound is gone from 2.50 to 4.50" in told(tmp_path, Film(hole=(2500, 4500)))[0]
    film.sound[2700 * 48 : 3000 * 48] *= np.geomspace(1, 0.003, 300 * 48)[:, None]  # a pause in a talk without any room
    assert told(tmp_path, film) == []


def test_black_and_silence_around_a_video(tmp_path):
    film = Film(pictures=((0, picture(1, 0)), (600, picture(1)), (4000, picture(1, 0))))
    film.sound[: 600 * 48] = film.sound[4000 * 48 :] = 0
    shots = ((0, 600), (600, 4000), (4000, 6000))
    begins, ends = told(tmp_path, film, shots=shots)
    assert "It begins with 0.6 s of black and silence" in begins and "It ends with 2.0 s of black and silence: cut that off." in ends
    film.sound[:] = Film().sound
    assert told(tmp_path, film, shots=shots) == []  # the music plays on over the black: that is an ending
    assert "It begins with 0.6 s of black: cut" in told(tmp_path, film, shots=shots, sound=False)[0]


def test_a_drop_of_the_music_at_a_cut_is_meant(tmp_path):
    assert told(tmp_path, Film(louder=2000), [event("music", "music", 0, 6000, tempo=120)]) == []


def test_without_the_video_codes_are_named_as_not_looked_for(tmp_path):
    about = {"file": "a.mp4", "path": "a.mp4", "width": 160, "height": 90, "fps": 25, "duration": 6000, "sound": False, "measured": list(STAGES)}
    shot = event("picture", "shot", 0, 6000, n=1, setup=1, brightness=50) | {"id": "S01"}
    text = Check(Pack(tmp_path, {"source": about, "events": [shot], "links": [], "sync": {}, "pictures": [], "hangs": []})).run()
    assert "NOT CHECKED: codes to scan, " in text and "stray and black frames" not in text.split("Checked: ")[0]
    blink = event("picture", "flash", 2000, 2120, colour="black")
    text = Check(Pack(tmp_path, {"source": about, "events": [shot, blink], "links": [], "sync": {}, "pictures": [], "hangs": []})).run()
    assert "stray and black frames" in text.split("Checked: ")[0]  # whether it is black nobody can see now


def test_music_that_is_gone_on_one_loudspeaker(tmp_path):
    film = Film()
    film.sound[:, 1] = -film.sound[:, 0]
    (row,) = told(tmp_path, film)
    assert "On a phone with one loudspeaker" in row and "gone" in row
    wide = Film()  # two sides that have nothing to do with each other lose 3 dB, which nobody notices
    assert told(tmp_path, wide) == []


def test_how_loud_it_is_against_what_platforms_play(tmp_path):
    loud = lambda lufs: told(tmp_path, Film(), [event("voice", "loudness", 0, 6000, lufs=lufs, peak=-2)])
    assert "-6 LUFS" in loud(-6.2)[0] and "turn it down by about 8 dB" in loud(-6.2)[0]
    assert "-30 LUFS" in loud(-30.0)[0] and "quiet" in loud(-30.0)[0]
    assert loud(-14) == [] == loud(-20)
    (row,) = told(tmp_path, Film(), [event("voice", "loudness", 0, 6000, lufs=-6.2, peak=2.7)])
    assert "-6 LUFS and peaks at +2.7 dBTP" in row and "crackle" in row  # one cause, one line


def test_faces_are_told_also_when_nobody_was_known_again(tmp_path):
    crowd = event("picture", "shot", 0, 6000, n=1, brightness=50, faces=8, people=[{"person": 0, "box": [1, 1, 9, 9]}] * 8) | {"id": "S01"}
    about = {"file": "a.mp4", "path": "a.mp4", "width": 160, "height": 90, "fps": 25, "duration": 6000, "sound": True}
    pack = Pack(tmp_path, {"source": about, "events": [crowd], "links": [], "sync": {}, "pictures": [], "hangs": [], "flicker": []})
    pack.media = Film()
    assert "At least 8 faces can be seen. If they are real people, do all of them know?" in Check(pack).run()


def test_what_else_travels_in_the_file(tmp_path):
    file = tmp_path / "trip.mp4"
    with av.open(str(file), "w", options={"movflags": "use_metadata_tags"}) as box:
        box.metadata.update({"location": "+48.8584+002.2945/", "make": "Nokla", "model": "N9", "title": "Draft for Aunt Mo"})
        film = box.add_stream("mpeg4", 25)
        film.width, film.height, film.pix_fmt = 64, 48, "yuv420p"
        tracks = [box.add_stream("aac", 48000, layout="mono") for _ in range(2)]
        for _ in range(5):
            box.mux(film.encode(av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), np.uint8), "rgb24")))
        for level, track in zip((0.1, 0.2), tracks):
            sound = av.AudioFrame.from_ndarray(np.random.default_rng(1).normal(0, level, (1, 48000)).astype(np.float32), "fltp", "mono")
            sound.sample_rate, sound.pts, sound.time_base = 48000, 0, Fraction(1, 48000)
            box.mux(track.encode(sound))
        for stream in (film, *tracks):
            box.mux(stream.encode())
    film = Film()
    film.path = tmp_path / "trip.mp4.pavfmt" / ".." / "trip.mp4"  # as a pack knows it
    rows = told(tmp_path, film)
    assert "the place where it was filmed" in rows[0] and "48.8" not in rows[0]
    assert any("a second sound track of 1 s" in row and "--sound 2" in row for row in rows) and ".pavfmt/.." not in " ".join(rows)
    assert any("Nokla N9" in row and "“Draft for Aunt Mo”" in row for row in rows)
    from pavfmt.private import luggage

    assert luggage(tmp_path / "gone.mp4") == ([], "")


def test_a_short_shot_that_shows_what_stands_beside_it_is_no_leftover(tmp_path):
    """A rocket lights the field up one frame after the cut: dark, burnt out, lit. Cuts are seen there, but nothing was left over."""
    small = lambda image: cv2.cvtColor(cv2.resize(image, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    keep = lambda parts: alike.keep(tmp_path, np.arange(150) * 40.0, np.stack([small([image for ms, image in parts if ms <= 40 * k][-1]) for k in range(150)]))
    burnt = (190 + 0.25 * picture(2)).astype(np.uint8)
    parts = (0, picture(1)), (2000, picture(2, 0.3)), (2040, burnt), (2080, picture(2))
    shots = (0, 2000), (2000, 2040), (2040, 2080), (2080, 6000)
    keep(parts)
    rows = told(tmp_path, Film(pictures=parts), shots=shots)
    assert not any("S02" in row for row in rows), rows
    other = (0, picture(1)), (2000, picture(3)), (2040, picture(2))
    keep(other)
    (row,) = told(tmp_path, Film(pictures=other), shots=((0, 2000), (2000, 2040), (2040, 6000)))
    assert "S02 is only 1 frame long" in row


def test_short_shots_side_by_side_are_an_effect_and_one_alone_is_a_leftover(tmp_path):
    torn = Film(pictures=((0, picture(1)), (2000, picture(3)), (2080, picture(4)), (2120, picture(2))))
    assert told(tmp_path, torn, shots=((0, 2000), (2000, 2080), (2080, 2120), (2120, 6000))) == []
    alone = Film(pictures=((0, picture(1)), (2000, picture(3)), (2080, picture(2))))
    assert len(told(tmp_path, alone, shots=((0, 2000), (2000, 2080), (2080, 6000)))) == 1
    ends = Film(pictures=((0, picture(1)), (5800, picture(3)), (5960, picture(4))))  # a quick last shot, and one frame of the next: cut too late
    (row,) = told(tmp_path, ends, shots=((0, 5800), (5800, 5960), (5960, 6000)))
    assert "S03 is only 1 frame long, at the end" in row
    assert told(tmp_path, ends, shots=((0, 5800), (5800, 5960), (5960, 6000)), doubted=(5960,)) == []  # perhaps the camera only moves fast


def filmed(tmp_path, right: float = 1, twice: int = 0) -> Check:
    """A real file, as the stand-in above cannot show what reading one does: four seconds of hum, on the right `right` times as on the left, and every `twice`-th frame at the time of the next one."""
    file, steps = tmp_path / "real.mkv", np.arange(100)
    with av.open(str(file), "w") as box:
        film, track = box.add_stream("mpeg4", 25), box.add_stream("pcm_s16le", 48000, layout="stereo")
        film.width, film.height, film.pix_fmt = 64, 48, "yuv420p"
        packets = [p for k in steps for p in film.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), 2 * k + 20, np.uint8), "rgb24"))] + film.encode(None)
        for k, packet in enumerate(packets):
            if twice and k % twice == twice - 2:
                packet.pts = packet.dts = packets[k + 1].pts
            box.mux(packet)
        hum = np.random.default_rng(1).normal(0, 0.1, 4 * 48000)
        sound = av.AudioFrame.from_ndarray((np.stack([hum, right * hum], 1) * 20000).astype(np.int16).reshape(1, -1), "s16", "stereo")
        sound.sample_rate, sound.pts, sound.time_base = 48000, 0, Fraction(1, 48000)
        for stream in (sound, None):
            box.mux(track.encode(stream))
    media = Media(file)
    about = {"file": "real.mkv", "path": "real.mkv", "width": 64, "height": 48, "fps": 25, "frames": len(media.times), "duration": 4000, "sound": True, "measured": list(STAGES)}
    shot = event("picture", "shot", 0, 4000, n=1, setup=1, brightness=50) | {"id": "S01"}
    pack = Pack(tmp_path, {"source": about, "events": [shot], "links": [], "sync": {}, "pictures": [], "hangs": [[1200, 80, "ahead"]], "flicker": []})
    pack.media = media
    return Check(pack)


def test_a_file_whose_times_are_broken_all_along_is_one_line(tmp_path):
    broken = filmed(tmp_path, twice=8).run()
    assert "12 of 100 pictures come at the same time as another" in broken and "hangs while" not in broken, broken
    assert "hangs while" in filmed(tmp_path).run()


def test_music_that_is_gone_in_a_real_file(tmp_path):
    assert "On a phone with one loudspeaker" in filmed(tmp_path, right=-1).run()
    assert "loudspeaker" not in filmed(tmp_path, right=0.5).run()


def test_a_dim_label_is_hard_to_read_too(tmp_path, monkeypatch):
    dim = event("text", "text", 1000, 5000, text="Price on request", role="label", box=[40, 40, 60, 10], colour="#555", height=9)
    monkeypatch.setattr("pavfmt.check.contrasts", lambda media, texts: [2.2 if e["data"]["role"] == "label" else None for e in texts])
    other = event("text", "text", 1500, 5000, text="On a busy ground", role="caption", box=[40, 60, 60, 10], colour="#fff", height=9)
    assert told(tmp_path, Film(), [dim, other]) == []  # one alone may be print on a shirt or a sign
    (row,) = told(tmp_path, Film(), [dim, other, dim | {"id": "t2", "data": dim["data"] | {"text": "Uptime", "box": [40, 20, 60, 10], "height": 9.4}}])
    assert "“Price on request”" in row and "1 more text" in row and "contrast is 2.2 to 1" in row


@pytest.fixture
def kept(tmp_path, monkeypatch):
    """A check of a pack with these events, and what `--save` would blur and silence."""
    from pavfmt.cover import Place

    done = {}
    monkeypatch.setattr("pavfmt.cover.save", lambda media, covers, mute, path, *more: done.update(covers=covers, mute=mute, path=path))
    monkeypatch.setattr("pavfmt.cover.follow", lambda media, things: [[Place(a, *box), Place(b, *box)] for a, b, box, _ in things])

    def make(*events, without=(), warnings=(), **source) -> Check:
        done.clear()
        about = {"file": "a.mp4", "path": "a.mp4", "width": 160, "height": 90, "fps": 25, "duration": 6000, "sound": True, "measured": [s for s in STAGES if s not in without]} | source
        shot = event("picture", "shot", 0, 6000, n=1, setup=1, brightness=50) | {"id": "S01"}
        pack = Pack(tmp_path, {"source": about, "events": [shot, *events], "links": [], "sync": {}, "pictures": [], "hangs": [], "flicker": [], "warnings": list(warnings)})
        pack.media = Film()
        return Check(pack)

    make.done = done
    return make


SECRET = [event("voice", "word", 1000 + 300 * k, 1250 + 300 * k, text=word) for k, word in enumerate("the password is harbour7lane okay".split())]
MAIL = event("text", "text", 500, 3500, text="Mail mira@castell.example", role="title", box=[20, 20, 90, 10])


def test_a_covered_video_is_never_called_free_of_what_was_found(kept, tmp_path):
    told = kept(*SECRET, MAIL).run(tmp_path / "new.mp4")
    assert kept.done["mute"] == [(1900, 2150)] and not kept.done["covers"], told  # what is said aloud is silenced, sure or not
    assert "1 stretch silent" in told and "LEFT IN" in told and "an e-mail address, mi…le 0.50-3.50" in told and "--all" in told and "castell" not in told
    told = kept(*SECRET, MAIL).run(tmp_path / "new.mp4", everything=True)
    assert len(kept.done["covers"]) == 1 and "LEFT IN" not in told
    told = kept(MAIL).run(tmp_path / "new.mp4")
    assert "Nothing private was found" not in told and "Nothing is covered" in told and "LEFT IN" in told
    told = kept().run(tmp_path / "new.mp4")
    assert "Nothing private was found" in told and "not looked for" in told and "had to be covered" not in told


@pytest.mark.parametrize("more, why", [({"without": ["text"], "warnings": ["Measuring words on screen failed: RuntimeError: x"]}, "on screen.*RuntimeError"), ({"without": ["speech"]}, "said"), ({"part": [0, 2000]}, "only 0")])
def test_no_covered_video_of_what_was_not_measured(kept, tmp_path, more, why):
    with pytest.raises(SystemExit, match=f"(?s)Nothing was written.*{why}"):
        kept(MAIL, **more).run(tmp_path / "new.mp4")
    assert not kept.done


def test_where_a_private_thing_could_not_be_followed_is_told(kept, tmp_path, monkeypatch):
    from pavfmt.cover import Place

    seen = [Place(40.0 * k, 20, 20, 90, 10, k < 25 or k > 60) for k in range(80)]
    monkeypatch.setattr("pavfmt.cover.follow", lambda media, things: [seen])
    told = kept(MAIL | {"data": MAIL["data"] | {"role": "ui"}}).run(tmp_path / "new.mp4")
    assert "could not be followed from 1.00 to 2.40" in told and "1 place blurred" in told


def test_what_was_too_small_to_read_is_named_beside_the_covered_video(kept, tmp_path):
    small = event("text", "gap", 2000, 3000, what="12 lines too small to read")
    assert "2.00-3.00 12 lines too small to read" in kept(small).run(tmp_path / "new.mp4")
