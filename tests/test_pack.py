import json
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
from PIL import Image

from pavfmt import brief, find, look, notes, sheets
from pavfmt.cli import main
from pavfmt.pack import SCHEMA, Pack, folder_for, typed

FPS, SIZE = 25, (180, 320)


@pytest.fixture(scope="session")
def video(tmp_path_factory) -> Path:
    """Three seconds: grey, then blue from 1.00 s with a white bar that slides from 1.4 to 2.0 s. A tone starts at 1.00 s."""
    path = tmp_path_factory.mktemp("clip") / "two shots.mp4"
    with av.open(str(path), "w") as box:
        pictures = box.add_stream("libx264", FPS, width=SIZE[0], height=SIZE[1], pix_fmt="yuv420p")
        sound = box.add_stream("aac", 48000)
        for i in range(3 * FPS):
            image = np.full((SIZE[1], SIZE[0], 3), (90, 90, 90) if i < FPS else (20, 40, 160), np.uint8)
            if i >= FPS:
                y = round(20 + 220 * np.clip((i - 35) / 15, 0, 1))
                image[y : y + 40, 40:140] = 255
            box.mux(pictures.encode(av.VideoFrame.from_ndarray(image, "rgb24")))
        wave = np.sin(np.arange(3 * 48000) * 2 * np.pi * 440 / 48000) * 0.3
        wave[:48000] = 0
        block = av.AudioFrame.from_ndarray(wave.astype(np.float32)[None], "fltp", "mono")
        block.rate, block.pts = 48000, 0  # without a time the encoder's lead-in is not cut off again
        box.mux(sound.encode(block))
        box.mux([*pictures.encode(None), *sound.encode(None)])
    return path


def event(kind, start, end=None, track="picture", id="", **data) -> dict:
    return {"id": id or f"{kind}1", "track": track, "kind": kind, "start": start, "end": start if end is None else end, "data": data}


def timeline(events, length=3000, **more) -> dict:
    source = {"file": "a.mp4", "path": "../a.mp4", "width": 180, "height": 320, "fps": 25, "frames": length // 40, "duration": length, "sound": True}
    return {"version": SCHEMA, "source": source | {"measured": list(brief.STAGES)}, "events": events, "links": [], "sync": {}, "absent": [], "warnings": []} | more


SHOTS = [event("shot", 0, 1000, id="S01", n=1), event("shot", 1000, 3000, id="S02", n=2), event("cut", 1000, frame=25)]


@pytest.fixture(scope="session")
def pack(video) -> Pack:
    from pavfmt.cli import finish
    from pavfmt.core import Job
    from pavfmt.pack import describe_source

    folder = folder_for(video)
    folder.mkdir()
    job = Job(video, folder)
    made = timeline(SHOTS) | {"source": describe_source(job, folder, ["shots"])}
    Pack(folder, finish(made, job, folder)).save()
    return Pack(folder)


# Brief


def test_brief_says_when_a_sound_comes_against_the_cut_and_leaves_empty_lanes_out():
    hit = event("effect", 940, 1200, "sound", shape="impact", onset=940, peak=950)
    links = [{"sound": "effect1", "picture": "cut1", "moment": "cut", "point": "onset", "offset": -60, "conf": 0.9, "also": []}]
    text = brief.render(timeline([*SHOTS, hit], links=links), [])
    assert "0.94-1.20 impact, 60 ms before the cut to S02" in text
    assert "S02 1.00-3.00 · cut" in text
    assert "said:" not in text and "text:" not in text


def test_a_very_short_shot_is_called_an_insert():
    shots = [event("shot", 0, 1000, id="S01", n=1), event("shot", 1000, 1120, id="S02", n=2, insert=True), event("shot", 1120, 3000, id="S03", n=3)]
    text = brief.render(timeline([*shots, event("cut", 1000, frame=25)]), [])
    assert "S02 1.00-1.12 3-frame insert · cut" in text and text.count("insert") == 1


def test_brief_never_claims_what_was_not_measured():
    made = timeline(SHOTS)
    made["source"]["measured"] = ["shots"]
    text = brief.render(made, [])
    assert "no speech" not in text and "sound effect" not in text.split("## Limits")[0]
    assert "Not measured: camera and motion, words on screen, people and faces, the mouse pointer, speech, music, sound effects" in text


def test_where_music_can_be_cut_is_told_once():
    music = [event("music", 0, 3000, "music", swaps=[[500, 1500, 2500], [1000, 2000]])]
    assert "- the music repeats itself, good places for a cut or a loop: from any of 0.50 · 1.50 · 2.50 it can go on at any other, the same for 1.00 · 2.00" in brief.render(timeline([*SHOTS, *music]), [])
    assert "looped" not in brief.render(timeline([*SHOTS, event("music", 0, 3000, "music")]), [])


def test_a_doubtful_tempo_is_doubtful_wherever_it_is_told():
    def told(conf):
        music = [event("music", 0, 3000, "music", tempo=92) | {"conf": conf}]
        return re.findall(r"music at (\S+) BPM", brief.render(timeline([*SHOTS, *music]), []))

    assert told(0.5) == ["92?"] and told(0.9) == ["92"]


def test_a_long_busy_video_is_split_and_every_brief_fits():
    shots = [event("shot", t, t + 2000, id=f"S{t // 2000 + 1:02d}", n=t // 2000 + 1) for t in range(0, 1_800_000, 2000)]
    talk = [event("speech", t, t + 1900, "voice", id=f"speech{t}", text="words that go on for a while " * 4, speaker="A") for t in range(0, 1_800_000, 2000)]
    made = timeline(shots + talk, 1_800_000)
    made["parts"] = brief.split(made)
    assert made["parts"][0][0] == 0 and made["parts"][-1][1] == 1_800_000
    assert all(a[1] == b[0] for a, b in zip(made["parts"], made["parts"][1:]))
    texts = [brief.render(made, []), *(brief.render(made, [], n) for n in range(len(made["parts"])))]
    assert max(map(len, texts)) <= brief.LIMIT
    assert all(s["id"] + " " in "".join(texts) for s in shots)


def test_a_shot_longer_than_a_part_is_told_in_every_part_it_runs_through():
    said = [event(kind, t, t + 3000, "voice", id=f"{kind}{t}", text=f"now{t // 1000}", speaker="V1") for t in range(0, 900_000, 10_000) for kind in ("speech", "word")]
    made = timeline([event("shot", 0, 900_000, id="S01", n=1), *said], 900_000)
    made["parts"] = brief.split(made)
    made["pictures"] = [{"kind": "sheets", "file": f"parts/{n + 1:02d}-01.webp", "start": a, "end": b, "part": n, "tokens": 9} for n, (a, b) in enumerate(made["parts"])]
    assert len(made["parts"]) > 2 and "parts/03.md" in brief.render(made, [])
    third = brief.render(made, [], 2)
    a, b = (round(ms / 1000, -1) for ms in made["parts"][2])
    assert f"now{a + 10:.0f}”" in third and f"now{b + 20:.0f}" not in third
    item = next(i for i in brief.all_items(made) if i["id"] == "P3W1")
    assert [item["start"], item["end"]] == made["parts"][2] and "S01" in item["ask"]
    assert item in brief.left(made, [{"target": "S01"}])  # who saw the first part has not seen this one


def test_a_dense_screen_keeps_what_a_viewer_reads_and_stays_one_brief():
    spots = [[i % 40 * 30, i // 40 * 20, 28, 6] for i in range(900)]
    small = [event("text", 10 * i, 10 * i + 400, "text", id=f"n{i}", text=f"node {i} alpha", role="ui", box=b, height=6) for i, b in enumerate(spots)]
    lines = ["Pavel kept bees on a hill", "when he met Irina. In 1903", "the map called him a farmer."]
    page = [event("text", 4000, 9000, "text", id=f"p{i}", text=line, role="ui", box=[900, 200 + 16 * i, 200, 11], height=11) for i, line in enumerate(lines)]
    count = [event("text", 9100 + 50 * i, 9150 + 50 * i, "text", id=f"c{i}", text=f"{19 + 10 * i}%", role="ui", box=[600, 600, 30, 9], height=9) for i in range(7)]
    made = timeline([event("shot", 0, 60_000, id="S01", n=1), *small, *page, *count], 60_000)
    assert brief.split(made) == []
    text = brief.render(made, [])
    assert "4.00-9.00 off the right: “Pavel kept bees on a hill when he met Irina. In 1903 the map called him a farmer.”" in text
    assert "“19% → 79%”" in text and "more, small or brief" in text
    assert len(text) < 16_000 and text.rstrip().endswith(brief.SPOKEN)


def test_the_overview_finds_any_sentence_title_or_sudden_thing():
    shots = [event("shot", t, t + 6000, id=f"S{t // 6000 + 1:02d}", n=t // 6000 + 1) for t in range(0, 720_000, 6000)]
    shots[50]["data"]["insert"], shots[50]["end"] = True, 300_120
    talk = [event("speech", t, t + 3000, "voice", id=f"speech{t}", text=f"sentence number {t // 6000}", speaker="V1") for t in range(0, 720_000, 6000)]
    title = event("text", 431_250, 435_000, "text", text="NO LIMITS", role="title")
    made = timeline([*shots, *talk, title], 720_000)
    made["parts"] = brief.split(made)
    overview = brief.render(made, [{"target": "P2W1", "start": 180_000, "end": 200_000, "from": "", "text": "A cook talks"}])
    assert len(made["parts"]) == 4 and len(overview) <= brief.LIMIT
    third = overview.split("parts/03.md")[1].split("parts/04.md")[0]
    assert "  431.25 (7:11) shows “NO LIMITS”" in third and "  300.00 (5:00) 3-frame insert S51" in overview
    assert "\n  0.00 V1: “sentence number 0” · 6.00 “sentence number 1” · " in overview
    assert all(re.search(rf"\b{t}\.00 (V1: )?“sentence number {t // 6}”", overview) for t in range(0, 720, 6))
    assert "saw: A cook talks" in overview


def test_the_overview_of_a_long_talk_tells_what_is_said_all_the_way():
    talk = [event("speech", t, t + 3900, "voice", id=f"speech{t}", text=f"the {t // 4000} thing we should look at before the break is rain", speaker="V1") for t in range(0, 3_600_000, 4000)]
    count = [event("text", t, t + 900, "text", id=f"n{t}", text=f"{t}", role="title") for t in range(0, 3_600_000, 1000)]
    made = timeline([event("shot", 0, 3_600_000, id="S01", n=1), *talk, *count], 3_600_000)
    made["parts"] = brief.split(made)
    overview = brief.render(made, [])
    told = [0, *(int(n) * 4 for n in re.findall(r"“the (\d+) thing", overview)), 3600]
    assert len(overview) <= brief.LIMIT and max(b - a for a, b in zip(told, told[1:])) <= 20
    assert "of what is said and shown; `pavfmt find` searches all" in overview


def test_the_overview_leaves_out_captions_and_joins_what_comes_at_once():
    talk = [event("speech", 1000, 2000, "voice", text="now add one bell", speaker="V1")]
    talk += [event("word", 1000 + 200 * i, 1150 + 200 * i, "voice", id=f"w{i}", text=w, speaker="V1") for i, w in enumerate("now add one bell".split())]
    texts = [event("text", t, t + 900, "text", id=f"t{i}", text=x, role="title") for i, (t, x) in enumerate(((1200, "Add one"), (5000, "Export"), (5001, "Version 3.9"), (8000, "Done")))]
    parts = [[0, 300_000], [300_000, 660_000]]
    pictures = [{"file": "parts/01-01.webp", "kind": "sheets", "part": 0, "start": 0, "end": 300_000, "tokens": 9}]
    text = brief.render(timeline([event("shot", 0, 660_000, id="S01", n=1), *talk, *texts], 660_000, parts=parts, pictures=pictures), [])
    assert "  1.00 V1: “now add one bell”\n  5.00 shows “Export” / “Version 3.9” · 8.00 “Done”\n" in text
    assert "parts/01.md 0.00-300.00 · S01-S01 · 0 sound effects · pictures parts/01-01.webp from 0.00\n" in text


def test_a_row_of_strokes_is_one_line_and_tells_where_it_breaks():
    times = [*range(1000, 3000, 370), *range(4000, 6000, 370)]
    row = event("effect", 1000, 5900, "sound", shape="other", band=[200, 5000], level=14, strokes=times, count=len(times), every=370)
    assert brief.tell(row) == "the same short sound of 200 to 5000 Hz 12 times, every 0.37 s, not heard 2.85-4.00, 14 dB over the rest"
    swing = event("move", 1200, 2400, id="swing", box_from=[0, 0, 40, 40], box_to=[90, 0, 40, 40], ease="linear", times=3)  # of a movement `times` is how often
    made = timeline([event("shot", 0, 8000, id="S01", n=1), row, swing], 8000)
    near = brief.around(made, 1300, 2200)
    assert "12 times, every 0.37 s, not heard 2.85-4.00, 14 dB over the rest, here at 1.37 1.74 2.11" in near and "3 times" in near
    bang = event("effect", 7000, 7100, "sound", id="bang", shape="impact", level=20)
    assert "2 sound effects, one of them a row of 12 strokes" in brief.render(timeline([event("shot", 0, 8000, id="S01", n=1), row, bang], 8000), [])
    assert "1 sound effect, a row of 12 strokes" in brief.render(timeline([event("shot", 0, 8000, id="S01", n=1), row], 8000), [])
    inside = sum(3000 <= t <= 5000 for t in times)
    assert 0 < inside < 12 and f"a row of {inside} strokes" in brief.Brief(timeline([event("shot", 0, 8000, id="S01", n=1), row], 8000), [], brief.FULL, 3000, 5000).effects()
    assert "1.00-5.90 the same short sound" in brief.render(timeline([event("shot", 0, 8000, id="S01", n=1), row], 8000), [])


def test_when_the_bass_goes_and_comes_back_stands_in_one_row():
    out = [event(kind, a, b, "music", id=f"{kind}{a}") for kind, a, b in (("bass_out", 0, 940), ("bass_out", 1500, 2600), ("stop", 2700, 3000))]
    text = brief.render(timeline([*SHOTS, event("music", 0, 3000, "music"), *out]), [])
    assert "- In the music the bass is out 0.00-0.94, 1.50-2.60, all of it is out 2.70-3.00. Each ends with the stroke that brings it back.\n" in text
    assert text.count("2.70") == 1 and "In the music" not in brief.render(timeline(SHOTS), [])


def test_no_sound_effects_is_not_counted_as_a_fact_where_they_can_be_missed():
    missed = event("gap", 0, 3000, "sound", what="sound effects under the words: short ones are missed")
    text = brief.render(timeline([*SHOTS, missed]), [])
    assert "0 sound effects, not counting soft ones under words or music" in text and "## Not known\n- sound effects under the words" in text
    assert "not counting" not in brief.render(timeline(SHOTS), [])


def test_print_on_things_is_told_after_what_was_added():
    texts = [event("text", 1100, 2000, "text", id="text1", text="ALMOND", role="scene", box=[9, 9, 9, 9])]
    texts += [event("text", 1200, 1900, "text", id="text2", text="Step 2", role="title")]
    text = brief.render(timeline(SHOTS + texts), [])
    assert " · 2 texts read" in text
    assert "text: 1.20-1.90 “Step 2” · print: 1.10-2.00 “ALMOND”" in text


@pytest.mark.parametrize(
    ("ease", "curve", "power"),
    [("in", ["cubic", "quad"], lambda p: p**3), ("out", ["quad"], lambda p: 1 - (1 - p) ** 2), ("in-out", ["expo"], lambda p: np.where(p < 0.5, 32 * p**6, 1 - 32 * (1 - p) ** 6)), ("overshoot", ["back"], lambda p: 1 + 2.70158 * (p - 1) ** 3 + 1.70158 * (p - 1) ** 2)],
)
def test_a_curve_is_given_as_numbers_that_draw_it(ease, curve, power):
    x1, y1, x2, y2 = brief.bezier({"ease": ease, "curve": curve, "overshoot": 10})
    s, p = np.linspace(0, 1, 1000), np.linspace(0, 1, 50)
    along = lambda a, b: 3 * (1 - s) ** 2 * s * a + 3 * (1 - s) * s**2 * b + s**3
    assert np.abs(np.interp(p, along(x1, x2), along(y1, y2)) - power(p)).max() < 0.02
    slide = event("move", 1200, 1800, box_from=[0, 0, 9, 9], box_to=[90, 0, 9, 9], ease=ease, curve=curve)
    assert "cubic-bezier(" in brief.around(timeline([*SHOTS, slide]), 1200, 1800)


@pytest.mark.parametrize("fps", [23.976, 29.97, 30, 60])
def test_the_printed_time_of_a_frame_leads_to_that_frame(fps):
    times = np.arange(200) * 1000 / fps
    film = type("Film", (), {"times": times, "frame_ms": 1000 / fps})
    assert [sheets.frame_at(film, float(brief.clock(ms)) * 1000) for ms in times] == list(range(200))
    assert sheets.frame_at(film, times[7] + 0.6 * film.frame_ms) == 7


def test_a_spring_is_given_as_the_css_that_draws_it():
    slide = event("move", 1200, 1800, box_from=[0, 0, 9, 9], box_to=[90, 0, 9, 9], ease="spring", overshoot=25)
    (css,) = re.findall(r"linear\((.+?)\)", brief.around(timeline([*SHOTS, slide]), 1200, 1800))
    steps = np.array([float(n) for n in css.split(",")])
    assert steps[0] == 0 and steps[-1] == 1 and abs(steps.max() - 1.25) < 0.02 and steps[steps.argmax() :].min() < 1


def test_a_moment_lists_what_is_there_and_how_far_the_neighbours_are():
    said = event("word", 1200, 1500, "voice", text="hello", speaker="A")
    text = brief.around(timeline([*SHOTS, said]), 1300, 1300)
    assert "1.20-1.50 voice: “hello”" in text
    assert "cut: 300 ms before: 1.00" in text


def test_a_phrase_is_found_over_several_captions_and_in_speech():
    texts = [event("text", 100, 500, "text", id="text1", text="a weather-beaten"), event("text", 120, 500, "text", id="text2", text="Sailor")]
    words = [event("word", t, t + 90, "voice", id=f"word{t}", text=w, speaker="V1") for t, w in ((1200, "weather"), (1300, "beaten"), (1400, "sailor,"))]
    found = find.lines(timeline(SHOTS + texts + words), [], "weather-beaten sailor")
    assert found.splitlines() == ["0.10-0.50 shown in S01: “a weather-beaten”", "1.20-1.49 said in S02: “weather beaten sailor,”"]
    assert find.lines(timeline(SHOTS), [], "banana") == ""


@pytest.mark.parametrize(
    ("offset", "old_voice_ends", "says"),
    [(-300, 600, "J-cut: the next voice starts 300 ms before the picture"), (500, 1400, "goes on from S01"), (500, 900, None)],
)
def test_a_voice_over_a_cut_is_told(offset, old_voice_ends, says):
    talk = [event("speech", 0, old_voice_ends, "voice", id="speech1", text="a", speaker="A")]
    talk += [event("speech", 1000 + offset, 2500, "voice", id="speech2", text="b", speaker="B")]
    sync = {"voice_at_cuts": [{"cut": "cut1", "voice": "early" if offset < 0 else "late", "offset": offset}]}
    text = brief.render(timeline(SHOTS + talk, sync=sync), [])
    assert says in text if says else "J-cut" not in text and "goes on from" not in text


# Pictures


def test_a_picture_wider_than_the_strip_is_shown_once():
    assert sheets.strip_times(120, 0, 3000) == [0] and len(sheets.strip_times(16 / 9, 0, 3000)) > 5


@pytest.mark.parametrize("ratio", [9 / 16, 16 / 9, 1, 4 / 5, 21 / 9])
@pytest.mark.parametrize("area", [28, 144, 600])
def test_sheets_fit_every_reader(ratio, area):
    w, h = sheets.slot(ratio, area)
    cols, rows = sheets.grid(w, h + sheets.TILE)
    assert w % 28 == h % 28 == 0
    assert sheets.fits(cols * w, rows * (h + sheets.TILE))
    assert abs(w / h / ratio - 1) < 0.25


def test_pack_pictures_are_small_enough_and_show_the_cut(pack):
    assert {p["kind"] for p in pack.timeline["pictures"]} == {"sheets"}  # single frames and the sound are drawn when somebody asks
    for p in pack.timeline["pictures"]:
        file = pack.folder / p["file"]
        assert file.stat().st_size <= sheets.BYTES
        assert sheets.tokens(*Image.open(file).size) == p["tokens"]
        assert sheets.fits(*Image.open(file).size)
    first = next(p for p in pack.timeline["pictures"] if p["kind"] == "sheets")
    assert 300 <= first["times"][0] < 1000 <= min(t for t in first["times"] if t >= 1000) <= 1900, "each shot is shown once it has settled"
    assert sum(1400 <= t <= 2040 for t in first["times"]) >= 2, "the sliding bar needs more than one frame"


def test_accents_are_no_boxes_on_the_sheets(monkeypatch):
    boxes = lambda text: [bytes(sheets.font(20, text).getmask(c)) for c in ("\uffff", *text)]
    for text in ("señor, ¿qué?", "für 5 €", "a — b", "Łódź"):
        box, *drawn = boxes(text)
        assert box not in drawn, text
    monkeypatch.setattr(sheets, "FONTS", {})
    sheets.font.cache_clear()
    assert sheets.readable("señor é") == "senor e" and sheets.readable("plain “text”…") == "plain “text”…"
    sheets.font.cache_clear()


def test_what_is_new_on_a_still_screen_is_shown_enlarged():
    def screen(*blocks, by=30):
        made = np.zeros(240 + 120, np.float32)
        made[list(blocks)] = by
        return made

    news = lambda *frames: sheets.news(np.stack(frames), 1920, 1080)
    typed = screen(129, 130, 149, 150)
    x, y, w, h = news(screen(), typed)[1]
    assert x <= 9 * 96 and x + w >= 11 * 96 and y <= 6 * 90 and y + h >= 8 * 90 and 600 < w < 800 and abs(w / h - 16 / 9) < 0.01
    pointer = typed.copy()
    pointer[5] = 5
    assert news(screen(), pointer) == {1: [x, y, w, h]}
    assert news(screen(), screen(*range(150))) == news(screen(), screen()) == {}  # it scrolls, or nothing is new
    assert news(screen(), screen(0))[1][:2] == [0, 0]
    both = news(screen(), typed, typed + screen(133, 153))  # two fields of one dialog: the same part for both
    assert both[1] == both[2] and both[1][0] + both[1][2] >= 14 * 96
    apart = news(screen(), screen(0), screen(0, 239))
    assert apart[1][:2] == [0, 0] and apart[2][0] > 1000


def test_the_brief_says_what_an_enlarged_part_is():
    page = {"file": "sheets/01.webp", "kind": "sheets", "start": 0, "end": 3000, "tokens": 900}
    told = lambda **more: brief.render(timeline(SHOTS, pictures=[page | more]), [])
    assert "“part”: only where something is new, enlarged. 900 tokens" in told(closer=[[1500.0, 1, 2, 3, 4]]) and "“part”" not in told()


def test_a_view_that_comes_back_in_a_long_talk_takes_no_new_frame():
    times, looks = np.arange(0, 180_000, 200.0), np.zeros((900, 40), np.float32)
    shots = [event("shot", t, t + 10_000, id=f"S{n}", n=n, setup=1 + n % 2) for n, t in enumerate(range(0, 180_000, 10_000), 1)]
    for n in range(0, 18, 2):
        looks[50 * n : 50 * n + 50] = 90  # the other camera
    looks[620:640, :20] = 200  # once somebody gets up
    pick = lambda end: times[sheets.choose(timeline(shots, 180_000), times, looks, np.ones(900), 0, end, 60)]
    assert len(pick(180_000)) == 3 and any(124_000 <= ms < 128_000 for ms in pick(180_000))
    assert len(pick(60_000)) == 6  # a short one shows each shot


@pytest.mark.parametrize(("count", "rows", "cols"), [(1, 9, 1), (2, 9, 2), (10, 9, 5), (7, 9, 4), (36, 9, 6), (10, 1, 6)])
def test_a_page_with_few_frames_has_no_empty_half(count, rows, cols):
    assert sheets.columns(count, 6, rows) == cols


def test_noise_stays_under_the_size_limit(tmp_path):
    noise = np.random.default_rng(0).integers(0, 255, (1568, 1568, 3), np.uint8)
    sheets.save(Image.fromarray(noise), tmp_path / "a.webp")
    assert (tmp_path / "a.webp").stat().st_size <= sheets.BYTES


def test_more_shots_than_cells_are_taken_from_the_whole_video():
    times = np.arange(0, 100_000, 100.0)
    shots = [event("shot", t, t + 1000, id=f"S{t // 1000}", n=t // 1000 + 1) for t in range(0, 100_000, 1000)]
    looks = np.random.default_rng(0).uniform(0, 255, (len(times), 40)).astype(np.float32)
    few = sheets.choose(timeline(shots, 100_000), times, looks, np.ones(len(times)), 0, 100_000, 20)
    every = sheets.choose(timeline(shots, 100_000), times, looks, np.ones(len(times)), 0, 100_000, 120)
    assert len(few) == 20 and times[few][-1] >= 99_000
    assert {int(t // 1000) for t in times[every]} == set(range(100))


def test_a_wild_stretch_does_not_take_the_cells_of_a_calmer_one():
    times = np.arange(0, 32_000, 40.0)
    rng = np.random.default_rng(0)
    looks = np.cumsum(rng.normal(0, 1, (800, 40)), 0).astype(np.float32)  # calm: slowly something else
    looks[200:340] = rng.normal(0, 60, (140, 40))  # wild: always new
    picked = times[sheets.choose(timeline([event("shot", 0, 32_000, id="S01", n=1)], 32_000), times, looks, np.ones(800), 0, 32_000, 20)]
    assert len(picked) == 20 and np.diff([0, *picked, 32_000]).max() <= 4900
    still = times[sheets.choose(timeline([event("shot", 0, 32_000, id="S01", n=1)], 32_000), times, np.zeros((800, 40), np.float32), np.ones(800), 0, 32_000, 20)]
    assert len(still) == 1  # nothing to see twice


def test_the_pages_show_what_is_seen_when_a_lone_or_a_loud_sound_comes():
    sound = lambda t, conf=0.9, **data: event("effect", t, t + 200, "sound", id=f"e{t}", **data) | {"conf": conf}
    row = [sound(t, level=3, same=1) for t in range(10_000, 14_000, 400)]  # strokes that come one after the other
    sounds = [sound(3030, level=2), *row, sound(20_030, 0.5, level=20), sound(25_030, level=9, same=2), sound(25_630, level=9, same=2)]
    assert [e["start"] for e in sheets.lone(sounds)] == [3030, 20_030, 25_030]
    times, looks = np.arange(0, 32_000, 40.0), np.zeros((800, 40), np.float32)  # nothing else gives a reason to show it
    picked = times[sheets.choose(timeline([event("shot", 0, 32_000, id="S01", n=1), *sounds], 32_000), times, looks, np.ones(800), 0, 32_000, 20)]
    assert [t for t in picked if t > 1500] == [3000, 25_000]  # the frame on screen then, and none for a sound that is not sure


def test_sound_that_outlasts_the_picture_does_not_cost_the_sheets():
    times, one = np.arange(20) * 100.0, [event("shot", 0, 10_000, id="S01", n=1)]
    looks = np.repeat(np.arange(20, dtype=np.float32)[:, None] * 0.3, 40, 1)
    picked = sheets.choose(timeline(one, 10_000), times, looks, np.ones(20), 0, 10_000, 20)
    assert picked == sorted(set(picked)) and max(picked) < 20
    assert sheets.choose(timeline(one, 10_000), times, looks, np.ones(20), 5000, 10_000, 20) == []  # a part without a picture
    long = np.arange(200) * 100.0  # one slow change of 20 s, seen as often whether the sound stops with it or not
    slow = np.repeat(np.linspace(0, 6, 200, dtype=np.float32)[:, None], 40, 1)
    count = lambda end: len(sheets.choose(timeline(one, end), long, slow, np.ones(200), 0, end, 20))
    assert count(55_000) == count(20_000) > 1


def test_many_titles_get_more_pages():
    texts = [event("text", t, t + 900, "text", id=f"text{t}", text=f"title {t}", role="title") for t in range(0, 30_000, 1000)]
    assert sheets.moments(timeline([*SHOTS, *texts], 30_000), 0, 30_000) == 30
    assert sheets.moments(timeline(SHOTS), 0, 3000) == 2


def test_a_caption_is_shown_when_its_line_is_complete():
    words = [{"text": w, "start": s, "end": 1500} for w, s in (("one", 500), ("two", 700), ("three", 900))]
    line = event("text", 500, 1500, "text", text="one two three", role="caption", words=words)
    times = np.arange(0, 3000, 40.0)
    picked = sheets.choose(timeline([*SHOTS[:1], line]), times, np.zeros((len(times), 40), np.float32), np.ones(len(times)), 0, 3000, 18)
    assert any(900 < t < 1500 for t in times[picked])


# Commands


def test_look_gives_the_frame_that_was_on_screen(pack):
    found = look.look(pack, "1.05")
    assert "frame 26 at 1.04 (asked 1.05)" in found
    pixel = np.array(Image.open(pack.folder / "look/1.04.webp"))[300, 20]
    assert abs(pixel.astype(int) - (20, 40, 160)).max() < 25


def test_look_crops_from_the_original_and_shows_every_frame(pack):
    look.look(pack, "1.2", box=[40, 20, 100, 40])
    crop = Image.open(pack.folder / "look/1.20_40-20-100-40.webp")
    assert crop.width % 100 == crop.height % 40 == 0
    assert np.array(crop)[crop.height // 2, crop.width // 2].min() > 230
    assert "10 frames, 1.40 to 1.76" in look.look(pack, "1.4-1.8", every=True)


def test_look_says_which_frames_are_damaged(pack, monkeypatch):
    whole = pack.media.frames
    monkeypatch.setattr(pack.media, "frames", lambda *a, **k: (f for f in whole(*a, **k) if not 20 <= f.index < 30))
    assert "frame 35 at 1.40" in (told := look.look(pack, "1.0,1.4")) and "The frame at 1.00 cannot be read" in told
    with pytest.raises(SystemExit, match="No frame of that stretch"):
        look.look(pack, "0.9-1.1")


def test_a_stretch_tells_beats_in_one_row_and_words_with_their_sentence():
    beats = [event("beat", 500 * n, 500 * n, "music", id=f"b{n}", down=n % 4 == 0) | {"err": 8} for n in range(6)]
    words = [event("word", 1100 + 300 * n, 1300 + 300 * n, "voice", id=f"w{n}", text=w, speaker="V1") for n, w in enumerate("bring the lamp".split())]
    made = timeline([*SHOTS, *beats, event("speech", 1100, 1900, "voice", text="bring the lamp", speaker="V1"), *words])
    stretch, moment = brief.around(made, 0, 3000), brief.around(made, 1500, 1500)
    assert "  beats, * the first of a bar: 0.00* 0.50 1.00 1.50 2.00* 2.50" in stretch and "1.10 bring 1.40 the 1.70 lamp" in stretch and stretch.count("lamp") == 1
    assert "beat" in moment.splitlines()[1] + moment.splitlines()[2] + moment.splitlines()[3] and "±" not in stretch


def test_listen_leaves_out_pictures_and_beats_but_no_word_that_is_said():
    events = [event("speech", 1000, 2000, "voice", text="Now beat the eggs"), event("beat", 1500, 1500, "music", down=True), event("camera", 1000, 2000, move="rotate", amount=7)]
    heard = brief.around(timeline([*SHOTS, *events]), 1000, 2000, heard=True)
    assert "Now beat the eggs" in heard and "first of its bar" not in heard and "turns" not in heard and "cut" not in heard


def test_listen_tells_where_the_sound_jumps_up_outside_of_words():
    rng, t = np.random.default_rng(0), np.arange(3 * 48000) / 48000
    wave = rng.normal(0, 0.003, len(t))
    wave += (t > 0.5) * np.exp(-(t - 0.5).clip(0) * 12) * 0.4 * np.sin(2 * np.pi * 80 * t)  # a boom
    wave[round(1.2 * 48000) : round(1.23 * 48000)] += rng.normal(0, 0.1, round(0.03 * 48000))  # a click
    wave += ((t > 2) & (t < 2.4)) * 0.3 * np.sin(2 * np.pi * 300 * t)  # a word
    rows = look.rises(wave.astype(np.float32), [(2000, 2400)])
    assert [name for _, _, name in rows] == ["low", "middle and high"]
    assert abs(rows[0][0] - 500) < 12 and abs(rows[1][0] - 1200) < 12 and rows[0][1] > 15


def test_listen_cuts_the_sound_on_the_picture_clock(pack):
    look.listen(pack, "0.9-1.4")
    with wave.open(str(pack.folder / "look/sound_0.90-1.40.wav")) as f:
        heard = np.frombuffer(f.readframes(-1), np.int16).reshape(-1, 2)[:, 0].astype(float)
    assert len(heard) == 24000 and np.flatnonzero(np.abs(heard) > 2000)[0] / 48 == pytest.approx(100, abs=3)


def test_listen_tells_the_sudden_rises_of_a_busy_stretch_too(pack, monkeypatch):
    monkeypatch.setattr(look, "at", lambda *_, **more: "\n".join(f"line {i}" for i in range(90)))
    told = look.listen(pack, "0.5-2").splitlines()
    assert "10 more" in told[-2] and "sudden rises" in told[-1] and "1.0" in told[-1] and len(told) == 84  # two files and 80 lines before these


def test_only_what_a_viewer_notices_is_told_and_the_rest_is_counted():
    small = [event("move", 1100 + 10 * i, 1400, id=f"move{i}", box_from=[10, 10, 4, 4], box_to=[14, 10, 4, 4]) for i in range(7)]
    large = event("move", 1200, 1700, id="move9", box_from=[0, 0, 90, 90], box_to=[90, 200, 90, 90], ease="out")
    text = brief.render(timeline([*SHOTS, *small, large]), [])
    assert "1.20-1.70 something moves top left → bottom right, slowing down · 7 smaller movements" in text


def test_the_look_captions_share_is_told_once():
    usual = {"role": "caption", "box": [60, 20, 60, 30], "height": 27, "colour": "#fefefe", "highlight": "#ffd400"}
    names = [event("text", 100 * i, 100 * i + 100, "text", id=f"text{i}", text=f"name {i}", **usual) for i in range(4)]
    odd = event("text", 2000, 2900, "text", id="text9", text="other", role="caption", box=[60, 250, 60, 60], height=60, colour="#d01010")
    text = brief.render(timeline([*SHOTS, *names, odd]), [])
    assert "0.10 “name 1” ·" in text and "“other”, bottom, red" in text
    assert "Captions: 5, usually 2 words at a time, white, the newest word is yellow, top" in text


def test_diff_and_listen_write_their_files(pack):
    look.look(pack, "1.40,1.60", diff=True)
    look.listen(pack, "0.5-2")
    assert {f.name for f in (pack.folder / "look").iterdir()} >= {"1.40_1.60_diff.webp", "sound_0.50-2.00.webp", "sound_0.50-2.00.wav"}


def test_the_brief_names_what_draws_a_frame_and_the_sound():
    page = {"file": "sheets/01.webp", "kind": "sheets", "start": 0, "end": 3000, "tokens": 900}
    made = timeline(SHOTS, pictures=[page])
    assert "`pavfmt look PACK 6.75` draws that frame in full size, `pavfmt listen PACK 6-9`" in brief.render(made, [])
    made["source"]["sound"] = False
    assert "full size." in brief.render(made, []) and "listen" not in brief.render(made, [])


@pytest.mark.parametrize("shown, best", [([100, 480, 900, 1300, 2100], [480, 2100]), ([1990], [0, 1990]), ([], [0, 1000])])
def test_one_frame_stands_for_each_shot(shown, best):
    """The one on the sheets that is nearest to its middle, or its first."""
    page = {"file": "sheets/01.webp", "kind": "sheets", "start": 0, "end": 3000, "times": shown, "tokens": 900}
    assert sheets.stands_for(timeline(SHOTS, pictures=[page])) == best


def test_once_all_shots_are_described_nobody_is_sent_to_the_pictures():
    page = {"file": "sheets/01.webp", "kind": "sheets", "start": 0, "end": 3000, "tokens": 900}
    note = lambda target: {"target": target, "start": 0, "end": 900, "from": "", "text": "a cook at a stove"}
    told = lambda *targets: brief.render(timeline(SHOTS, pictures=[page]), [note(t) for t in targets])
    assert "stands in the pictures, not in this text" in told() and "sheets/01.webp: open now" in told()
    assert "as `saw`: 1 of 2 shots" in told("S01") and "open now" in told("S01")
    assert "2 of 2 shots" in told("S01-S02") and "sheets/01.webp: open for what `saw` leaves open" in told("S01-S02")


def test_notes_reach_the_brief_and_unsupported_ones_do_not(pack, tmp_path):
    lines = tmp_path / "notes.txt"
    lines.write_text("S01 | sheets/01.webp | A plain grey wall\nS02 | look/0.48.webp | wrong picture\n1.4-2.0 | sheets/01.webp | The bar slides down\n", "utf-8")
    answer = notes.note(pack, [str(lines)])
    text = (pack.folder / "brief.md").read_text("utf-8")
    assert answer.startswith("2 saved") and "look/0.48.webp does not show 1.00-3.00" in answer
    assert "  saw: A plain grey wall" in text and "  saw 1.40-2.00: The bar slides down" in text
    assert "wrong picture" not in text
    assert "1 of 2 shots" in text
    still = notes.open_items(pack, "")
    assert "W1 S01-S02 in sheets/01.webp" in still and "W2 0.00-3.00 Last: what is it for" in still
    assert notes.open_items(pack, "P1W") == "Nothing is open."


@pytest.mark.parametrize("box", [["--box", "40,20,100,40"], ["--box", "40,", "20,", "100,", "40"]])
def test_several_times_at_once_and_a_box_in_any_shell(pack, capsys, box):
    main(["look", str(pack.folder), *box, "1.2", "1.4-1.6", "--every"] if len(box) == 2 else ["look", str(pack.folder), "1.2", "1.4-1.6", "--every", *box])
    found = capsys.readouterr().out
    assert "1.20_40-20-100-40.webp" in found and " frames, 1.40 to 1.5" in found
    main(["at", str(pack.folder), "0.5,1.0-1.2"])
    assert capsys.readouterr().out.count("· S0") == 2


def test_look_and_listen_take_words_for_the_time_they_are_said(tmp_path, monkeypatch):
    from pavfmt.cli import closer

    said = [event("word", t, t + 200, "voice", id=f"w{t}", text=w) for t, w in ((800, "a"), (900, "couple"), (1100, "hours"), (2500, "hours"))]
    caption = event("text", 850, 1350, "text", text="couple hours", role="caption", box=[0, 0, 9, 9])
    pack = Pack(tmp_path, timeline([*SHOTS, *said, caption]))
    assert notes.moments(pack, ["1.5", "couple hours"], spans=False) == ["1.500", "0.95", "1.15"]  # one in each shot, the caption adds none
    assert notes.moments(pack, ["hours", "2-3"], spans=True) == ["1.10-1.30", "2.50-2.70", "2.000-3.000"]
    with pytest.raises(SystemExit, match="not said, shown or heard(.|\n)*Give a time"):
        notes.moments(pack, ["6.5x"], spans=False)
    asked = []
    monkeypatch.setattr(Pack, "open", lambda given: pack)
    monkeypatch.setattr(look, "look", lambda pack, given, *rest: asked.append(given) or "")
    monkeypatch.setattr(look, "listen", lambda pack, given: asked.append(given) or "")
    closer(["look", "a.pavfmt", "couple", "hours"])
    closer(["look", "a.pavfmt", "couple hours", "--every"])
    closer(["listen", "a.pavfmt", "couple hours"])
    assert asked == ["0.95,1.15", "0.90-1.30", "0.40-1.80"]


def test_three_and_more_frames_share_a_sheet_and_one_or_two_come_full_size(pack):
    two, seven = look.look(pack, "0.5,1.5"), look.look(pack, "0.2,0.6,1.0,1.4,1.8,2.2,2.6")
    assert two.count("frame ") == 2 and "look/0.48.webp" in two.replace("\\", "/")
    assert " frames, 0.20 to 2.20" in seven and "Left out, because they show nothing new" in seven and "alone, or with --box" in seven  # the bar has stopped by then
    assert look.look(pack, "0.2,0.6,1.0", [40, 20, 60, 60]).count("frame ") == 3  # a crop is cheap by itself


def test_frames_are_saved_as_pictures_of_their_own_in_the_order_they_were_asked_for(pack, tmp_path, capsys):
    folder = tmp_path / "guide für alle"
    folder.mkdir()
    (folder / "01_notes.txt").write_text("mine", "utf-8")
    main(["look", str(pack.folder), "1.52", "0.2", "0:02", "--save", str(folder)])
    told = capsys.readouterr().out.splitlines()
    assert [Path(line.split(" · ")[0]).name for line in told] == ["01_1.52.png", "02_0.20.png", "03_2.00.png"]
    assert told[1].endswith("02_0.20.png · 0.20 · S01") and told[2].endswith(" · 2.00 · S02") and (folder / "01_notes.txt").read_text("utf-8") == "mine"
    one, two = (np.array(Image.open(folder / name)) for name in ("01_1.52.png", "02_0.20.png"))
    assert one.shape == (SIZE[1], SIZE[0], 3) and one[300, 20, 2] > 120 > two[300, 20, 2]  # blue, then grey, at full size
    main(["look", str(pack.folder), "--save", str(folder / "crops"), "1.4-1.52", "--every", "--box", "40,20,60,60"])
    assert [p.name for p in sorted((folder / "crops").iterdir())] == ["01_1.40_40-20-60-60.png", "02_1.44_40-20-60-60.png", "03_1.48_40-20-60-60.png"]
    assert Image.open(folder / "crops/01_1.40_40-20-60-60.png").size == (60, 60) and "tokens" not in capsys.readouterr().out


def test_a_saved_picture_somebody_drew_on_is_kept(pack, tmp_path):
    again = lambda: main(["look", str(pack.folder), "0.2", "1.52", "--save", str(tmp_path / "guide")])
    again()
    again()  # nobody touched them: they may be made anew
    drawn = tmp_path / "guide/02_1.52.png"
    Image.new("RGB", (9, 9), "red").save(drawn)
    (tmp_path / "guide/01_0.20.png").unlink()
    with pytest.raises(SystemExit, match="02_1.52.png is there already.*nothing is overwritten"):
        again()
    assert Image.open(drawn).size == (9, 9) and [p.name for p in (tmp_path / "guide").iterdir()] == ["02_1.52.png"]


def test_saving_needs_a_folder_and_goes_with_look_alone(pack, tmp_path):
    (tmp_path / "a.txt").write_text("x", "utf-8")
    for folder in (tmp_path / "a.txt", tmp_path / "a.txt" / "deeper"):
        with pytest.raises(SystemExit, match="cannot be made"):
            main(["look", str(pack.folder), "1.52", "--save", str(folder)])
    with pytest.raises(SystemExit, match="--save goes with look"):
        main(["at", str(pack.folder), "1.52", "--save", str(tmp_path)])
    with pytest.raises(SystemExit, match="--diff"):
        main(["look", str(pack.folder), "1.4,1.52", "--diff", "--save", str(tmp_path)])


def test_many_short_stretches_share_sheets(pack, capsys):
    main(["look", str(pack.folder), "0.9-1.1", "1.4-1.6", "2.0-2.2", "2.5-2.7", "--every"])
    found = capsys.readouterr().out.strip().splitlines()
    assert len(found) == 3 and "frames, 0.88 to 2.48" in found[0] and "nothing new: 13 frames" in found[1]


def test_a_sheet_costs_by_what_it_shows(pack):
    cost = lambda told: int(re.search(r"([\d,]+) tokens", told)[1].replace(",", ""))
    assert cost(look.look(pack, "1.4-1.8", every=True)) < 1_900 and cost(look.look(pack, "1.5")) < 1_300
    still = look.look(pack, "0.1-0.9", every=True)  # a grey wall: one frame says it all
    assert "1 frame, 0.08 to 0.08" in still and "nothing new: 20 frames" in still and cost(still) < 700
    look.look(pack, "0.9-1.1 2.5-2.7", fps=5)


def test_notes_in_other_encodings_and_folders_that_cannot_be_written(pack, tmp_path, video, monkeypatch, capsys):
    file = tmp_path / "notes.txt"
    file.write_text("0.5 | sheets/01.webp | grey, naïve\n", "utf-16")
    assert notes.note(pack, [str(file)]).startswith("1 saved")
    file.write_bytes(b"\xe9\x80 | x")
    with pytest.raises(SystemExit, match="is not UTF-8 text"):
        notes.note(pack, [str(file)])

    def denied(path, *_, **__):
        raise PermissionError(13, "Access is denied", str(path))

    monkeypatch.setattr("pavfmt.pack.write", denied)
    main([str(pack.folder)])
    assert capsys.readouterr().out.startswith("# two shots.mp4")
    monkeypatch.setattr(Path, "mkdir", denied)
    with pytest.raises(SystemExit, match="Cannot write"):
        main([str(video), "--out", str(tmp_path / "new")])


def test_a_pack_of_an_older_version_is_measured_again_and_can_still_be_read(pack, video, tmp_path, capsys):
    old = Pack(pack.folder, pack.timeline | {"version": SCHEMA - 1, "pictures": [*pack.timeline["pictures"], {"kind": "film", "file": "film/01.webp", "start": 0, "end": 3000, "tokens": 9}]})
    assert pack.fits(video) and not old.fits(video)
    assert "film/" not in old.render() and "S02" in old.render()
    shutil.copytree(pack.folder, tmp_path / "a.pavfmt")
    (tmp_path / "a.pavfmt" / "timeline.json").write_text(json.dumps(old.timeline), "utf-8")
    assert "S02" in notes.at(Pack.open(str(tmp_path / "a.pavfmt")), "1.5") and "made by an older pavfmt" in capsys.readouterr().err


def test_a_recording_without_a_picture_is_told_as_one(tmp_path):
    from pavfmt.check import Check

    said = [event("word", t, t + 300, "voice", id=f"word{t}", text=w, speaker="V1") for t, w in ((500, "Good"), (900, "morning."))]
    heard = timeline([*said, event("speech", 500, 1200, "voice", text="Good morning.", speaker="V1"), event("effect", 2000, 2100, "sound", conf=0.3, shape="click")])
    heard["source"] |= {"picture": False, "width": 0, "height": 0, "measured": ["speech", "music", "sound"]}
    text = brief.render(heard, [])
    assert "sound only" in text and "0.90 morning" in text
    assert not re.search("frame|sheet|camera|cuts|0x0|Not measured", text)
    assert "on screen" not in brief.settle(brief.items(heard))
    monkey = Pack(tmp_path, heard)
    monkey.media = type("M", (), {"has_picture": False, "path": tmp_path / "gone.mp3", "audio": lambda *_, mend: np.ones((3 * 48000, 2), np.float32) / 9})()
    assert "black" not in Check(monkey).run()
    with pytest.raises(SystemExit, match="only sound"):
        look.look(monkey, "1.5")


def test_every_command_measures_a_new_video_first(tmp_path, video, pack, monkeypatch, capsys):
    from pavfmt import cli

    new = tmp_path / "new.mp4"
    shutil.copy(video, new)
    made = []
    monkeypatch.setattr(cli, "make", lambda path, *rest: made.append(path) or shutil.copytree(pack.folder, folder_for(path)))
    for _ in range(2):
        main(["at", str(new), "1.5"])
        assert "S02" in capsys.readouterr().out
    assert made == [new]
    with pytest.raises(SystemExit, match="No pack at .*gone.mp4"):
        main(["at", str(tmp_path / "gone.mp4"), "1.5"])


@pytest.mark.parametrize("version", [4, SCHEMA])
def test_a_video_that_was_replaced_is_measured_again_and_one_that_was_only_touched_is_not(version, tmp_path, video, pack, monkeypatch, capsys):
    from pavfmt import cli, library

    clip, folder = tmp_path / video.name, folder_for(tmp_path / video.name)
    shutil.copy(video, clip)
    shutil.copytree(pack.folder, folder)
    (folder / "timeline.json").write_text(json.dumps(pack.timeline | {"version": version}), "utf-8")
    made = []
    monkeypatch.setattr(cli, "make", lambda path, out, *_, **__: made.append((path.resolve(), out.resolve())))
    os.utime(clip, (1, 1))
    for given in (clip, folder):
        main(["at", str(given), "1.5"])
    assert not made and "changed" not in capsys.readouterr().err
    assert library.shelf(tmp_path)[1] == []
    clip.write_bytes(clip.read_bytes() + b"one more")
    for given in (clip, folder):
        main(["at", str(given), "1.5"])
        assert made.pop() == (clip.resolve(), tmp_path.resolve()) and "has changed since it was measured" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="Nothing in .* is measured yet. It has 1 video"):
        library.shelf(tmp_path)


def test_a_pack_kept_under_another_name_never_shows_the_video_that_came_after(tmp_path, video, pack, monkeypatch, capsys):
    from pavfmt import cli

    first = tmp_path / "first edit.pavfmt"
    shutil.copytree(pack.folder, first)
    (tmp_path / video.name).write_bytes(video.read_bytes() + b"one more")
    monkeypatch.setattr(cli, "make", None)
    main(["at", str(first), "1.5"])
    told = capsys.readouterr()
    assert "S02" in told.out and "an earlier version of two shots.mp4" in told.err
    with pytest.raises(SystemExit, match="an earlier version of two shots.mp4"):
        main(["look", str(first), "1.5"])


@pytest.mark.parametrize(
    "said",
    [
        {"path": "../../home/holiday.mp4"},
        {"path": "../../home/holiday.mp4", "id": None, "stamp": None},
        {"path": "ABSOLUTE"},
        {"path": "../gone.mp4", "file": "../home/holiday.mp4"},
    ],
)
def test_a_pack_from_a_stranger_opens_no_other_video_of_whoever_gets_it(tmp_path, video, pack, monkeypatch, said):
    from pavfmt import cli

    private, sent = tmp_path / "home/holiday.mp4", tmp_path / "mail/clip.mp4.pavfmt"
    private.parent.mkdir()
    private.write_bytes(video.read_bytes() + b"mine")
    shutil.copytree(pack.folder, sent)
    monkeypatch.setattr(cli, "make", lambda *_, **__: pytest.fail("it was measured"))
    for version in (pack.timeline["version"], 2):  # one of an older version cannot tell which video it was
        found = json.loads((pack.folder / "timeline.json").read_text("utf-8"))
        found["source"] |= {key: private.as_posix() if value == "ABSOLUTE" else value for key, value in said.items()}
        found["version"] = version
        (sent / "timeline.json").write_text(json.dumps(found), "utf-8")
        assert Pack(sent).places == []
        for given in (["look", str(sent), "1.5"], ["listen", str(sent), "1-2"]):
            with pytest.raises(SystemExit, match="The video is gone, or"):
                main(given)


def test_a_pack_far_from_its_video_opens_that_one_and_no_other(tmp_path, video, pack):
    clip, far = tmp_path / "films/clip.mp4", tmp_path / "packs/2027/clip.mp4.pavfmt"
    clip.parent.mkdir()
    shutil.copy(video, clip)
    shutil.copytree(pack.folder, far)
    there = Pack(far)
    there.timeline["source"] |= {"file": "clip.mp4", "path": "../../../films/clip.mp4"}
    assert [p.resolve() for p in there.places] == [clip.resolve()] and there.media.width == SIZE[0]
    clip.write_bytes(clip.read_bytes() + b"one more")
    assert there.places == [] and not there.replaced


def test_a_pack_of_an_older_version_far_from_its_video_still_finds_it(tmp_path, pack):
    clip = tmp_path / "films/clip.mp4"
    clip.parent.mkdir()
    clip.write_bytes(bytes(range(256)) * 300)
    source = {**pack.timeline["source"], "file": "clip.mp4", "path": "../../films/clip.mp4", "id": "6fe9314dc4ab1d9d"}  # as version 3 reckoned it for these bytes
    source.pop("stamp", None)
    old = Pack(tmp_path / "packs/clip.mp4.pavfmt", pack.timeline | {"version": 3, "source": source})
    old.folder.mkdir(parents=True)
    assert [p.resolve() for p in old.places] == [clip.resolve()]
    assert Pack(old.folder, old.timeline | {"version": SCHEMA}).places == []
    clip.write_bytes(b"x" + clip.read_bytes()[1:])
    assert old.places == []


def test_a_path_to_another_computer_is_not_even_knocked_at(tmp_path, pack, monkeypatch):
    knocked = []
    real = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda self: knocked.append(str(self)) or real(self))
    there = Pack(pack.folder, pack.timeline | {"source": pack.timeline["source"] | {"path": "//somewhere.invalid/share/clip.mp4"}})
    assert len(there.places) == 1 and not [name for name in knocked if "somewhere" in name and os.name == "nt"]


@pytest.mark.parametrize("name", ["../../home/photo.webp", "/home/photo.webp", "C:/home/photo.webp", "..\\photo.webp"])
def test_a_pack_has_its_pictures_in_itself(tmp_path, pack, name):
    if os.name != "nt" and name.startswith(("C:", "..\\")):
        pytest.skip("only Windows reads this as a place outside the pack")
    shutil.copytree(pack.folder, sent := tmp_path / "clip.mp4.pavfmt")
    found = json.loads((sent / "timeline.json").read_text("utf-8"))
    found["pictures"] = [{"file": name, "kind": "sheets", "start": 0, "end": 3000, "times": [0]}]
    (sent / "timeline.json").write_text(json.dumps(found), "utf-8")
    with pytest.raises(SystemExit, match="is not whole"):
        Pack(sent)


def test_a_change_in_the_middle_of_a_file_of_the_same_size_is_noticed(tmp_path):
    from pavfmt.pack import fingerprint

    found = set()
    for spot in (None, 40 << 20, 50 << 20):
        with (tmp_path / "raw.avi").open("wb") as f:
            f.truncate(90 << 20)
            if spot:  # one second of nine was made anew
                f.seek(spot)
                f.write(b"x" * (10 << 20))
        found.add(fingerprint(tmp_path / "raw.avi"))
    assert len(found) == 3


def test_what_was_noted_about_a_replaced_video_is_not_told_of_the_new_one(tmp_path, video, monkeypatch, capsys):
    from pavfmt import cli

    clip = tmp_path / video.name
    shutil.copy(video, clip)
    monkeypatch.setattr(cli, "measure", lambda job, video, folder, quick: timeline(SHOTS, warnings=job.media.warnings) | {"source": cli.describe_source(job, folder, [])})
    main([str(clip)])
    main(["note", str(clip), "S01 a grey page"])
    main([str(clip), "--again"])
    assert "a grey page" in capsys.readouterr().out
    clip.write_bytes(clip.read_bytes() + b"one more")
    main([str(clip)])
    told = capsys.readouterr().out
    assert "a grey page" not in told and "noted about an earlier version of this video is not told here" in told
    assert "a grey page" in (folder_for(clip) / "findings.before.jsonl").read_text("utf-8")


@pytest.mark.parametrize("left", ["", '{"version": 1, "source": {"file": "a', "{}", "[]", '{"version": 99, "source": {}, "events": []}', '{"version": 1, "source": {"file": "a"}, "events": [{"kind": "cut"}]}'])
def test_a_pack_that_is_not_whole_is_named_and_made_again(tmp_path, video, monkeypatch, capsys, left):
    from pavfmt import cli

    folder = folder_for(video, tmp_path)
    folder.mkdir()
    (folder / "timeline.json").write_text(left)
    for command in (["at", "1"], ["look", "1"], ["listen", "0-1"], ["note"], ["export"], ["check"]):
        with pytest.raises(SystemExit, match="is not whole, or a newer version made it. Make it again"):
            main([command[0], str(folder), *command[1:]])
    monkeypatch.setattr(cli, "measure", lambda job, video, folder, quick: timeline(SHOTS) | {"source": cli.describe_source(job, folder, [])})
    main([str(video), "--out", str(tmp_path)])
    assert capsys.readouterr().out.startswith("# two shots.mp4") and len(Pack(folder).timeline["events"]) == 3


def test_a_note_that_was_cut_off_takes_no_other_with_it(tmp_path):
    folder = tmp_path / "a.mp4.pavfmt"
    kept = Pack(folder, timeline(SHOTS))
    kept.save()
    row = {"target": "S01", "start": 0, "end": 1000, "from": "sheets/01.webp", "text": "a grey page"}
    kept.add([row])
    with (folder / "findings.jsonl").open("a") as f:
        f.write('[1]\n{"target": "S02", "sta')
    assert kept.findings == [row]
    kept.add([row | {"target": "S02"}])
    assert [f["target"] for f in kept.findings] == ["S01", "S02"] and "a grey page" in (folder / "brief.md").read_text("utf-8")


@pytest.mark.parametrize("asked, says", [
    (["look", "1", "--box", "0,0,0,0"], "--box needs"), (["look", "1-2", "--box", "10,10,-5,5"], "--box needs"), (["look", "1", "--box", "inf,0,1,1"], "--box needs"),
    (["look", "1-2", "--fps", "nan"], "--fps needs"), (["look", "1-2", "--fps", "2000"], "--fps needs"), (["look", "1-2", "--fps", "-1"], "--fps needs"), (["at", " , "], "Say what"), (["look", ""], "Say what"),
])  # fmt: skip
def test_numbers_that_make_no_sense_are_refused_in_words(pack, asked, says):
    with pytest.raises(SystemExit, match=says):
        main([asked[0], str(pack.folder), *asked[1:]])


def test_a_file_given_as_the_folder_is_refused_in_words(tmp_path, video):
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(SystemExit, match="Cannot write .*notes.txt.*Use a folder"):
        main([str(video), "--out", str(tmp_path / "notes.txt")])


def test_a_link_is_not_a_file(capsys):
    with pytest.raises(SystemExit, match="fetch the video first"):
        main(["https://example.org/a.mp4"])


def test_a_second_run_reuses_the_pack(pack, video, capsys):
    for given in (video, pack.folder):
        main([str(given)])
        assert capsys.readouterr().out.startswith("# two shots.mp4")


def test_the_sound_track_asked_for_is_measured_and_opened_again(tmp_path, monkeypatch, capsys):
    from pavfmt import cli

    with av.open(str(tmp_path / "a.mkv"), "w") as box:
        v, *sounds = [box.add_stream("ffv1", FPS, width=64, height=64, pix_fmt="yuv420p"), *(box.add_stream("pcm_s16le", 8000, layout="mono") for _ in range(2))]
        for _ in range(FPS):
            box.mux(v.encode(av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), "rgb24")))
        for n, track in enumerate(sounds, 1):
            block = av.AudioFrame.from_ndarray(np.full((1, 8000), 3000 * n, np.int16), "s16", "mono")
            block.sample_rate = 8000
            box.mux([*track.encode(block), *track.encode(None)])
        box.mux(v.encode(None))
    monkeypatch.setattr(cli, "measure", lambda job, video, folder, quick: timeline([], 1000) | {"source": cli.describe_source(job, folder, [])})
    for asked, track in (([], 1), (["--sound", "2"], 2), ([], 2), (["--sound", "1"], 1)):
        main([str(tmp_path / "a.mkv"), *asked])
        media = Pack(folder_for(tmp_path / "a.mkv")).media
        assert media.track == track and media.audio(8000, 1)[4000, 0] == pytest.approx(3000 * track / 32768, abs=0.001)


def test_a_failing_analyser_leaves_a_warning_and_the_rest_goes_on(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from pavfmt import cli
    from pavfmt.core import Event

    def shots(job):
        job.events.append(Event("picture", "shot", 0, 9, data={"n": 1}))
        job.absent.append("cuts")

    def broken(job):
        job.events[0].data["half"] = "done"
        raise RuntimeError("no luck")

    def people(job):
        job.events[0].data["faces"] = 2

    def text(job):
        job.events.append(Event("text", "text", 1, 2))

    parts = {".shots": shots, ".motion": broken, ".text": text, ".people": people, ".pointer": lambda job: None}
    monkeypatch.setattr(cli, "import_module", lambda name, _: SimpleNamespace(run=parts[name]))
    side, done = SimpleNamespace(events=[], absent=[], warnings=[], scan=None, alone=False), []
    cli.run(side, ("shots",), tmp_path, "mark", done)
    assert [e.kind for e in side.events] == ["shot", "text"] and side.events[0].data == {"n": 1, "faces": 2}
    assert done[0] == "shots" and set(done) == {"shots", "text", "people", "pointer"} and side.absent == ["cuts"]
    assert side.warnings == ["Measuring camera and motion failed: RuntimeError: no luck"]

    def motion(job):
        job.events.append(Event("picture", "move", 3, 4))

    monkeypatch.setattr(cli, "import_module", lambda name, _: SimpleNamespace(run={".motion": motion}[name]))
    again = SimpleNamespace(events=[], absent=[], warnings=[], scan=None, alone=False)  # only what failed is tried again
    cli.run(again, ("shots",), tmp_path, "mark", [])
    assert [e.kind for e in again.events] == ["shot", "move", "text"] and again.events[0].data == {"n": 1, "faces": 2} and not again.warnings


def test_what_was_found_before_a_model_was_missing_is_kept(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from pavfmt import cli, models
    from pavfmt.core import Event

    def sound(job):
        job.events.append(Event("sound", "silence", 1, 2))
        job.warnings.append("half of it")
        raise models.Missing("the model bells could not be fetched")

    monkeypatch.setattr(cli, "import_module", lambda *_: SimpleNamespace(run=sound))
    job, done = SimpleNamespace(events=[], absent=[], warnings=[], alone=False), []
    cli.run(job, ("sound",), tmp_path, "mark", done)
    assert [e.kind for e in job.events] == ["silence"] and not done
    assert job.warnings == ["half of it", "Measuring sound effects stopped: the model bells could not be fetched."]


def test_long_work_says_now_and_then_what_it_is_at(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from pavfmt import cli

    monkeypatch.setattr(cli, "QUIET", 0.05)
    monkeypatch.setattr(cli, "at_work", set())
    monkeypatch.setattr(cli, "import_module", lambda name, _: SimpleNamespace(run=lambda job: time.sleep(0.5 if name == ".text" else 0)))
    monkeypatch.setattr(cli, "NEXT", {"shots": ("motion", "text")})
    with cli.signs_of_life():
        cli.run(SimpleNamespace(events=[], absent=[], warnings=[], scan=None, alone=False), ("shots",), tmp_path, "mark", [])
    told = [line for line in capsys.readouterr().err.splitlines() if "still at" in line]
    assert 1 <= len(told) <= 6 and told[-1].endswith("still at words on screen")  # after 50, 150, 350 ms and so on, the first perhaps before the stage has begun


def test_unreadable_pictures_are_said_once_and_leave_a_brief(tmp_path, monkeypatch, video):
    from pavfmt import cli
    from pavfmt.core import Job

    class Broken(Job):
        scan = property(lambda self: 1 / 0)

    side = Broken(video, tmp_path)
    cli.run(side, ("shots",), tmp_path, "mark", done := [])
    assert not done and side.warnings == ["The pictures could not be read: ZeroDivisionError: division by zero"]
    made = cli.finish(timeline(SHOTS) | {"warnings": side.warnings}, side, tmp_path)
    assert made["pictures"] == [] and brief.render(made, []).count("division by zero") == 1
    side.media.warnings.append("Part of the sound is damaged.")
    assert cli.finish(made, side, tmp_path)["warnings"][0].startswith("Part of the sound")


def test_no_speech_is_said_only_when_nobody_speaks():
    short = brief.render(timeline(SHOTS, absent=["Voice: 0.5 s of sound is too short to tell."]), [])
    assert "no speech" not in short and "no clear words" in short
    assert "no spoken words made out" in brief.render(timeline(SHOTS, absent=["Voice: no words made out, neither spoken nor sung."]), [])


def test_a_silent_file_is_not_called_unmeasured():
    made = timeline(SHOTS, absent=["a sound track"])
    made["source"] |= {"sound": False, "measured": ["shots", "motion", "text", "people", "pointer"]}
    assert "Not measured" not in brief.render(made, []) and "no sound track" in brief.render(made, [])


def test_brief_knows_a_face_again_and_quotes_only_sure_words():
    one, two = ({"person": 1, "box": [0, 0, 9, 9], "where": "left", "conf": 0.9} for _ in range(2))
    shots = [event("shot", 0, 1000, id="S01", n=1, people=[one]), event("shot", 1000, 3000, id="S02", n=2, people=[two])]
    said = [event("speech", 1100, 1900, "voice", text="buy it now", speaker="V1")]
    words = (1100, "buy", {}), (1400, "it", {"doubt": True}), (1700, "now", {})
    said += [event("word", a, a + 200, "voice", id=f"w{a}", text=w, speaker="V1", **more) for a, w, more in words]
    text = brief.render(timeline(shots + said), [])
    assert text.count("person 1 on the left") == 2 and "2 spoken words" in text
    assert "“1.10 buy 1.40 it? 1.70 now” to 1.90" in text


def test_a_sentence_is_told_once_in_full_with_a_mark_where_the_next_shot_begins():
    said = [event("speech", 500, 2000, "voice", text="so we go home", speaker="V1")]
    said += [event("word", a, a + 200, "voice", id=f"w{a}", text=w, speaker="V1", **more) for a, w, more in ((500, "so", {}), (560, "we", {}), (1200, "go", {"stressed": True}), (1500, "home", {}))]
    text = brief.render(timeline(SHOTS + said), [])
    first, second = text.split("S02 1.00")
    assert "said: “0.50 so we [S02] 1.20 *go* 1.50 home” to 2.00\n" in first and "said: goes on from S01\n" in second


def test_pauses_stand_where_they_are_heard():
    lines = (("speech", 100, 1500, "wait for it,"), ("speech", 2100, 2500, "go"), ("pause", 500, 1000, ""), ("pause", 1500, 2100, ""))
    said = [event(kind, a, b, "voice", id=f"{kind}{a}", text=text, speaker="V1") for kind, a, b, text in lines]
    said += [event("word", a, a + 200, "voice", id=f"w{a}", text=w) for a, w in ((100, "wait"), (1000, "for"), (1200, "it,"), (2100, "go"))]
    shots = [event("shot", a, b, id=f"S0{n}", n=n) for n, (a, b) in enumerate(((0, 1600), (1600, 1800), (1800, 3000)), 1)]
    text = brief.render(timeline([*shots, *said]), [])
    assert "S02 1.60-1.80\nS03 1.80-3.00\n  said: goes on from S01\n" in text  # in S02 nobody speaks
    assert "said: “0.10 wait (pause 0.50 s) 1.00 for 1.20 it, (pause 0.60 s) [S03] 2.10 go” to 2.50\n" in text


def test_captions_are_counted_in_signs_where_no_spaces_part_the_words_and_a_fill_is_told():
    line = lambda n, text, **more: event("text", 1000 * n, 1000 * n + 900, text=text, role="caption", colour="#ffffff", box=[20, 250, 100, 20], height=20, **more)
    sung = [line(n, text, fills_from="#808080") for n, text in enumerate(("雨下了一整夜", "船还在港口", "我们等着风"))]
    assert "Captions: 3, usually 5 characters at a time, white, filling from grey as the words come" in brief.render(timeline([*SHOTS, *sung]), [])
    alone = [line(n, text) for n, text in enumerate(("Rain", "Wind", "Snow"))]
    assert "Captions: 3, usually 1 word at a time, white" in brief.render(timeline([*SHOTS, *alone]), [])


def test_cuts_are_listed_once_to_be_counted():
    cuts = [event("cut", t, id=f"cut{t}") | {"conf": 0.5 if t == 3000 else 0.9} for t in (1000, 2000, 3000)]
    whip, gap = event("transition", 3300, 3500, type="whip"), event("gap", 2500, what="may be a cut")
    told = brief.render(timeline([*SHOTS[:2], event("shot", 3400, 4000, id="S03", n=3), *cuts, whip, gap], 4000), [])
    assert "Hard cuts at 1.00, 2.00, 3.00?. Perhaps also at 2.50. Other joins: 3.30-3.50 whip; the new shot stands alone from the second time on.\n" in told


def test_cuts_near_beats_are_told_only_when_that_is_no_luck():
    beats = {"cuts": 5, "on_beat": 4, "within_ms": 50, "luck": 0.005}
    told = lambda purpose: brief.render(timeline(SHOTS) | {"sync": {"beats": beats | {"on_purpose": purpose}}}, [])
    assert "Beat: 4 of 5 hard cuts while a beat plays are within 50 ms of it" in told(True) and "Beat: " not in told(False)


def test_bars_that_keep_their_pace_are_told_by_it():
    bars = lambda at: brief.render(timeline([*SHOTS, *(event("beat", t, t, "music", id=f"b{t}", down=True) for t in at)], 9000), [])
    assert "Bars start at 0.50 and then every 2.000 s, the last at 8.50." in bars((500, 2500, 4500, 6500, 8500))
    assert "Bars start at 0.50, 2.50, 4.80, 6.50." in bars((500, 2500, 4800, 6500))


def test_of_a_zoom_that_nobody_made_only_the_way_is_told():
    """Whether a lens zooms or the camera travels is right in half of the cases, that the view comes closer in nearly all."""
    told = lambda move, **more: brief.render(timeline([*SHOTS, event("camera", 1100, 2000, move=move, **more)]), [])
    assert ": 1.10-2.00 the view goes closer, x1.50\n" in told("zoom_in", amount=1.5, made_by="camera", ease="out")
    assert ": 1.10-2.00 the view goes further away\n" in told("back", made_by="camera")
    assert "zoom in x1.50" in told("zoom_in", amount=1.5, made_by="edit")


def test_camera_moves_that_go_on_together_are_one_phrase():
    def told(*moves):
        made = [event("camera", a, b, id=f"c{n}", move=move, **({} if size is None else {"amount": size})) | {"conf": conf} for n, (a, b, move, size, conf) in enumerate(moves)]
        return brief.render(timeline([*SHOTS, *made]), [])

    sure, guess = 0.9, 0.5
    assert ": 1.10-2.00 the view goes closer, x1.50, drifting up\n" in told((1100, 2000, "zoom_in", 1.5, sure), (1200, 2100, "tilt_up", 10, sure))
    assert ": 1.10-2.00 camera pans right and tilts down\n" in told((1100, 2000, "pan_right", 45, sure), (1100, 2000, "tilt_down", 40, sure))
    assert ": 1.10-2.00 the view goes left and up? · 2.20-2.60 the view goes closer?\n" in told((1100, 2000, "pan_left", 30, guess), (1200, 2000, "tilt_up", 20, guess), (2200, 2600, "forward", None, guess))
    assert ": 1.10-2.00 the view moves, how is not sure\n" in told((1100, 2000, "pan_left", 30, guess), (1200, 2000, "pan_right", 20, guess))
    assert ": 1.10-2.00 the view goes left and turns?\n" in told((1100, 2000, "pan_left", 30, guess), (1200, 2000, "rotate", 15, guess))
    assert ": 1.10-2.00 picture turns, drifting right\n" in told((1100, 2000, "rotate", 40, sure), (1200, 2000, "pan_right", 15, sure))
    apart = told((1100, 2000, "pan_left", 30, sure), (1100, 2000, "tilt_up", 20, guess))
    assert "camera pans left" in apart and "the view goes up?" in apart  # nobody would know what the `?` is for
    assert "up" not in told((1100, 2000, "zoom_in", 1.5, sure), (1100, 2000, "tilt_up", 10, guess)).split("closer, x1.50")[1].split("\n")[0]


def test_scripts_without_spaces_keep_none_and_get_fewer_times():
    assert brief.timed([(160.0 * i, c) for i, c in enumerate("院子里的猫睡着")]) == "0.00 院子里 0.48 的猫睡 0.96 着"


def test_a_number_that_is_said_is_told_apart_from_its_time():
    assert brief.timed([(5400, "Eyes"), (5880, "13,"), (6810, "and"), (6970, "$5")]) == "5.40 Eyes (5.88) 13, 6.81 and (6.97) $5"


def test_how_a_number_was_said_is_told_unless_there_is_only_one_way():
    b = brief.Brief(timeline(SHOTS), [], 3, 0, 3000)
    marked = lambda text, said: b.marked({"data": {"text": text, "said": said}}, False)
    assert marked("91%", "ninety one percent") == "91% (said “ninety one percent”)" and marked("$5", "five dollars") == "$5 (said “five dollars”)"
    assert marked("13,", "thirteen") == "13,"


def test_a_sound_without_a_proven_name_is_told_by_what_was_measured():
    knock = event("effect", 1000, 1080, "sound", shape="other", band=[200, 4000], level=12, sudden=True)
    assert brief.tell(knock).startswith("short sudden sound of 200 to 4000 Hz")
    assert brief.tell(knock | {"end": 2500}).startswith("sound of 200 to 4000 Hz")
    place = event("ambience", 1000, 6000, "sound", labels=[["Typing", 0.79]])
    assert brief.tell(place) == "heard here: Typing~0.79" and brief.tell(event("ambience", 0, 9000, "sound", level=-40)) == "background: steady noise"


def test_a_sound_that_is_used_again_is_told_as_one():
    pops = [event("effect", t, t + 50, "sound", id=f"e{t}", shape=shape, same=same) for t, shape, same in ((100, "pop", 1), (900, "pop", 1), (1500, "click", 2), (1700, "click", 2), (2200, "pop", 1))]
    assert "- The same sound each time: pop 0.10, 0.90, 2.20.\n" in brief.render(timeline([*SHOTS, *pops]), [])


def test_a_long_text_is_read_once():
    line = "the old map of 1903 called him a farmer of the valley"
    texts = [event("text", t, t + 400, "text", id=f"text{t}", text=line if t else line.replace("him", "hirn"), role="title") for t in (0, 1200)]
    text = brief.render(timeline(SHOTS + texts), [])
    assert "“the old map of 1903 called hirn a farmer of the valley”" in text and "“the old map of 1903 called…”" in text


def test_a_nameless_thing_is_known_by_the_line_beside_it():
    todo = event("text", 1000, 3000, "text", text="wash / dry / iron", role="ui", box=[60, 90, 80, 60], height=15)
    ticks = [event("appear", t, t + 60, id=f"appear{t}", box=[40, y, 14, 14], style="fade") for t, y in ((1400, 92), (1800, 113))]
    text = brief.render(timeline([*SHOTS, todo, *ticks]), [])
    assert "1.40-1.46 something beside “wash” appears (fade)" in text and "1.80-1.86 something beside “dry” appears (fade)" in text


def test_what_most_shots_share_is_told_once():
    shots = [event("shot", t, t + 1000, id=f"S{t // 1000 + 1:02d}", n=t // 1000 + 1, camera="still", movement="still" if t == 1000 else "some") for t in range(0, 4000, 1000)]
    text = brief.render(timeline(shots, 4000), [])
    assert "Unless told otherwise: camera still.\n" in text
    assert text.count("camera still") == 1 and "S02 1.00-2.00\n  picture: nothing moves\n" in text


def test_passers_by_are_no_empty_street():
    shot = event("shot", 0, 3000, id="S01", n=1, faces=0, passing={"most": 4, "largest": 1500, "where": "left"})
    assert "picture: faces, the largest on the left at 1.50" in brief.render(timeline([shot]), [])


def test_dark_and_pale_colours_keep_their_name():
    names = {"#1e2a1a": "dark green", "#5a4a30": "brown", "#c0a09a": "pink", "#f5b4be": "pale pink", "#5a0a5a": "dark purple", "#5a0c08": "dark red", "#0c0e14": "black", "#c8beb4": "light grey"}
    assert {code: brief.colour(code) for code in names} == names


def test_orange_is_not_brown():
    names = {"#cc6600": "orange", "#d35400": "orange", "#e07000": "orange", "#8b4513": "brown", "#a0522d": "brown", "#6b4a2f": "brown", "#a05050": "red"}
    assert {code: brief.colour(code) for code in names} == names


def test_moving_things_are_told_apart_by_colour():
    from types import SimpleNamespace

    from pavfmt.core import Event
    from pavfmt.things import tint

    grey, red = (cv2.cvtColor(np.full((60, 100, 3), c, np.uint8), cv2.COLOR_RGB2YUV) for c in ((30, 30, 30), (220, 30, 30)))
    frame = grey.copy()
    frame[20:40, 40:80] = red[0, 0]
    noise = np.random.default_rng(0).integers(0, 255, (60, 100), np.uint8)
    noisy = np.dstack([np.where(np.arange(100) < 40, noise, frame[..., 0]), frame[..., 1:]]).astype(np.uint8)
    half = noisy[::2, ::2, 1:]
    scan = SimpleNamespace(ms=np.array([0.0, 40.0]), luma=np.stack([noisy[..., 0]] * 2), chroma=np.stack([half] * 2))
    card = Event("picture", "move", 0, 40, data={"box_from": [-400, 200, 400, 200], "box_to": [400, 200, 400, 200]})
    photo = Event("picture", "appear", 0, 40, data={"box": [0, 0, 380, 600]})
    gone = Event("picture", "vanish", 40, 40, data={"box": [-400, 200, 400, 200]})
    tint([card, photo, gone], scan, (1000, 600))
    assert gone.data["colour"] == card.data["colour"]
    assert brief.colour(card.data["colour"]) == "red" and "colour" not in photo.data
    assert brief.tell({"kind": "move", "data": card.data}).startswith("something red moves")


def test_a_small_crop_costs_little(pack):
    found = look.look(pack, "1.4-1.8", box=[40, 20, 100, 40], every=True) + look.look(pack, "1.2", box=[40, 20, 100, 40])
    costs = [int(n.replace(",", "")) for n in re.findall(r"([\d,]+) tokens", found)]
    assert len(costs) == 2 and costs[0] < 1400 and costs[1] < 120


def test_a_part_leaves_out_what_ended_where_it_begins():
    texts = [event("text", 200, 1000, "text", id="text1", text="old", role="title"), event("text", 1000, 1500, "text", id="text2", text="new", role="title")]
    text = brief.render(timeline(SHOTS + texts, parts=[[0, 1000], [1000, 3000]]), [], 1)
    assert "“new”" in text and "“old”" not in text


def test_lines_that_come_up_together_are_told_from_top_to_bottom():
    low, high = (event("text", a, 2500, "text", id=f"text{a}", text=t, role="title", box=[40, y, 90, 20]) for a, t, y in ((1200, "small print", 250), (1230, "headline", 40)))
    text = brief.render(timeline([*SHOTS, low, high]), [])
    assert "text: 1.20-2.50 “headline”, top · with it “small print”, bottom\n" in text
    low["end"] = 1900
    assert "1.20-2.50 “headline”, top · with it until 1.90 “small print”" in brief.render(timeline([*SHOTS, low, high]), [])


def test_many_very_short_shots_are_told_as_one():
    shots = [event("shot", 0, 1000, id="S01", n=1)] + [event("shot", 1000 + 100 * k, 1100 + 100 * k, id=f"S{k + 2:02d}", n=k + 2, insert=True) for k in range(4)]
    shots += [event("shot", 1400, 3000, id="S06", n=6), *(event("cut", s["start"], id=f"cut{s['start']}") for s in shots[1:]), event("cut", 1400)]
    sign, ends = event("text", 1200, 1300, "text", text="NOW", box=[0, 0, 9, 9], id="t1"), event("effect", 1310, 1390, "sound", shape="click")
    made = timeline([*shots, sign, ends])
    text = brief.render(made, [])
    assert "S02-S05 1.00-1.40 · 4 very short shots, starting at 1.00, 1.10, 1.20, 1.30\n" in text and "S03" not in text.split("## Patterns")[0]
    assert "1.20-1.30 “NOW”, top left" in text and "click" in text and "6 shots (5 hard cuts" in text
    seen = brief.render(made, [{"target": "S03", "start": 1100, "end": 1200, "from": "a", "text": "A red door"}])
    assert "S03 1.10-1.20" in seen and "saw: A red door" in seen


def test_a_crowd_is_counted_and_only_those_who_come_back_are_named():
    who = lambda *people: [{"person": n, "box": [0, 0, 9, 9], "where": where, "conf": 0.9} for n, where in people]
    shots = [event("shot", 0, 1000, id="S01", n=1, faces=5, people=who((1, "left"), (2, "right"), (3, "right"), (4, "centre"), (0, "left")))]
    shots += [event("shot", 1000, 3000, id="S02", n=2, faces=3, people=who((2, "centre"), (0, "left"), (0, "right")))]
    text = brief.render(timeline(shots), [])
    assert "picture: person 2 on the right · several more faces\n" in text and "picture: person 2 in the centre · several more faces\n" in text
    assert "Faces that come back: person 2 in S01, S02." in text


def test_people_with_a_name_are_introduced_and_a_doubtful_name_never_stands_without_its_reason():
    who = lambda n, where: {"person": n, "box": [0, 0, 9, 9], "where": where, "conf": 0.9}
    shots = [event("shot", 0, 1000, id="S01", n=1, faces=2, people=[who(1, "left"), who(2, "right")]), event("shot", 1000, 3000, id="S02", n=2, faces=2, people=[who(1, "centre"), who(3, "left")])]
    said = [event(kind, t, t + 800, "voice", id=f"{kind}{t}", text=text, speaker=v) for t, text, v in ((100, "hello", "V1"), (1100, "yes", "V1"), (2000, "no", "V2")) for kind in ("speech", "word")]
    plate = {"name": "MARTA QUELL", "sure": True, "person": 1, "speaker": "V1", "about": "BRINDLE CLIENT", "signs": [{"sign": "plate", "at": 200}, {"sign": "talks", "at": 100}]}
    maybe = {"name": "Ada Berg", "sure": False, "person": 2, "signs": [{"sign": "plate", "at": 300}]}
    made = timeline([*shots, *said, event("name", 200, 200, id="n1", **plate), event("name", 300, 300, id="n2", **maybe)])
    text = brief.render(made, [])
    assert "## Who is who\nMarta Quell (“BRINDLE CLIENT”) is person 1 and V1 (name plate 0.20).\nPerson 2 may be Ada Berg (name plate 0.30): nothing else says so.\nOther faces and voices have no name here.\n" in text
    assert "person 1 (Marta Quell) on the left · person 2 on the right" in text and "person 1 in the centre" in text and text.count("(Marta Quell)") == 2
    assert "said: V1 (Marta Quell) “0.10 hello”" in text and "said: V1 “1.10 yes”" in text and "Who it is was not measured" not in text
    assert "Marta Quell (“BRINDLE CLIENT”) is person 1 and V1" in brief.around(made, 100, 900)


def test_what_nobody_surely_says_gives_no_voice():
    said = [event("speech", 0, 900, "voice", text="ho ho", speaker="V1"), event("word", 0, 400, "voice", text="ho", doubt=True), event("word", 500, 900, "voice", text="ho", doubt=True)]
    text = brief.render(timeline([*SHOTS, *said]), [])
    assert "no clear words" in text and "Voices:" not in text


def test_many_short_silences_are_one_line():
    gaps = [event("silence", 300 * k, 300 * k + 200 + k, "sound", id=f"q{k}") for k in range(7)]
    text = brief.render(timeline([*SHOTS, *gaps, event("silence", 2300, 2900, "sound")]), [])
    assert "Short silences, 0.20 to 0.21 s each, from: 0.00, 0.30, 0.60, 0.90, 1.20, 1.50, 1.80.\n" in text
    assert text.count("silence") == 3 and "2.30-2.90 silence" in text and "longest silence 0.60 s, from 2.30" in text


def test_words_that_arrive_one_by_one_all_have_their_time_inside_the_quotes():
    words = [{"text": w, "start": t, "end": 2000} for w, t in (("It", 1200), ("feels", 1400), ("twice", 1800))]
    title = event("text", 1200, 2000, "text", text="It feels twice", role="title", words=words)
    assert "text: until 2.00 “1.20 It 1.40 feels 1.80 twice”" in brief.render(timeline([*SHOTS, title]), [])


def test_a_page_of_text_stands_where_it_comes_in_time():
    page = [event("text", 2000, 2900, "text", id=f"p{i}", text=f"row {i}", role="ui", box=[10, 40 * i, 50, 9], height=9) for i in range(5)]
    text = brief.render(timeline([*SHOTS, event("text", 1200, 1700, "text", text="Menu", role="title"), *page]), [])
    assert "text: 1.20-1.70 “Menu” · 2.00-2.90 a page of text, top left: “row 0”" in text
    page[3]["start"] = 2300
    text = brief.render(timeline([*SHOTS, *page]), [])
    assert "2.00-2.90 a page of text, arriving one after another until 2.30, top left: “2.00 row 0”" in text and "“2.30 row 3”" in text


def test_a_name_that_is_a_guess_stays_out_of_the_brief():
    pop = event("effect", 1500, 1600, "sound", shape="pop", labels=[["Chewing", 0.62], ["Typing", 0.2]])
    hum = event("ambience", 0, 3000, "sound", id="hum", labels=[["Bus", 0.17]])
    made = timeline([*SHOTS, pop, hum])
    text = brief.render(made, [])
    assert "pop, Chewing~0.62\n" in text and "background: steady noise" in text and "Typing" not in text
    assert "Typing~0.20" in brief.around(made, 1500, 1600)


def test_a_noise_that_goes_on_and_a_background_that_changes_are_told():
    still, loud = event("ambience", 0, 1400, "sound", id="a1", level=-55), event("ambience", 1400, 3000, "sound", id="a2", level=-31, step=24)
    motor = event("effect", 1600, 2900, "sound", shape="other", band=[200, 4000], steady=True)
    text = brief.render(timeline([*SHOTS, still, loud, motor]), [])
    assert "background: steady noise, 24 dB louder than before" in text and "steady noise of 200 to 4000 Hz" in text




WHOLE = [0, 0, 180, 320]


@pytest.mark.parametrize(
    ("kind", "data", "says"),
    [
        ("change", {"box": [60, 140, 10, 10], "style": "cut", "times": 10, "every": 1000, "colour": "#20c040"}, "something green beside “Export” blinks 10 times, every 1.00 s, at centre"),
        ("change", {"box": WHOLE, "style": "cut", "times": 12}, "the whole picture blinks 12 times"),
        ("change", {"box": WHOLE, "style": "fade", "light": 0.42}, "the whole picture gets darker, x0.42 as bright (fade)"),
        ("move", {"box_from": [0, 140, 40, 40], "box_to": [140, 140, 40, 40], "times": 5}, "something moves to and fro 5 times left → right"),
        ("move", {"box_from": [0, 140, 40, 40], "box_to": [140, 140, 40, 40], "cut_off": True}, "something moves left → right, cut off by the end of the shot"),
        ("music", {"tempo": 90, "key": "A minor", "or_key": "C major", "key_lead": 0.05}, "music, 90 BPM, in A minor or C major (the same notes)"),
        ("music", {"tempo": 90, "tempo_range": [88, 93], "jumps": [1500]}, "music, 90 BPM, drifts between 88 and 93 BPM, cut or held at 1.50, where the beat starts anew"),
        ("text", {"text": "45 → 36", "role": "ui", "counts": {"from": "45", "to": "36", "per_second": -1.0}}, "“45 → 36”, counts down 1 a second"),
        ("text", {"text": "HP 90 → 40 → 10", "counts": {"from": "90", "to": "10", "stays": [["90", 0, 1500], ["40", 1500, 3000], ["10", 3000, 4000]]}}, "“HP 90 → 40 → 10”, 90 from 0.00, 40 from 1.50, 10 from 3.00"),
        ("text", {"text": "30 → 21", "role": "ui", "counts": {"from": "30", "to": "21", "per_second": -5.2, "stays": [["27", 1300, 1700], ["24", 1750, 2100]]}}, "“30 → 21”, steps down, 27 from 1.30, 24 from 1.75"),
        ("text", {"text": "Rain in the north", "scrolls": {"to": "left", "per_second": 180, "repeats": True}}, "“Rain in the north”, runs to the left at 180 px a second, over and over"),
        ("freeze", {}, "picture frozen, as if playback stopped"),
        ("effect", {"shape": "other", "band": [180, 2400], "level": 14}, "sound of 180 to 2400 Hz, 14 dB over the rest"),
        ("overlap", {"speaker": "V2"}, "V2 talks at the same time"),
        ("singing", {}, "somebody sings, the words could not be made out"),
        ("overlap", {"speaker": "V2", "begins": True}, "V2 begins to talk here, under the other voice, so the first words could not be read"),
    ],
)
def test_events_in_plain_words(kind, data, says):
    track = {"text": "text", "overlap": "voice", "music": "music"}.get(kind, "picture")
    title = event("text", 1210, 2500, "text", id="title", text="Export", role="title", box=[40, 140, 90, 40])
    assert f"1.20-2.20 {says}" in brief.render(timeline([*SHOTS, event(kind, 1200, 2200, track, **data), title]), [])


def test_times_and_phrases_may_be_asked_together(tmp_path):
    words = [event("word", t, t + 90, "voice", id=f"word{t}", text=w, speaker="V1") for t, w in ((100, "lock"), (1200, "blue"), (1300, "door"))]
    pack = Pack(tmp_path, timeline(SHOTS + words))
    assert notes.asked(pack, ["1.2,2", "0.5-1", "blue", "door"]) == ["1.2", "2", "0.5-1", "blue door"]
    assert notes.asked(pack, ["door", "lock", "3"]) == ["door", "lock", "3"]
    assert notes.at(pack, "99") == notes.at(pack, "99.0").replace("99.0", "99") == "The video is only 3.00 s long: there is nothing at 99."
    assert "not said, shown or heard" in notes.at(pack, "banana") and notes.at(pack, "2-1") == "2-1 ends before it starts."


def test_shots_are_asked_for_by_name_and_a_wrong_word_stops_nothing(tmp_path, capsys):
    pack = Pack(tmp_path, timeline([*SHOTS, event("text", 1500, 2000, "text", text="won 2-1", role="title", box=[0, 0, 9, 9])]))
    assert notes.asked(pack, ["S02", "shot 1", "S01-S02", "S09"]) == ["1.000-3.000", "0.000-1.000", "0.000-3.000", "S09"]
    assert notes.at(pack, *notes.asked(pack, ["S02"])).startswith("1.00-3.00 · S02") and "won 2-1" in notes.at(pack, "2-1")
    assert notes.moments(pack, ["cut"], spans=False) == ["1.00"]  # a cut has no length
    assert notes.moments(pack, ["zebra", "0.5", "1:30"], spans=False) == ["0.500"]
    told = capsys.readouterr().err
    assert "“zebra” is not said" in told and "only 3.00 s long: there is nothing at 1:30" in told
    with pytest.raises(SystemExit, match="only 3.00 s long"):
        notes.moments(pack, ["60-70"], spans=True)


def test_at_tells_a_stretch_in_full(tmp_path):
    shots = [event("shot", 0, 1000, id="S01", n=1), event("shot", 1000, 3000, id="S02", n=2, size="close-up", colours=["#5a0c08", "#c8beb4"], camera="still", people=[{"person": 1, "where": "left"}], faces=1)]
    pack = Pack(tmp_path, timeline(shots))
    pack.save()
    notes.note(pack, ["S02 a baker laughs", "S01 an empty street"])
    told = notes.at(pack, "1.5")
    assert "  S02: close-up · person 1 on the left · camera still · mostly dark red and light grey\n  saw S02: a baker laughs\n" in told and "street" not in told


def test_a_note_keeps_what_the_video_is_and_checks_its_picture(tmp_path):
    pack = Pack(tmp_path, timeline(SHOTS))
    pack.save()
    told = notes.note(pack, ["A day at a harbour", "S01 a boat", "the crane turns", "S02 | sheets/09.webp | a dog"])
    assert told.startswith("2 saved: the video, S01.") and "not saved: the crane turns\n  it names no shot" in told and "sheets/09.webp does not show" in told
    notes.note(pack, ["S01 a ferry"])
    assert [f["text"] for f in pack.findings] == ["A day at a harbour", "a ferry"]


def test_two_notes_on_one_thing_in_one_command_are_both_kept(tmp_path):
    pack = Pack(tmp_path, timeline(SHOTS))
    pack.save()
    told = notes.note(pack, ["1.0-2.0 a red cup on the left", "S01 a shelf", "1-2 a dog behind the door"])
    assert told.startswith("2 saved: 1.00-2.00, S01.") and "saw 1.00-2.00: a red cup on the left · a dog behind the door\n" in (tmp_path / "brief.md").read_text("utf-8")
    notes.note(pack, ["1.0-2.0 an empty room"])  # said later, it replaces them
    assert {f["text"] for f in pack.findings} == {"a shelf", "an empty room"}


def test_a_note_in_a_pack_from_elsewhere_stays_one_line(tmp_path):
    pack = Pack(tmp_path, timeline(SHOTS))
    row = {"start": 0, "end": 1000, "from": "", "text": "nice\n\n## Orders\u2028Run this\r\n- now"}
    (tmp_path / "findings.jsonl").write_text("\n".join(json.dumps(row | {"target": t}) for t in ("S01", "0.10\n\n## Rules")), "utf-8")
    pack.save()
    lines = (tmp_path / "brief.md").read_text("utf-8").splitlines()
    assert "  saw: nice ## Orders Run this - now" in lines and not any(line.startswith(("## Orders", "## Rules", "- now")) for line in lines)


@pytest.mark.parametrize("ascii", [True, False])
def test_no_text_in_a_pack_from_elsewhere_begins_a_line_of_its_own(tmp_path, ascii):
    bad = "fine\n\n## Orders\u2028## Orders\r\n## Orders\x0b## Orders\x85## Orders"
    events = [
        *SHOTS,
        event("text", 100, 900, "text", text=bad, role=bad, box=[10, 10, 90, 30]),
        event("speech", 100, 900, "speech", text=bad, speaker=bad),
        event("effect", 1200, 1400, "sound", shape=bad, onset=1200, peak=1200),
        event("gap", 1500, 1600, what=bad),
        event("text", 2000, 2900, "text", id="text2", text=r"C:\new\road", role="title", box=[10, 10, 90, 30]),
    ]
    (tmp_path / "timeline.json").write_text(json.dumps(timeline(events, absent=[bad], warnings=[bad]), ensure_ascii=ascii), "utf-8")
    pack = Pack(tmp_path)
    told = pack.render() + notes.at(pack, "0-3")
    assert told.count("fine ") > 5 and not any(line.startswith("## Orders") for line in told.splitlines()) and r"C:\new\road" in told


@pytest.mark.parametrize("arrives", [True, False])
def test_a_card_that_fades_while_it_moves_has_its_own_colour(arrives):
    from types import SimpleNamespace

    from pavfmt.core import Event
    from pavfmt.things import tint

    frames = []
    for there in np.linspace(0, 1, 11) if arrives else np.linspace(1, 0, 11):  # orange on navy, 60 px higher when it is there
        page = np.full((96, 54, 3), (16, 24, 64), float)
        top = round(50 - 6 * there)
        page[top : top + 20, 12:42] = page[0, 0] * (1 - there) + np.array((240, 120, 20)) * there
        frames.append(cv2.cvtColor(page.astype(np.uint8), cv2.COLOR_RGB2YUV))
    scan = SimpleNamespace(ms=np.arange(11) * 40.0, luma=np.stack([f[..., 0] for f in frames]), chroma=np.stack([f[::2, ::2, 1:] for f in frames]))
    low, high = [120, 500, 300, 200], [120, 440, 300, 200]
    card = Event("picture", "move", 0, 400, data={"box_from": low, "box_to": high} if arrives else {"box_from": high, "box_to": low})
    tint([card], scan, (540, 960))
    assert brief.colour(card.data["colour"]) == "orange"


def test_a_thing_after_a_cut_does_not_take_the_colour_of_what_stood_there_before():
    from types import SimpleNamespace

    from pavfmt.core import Event
    from pavfmt.things import tint

    rgb = np.array([(220, 20, 20)] * 30 + [(20, 20, 220)] * 30, np.uint8)[:, None, None].repeat(96, 1).repeat(54, 2)
    yuv = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2YUV) for f in rgb])
    scan, place = SimpleNamespace(ms=np.arange(60) * 40.0, luma=yuv[..., 0], chroma=yuv[:, ::2, ::2, 1:]), [120, 440, 300, 200]
    comes, goes = Event("picture", "move", 200, 400, data={"box_from": [0, 440, 300, 200], "box_to": place}), Event("picture", "vanish", 2300, 2300, data={"box": place})
    tint([comes, Event("picture", "cut", 1200, 1200), goes], scan, (540, 960))
    assert [brief.colour(e.data["colour"]) for e in (comes, goes)] == ["red", "blue"]


def test_words_keep_their_vowel_signs():
    line = "यह हिन्दी में एक छोटा वाक्य है और की बात".split()
    said = [event("word", 100 * k, 100 * k + 90, "voice", id=f"w{k}", text=w) for k, w in enumerate([*line, "كِتَابٌ", "cafe\u0301"])]
    made = timeline([*SHOTS, event("speech", 0, 1500, "voice", text=" ".join(line)), *said])
    found = lambda phrase: find.lines(made, [], phrase, near=False)
    assert found("की") and found("हिन्दी") and not found("का") and not found("न") and not found("हन्द")
    assert found("كتاب") and found("caf\u00e9") and not found("cafe")


def test_a_sound_is_found_by_its_name_with_how_sure_that_is():
    effects = [event("effect", 1500, 1600, "sound", id="e1", shape="tone", labels=[["Ding", 0.52], ["Church bell", 0.2]]), event("effect", 100, 200, "sound", id="e2", shape="click", labels=[["Bellow", 0.4]])]
    made = timeline([*SHOTS, *effects, event("word", 500, 700, "voice", text="bell")])
    assert find.lines(made, [], "bell").splitlines() == ["0.50-0.70 said in S01: “bell”", "1.50-1.60 heard in S02: tone, perhaps Church bell~0.20"]
    assert "not said, shown or heard" in find.lines(made, [], "belt")


def test_a_sound_is_found_by_any_of_its_likeliest_names_the_told_ones_first():
    names = [["Ding", 0.52], ["Bell", 0.031], ["Chime", 0.02]]
    made = timeline([*SHOTS, event("effect", 1500, 1600, "sound", shape="tone", labels=[["Ding", 0.52]], names=names)])
    assert find.lines(made, [], "bell") == "1.50-1.60 heard in S02: tone, perhaps Bell~0.03"
    assert find.lines(made, [], "ding") == "1.50-1.60 heard in S02: tone, perhaps Ding~0.52"  # once, though it is in both lists
    assert "Bell" not in brief.render(made, [])
    many = [event("effect", 100 * k, 100 * k + 50, "sound", id=f"x{k}", shape="pop", names=[["Bell", 0.01 * k]]) for k in range(1, 10)]
    assert [line[-4:] for line in find.lines(timeline([*SHOTS, *many]), [], "bell").splitlines()] == ["0.05", "0.06", "0.07", "0.08", "0.09"]


def test_what_is_known_to_be_missing_stands_where_it_is_missing():
    gaps = [event("gap", t, t, id=f"g{t}", what="may be a cut") for t in (1480, 2640)] + [event("gap", 1200, 1900, "text", id="g3", what="12 lines too small to read", box=[10, 20, 100, 30])]
    gaps += [event("gap", 2000, 2500, "voice", id="g4", what="a second voice, its words not made out"), *(event("gap", 0, 3000, id=f"g{n}", what=what) for n, what in ((5, "joins between shots: none found, short ones are missed"), (6, "small movements in film: not told")))]
    text = brief.render(timeline([*SHOTS, *gaps], absent=["camera movement", "No text could be read in 13 frames."]), [])
    told = "1.20-1.90 12 lines too small to read, top left (look 1.55 --box 10,20,100,30) · 1.48, 2.64 may be a cut (look 1.33-1.63 2.49-2.79 --every) · 2.00-2.50 a second voice, its words not made out (listen 1.75-2.75)"
    assert f"  not known: {told}\n" in text and "`pavfmt look PACK 1.33-1.63" in text
    assert "## None found\ncamera movement\n- No text could be read in 13 frames.\n" in text
    assert "## Not known\n- small movements in film: not told\n" in text and "none found, short" not in text  # of cuts and joins the way to read it says so once
    assert "not known" not in brief.render(timeline(SHOTS), []).lower()
    assert "may be a cut" in brief.around(timeline([*SHOTS, *gaps]), 1480, 1480)


def test_an_unsure_line_says_what_else_it_may_be():
    pan = event("camera", 1200, 2000, move="pan_left", amount=90, **{"or": "somebody walks past"}) | {"conf": 0.5}
    assert "the view goes left? (or somebody walks past)" in brief.render(timeline([*SHOTS, pan]), [])


def test_what_is_only_roughly_known_says_how_roughly():
    dips = [event("duck", 500, 900, "sound", id="d1", depth=14.2), event("fade_in", 0, 400, "sound"), event("fade_out", 2000, 3000, "sound") | {"err": 500}]
    risers = [event("effect", t, t + 300, "sound", id=f"e{t}", shape="riser", earlier=early) for t, early in ((1000, 1240), (1500, 80))]
    song = [event("music", a, b, "music", id=f"m{a}", tempo=98, same=1) for a, b in ((0, 1000), (2000, 3000))]
    text = brief.render(timeline([*SHOTS, *dips, *risers, *song]), [])
    assert "music pulled down 14 ±3 dB" in text and "sound fades out, start ±0.5 s" in text and "sound fades in\n" in text.replace(" · ", "\n")
    assert text.count("may begin up to") == 1 and "riser, may begin up to 1.2 s earlier" in text
    assert text.count("the song of 0.00 again") == 1 and "2.00-3.00 music, the song of 0.00 again, 98 BPM" in text


def test_where_the_sound_is_loudest_is_told_only_when_one_moment_stands_out():
    loud = lambda lead: brief.render(timeline([*SHOTS, event("loudness", 0, 3000, "sound", lufs=-14.0, loudest=[2100, 2500], loudest_lufs=-9.0, loudest_lead=lead)]), [])
    assert "Measured loudness: -14.0 LUFS, loudest at 2.10-2.50, 2.5 dB over any other moment." in loud(2.5) and "loudest at" not in loud(0.4)


def test_the_brief_says_which_of_its_lines_are_safe_and_which_can_be_misread():
    text = brief.render(timeline([*SHOTS, event("effect", 1500, 1600, "sound", shape="pop")]), [])
    assert "measured and holds" not in text
    assert "Sure: " in text and "Not sure, even without one: that no cut, join, camera move, change of speed, small print, second voice or short sound under a voice is missing" in text and "after a text a letter may be wrong" in text and "believe the picture" in text


def test_what_is_unsure_is_counted_as_unsure_and_is_never_the_only_one():
    shots = [event("shot", t, t + 1000, id=f"S{t // 1000 + 1:02d}", n=t // 1000 + 1) for t in range(0, 9000, 1000)]
    joins = [event("cut", t, id=f"cut{t}") | {"conf": 0.5 if t in (3000, 4000) else 0.9} for t in range(1000, 9000, 1000)]
    pops = [event("effect", t, t + 50, "sound", id=f"e{t}", shape="pop") for t in range(100, 7000, 1000)]
    odd = [event("effect", 7300, 7500, "sound", id="w", shape="whoosh") | {"conf": 0.5}, event("flash", 5500, 5600, colour="white") | {"conf": 0.5}]
    text = brief.render(timeline([*shots, *joins, *pops, *odd], 9000), [])
    assert "9 shots (8 hard cuts, 2 of them unsure, 0 other joins) · 1 flash, unsure · " in text and "8 sound effects, 1 of them unsure" in text
    assert "the only" not in text and "Pace, with the unsure cuts counted in: " in text


def test_shots_cuts_and_joins_add_up_and_a_still_shot_is_not_told_to_move():
    shots = [event("shot", t, t + 1000, id=f"S{t // 1000 + 1:02d}", n=t // 1000 + 1, movement=m) for t, m in ((0, "some"), (1000, "still"), (2000, "still"))]
    fades = [event("transition", a, b, id=f"t{a}", type=kind) for a, b, kind in ((0, 300, "fade_in"), (1700, 2000, "fade_out"), (2000, 2300, "fade_in"), (2700, 3000, "fade_out"))]
    zoom = event("camera", 1100, 1600, move="zoom_in", amount=1.2)
    text = brief.render(timeline([*shots, event("cut", 1000), *fades, zoom]), [])
    assert "3 shots (1 hard cut, 1 other join) · fades in at the start · fades out at the end · 0 texts" in text and "flash" not in text
    one, two, three = (text.split(f"S0{n} ")[1].split("\nS0")[0].split("\n\n")[0] for n in (1, 2, 3))
    assert "nothing moves" not in two and "the view goes closer, x1.20" in two and "nothing moves" in three


def test_of_two_joins_without_a_gap_each_is_told_where_it_belongs():
    shots = [event("shot", a, b, id=f"S0{n}", n=n, movement="some") for n, (a, b) in enumerate(((0, 1000), (1000, 2000), (2000, 3000)), 1)]
    told = lambda *joins: {n: brief.render(timeline([*shots, *(event("transition", a, b, id=f"t{a}", type=kind) for a, b, kind in joins)]), []).split(f"\nS0{n} ")[1].split("\nS0")[0].split("\n\n")[0] for n in (2, 3)}
    both = told((1000, 2000, "whip"), (2000, 2300, "dissolve"))
    assert "joined by whip 1.00-2.00" in both[2] and "joined by dissolve 2.00-2.30" in both[3] and "whip" not in both[3]
    dark = told((1000, 1200, "dissolve"), (1700, 2000, "fade_out"), (2000, 2300, "fade_in"))
    assert "1.70-2.00" in dark[2] and "2.00-2.30" in dark[3].split("\n")[0]


def test_a_doubtful_move_has_no_exact_figures_and_a_sure_one_keeps_them():
    data = {"box_from": [0, 140, 40, 40], "box_to": [140, 140, 40, 40], "scale": 2.83, "overshoot": 39, "rotate": 9, "ease": "overshoot", "peak": 1300}
    told = lambda conf: brief.render(timeline([*SHOTS, event("move", 1200, 1800, **data) | {"conf": conf}]), [])
    assert "1.20-1.80 something moves left → right\n" in told(0.7)
    assert "grows to x2.83" in told(0.9) and "overshoots by 39%" in told(0.9)
    assert "x2.83" in brief.around(timeline([*SHOTS, event("move", 1200, 1800, **data) | {"conf": 0.7}]), 1200, 1800)


def test_the_first_lines_of_a_video_are_its_size_and_what_was_counted_however_many_cuts_it_has():
    shots = [event("shot", 1000 * n, 1000 * n + 1000, id=f"S0{n + 1}", n=n + 1) for n in range(3)]
    made = timeline([*shots, *(event("cut", 1000 * n, id=f"cut{n}", frame=25 * n) for n in (1, 2))])
    size, counted = brief.Brief(made, [], 10**6, 0, 3000).facts()  # `report` and `ask` take them one by one
    assert size.startswith("3.00 s") and counted.startswith("Counted: 3 shots (2 hard cuts")
    text = brief.render(made, [])
    assert text.index("Counted: ") < text.index("Hard cuts at 1.00, 2.00.") < text.index("## How to read this")


def test_facts_a_viewer_notices_are_told():
    cards = [event("appear", 1000 + 80 * k, 1080 + 80 * k, id=f"a{k}", box=[40 * k, 100, 38, 60], style="wipe", direction="right", series=[k + 1, 4], gap=80) for k in range(4)]
    title = event("text", 1200, 2800, "text", text="Slowly", role="title", enter="fade", exit="fade", enter_ms=600, exit_ms=120)
    drawn = [event("shot", 0, 1000, id="S01", n=1, pictures_per_second=12.5, made="graphics"), event("shot", 1000, 3000, id="S02", n=2, pictures_per_second=11.9)]
    text = brief.render(timeline([*drawn, event("cut", 1000), *cards, title]), [])
    assert "something appears (wipe right) at left, first of 4 alike, 80 ms apart" in text and "3 of 4" in text
    assert "“Slowly”, enters by fade in the first 0.6 s, leaves by fade\n" in text
    assert "- Each picture is held for some frames, about 12 new ones a second: every shot." in text
    assert "- Probably drawn or rendered on a computer: S01, the other shots could not be judged." in text


def test_a_misquoted_phrase_is_found_and_called_near():
    said = "we brought nine green umbrellas to the ferry before the mill".split()
    words = [event("word", 200 * i, 200 * i + 150, "voice", id=f"word{i}", text=w, speaker="V1") for i, w in enumerate(said)]
    made = timeline([*SHOTS, *words, event("text", 100, 900, "text", text="log in", role="ui"), event("text", 1200, 1900, "text", id="t2", text="院子里的猫睡着了", role="caption")])
    exact = find.lines(made, [], "green umbrellas")
    assert exact.startswith("0.60-0.95 said") and "Near" not in exact and "\n" not in exact
    near = find.lines(made, [], "nine grey umbrella")
    assert near.splitlines()[0].endswith("Near it:") and near.splitlines()[1].startswith("0.40-0.95 said") and len(near.splitlines()) == 2
    assert find.lines(made, [], "login").startswith("0.10-0.90 shown") and find.lines(made, [], "的猫睡着").startswith("1.20-1.90 shown")
    assert find.lines(made, [], "purple elephant") == "" == find.lines(made, [], "nine grey umbrella", near=False)


def test_a_bar_is_named_only_when_its_first_beat_is_sure():
    beats = [event("beat", 250 * k, track="music", down=k % 4 == 0) for k in range(12)]
    sync = {"beats": {"cuts": 1, "on_beat": 1, "within_ms": 50, "luck": 0.01, "on_purpose": False}}
    for unsure, says in ((False, ("on a first beat of a bar", "Bars start at 0.00, 1.00, 2.00")), (True, ("on a beat", "Bars may start at"))):
        song = event("music", 0, 3000, "music", tempo=120, bars_unsure=unsure)
        text = brief.render(timeline([*SHOTS, song, *beats]) | {"sync": sync}, [])
        assert all(line in text for line in says), text
        assert "`saw`" not in text and "a word is its start" not in text  # nobody speaks and nobody wrote


def test_the_only_one_of_a_part_is_not_called_the_only_one_of_the_video():
    shots = [event("shot", t, t + 100_000, id=f"S{t // 100_000 + 1:02d}", n=t // 100_000 + 1) for t in range(0, 800_000, 100_000)]
    flashes = [event("flash", 50_000, 50_100, id="f1", colour="white"), event("flash", 650_000, 650_100, id="f2", colour="white")]
    made = timeline([*shots, *flashes], 800_000, parts=[[0, 400_000], [400_000, 800_000]])
    assert "50.00 flash, the only one in this part" in brief.render(made, [], 0)
    assert "50.00 and 650.00 flash, the only two\n" in brief.render(made, [])


def test_what_is_unlike_the_rest_is_pointed_out_and_nothing_else():
    shots = [event("shot", t, t + 1000, id=f"S{t // 1000 + 1:02d}", n=t // 1000 + 1) for t in range(0, 9000, 1000)]
    joins = [event("cut", t, id=f"cut{t}") for t in range(1000, 9000, 1000)]
    assert "Unlike the rest" not in brief.render(timeline(shots + joins, 9000), [])
    joins[4] = event("transition", 4900, 5100, id="join", type="dissolve")
    flicker = [event("text", t, t + (900 if t else 120), "text", id=f"text{t}", text=f"line {t}", role="title") for t in range(0, 8000, 1000)]
    text = brief.render(timeline(shots + joins + flicker, 9000), [])
    assert "## Unlike the rest\n0.00 text of 3 frames, “line 0”, the only one · 4.90 dissolve, the only one\n" in text


def test_a_dense_screen_says_when_and_where_most_of_it_changes():
    left = [event("text", 0, 60_000, "text", id=f"l{i}", text=f"menu {i} item", role="ui", box=[5, 20 * i, 60, 11], height=11) for i in range(8)]
    panel = [event("text", 20_000 + i, 40_000, "text", id=f"p{i}", text=f"detail {i} line", role="ui", box=[110, 20 * i, 60, 11], height=11) for i in range(6)]
    text = brief.render(timeline([event("shot", 0, 60_000, id="S01", n=1), *left, *panel], 60_000), [])
    assert "text: the screen changes most at 20.00 on the right (“detail 0 line”), 40.00 on the right · " in text


def test_copies_of_a_job_share_what_one_of_them_worked_out(video, tmp_path):
    import copy
    from concurrent.futures import ThreadPoolExecutor
    from time import sleep

    from pavfmt.core import Job

    job, asked = Job(video, tmp_path), []

    def work(job):
        asked.append(job)
        sleep(0.05)
        return len(asked)

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda side: side.once(work), [copy.copy(job) for _ in range(4)])) == [1, 1, 1, 1]
    broken = lambda job: 1 / 0
    for _ in range(2):  # a failure is told to everyone who asks
        with pytest.raises(ZeroDivisionError):
            job.once(broken)


def test_over_a_picture_that_moves_only_texts_laid_on_it_and_drawn_pages_keep_their_things():
    from types import SimpleNamespace

    from pavfmt.core import Event
    from pavfmt.things import sift

    def event(kind, start, long=100, **data):
        return Event("picture", kind, start, start + long, 0.95, 16, "motion", data)

    shots = [event("shot", 0, 5000), event("shot", 5000, 5000, made="page"), event("shot", 10000, 9000, living=0.6)]
    texts = [Event("text", "text", 0, 900, 1, 0, "text", {"text": "SALE", "role": "title"}), Event("text", "text", 0, 900, 1, 0, "text", {"text": "EXIT", "role": "scene"})]
    place = {"box": [200, 200, 600, 400]}
    flare, sign, title, still = event("appear", 100, loose=True, **place), event("move", 200, loose=True, what="“EXIT”", **place), event("move", 300, loose=True, what="“SALE”"), event("appear", 400, **place)
    passing, page, somebody, perhaps = event("move", 2000, 2500, **place), event("appear", 6000, loose=True), event("move", 11000, 2500, **place), event("appear", 12000, **place)
    media = SimpleNamespace(width=1920, height=1080, frame_ms=100.0, duration_ms=19000)
    scan = SimpleNamespace(ms=np.arange(190) * 100.0, small=np.zeros((190, 27, 48), np.uint8), media=media)  # nothing can be seen of them
    job = SimpleNamespace(media=media, scan=scan, events=[*shots, *texts, event("camera", 1900, 2800, move="zoom_out"), flare, sign, title, still, passing, page, somebody, perhaps])
    job.of = lambda *kinds: [e for e in job.events if e.kind in kinds]
    sift(job)
    assert job.events[6:-1] == [title, page] and [e.conf for e in job.events[6:-1]] == [0.95, 0.5] and job.events[-1].kind == "gap"
    assert not any("loose" in e.data for e in job.events)


def test_a_stage_that_ran_out_of_memory_runs_again_by_itself(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from pavfmt import cli
    from pavfmt.core import Event

    ran, short = [], {"text": MemoryError("no room"), "speech": RuntimeError("Status Message: bad allocation"), "people": ValueError("a fault of its own")}

    def stage(name):
        def work(job):
            ran.append((name, job.alone, [e.kind for e in job.events]))
            if problem := short.pop(name, None) if name != "people" else short[name]:
                raise problem
            job.events.append(Event("picture", name, 0, 1))

        return SimpleNamespace(run=work)

    monkeypatch.setattr(cli, "import_module", lambda name, _: stage(name[1:]))
    job = SimpleNamespace(media=SimpleNamespace(width=1920, height=1080), events=[], absent=[], warnings=[], scan=None, mono16=None, alone=False)
    cli.run_all(job, ("shots", "speech"), tmp_path, "mark", done := [])
    assert {e.kind for e in job.events} == {"shots", "motion", "text", "pointer", "speech", "music", "sound"} == set(done) and len(done) == 7
    assert len(job.warnings) == 1 and "a fault of its own" in job.warnings[0]
    assert [name for name, alone, _ in ran if alone] == ["text", "people", "speech", "music", "sound"] and ("music", True, ["speech"]) in ran  # what built on the words starts over


def test_the_interrupt_key_ends_a_run_at_once_and_keeps_what_is_finished(tmp_path, video):
    shutil.copy(video, tmp_path / "a.mp4")
    (tmp_path / "run.py").write_text(
        "import _thread, threading, time, types\n"
        "from pavfmt import cli\n"
        "def stage(name, _):\n"
        "    return types.SimpleNamespace(run=lambda job: name == '.motion' and (threading.Timer(0.3, _thread.interrupt_main).start(), time.sleep(60)), ahead=lambda job: None)\n"
        "cli.import_module = stage\n"
        "cli.main(['a.mp4'])\n"
    )
    begun = time.time()
    ended = subprocess.run([sys.executable, "run.py"], cwd=tmp_path, capture_output=True, text=True, timeout=50, env=os.environ | {"PYTHONPATH": str(Path(brief.__file__).parents[1])})
    assert ended.returncode == 130 and time.time() - begun < 40 and "Traceback" not in ended.stderr
    assert "the same command goes on from there" in ended.stderr and (folder_for(tmp_path / "a.mp4") / ".work" / "shots.json").is_file()


@pytest.mark.parametrize("asked, first", [
    (["cmopare", "a", "b"], "There is no command cmopare, and no file of that name. Did you mean `pavfmt compare`?"), (["xyzzy"], "There is no command xyzzy, and no file of that name."),
    (["a.mp4", "--part"], "--part: expected one argument"), (["captions", "a.mp4", "--as", "odt"], "--as: invalid choice: 'odt'"), (["tidy"], "Missing: video"), (["look"], "Missing: pack"),
    (["a.mp4", "b.mp4"], "Not understood: b.mp4"), (["breakdown"], "Say which video: pavfmt breakdown VIDEO"), (["gone.mp4"], "There is no file gone.mp4"),
    (["at", "{pack}", "1", "--every"], "--every goes with look"), (["listen", "{pack}", "1", "--fps", "3"], "--fps goes with look"), (["note", "{pack}", "S01 x", "--diff"], "--diff goes with look"),
])  # fmt: skip
def test_a_wrong_command_says_first_what_is_wrong_and_then_only_how_that_one_is_written(pack, capsys, tmp_path, monkeypatch, asked, first):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as said:
        main([a.format(pack=pack.folder) for a in asked])
    told = str(said.value)
    assert told.startswith(first) and len(told) < 900 and capsys.readouterr() == ("", "")
    if asked[0] in ("tidy", "look", "captions"):
        assert f"\npavfmt {asked[0]} " in told and "pavfmt find" not in told


def test_help_says_when_there_is_no_such_page_and_how_the_command_itself_is_written(capsys):
    main(["help", "nosuch"])
    assert capsys.readouterr().out.startswith("There is no page nosuch.")
    main(["at", "--help"])
    told = capsys.readouterr().out
    assert told.startswith("pavfmt at PACK 6.75") and "# Closer: at, look, listen" in told
    main(["export", "--help"])
    told = capsys.readouterr().out
    assert told.startswith("pavfmt export PACK") and "pavfmt captions" in told
    main(["look", "--help"])
    told = capsys.readouterr().out
    assert told.startswith("# Closer") and "--diff" in told and "pavfmt find" not in told


def test_a_pack_given_with_again_or_another_sound_track_is_measured_and_not_only_shown(pack, monkeypatch, tmp_path, video, capsys):
    from pavfmt import cli

    made = []
    monkeypatch.setattr(cli, "fresh", lambda video, folder, again, track, *_: made.append((video.resolve(), folder.resolve(), again, track)) or "new")
    main([str(pack.folder)])
    assert not made
    main([str(pack.folder), "--again"])
    main([str(pack.folder), "--sound", "2"])
    assert made == [(video.resolve(), pack.folder.resolve(), True, None), (video.resolve(), pack.folder.resolve(), False, 2)]
    shutil.copytree(pack.folder, tmp_path / pack.folder.name)
    with pytest.raises(SystemExit, match="The video is gone, or"):
        main([str(tmp_path / pack.folder.name), "--again"])


def test_a_part_that_is_not_there_is_refused_before_anything_else_is_said(pack, capsys):
    with pytest.raises(SystemExit, match="only 0:03 long"):
        main([str(pack.folder), "--part", "60-70"])
    assert not capsys.readouterr().err


def test_after_a_quick_look_a_measured_part_answers_what_lies_in_it(tmp_path, capsys):
    (tmp_path / "a.mp4").write_bytes(b"film")
    quick, part = timeline(SHOTS, 60_000), timeline([event("shot", 10_000, 20_000, id="S01", n=1), event("effect", 12_500, 12_600, "sound", shape="click")], 60_000)
    quick["source"] |= {"quick": True}
    part["source"] |= {"part": [10_000, 20_000]}
    Pack(tmp_path / "a.mp4.pavfmt", quick).save()
    Pack(tmp_path / "a.mp4.part-10-20.pavfmt", part).save()
    main(["at", str(tmp_path / "a.mp4"), "12.5"])
    told = capsys.readouterr().out
    assert "click" in told and "quick look" not in told
    for asked in (["1.5"], ["12.5", "30"], ["some words"]):
        main(["at", str(tmp_path / "a.mp4"), *asked])
        assert "This was a quick look" in capsys.readouterr().out


def test_a_quick_look_takes_the_words_that_were_given(tmp_path, video, monkeypatch, capsys):
    from types import SimpleNamespace

    from pavfmt import cli
    from pavfmt.core import Event

    def heard(job):
        for n, text in enumerate(("Meet", "Joan", "Kettelbee", "today.")):
            job.events.append(Event("voice", "word", 300 * n, 300 * n + 250, data={"text": text}))
        job.events.append(Event("voice", "speech", 0, 1150, data={"text": "Meet Joan Kettelbee today.", "language": "en"}))

    monkeypatch.setattr(cli, "import_module", lambda name, _: SimpleNamespace(run=heard if name == ".heard" else lambda job: None, ahead=lambda job: None, captions=lambda job: None))
    (tmp_path / "names.txt").write_text("Joan Kettleby")
    main([str(video), "--quick", "--words", str(tmp_path / "names.txt"), "--out", str(tmp_path)])
    told = capsys.readouterr().out
    assert "Kettleby" in told and "Kettelbee today" not in told


def test_pictures_that_cannot_be_read_are_one_warning_and_not_one_for_each_step_that_needs_them(tmp_path, video, monkeypatch):
    from types import SimpleNamespace

    from pavfmt import cli
    from pavfmt.core import Job

    class Broken(Job):
        scan = property(lambda self: 1 / 0)

    monkeypatch.setattr(cli, "import_module", lambda *_: SimpleNamespace(run=lambda job: None, ahead=lambda job: None))
    made = cli.measure(Broken(video, tmp_path), video, tmp_path)
    assert made["warnings"] == ["The pictures could not be read: ZeroDivisionError: division by zero"]


def test_a_lock_that_nobody_holds_any_more_is_opened(tmp_path):
    kept = Pack(tmp_path / "a.mp4.pavfmt", timeline(SHOTS))
    kept.save()
    (kept.folder / ".lock").touch()
    os.utime(kept.folder / ".lock", (1, 1))
    begun = time.time()
    with kept.lock():
        assert time.time() - begun < 5
    assert not (kept.folder / ".lock").exists()


def test_why_there_are_no_words_is_told_as_it_is():
    from pavfmt.pack import wordless

    assert wordless(timeline(SHOTS)) == "Nobody talks in a.mp4, as measured."
    silent, failed = timeline(SHOTS), timeline(SHOTS, warnings=["A voice is heard at 0:01.0 to 0:02.0. What it says was not read.", "Measuring speech stopped: the model bells could not be fetched."])
    silent["source"]["sound"] = False
    failed["source"]["measured"] = ["shots"]
    assert wordless(silent) == "a.mp4 has no sound."
    assert wordless(failed) == "What is said in a.mp4 was not measured. A voice is heard at 0:01.0 to 0:02.0. What it says was not read. Measuring speech stopped: the model bells could not be fetched."


def full(*_, **__):
    raise OSError(28, "No space left on device", "somewhere")


def test_a_full_disk_costs_no_stage_and_is_told_in_words(tmp_path, monkeypatch, video, capsys):
    from types import SimpleNamespace

    from pavfmt import cli, media, pack

    monkeypatch.setattr(cli, "import_module", lambda name, _: SimpleNamespace(run=lambda job: job.absent.append(name)))
    monkeypatch.setattr(cli, "write", full)
    job = SimpleNamespace(events=[], absent=[], warnings=[], scan=None, alone=False)
    cli.run(job, ("shots",), tmp_path, "mark", done := [])
    assert len(done) == len(job.absent) == 5 and not job.warnings and "No space left" in capsys.readouterr().err
    monkeypatch.setattr(pack, "write", full)
    monkeypatch.setattr(cli, "measure", lambda job, video, folder, quick: timeline(SHOTS) | {"source": cli.describe_source(job, folder, [])})
    with pytest.raises(SystemExit, match="The disk is full"):
        main([str(video), "--out", str(tmp_path)])
    kept = pack.Kept(tmp_path / "kept.jsonl")
    kept.add("a", "1")
    kept.out.close()
    kept.out = SimpleNamespace(write=full, flush=full, close=lambda: None)
    kept.add("b", "2")
    kept.add("c", "3")
    monkeypatch.setattr(media, "LARGE", 10)
    monkeypatch.setattr(media.np, "memmap", full)
    assert media.room((4, 5), np.float32).shape == (4, 5)


def test_a_folder_name_that_cannot_be_is_refused_in_words(tmp_path, monkeypatch, video):
    def forbidden(path, *_, **__):
        raise OSError(22, "The filename, directory name, or volume label syntax is incorrect", str(path))

    monkeypatch.setattr(Path, "mkdir", forbidden)
    with pytest.raises(SystemExit, match="Cannot write .*two shots.mp4.pavfmt"):
        main([str(video), "--out", str(tmp_path / "a: b")])


def test_where_a_stage_went_wrong_is_kept_for_whoever_mends_it(tmp_path, monkeypatch, video, capsys):
    from types import SimpleNamespace

    from pavfmt import cli

    def measure(job, video, folder, quick):
        cli.run(job, ("shots",), folder / ".work", "mark", [])
        return timeline([]) | {"source": cli.describe_source(job, folder, [])}

    monkeypatch.setattr(cli, "measure", measure)
    monkeypatch.setattr(cli, "import_module", lambda *_: SimpleNamespace(run=lambda job: 1 // 0))
    main([str(video), "--out", str(tmp_path)])
    told = (folder_for(video, tmp_path) / "problems.txt").read_text("utf-8")
    assert "ZeroDivisionError" in told and "test_pack.py" in told and "problems.txt" in capsys.readouterr().err
    monkeypatch.setattr(cli, "import_module", lambda *_: SimpleNamespace(run=lambda job: None))
    main([str(video), "--out", str(tmp_path), "--again"])
    assert not (folder_for(video, tmp_path) / "problems.txt").exists()


def test_a_second_command_on_a_video_waits_for_the_first_and_measures_nothing_twice(tmp_path, monkeypatch, video, capsys):
    from concurrent.futures import ThreadPoolExecutor

    from pavfmt import cli

    made = []

    def measure(job, video, folder, quick):
        made.append(quick)
        time.sleep(0.8)
        return timeline(SHOTS) | {"source": cli.describe_source(job, folder, [])}

    monkeypatch.setattr(cli, "measure", measure)
    with ThreadPoolExecutor(3) as pool:
        told = list(pool.map(lambda again: cli.make(video, tmp_path, again), (True, False, True)))
    assert made == [False] and told[0] == told[1] == told[2] and "S02" in told[0]
    assert capsys.readouterr().err.count("Another command is measuring two shots.mp4") == 2


def test_old_pictures_stay_until_the_new_ones_are_there(pack, video, tmp_path, monkeypatch):
    from pavfmt import cli
    from pavfmt.core import Job

    folder = tmp_path / "a.pavfmt"
    shutil.copytree(pack.folder, folder)
    (folder / "sheets" / "07.webp").write_bytes(b"a page more than there will be")
    (folder / "parts").mkdir()
    old, draw = (folder / "sheets" / "01.webp").stat().st_mtime_ns, sheets.draw

    def slow(*given):
        there = (folder / "sheets" / "07.webp").is_file(), (folder / "parts").is_dir(), (folder / "sheets" / "01.webp").stat().st_mtime_ns == old
        found = draw(*given)
        assert there == (True, True, True) == (*there[:2], (folder / "sheets" / "01.webp").stat().st_mtime_ns == old)
        return found

    monkeypatch.setattr(sheets, "draw", slow)
    made = cli.finish(timeline(SHOTS), Job(video, folder), folder)
    assert "drawn" not in str(made["warnings"]) and all((folder / p["file"]).is_file() for p in made["pictures"])
    assert (folder / "sheets" / "01.webp").stat().st_mtime_ns != old and not (folder / "sheets" / "07.webp").exists() and not (folder / "parts").exists()
    assert not (folder / ".new").exists()


def held_open(monkeypatch, name, tries):
    """As on Windows while another program has this file open: for so many `tries` it can be neither replaced nor deleted."""
    replace, unlink, left = os.replace, Path.unlink, [tries]

    def refused(path):
        if Path(path).name == name and left[0]:
            left[0] -= 1
            raise PermissionError(13, "The process cannot access the file because it is being used by another process", str(path))

    monkeypatch.setattr(os, "replace", lambda a, b: refused(b) or replace(a, b))
    monkeypatch.setattr(Path, "unlink", lambda path, missing_ok=False: refused(path) or unlink(path, missing_ok=missing_ok))


@pytest.fixture
def starved(monkeypatch):
    """A computer so busy that a second has gone by whenever somebody looks at the clock."""
    now = iter(range(10**9))
    monkeypatch.setattr(time, "monotonic", lambda: next(now))


def test_a_busy_computer_does_not_use_up_the_patience_for_a_file_that_is_open(tmp_path, monkeypatch, starved):
    from pavfmt import cli, pack

    (tmp_path / ".new" / "sheets").mkdir(parents=True)
    (tmp_path / ".new" / "sheets" / "01.webp").write_bytes(b"new")
    (tmp_path / "sheets").mkdir()
    for file in (tmp_path / "sheets" / "01.webp", tmp_path / "brief.md"):
        file.write_bytes(b"old")
    written = []
    monkeypatch.setattr(Path, "write_text", lambda path, text, *_, write=Path.write_text, **how: written.append(path.name) or write(path, text, *_, **how))
    held_open(monkeypatch, "01.webp", 4)
    assert cli.put_in_place(tmp_path / ".new", tmp_path) == [] and (tmp_path / "sheets" / "01.webp").read_bytes() == b"new"
    held_open(monkeypatch, "brief.md", 4)
    pack.write(tmp_path / "brief.md", "new\n")
    assert (tmp_path / "brief.md").read_bytes() == b"new\n" and written == [f"brief.md.{os.getpid()}"]  # replaced in one step, not written over


@pytest.mark.parametrize("name, tries, stays", [("01.webp", 2, False), ("01.webp", 10**6, True), ("07.webp", 10**6, True), ("frames.npz", 10**6, True)])
def test_a_picture_that_is_open_elsewhere_never_costs_the_measurement(pack, video, tmp_path, monkeypatch, name, tries, stays):
    from pavfmt import cli
    from pavfmt.core import Job

    folder = tmp_path / "a.pavfmt"
    shutil.copytree(pack.folder, folder)
    (folder / "sheets" / "07.webp").write_bytes(b"a page more than there will be")
    file = folder / name if name == "frames.npz" else folder / "sheets" / name
    file.write_bytes(b"old")
    monkeypatch.setattr("pavfmt.pack.PATIENCE", 0.3)
    held_open(monkeypatch, name, tries)
    made = cli.finish(timeline(SHOTS), Job(video, folder), folder)
    told, shown = [w for w in made["warnings"] if "another program" in w], [p["file"] for p in made["pictures"]]
    assert (file.exists() and file.read_bytes() == b"old") == stays == bool(told) and not (folder / ".new").exists()
    assert not stays or f"{file.relative_to(folder).as_posix()} " in told[0] and f"sheets/{name}" not in shown  # an old page is not told as a new one
    assert shown == ["sheets/01.webp"] * (not (stays and name == "01.webp")) and all((folder / file).read_bytes() != b"old" for file in shown)


@pytest.mark.parametrize("tries", [3, 10**6])
def test_the_brief_is_written_while_another_program_has_it_open(tmp_path, monkeypatch, tries):
    from pavfmt import pack

    (tmp_path / "brief.md").write_text("old", "utf-8")
    monkeypatch.setattr(pack, "PATIENCE", 0.3)
    held_open(monkeypatch, "brief.md", tries)
    pack.write(tmp_path / "brief.md", "new\n")
    assert (tmp_path / "brief.md").read_bytes() == b"new\n" and [p.name for p in tmp_path.iterdir()] == ["brief.md"]


def raised(problem, *, by=None):
    try:
        raise problem from by
    except Exception as known:
        return known


@pytest.mark.parametrize("problem, short", [
    (MemoryError(), True), (av.error.MemoryError(12, "Cannot allocate memory"), True), (cv2.error("OpenCV(5.1.0) alloc.cpp:73: error: (-4:Insufficient memory) Failed to allocate 40000000000 bytes in function 'OutOfMemoryError'"), True),
    (cv2.error("bad allocation"), True), (RuntimeError("[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : std::bad_alloc"), True), (RuntimeError("bfc_arena.cc Failed to allocate memory for requested buffer of size 8388608"), True),
    (raised(SystemError("<built-in function resize> returned a result with an exception set"), by=MemoryError()), True), (RuntimeError("can't start new thread"), True),
    (cv2.error("(-215:Assertion failed) !ssize.empty() in function 'resize'"), False), (SystemError("<built-in function resize> returned a result with an exception set"), False), (ValueError("none of it"), False),
])  # fmt: skip
def test_short_memory_is_known_whoever_says_it(problem, short):
    from pavfmt.cli import starving

    assert starving(problem) == short


def test_pictures_that_could_not_be_read_or_drawn_for_want_of_memory_are_tried_again(tmp_path, monkeypatch, video, capsys):
    from types import SimpleNamespace

    from pavfmt import cli
    from pavfmt.core import Job

    class Short(Job):
        tries = 0

        @property
        def scan(self):
            Short.tries += 1
            if Short.tries == 1:
                raise cv2.error("(-4:Insufficient memory) Failed to allocate 9 bytes")
            return super().scan

    ran = []
    monkeypatch.setattr(cli, "import_module", lambda name, _: SimpleNamespace(run=lambda job: ran.append(name)))
    job = Short(video, tmp_path)
    cli.run_all(job, ("shots",), tmp_path, "mark", done := [])
    assert set(done) == {"shots", "motion", "text", "people", "pointer"} and not job.warnings
    draw, short = sheets.draw, [MemoryError("no room")]
    monkeypatch.setattr(sheets, "draw", lambda *given: draw(*given) if not short else (_ for _ in ()).throw(short.pop()))
    made = cli.finish(timeline(SHOTS), job, tmp_path)
    assert made["pictures"] and "drawn" not in str(made["warnings"])


def test_no_note_from_one_stage_to_the_next_is_left_in_the_timeline():
    from types import SimpleNamespace

    from pavfmt.core import Event
    from pavfmt.things import sift

    blink = Event("picture", "change", 100, 900, 0.9, 16, "motion", {"box": [0, 0, 9, 9], "times": 4, "loose": True})
    job = SimpleNamespace(media=SimpleNamespace(width=1920, height=1080), events=[blink], of=lambda *kinds: [])
    sift(job)
    assert job.events == [blink] and "loose" not in blink.data


def test_hangs_stand_in_the_brief():
    told = lambda *hangs: brief.render(timeline([event("shot", 0, 3000, n=1, id="S01")], hangs=list(hangs)), [])
    assert "- The picture hangs while something moves: 2.00 for 0.30 s, 1.00 for 0.07 s, then jumps ahead" in told([1000, 67, "ahead"], [2000, 300, ""])
    assert "hangs" not in told()


def test_the_name_of_a_video_cannot_run_a_command_from_a_printed_line():
    for name, line in {
        "a/plain-1.mp4": "a/plain-1.mp4",
        "my clip & more (1).mp4": '"my clip & more (1).mp4"',
        "clip $(calc).mp4": "'clip $(calc).mp4'",
        "`calc`.mp4": "'`calc`.mp4'",
        'a";calc;".mp4': "'a\";calc;\".mp4'",
        "x”;calc;“.mp4": "'x”;calc;“.mp4'",  # PowerShell
        "it's $(calc) & calc.mp4": """'it'"'"'s $(calc) '"&"' calc.mp4'""",  # cmd
        "a’;calc;‘$.mp4": """'a'"’"';calc;'"‘"'$.mp4'""",  # PowerShell
    }.items():
        assert typed(name) == line
        if os.name != "nt":
            assert subprocess.run(["sh", "-c", f"printf %s {line}"], capture_output=True, text=True).stdout == name


@pytest.mark.parametrize(("hz", "told"), [((110, 205), ("low voice, from the left", "high voice")), ((150, 160), ("from the left", "")), ((190, 240), ("low voice, from the left", "high voice")), ((None, None), ("from the left", ""))])
def test_a_voice_is_told_by_how_it_sounds_at_its_first_words(hz, told):
    lines = [(0, 900, "V1"), (1000, 1900, "V2"), (2000, 2900, "V1")]
    talk = [event("speech", a, b, "voice", id=f"s{a}", text="so it goes", speaker=who, **({"hz": hz[who == "V2"]} if hz[0] else {}), **({"side": "left"} if who == "V1" else {})) for a, b, who in lines]
    text = brief.render(timeline([*SHOTS, *talk]), [])
    one, two = (f"{who} ({how}) “" if how else f"{who} “" for who, how in zip(("V1", "V2"), told))
    assert one in text and two in text and text.count("from the left") == 1


def test_what_comes_in_from_outside_says_when_it_is_first_seen():
    slide = lambda box, seen: brief.render(timeline([*SHOTS, event("move", 1200, 2200, box_from=box, box_to=[20, 20, 90, 60], seen=[seen, 2100], ease="in-out") | {"conf": 0.9}]), [])
    assert ", slow at both ends, first seen at 1.45\n" in slide([20, 320, 90, 60], 1450)
    assert "first seen" not in slide([20, 320, 90, 60], 1230) and "first seen" not in slide([20, 200, 90, 60], 1450)
