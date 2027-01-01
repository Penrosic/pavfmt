import json
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from pavfmt import brief, cli, glimpse, heard, hearing, languages, speech, text
from pavfmt.core import Event, Job
from pavfmt.pack import SCHEMA, Pack, folder_for

RATE, FPS = speech.RATE, 25
SAID = " We need the change that you want and it is time".split(" ")[1:]


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """Four seconds, two shots: noise with OPEN on it, then other noise with CLOSED. A tone that begins at 0.5 s."""
    path, noise = tmp_path_factory.mktemp("clip") / "door.mp4", np.random.default_rng(1)
    grounds = [cv2.resize(noise.integers(0, 120, (9, 16, 3), np.uint8), (320, 180), interpolation=cv2.INTER_CUBIC) for _ in range(2)]
    with av.open(str(path), "w") as box:
        pictures, sound = box.add_stream("libx264", FPS, width=320, height=180, pix_fmt="yuv420p"), box.add_stream("aac", 48000)
        for i in range(4 * FPS):
            image = grounds[i >= 2 * FPS].copy()
            cv2.putText(image, "OPEN" if i < 2 * FPS else "CLOSED", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)
            box.mux(pictures.encode(av.VideoFrame.from_ndarray(image, "rgb24")))
        wave = np.sin(np.arange(4 * 48000) * 2 * np.pi * 440 / 48000).astype(np.float32) * 0.3
        wave[:24000] = 0
        block = av.AudioFrame.from_ndarray(wave[None], "fltp", "mono")
        block.rate, block.pts = 48000, 0
        box.mux([*sound.encode(block), *pictures.encode(None), *sound.encode(None)])
    return path


class Recogniser:
    def __init__(self):
        self.read = []

    def recognize(self, clip, sample_rate):
        self.read.append(len(clip) / RATE)
        at = np.linspace(0.6, len(clip) / RATE, len(SAID) + 1).tolist()
        return SimpleNamespace(text=" ".join(SAID), tokens=[f" {w}" for w in SAID], timestamps=at[:-1], end_timestamps=at[1:], logprobs=[np.float32(-0.01)] * len(SAID))


class Eyes(text.Reader):
    """Finds one line in the middle, and reads it by how much of it is light."""

    finder, sure = None, 0.99
    net = staticmethod(lambda *_: None)

    def find(self, bgr, ratio):
        return [np.float32([[38, 60], [230, 60], [230, 108], [38, 108]])]

    def read(self, crops, model):
        words = ["OPEN" if (crop[:, 130:] > 240).mean() < 0.1 else "CLOSED" for crop in crops]
        return [(w, self.sure, (np.arange(len(w)) + 0.5) / len(w)) for w in words]


@pytest.fixture
def models(monkeypatch):
    """Stand-ins for all models: a voice from 0.5 s on, music throughout."""
    reader, scores = Recogniser(), np.zeros((1, 527))
    scores[0, hearing.names().index("Music")] = 0.9
    monkeypatch.setattr(speech, "main_recogniser", lambda: reader)

    def chance(sound, first=lambda: None):
        first()
        return (np.arange(-(-len(sound) // speech.STEP)) * speech.STEP / RATE > 0.5).astype(float)

    monkeypatch.setattr(speech, "voice_chance", chance)
    monkeypatch.setattr(hearing, "over_time", lambda job: (np.zeros(1), scores))
    monkeypatch.setattr(text, "Reader", Eyes)
    return reader


def test_a_quick_look_tells_cuts_words_and_texts_and_says_what_is_open(video, models, tmp_path, capsys):
    cli.main([str(video), "--quick", "--out", str(tmp_path)])
    told = capsys.readouterr().out
    assert "quick brief" in told and "2 shots (1 hard cut" in told and "S02 2.00-4.00 · cut" in told
    assert "0.60 We 0.91 need" in told and "Counted: 2 shots" in told and "11 words said · music · longest silence 0." in told
    assert "“OPEN”" in told and "“CLOSED”" in told
    head = told.split("## How")[0]
    assert "NOT measured yet" in head and "sound effects" in head and "`pavfmt VIDEO`" in head
    assert "texts on screen" not in told and "voices" not in told and "BPM" not in told
    folder = folder_for(video, tmp_path)
    assert (folder / "sheets" / "01.webp").is_file() and not (folder / "stills").exists()
    texts = [e for e in Pack(folder).timeline["events"] if e["kind"] == "text"]
    assert all("enter" not in e["data"] for e in texts) and texts[0]["end"] < 2000 <= texts[-1]["start"]


def test_quick_is_a_job_that_brings_its_page(monkeypatch, capsys):
    monkeypatch.setattr(cli, "analyse", " ".join)
    cli.main(["quick", "a.mp4"])
    out = capsys.readouterr().out
    assert out.startswith("# A first answer for a long video") and out.endswith("\na.mp4 --quick\n")


def test_a_text_that_was_read_once_and_not_surely_carries_a_question_mark(video, models, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Eyes, "sure", 0.85)
    monkeypatch.setattr(glimpse, "PARTS", 1)
    monkeypatch.setattr(glimpse, "LOOKS", 2)
    cli.main([str(video), "--quick", "--out", str(tmp_path)])
    told = capsys.readouterr().out
    assert "“OPEN”?" in told and "“CLOSED”?" in told


def test_the_full_run_goes_on_from_a_quick_look(video, models, tmp_path, monkeypatch, capsys):
    asked = [str(video), "--out", str(tmp_path)]
    cli.main([*asked, "--quick"])
    monkeypatch.setattr(cli, "NEXT", {})
    monkeypatch.setattr(cli, "AHEAD", {"text": "nothing"})
    monkeypatch.setattr(speech, "main_recogniser", lambda: pytest.fail("it has read all this before"))
    monkeypatch.setattr(speech.voices, "assign", lambda sound, words: ([], {}))
    capsys.readouterr()
    cli.main(asked)
    out, err = capsys.readouterr()
    assert "cuts and joins: kept from the last run" in err and "QUICK" not in out and "11 spoken words by 1 voice" in out
    folder = folder_for(video, tmp_path)
    assert not (folder / ".work").exists()
    cli.main([*asked, "--quick"])  # a full pack answers that as well
    assert capsys.readouterr().out.strip() == out.strip()


def test_a_long_video_has_a_first_brief_while_the_rest_is_measured(video, models, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "FIRST", 3000)
    monkeypatch.setattr(cli, "NEXT", {})
    monkeypatch.setattr(cli, "AHEAD", {"text": "nothing"})
    monkeypatch.setattr(speech.voices, "assign", lambda sound, words: ([], {}))
    saved, save = [], Pack.save
    monkeypatch.setattr(Pack, "save", lambda pack: saved.append(pack.quick) or save(pack))
    cli.main([str(video), "--out", str(tmp_path)])
    out, err = capsys.readouterr()
    assert saved == [True, False] and "Counted: 2 shots" in err and "A first brief" in err and "QUICK" not in out
    assert "LUFS" not in out and out.count("11 spoken words") == 1 and len(models.read) == 1  # each piece of talk read once, nothing told twice


def test_what_needs_the_whole_pack_measures_the_rest_first(video, models, tmp_path, monkeypatch, capsys):
    cli.main([str(video), "--quick", "--out", str(tmp_path)])
    folder, asked = folder_for(video, tmp_path), []
    cli.main(["at", str(folder), "1.0"])
    assert "“OPEN”" in (told := capsys.readouterr().out) and told.count("not measured yet") == 1
    monkeypatch.setattr(cli, "make", lambda *given: asked.append(given))
    assert cli.complete(str(folder)) == str(folder) and asked == [(video, tmp_path, False, None, None)]


def test_the_frames_that_are_read_stand_still_and_lie_all_over_the_video():
    places, times = np.zeros((300, 4, 4), bool), np.arange(300) * 40.0
    places[40:81] = places[200] = places[210] = True  # a second and a half in which nothing holds still, and a text of 0.4 s
    frames = glimpse.stillest(places, times, 12)
    assert frames == sorted(set(frames)) and {20, 140, 205, 255} == {f for f in frames if not 40 <= f < 80} and len(frames) == 5
    assert glimpse.stillest(places[:0], times[:0], 12) == [] and glimpse.stillest(places[:1], times[:1], 12) == [0]


def test_talk_is_read_in_short_pieces_and_never_twice(models, tmp_path):
    sound = np.random.default_rng(0).normal(0, 0.1, 50 * RATE).astype(np.float32)
    job = SimpleNamespace(mono16=sound, out=tmp_path, warnings=[], absent=[], alone=False, media=SimpleNamespace(offset=0))
    words = heard.said(job)
    assert max(models.read) <= speech.PIECE + 5 and len(models.read) == len(words) / len(SAID) > 2
    before = len(models.read)
    assert [w.start for w in heard.said(job)] == [w.start for w in words] and len(models.read) == before


def test_a_language_of_another_recogniser_is_named_and_left_to_the_full_run(models, tmp_path, monkeypatch):
    monkeypatch.setattr(languages, "plainly", lambda heard: None)
    monkeypatch.setattr(languages, "Language", lambda: lambda clip: ("hi", 0.9))
    monkeypatch.setattr(languages, "other_words", lambda *_: pytest.fail("too slow for a quick look"))
    job = SimpleNamespace(mono16=np.ones(26 * RATE, np.float32), out=tmp_path, warnings=[], absent=[], alone=False, media=SimpleNamespace(offset=0))
    assert heard.said(job) == [] and not job.absent and len(models.read) > 1
    assert job.warnings == ["Someone speaks Hindi at 0:00.0 to 0:26.0. A quick look cannot read it, the full run can."]
    assert "speech in Hindi, which only the full run reads · no music" in brief.render(quick([]) | {"warnings": job.warnings}, [])


def event(kind, start, end, track="picture", **data):
    return {"id": f"{kind}{start}", "track": track, "kind": kind, "start": start, "end": end, "data": data}


def quick(events):
    source = {"file": "a.mp4", "path": "../a.mp4", "width": 180, "height": 320, "fps": 25, "frames": 100, "duration": 4000, "sound": True, "measured": ["shots", "glimpse", "heard"], "quick": True}
    return {"version": SCHEMA, "source": source, "events": events, "links": [], "sync": {}, "absent": [], "warnings": []}


def test_captions_that_repeat_the_voice_are_told_in_one_line():
    job = Job.__new__(Job)
    spoken = ["grind", "one", "step", "finer", "every", "day"]
    job.events = [Event("voice", "word", i * 500, i * 500 + 400, data={"text": w}) for i, w in enumerate(spoken)]
    job.events += [Event("text", "text", i * 500 + 200, i * 500 + 200, data={"text": w.upper(), "box": [40, 250, 90, 20], "height": 20, "colour": "white"}) for i, w in enumerate(spoken)]
    job.events.append(Event("text", "text", 200, 200, data={"text": "MORNING BAR", "box": [40, 20, 90, 20], "height": 20, "colour": "white"}))
    glimpse.captions(job)
    told = brief.render(quick([event("shot", 0, 4000, n=1), *json.loads(json.dumps([e.to_json() for e in job.events]))]), [])
    assert "“MORNING BAR”" in told and "“FINER”" not in told and "Captions repeat what is said, usually white, bottom" in told


def test_after_a_quick_look_at_a_long_video_a_part_can_be_measured():
    def head(length, part=None):
        made = quick([event("shot", 0, length, n=1)]) | {"parts": [[0, length / 2], [length / 2, length]] if length > 300_000 else []}
        made["source"]["duration"] = length
        return brief.render(made, [], part).split("## How")[0]

    assert "--part 1:00-2:30" in head(600_000) and "--part 300.00-600.00` for this part" in head(600_000, 1)
    assert "--part" not in head(30_000) and "`pavfmt VIDEO`" in head(30_000)


def test_many_texts_are_told_by_the_frame_they_were_read_in_the_largest_first():
    texts = [event("text", 1000 * (i % 3), 1000 * (i % 3), "text", text=f"Sign {i}", box=[10, 10 * i, 50, 8], height=8 + i) for i in range(40)]
    told = brief.render(quick([event("shot", 0, 4000, n=1), *texts, event("text", 3000, 3900, "text", text="Sign 39", box=[10, 10, 50, 8], height=47)]), [])
    (lane,) = [line for line in told.splitlines() if line.startswith("  text: ")]
    assert lane.startswith("  text: 0.00 “Sign 18”") and "“Sign 15”" not in lane and lane.endswith("and 16 smaller ones") and lane.count("“Sign 39”") == 1


def test_a_search_says_that_a_quick_look_holds_little_and_an_overview_names_its_largest_text(tmp_path, capsys):
    words = [event("word", 1000, 1400, "voice", text="umbrella"), event("text", 500, 500, "text", text="MORNING BAR", box=[9, 9, 90, 40], height=40)]
    Pack(tmp_path / "a.mp4.pavfmt", quick([event("shot", 0, 4000, n=1), *words])).save()
    cli.main(["find", str(tmp_path), "umbrella"])
    found = capsys.readouterr().out
    assert "umbrella" in found and found.rstrip().endswith("`pavfmt VIDEO` measures them.")
    cli.main([str(tmp_path)])
    assert "shows “MORNING BAR”" in capsys.readouterr().out
