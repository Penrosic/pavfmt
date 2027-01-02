import re
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest

from pavfmt import brief, cli, notes
from pavfmt.check import Check
from pavfmt.core import Event, Job
from pavfmt.export import Edit, export
from pavfmt.media import Media
from pavfmt.pack import Pack, folder_for
from pavfmt.part import AROUND, TIMES, Part, later

RATE = 8000


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """Thirty seconds, five frames a second. Frame i is grey level i, second n is heard at level n."""
    path = tmp_path_factory.mktemp("clip") / "long talk.mkv"
    with av.open(str(path), "w") as box:
        picture, sound = box.add_stream("ffv1", 5, width=64, height=64, pix_fmt="yuv420p"), box.add_stream("pcm_s16le", RATE, layout="mono")
        picture.codec_context.gop_size = 5
        for i in range(150):
            box.mux(picture.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), i, np.uint8), "rgb24")))
        box.mux(picture.encode(None))
        tone = np.where(np.arange(30 * RATE) % 20 < 10, 1, -1) * (np.arange(30 * RATE) // RATE + 1) * 500
        block = av.AudioFrame.from_ndarray(tone.astype(np.int16)[None], "s16", "mono")
        block.sample_rate, block.pts, block.time_base = RATE, 0, Fraction(1, RATE)
        box.mux([*sound.encode(block), *sound.encode(None)])
    return path


def test_a_part_has_the_frames_and_the_sound_of_the_whole_from_a_little_before_to_a_little_after(video):
    whole = Media(video)
    part = Part(whole, 12_000, 14_000)
    assert (part.offset, part.first, part.duration_ms) == (12_000 - AROUND, 35, 2000 + 2 * AROUND)
    assert part.times[0] == 0 and (part.times + part.offset == whole.times[35:95]).all() and part.keys[0] == 0 and part.keys[-1] < part.duration_ms
    wanted = [f.image for f in whole.frames(7000, 19_000)]
    frames = list(part.frames())
    assert [f.index for f in frames] == list(range(60)) and [f.ms for f in frames] == part.times.tolist()
    assert all((f.image == image).all() for f, image in zip(frames, wanted, strict=True))
    assert [(f.index, f.ms, f.image[8].shape[1]) for f in part.frames(pick={3: {8}, 40: {8}})] == [(3, 600, 8), (40, 8000, 8)]
    assert [f.index for f in part.frames(1000, 1700, pick=range(4, 20))] == [5, 6, 7, 8]
    assert np.allclose(part.audio(16_000, 1), whole.audio(16_000, 1, 7000, 19_000)) and np.allclose(part.audio(16_000, 1, 500, 900), whole.audio(16_000, 1, 7500, 7900))
    part.threads = 3
    next(part.frames())
    assert whole.threads == 3 and part.width == 64 and part.fps == pytest.approx(5)


def test_at_the_ends_of_the_video_a_part_has_what_there_is(video):
    first, last = Part(Media(video), 0, 2000), Part(Media(video), 28_000, 99_000)
    assert (first.first, first.offset, first.duration_ms) == (0, 0, 7000) and not first.to_the_end
    assert last.part == (28_000, 30_000) and last.to_the_end and last.times[-1] + last.offset == 29_800 and last.duration_ms == 7000


@pytest.mark.parametrize("pictures", [0, 1])
def test_a_talk_without_a_picture_or_with_one_that_stands_has_parts_too(tmp_path, pictures):
    path = tmp_path / "talk.mka"
    with av.open(str(path), "w", format="matroska") as box:
        sound, picture = box.add_stream("pcm_s16le", RATE, layout="mono"), box.add_stream("ffv1", 5, width=64, height=64, pix_fmt="yuv420p") if pictures else None
        if picture:
            box.mux([*picture.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), 90, np.uint8), "rgb24")), *picture.encode(None)])
        tone = np.where(np.arange(30 * RATE) % 20 < 10, 1, -1) * (np.arange(30 * RATE) // RATE + 1) * 500
        block = av.AudioFrame.from_ndarray(tone.astype(np.int16)[None], "s16", "mono")
        block.sample_rate, block.pts, block.time_base = RATE, 0, Fraction(1, RATE)
        box.mux([*sound.encode(block), *sound.encode(None)])
    whole = Media(path)
    part = Part(whole, 12_000, 14_000)
    assert (part.offset, part.duration_ms, part.times.tolist(), part.to_the_end) == (7000, 12_000, [0], False)
    assert np.allclose(part.audio(16_000, 1), whole.audio(16_000, 1, 7000, 19_000))
    assert [(f.index, f.ms) for f in part.frames()] == [(0, 0)] * pictures if pictures else not part.has_picture


@pytest.mark.parametrize(("start", "end", "says"), [(31_000, 32_000, "only 0:30 long"), (3000, 3000, "start and an end")])
def test_a_part_that_is_not_there_is_refused(video, start, end, says):
    with pytest.raises(SystemExit, match=says):
        Part(Media(video), start, end)


def found() -> list[Event]:
    """What analysers might find from 5 s before to 5 s after a part of 2 s, on their own clock."""
    return [
        Event("picture", "shot", 0, 4000, data={"n": 1}),
        Event("picture", "shot", 4000, 6000, data={"n": 2, "passing": {"most": 2, "largest": 5500, "where": "left"}}),
        Event("picture", "shot", 6000, 12_000, data={"n": 3}),
        Event("picture", "cut", 4000, 4000, data={"frame": 20}),
        Event("picture", "cut", 6000, 6000, data={"frame": 30, "light": [5900, 6100], "colour": "white"}),
        Event("picture", "change", 6500, 6600, data={"light": 1.5}),
        Event("text", "text", 3000, 5400, data={"text": "intro", "enter": "fade", "enter_ms": 300, "exit": "pop", "words": [{"text": "intro", "start": 3000, "end": 5400}]}),
        Event("text", "text", 200, 900, data={"text": "gone"}),
        Event("picture", "camera", 3000, 5500, data={"move": "pan_right", "amount": 900.0, "ease": "in", "peak": 5200}),
        Event("voice", "speech", 4200, 5600, data={"text": "We begin here", "speaker": "V1"}),
        *(Event("voice", "word", a, a + 300, data={"text": word, "speaker": "V1"}) for a, word in ((1000, "No."), (4200, "We"), (4600, "begin"), (5300, "here"))),
        Event("music", "music", 300, 12_000, data={"tempo": 120, "jumps": [6200], "swaps": [[5200, 6400]]}),
        Event("music", "section", 300, 6000, data={"label": "intro"}),
        Event("sound", "effect", 6900, 7300, data={"shape": "whoosh", "onset": 6900, "peak": 7100}),
        Event("sound", "loudness", 0, 12_000, data={"lufs": -20, "peak": -3.0, "loudest": [100, 500]}),
        Event("picture", "name", 2000, 2000, data={"name": "Ana Lindqvist", "sure": True, "speaker": "V1", "signs": [{"sign": "says", "at": 2000}]}),
        Event("picture", "ending", 11_000, 12_000, data={"still_for": 1000}),
    ]


def test_what_was_found_is_told_in_the_times_of_the_whole_and_ends_at_the_edges(video, tmp_path):
    job = Job(video, tmp_path, part=(12_000, 14_000))
    job.events = found()
    job.media.keep(job)
    loud = job.of("loudness")[0]
    assert [e.data["text"] for e in job.of("text", "word")] == ["intro", "We", "begin", "here"]  # the sentence is whole, what was said before it is not there
    assert [e.data["n"] for e in job.of("shot")] == [1, 2] and len(job.of("cut")) == 1 and not job.of("ending")
    assert loud.data["lufs"] > -20 and 5000 <= loud.data["loudest"][0] <= 6600  # measured again, without what lies around the part
    peak = loud.data["peak"]
    job.media.settle(job.events)
    times = {e.kind: (e.start, e.end) for e in job.events if e.kind != "word"}
    assert times["text"] == (12_000, 12_400) and times["music"] == (12_000, 14_000) and times["speech"] == (11_200, 12_600) and times["effect"] == (13_900, 14_000)
    data = {e.kind: e.data for e in job.events}
    assert data["camera"] == {"move": "pan_right", "from_before": True}  # 900 pixels are those of the whole move
    assert data["text"] == {"text": "intro", "exit": "pop", "words": [{"text": "intro", "start": 10_000, "end": 12_400}], "from_before": True}
    assert data["cut"] == {"frame": 65, "light": [12_900, 13_100], "colour": "white"} and data["change"] == {"light": 1.5} and data["section"] == {"from_before": True}
    assert data["music"] == {"tempo": 120, "jumps": [13_200], "swaps": [[12_200, 13_400]], "from_before": True, "goes_on": True}
    assert (data["effect"]["onset"], data["effect"]["peak"], data["loudness"]["peak"]) == (13_900, 14_100, peak)
    assert [e.start for e in job.of("word")] == [11_200, 11_600, 12_300] and job.of("shot")[0].data["passing"] == {"most": 2, "largest": 12_500, "where": "left"}
    assert times["name"] == (9000, 9000) and data["name"]["signs"] == [{"sign": "says", "at": 9000}]
    assert job.media.times[0] == 7000 and next(job.media.frames(pick={25})).ms == 12_000


LENGTHS = {"after", "earlier", "every", "gap", "sound_after", "still_for", "then"}


def test_every_time_an_event_names_is_moved():
    """A new one stands on the page about the timeline in ms. It belongs into `part.TIMES`, or here when it is a length."""
    page = (Path(__file__).parents[1] / "skills/watch-video/references/timeline.md").read_text("utf-8").split("| track |")[1].split("A link joins")[0]
    named = {name for name, about in re.findall(r"`(\w+)`([^`|]*)", page) if re.search(r"\bms\b", about)}
    assert named - LENGTHS <= TIMES | {"light", "path", "stays"}, "on which clock is it?"


def test_of_a_row_of_strokes_only_those_in_the_part_are_told(video, tmp_path):
    row = lambda *at: Event("sound", "effect", at[0], at[-1] + 60, data={"shape": "hit", "onset": at[0], "peak": at[0] + 20, "strokes": list(at), "count": len(at), "every": 500})
    job = Job(video, tmp_path, part=(12_000, 14_000))
    job.events = [row(*range(3000, 9500, 500)), row(*range(1000, 4500, 500)), row(*range(3000, 5500, 500))]  # the part is from 5000 to 7000 on this clock
    job.events.append(Event("picture", "move", 3000, 9000, data={"times": 12, "every": 500, "colour": "#ff0000"}))
    job.media.keep(job)
    job.media.settle(job.events)
    one, last, to_and_fro = job.events
    assert "strokes" not in last.data and (last.start, last.data["onset"]) == (12_000, 12_000)
    assert to_and_fro.data == {"colour": "#ff0000", "from_before": True, "goes_on": True}
    assert one.data["strokes"] == [12_000, 12_500, 13_000, 13_500] and one.data["count"] == 4
    assert (one.start, one.end, one.data["onset"], one.data["peak"]) == (12_000, 13_560, 12_000, 12_020)


def test_numbers_that_are_no_times_stay():
    data = {"counts": {"from": "1", "to": "9", "stays": [[3, 100, 200]]}, "box": [1, 2, 3, 4], "signs": [{"sign": "plate", "at": 50}], "seen": [1, 2], "path": [[5, 30, 40]], "labels": [["Bell", 0.5]], "tempo": 90}
    assert later(data, 1000) == data | {"counts": {"from": "1", "to": "9", "stays": [[3, 1100, 1200]]}, "signs": [{"sign": "plate", "at": 1050}], "seen": [1001, 1002], "path": [[1005, 30, 40]]}


@pytest.fixture(scope="module")
def part(video):
    """The pack of 12 to 14 s, made by the command, with `found` for what analysers find."""
    patch = pytest.MonkeyPatch()
    real = cli.import_module
    stages = {".shots": lambda job: job.events.extend(found()), ".speech": lambda job: job.absent.append("breaths")}
    patch.setattr(cli, "import_module", lambda name, package: SimpleNamespace(run=stages[name], ahead=lambda job: None) if name in stages else real(name, package))
    patch.setattr(cli, "NEXT", {})
    patch.setattr(cli, "AHEAD", {"text": "nothing"})
    cli.make(video, None, False, part=(12_000, 14_000))
    patch.undo()
    return Pack(folder_for(video, part=(12_000, 14_000)))


def test_the_pack_of_a_part_says_first_what_it_holds(part, video):
    assert part.folder.name == "long talk.mkv.part-12-14.pavfmt"
    text = (part.folder / "brief.md").read_text("utf-8")
    assert text.startswith("# long talk.mkv · pavfmt brief · only 0:12-0:14\n\nONLY A PART was measured: 12.00-14.00 (0:12 to 0:14) of 30.00 s (0:30).")
    assert "2 shots (1 hard cut" in text and "1 spoken word " in text  # of the sentence that runs over the edge, those in the part
    assert "S01 from before 12.00 to 13.00" in text and "S02 13.00 to after 14.00 · cut" in text and "“11.20 We 11.60 begin 12.30 here” to 12.60" in text
    assert "Ana Lindqvist is V1 (introduction 9.00)" in text and "music, 120 BPM" in text and "from before 12.00 to after 14.00" in text and "Measured loudness" in text
    pages = [p for p in part.timeline["pictures"] if p["kind"] == "sheets"]
    assert pages[0]["start"] == 12_000 and all(12_000 <= t < 14_000 for p in pages for t in p["times"]) and pages[-1]["end"] == 14_000


def test_its_commands_speak_the_times_of_the_whole_video(part, video, capsys):
    assert "cut" in notes.at(part, "0:13") and "not measured: this pack holds only 12.00-14.00 (0:12 to 0:14)" in notes.at(part, "0:20")
    assert "in S01: “We begin here”" in notes.at(part, "begin") and "Only 12.00-14.00 of the video was measured" in notes.at(part, "farewell")
    cli.main(["look", str(video), "0:13", "0:20"])  # the video names its only part, and pictures are there for all of it
    said = capsys.readouterr().out
    assert "frame 65 at 13.00" in said and "frame 100 at 20.00" in said
    cli.main(["listen", str(video), "0:12-0:13"])
    assert "sound_12.00-13.00.webp" in capsys.readouterr().out and (part.folder / "look/sound_12.00-13.00.webp").is_file()
    assert "only 0:12-0:14" in Check(part).run()
    last = brief.all_items(part.timeline)[-1]
    assert (last["start"], last["end"]) == (12_000, 14_000)
    edit = Edit(part)
    assert [(name, a // edit.fill, b // edit.fill) for name, a, b, into in edit.clips if into == a] == [("not measured", 0, 60), ("S01", 60, 65), ("S02", 65, 70), ("not measured", 70, 150)]
    assert "export" in export(str(part.folder)) and "00:00:11,200 --> " in next((part.folder / "export").glob("*talk.srt")).read_text("utf-8")
    for command in (["style", str(part.folder), str(part.folder)], ["compare", str(part.folder), str(part.folder)], ["tidy", str(part.folder)], ["chapters", str(part.folder)], ["reframe", str(part.folder)]):
        with pytest.raises(SystemExit, match="only 0:12 to 0:14 of its video"):
            cli.main(command)


def test_a_part_of_a_video_that_is_measured_already_is_told_at_once(part, video, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "measure", lambda *_: pytest.fail("measured again"))
    events = [e | {"data": dict(e["data"])} for e in part.timeline["events"] if e["kind"] in ("shot", "cut")]
    events[0]["start"] = 0
    source = {k: v for k, v in part.timeline["source"].items() if k != "part"} | {"path": str(video)}
    Pack(folder_for(video, tmp_path), part.timeline | {"source": source, "events": events}).save()
    text = cli.make(video, tmp_path, False, part=(12_500, 99_000))
    assert "· only 0:12.5-0:30" in text and "ONLY A PART is told here: 12.50-30.00" in text and "2 shots" in text
    assert cli.make(video, None, False, part=(12_000, 14_000)).startswith("# long talk.mkv · pavfmt brief · only 0:12-0:14")
