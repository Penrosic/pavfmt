import json
import wave

import numpy as np
import pytest
from PIL import Image
from test_pack import event, pack, timeline, video  # noqa: F401  (fixtures)

from pavfmt import brief, doubts
from pavfmt.cli import GUIDE, main
from pavfmt.media import Media
from pavfmt.pack import Pack


@pytest.fixture
def open_(pack, tmp_path):  # noqa: F811
    """A pack with one doubt of each sort: a true cut told as a gap, one that is none, a slide told as a move of the camera, a text, a sound."""
    shots = [event("shot", 0, 1600, id="S01", n=1, setup=1), event("shot", 1600, 3000, id="S02", n=2, setup=2)]
    gap = event("gap", 920, 1080, what=brief.MAYBE)
    cut = event("cut", 1600, frame=40) | {"conf": 0.5}
    camera = event("camera", 1400, 2000, move="tilt_up", amount=60) | {"conf": 0.5}
    text = event("text", 2100, 2900, "text", text="KETTLE", box=[40, 230, 100, 40]) | {"conf": 0.5}
    sound = event("effect", 1000, 1200, "sound", shape="click") | {"conf": 0.5}
    sure = event("cut", 2500, id="cut2")
    source = pack.timeline["source"] | {"path": str(pack.media.path), "measured": list(brief.STAGES)}
    made = timeline([*shots, gap, cut, camera, text, sound, sure]) | {"source": source}
    Pack(tmp_path, made).save()
    return Pack(tmp_path)


def test_the_brief_offers_all_doubts_on_one_picture_with_its_price(open_):
    line = next(line for line in open_.render().splitlines() if "pavfmt answer" in line)
    assert line.startswith("- 5 doubts to settle with yes or no on one picture (2 may be cuts, 1 camera move, 1 text, 1 sound), about ")
    told = doubts.ask(open_)
    cost = int(told.split(" tokens")[0].split("· ")[-1].replace(",", ""))
    assert cost == int(line.split("about ")[1].split()[0].replace(",", ""))
    with Image.open(told.split(" · ")[0]) as page:
        assert page.width % 28 == page.height % 28 == 0


def test_the_doubts_of_a_recording_without_a_picture_are_shown_as_sound(tmp_path):
    with wave.open(str(tmp_path / "talk.wav"), "wb") as file:
        file.setparams((1, 2, 48000, 0, "NONE", ""))
        file.writeframes(np.random.default_rng(1).integers(-900, 900, 3 * 48000, np.int16).tobytes())
    made = timeline([event("effect", 1000, 1200, "sound", shape="click") | {"conf": 0.5}])
    made["source"] |= {"picture": False, "width": 0, "height": 0, "measured": ["speech", "music", "sound"]}
    assert "- 1 doubt to settle with yes or no on one picture (1 sound)" in brief.render(made, [])
    talk = Pack(tmp_path, made)
    talk.media = Media(tmp_path / "talk.wav")
    told = doubts.ask(talk)
    assert "1 click, 1.00" in told
    with Image.open(told.split(" · ")[0]) as page:
        assert np.asarray(page).std() > 10


def test_each_doubt_has_a_number_that_stays_and_a_question(open_):
    told = doubts.ask(open_)
    assert "none: 1 1.00 · 2 1.60" in told and "3 tilts up, 1.40-2.00" in told and "4 “KETTLE”" in told and "music: 5 click, 1.00" in told
    doubts.answer(open_, ["3 no, 1 yes"], "opus")
    assert list(doubts.left(Pack(open_.folder).timeline)) == [2, 4, 5]


def test_a_yes_to_a_move_makes_its_way_sure_but_not_how_far(open_):
    doubts.answer(open_, ["3 yes"], "haiku")
    text = (open_.folder / "brief.md").read_text("utf-8")
    assert "camera tilts up" in text and "goes up?" not in text and "60 px" not in text


def test_a_change_in_one_corner_is_shown_larger(open_):
    still = np.random.default_rng(1).integers(0, 90, (90, 160, 3), np.uint8)
    other = still.copy()
    other[10:40, 20:70] = 250
    assert [c.shape[:2] for c in doubts.closer([still, still, other, other])] == [(45, 80)] * 4
    assert doubts.closer([still, still, 255 - still, 255 - still])[0].shape == still.shape


def test_a_yes_to_a_cut_splits_the_shot_its_texts_and_the_counts(open_):
    assert "2 shots (2 hard cuts, 1 of them unsure, 1 more may be cuts" in open_.render()
    doubts.answer(open_, ["1 yes"], "a small one")
    text = (open_.folder / "brief.md").read_text("utf-8")
    assert "3 shots (3 hard cuts, 1 of them unsure, 0 other joins)" in text
    assert "S01 0.00-1.00" in text and "S01b 1.00-1.60 · cut" in text and "not known" not in text


def test_a_no_to_a_cut_joins_its_shots_and_leaves_their_names(open_):
    doubts.answer(open_, ["2 no"], "claude-opus-5-6")
    text = (open_.folder / "brief.md").read_text("utf-8")
    assert "S01 0.00-3.00 · S02 on the sheets is part of it" in text and "1 shot (" in text


def test_a_no_and_a_yes_to_a_sound_count_only_from_a_reader_that_misses_little(open_):
    told = doubts.answer(open_, ["1 5 yes, rest no"], "haiku")
    assert told.startswith("1 settled: 1 yes.") and "5, 2, 3 and 4 keep their `?`" in told
    assert "goes up?" in (open_.folder / "brief.md").read_text("utf-8")
    assert doubts.answer(open_, ["5 yes, rest no"], "opus").startswith("4 settled: 5 yes, 2 no, 3 no and 4 no.")
    found = Pack(open_.folder).timeline
    assert not any(e["kind"] in ("camera", "text") for e in found["events"]) and [a["by"] for a in found["answers"]] == ["haiku", *["opus"] * 4]


def test_a_sound_is_drawn_with_its_marks_and_the_words_that_are_said(open_):
    from pavfmt.sheets import CUT, Track

    hum = np.sin(np.arange(2 * 48000) * 2 * np.pi * 440 / 48000).astype(np.float32)
    said = [event("word", 1100, 1400, "voice", text="kettle")]
    image = np.asarray(doubts.heard(Track(timeline(said), hum, 48000, 0), event("effect", 1000, 1200), 600, 112))
    marks = np.flatnonzero((image[2] == CUT).all(1)) * 1200 / 600 + 500
    assert abs(marks.min() - 1000) < 8 and abs(marks.max() - 1200) < 8
    assert image[90:, 300:400].max() > 200 and image[90:, :280].max() == 0


@pytest.mark.parametrize(
    ("said", "means"),
    [
        ("3 7 yes, rest no", {3: "yes", 7: "yes", 1: "no", 2: "no", 9: "no"}),
        ("yes: 3, 7; no: 1-2", {3: "yes", 7: "yes", 1: "no", 2: "no"}),
        ("1 yes 2 no and 3 yes", {1: "yes", 2: "no", 3: "yes"}),
        ("all no", {1: "no", 2: "no", 3: "no", 7: "no", 9: "no"}),
        ("1-9 no, 7 yes", {1: "no", 2: "no", 3: "no", 7: "yes", 9: "no"}),
    ],
)
def test_answers_are_read_however_they_are_written(said, means):
    assert doubts.parsed(said, dict.fromkeys((1, 2, 3, 7, 9), {})) == means


@pytest.mark.parametrize("said", ["3 7", "maybe 3", "rest", ""])
def test_what_is_no_answer_changes_nothing(open_, said):
    with pytest.raises(SystemExit):
        doubts.answer(open_, [said], "opus")
    assert len(doubts.left(Pack(open_.folder).timeline)) == 5


def test_the_command(open_, capsys):
    main(["answer", str(open_.folder)])
    assert "Open it" in capsys.readouterr().out
    main(["answer", str(open_.folder), "1", "yes,", "rest", "no", "--by", "opus"])
    assert capsys.readouterr().out.startswith("5 settled")
    main(["answer", str(open_.folder)])
    assert "Nothing is in doubt" in capsys.readouterr().out
    assert json.loads((open_.folder / "timeline.json").read_text("utf-8"))["sync"]["unpaired_sounds"] == []


def test_a_shot_that_was_split_off_can_be_written_about(open_):
    from pavfmt import notes

    doubts.answer(open_, ["1 yes"], "opus")
    assert notes.note(Pack(open_.folder), ["S01b the bar is white", "S01-S01b all grey"]).startswith("2 saved: S01b, S01-S01b")
    assert "saw: the bar is white" in (open_.folder / "brief.md").read_text("utf-8")


def test_answers_hold_when_the_video_is_measured_again(open_):
    fresh = json.loads((open_.folder / "timeline.json").read_text("utf-8"))
    doubts.answer(open_, ["1 yes, rest no"], "opus")
    answers = Pack(open_.folder).timeline["answers"]
    doubts.again(fresh, answers)
    assert not doubts.left(fresh) and [e["id"] for e in fresh["events"] if e["kind"] == "shot"] == ["S01", "S01b"]
    assert sorted((a["said"], a["by"]) for a in fresh["answers"]) == [("no", "opus")] * 4 + [("yes", "opus")]


def test_a_text_that_was_misread_is_put_right(open_):
    with pytest.raises(SystemExit, match="1 is no text"):
        doubts.answer(open_, ["1=KETTLE"], "opus")
    told = doubts.answer(open_, ["4=The  blue KETTLE", "1 yes, rest no"], "opus")
    assert told.startswith("5 settled: 4 yes, 1 yes, 2 no, 3 no and 5 no")
    text = next(e for e in Pack(open_.folder).timeline["events"] if e["kind"] == "text")
    assert (text["data"]["text"], text["data"]["misread"], text["conf"]) == ("The blue KETTLE", "KETTLE", 1.0)
    assert "“The blue KETTLE”" in (open_.folder / "brief.md").read_text("utf-8")


@pytest.mark.parametrize(("said", "reads"), [
    (["1 yes, 4=KETTLES", "2 no"], "KETTLES"), (["1 yes, 2 no, 4=KETTLES"], "KETTLES"), (["4=KETTLES, 1 yes, 2 no"], "KETTLES"), (["4=tea, milk; 2 sugars, 1 yes", "2 no"], "tea, milk; 2 sugars"),
])  # fmt: skip
def test_yes_no_and_what_a_text_reads_may_stand_in_one_answer(open_, said, reads):
    told = doubts.answer(open_, said, "opus")
    assert told.startswith("3 settled: ") and "1 yes" in told and "2 no" in told
    assert next(e for e in Pack(open_.folder).timeline["events"] if e["kind"] == "text")["data"]["text"] == reads


def test_an_answer_that_cannot_be_read_settles_nothing(open_):
    with pytest.raises(SystemExit, match="What does 'four=KETTLES' mean"):
        doubts.answer(open_, ["1 yes", "four=KETTLES"], "opus")
    assert len(doubts.left(Pack(open_.folder).timeline)) == 5


@pytest.mark.parametrize("name", ["YOUR_MODEL", "your model", "MODEL"])
def test_the_word_from_the_guide_is_no_name(open_, name):
    with pytest.raises(SystemExit, match="the name of your model"):
        doubts.answer(open_, ["1 yes, rest no"], name)
    assert len(doubts.left(Pack(open_.folder).timeline)) == 5
    assert "opus" not in (GUIDE / "note.md").read_text("utf-8") and "--by YOUR_MODEL" in doubts.ask(open_)


@pytest.mark.parametrize(("name", "large"), [("GPT 5.5", True), ("gpt-5.5", True), ("gpt_6", True), ("GPT 5.5 mini", False), ("gpt-5.5-nano", False), ("haiku", False), ("", False)])
def test_a_large_model_is_known_however_its_name_is_written(open_, name, large):
    told = doubts.answer(open_, ["3 no"], name)
    assert told.startswith("1 settled: 3 no." if large else "Nothing was settled.")
