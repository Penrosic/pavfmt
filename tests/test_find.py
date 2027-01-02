import io
import re

import pytest
from test_pack import SHOTS, event, timeline

from pavfmt import earned, find, notes
from pavfmt.brief import render
from pavfmt.cli import main
from pavfmt.pack import Pack


def talk(line: str, start: float = 0, speaker: str = "V1", step: float = 300) -> list[dict]:
    words = [event("word", start + step * k, start + step * k + 250, "voice", id=f"w{start}{k}", text=w, speaker=speaker) for k, w in enumerate(line.split())]
    return [*words, event("speech", start, words[-1]["end"], "voice", id=f"s{start}", text=line, speaker=speaker, language="en")]


def packed(folder, name, events, length=60_000, findings=()):
    looks = {"size": "medium", "faces": 1, "colours": ["#204080", "#f0f0f0"], "movement": "some", "camera": "still"}  # as every measured shot has them
    made = timeline([event("shot", 0, length / 2, id="S01", n=1, **looks), event("shot", length / 2, length, id="S02", n=2, **looks), *events], length)
    made["source"] |= {"file": name, "path": f"../{name}"}
    pack = Pack(folder / f"{name}.pavfmt", made)
    pack.save()
    if findings:
        pack.add([{"target": t, "start": a, "end": b, "from": "", "text": text} for t, a, b, text in findings])
    return pack


@pytest.fixture
def shelf(tmp_path):
    """Three videos in two folders."""
    bakery = [*talk("The baker repaired 17 blue kettles above the bakery.", 12_000), *talk("Nobody paid for the kettle though.", 40_000, "V2")]
    bakery += [event("name", 12_000, track="picture", name="ILSE BRANDT", sure=True, person=1, speaker="V1", signs=[{"sign": "plate", "at": 12_000}])]
    bell = event("effect", 5000, 5600, "sound", shape="tone", level=9.0, labels=[["Church bell", 0.61]], names=[["Church bell", 0.61], ["Ding", 0.05]])
    song = [event("music", a, a + 9000, "music", id=f"m{a}", tempo=96.1, same=1) for a in (0, 30_000)]
    packed(tmp_path, "bakery.mp4", bakery)
    packed(tmp_path / "old", "harbour.mp4", [bell, *song, event("text", 20_000, 23_000, "text", text="FERRY LEAVES AT NOON", role="title", colour="#f0d020")], findings=[("S01", 0, 30_000, "A man in a yellow raincoat waves from a red boat")])
    packed(tmp_path / "old", "fever.mp4", talk("लगते हैं इसमें तेज बुखार और सिर दर्द", 1000) + talk("十四岁进考棚考了七回", 20_000))
    return tmp_path


def first(*asked) -> str:
    return next(line for line in find.find([str(a) for a in asked]).splitlines() if line.startswith(("1. ", "- ")))


@pytest.mark.parametrize("words, where", [
    ("blue kettles", "bakery.mp4 13.20-13.75 said by V1 (Ilse Brandt) in S01"),  # as it was said
    ("bleu ketles", "bakery.mp4 13.20-13.75 said"),  # misspelt
    ("kettles repaired by the baker", "bakery.mp4 12.00-13.75 said"),  # other order, one word nobody said
    ("repairing", "bakery.mp4 12.60-12.85 said"),  # another form
    ("the bake rye", "bakery.mp4 14.1"),  # heard as other words
    ("bluekettle", "bakery.mp4 13.20-13.75"), ("blue ketlte", "bakery.mp4 13.20-13.75"),
    ("bukhar", "fever.mp4 2.20-2.45 said"), ("बुखार", "fever.mp4 2.20"), ("考棚", "fever.mp4 20."),
    ("ferry at noon", "harbour.mp4 20.00-23.00 shown"), ("yellow title", "harbour.mp4 20.00"),
    ("bell", "harbour.mp4 5.00-5.60 heard in S01: tone, perhaps Church bell~0.61"),
    ("man red boat", "harbour.mp4 0.00"), ("yellow raincoat", "harbour.mp4 0.00-30.00 a reader saw in S01"), ("Ilse", "bakery.mp4 12.00"),
    ("the song again", "harbour.mp4 30.00"), ("97 bpm", "harbour.mp4 0.00"), ("90-100 bpm", "harbour.mp4 0.00"),
])  # fmt: skip
def test_the_moment_meant_comes_first(shelf, words, where):
    assert where in first(shelf, words)


def test_every_hit_has_a_command_that_works_as_it_stands(shelf, capsys):
    text = find.find([str(shelf), "kettles"])
    assert "2 times in 1 of 3 videos" in text
    command = next(line.split("pavfmt ", 1)[1] for line in text.splitlines() if "pavfmt look " in line)
    assert command.startswith("look ") and "bakery.mp4.pavfmt" in command and command.endswith("13.62")
    monkey = command.replace('"', "").split(" ")
    main(["at", *monkey[1:]])
    assert "kettles" in capsys.readouterr().out


def test_words_are_found_in_another_order_than_they_were_said_in(tmp_path):
    packed(tmp_path, "news.mp4", talk("The leader of the party might struggle to form a government this spring", 3000))
    packed(tmp_path, "form.mp4", talk("Please fill in the form before you leave", 3000))
    told = find.find([str(tmp_path), "government struggle form"])
    assert told.splitlines()[0] == "“government struggle form”: 1 time in 1 of 2 videos" and "1. news.mp4 4.80-6.25 said" in told


def test_what_only_looks_alike_is_not_passed_off_as_found(shelf):
    assert "Nearest" not in find.find([str(shelf), "cell"])  # no bell
    pots = packed(shelf, "pots.mp4", talk("Six tiny kettles"))
    assert "without “wooden”" in first(pots.folder, "wooden kettles")
    assert "90-94 bpm” was not found" in find.find([str(shelf), "90-94 bpm"])


def test_filters_say_who_when_and_what_kind(shelf):
    pack = shelf / "bakery.mp4.pavfmt"
    assert "41.20" in first(pack, "kettle", "--by", "V2") and "13." in first(pack, "kettle", "--by", "ilse")
    assert "41.20" in first(pack, "kettle", "--from", "0:30") and "13." in first(pack, "kettle", "--to", "30")
    assert "5.00" in first(shelf, "--kind", "sound") and "title" in first(shelf, "--kind", "title")
    assert "“Nobody paid for the kettle though.”" in first(pack, "--by", "V2")  # without words: all of it
    with pytest.raises(SystemExit, match="Nobody here is called Otto. Who talks: V1 \\(Ilse Brandt\\), V2"):
        find.find([str(pack), "kettle", "--by", "Otto"])
    with pytest.raises(SystemExit, match="said, shown"):
        find.find([str(pack), "kettle", "--kind", "smell"])


def test_nothing_found_says_so_with_the_nearest_and_what_cannot_be_found_yet(shelf):
    text = find.find([str(shelf), "purple elephant"])
    assert "not found in 3 videos" in text and "1. " not in text and "2 of 3 videos have no notes" in text and 'note' in text.splitlines()[-1]
    near = find.find([str(shelf), "red kettles"])
    assert "not found" in near.splitlines()[0] and "without “red”" in near


def test_several_wordings_at_once_and_words_without_quotes(shelf):
    assert "13.20" in first(shelf, "blue", "kettles")
    both = find.find([str(shelf), "raincoat", "kettles"])
    assert "harbour" in both and "bakery" in both


def test_what_is_said_and_shown_at_once_is_one_hit(tmp_path):
    caption = event("text", 1000, 2500, "text", text="Turn the dial", role="caption")
    pack = packed(tmp_path, "a.mp4", [*talk("Turn the dial one step", 1000), caption])
    text = find.find([str(pack.folder), "dial"])
    assert text.count("dial one step") == 1 and "2. " not in text and "also shown" in text


def test_the_place_may_be_left_out_or_stand_last_and_a_wrong_one_is_named(shelf, monkeypatch):
    assert "13.20" in first("blue kettles", shelf)
    monkeypatch.chdir(shelf)
    assert "13.20" in first("blue kettles")
    with pytest.raises(SystemExit, match="No pack at nowhere.mp4"):
        find.find(["nowhere.mp4", "kettles"])
    (shelf / "new").mkdir()
    (shelf / "new" / "a.MP4").write_bytes(b"")
    with pytest.raises(SystemExit, match="Nothing in new is measured yet. It has 1 video: `pavfmt new`"):
        find.find(["new", "kettles"])


def test_a_pack_that_is_not_whole_is_named_and_the_others_are_searched(shelf, capsys):
    (shelf / "bad.mp4.pavfmt").mkdir()
    (shelf / "bad.mp4.pavfmt" / "timeline.json").write_text("{")
    assert "13.20" in first(shelf, "blue kettles") and "bad.mp4" in capsys.readouterr().err


def noted(pack: Pack, *lines: str) -> tuple[str, str]:
    """What `note` answers, and the brief after it."""
    return notes.note(pack, list(lines)), (pack.folder / "brief.md").read_text("utf-8")


def test_what_was_seen_is_written_down_in_one_command(shelf, capsys, monkeypatch):
    folder = shelf / "bakery.mp4.pavfmt"
    assert "Who and what is seen stands in the pictures, not in this text" in (folder / "brief.md").read_text("utf-8")
    main(["note", str(folder), "A baker shows her shop, filmed by hand", "S1 A woman in a green apron lifts a kettle", "shot 2: An empty street in the rain"])
    assert capsys.readouterr().out.startswith("3 saved: the video, S01, S02.")
    brief = (folder / "brief.md").read_text("utf-8")
    assert brief.splitlines()[2] == "What it is, as a reader saw it: A baker shows her shop, filmed by hand"
    assert "  saw: A woman in a green apron lifts a kettle\n" in brief and "2 of 2 shots" in brief and "Nobody has" not in brief
    assert brief.count("filmed by hand") == 1
    assert "0.00-30.00 a reader saw in S01" in first(shelf, "green aprons") and "the whole video" in first(shelf, "her shop")
    monkeypatch.setattr("sys.stdin", io.StringIO("S02 | It rains\n\n- S01: She lifts a red kettle\n"))
    main(["note", str(folder), "-"])
    assert "saw: She lifts a red kettle" in (folder / "brief.md").read_text("utf-8")


def test_several_videos_are_described_in_one_command(shelf, capsys):
    main(["note", str(shelf), "bakery.mp4 A baker at work", "- bakery.mp4: S01 She lifts a kettle", "old/fever.mp4 | S02 | A hospital bed", "harbor.mp4 A boat"])
    told = capsys.readouterr().out
    assert "bakery.mp4: 2 saved: the video, S01." in told and "fever.mp4: 1 saved: S02." in told and "not saved: harbor.mp4 A boat" in told
    assert "S02: A hospital bed" in first(shelf, "hospital")
    main(["note", str(shelf)])
    assert "All videos here have notes." in capsys.readouterr().out


@pytest.mark.parametrize("line, target, text", [
    ("S01-S02 The same shop", "S01-S02", "The same shop"), ("S1-2: The same shop", "S01-S02", "The same shop"), ("**S02** It rains", "S02", "It rains"),
    ("3.5-4.25 She laughs", "3.50-4.25", "She laughs"), ("12 | She laughs", "12.00", "She laughs"), ("0:10–0:14: She laughs", "10.00-14.00", "She laughs"), ("0:12 She laughs", "12.00", "She laughs"), ("3 people argue in a shop", "video", "3 people argue in a shop"),
    ("Summary: 3 people argue", "video", "3 people argue"), ("S02 | She reads “A | B”", "S02", "She reads “A | B”"), ("W1 | | A shop, then rain", "W1", "A shop, then rain"),
])  # fmt: skip
def test_a_line_may_be_written_in_any_usual_way(tmp_path, line, target, text):
    pack = packed(tmp_path, "a.mp4", [])
    answer, brief = noted(pack, line)
    assert answer.startswith("1 saved") and [(f["target"], f["text"]) for f in pack.findings] == [(target, text)] and text in brief


def test_a_line_that_cannot_be_right_is_named_and_the_others_are_saved(tmp_path):
    pack = packed(tmp_path, "a.mp4", [])
    answer, _ = noted(pack, "S07 A red boat", "S01 A shop", "99-120 Nothing", "7-6 Nothing", "S02")
    assert answer.startswith("1 saved: S01.") and "S07 is no shot of this video: it has S01 to S02" in answer and "the video ends at 60.00" in answer and "7-6 ends before it starts" in answer and "says nothing" in answer


def test_a_stretch_of_shots_is_told_at_its_first_and_counts_for_all(tmp_path):
    shots = [event("shot", 1000 * k, 1000 * k + 1000, id=f"S{k + 1:02d}", n=k + 1) for k in range(4)]
    pack = Pack(tmp_path / "a.mp4.pavfmt", timeline(shots, 4000))
    pack.save()
    _, text = noted(pack, "S02-S03 Two hands knead dough")
    assert "  saw S02-S03: Two hands knead dough" in text.split("S02 1.00")[1].split("S03 2.00")[0] and "2 of 4 shots" in text


def test_a_part_of_a_long_video_has_its_own_line(tmp_path):
    shots = [event("shot", 1000 * k, 1000 * k + 1000, id=f"S{k + 1:02d}", n=k + 1) for k in range(4)]
    pack = Pack(tmp_path / "a.mp4.pavfmt", timeline(shots, 4000, parts=[[0, 2000], [2000, 4000]]))
    pack.save()
    _, text = noted(pack, "A lesson on bread", "P2 The dough rests", "S03 A bowl under a towel")
    part = (pack.folder / "parts/02.md").read_text("utf-8")
    assert "  saw: The dough rests" in text and "What it is, as a reader saw it: A lesson on bread" in text
    assert "What this part is, as a reader saw it: The dough rests" in part and "saw: A bowl under a towel" in part


def test_a_number_is_looked_for_where_people_say_and_show_it_and_not_in_what_was_measured(tmp_path):
    grows = event("move", 1000, 2700, id="m1", box_from=[10, 10, 50, 50], box_to=[90, 10, 67, 67], scale=1.34, ease="out", curve=["cubic"])
    song = event("music", 0, 30_000, "music", id="mu", tempo=112.1)
    pack = packed(tmp_path, "a.mp4", [grows, song, *talk("It costs 17 euros", 5000), *talk("2025 was good", 9000)]).folder
    assert "5." in first(pack, "17") and "1 time" in find.find([str(pack), "17"]).splitlines()[0]
    for nowhere in ("134", "112", "1.7", "2024"):
        assert "was not found" in find.find([str(pack), nowhere]), nowhere
    assert "0.00" in first(pack, "112 bpm") and "0.00" in first(pack, "tempo 113")


def test_a_word_asked_for_twice_has_to_be_there_twice(tmp_path):
    goals = [event("text", 1000 * k, 1000 * k + 900, "text", id=f"t{k}", text=text, role="label") for k, text in enumerate(["ORV 1-0 KES", "ORV 1-1 KES"], 1)]
    pack = packed(tmp_path, "a.mp4", [*goals, *talk("No I said no no and left", 9000)]).folder
    assert "2.00-2.90" in first(pack, "1-1") and "1 time in" in find.find([str(pack), "1-1"]).splitlines()[0]
    assert "9.90" in first(pack, "no no") and "1 time in" in find.find([str(pack), "no no"]).splitlines()[0]


def test_a_question_finds_the_one_word_of_it_that_is_there(tmp_path):
    pack = packed(tmp_path, "a.mp4", [*talk("So I sold the boat and bought eleven beehives", 1000), *talk("and that is the end of what they do there", 20_000)]).folder
    asked = find.find([str(pack), "how many beehives did he repaint last summer"])
    assert "was not found" in asked and "3.40-3.65" in first(pack, "how many beehives did he repaint last summer") and "(only “beehives” of it)" in asked
    assert "beehives" in first(pack, "bee")  # only the beginning of a word, so nearest and not sure
    loose = find.find([str(pack), "where", "do", "they", "talk", "about", "the", "boat"]).splitlines()
    assert loose[0].startswith("“boat”: 1 time") and "boat" in loose[1]


def test_two_places_are_both_searched_and_a_range_the_wrong_way_round_is_refused(shelf, monkeypatch):
    both = find.find([str(shelf / "bakery.mp4.pavfmt"), str(shelf / "old" / "harbour.mp4.pavfmt"), "kettles", "raincoat"])
    assert "in 2 of 2 videos" in both.splitlines()[0]
    for wrong, why in ((["--from", "30", "--to", "20"], "--from comes after --to"), (["--max", "0"], "--max")):
        with pytest.raises(SystemExit, match=why):
            find.find([str(shelf), "kettles", *wrong])
    monkeypatch.chdir(shelf)
    assert "No place was given" in find.find(["bakry", "kettles"]) and "No place was given" not in find.find([str(shelf), "kettles"])


def test_other_words_for_the_same_thing(tmp_path):
    pack = packed(tmp_path, "a.mp4", [*talk("The soldiers drove a truck to the hospital", 1000), *talk("It costs 300 euros and the physician wore a fedora", 20_000)]).folder
    for asked, sentence in (("army", "soldiers"), ("vehicle", "soldiers"), ("price", "300 euros"), ("three hundred", "300 euros"), ("trescientos", "300 euros"), ("doctor", "300 euros"), ("hat", "300 euros")):
        line = first(pack, asked)
        assert line.startswith("1. ") and sentence in line and " for “" in line, (asked, line)  # found, and told which word it was
    for other in ("navy", "bicycle", "nurse", "glove", "400"):
        assert "was not found" in find.find([str(pack), other]), other


def test_a_word_for_a_kind_of_text_finds_first_where_it_stands(tmp_path):
    """Asked for "label" somebody wants the word, or labels at all, but never first what was only called so here."""
    texts = [event("text", 1000 * k, 1000 * k + 900, "text", id=f"t{k}", text=text, role=role, colour="#d02020") for k, (text, role) in enumerate([("Kettle 4", "label"), ("Opening", "title"), ("Print label", "ui"), ("Title deed", "scene")], 1)]
    pack = packed(tmp_path, "a.mp4", texts).folder
    for word, text in (("label", "Print label"), ("title", "Title deed")):
        told = find.find([str(pack), word]).splitlines()
        assert text in told[1] and told[0].endswith("1 time in a.mp4"), told[:4]
    assert "Kettle 4" in first(pack, "--kind", "label") and "Opening" in first(pack, "red title")  # with its colour, or asked for as a kind


def test_a_text_keeps_the_question_mark_it_has_in_the_brief(tmp_path, monkeypatch):
    """Whether its letters were hard to read, or texts of this sort are often wrong."""
    monkeypatch.setattr(earned, "CASES", {"text": {"": ((5, 20),), "clear": ((20, 20),)}})
    texts = [event("text", 1000 * k, 1000 * k + 900 * long, "text", id=f"t{k}", text=text, role="title", box=[40, 40, 90, 20]) | {"conf": conf} for k, text, conf, long in ((1, "Opening hours", 1.0, 2), (4, "pire", 0.9, 1), (6, "Kettlc repairs", 0.5, 2))]
    pack = packed(tmp_path, "a.mp4", texts)
    told = find.find([str(pack.folder), "--kind", "text"])
    assert "“Opening hours”, title" in told and "“pire”?, title" in told and "“Kettlc repairs”?, title" in told, told
    brief = render(pack.timeline, [])
    assert "“Opening hours”, top" in brief and "“pire”?, top" in brief, brief
    assert "“pire”?" in first(pack.folder, "pire") and "??" not in told


def test_effects_are_no_silence(tmp_path):
    bell, still = event("effect", 3600, 3900, "sound", id="e1", shape="tone", level=9.0), event("silence", 9000, 12_000, "sound", id="q1")
    both, quiet = packed(tmp_path, "a.mp4", [bell, still]).folder, packed(tmp_path, "b.mp4", [still]).folder
    for word in ("effect", "effects", "sfx"):
        assert "3.60" in find.find([str(both), "--kind", word]) and "9.00" not in find.find([str(both), "--kind", word])
        assert "9.00" not in find.find([str(quiet), "--kind", word])
    assert "9.00" in find.find([str(both), "--kind", "sound"]) and "9.00" in find.find([str(both), "silence"])


@pytest.mark.parametrize("command", [["check"], ["ask"], ["at"], ["report"], ["look"]])
def test_a_folder_given_for_a_video_is_named_as_what_it_is(tmp_path, monkeypatch, command):
    """"No pack at ." helps nobody who has ten videos there."""
    (tmp_path / "my clips").mkdir()
    monkeypatch.chdir(tmp_path / "my clips")
    with pytest.raises(SystemExit, match='my clips is a folder, and this takes one video: .*pavfmt find . "words"'):
        main([*command, ".", *(["what is said?"] if command == ["ask"] else ["1"] if command[0] in ("at", "look") else [])])
    with pytest.raises(SystemExit, match="There is no video in my clips."):
        find.find([".", "kettle"])


def test_what_was_not_measured_is_no_hit(tmp_path):
    """Nothing was heard there: the line says that something may have been missed."""
    gap = event("gap", 0, 9000, "sound", id="g1", what="sound effects under the music: short and soft ones are missed")
    zoom = event("camera", 2000, 4000, id="c1", move="zoom_in", amount=1.3)
    pack = packed(tmp_path, "a.mp4", [*talk("The kettle sings", 1500), gap, zoom]).folder
    for asked in (["the"], ["sound effects"], ["--kind", "sound"]):
        assert "are missed" not in find.find([str(pack), *asked]), asked
    the = find.find([str(pack), "the"])
    assert "1 time in a.mp4" in the and "said" in the and "view" not in the, the  # nor does a word count that only our own line has
    assert "zoom" in find.find([str(pack), "zoom in"])


def test_two_videos_of_one_name_are_told_apart(tmp_path, monkeypatch):
    for place, line in (("monday", "The kettle sings"), ("tuesday", "The kettle is cold")):
        packed(tmp_path / place, "IMG_1.mp4", talk(line, 1000))
    monkeypatch.chdir(tmp_path)
    told = find.find([".", "cold kettle"])
    assert "1. tuesday/IMG_1.mp4 " in told and "1. IMG_1.mp4" not in told, told
    assert "not saved" in notes.shared(tmp_path, ["IMG_1.mp4 a cold kettle"]) and "tuesday/img_1.mp4: 1 saved" in notes.shared(tmp_path, ["tuesday/IMG_1.mp4 a cold kettle"])


def test_a_file_that_cannot_be_read_is_not_offered_to_be_measured(shelf):
    (shelf / "torn.mp4").write_bytes(b"no film")
    told = find.find([str(shelf), "kettles"])
    assert "Not searched, because it cannot be read: " in told and "torn.mp4" in told and "makes all packs" not in told, told


def test_no_line_leads_behind_the_end_of_a_video(tmp_path):
    bell = event("effect", 3600, 3900, "sound", id="e1", shape="tone", level=9.0, labels=[["Church bell", 0.91]])
    pack = packed(tmp_path, "a.mp4", [*talk("The kettle sings", 1500), bell], length=4000).folder
    for asked in ("kettle", "bell"):
        told = find.find([str(pack), asked])
        ends = [float(b) for b in re.findall(r"\d-(\d+\.\d\d)", told)]
        assert ends and max(ends) <= 4.0, told


def test_one_thing_and_then_another_within_some_seconds(tmp_path):
    bell = lambda at: event("effect", at, at + 500, "sound", id=f"b{at}", shape="tone", level=9.0, labels=[["Church bell", 0.91]])
    pack = packed(tmp_path, "a.mp4", [*talk("Open the door please", 2000), bell(9000), *talk("Open the door again", 20_000), bell(50_000)]).folder
    told = find.find([str(pack), "door", "--then", "bell", "--within", "10"])
    assert told.splitlines()[0].startswith("“door”, then “bell” within 10 s: 1 time") and "2.60" in told and "then “bell” 6.4 s later, at 9.00" in told and "20." not in told.splitlines()[1]
    assert "2 times" in find.find([str(pack), "door", "--then", "bell", "--within", "0:40"]).splitlines()[0]
    assert "was not found" in find.find([str(pack), "bell", "--then", "door", "--within", "5"])


def test_how_much_was_searched_is_told_when_nothing_is_there(shelf):
    assert "was not found in 3 videos, 3:00 in all" in find.find([str(shelf), "elephant"])
