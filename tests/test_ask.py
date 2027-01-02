import pytest
from test_find import packed, talk
from test_pack import event

from pavfmt.ask import ask
from pavfmt.cli import main
from pavfmt.pack import Pack


@pytest.fixture
def shop(tmp_path) -> Pack:
    """A minute in a bakery: two voices, three texts, a bell, a cut in the middle."""
    texts = [("OPEN DAILY", 1000, 9000, "scene", "#c02020"), ("Blue kettles, 17 euros", 31_000, 36_000, "title", "#ffffff"), ("Thank you", 55_000, 60_000, "title", "#ffffff")]
    things = [event("text", a, b, "text", id=f"t{a}", text=text, role=role, colour=colour, box=[10, 10, 100, 20], height=20) for text, a, b, role, colour in texts]
    things += [*talk("The baker repaired 17 blue kettles above the shop.", 12_000), *talk("Nobody paid for the soldiers though.", 40_000, "V2")]
    things += [event("cut", 30_000, id="c1", frame=750), event("effect", 5000, 5600, "sound", id="e1", shape="tone", level=9.0, labels=[["Church bell", 0.91]])]
    made = packed(tmp_path, "bakery.mp4", things)
    made.timeline["absent"] = ["music", "No flash: every frame was compared with its neighbours."]
    return made


@pytest.mark.parametrize("question, there, not_there", [
    ("When does he say kettles?", ["12.00-", "blue kettles above", "(“kettles” at 13.50)"], ["OPEN DAILY", "Thank you"]),
    ("What is written on the sign?", ["“OPEN DAILY”"], ["soldiers"]),
    ("What does the last text say?", ["“Thank you”"], ["repaired"]),
    ("How many cuts are there?", ["1 hard cut", "30.00"], ["kettles"]),
    ("What happens between 30 and 37 seconds?", ["“Blue kettles, 17 euros”", "30.00"], ["Thank you", "repaired"]),
    ("what is said about the army?", ["soldiers"], ["OPEN DAILY"]),
    ("When does the bell ring?", ["5.00-5.60", "Church bell"], ["kettles"]),
    ("Which words are red?", ["“OPEN DAILY”"], []),
    ("Is there any music?", ["Looked for, not found: music"], ["bell"]),
    ("¿Cuándo dice “Nobody paid”?", ["40.00-", "Nobody paid"], ["repaired"]),
    ("seventeen euros", ["17 euros"], []),
    ("Which word is said when the sound of a hammer is heard?", ["13.50 kettles"], ["OPEN DAILY"]),
    ("What can be seen at 20 seconds?", ["To see it: pavfmt look", "20.00"], ["OPEN DAILY"]),
])  # fmt: skip
def test_only_the_lines_that_bear_on_the_question(shop, question, there, not_there):
    told = ask(shop, question)
    assert all(part in told for part in there) and not any(part in told for part in not_there), told
    assert len(told) < 900


def test_what_nobody_measured_is_said_and_where_to_look(shop):
    told = ask(shop, "Where is the red bicycle?")
    assert "Nowhere in what is said, shown, heard or noted: “bicycle”" in told and len(told) < 700
    shop.add([{"target": "S02", "start": 30_000, "end": 60_000, "from": "", "text": "A red bicycle leans on the wall"}])
    told = ask(shop, "Where is the red bicycle?")
    assert "A red bicycle leans on the wall" in told and "Nowhere" not in told


def test_what_may_be_missing_is_named_where_it_is_asked_about(shop):
    shop.timeline["events"].append(event("gap", 50_000, 52_000, "text", id="g1", what="12 lines too small to read"))
    assert "May be missing: 50.00-52.00 12 lines too small to read." in ask(shop, "What is written there?")
    shop.timeline["events"].append(event("gap", 0, 60_000, "voice", id="g2", what="sung words: 23 s of the song are without any"))
    assert "May be missing: sung words: 23 s" in ask(shop, "What is sung?") and "repaired" in ask(shop, "What are the lyrics?")
    assert "too small" not in ask(shop, "What is written at 33 s?") and "too small" not in ask(shop, "Who says kettles?")


@pytest.mark.parametrize("question", ["What is it about?", "what's this video about", "Summarise it", "give me a short summary of the video", "what happens in this video?", "Worum geht es?", "¿De qué trata?"])
def test_a_question_about_the_whole_is_answered_with_what_is_said_and_written(shop, question):
    told = ask(shop, question)
    assert "The baker repaired 17 blue kettles" in told and "Nobody paid for the soldiers" in told and "“Blue kettles, 17 euros”" in told and "OPEN DAILY" not in told, told
    assert told.splitlines()[-1].startswith("This is only what it says itself.") and told.endswith("bakery.mp4.pavfmt")
    shop.add([{"target": "video", "start": 0, "end": 60_000, "from": "", "text": "A baker shows her shop"}])
    assert "a reader saw: " in (told := ask(shop, question)) and told.index("A baker shows her shop") < told.index("repaired")


def test_a_question_about_a_part_is_not_taken_for_one_about_the_whole(shop):
    for question in ("What happens at 20 seconds?", "what happens at the end?", "what is said about the army?", "what happens when the bell rings?", "What is the sign about?"):
        assert "This is only what it says itself" not in ask(shop, question), question
    shop.timeline["events"] = [e for e in shop.timeline["events"] if e["kind"] in ("shot", "cut")]
    assert "S01" in ask(shop, "What is it about?")  # it says nothing itself: what there is to see


def test_a_line_keeps_the_doubt_it_has_in_the_brief(shop):
    for e in shop.timeline["events"]:
        if e["kind"] in ("cut", "speech") or e["id"] == "t31000":
            e["conf"] = 0.5
    assert "30.00 S02?" in ask(shop, "When are the cuts?")
    assert "blue kettles above the shop.”?" in ask(shop, "When does he say kettles?")
    assert "“Blue kettles, 17 euros”?" in ask(shop, "What is written at 33 s?")


def test_the_command_takes_several_questions_and_one_without_quotes(shop, capsys):
    main(["ask", str(shop.folder), "how many cuts are there?", "what does the sign say?"])
    told = capsys.readouterr().out
    assert told.index("how many cuts are there?") < told.index("30.00") < told.index("what does the sign say?") < told.index("OPEN DAILY")
    main(["ask", str(shop.folder), "blue", "kettles"])
    assert "repaired 17 blue kettles" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="Ask something"):
        main(["ask", str(shop.folder)])


def test_what_had_to_be_left_out_is_counted(tmp_path):
    rows = [event("text", 400 * k, 400 * k + 300, "text", id=f"t{k}", text=f"Row {k} of a long list of names and places", role="ui", box=[10, 10, 100, 20], height=20) for k in range(140)]
    told = ask(packed(tmp_path, "list.mp4", rows), "List every line that is written")
    left = [line for line in told.splitlines() if line.startswith("Not all is here")]
    assert len(left) == 1 and len(told) < 6000, told[-300:]
    shown = told.count("“Row")
    assert f"{140 - shown} more" in left[0] and "pavfmt at" in left[0]
