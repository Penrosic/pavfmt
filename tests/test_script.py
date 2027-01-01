import pytest

from pavfmt import brief, cli, script
from pavfmt.core import Event
from pavfmt.pack import SCHEMA, Pack


def spoken(*lines, conf=None, step=300):
    """Sentences as (voice, text), the words said one after the other. `conf` names the unsure ones."""
    events, at = [], 0
    for who, text in lines:
        words = [Event("voice", "word", at + i * step, at + (i + 1) * step - 50, (conf or {}).get(script.bare(t), 1.0), 20, data={"text": t, "speaker": who}) for i, t in enumerate(text.split())]
        events += [Event("voice", "speech", at, words[-1].end, data={"text": text, "speaker": who, "language": "en"}), *words]
        at = words[-1].end + 500
    return events


def told(events):
    return [e.data["text"] for e in events if e.kind == "speech"], {e.data["heard"]: e.data["text"] for e in events if "heard" in e.data}


SAID = [("V1", "Welcome to the show. Today we ask kettle bee about the new lumen fox."), ("V2", "It ships on Tuesday and it costs nine euros, so yeah, have a look.")]
SCRIPT = """# Intro
Welcome to the show! Today we ask Kettleby about the new LumenVox.

[show the box]
It ships on Monday, and it costs nine euros. It comes in three colours and runs for a week.
"""


def test_a_script_gives_the_spelling_and_says_what_was_not_said():
    events = spoken(*SAID, conf={"kettle": 0.6, "bee": 0.5, "lumen": 0.7})
    before = [e.start for e in events if e.kind == "word"]
    events, lines = script.put_right(events, SCRIPT, "talk.txt")
    assert told(events) == (["Welcome to the show! Today we ask Kettleby about the new LumenVox.", "It ships on Tuesday and it costs nine euros. so yeah, have a look."], {"kettle bee": "Kettleby", "lumen fox.": "LumenVox."})
    assert {e.start for e in events if e.kind == "word"} < set(before)
    assert lines == [
        "talk.txt was read as a script. 66% of it is said, and its spelling is used now.",
        "Put right, 2: 2.10 “kettle bee” is “Kettleby” · 3.60 “lumen fox” is “LumenVox”",
        "Something else said, 2: 5.55 “Tuesday” in place of “Monday” · 7.35 “so yeah, have a look” in place of “It comes in three colours and runs for a week”",
    ]


def test_another_script_changes_nothing():
    events = spoken(*SAID)
    other = "The old harbour is closed to cars. We have to take the ferry and it leaves at nine, so the plan is to have a look at the map."
    with pytest.raises(ValueError, match="other.txt, read as a script, does not fit this video: [01]?[0-9]% of it is said here. Nothing was changed."):
        script.put_right(events, other, "other.txt")
    assert told(events) == ([text for _, text in SAID], {})
    with pytest.raises(ValueError, match="nothing to put right"):
        script.put_right([], SCRIPT, "talk.txt")


def test_what_was_heard_clearly_gives_way_to_a_name_but_not_to_another_word():
    events = spoken(("V1", "We asked Maya why they can't walk home with us."))
    events, lines = script.put_right(events, "We asked Maja why they can walk home with us.", "a.txt")
    assert told(events)[1] == {"Maya": "Maja"} and "Something else said, 1: 1.50 “can't” in place of “can”" in lines


SUBTITLES = """WEBVTT

1
00:00:00.000 --> 00:00:03.000
<v Ana Lindqvist>welcome to the show today we ask Kettleby

2
00:00:03.000 --> 00:00:05.000
<v Ana Lindqvist>about the new LumenVox

3
00:00:05.000 --> 00:00:09.000
<v Ben Okoro>it ships on Tuesday and it costs nine euros so yeah have a look
"""


def test_subtitles_of_a_meeting_name_the_voices_and_keep_the_stops_that_were_heard():
    events = [*spoken(*SAID, conf={"kettle": 0.6, "lumen": 0.7}), Event("picture", "name", 0, 0, data={"name": "Ben", "sure": False, "speaker": "V2", "person": 1, "signs": [{"sign": "maybe says", "at": 10}]})]
    events, lines = script.put_right(events, SUBTITLES, "meeting.vtt")
    assert told(events)[0] == ["welcome to the show. today we ask Kettleby about the new LumenVox.", "it ships on Tuesday and it costs nine euros, so yeah, have a look."]
    assert lines[0].startswith("meeting.vtt was read as subtitles. All of it is said") and lines[-1] == "Who speaks: V1 is Ana Lindqvist, V2 is Ben Okoro."
    names = {e.data["speaker"]: e.data for e in events if e.kind == "name"}
    assert names["V1"]["sure"] and names["V2"] == {"name": "Ben Okoro", "sure": True, "speaker": "V2", "person": 1, "signs": [{"sign": "maybe says", "at": 10}, {"sign": "given", "at": 4650}]}
    assert brief.person(names["V1"]) == "Ana Lindqvist is V1 (named in your file 0.00)"


def test_a_voice_is_named_by_typing_it():
    events, lines = script.put_right(spoken(*SAID), "V2 is Ben Okoro\nlumen fox -> LumenVox", "typed.txt")
    assert lines[0] == "Who speaks: V2 is Ben Okoro." and "LumenVox" in told(events)[0][0]
    assert [(e.data["name"], e.data["speaker"]) for e in events if e.kind == "name"] == [("Ben Okoro", "V2")]
    with pytest.raises(ValueError, match="There is no voice V7 here. There are V1 and V2."):
        script.put_right(spoken(*SAID), "V7 = Ana", "typed.txt")


def test_a_word_file_is_read(tmp_path):
    from zipfile import ZipFile

    with ZipFile(tmp_path / "talk.docx", "w") as parts:
        parts.writestr("word/document.xml", '<w:body><w:p><w:r><w:t>Salt &amp; </w:t></w:r><w:r><w:t xml:space="preserve">pepper.</w:t></w:r></w:p><w:p><w:r><w:t>Done.</w:t></w:r></w:p></w:body>')
    assert script.plain(tmp_path / "talk.docx").split("\n")[:2] == ["Salt & pepper.", "Done."]


def test_what_a_voice_sings_without_words_is_not_called_left_out():
    events = spoken(("V1", "The song goes like this. It is made of oak and it has a lid."))
    events[0].data["text"], text = "x", "The song goes like this. La la la la la. It is made of oak and it has a lid of 5 boards."
    assert "“La la la la la”?" not in script.put_right(events, text, "a.txt")[1][1]
    for e in events[6:]:
        e.start, e.end = e.start + 3000, e.end + 3000
    assert "“La la la la la”?" in script.put_right([*events, Event("voice", "gap", 2000, 3500)], text, "a.txt")[1][1]


def test_numbers_in_words_and_in_digits_are_set_side_by_side():
    _, lines = script.put_right(spoken(("V1", "La casa tiene 60 puertas y un techo de madera.")), "La casa tiene sesenta puertas y un techo de madera.", "a.txt")
    assert "Numbers heard in digits, for you to compare, 1: 0.90 “60” for “sesenta”" in lines


def test_a_voice_that_says_the_lines_of_two_people_gets_no_name():
    mixed = SUBTITLES.replace("about the new LumenVox", "about the new LumenVox").replace("<v Ana Lindqvist>about", "<v Carla Moreno>about")
    events, lines = script.put_right(spoken(*SAID), mixed, "meeting.vtt")
    assert "V1 says lines of Ana Lindqvist and Carla Moreno: their voices were not told apart" in lines[-1] and [e.data["speaker"] for e in events if e.kind == "name"] == ["V2"]


@pytest.mark.parametrize(
    ("text", "kind", "lines"),
    [
        ("Kettleby\n- LumenVox\nAna Lindqvist", "terms", [("Kettleby", ""), ("LumenVox", ""), ("Ana Lindqvist", "")]),
        ("Kettleby, LumenVox; lumen fox", "terms", [("Kettleby, LumenVox; lumen fox", "")]),
        ("院子里的猫,爱晒太阳。", "script", [("院子里的猫,爱晒太阳。", "")]),
        ("kettle bee -> Kettleby", "terms", [("kettle bee -> Kettleby", "")]),
        ("It is here.\nRemember: take it home.", "script", [("It is here.", ""), ("Remember: take it home.", "")]),
        ("ANA: Where is it?\n(laughs) Here?\nBEN: On the table.\nANA: Ah.", "script", [("Where is it?", "Ana"), ("Here?", "Ana"), ("On the table.", "Ben"), ("Ah.", "Ana")]),
        ("INT. KITCHEN - DAY\n\nANA\nWhere is it?\n\nBEN (V.O.)\n(whispers)\nOn the table.\nI think.\n\nFADE OUT", "script", [("Where is it?", "Ana"), ("On the table.", "Ben"), ("I think.", "Ben")]),
        ("Scene 1: the shed\nVISUAL: a saw\nWe cut a board. (smiles)\nSALE ENDS TODAY\nIt costs five (or six with tax) euros.", "script", [("We cut a board.", ""), ("SALE ENDS TODAY", ""), ("It costs five (or six with tax) euros.", "")]),
        ("0:04 Where is it? [music]\n[0:09] On the *table*.", "script", [("Where is it?", ""), ("On the table .", "")]),
        ("1\n00:00:01,000 --> 00:00:02,000\n{\\an8}<i>Where is it?</i>\n\n2\n00:00:02,000 --> 00:00:04,000\nWhere is it?\nAna Lindqvist: On the table.", "subtitles", [("Where is it?", ""), ("On the table.", "Ana Lindqvist")]),
    ],
)
def test_the_kind_of_a_file_is_told_by_what_is_in_it(text, kind, lines):
    found = script.read(text)
    assert (found[0], [tuple(line) for line in found[1]]) == (kind, lines)


def test_terms_are_found_by_their_sound_where_the_recogniser_was_unsure():
    events = spoken(("V1", "I like kettle bee's new lumen fox, and the harbour, and it is open bay."), ("V1", "So we met Maya at the US desk."), conf={"kettle": 0.6, "fox": 0.5})
    events, lines = script.put_right(events, "Kettleby\nLumenVox\nMaja\nOpenBay\nHarbor\nIT\nZanzibar", "names.txt")
    assert told(events)[0] == ["I like Kettleby's new LumenVox, and the harbour, and it is OpenBay.", "So we met Maja at the US desk."]
    assert lines[0] == "7 names and terms. Heard as they are spelled: 0. Put right: 4." and "“kettle bee's” is “Kettleby's”" in lines[1]
    assert "“harbour” for “Harbor”" in lines[3] and lines[3].startswith("Alike, but heard clearly, so left: ")
    assert "Not heard, nor anything like it: “IT” and “Zanzibar”" in lines[-1]


@pytest.mark.parametrize("small", ["in", "and", "is", "at", "to"])
def test_a_name_does_not_take_the_small_word_beside_it(small):
    events, _ = script.put_right(spoken(("V1", f"We saw Marindol {small} the morning."), ("V1", f"They go {small} Marindol today."), conf={"Marindol": 0.5}), "Marindola", "typed.txt")
    assert told(events)[0] == [f"We saw Marindola {small} the morning.", f"They go {small} Marindola today."]


def test_an_arrow_puts_right_what_no_ear_would_guess():
    events, lines = script.put_right(spoken(("V1", "We run on quill on dish today.")), "quill on dish -> Quillandash", "typed.txt")
    assert told(events) == (["We run on Quillandash today."], {"quill on dish": "Quillandash"}) and "2" not in lines[0]


def test_a_number_is_put_right_like_any_word():
    events, lines = script.put_right(spoken(("V1", "It took 80 days and 6.64 m of rope, 80 of them.")), "80 -> 18\n6.64 -> 6.46", "typed.txt")
    assert told(events)[0] == ["It took 18 days and 6.46 m of rope, 18 of them."] and "Put right, 3" in lines[1]


def test_what_nobody_says_is_told_as_it_was_asked():
    _, lines = script.put_right(spoken(("V1", "We go home now.")), "cart -> Karth", "typed.txt")
    assert lines[-1].startswith("Not heard, nor anything like it: “cart”.")


def test_an_hour_of_talk_is_lined_up_at_once():
    import random

    dice = random.Random(3)
    text = [dice.choice("the a we and it of time house green never walk between seven river to in is that").strip() if dice.random() < 0.6 else f"word{dice.randrange(3000)}" for _ in range(9000)]
    units = [script.Unit(w, w, 0, 0, None) for w in text]
    shown = [u for i, u in enumerate(units) if not 4000 <= i < 4100]
    edits = script.lined_up(shown, units)
    (how, i, j, k, l), = [e for e in edits if e[0] != "equal"]
    assert how == "insert" and l - k == 100 and abs(k - 4000) < 3


@pytest.fixture
def pack(tmp_path):
    source = {"file": "a.mp4", "path": "../a.mp4", "width": 180, "height": 320, "fps": 25, "frames": 250, "duration": 10_000, "sound": True, "measured": list(brief.STAGES)}
    events = [Event("picture", "shot", 0, 10_000, data={"n": 1}, id="S01"), *spoken(*SAID, conf={"kettle": 0.6, "lumen": 0.7})]
    made = Pack(tmp_path / "a.mp4.pavfmt", {"version": SCHEMA, "source": source, "events": [e.to_json() for e in script.number(events)], "links": [], "sync": {}, "absent": [], "warnings": [], "pictures": []})
    made.save()
    return made


def test_a_finished_pack_takes_files_and_typed_names_and_keeps_them(pack, tmp_path, capsys):
    (tmp_path / "talk.txt").write_bytes(SCRIPT.encode("utf-16"))
    cli.main(["words", str(pack.folder), str(tmp_path / "talk.txt")])
    assert "66% of it is said" in capsys.readouterr().out
    cli.main(["words", str(pack.folder), "yeah -> yes", "Ferrybridge"])
    cli.main(["words", str(pack.folder), "look -> listen"])
    now = Pack(pack.folder)
    text = (pack.folder / "brief.md").read_text("utf-8")
    assert "## Your words\n- talk.txt was read as a script." in text and "yes,? have a listen".replace(",?", ",") in " ".join(e["data"]["text"] for e in now.timeline["events"] if e["kind"] == "speech")
    kept = lambda: (pack.folder / "words" / "typed.txt").read_text("utf-8").split("\n")
    assert kept() == ["yeah -> yes", "Ferrybridge", "look -> listen"] and [t["file"] for t in now.timeline["words"]] == ["talk.txt", "typed.txt"]
    ids = [e["id"] for e in now.timeline["events"]]
    assert len(ids) == len(set(ids)) and "S01" in ids
    says = lambda: " ".join(e["data"]["text"] for e in Pack(pack.folder).timeline["events"] if e["kind"] == "speech")
    cli.main(["words", str(pack.folder), "listen -> look"])
    assert "have a look" in says() and kept() == ["yeah -> yes", "Ferrybridge", "listen -> look"]  # taken back, not to and fro
    cli.main(["words", str(pack.folder), "Ostend"])
    assert "have a look" in says()


@pytest.mark.parametrize(("given", "says"), [(["my words.SRT"], "There is no file my words.SRT"), ([], "Say which"), (["other.txt"], "does not fit"), (["talk.docx"], "not plain text")])
def test_what_cannot_be_used_is_told_and_changes_nothing(pack, tmp_path, monkeypatch, given, says):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "other.txt").write_text("The ferry leaves at nine from the old harbour. Nobody knows how long the crossing takes in winter.", "utf-8")
    (tmp_path / "talk.docx").write_bytes(b"PK\x03\x04rest")
    before = (pack.folder / "timeline.json").read_bytes()
    with pytest.raises(SystemExit, match=says):
        cli.main(["words", str(pack.folder), *given])
    assert (pack.folder / "timeline.json").read_bytes() == before and not (pack.folder / "words").exists()


def test_what_a_script_adds_and_what_it_leaves_out_are_told_apart():
    long = "It is made of oak and it has a lid. You can carry it in one hand and it will last for years."
    events, lines = script.put_right(spoken(("V1", "Here is the box. It is made of oak and it has a lid. Um, buy one.")), f"Here is the box. {long} Buy one.", "a.txt")
    assert lines[1:] == ["In it but not said, 1: 3.85 “You can carry it in one hand and … will last for years (13 words)”"] or "In it but not said, 1" in lines[1]
    events, lines = script.put_right(spoken(("V1", f"Here is the box. {long} Buy one.")), "Here is the box. It is made of oak and it has a lid. Buy one.", "a.txt", part=True)
    assert lines[1].startswith("Said but not in it, 1: ") and "You can carry" in lines[1]
    events, lines = script.put_right(spoken(("V1", "It is made of oak and it has a lid.")), f"Here is the box. {long} Buy one.", "a.txt", part=True)
    assert lines == ["a.txt was read as a script. 29% of it is said in this part, and its spelling is used now."]  # the rest may be said outside of the part


def test_the_words_under_the_frames_of_a_finished_page_are_written_again(tmp_path):
    from PIL import Image

    from pavfmt import sheets

    w, h, cols, _ = sheets.plan(180 / 320, said=True)
    source = {"width": 180, "height": 320}
    before, after = ({"source": source, "events": [e.to_json() for e in spoken(("V1", text))]} for text in ("one kettle two", "one Kettleby two"))
    cells = [sheets.Cell(ms, sheets.np.full((h, w, 3), 90, "uint8"), 1) for ms in (0, 300, 600)]
    page = sheets.sheet(cells, w, h, cols, sheets.Track(before, None, 1), 900)
    sheets.save(page, tmp_path / "01.webp")
    after["pictures"] = [{"file": "01.webp", "kind": "sheets", "start": 0, "end": 900, "times": [0, 300, 600]}]
    sheets.respell(tmp_path, before, after)
    now, wanted = (sheets.np.asarray(image.convert("RGB")).astype(int) for image in (Image.open(tmp_path / "01.webp"), sheets.sheet(cells, w, h, cols, sheets.Track(after, None, 1), 900)))
    assert abs(now - wanted).max() < 60 and abs(sheets.np.asarray(page).astype(int) - wanted).max() > 150


def test_words_that_are_a_little_alike_in_stretches_that_are_not_are_left():
    """Nothing in the middle is the same, and the recogniser was unsure of all of it."""
    begin, end = "Welcome to the show where we talk about boats and trains.", "That is all we have for you today."
    said = f"{begin} Events of one person filled the list of an austrian line. {end}"
    events = spoken(("V1", said), conf={w.strip("."): 0.6 for w in said.split()})
    events, lines = script.put_right(events, f"{begin} After media and a face version came the african names group. {end}", "a.txt")
    assert told(events) == ([said], {}) and lines[1].startswith("Something else said, 1: ")
