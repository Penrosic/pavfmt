import av
import pytest
from test_export import film, pack_of
from test_pack import event, timeline

from pavfmt.chapters import chapters, items
from pavfmt.cli import main
from pavfmt.media import Media

BREAD = "flour water salt yeast dough oven crust loaf knead rise".split()
BIKES = "wheel chain pedal brake tyre spoke saddle gear frame pump".split()


def talk(words: list[str], start: float, count: int = 20, speaker="V1", join=" ") -> list[dict]:
    """Sentences of 4 s, each with three of the words."""
    lines = [f"You take the {words[i % 10]} and the {words[(i * 3 + 1) % 10]} with the {words[(i * 7 + 2) % 10]}." if join else f"{words[i % 10]}{words[(i * 3 + 1) % 10]}。" for i in range(count)]
    return [event("speech", start + i * 4000, start + i * 4000 + 3700, "voice", text=line, speaker=speaker) for i, line in enumerate(lines)]


def rows(made: dict) -> dict[str, tuple[bool, str]]:
    """What stands at each time, and whether much speaks for it."""
    return {row[2:].split("  ")[0]: (row[0] == "*", row.split("  ", 1)[1]) for row in chapters(made).splitlines() if row[:2] in ("* ", "  ")}


def test_other_words_are_a_likely_place():
    told = rows(timeline(talk(BREAD, 0, 30) + talk(BIKES, 120_000, 30), 240_000))
    assert told["2:00"][0] and told["2:00"][1].startswith("You take the wheel and the chain")
    at = {i.start: i.worth for i in items(timeline(talk(BREAD, 0, 30) + talk(BIKES, 120_000, 30), 240_000))}
    assert max(at, key=at.get) == 120_000


def test_a_language_without_spaces_has_places_too():
    made = timeline(talk(list("面水盐酵团炉皮条揉发"), 0, 30, join="") + talk(list("轮链踏刹胎辐座齿架泵"), 120_000, 30, join=""), 240_000)
    at = {i.start: i.worth for i in items(made)}
    assert max(at, key=at.get) == 120_000 and rows(made)["2:00"][0]


def test_who_leads_on_says_more_than_who_goes_on():
    made = talk(BREAD, 0, 30)
    made[10]["data"]["text"], made[20]["data"]["text"] = "So let's talk about the oven.", "Now I know the oven."
    worth = [i.worth for i in items(timeline(made, 120_000))]
    assert worth[10] == max(worth) > worth[20]


def test_the_question_of_somebody_else_is_a_sign():
    made = talk(BREAD, 0, 30)
    made[15]["data"] |= {"text": "And which oven did you take?", "speaker": "V2"}
    worth = [i.worth for i in items(timeline(made, 120_000))]
    assert worth[15] == max(worth)


def test_a_title_begins_a_chapter_with_its_shot():
    titles = [event("text", at + 600, at + 4000, "text", text=text, role="title") for at, text in ((0, "The bread"), (60_000, "The oven"), (120_000, "The crust"))]
    shots = [event("shot", at, at + 60_000, n=n) for n, at in enumerate((0, 60_000, 120_000), 1)]
    told = rows(timeline(talk(BREAD, 5000, 40) + titles + shots, 180_000))
    assert told["0:00"][1].startswith("shown “The bread”") and told["1:00"] == (True, "shown “The oven” · " + told["1:00"][1].split(" · ", 1)[1]) and told["2:00"][0]


def test_where_nobody_talks_music_and_shots_are_told():
    shots = [event("shot", at * 1000, at * 1000 + 15_000, n=n) for n, at in enumerate(range(0, 600, 15), 1)]
    made = timeline(shots + [event("music", at, at + 110_000, "music") for at in range(0, 600_000, 120_000)], 600_000)
    told = rows(made)
    assert all(told[f"{n}:00"] == (True, "music begins") for n in (2, 4, 6, 8)) and "Little is said here" in chapters(made)


def test_a_video_under_half_a_minute_has_none(tmp_path):
    assert chapters(timeline(talk(BREAD, 0, 5), 20_000)) == ""


def test_no_more_chapters_are_asked_for_than_have_room():
    assert "Choose 3, where" in chapters(timeline(talk(BREAD, 0, 5), 34_000))
    assert "Choose about 4, no more than 5, where" in chapters(timeline(talk(BREAD, 0, 5), 60_000))


def test_hours_stand_in_every_time_of_a_video_that_has_one():
    told = rows(timeline(talk(BREAD, 0, 950), 3_800_000))
    assert "0:00:00" in told and all(time.count(":") == 2 for time in told) and len(told) < 140


def test_finished_chapters_are_checked_and_written_into_a_copy(tmp_path, capsys):
    media = film(tmp_path / "a.mp4", 25, sound="stereo", seconds=3)
    pack = pack_of(media, [event("shot", 0, 60_000, n=1)], "a.mp4.pavfmt")
    pack.timeline["source"]["duration"] = 60_000
    pack.save()
    video, new = str(tmp_path / "a.mp4"), tmp_path / "b.mp4"
    (tmp_path / "given.txt").write_text("0:00 Roots\n- 0:12: The pot\n0:30 Water", "utf-8")
    main(["chapters", video, str(tmp_path / "given.txt"), "--save", str(new)])
    assert "0:00 Roots\n0:12 The pot\n0:30 Water\n" in capsys.readouterr().out
    with av.open(str(new)) as made, av.open(video) as old:
        assert [(c["start"] * c["time_base"], c["metadata"]["title"]) for c in made.chapters()] == [(0, "Roots"), (12, "The pot"), (30, "Water")]
        assert [[bytes(p) for p in box.demux() if p.size] for box in (made,)] == [[bytes(p) for p in box.demux() if p.size] for box in (old,)]
    web = pack.folder / "export/a.chapters.vtt"
    assert "00:00:12.000 --> 00:00:30.000\nThe pot" in web.read_text("utf-8")
    web.write_text("by hand", "utf-8")
    main(["chapters", video, "0:00 Roots", "0:12 The bowl", "0:30 Water"])
    told = capsys.readouterr().out
    assert web.read_text("utf-8") == "by hand" and "the new one is a.chapters-2.vtt" in told and "a.chapters.txt (these lines" in told
    assert "The bowl" in web.with_name("a.chapters-2.vtt").read_text("utf-8") and "The bowl" in web.with_name("a.chapters.txt").read_text("utf-8")
    for given, says in ((["0:05 A", "0:20 B", "0:40 C"], "has to begin at 0:00"), (["0:00 A", "0:20 B", "0:25 C"], "“B” at 0:20 lasts 0:05"), (["0:00 A", "0:30 B"], "no fewer than 3"), (["Roots"], "not “Roots”"), (["0:00 A", "0:20 B", "0:58 C"], "“C” at 0:58")):
        with pytest.raises(SystemExit, match=says):
            main(["chapters", video, *given])


def test_chapters_that_are_in_the_file_already_are_told_first(tmp_path, capsys):
    video = film(tmp_path / "talk.mp4", 1)
    lines = talk(BREAD, 0, 10)
    main(["chapters", str(pack_of(video, lines).folder), "0:00 Why bread", "0:12 The\tdough", "0:24 Out of the oven", "--save", str(tmp_path / "new.mp4")])
    copy = pack_of(Media(tmp_path / "new.mp4"), lines, "new.mp4.pavfmt")
    capsys.readouterr()
    main(["chapters", str(copy.folder)])
    told = capsys.readouterr().out
    assert told.index("In the file already") < told.index("0:12 The dough\n0:24 Out of the oven") < told.index("pieces, each with its first words")
    (tmp_path / "new.mp4").unlink()
    main(["chapters", str(copy.folder)])
    assert "already" not in capsys.readouterr().out
