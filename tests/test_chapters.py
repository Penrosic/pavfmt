from test_pack import event, timeline

from pavfmt.chapters import chapters, items, split

BREAD = "flour water salt yeast dough oven crust loaf knead rise".split()
BIKES = "wheel chain pedal brake tyre spoke saddle gear frame pump".split()


def talk(words: list[str], start: float, count: int = 20) -> list[dict]:
    """Sentences of 4 s, each with three of the words."""
    lines = [f"You take the {words[i % 10]} and the {words[(i * 3 + 1) % 10]} with the {words[(i * 7 + 2) % 10]}." for i in range(count)]
    return [event("speech", start + i * 4000, start + i * 4000 + 3700, "voice", text=line, speaker="V1") for i, line in enumerate(lines)]


def starts(made: dict) -> list[float]:
    found = items(made)
    return [found[k].start for k in split(found, made["source"]["duration"])]


def test_a_chapter_begins_where_other_words_do():
    assert starts(timeline(talk(BREAD, 0) + talk(BIKES, 80_000), 160_000)) == [0, 80_000]


def test_talk_about_one_thing_is_not_cut_up():
    assert starts(timeline(talk(BREAD, 0, 40), 160_000)) == [0]


def test_a_title_begins_a_chapter_with_its_shot():
    titles = [event("text", at + 600, at + 4000, "text", text=text, role="title") for at, text in ((0, "The bread"), (60_000, "The oven"), (120_000, "The crust"))]
    shots = [event("shot", at, at + 60_000, n=n) for n, at in enumerate((0, 60_000, 120_000), 1)]
    told = chapters(timeline(talk(BREAD, 5000, 40) + titles + shots, 180_000)).splitlines()
    assert [row for row in told if row.endswith(" TITLE")] == ["0:00 TITLE", "1:00 TITLE", "2:00 TITLE"]
    assert "shown: “The oven” · said: “You take" in told[4]


def test_too_few_chapters_are_none():
    assert chapters(timeline(talk(BREAD, 0), 80_000)) == ""


def test_times_over_an_hour_have_hours():
    titles = [event("text", at, at + 4000, "text", text=f"Part about {word}", role="title") for at, word in ((0, "bread"), (1_800_000, "ovens"), (3_700_000, "crusts"))]
    assert [row for row in chapters(timeline(titles, 4_000_000)).splitlines() if row.endswith(" TITLE")] == ["0:00:00 TITLE", "0:30:00 TITLE", "1:01:40 TITLE"]
