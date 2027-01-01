from test_pack import event, timeline

from pavfmt.talk import talk


def said(text: str, start: float, step: float = 300, speaker="V1", pitch=lambda i: i % 7) -> list[dict]:
    words = [event("word", start + i * step, start + i * step + step - 50, "voice", text=w, speaker=speaker, pitch=pitch(i), **({"filler": True} if w == "um," else {})) for i, w in enumerate(text.split())]
    return [event("speech", start, words[-1]["end"], "voice", text=text, speaker=speaker), *words]


def told(events: list[dict], length=200_000) -> dict[str, str]:
    return dict(row.split(": ", 1) for row in talk(timeline(events, length)).splitlines() if ": " in row and not row.startswith("a.mp4"))


def test_pace_counts_the_pauses_and_once_more_without_them():
    rows = told(said("one two three four five six seven eight nine ten", 0) + said("one two three four five six seven eight nine ten", 6000))
    assert rows["Pace"] == "134 words a minute, 203 without the pauses."
    assert rows["Pauses"] == "1 of half a second or more, half of them over 3.0 s. The longest: 3.0 s at 2.95. Longest stretch without a pause of half a second: 3.0 s, 6.00-8.95."


def test_a_minute_that_is_rushed_stands_out():
    slow, fast = said(" ".join(["word"] * 100), 0, 600), said(" ".join(["word"] * 200), 60_000, 300)
    assert "By minute: 0:00 100, 1:00 200." in told(slow + fast)["Pace"]


def test_fillers_and_words_said_often_are_counted():
    rows = told(said("so um, it is basically done um, and basically basically fine", 1000))
    assert rows["Fillers"] == "2, 4.0 a minute: um 2. At 1.30, 2.80. Said often, meant or not: “basically” 3."


def test_an_even_voice_is_found_where_it_is_even():
    lively, even = said(" ".join(["word"] * 100), 0), said(" ".join(["word"] * 100), 31_000, pitch=lambda i: i % 2)
    start, end = told(lively + even)["Melody"].split("Even, under 2, in ")[1].rstrip(".").split("-")
    assert 21 < float(start) <= 31 and end == "60.95"  # a window of 20 s that is mostly even counts


def test_who_asks_and_who_answers():
    rows = told(said(" ".join(["word"] * 20), 20_000) + said("Where is it?", 0) + said("In the box over there by the door I think where it always was since we moved in here last year", 2000, speaker="V2"))
    assert rows["Questions"] == "1. 0.00 “Where is it?” 1.1 s until somebody else speaks."


def test_another_voice_between_is_no_pause():
    rows = told(said("one two three four five six seven eight nine ten eleven", 0) + said("yes", 4000, speaker="V2") + said("one two three four five six seven eight nine ten eleven", 9000))
    assert rows["Pauses"].startswith("none of half a second")
