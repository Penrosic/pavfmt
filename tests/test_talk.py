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
    assert rows["Pauses"] == "1 of half a second or more: 3.0 s at 2.95. Longest stretch without a pause of half a second: 3.0 s, 6.00-8.95."


def test_a_minute_that_is_rushed_stands_out():
    slow, fast = said(" ".join(["word"] * 100), 0, 600), said(" ".join(["word"] * 200), 60_000, 300)
    assert "By minute: 0:00 100, 1:00 200." in told(slow + fast)["Pace"]


def test_fillers_and_words_said_often_are_counted():
    rows = told(said("so um, it is basically done um, and basically basically fine", 1000))
    assert rows["Fillers"] == "2 in 3 s: um 2. At 1.30, 2.80. Said often, meant or not: “basically” 3."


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


def test_many_who_say_little_are_told_together_and_each_with_its_share():
    events = [e for n in range(5) for e in said("one two three four five six", 2000 * n, speaker=f"V{n + 1}")] + [event("name", 0, 0, name="Nora", sure=True, speaker="V2")]
    rows = told(events)
    assert rows["Pace"].startswith("185 words a minute") and rows["Too few words to judge"].startswith("V1, 20% of the words; Nora, V2, 20%")


def test_a_word_or_two_have_no_pace():
    assert talk(timeline(said("Well, hello", 0), 9000)).splitlines()[2] == "Too few words to judge how anybody talks."


def test_who_sings_is_not_judged_as_a_speaker():
    events = said("la la la we go home", 0)
    for e in events[2:]:
        e["data"]["sung"] = True
    assert list(told(events)) == ["Sung"]


def test_a_new_start_is_quoted():
    assert told(said("Well I want to I want to go there now", 0))["Begins again"] == "1 time: 0.30 “I want to” broken start."


def test_what_may_be_a_new_start_is_told_as_a_maybe():
    told_ = told(said("See how small you have to be to be carried over there", 0))["Begins again, maybe 1 time, or meant so"]
    assert told_ == "1.50 “to be” broken start."


def test_a_part_says_that_it_is_one():
    made = timeline(said("We went there by boat", 1_800_000), 3_600_000)
    made["source"]["part"] = [1_800_000, 1_920_000]
    assert talk(made).startswith("ONLY 30:00 to 32:00 was measured")
