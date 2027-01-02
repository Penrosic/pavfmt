import sys
from copy import deepcopy
from itertools import permutations
from pathlib import Path

import pytest
from test_pack import SHOTS, event, timeline

from pavfmt import brief, doubts, earned

sys.path.insert(0, str(Path(__file__).parents[1] / "evals"))


@pytest.fixture
def cases(monkeypatch):
    table = {}
    monkeypatch.setattr(earned, "CASES", table)
    return table


def words(start, end):
    return [event("word", t, t + 90, "voice", id=f"w{t}", text="bell") for t in range(start, end, 100)]


def test_sure_is_what_was_right_often_enough(cases):
    cases["camera"] = {"seen twice": ((9, 10), (10, 10)), "": ((3, 10), (4, 10)), "shake": ((1, 1), (0, 0))}
    assert earned.sure("camera", "seen twice") and not earned.sure("camera")
    assert not earned.sure("camera", "shake")  # one case proves little: it is drawn towards all camera lines
    assert earned.sure("word")  # nobody judged them: their own doubt is all there is


def test_what_is_mostly_wrong_is_not_told_but_only_with_cases_enough(cases):
    cases["link"] = {"": ((2, 17), (0, 2)), "cut": ((0, 3), (0, 0)), "flash": ((4, 9), (0, 0))}
    assert not earned.told("link") and earned.told("link", "cut") and earned.told("link", "flash") and earned.told("link", "never judged")


def test_the_brief_marks_what_has_not_earned_to_be_sure_and_keeps_how_well_it_was_measured(cases):
    cases["text"] = {"clear": ((9, 10),), "": ((4, 10),)}
    texts = [event("text", 1200, 2400, "text", id="t1", text="Bell tower open", box=[60, 20, 60, 30]) | {"conf": 0.99}, event("text", 1300, 2400, "text", id="t2", text="Be", box=[60, 220, 60, 30])]
    made = timeline([*SHOTS, *texts])
    assert "“Bell tower open”, top" in brief.render(made, []) and "“Be”?, bottom" in brief.render(made, [])
    assert "“Be”?" in brief.around(made, 1300, 1300)
    assert not any("unearned" in e for e in made["events"])
    made["answers"] = [texts[1] | {"said": "yes"}]  # somebody has looked
    assert "“Be”, bottom" in brief.render(made, [])


@pytest.mark.parametrize("data, sort", [({}, "clear"), ({"text": "Bell"}, ""), ({"box": [0, 20, 60, 30]}, ""), ({"end": 1500}, ""), ({"conf": 0.97}, "")])
def test_a_text_is_clear_when_it_is_long_whole_and_stands_for_a_while(data, sort):
    text = event("text", 1000, data.pop("end", 2400), "text", id="t1", **{"text": "Bell tower", "box": [60, 20, 60, 30]} | {k: v for k, v in data.items() if k != "conf"}) | {"conf": data.get("conf", 0.99)}
    assert earned.Sorts(timeline([*SHOTS, text])).of(text) == ("text", sort)


def test_a_text_read_in_two_ways_is_not_clear():
    one, two, far = (event("text", t, t + 1500, "text", id=f"t{t}", text=text, box=[60, 20, 60, 30]) | {"conf": 0.99} for t, text in ((0, "Bell tower"), (1500, "Bell towed"), (0, "Belgrade river")))
    sorts = earned.Sorts(timeline([*SHOTS, one, two, far]))
    assert [sorts.of(e)[1] for e in (one, two, far)] == ["", "", "clear"]


def test_a_cut_beside_a_very_short_shot_is_of_its_own_sort():
    shots = [event("shot", a, b, id=f"S{a}", n=1) for a, b in ((0, 1000), (1000, 1200), (1200, 2500), (2500, 2700))]
    cuts = [event("cut", t, id=f"c{t}") for t in (1000, 1200, 2500)]
    sorts = earned.Sorts(timeline([*shots, *cuts]))
    assert [sorts.of(e)[1] for e in cuts] == ["beside a very short shot"] * 3
    assert earned.Sorts(timeline(SHOTS)).of(SHOTS[2]) == ("cut", "")


def test_a_sound_under_a_voice_that_is_mostly_the_voice_is_only_counted(cases):
    cases["effect"] = {"under a voice": ((1, 12),), "stands out": ((9, 9),), "": ((6, 7),)}
    sounds = [event("effect", 1500, 1600, "sound", id="e1", shape="pop", level=3), event("effect", 2700, 2800, "sound", id="e2", shape="click", level=14)]
    text = brief.render(timeline([*SHOTS, *words(1200, 2200), *sounds]), [])
    assert "1 sound effect, not counting soft ones under words or music" in text and "click" in text and "pop" not in text


@pytest.mark.parametrize("many, leave_together", [(6, True), (30, False)])  # a page, and a screen with more than anybody reads one by one
def test_in_a_page_and_on_a_full_screen_every_doubtful_text_is_marked(cases, many, leave_together):
    cases["text"] = {"clear": ((9, 10),), "": ((4, 10),)}
    names = ["Bell tower", "Harbour", "Kettle works", "Long meadow", "Mill", "Old orchard road", *(f"Platform {chr(65 + n)}{n}x" for n in range(24))]
    texts = [
        event("text", 1200, 2900 if leave_together else 2500 + 13 * n, "text", id=f"t{n}", text=text, role="ui", height=6, box=[10 + 60 * (n % 3), 8 + 30 * (n // 3), 40, 6]) | {"conf": 0.7 if n == 2 else 0.99}
        for n, text in enumerate(names[:many])
    ]  # fmt: skip
    told = brief.render(timeline([*SHOTS, *texts]), [])
    assert "“Bell tower”" in told and "“Bell tower”?" not in told and "“Kettle works”?" in told and "“Mill”?" in told
    all_ = brief.render(timeline([*SHOTS, *(e | {"conf": 0.7} for e in texts)]), [])
    assert ("a page of text?" in all_ and "“Mill”?" not in all_) if leave_together else "“Bell tower”?" in all_


def test_of_music_only_its_times_are_in_doubt(cases):
    cases["music"] = {"under a voice": ((5, 12),), "": ((18, 20),)}
    song = event("music", 0, 2600, "music", id="m1", tempo=90)
    text = brief.render(timeline([*SHOTS, song, *words(200, 2400)]), [])
    assert "0.00-2.60? music, 90 BPM\n" in text and "music at 90 BPM" in text
    assert "0.00-2.60 music, 90 BPM\n" in brief.render(timeline([*SHOTS, song]), [])


def test_a_sound_is_set_against_a_cut_but_not_against_just_anything_that_comes(cases):
    cases["link"] = {"": ((1, 12),)}
    sounds = [event("effect", t, t + 100, "sound", id=f"e{t}", shape="pop") for t in (1010, 2010)]
    made = timeline([*SHOTS, event("cut", 1000, id="c1"), event("appear", 2000, 2100, id="a1", box=[9, 9, 9, 9]), *sounds])
    made["links"] = [{"sound": f"e{t}", "picture": to, "moment": moment, "point": "onset", "offset": 10, "conf": 0.9} for t, to, moment in ((1010, "c1", "start"), (2010, "a1", "appear"))]
    text = brief.render(made, [])
    assert "10 ms after the cut" in text and text.count("10 ms after") == 1


def test_what_a_yes_or_no_can_settle_is_offered_when_it_is_told_with_a_doubt(cases):
    cases["cut"] = {"jump": ((1, 9),), "": ((9, 9),)}
    cuts = [event("cut", 1000, id="c1", jump_cut=True), event("cut", 2000, id="c2")]
    made = timeline([event("shot", t, t + 1000, id=f"S0{t // 1000 + 1}", n=t // 1000 + 1) for t in (0, 1000, 2000)] + cuts)
    assert [e["id"] for e in doubts.left(made).values()] == ["c1"]


@pytest.fixture
def dense(cases):
    """Three cuts within 0.2 s of each other, a place that may be a cut close to a fourth, and two readings of one text."""
    cases |= {"cut": {"": ((9, 9),), "beside a very short shot": ((2, 9),)}, "text": {"clear": ((9, 9),), "": ((4, 9),)}}
    edges = [0, 1000, 1200, 1400, 2400, 3000]
    texts = [event("text", a, a + 1400, "text", id=f"t{a}", text=text, box=[60, 20, 60, 30]) | {"conf": conf} for a, text, conf in ((0, "Bell tower", 0.99), (1500, "Bell towed", 0.5))]
    shots = [event("shot", a, b, id=f"S0{n}", n=n, **({"insert": True} if b - a < 300 else {})) for n, (a, b) in enumerate(zip(edges, edges[1:]), 1)]
    return timeline([*shots, *(event("cut", t, id=f"c{t}") for t in edges[1:-1]), event("gap", 2200, 2260, id="g1", what=brief.MAYBE), *texts])


def said(made, *answers):
    """Each answer as a call of its own."""
    for answer in answers:
        number, word = answer.split()
        doubts.settle(made, [(doubts.doubts(made)[int(number)], word, "opus")])
    return made


def test_a_number_means_the_same_doubt_whatever_was_answered_before(dense):
    first = {n: e["id"] for n, e in doubts.doubts(dense).items()}
    assert first == {1: "c1000", 2: "c1200", 3: "c1400", 4: "g1", 5: "t1500"}
    for order in permutations(first, 3):
        for words in (("no", "no", "no"), ("yes", "no", "yes"), ("no", "yes", "no")):
            made = said(deepcopy(dense), *(f"{n} {word}" for n, word in zip(order, words)))
            assert {n: e["id"] for n, e in doubts.doubts(made).items()} == first
            assert [n for n in first if n not in order] == list(doubts.left(made))


def test_an_answer_makes_no_neighbour_sure_or_unsure(dense):
    marks = lambda made: {e["id"]: brief.doubt(e) for e in brief.Brief(made, [], 3, 0, 3000).of("cut", "text")}
    before = marks(dense)
    assert before == {"c1000": "?", "c1200": "?", "c1400": "?", "c2400": "", "t0": "?", "t1500": "?"}
    after = marks(said(dense, "2 no", "4 yes", "5 no"))  # takes out a cut, makes a new one 0.17 s before the last, takes out a text
    assert after == {id: mark for id, mark in before.items() if id not in ("c1200", "t1500")} | {"g1": ""}


def test_a_shot_that_an_answer_makes_longer_is_no_insert_any_more(dense):
    assert "S02 1.00-1.20 5-frame insert" in brief.render(dense, [])
    text = brief.render(said(dense, "2 no"), [])
    assert "S02 1.00-1.40 · S03 on the sheets is part of it · cut" in text and "insert" not in text


def test_one_video_cannot_decide_alone():
    from earned import learn  # the one of `evals`

    rows = [{"key": ("flash", ""), "clip": "a", "right": False}] * 9 + [{"key": ("flash", ""), "clip": c, "right": True} for c in "bcd"]
    assert learn([rows, []]) == {"flash": {"": ((3, 7), (0, 0))}}
