import sys
from copy import deepcopy
from itertools import permutations
from pathlib import Path

import pytest
from test_pack import SHOTS, event, pack, timeline, video  # noqa: F401  (fixtures)

from pavfmt import ask, brief, doubts, earned
from pavfmt.cli import main
from pavfmt.pack import Pack

sys.path.insert(0, str(Path(__file__).parents[1] / "evals"))


@pytest.fixture
def cases(monkeypatch):
    table = {}
    monkeypatch.setattr(earned, "CASES", table)
    return table


def words(start, end):
    return [event("word", t, t + 90, "voice", id=f"w{t}", text="bell") for t in range(start, end, 100)]


def test_sure_is_what_was_right_often_enough(cases):
    cases["camera"] = {"seen twice": ((4, 5), (5, 5)), "": ((2, 10), (2, 10)), "shake": ((1, 1), (0, 0))}
    assert earned.sure("camera", "seen twice") and not earned.sure("camera")
    assert not earned.sure("camera", "shake")  # one case proves little: it is drawn towards all camera lines
    assert earned.sure("word")  # nobody judged them: their own doubt is all there is


def test_what_is_mostly_wrong_is_not_told_but_only_with_cases_enough(cases):
    cases["link"] = {"": ((2, 17), (0, 2)), "cut": ((0, 3), (0, 0)), "flash": ((4, 9), (0, 0))}
    assert not earned.told("link") and earned.told("link", "cut") and earned.told("link", "flash") and earned.told("link", "never judged")


def test_the_brief_marks_what_has_not_earned_to_be_sure_and_keeps_how_well_it_was_measured(cases):
    cases["text"] = {"clear": ((39, 40),), "scraps": ((1, 10),)}
    texts = [event("text", 1200, 2400, "text", id="t1", text="Bell tower open", box=[60, 20, 60, 30]) | {"conf": 1.0}, event("text", 1300, 2400, "text", id="t2", text="Be", box=[60, 220, 60, 30]) | {"conf": 0.9}]
    made = timeline([*SHOTS, *texts])
    assert "“Bell tower open”, top" in brief.render(made, []) and "“Be”?, bottom" in brief.render(made, [])
    assert "“Be”?" in brief.around(made, 1300, 1300)
    assert not any("unearned" in e for e in made["events"])
    made["answers"] = [texts[1] | {"said": "yes"}]  # somebody has looked
    assert "“Be”, bottom" in brief.render(made, [])


@pytest.mark.parametrize("text, conf, sort", [
    ("Bell tower", 1.0, "clear"), ("Bell tower", 0.95, ""), ("Bell tower", 0.85, "scraps"), ("Be", 1.0, "scraps"), ("Be", 0.99, "scraps"), ("I am a bell", 1.0, "clear"), ("鐘がなるトキー", 1.0, "clear"),
    ("Q Bell tower", 1.0, "scraps"), ("12 30", 1.0, "scraps"), ("Bell 塔", 1.0, "scraps"),
])  # fmt: skip
def test_a_text_is_clear_when_it_was_read_without_doubt_and_does_not_look_like_marks_taken_for_letters(text, conf, sort):
    shown = event("text", 1000, 2400, "text", id="t1", text=text, box=[60, 20, 60, 30]) | {"conf": conf}
    assert earned.Sorts(timeline([*SHOTS, shown])).of(shown) == ("text", sort)


def test_a_counter_may_be_digits_alone():
    shown = event("text", 1000, 2400, "text", id="t1", text="12 → 30", counts={"from": "12", "to": "30"}) | {"conf": 1.0}
    assert earned.Sorts(timeline([*SHOTS, shown])).of(shown) == ("text", "clear")


def test_a_cut_is_sure_when_the_picture_is_another_one_whatever_its_conf_and_unsure_when_it_is_like_what_is_beside_it(cases):
    cases["cut"] = {"another picture": ((98, 100),), "like what is beside it": ((4, 10),), "": ((9, 10),)}
    marks = [({"alone": True, "new": 0.4}, 0.5, ""), ({"alone": False, "new": 0.8}, 0.9, ""), ({"alone": False, "new": 0.4}, 0.9, "?"), ({"alone": False}, 0.9, "?"), ({"new": 0.4}, 0.5, "?"), ({}, 0.9, ""), ({}, 0.5, "?")]
    for data, conf, mark in marks:
        made = timeline([*SHOTS[:2], event("cut", 1000, id="c1", frame=25, **data) | {"conf": conf}])
        assert f"S02 1.00-3.00 · cut{mark}\n" in brief.render(made, []) + "\n"
        assert bool(doubts.left(made)) == bool(mark)


def test_cuts_in_a_row_of_very_short_shots_are_marked_one_by_one(cases):
    cases["cut"] = {"another picture": ((98, 100),), "like what is beside it": ((4, 10),)}
    edges = [0, 1000, 1100, 1200, 1300, 3000]
    shots = [event("shot", a, b, id=f"S0{n}", n=n) for n, (a, b) in enumerate(zip(edges, edges[1:]), 1)]
    cuts = [event("cut", t, id=f"c{t}", alone=t != 1100) for t in edges[1:-1]]
    assert "very short shots, starting at 1.00, 1.10?, 1.20\n" in brief.render(timeline([*shots, *cuts]), [])


@pytest.mark.parametrize("move, sort", [
    ({"move": "zoom_in", "amount": 1.4}, "large"), ({"move": "zoom_out", "amount": 1.4}, "large"), ({"move": "back", "grows": 0.7}, "large"), ({"move": "zoom_in", "amount": 1.2}, ""), ({"move": "forward"}, ""),
    ({"move": "pan_left", "amount": 100}, "large"), ({"move": "pan_left", "amount": 80}, ""), ({"move": "rotate", "amount": 200}, "rotate"),
])  # fmt: skip
def test_a_camera_move_over_half_the_picture_is_sure_even_if_only_one_way_saw_it(cases, move, sort):
    cases["camera"] = {"large": ((9, 10),), "": ((3, 10),)}
    guess = event("camera", 1100, 1900, id="k1", **move) | {"conf": 0.5}
    passing = event("camera", 1500, 2500, id="k2", move="tilt_up", **{"or": "something large goes by"}) | {"conf": 0.5}
    assert earned.Sorts(made := timeline([*SHOTS, guess])).of(guess)[1] == sort
    assert ("?" not in brief.render(made, []).split("picture: ")[1].splitlines()[0]) == (sort == "large")
    assert earned.Sorts(timeline([*SHOTS, guess, passing])).of(guess)[1] == ("rotate" if sort == "rotate" else "")


def test_of_a_camera_move_the_brief_tells_the_way_and_not_how_evenly_or_how_many_pixels():
    moves = [event("camera", 1100, 1900, id="k1", move="pan_left", amount=120, ease="linear"), event("camera", 2000, 2800, id="k2", move="zoom_in", amount=1.3, ease="in")]
    text, near = brief.render(made := timeline([*SHOTS, *moves]), []), brief.around
    assert "1.10-1.90 camera pans left ·" in text and "2.00-2.80 the view goes closer, x1.30\n" in text
    assert "pans left 120 px, constant speed" in near(made, 1500, 1500) and "closer, x1.30, speeding up" in near(made, 2400, 2400)


def test_a_cut_beside_a_very_short_shot_is_of_its_own_sort():
    shots = [event("shot", a, b, id=f"S{a}", n=1) for a, b in ((0, 1000), (1000, 1200), (1200, 2500), (2500, 2700))]
    cuts = [event("cut", t, id=f"c{t}") for t in (1000, 1200, 2500)]
    sorts = earned.Sorts(timeline([*shots, *cuts]))
    assert [sorts.of(e)[1] for e in cuts] == ["beside a very short shot"] * 3
    assert earned.Sorts(timeline(SHOTS)).of(SHOTS[2]) == ("cut", "")


@pytest.fixture
def under_words(cases, pack, tmp_path):  # noqa: F811
    """A talk with two loud sounds and a new part of the music under it, all of a sort that is mostly the voice, and one sound beside it."""
    cases |= {"effect": {"under a voice": ((1, 12),), "stands out": ((9, 9),)}, "section": {"under a voice": ((1, 12),), "at the start": ((9, 9),)}, "link": {"": ((1, 12),)}}
    sounds = [event("effect", t, t + 100, "sound", id=f"e{t}", shape=shape, level=18) for t, shape in ((1650, "pop"), (2000, "impact"), (2700, "click"))]
    parts = [event("section", a, b, "music", id=f"p{a}", label=label) for a, b, label in ((0, 1700, "intro"), (1700, 3000, "drop"))]
    card = event("appear", 2680, 2720, id="a1", box=[9, 9, 9, 9], what="the card")
    made = timeline([*SHOTS, *words(1600, 2400), *sounds, event("music", 0, 3000, "music", id="m1", tempo=90), *parts, card])
    made["source"] = pack.timeline["source"] | {"path": str(pack.media.path), "measured": list(brief.STAGES)}
    made["links"] = [{"sound": "e2700", "picture": "a1", "moment": "appear", "point": "onset", "offset": 20, "conf": 0.9}]
    Pack(tmp_path, made).save()
    return Pack(tmp_path)


def test_what_is_mostly_wrong_is_counted_in_the_brief_and_never_left_out_in_silence(under_words):
    text = under_words.render()
    assert "1 sound effect; 2 more under words or music, mostly only these: `pavfmt find PACK --kind effect`" in text
    assert "music at 90 BPM; 1 more change of it under the words, often none: `pavfmt find PACK --kind section`" in text
    assert "; 1 close to what appears or moves, often by chance: `pavfmt at PACK 2.70`" in text
    assert "click" in text and not any(word in text for word in ("pop", "impact", "full force", "soft", "after the card"))


def test_what_the_brief_only_counts_is_told_one_by_one_to_whoever_asks(under_words, capsys):
    told = ask.ask(under_words, "What sound effects are there, and when?")
    assert "1.65-1.75 pop, 18 dB over the rest?" in told and "2.00-2.10 impact, 18 dB over the rest?" in told and "click, 18 dB over the rest, 20 ms after the card appears?" in told
    assert "1.70-3.00 music: at full force?" in ask.ask(under_words, "Where does the music change?")
    for kind, lines in (("effect", ("pop, 18 dB over the rest?", "impact, 18 dB over the rest?", "click, 18 dB over the rest\n")), ("section", ("music: at full force?", "music: intro\n"))):
        main(["find", str(under_words.folder), "--kind", kind])
        told = capsys.readouterr().out
        assert all(line in told for line in lines)
    assert "pop, 18 dB over the rest?" in brief.around(under_words.timeline, 1600, 1900) and "20 ms after the card appears?" in brief.around(under_words.timeline, 2700, 2700)


@pytest.mark.parametrize("many, leave_together", [(6, True), (30, False)])  # a page, and a screen with more than anybody reads one by one
def test_in_a_page_and_on_a_full_screen_every_doubtful_text_is_marked(cases, many, leave_together):
    cases["text"] = {"clear": ((39, 40),), "scraps": ((1, 10),)}
    names = ["Bell tower", "Harbour", "Kettle works", "Long meadow", "Mill", "Old orchard road", *(f"Platform {chr(65 + n)}{n}x" for n in range(24))]
    texts = [
        event("text", 1200, 2900 if leave_together else 2500 + 13 * n, "text", id=f"t{n}", text=text, role="ui", height=6, box=[10 + 60 * (n % 3), 8 + 30 * (n // 3), 40, 6]) | {"conf": 0.7 if n == 2 else 1.0}
        for n, text in enumerate(names[:many])
    ]  # fmt: skip
    told = brief.render(timeline([*SHOTS, *texts]), [])
    assert "“Bell tower”" in told and "“Bell tower”?" not in told and "“Kettle works”?" in told and "“Mill”" in told and "“Mill”?" not in told
    all_ = brief.render(timeline([*SHOTS, *(e | {"conf": 0.7} for e in texts)]), [])
    assert ("a page of text?" in all_ and "“Mill”?" not in all_) if leave_together else "“Bell tower”?" in all_


@pytest.mark.parametrize("shown, heard, sure", [
    ("Ring the bell", "now ring the bell twice", True), ("鐘が鳴る", "今 鐘 が 鳴 る", True), ("bell", "the bell", True),
    ("Ring the bel", "now ring the bell twice", False), ("ring", "a string", False), ("Ringthe bell", "now ring the bell twice", False), ("Ring a bell", "now ring the bell twice", False), ("...", "the bell", False),
])  # fmt: skip
def test_a_text_that_the_voice_says_word_for_word_is_sure_and_one_that_differs_by_a_letter_is_not(cases, shown, heard, sure):
    cases["text"] = {"": ((4, 10),), "scraps": ((1, 10),), "said too": ((39, 39),)}
    caption = event("text", 1200, 1900, "text", id="t1", text=shown, role="caption", box=[60, 20, 60, 30]) | {"conf": 0.9}
    spoken = [event("word", 700 + 200 * n, 890 + 200 * n, "voice", id=f"w{n}", text=word) for n, word in enumerate(heard.split())]
    assert (f"“{shown}”?" not in brief.render(timeline([*SHOTS, caption, *spoken]), [])) == sure
    late = [w | {"start": w["start"] + 2500, "end": w["end"] + 2500} for w in spoken]
    assert f"“{shown}”?" in brief.render(timeline([*SHOTS, caption, *late], 6000), [])


def test_a_word_that_the_caption_itself_has_put_right_is_no_second_witness(cases):
    cases["text"] = {"scraps": ((1, 10),), "said too": ((39, 39),)}
    caption = event("text", 1200, 1900, "text", id="t1", text="bel", role="caption", box=[60, 20, 60, 30]) | {"conf": 0.9}
    assert "“bel”?" in brief.render(timeline([*SHOTS, caption, event("word", 1300, 1500, "voice", id="w1", text="bel", heard="bell")]), [])


def test_a_beat_at_a_cut_is_sure_where_so_many_cannot_all_be_luck(cases):
    cases["beat at a cut"] = {"": ((7, 12),)}
    made = timeline([*SHOTS, event("music", 0, 3000, "music", id="m1", tempo=120), *(event("beat", t, t, "music", id=f"b{t}") for t in range(0, 3000, 500))])
    for on_purpose, told in ((True, "cut, on a beat\n"), (False, "cut, on a beat?\n")):
        made["sync"] = {"beats": {"cuts": 1, "on_beat": 1, "within_ms": 50, "luck": 0.0001, "on_purpose": on_purpose}}
        assert told in brief.render(made, [])


def test_of_music_only_its_times_are_in_doubt(cases):
    cases["music"] = {"under a voice": ((5, 12),), "": ((18, 20),)}
    song = event("music", 0, 2600, "music", id="m1", tempo=90)
    text = brief.render(timeline([*SHOTS, song, *words(200, 2400)]), [])
    assert "0.00-2.60? music, 90 BPM\n" in text and "music at 90 BPM" in text
    within = timeline([event("shot", 0, 3000, id="S01", n=1), song, *words(200, 2400)])  # told in its shot, and not once for all
    assert "sound: 0.00-2.60? music, 90 BPM" in brief.render(within, []) and "sound: 0.00-2.60? music, 90 BPM" in brief.render(within, [], only=(1100, 1900))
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


def test_nothing_is_the_only_one_while_another_of_its_kind_is_there_in_doubt(cases):
    cases |= {"cut": {"": ((9, 9),), "jump": ((1, 9),)}, "effect": {"stands out": ((9, 9),), "": ((3, 9),), "under a voice": ((1, 12),)}}
    shots = [event("shot", t, t + 1000, id=f"S{t // 1000:02d}", n=1 + t // 1000) for t in range(0, 12_000, 1000)]
    cut = lambda t, **data: event("cut", t, id=f"c{t}", **data)
    told = lambda *events: brief.render(timeline([*shots, *events], 12_000), [])
    cuts = [cut(t, jump_cut=True) for t in range(1000, 9000, 1000)]
    assert "the only" not in told(*cuts, cut(9000), cut(10_000))  # two of ten cuts are sure, and no other kind of join is there
    plain = [cut(t) for t in range(1000, 9000, 1000)]
    assert "9.90 dissolve, the only one" in told(*plain, event("transition", 9900, 10_100, id="t1", type="dissolve"))
    assert "the only" not in told(*plain, event("transition", 9900, 10_100, id="t1", type="dissolve"), event("transition", 10_900, 11_100, id="t2", type="dissolve") | {"conf": 0.5})
    pop = lambda t, shape="pop", level=14: event("effect", t, t + 100, "sound", id=f"e{t}", shape=shape, level=level)
    pops = [pop(t) for t in range(500, 7500, 1000)]
    assert "7.50 impact, the only one" in told(*pops, pop(7500, "impact"))
    assert "the only" not in told(*pops, pop(7500, "impact"), pop(8500, "impact", 3))
    assert "the only" not in told(*pops, pop(7500, "impact"), pop(8500, "impact"), *words(8000, 9000))  # only counted, as it lies under words


def test_a_doubtful_sound_outside_words_and_music_is_a_sort_of_its_own():
    sort = lambda e, *others: earned.Sorts(timeline([*SHOTS, e, *others])).of(e)
    knock = event("effect", 1000, 1100, "sound", id="e1", shape="click", level=6) | {"conf": 0.5}
    assert sort(knock) == ("effect", "in a restless place")
    assert sort(knock, event("music", 0, 3000, "music", id="m1")) == sort({**knock, "conf": 0.9}) == ("effect", "")
    assert sort(knock, *words(900, 1200)) == ("effect", "under a voice")


@pytest.mark.parametrize(
    ("data", "err", "sort"),
    [
        ({"shape": "other", "band": [500, 2000]}, 25, "like a voice"),
        ({"shape": "tone"}, 25, "like a voice"),
        ({"shape": "tone"}, 5, "stands out"),
        ({"shape": "other", "band": [500, 2000], "sudden": True}, 5, "stands out"),
        ({"shape": "other", "band": [500, 9000]}, 25, "stands out"),
        ({"shape": "click"}, 25, "stands out"),
        ({"shape": "tone", "level": 5}, 25, ""),
    ],
    ids=["a shout", "a held note", "a chime", "a knock", "a splash", "a click", "a soft note"],
)
def test_what_swells_in_the_band_of_a_voice_is_no_sound_that_stands_out(data, err, sort):
    sound = event("effect", 1000, 1300, "sound", id="e1", **{"level": 15} | data) | {"err": err}
    assert earned.Sorts(timeline([*SHOTS, sound])).of(sound) == ("effect", sort)


def test_a_jump_cut_that_also_changes_the_size_is_a_sort_of_its_own():
    jump, larger = event("cut", 1000, id="c1", jump_cut=True), event("cut", 1000, id="c1", jump_cut=True, punch_in=1.2)
    sorts = earned.Sorts(timeline(SHOTS))
    assert sorts.of(jump) == ("cut", "jump") and sorts.of(larger) == ("cut", "jump to another size")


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


def test_a_doubtful_text_keeps_its_mark_where_it_is_only_named_again(cases):
    cases["text"] = {"clear": ((39, 40),), "scraps": ((1, 10),)}
    shots = [*SHOTS[:1], event("shot", 1000, 2000, id="S02", n=2), event("shot", 2000, 3000, id="S03", n=3), event("cut", 1000, id="c1"), event("cut", 2000, id="c2")]
    texts = [event("text", 1100, end, "text", id=f"t{text}", text=text, box=[60, top, 60, 30]) | {"conf": conf} for end, text, conf, top in ((2120, "Kettlc", 0.7, 20), (2080, "Harbour", 1.0, 110), (2900, "Bell towcr", 0.7, 200), (2900, "Mill road", 1.0, 285))]
    text = brief.render(timeline([*shots, *texts]), [])
    assert "“Kettlc”? stays 3 frames past the cut" in text and "“Harbour” stays 2 frames past the cut" in text and "still up: “Bell towcr”?, “Mill road”" in text


def test_a_beat_is_no_surer_than_the_tempo_of_its_music():
    for conf, told in ((0.9, "cut, on a beat\n"), (0.5, "cut, on a beat?\n")):
        made = timeline([*SHOTS, event("music", 0, 3000, "music", id="m1", tempo=120) | {"conf": conf}, *(event("beat", t, t, "music", id=f"b{t}") for t in range(0, 3000, 500))])
        made["sync"] = {"beats": {"cuts": 1, "on_beat": 1, "within_ms": 50, "luck": 0.5, "on_purpose": False}}
        assert told in brief.render(made, [])


def test_of_texts_more_is_asked_before_they_are_told_as_sure(cases):
    cases |= {kind: {"": ((16, 20),), "clear": ((19, 20),)} for kind in ("text", "print", "camera")}
    assert [earned.sure(kind) for kind in cases] == [False, False, True] and all(earned.sure(kind, "clear") for kind in cases)


def line(text, top, conf=1.0, start=0, end=3000, **data):
    return event("text", start, end, "text", id=f"t{top}{start}", **{"text": text, "role": "title", "height": 20, "box": [20, top, 100, 24]} | data) | {"conf": conf}


@pytest.mark.parametrize(
    ("other", "sort"),
    [
        (line("for everybody", 50), "in a block"),
        (line("for everybody", 50, start=3000, end=5000), "clear"),
        (line("for everybody", 120), "clear"),
        (line("for everybody", 50, height=60), "clear"),
        (line("for everybody", 50, box=[140, 50, 40, 24]), "clear"),
        (line("Open doors", 22), "clear"),
    ],
    ids=["right under it", "after it", "far below", "of another size", "beside it", "the same read twice"],
)
def test_one_of_several_lines_under_each_other_is_a_sort_of_its_own(other, sort):
    mine = line("Open door", 20)
    assert earned.Sorts(timeline([*SHOTS, mine, other])).of(mine) == ("text", sort)


@pytest.mark.parametrize(
    ("text", "conf", "sort"), [("Harbour", 1.0, "clear"), ("Bell", 1.0, "clear"), ("Bel", 1.0, "scraps"), ("Harbour", 0.95, ""), ("Bells", 0.95, "scraps"), ("港口的鐘", 0.95, "")]
)
def test_the_fewer_letters_a_text_has_the_clearer_it_must_be(text, conf, sort):
    mine = line(text, 20, conf)
    assert earned.Sorts(timeline([*SHOTS, mine])).of(mine) == ("text", sort)


@pytest.mark.parametrize(("move", "amount", "sort"), [("pan_left", 12, "small"), ("pan_left", 30, "seen twice"), ("tilt_up", 120, "large"), ("zoom_in", 1.06, "small"), ("zoom_out", 0.95, "small"), ("zoom_in", 1.2, "seen twice")])
def test_a_camera_move_that_hardly_goes_anywhere_is_a_sort_of_its_own(move, amount, sort):
    mine = event("camera", 0, 900, id="m1", move=move, amount=amount)
    assert earned.Sorts(timeline([*SHOTS, mine])).of(mine) == ("camera", sort)


def test_lettering_on_things_is_weighed_apart_from_text_laid_over_the_picture(cases):
    """It is partly covered, bent and far away: half a word reads as clearly as a whole one."""
    cases |= {"text": {"": ((39, 40),)}, "print": {"": ((5, 11),), "clear": ((39, 40),)}}
    sign = lambda conf, role, text="Harbour": event("text", 0, 3000, "text", id="t1", text=text, role=role, box=[60, 20, 60, 30]) | {"conf": conf}
    told = lambda e: brief.render(timeline([*SHOTS, e]), [])
    assert "“Harbour”?" in told(sign(0.93, "scene")) and "“Harbour”?" not in told(sign(0.93, "title")) and "“Harbour”?" not in told(sign(1.0, "scene"))


def test_bars_are_no_surer_than_the_tempo_of_their_music():
    for conf, told in ((0.9, "- Bars start at 0.00, 1.00, 2.00."), (0.5, "- Bars may start at 0.00, 1.00, 2.00.")):
        beats = [event("beat", t, t, "music", id=f"b{t}", down=t % 1000 == 0) for t in range(0, 3000, 500)]
        assert told in brief.render(timeline([*SHOTS, event("music", 0, 3000, "music", id="m1", tempo=120) | {"conf": conf}, *beats]), [])


def test_when_the_largest_face_of_a_crowd_is_seen_is_a_guess_until_it_is_earned(cases):
    shot = [event("shot", 0, 3000, id="S01", n=1, passing={"at_once": 3, "largest": 1500, "where": "left"})]
    assert "faces, the largest on the left at 1.50\n" in brief.render(timeline(shot), [])
    cases["faces"] = {"": ((3, 7),)}
    assert "faces, the largest on the left at 1.50?\n" in brief.render(timeline(shot), [])


def test_of_a_very_short_shot_it_is_not_told_that_nothing_moves():
    for end, told in ((1400, False), (1600, True)):
        shots = [event("shot", 0, 1000, id="S01", n=1), event("shot", 1000, end, id="S02", n=2, movement="still"), event("shot", end, 3000, id="S03", n=3), event("cut", 1000, id="c1"), event("cut", end, id="c2")]
        assert ("nothing moves" in brief.render(timeline(shots), [])) == told


def test_a_jump_in_the_same_framing_is_told_only_of_a_cut_that_is_sure(under_words):
    for conf, told in ((0.9, "S02 1.00-3.00 · cut, a jump in the same framing\n"), (0.5, "S02 1.00-3.00 · cut?\n")):
        made = timeline([*SHOTS[:2], event("cut", 1000, id="c1", jump_cut=True) | {"conf": conf}])
        assert told in brief.render(made, [])
        under_words.timeline["events"] = made["events"]
        assert ("same framing" in ask.ask(under_words, "Where are the cuts?")) == (conf > 0.6)


def test_how_long_somebody_talks_is_at_least_that_where_a_voice_was_not_made_out():
    talk = [event("speech", 300, 900, "voice", id="p1", text="Ring the bell.", speaker="V1"), event("word", 300, 500, "voice", id="w1", text="Ring", speaker="V1")]
    lost = event("gap", 1500, 2500, "voice", id="g1", what="a voice, its words not made out")
    assert "- Voices: V1 talks 20% of the time in 1 sentence" in brief.render(timeline([*SHOTS, *talk]), [])
    assert "- Voices, as far as the words were made out: V1 talks 20% of the time in 1 sentence" in brief.render(timeline([*SHOTS, *talk, lost]), [])


def test_one_video_cannot_decide_alone():
    from earned import learn  # the one of `evals`

    rows = [{"key": ("flash", ""), "clip": "a", "right": False}] * 9 + [{"key": ("flash", ""), "clip": c, "right": True} for c in "bcd"]
    assert learn([rows, []]) == {"flash": {"": ((3, 7), (0, 0))}}
