import re

import pytest

from pavfmt.slips import habits, slips

FILLERS = {"um", "uh", "er"}


def talk(text: str, speaker="V1") -> list[dict]:
    """Words of 250 ms, 50 ms apart. A number between bars is a pause in seconds."""
    words, at = [], 0
    for part in text.split():
        if pause := re.fullmatch(r"\|([\d.]+)\|", part):
            at += float(pause[1]) * 1000
            continue
        filler = {"filler": True} if part.lower().strip(".,") in FILLERS else {}
        words.append({"kind": "word", "start": at, "end": at + 250, "data": {"text": part, "speaker": speaker} | filler})
        at += 300
    return words


def told(text: str) -> list[tuple[str, str, bool]]:
    words = talk(text)
    return [(s.kind, " ".join(w["data"]["text"] for w in words[s.first : s.stop]), s.sure) for s in slips(words)]


def test_a_habit_stands_by_itself():
    words = talk("You know, it was, you know, late. You know him. It was like, you know.")
    assert [(s.first, s.stop) for s in habits(words, "you know")] == [(0, 2), (4, 6), (13, 15)] and habits(words, "like") == []


def test_fillers_and_the_little_words_said_twice():
    assert told("So, um, the the gate was, uh, open.") == [("filler", "um,", True), ("stutter", "the", True), ("filler", "uh,", True)]


@pytest.mark.parametrize(
    "broken, whole",
    [
        ("Today I want to talk about.", "|0.9| Today I want to show you how to bake bread."),
        ("If you water it too much, the leaves will.", "|0.8| If you water it too much, the leaves will turn yellow."),
        ("The bell tells me when", "the bell tells me when the bread is done."),
        ("We went up to the rest.", "|0.7| We went up to the restaurant on the hill."),
        ("My name is Nora, and I.", "|0.7| My name is Nora, and I mend clocks."),
    ],
)
def test_a_start_that_broke_off_is_sure(broken, whole):
    assert told(f"Hello there. {broken} {whole}") == [("start", broken, True)]


def test_a_small_word_that_ends_one_thought_and_begins_the_next_is_a_question():
    assert told("If the cook wants to see you, you go. I, I say so.") == [("stutter", "you,", False), ("stutter", "I,", True)]


@pytest.mark.parametrize("text", ["And then I I've started.", "I, I'm not from here.", "So it it's closed now.", "They they'd all gone home.", "There there's one more.", "It was green, which which is odd.", "Take these these two cups.", "It is as as cold as ice."])
def test_a_word_before_its_own_short_form_and_more_small_words_are_said_twice(text):
    assert [(kind, sure) for kind, _, sure in told(text)] == [("stutter", True)]


@pytest.mark.parametrize("text", ["I told you you're late.", "If you want it, it's yours.", "We know that that's true.", "What he does he's good at.", "Do not worry about it. Um, it's solid.", "If you want to do it, um, it's yours."])
def test_a_short_form_that_begins_something_new_is_none(text):
    assert [kind for kind, *_ in told(text) if kind != "filler"] == []


@pytest.mark.parametrize("text", ["When you get there there's a little bridge.", "If you want it it's yours.", "We were moved by it it's true.", "So do I I'm afraid.",
                                  "What it was was a mistake.", "All he wanted to know is is that so.", "I asked her her name."])
def test_where_the_words_before_may_end_a_thought_it_is_asked(text):
    assert [(kind, sure) for kind, _, sure in told(text)] == [("stutter", False)]


@pytest.mark.parametrize("text", ["As long as we we're together it works.", "I think it it's open.", "We hope that there there's room.", "And it it it's still wet.", "Her sister said she she'd come.", "What a day. It was was cold.", "And her her brother came."])
def test_where_they_cannot_it_is_sure(text):
    assert [(kind, sure) for kind, _, sure in told(text)] in ([("stutter", True)], [("stutter", True)] * 2)


@pytest.mark.parametrize("text", ["They live on, on the hill.", "And now that it, it seems to work.", "He said this, this, this is mine.", "So you, you go home."])
def test_a_small_word_that_can_only_begin_something_is_a_slip_in_spite_of_its_comma(text):
    found = told(text)
    assert found and all(sure for *_, sure in found)


def test_words_said_three_times_while_looking_for_the_next_one_are_slips():
    assert [s[2] for s in told("They grow when your when your when your garden is wet.")] == [True, True]


@pytest.mark.parametrize("text", ["And everybody, you don't. |0.8| And you don't have to pay for it.", "If you have any questions, you can. |0.8| If you're cold, call me."])
def test_an_end_that_hangs_in_the_air_is_asked_about(text):
    assert [(kind, sure) for kind, _, sure in told(text)] == [("start", False)]


@pytest.mark.parametrize("text", ["So the old bridge was. |0.8| So was the old mill, and it was fine.", "We went there. |0.8| We liked it there, and we stayed.", "Two people test every wheel. |0.8| Two people, every wheel, every night.", "Do you know him? |0.8| You know him from school."])
def test_an_end_that_only_sounds_like_the_next_is_none(text):
    assert told(text) == []


def test_an_earlier_take_in_other_words_is_asked_about_and_the_slips_in_it_go():
    found = told("Last night we lost 300 boxes that, um, that had the blue ribbon. |1| Last night we lost 300 of our boxes, all with a blue ribbon on it.")
    assert ("take", "Last night we lost 300 boxes that, um, that had the blue ribbon.", False) in found and ("start", "that, um,", True) in found or ("stutter", "that, um,", True) in found
    assert told("Last night we lost 300 boxes of fruit. |1| Last night we lost a friend, and nobody slept.") == []


def test_a_word_that_goes_on_and_on_is_no_question():
    assert told("Here we are going going going going going on.") == [] and told("He was running running home.") == [("stutter", "running", False)]


def test_an_excuse_about_something_else_is_no_new_take():
    assert not any(s[2] for s in told("We play. You are right. Sorry, you had no number, that was very odd. We play another game where you get one."))


def test_what_is_said_again_after_a_filler_goes_with_it():
    assert told("They had, um, had rented it. Press the, uh, press the key.") == [
        ("stutter", "had, um,", True), ("filler", "um,", True), ("start", "Press the, uh,", True), ("filler", "uh,", True)]  # fmt: skip


def test_small_words_of_other_languages_said_twice():
    assert told("Vamos a hablar de de la casa.") == [("stutter", "de", True)] and told("Das ist ein ein Haus.") == [("stutter", "ein", True)]
    assert told("Vous vous levez tôt, et die die es wissen.") == []


def test_a_word_said_twice_in_one_breath_is_a_question_unless_people_mean_it():
    assert told("She went went home. It was really really cold, and far far away.") == [("stutter", "went", False)]


def test_what_comes_before_a_word_of_regret_goes_with_it():
    first = "My name is Nora, and I mend clocks. |1| Sorry, let me start again."
    assert told(f"{first} |1| My name is Nora, and I mend old clocks.") == [("take", first.replace("|1| ", ""), True)]


def test_what_comes_after_a_word_of_regret_stays():
    assert all(s[1].endswith("time.") for s in told("You type equals. |1| Sorry, one more time. |1| So in this field, you type equals trim."))


def test_three_takes_leave_the_last():
    assert told("This lamp is the |0.6| This lamp is the best |0.7| This lamp is the best one I had.") == [("start", "This lamp is the", True), ("start", "This lamp is the best", True)]


@pytest.mark.parametrize(
    "text",
    [
        "We need light. |0.8| We need water. |0.8| We need time.",
        "You get up, you stretch, you drink some water. |1| You get up, you stretch, and the day begins.",
        "I know that that is odd. She had had enough. It is very, very old.",
        "No, no, no. Listen, listen. It went on and on and on and on.",
        "Nobody saw it. |0.9| Nobody saw it.",
        "What is a good soup? |0.8| A good soup is a hot one.",
        "Slice it thin, as thin as you can.",
        "Six over twelve, and six over twelve is a half.",
        "But try it. |1| Try it for a month.",
        "That is who we are. |1| That is what we do.",
        "The light was on. |1| The light was still on at noon.",
        "I know where you went and I know where you slept.",
        "Is it a goat or is it a sheep?",
        "There is no boat because there is no boatman.",
        "Three and one is four. And four and one is five.",
        "A day to be born, and a day to die. |0.7| A day to plant, and a day to dig.",
        "What do we need to do? We need to sleep more.",
        "Nobody saw the goat and neither did I. |0.8| And so we went home.",
        "Let me start with a word about my aunt. Hold on to your coats. Sorry for the noise.",
    ],
)
def test_who_repeats_himself_on_purpose_loses_nothing(text):
    assert told(text) == []


def test_a_whole_sentence_said_twice_is_a_question():
    assert told("Breathe in and hold it. |0.4| Breathe in and hold it.") == [("take", "Breathe in and hold it.", False)]


def test_a_remark_to_himself_that_repeats_nothing_is_a_question():
    assert told("The lid goes here. |1.2| Sorry, one more time. |1.2| Turn it to the left.") == [("remark", "Sorry, one more time.", False)]


@pytest.mark.parametrize(
    "text, words",
    [
        ("See how small you have to be to be carried.", "to be"),
        ("See how small you have to be |0.9| to be carried.", "to be"),
        ("What you see is what you see.", "What you see is"),
        ("I know where you went and |0.8| I know where you slept.", "I know where you went and"),
        ("I hope we can, I hope we can.", "I hope we can,"),
        ("He said that the cow the cow was his.", "the cow"),
    ],
)
def test_words_that_may_well_be_meant_are_a_question(text, words):
    assert told(text) == [("start", words, False)]


@pytest.mark.parametrize("remark", ["No, wait, wrong.", "Can I start that again?"])
def test_more_ways_to_say_that_it_went_wrong(remark):
    first = f"The old mill is open on Monday. |1| {remark}"
    assert told(f"{first} |1| The old mill is open on Sunday.") == [("take", first.replace("|1| ", ""), True)]


@pytest.mark.parametrize("more", ["at night. |1| Where was I?", "in the, no."])
def test_a_take_that_comes_again_after_something_else_is_a_question(more):
    first = f"Our small lamp finds every single book you have lost {more}"
    assert told(f"{first} |1| Our small lamp finds every single book you have lost in a minute.") == [("take", first.replace("|1| ", ""), False)]


def test_two_people_saying_the_same_are_no_slip():
    assert slips(talk("I want to go to the") + [w | {"start": w["start"] + 3000, "end": w["end"] + 3000} for w in talk("I want to go to the sea", "V2")]) == []
