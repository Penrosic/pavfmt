from types import SimpleNamespace

import numpy as np
import pytest

from pavfmt import names, voices
from pavfmt.core import Event


def shot(start, end, *people, size="close-up", **more):
    return Event("picture", "shot", start, end, data={"faces": len(people), "people": [{"person": p} for p in people], "size": size} | more)


def text(start, end, line, role="label", x=60, y=600, height=20):
    return Event("text", "text", start, end, data={"text": line, "role": role, "box": [x, y, 12 * len(line), height], "height": height})


def said(start, end, line, speaker="V1"):
    parts = line.split()
    step = (end - start) / len(parts)
    data = {"speaker": speaker, "language": "en"}
    words = [Event("voice", "word", start + i * step, start + (i + 1) * step - 20, data={"text": w, "speaker": speaker, "pitch": 1.0}) for i, w in enumerate(parts)]
    return [Event("voice", "speech", start, words[-1].end, data=data | {"text": line, "wpm": 100, "tone": "flat"}), *words]


def job(*events, sound=None):
    flat = [e for x in events for e in (x if isinstance(x, list) else [x])]
    made = SimpleNamespace(events=flat, mono16=sound)
    made.of = lambda *kinds: sorted((e for e in made.events if e.kind in kinds), key=lambda e: e.start)
    return made


def told(made):
    names.run(made)
    return {e.data["name"]: (e.data["sure"], e.data.get("person"), e.data.get("speaker")) for e in made.of("name")}


def signs(made, name):
    return [s["sign"] for e in made.of("name") if e.data["name"] == name for s in e.data["signs"]]


@pytest.mark.parametrize("line", ["Odila Fenn", "MARTA QUELL", "Rob McTavern", "Zoë Farnaby", "Pieter van Oost", "J. K. Ostrander", "Lena Hale-Morrow"])
def test_lines_that_can_be_a_name(line):
    assert names.is_name(line)


@pytest.mark.parametrize(
    "line", ["Lantern Street Club", "Family Tree", "MORNING ROUTINE", "The Open Cookbook", "Milo Finch Park", "Somebody sings", "Step One", "ABC", "Dance with us", "KL 77", "HILL & DALE", "marta quell", "Q uell", "Story Show"]
)
def test_lines_that_are_no_name(line):
    assert not names.is_name(line)


def test_a_name_plate_belongs_to_the_only_face_it_comes_and_goes_with():
    made = job(shot(0, 5000, 1), shot(5000, 9000), text(400, 4800, "MARTA QUELL", height=23), text(400, 4800, "BRINDLE CLIENT", y=626), said(300, 4900, "I have always liked the sea."))
    assert told(made) == {"MARTA QUELL": (True, 1, "V1")}
    assert made.of("name")[0].data["about"] == "BRINDLE CLIENT" and signs(made, "MARTA QUELL") == ["plate", "role", "talks"]


def test_plates_of_one_style_speak_for_each_other():
    made = job(shot(0, 2000, 1), shot(2000, 4000, 2), text(0, 2000, "Ada Berg"), text(2000, 4000, "Tom Lund"))
    assert told(made) == {"Ada Berg": (True, 1, None), "Tom Lund": (True, 2, None)}


def test_one_plate_alone_names_nobody():
    assert told(job(shot(0, 2000, 1), text(0, 2000, "Ada Berg"))) == {}


def test_large_lines_over_several_faces_may_be_headings():
    made = job(shot(0, 2000, 1), shot(2000, 4000, 2), text(0, 2000, "Hard Truth", "title"), text(2000, 4000, "Deep Focus", "title"))
    assert told(made) == {}


def test_a_show_that_puts_its_title_beside_its_host_again_names_nobody():
    made = job(shot(0, 3000, 1), shot(3000, 6000), shot(6000, 9000, 1), text(0, 2900, "Hard Truth"), text(6000, 8900, "Hard Truth"))
    assert told(made) == {}


@pytest.mark.parametrize(
    "events",
    [
        [shot(0, 2000, 1, 2), text(0, 2000, "Ada Berg")],  # two faces
        [shot(0, 2000), text(0, 2000, "Ada Berg")],  # none
        [shot(0, 2000, 1), shot(2000, 4000, 2), text(0, 4000, "Ada Berg")],  # it stays when the face changes
        [shot(0, 2000, 1), shot(2000, 4000), text(0, 4000, "Ada Berg")],  # it stays when the face goes
        [shot(0, 2000, 1), text(0, 2000, "Ada Berg", role="scene")],  # a sign in the street
        [shot(0, 2000, 1), text(0, 2000, "Ada Berg", role="mark")],  # a watermark
        [shot(0, 2000, 1, size="long shot"), text(0, 2000, "Ada Berg")],  # somebody far away
        [shot(0, 2000, 1), text(0, 2000, "Ada Berg"), *(text(0, 2000, f"line {i}", y=100 + 40 * i) for i in range(6))],  # a page
        [shot(0, 2000, 1), text(0, 2000, "Ada Berg"), text(0, 2000, "Tom Lund", y=300)],  # two names for one face
        [shot(0, 2000, 1), shot(2000, 4000, 2), text(0, 1900, "Ada Berg"), text(2100, 4000, "Ada Berg")],  # one name for two faces
    ],
)
def test_no_name_is_told(events):
    assert told(job(*events)) == {}


def test_who_says_his_name_has_it():
    made = job(shot(0, 4000, 5), shot(4000, 9000), said(200, 1300, "Hi, I'm Odette."), said(4200, 8000, "This is how it works."))
    assert told(made) == {"Odette": (True, 5, "V1")}
    assert told(job(said(0, 1000, "My name is Tom Lund, and I paint."))) == {"Tom Lund": (True, None, "V1")}


@pytest.mark.parametrize("line", ["Hi, I'm American.", "I'm part of the team.", "I am the painter.", "This is Brindle Cloud.", "Hello, I'm Brindle Studio."])
def test_who_says_something_else_about_himself_has_no_name(line):
    assert told(job(said(0, 1000, line))) == {}


def test_an_unusual_introduction_is_only_a_maybe():
    assert told(job(said(0, 1000, "I'm Odette, a student."))) == {"Odette": (False, None, "V1")}


@pytest.mark.parametrize("line", ["Hi, I'm Dr. Anna Fenn.", "Hello, I'm Dr Anna Fenn.", "My name is Prof. Anna Fenn, and I paint."])
def test_a_title_is_no_name_and_the_name_comes_after_it(line):
    assert told(job(said(0, 1500, line))) == {"Anna Fenn": (True, None, "V1")}


@pytest.mark.parametrize("line", ["She said, hi, I'm Anna Fenn.", "And he goes: my name is Anna Fenn.", "He was like I'm Anna Fenn."])
def test_a_quoted_greeting_names_nobody(line):
    assert told(job(said(0, 1500, line))) == {}


def test_a_name_may_begin_like_a_title():
    assert told(job(said(0, 1500, "Hi, I'm Cora St. Clair."))) == {"Cora St. Clair": (True, None, "V1")}
    assert told(job(said(0, 1500, "Hi, I'm Drew."))) == {"Drew": (True, None, "V1")}
    assert told(job(said(0, 1500, "Hi, I'm Dr."))) == {}


@pytest.mark.parametrize("people", ["Swedish", "Brazilian", "Polish", "Catholic", "Buddhist", "Sri Lankan", "Welsh", "Tamil", "Sikh", "Roman Catholic", "Swahili", "Thai"])
def test_a_people_a_language_and_a_faith_are_no_name(people):
    assert told(job(said(0, 1000, f"Hi, I'm {people}."))) == {}


def test_a_word_that_ends_like_a_people_or_a_leaning_is_only_a_maybe():
    assert told(job(said(0, 1000, "Hi, I'm Zorbian."))) == {"Zorbian": (False, None, "V1")}
    assert told(job(said(0, 1000, "Hi, I'm Adrian Fenn."))) == {"Adrian Fenn": (True, None, "V1")}
    assert told(job(said(0, 1000, "My name is Adrian."))) == {"Adrian": (True, None, "V1")}


def test_thanks_with_a_title_count():
    made = job(shot(0, 3000), said(100, 2900, "Thank you, Dr. Berg.", "V2"), shot(3000, 6000, 1), text(3000, 6000, "Ada Berg"), said(3100, 5900, "It was a pleasure."))
    assert told(made) == {"Ada Berg": (True, 1, "V1")} and "called" in signs(made, "Ada Berg")


def test_nobody_thanks_himself():
    plate = shot(0, 3000, 1), text(0, 3000, "Ada Berg")
    made = job(*plate, said(100, 2900, "Thanks, Ada."), shot(3000, 6000), said(3100, 5000, "It was a pleasure.", "V2"))
    assert told(made) == {}
    made = job(shot(0, 3000), said(100, 2900, "Thank you, Ada.", "V2"), shot(3000, 6000, 1), text(3000, 6000, "Ada Berg"), said(3100, 5900, "It was a pleasure."))
    assert told(made) == {"Ada Berg": (True, 1, "V1")} and "called" in signs(made, "Ada Berg")


def vox_pop(voice_of, monkeypatch):
    """Four people, one sentence each, all heard as one voice. `voice_of` gives the fingerprint of each."""
    sound = np.repeat([float(v) for v in voice_of], 2 * 16000).astype(np.float32)
    marks = np.eye(4) * 0.9 + 0.1
    monkeypatch.setattr(voices, "Fingerprint", lambda: lambda clip: marks[int(clip[len(clip) // 2])] / np.linalg.norm(marks[int(clip[len(clip) // 2])]))
    lines = ["Because my garden is dry.", "Because I like the rain.", "Come and see it today.", "Because the river is low."]
    made = job(*(shot(2000 * i, 2000 * i + 2000, i + 1) for i in range(4)), *(said(2000 * i + 100, 2000 * i + 1950, line) for i, line in enumerate(lines)), sound=sound)
    names.part(made, names.alone(made.of("shot")))
    return made


def test_every_face_that_says_its_own_sentence_gets_its_own_voice(monkeypatch):
    made = vox_pop((0, 1, 2, 0), monkeypatch)
    assert [e.data["speaker"] for e in made.of("speech")] == ["V1", "V2", "V3", "V1"]
    assert {w.data["speaker"] for w in made.of("word") if 2000 < w.start < 4000} == {"V2"}
    assert not any("pitch" in w.data for w in made.of("word")) and not any("tone" in e.data for e in made.of("speech"))


def test_a_narrator_over_many_faces_stays_one_voice(monkeypatch):
    assert {e.data["speaker"] for e in vox_pop((0, 0, 0, 0), monkeypatch).of("speech")} == {"V1"}


def test_a_line_shared_by_two_faces_is_cut_between_them():
    spans = [names.Span(0, 1000, 1, False), names.Span(1000, 2000, 2, False)]
    line = said(400, 1600, "lemon pancakes")
    assert [(p.person, [w.data["text"] for w in p.words]) for p in names.cut(line[1:], spans)] == [(1, ["lemon"]), (2, ["pancakes"])]
    line[2].start = 800  # a word that runs over the cut: somebody goes on talking over the next picture
    assert [p.person for p in names.cut(line[1:], spans)] == [0]


def test_a_line_without_words_of_its_own_loses_no_names():
    assert names.cut([], []) == []
    lines = [said(1000 * i, 1000 * i + 900, "It rains again.") for i in range(3)]
    made = job(shot(0, 2000, 1), shot(2000, 3000), text(0, 2000, "Ada Berg"), text(0, 2000, "Head chef", y=624), *lines[:2], lines[2][0])  # its only word went to the line before
    assert list(told(made)) == ["Ada Berg"]


def shouted(*shots):
    made = job(*shots, said(0, 2900, "Who let the dog in here?"), said(3000, 3900, "It was", "V2"), said(4000, 4900, "the postman.", "V3"))
    for e in made.of("speech"):
        if e.data["speaker"] == "V3":
            e.data["maybe"] = "V2"
    names.run(made)
    return [(e.data["speaker"], e.data["text"]) for e in made.of("speech")], {w.data["speaker"] for w in made.of("word")}, any("maybe" in e.data for e in made.of("speech"))


def test_a_voice_that_may_be_another_one_is_that_one():
    lines = [("V1", "Who let the dog in here?"), ("V2", "It was the postman.")]
    assert shouted() == (lines, {"V1", "V2"}, False)  # no faces to ask
    assert shouted(shot(0, 3000, 1), shot(3000, 5000, 2)) == (lines, {"V1", "V2"}, False)  # one face for both


def test_a_voice_with_a_face_of_its_own_stays():
    assert shouted(shot(0, 2950, 1), shot(2950, 3950, 2), shot(3950, 5000, 3)) == ([("V1", "Who let the dog in here?"), ("V2", "It was"), ("V3", "the postman.")], {"V1", "V2", "V3"}, False)


def test_only_lines_that_two_voices_were_heard_in_are_joined():
    made = job(said(0, 900, "First we cut the"), said(1000, 1900, "bread in half and"), said(2000, 2900, "then we wait", "V2"), said(3000, 3900, "for a bit", "V3"), said(4000, 4900, "or go", "V2"), said(5000, 5900, "for a walk", "V2"))
    next(e for e in made.of("speech") if e.data["speaker"] == "V3").data["maybe"] = "V2"
    names.run(made)
    assert [e.data["text"] for e in made.of("speech")] == ["First we cut the", "bread in half and", "then we wait for a bit or go", "for a walk"]
