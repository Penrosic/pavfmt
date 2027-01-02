import pytest

from pavfmt import captions
from pavfmt.core import Event


def spoken(text, conf, language="en", step=300):
    """One sentence, its words said one after the other. `conf` names the unsure ones."""
    texts = text.split()
    words = [Event("voice", "word", i * step, (i + 1) * step - 50, conf.get(t.strip(".,"), 1.0), 20, data={"text": t, "speaker": "V1"}) for i, t in enumerate(texts)]
    line = {"text": ("" if language == "zh" else " ").join(texts), "speaker": "V1", "language": language}
    return [Event("voice", "speech", 0, words[-1].end, data=line), *words]


def shown(*texts, role="caption", length=1200, y=700):
    return [Event("text", "text", i * length, (i + 1) * length, data={"text": t, "role": role, "box": [100, y, 300, 40], "height": 40}) for i, t in enumerate(texts)]


def told(events):
    return next(e.data["text"] for e in events if e.kind == "speech"), {e.data["heard"]: e.data["text"] for e in events if "heard" in e.data}


def test_a_misheard_name_is_spelled_as_shown():
    events = spoken("We asked kettle bee about it, twice.", {"kettle": 0.6, "bee": 0.5}) + shown("WE ASKED KETTLEBY", "ABOUT IT TWICE")
    found = captions.correct(events)
    assert told(found) == ("We asked kettleby about it, twice.", {"kettle bee": "kettleby"})
    name = next(e for e in found if "heard" in e.data)
    assert (name.start, name.end, name.data["speaker"]) == (600, 1150, "V1")


@pytest.mark.parametrize("caption, right", [("HESAID HISLINE WRONG", "he said his line wrong"), ("HESAID HISLINE", "he said his line rung")])
def test_words_that_a_caption_writes_without_their_space_stay_as_they_were_heard(caption, right):
    events = spoken("And we asked Nora, he said his line rung.", {"rung": 0.5, "his": 0.6, "he": 0.6}) + shown("AND WE ASKED NORA", caption)
    assert told(captions.correct(events))[0] == f"And we asked Nora, {right}."


def test_a_mended_line_keeps_its_own_words_when_the_next_begins_at_its_end():
    first, second = spoken("We asked kettle bee about it, twice.", {"kettle": 0.6, "bee": 0.5}), spoken("Then it rained.", {})
    for e in second:
        e.start, e.end = e.start + first[0].end - 0.0004, e.end + first[0].end
    lines = [e.data["text"] for e in captions.correct([*first, *second, *shown("WE ASKED KETTLEBY", "ABOUT IT TWICE")]) if e.kind == "speech"]
    assert lines == ["We asked kettleby about it, twice.", "Then it rained."]


def test_names_that_sound_the_same_are_spelled_as_shown():
    events = spoken("The leader Toya Brennik beat the OCRI Party again.", {"Brennik": 0.7, "OCRI": 0.8}) + shown("The leader Toja Brennik", "beat the UKRE party again")
    assert told(captions.correct(events))[1] == {"Toya": "Toja", "OCRI": "UKRE"}


def test_a_song_in_chinese_takes_the_characters_shown():
    heard = "院 子 里 的 猫 爱 晒 台 羊, 下 午 他 就 水 着 了。"
    events = spoken(heard, {"台": 0.5, "羊": 0.5, "他": 0.6, "水": 0.5}, "zh") + shown("院子里的猫爱晒太阳", "下午它就睡着了", length=2400)
    line, changed = told(captions.correct(events))
    assert line == "院子里的猫爱晒太阳,下午它就睡着了。" and len(changed) == 4


def test_hindi_keeps_its_vowel_signs():
    events = spoken("नदी केपासमे, नाव है।", {"केपासमे": 0.3}, "hi") + shown("नदी के पास नाव है")
    assert told(captions.correct(events)) == ("नदी के पास, नाव है।", {"केपासमे,": "पास,"})


def test_a_word_the_caption_confirms_is_no_longer_in_doubt():
    events = spoken("Now cut to it.", {"cut": 0.3}) + shown("now cut to it")
    events[2].data["doubt"] = True
    assert "doubt" not in captions.correct(events)[2].data


@pytest.mark.parametrize(
    "text, conf, language, lines",
    [
        ("Most people edit the picture first.", {"edit": 0.6}, "en", ["Casi todos editan", "la imagen primero"]),  # translated
        ("So we actually had to go home early.", {"actually": 0.6}, "en", ["we had to go", "home"]),  # shortened
        ("I am going to buy a house now.", {"house": 0.6}, "en", ["I am going to", "buy a flat now"]),  # another word
        ("It took 15 days to get there.", {"15": 0.6}, "en", ["It took fifty", "days to get there"]),  # a number
        ("We like the gardening club a lot.", {"gardening": 0.6}, "en", ["We like the", "gard club a lot"]),  # cut short
        ("我 们 明 天 早 上 去 海 边 玩。", {}, "zh", ["他们后天早上去", "海边逛"]),  # other words of the same length, all heard well
    ],
)
def test_captions_that_say_something_else_change_nothing(text, conf, language, lines):
    events = spoken(text, conf, language) + shown(*lines)
    line = events[0].data["text"]
    assert told(captions.correct(events)) == (line, {})


def test_a_title_in_the_place_of_the_captions_is_one_of_them():
    events = spoken("The lumen fox team works with quill on dish today.", {"lumen": 0.5, "quill": 0.5}, step=400)
    texts = shown("The Lumenvox team", "works with Quillandash today", length=1800)
    texts[1].data["role"] = "title"
    assert told(captions.correct(events + texts))[1] == {"lumen fox": "Lumenvox", "quill on dish": "Quillandash"}
    texts[1].data["box"] = [100, 100, 300, 40]
    assert told(captions.correct(spoken("The lumen fox team works with quill on dish today.", {"lumen": 0.5, "quill": 0.5}, step=400) + texts))[1] == {"lumen fox": "Lumenvox"}
