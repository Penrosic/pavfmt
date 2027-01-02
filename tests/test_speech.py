import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from pavfmt import hearing, languages, models, prosody, speech, voices
from pavfmt.speech import Word

RATE = 16000


def words(*rows):
    return [Word(text, start, end, prob) for text, start, end, prob in rows]


def test_lines_follow_punctuation_speakers_and_silence():
    line = words(("Dr.", 0, 0.2, 1), ("Lee", 0.2, 0.5, 1), ("left.", 0.5, 0.9, 1), ("Then", 1.0, 1.2, 1), ("quiet", 2.4, 2.8, 1), ("Yes", 2.9, 3.1, 1))
    line[-1].speaker = 1
    assert [" ".join(w.text for w in s) for s in speech.sentences(line)] == ["Dr. Lee left.", "Then", "quiet", "Yes"]


def test_words_without_a_voice_are_dropped_or_doubted():
    chance = np.ones(200)
    chance[31:] = 0.05  # the voice stops at about 1 s
    heard = words(("really", 0.2, 0.6, 0.9), ("um,", 0.6, 0.8, 0.9), *[("quick,", 1.2 + i / 4, 1.4 + i / 4, 0.9) for i in range(6)])
    kept = speech.backed(heard, chance)
    assert [w.text for w in kept] == ["really", "um,"] and kept[1].data == {"filler": True}
    lone = speech.backed(words(("yes", 0.2, 0.6, 0.9), ("maybe", 3, 3.3, 0.8)), chance)
    assert [w.data for w in lone] == [{}, {"doubt": True}]


@pytest.mark.parametrize("language, marked", (("en", ["um", "er"]), ("de", ["ähm"])))
def test_what_is_a_word_elsewhere_is_no_filler_there(language, marked):
    said = [Word(text, i / 2, i / 2 + 0.4, 0.9, language=language) for i, text in enumerate(("um", "acht", "er", *(["ähm"] if language == "de" else [])))]
    assert [w.text for w in speech.backed(said, np.ones(200)) if "filler" in w.data] == marked


def test_a_lone_word_in_another_script_than_its_language_is_no_word():
    chance = np.ones(200)
    thump = words(("うん。", 0.2, 0.6, 0.64))
    assert speech.backed(thump, chance) == []
    assert [w.data for w in speech.backed(words(("Hi", 0.2, 0.6, 0.9)), chance)] == [{}]
    name = words(("My", 0.2, 0.4, 0.9), ("name", 0.4, 0.6, 0.9), ("is", 0.6, 0.8, 0.9), ("小明。", 0.8, 1.2, 0.9))
    assert len(speech.backed(name, chance)) == 4


def voiced(length, *spans):
    chance = np.zeros(int(length * RATE / speech.STEP) + 1)
    for a, b in spans:
        chance[int(a * RATE / speech.STEP) : int(b * RATE / speech.STEP) + 1] = 0.95
    return chance


def test_a_word_does_not_reach_over_a_silence():
    chance = voiced(10, (0.1, 1), (3, 3.6), (6, 7))
    said = words(("before", 0.2, 0.9, 1), ("slide", 1.9, 3.1, 1), ("in", 3.1, 3.5, 1), ("time", 6.1, 8.2, 1))
    speech.to_voice(said, chance)
    assert [(round(w.start, 1), round(w.end, 1)) for w in said] == [(0.2, 0.9), (3, 3.1), (3.1, 3.5), (6.1, 7)]


def test_a_number_lasts_as_long_as_it_is_said_and_a_word_keeps_its_times():
    chance = voiced(10, (1, 3.5), (5, 7))
    said = words(("about", 1, 1.3, 1), ("$2,450", 2.3, 2.9, 1), ("or", 2.9, 3.4, 1), ("17%", 5, 5.6, 1), ("then", 8, 8.3, 1))
    speech.to_voice(said, chance)
    assert [(round(w.start, 1), round(w.end, 1)) for w in said] == [(1, 1.3), (1.3, 2.9), (2.9, 3.4), (5, 7), (8, 8.3)]
    plain = words(("about", 1, 1.3, 1), ("them", 2.3, 2.9, 1))
    speech.to_voice(plain, chance)
    assert [(w.start, w.end) for w in plain] == [(1, 1.3), (2.3, 2.9)]


def test_real_repeats_are_kept():
    assert speech.stuck("no no no we said no".split()) == set()
    assert speech.stuck("go to go to go to go to sleep".split()) == set(range(8))
    chance = np.ones(200)
    assert len(speech.backed(words(*[("go", i / 2, i / 2 + 0.3, 0.9) for i in range(6)]), chance)) == 6


def test_long_sound_is_cut_where_nobody_speaks():
    chance = np.ones(round(100 * RATE / speech.STEP))
    for quiet in (20, 47, 71):
        chance[round(quiet * 31.25) : round((quiet + 1) * 31.25)] = 0
    parts = speech.chunks(chance, 100)
    assert [round(a) for a, _ in parts[1:]] == [20, 48, 72] and parts[0][0] == 0 and parts[-1][1] == 100
    assert speech.chunks(chance[:900], 28.8) == [(0, 28.8)]


def test_voice_like_sound_without_words_is_reported():
    chance = np.zeros(200)
    chance[10:40] = chance[100:130] = 0.9
    found = speech.unworded(words(("hello", 0.3, 1.3, 1)), chance, [])
    assert len(found) == 1 and abs(found[0][0] - 3.2) < 0.05


def test_a_voice_whose_words_were_not_made_out_is_a_gap_at_its_own_time(monkeypatch):
    monkeypatch.setattr(speech, "hold", lambda *_: None)
    job = SimpleNamespace(events=[], warnings=[], absent=[], media=SimpleNamespace(offset=0))
    talk = speech.Talk(np.zeros(10 * RATE, np.float32), chance := voiced(10, (1, 2), (4, 5.5), (7, 7.3)))
    said = speech.settle(job, talk, chance, words(("Hello", 1, 1.9, 1)), {})
    assert [w.text for w in said] == ["Hello"] and job.absent == []
    assert [(e.track, e.kind, round(e.start, -2), round(e.end, -2)) for e in job.events] == [("voice", "gap", 4000, 5500)]  # a third of a second may be a hum


def test_a_shout_over_loud_music_is_read_by_itself_and_believed_only_when_sure(monkeypatch):
    names = ["Speech", "Shout", "Music"]
    monkeypatch.setattr(hearing, "names", lambda: names)
    scores, starts = np.zeros((18, 3)), np.arange(18.0)
    scores[2:4, 0], scores[10:13, 1], scores[15, 0] = 0.9, 0.6, 0.3
    chance = voiced(20, (2, 5))
    spans = speech.unheard(chance, starts, scores)
    assert spans == [(11, 14)]  # what the detector hears itself needs no help, and a faint likeness is none
    assert speech.unheard(voiced(20, (2, 5), (9, 10.5), (12, 15)), starts, scores) == []  # somebody pauses in the middle of the namer's three seconds
    sound = np.arange(20 * RATE, dtype=np.float32)
    plain, talk = speech.Talk(sound, chance), speech.Talk(sound, chance, more=spans)
    assert talk.parts[:-1] == plain.parts and (talk.clip(*plain.parts[0]) == plain.clip(*plain.parts[0])).all()  # the rest is read as if there were no shout
    a, b = talk.parts[-1]
    assert abs(talk.clip(a, b)[0] / RATE - 10.5) < 0.05 and abs(b - a - 4) < 0.1 and abs(talk.when(a + 1) - 11.5) < 0.05
    monkeypatch.setattr(speech, "hold", lambda *_: None)
    for sure, kept, gaps in ((0.9, 3, 0), (0.55, 1, 1)):
        job = SimpleNamespace(events=[], warnings=[], absent=[], media=SimpleNamespace(offset=0))
        said = speech.settle(job, talk, chance, words(("Well", 2.1, 4.9, 1), ("Look", a + 1, a + 1.5, sure), ("out!", a + 1.5, a + 2, sure)), {})
        assert len(said) == kept and [(e.kind, e.start) for e in job.events] == [("gap", 11000)] * gaps


def test_voices_group_by_likeness_and_length():
    alike = np.array([[1, 0.86, 0.2], [0.86, 1, 0.15], [0.2, 0.15, 1]])
    same = lambda local: voices.group(voices.same_voice(alike, np.array([3.0, 3, 3]), np.zeros(3), np.array(local), np.full(3, 0.9)))
    a, b, c = same([0, 0, 1])
    assert a == b != c
    a, b, c = same([0, 0, 0])
    assert a == b != c


def test_stress_is_measured_against_the_speaker():
    t = np.arange(4 * RATE) / RATE
    said = [Word("word", i * 0.4, i * 0.4 + 0.35, 1) for i in range(9)]
    loud = (t >= 1.6) & (t < 1.95)
    pitch = np.where(loud, 260, 180) * (1 + 0.01 * np.sin(2 * np.pi * 3 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / RATE
    sound = sum(np.sin(k * phase) / k for k in range(1, 9)) * np.where(loud, 0.16, 0.06)
    usual = prosody.describe(said, prosody.Curve(sound.astype(np.float32), [(0, 4)]))
    assert [i for i, w in enumerate(said) if w.data.get("stressed")] == [4]
    assert abs(said[4].data["pitch"] - 6.4) < 0.7 and abs(said[4].data["level"] - 8.5) < 1
    assert usual.keys() == {0} and abs(usual[0] - 180) < 3
    shout = sum(np.sin(2 * np.pi * 360 * k * t) / k for k in range(1, 9)).astype(np.float32) * 0.1
    assert prosody.describe([Word("word", i * 0.4, i * 0.4 + 0.35, 1) for i in range(9)], prosody.Curve(shout, [(0, 4)])) == {}
    assert prosody.describe(said[:3], prosody.Curve(sound.astype(np.float32), [(0, 4)])) == {}  # three words are too few to know a voice by


@pytest.mark.parametrize("word, count", [("literally", 4), ("cake", 1), ("table", 2), ("wanted", 2), ("moved", 1), ("I'm", 1), ("नमस्ते", 1)])
def test_syllables(word, count):
    assert prosody.syllables(word) == count


@pytest.mark.parametrize(
    "text, read",
    [("$900.", "nine hundred dollars"), ("2026", "twenty twenty six"), ("2005,", "two thousand five"), ("1,250", "one thousand two hundred fifty"), ("3.5%", "three point five percent"), ("B2B", None)],
)
def test_numbers_as_read(text, read):
    assert prosody.said(text) == read


def test_the_coin_is_said_after_the_million():
    line = words(("$300", 0, 0.3, 1), ("million,", 0.3, 0.6, 1), ("50", 0.7, 0.9, 1), ("each", 0.9, 1.1, 1))
    prosody.read_numbers(line)
    assert [w.data.get("said") for w in line] == ["three hundred", "million dollars", "fifty", None]


def test_words_without_times_take_them_from_the_guide():
    voice = np.arange(0, 4, 0.032)
    guide = [("हमने", 0.5, 0.8), ("फाइल", 1.0, 1.3), ("को", 1.4, 1.5), ("बनाया", 1.6, 2.0)]
    at = languages.spread(["हमने", "file", "को", "बनाया।"], guide, voice)
    assert [round(a, 2) for a, *_ in at][::2] == [0.5, 1.4] and 0.6 < at[1][0] < 1.4 and at[1][2] > at[0][2]
    assert all(a < b for a, b, _ in at)


def test_a_doubtful_hindi_word_takes_the_second_reading():
    heard = SimpleNamespace(tokens=[" नदी", " के", "ब", "ा", " सम", ",", " file", " है", "।"], logprobs=[0, -0.1, -1.2, 0, -0.7, -3, -2, 0, -0.1])
    first = languages.scored(heard)
    assert [t for t, _ in first] == ["नदी", "केबा", "सम,", "file", "है।"] and [round(p, 2) for _, p in first] == [1, 0.3, 0.5, 0.14, 1]
    second = [("नदी", 0.9), ("के", 0.9), ("पास", 0.3), ("फाइल", 0.9), ("हैं", 0.9)]
    assert [t for t, _ in languages.settled(first, [*second[:3], ("file", 1), *second[4:]])] == ["नदी", "के", "पास,", "file", "है।"]
    assert languages.settled(first, second) == first  # with an English word in it nothing is touched


def test_words_without_a_guide_fill_the_voiced_time():
    voice = np.concatenate([np.arange(1, 2, 0.032), np.arange(5, 6, 0.032)])
    at = languages.spread(["один", "двое", "трое", "пять"], [], voice)
    assert at[0][0] == 1 and at[1][0] < 2 and at[2][0] >= 5 and at[-1][1] <= 6


def test_chinese_tokens_are_words_and_keep_their_stops():
    heard = SimpleNamespace(tokens=["今天", "很", "好", "。", "走"], timestamps=[0, 0.4, 0.6, 0.6, 1], end_timestamps=[0.4, 0.6, 0.9, 0.9, 1.3], logprobs=[0.0] * 5)
    assert [w.text for w in speech.timed(heard, 0, 2, "zh")] == ["今天", "很", "好。", "走"]
    heard.tokens = [" Good", " mor", "ning", "."," Go"]
    assert [w.text for w in speech.timed(heard, 0, 2, "en")] == ["Good", "morning.", "Go"]


def test_hum_and_octave_slips_are_not_the_voice():
    curve = prosody.Curve(np.zeros(4 * RATE, np.float32), [])
    curve.pitch[:] = 65  # an engine runs all the time
    curve.pitch[60:120], curve.pitch[80:90] = 200, 100
    curve.clear[60:120] = True
    said = [Word("one", 0.96, 1.4, 1), Word("two", 1.4, 1.9, 1)]
    curve.keep(said)
    assert set(curve.pitches(0, 4)) == {200}
    assert not curve.sure(0, 4)


def test_only_sure_plain_talk_skips_the_language_check():
    heard = lambda text, sure: SimpleNamespace(text=text, tokens=[text, ","], logprobs=[sure, -3.0])
    assert languages.plainly(heard("The new camera is in the box that you gave me.", -0.01)) == "en"
    assert languages.plainly(heard("院子里的猫每天下午都在晒太阳。", -0.05)) == "zh"
    assert languages.plainly(heard("この動画はとても静かです。", -0.05)) == "ja"
    assert not languages.plainly(heard("القطة تنام في الحديقة كل يوم بعد الظهر", -0.01))  # Persian and Urdu look like this too
    assert not languages.plainly(heard("山上下了很大的雪我们回家吧。", -0.3))
    assert not languages.plainly(heard("If you have the paper then it is the morning here.", -0.4))
    assert not languages.plainly(heard("Kal subah market band hai, isliye online order karna padega", -0.05))
    assert not languages.plainly(heard("Yes, of course.", -0.01))


def test_sound_too_short_to_judge_is_said_to_be():
    job = SimpleNamespace(media=SimpleNamespace(has_audio=True), mono16=np.zeros(4800, np.float32), absent=[], events=[], warnings=[])
    speech.run(job)
    assert job.absent == ["Voice: 0.3 s of sound is too short to tell."] and not job.events


def test_long_stretches_without_a_voice_are_not_read():
    chance = np.zeros(round(60 * RATE / speech.STEP))
    for a, b in ((300, 400), (460, 500), (1500, 1600)):  # 9.6 to 12.8, 14.7 to 16 and 48 to 51.2 s
        chance[a:b] = 1
    sound = np.repeat(np.arange(len(chance), dtype=np.float32), speech.STEP)
    talk = speech.Talk(sound, chance)
    assert len(talk.sound) == (16 + 200 + 32 + 100 + 16) * speech.STEP and len(talk.parts) == 1
    for at in (1, 5, 8.5, 11):  # each step of this sound holds its own number
        assert talk.sound[int(at * RATE)] == int(talk.when(at) * RATE / speech.STEP)
    assert [(round(a, 2), round(b, 2)) for a, b in talk.spans(*talk.parts[0])] == [(9.09, 16.51), (47.49, 51.71)]
    assert speech.Talk(sound, np.zeros(len(chance))).parts == []
    chance[:] = 0.45  # nothing here is surely a voice
    assert speech.Talk(sound, chance).parts == []


def test_a_comma_does_not_make_a_word_doubtful():
    heard = SimpleNamespace(tokens=[" well", ",", " yes"], timestamps=[0, 0.4, 0.5], end_timestamps=[0.4, 0.4, 0.9], logprobs=[-0.01, -2.0, -0.5])
    assert [round(w.prob, 2) for w in speech.timed(heard, 0, 1, "en")] == [0.99, 0.61]


def test_two_people_at_once_are_told_apart_from_one_unclear_voice():
    active = np.full((100, 4), 0.01)
    active[:, 1] = 0.99
    active[20:45, 3] = 0.5  # somebody says a word under it
    active[60:90, :2] = 0.48  # one voice that could be either
    active[95:99, 2] = 0.9  # too short to be a word
    assert voices.together(active) == [(20, 45, 1, 3)]


def hum(seconds, start, end, pitch):
    t = np.arange(seconds * hearing.RATE) / hearing.RATE
    return 0.1 * np.sin(2 * np.pi * pitch * t) * ((start <= t) & (t < end))


@pytest.fixture
def heard_by_level(monkeypatch):
    monkeypatch.setattr(speech, "voice_chance", lambda sound, first=None: (np.abs(sound[: len(sound) // speech.STEP * speech.STEP]).reshape(-1, speech.STEP).max(1) > 0.01) * 0.9)


def test_two_people_on_two_sides_are_read_apart(heard_by_level):
    left, right = hum(12, 0, 7, 120), hum(12, 6, 12, 170)
    two = speech.apart(np.stack([left, right], 1).astype(np.float32))
    assert len(two) == 25 * RATE and np.abs(two[8 * RATE : 18 * RATE]).max() < 1e-3 < np.abs(two[20 * RATE :]).max()
    middle = np.stack([left + right] * 2, 1).astype(np.float32)
    assert speech.apart(middle) is None
    assert speech.apart(np.stack([left, 0 * left], 1).astype(np.float32)) is None  # one person, on one side
    assert speech.apart(np.zeros((RATE, 2), np.float32)) is None


def test_what_one_side_hears_of_the_other_is_taken_out_before_it_is_read(heard_by_level):
    left, right = hum(12, 0, 7, 120), hum(12, 6, 12, 170)
    two = speech.apart(np.stack([left + 0.11 * right, right + 0.11 * left], 1).astype(np.float32))
    assert np.abs(two[8 * RATE : 12 * RATE - 500]).max() < 0.002 and np.abs(two[13 * RATE + 500 : 18 * RATE]).max() < 0.002  # 0.011 before
    assert np.abs(two[RATE : 6 * RATE]).max() > 0.09


def test_a_word_heard_on_both_sides_at_once_belongs_to_the_louder_one():
    audio = np.stack([hum(4, 0, 4, 120) * 0.3, hum(4, 0, 4, 170)], 1).astype(np.float32)
    said = words(("still", 1, 1.3, 1), ("alive?", 1.3, 1.9, 1), ("fine", 3, 3.4, 1), ("Still", 6.05, 6.3, 1), ("alive", 6.3, 6.9, 1), ("yes", 8, 8.4, 1))
    kept = speech.one_side_each(said, audio, lambda t: t - 5 if t >= 4 else t)
    assert [(w.text, w.start) for w in kept] == [("fine", 3), ("Still", 6.05), ("alive", 6.3), ("yes", 8)]


def test_words_of_two_sides_come_back_on_one_clock(monkeypatch, tmp_path, heard_by_level):
    audio = np.stack([hum(12, 0, 7, 120), hum(12, 6, 12, 170)], 1).astype(np.float32)
    said = (("So", 0.5, 1), ("I", 1, 2), ("left.", 2.2, 6.9), ("When?", 19.1, 20.2), ("Then", 21, 23), ("what?", 23.2, 24.5))
    cut = lambda at, sound: at - (at > 12) * (25 - len(sound) / RATE)  # the long silence between the sides is not read
    monkeypatch.setattr(speech, "recognise", lambda sound, *_: (words(*((text, cut(a, sound), cut(b, sound), 1) for text, a, b in said)), {}))
    monkeypatch.setattr(speech, "main_recogniser", lambda: None)
    monkeypatch.setattr(prosody, "Curve", lambda *_: None)
    monkeypatch.setattr(prosody, "describe", lambda *_: {})
    monkeypatch.setattr(prosody, "tones", lambda lines, _: [None] * len(lines))
    monkeypatch.setattr(speech, "hold", lambda *_: None)

    def assign(sound, words):
        assert len(sound) == 25 * RATE
        for w in words:
            w.speaker = int(w.start > 12)
        return [], {}

    monkeypatch.setattr(voices, "assign", assign)
    job = SimpleNamespace(out=tmp_path, media=SimpleNamespace(has_audio=True, offset=0), mono16=np.zeros(12 * RATE, np.float32), audio=audio, absent=[], events=[], warnings=[], once=no_model)
    speech.run(job)
    told = [(e.kind, e.data.get("speaker"), round(e.start, -2), round(e.end, -2)) for e in job.events if e.kind in ("speech", "overlap", "pause")]
    assert [e.data["side"] for e in job.events if e.kind == "speech"] == ["left", "right", "right"]
    assert told == [("speech", "V1", 500, 6900), ("speech", "V2", 6100, 7200), ("speech", "V2", 8000, 11500), ("pause", None, 7200, 8000), ("overlap", "V2", 6100, 6900)]


def test_a_turn_that_begins_under_another_voice_is_told_from_its_true_start():
    said = words(("owners", 0, 0.4, 1), ("of", 0.4, 0.6, 1), ("it?", 0.6, 1.2, 1), ("the", 1.2, 1.3, 1), ("boat", 1.3, 1.8, 1), ("sank.", 1.8, 2.2, 1))
    for w in said[3:]:
        w.speaker = 1
    assert list(speech.entrances([(0.1, 0.5, 1), (0.7, 1.25, 1)], said)) == [(0.1, 1.25, 1, True)]
    assert list(speech.entrances([(1.4, 1.7, 0)], said)) == [(1.4, 1.7, 0, False)]  # only a word thrown in
    assert list(speech.entrances([(0.1, 0.5, None)], said)) == [(0.1, 0.5, None, False)]


def test_a_new_voice_starts_with_its_sentence():
    said = words(("the", 0, 0.2, 1), ("line?", 0.2, 0.6, 1), ("The", 0.6, 0.7, 1), ("boat", 0.7, 1.1, 1), ("sank.", 1.1, 1.5, 1), ("Did", 1.5, 1.7, 1), ("it?", 1.7, 1.9, 1))
    stretch, local, sure = np.zeros(7, int), np.array([0, 0, 0, 1, 1, 1, 0]), np.ones(7)
    voices.turn_at_stops(said, stretch, local, sure)
    assert local.tolist() == [0, 0, 1, 1, 1, 0, 0]
    local = np.array([0, 1, 1, 1, 1, 1, 1])  # no stop beside it: whoever speaks there cut in
    voices.turn_at_stops(words(*[(t, i, i + 0.9, 1) for i, t in enumerate("we all go home now and then".split())]), stretch, local, sure)
    assert local.tolist() == [0, 1, 1, 1, 1, 1, 1]


def test_the_second_voice_is_named_when_it_has_words_of_its_own(monkeypatch):
    said = words(("we", 0, 0.5, 1), ("agree.", 0.5, 1, 1), ("Yes", 2, 2.5, 1))
    seats = np.zeros(3, int), np.array([0, 0, 1]), np.ones(3)
    over = [(0.4, 0.7, (0, 0), (0, 1)), (0.8, 0.9, (0, 0), (0, 5)), (2.1, 2.3, (0, 1), (0, 1))]
    monkeypatch.setattr(voices, "local_speakers", lambda *_: (*seats, over))
    monkeypatch.setattr(voices, "Fingerprint", lambda: lambda clip: np.eye(2)[int(clip[0])])
    sound = np.zeros(3 * RATE)
    sound[2 * RATE :] = 1
    assert voices.assign(sound, said)[0] == [(0.4, 0.7, said[2].speaker), (0.8, 0.9, None)]
    assert said[0].speaker == said[1].speaker != said[2].speaker


class Reader:
    """Stands in for the recogniser: what it makes of a clip depends on the loudest value in it."""

    def __init__(self, texts):
        self.texts, self.read = texts, []

    def recognize(self, clip, sample_rate):
        self.read.append(round(len(clip) / RATE, 1))
        tokens, sure = self.texts[int(clip.max())]
        count = len(tokens)
        at = [i * len(clip) / RATE / max(count, 1) for i in range(count + 1)]
        return SimpleNamespace(text="".join(tokens).strip(), tokens=tokens, timestamps=at[:-1], end_timestamps=at[1:], logprobs=[sure] * count)


def reading(monkeypatch, texts, tongues):
    reader = Reader(texts)
    monkeypatch.setattr(languages, "recogniser", lambda *_, **__: reader)
    monkeypatch.setattr(languages, "Language", lambda: lambda clip: tongues[int(clip.max())])
    monkeypatch.setattr(languages, "other_words", lambda sound, chance, parts: [(f"{name}{i}", a, b, 0.9, 500, name) for i, (a, b, name) in enumerate(parts)])
    return reader


def test_a_sentence_in_another_language_is_read_on_its_own(monkeypatch):
    sound = np.ones(12 * RATE, np.float32)
    sound[8 * RATE :] = 2  # the last four seconds; the whole clip is heard as English and says nothing about them
    chance = np.ones(round(12 * RATE / speech.STEP))
    english = " We need the change that you want and it is time for all of us".split(" ")
    whole, alone = [f" {w}" for w in english if w], [" El", " gato", " duerme", " aquí."]
    reader = reading(monkeypatch, {2: (alone, -0.03)}, {2: ("es", 0.96)})
    first = SimpleNamespace(text=" ".join(w.strip() for w in whole), tokens=whole, timestamps=[i / 2 for i in range(len(whole))], end_timestamps=[(i + 1) / 2 for i in range(len(whole))], logprobs=[-0.01] * len(whole))
    read, reader.recognize = reader.recognize, lambda clip, sample_rate: first if len(clip) == len(sound) else read(clip, sample_rate)
    found, unknown = speech.recognise(sound, [(0, 12)], chance)
    assert [w.text for w in found if w.language == "es"] == ["El", "gato", "duerme", "aquí."] and not unknown
    assert found[-1].start > 8 and len(found) == len(whole) + 4


def test_a_language_the_main_recogniser_fails_at_is_not_read_twice(monkeypatch):
    sound = np.concatenate([np.full(20 * RATE, v, np.float32) for v in (1, 1, 2)])
    chance = np.ones(round(60 * RATE / speech.STEP))
    english = [f" {w}" for w in "and this is the end of it".split()]
    reader = reading(monkeypatch, {1: ([" nonsense"], -0.5), 2: (english, -0.01)}, {1: ("hi", 0.9), 2: ("en", 0.9)})
    found, _ = speech.recognise(sound, [(0, 20), (20, 40), (40, 60)], chance)
    assert len(reader.read) == 2 and [w.language for w in found] == ["hi", "hi"] + ["en"] * 7


def test_long_talk_without_stops_is_cut_at_its_pauses():
    said = words(*[(f"शब्दहै{i}", i * 0.5 + (i >= 11) * 0.6, i * 0.5 + 0.45 + (i >= 11) * 0.6, 1) for i in range(30)])
    assert [len(s) for s in speech.sentences(said)] == [11, 19]
    said[16].text = "well,"
    assert [len(s) for s in speech.sentences(said)] == [17, 13]
    assert [len(s) for s in speech.sentences(said[:20])] == [20]


def test_a_short_word_inside_a_sentence_stays_with_its_speaker():
    said = words(("painter", 0, 0.6, 1), ("was", 0.7, 0.85, 1), ("somewhere", 1.3, 1.8, 1), ("yeah", 1.9, 2.1, 1), ("new.", 2.2, 2.5, 1), ("Who", 2.6, 2.8, 1), ("Me", 2.9, 3.2, 1))
    for w, who in zip(said, (0, 1, 0, 1, 0, 1, 0)):
        w.speaker = who
    voices.take_back(said)
    assert [w.speaker for w in said] == [0, 0, 0, 1, 0, 1, 0]


def test_singing_without_words_is_a_maybe():
    names = hearing.names()
    scores = np.zeros((20, 527))
    scores[4:12, names.index("Singing")] = 0.45
    scores[15, names.index("Singing")] = 0.5  # one window alone
    starts = np.arange(20)
    found = list(speech.singing(starts, scores, []))
    assert [(a, b) for a, b, _ in found] == [(5, 13)] and found[0][2] < 0.7
    assert list(speech.singing(starts, scores, words(("la", 6, 7, 1), ("le", 10, 11, 1)))) == []


@pytest.mark.parametrize(("end", "what"), [(12, "perhaps a voice, no words made out"), (14, "a voice, its words not made out")], ids=["one window", "three in a row"])
def test_what_the_sound_names_alone_take_for_a_voice_is_sure_only_when_they_say_so_twice(end, what):
    sound, chance = np.zeros(20 * RATE, np.float32), voiced(20)
    job = SimpleNamespace(events=[], warnings=[], absent=[], media=SimpleNamespace(offset=0))
    assert speech.settle(job, speech.Talk(sound, chance, more=[(11, end)]), chance, [], {}) == []
    assert [(e.start, e.end, e.data["what"]) for e in job.events] == [(11000, end * 1000, what)]


def test_a_shout_in_the_shortest_sound_that_is_listened_to_at_all_is_read(monkeypatch):
    monkeypatch.setattr(hearing, "names", lambda: ["Shout"])
    monkeypatch.setattr(hearing, "name_sounds", lambda clips: np.ones((len(clips), 1)))
    for length in range(RATE, 5 * RATE, 1111):
        sound = np.ones(length, np.float32)
        chance = np.zeros(-(-length // speech.STEP))
        spans = speech.unheard(chance, *hearing.over_time(SimpleNamespace(mono16=sound)))
        talk = speech.Talk(sound, chance, more=spans)
        assert spans and all(len(talk.clip(*part)) > RATE // 4 for part in talk.parts), length


def test_a_song_of_which_only_a_part_was_read_says_so():
    scores = np.zeros((28, 527))
    scores[:, hearing.names().index("Music")] = 0.8
    line = words(("la", 1, 2, 1), ("le", 2, 3.5, 1))
    assert speech.wordless(np.arange(28), scores, line) == 0  # somebody talks over music
    for w in line:
        w.data["sung"] = True
    assert speech.wordless(np.arange(28), scores, line) == 25
    scores[10:] = 0  # the song is over
    assert speech.wordless(np.arange(28), scores, line) == 7
    assert speech.wordless(np.arange(28), scores, [*line, *words(("lo", 4.5, 9.5, 1))]) == 0


def test_a_voice_on_one_side_alone_is_told():
    rate = hearing.RATE
    sound = np.random.default_rng(0).normal(size=(3 * rate, 2)) * 0.1
    sound[: 2 * rate, 0] *= 0.05
    said = words(("one", 0.1, 0.9, 1), ("two", 1, 1.9, 1), ("three", 2.1, 2.9, 1))
    said[2].speaker = 1
    assert speech.one_sided(sound, said) == {0: "right"}
    sound[rate : 2 * rate, 0] *= 20  # it wanders: no side of its own
    assert speech.one_sided(sound, said) == {}


def detector(monkeypatch, chances):
    """A voice detector that answers with these chances after its run-up, and the lengths it was asked for."""
    asked, left = [], iter(chances)

    def run(_, given):
        asked.append(len(given["input"]))
        return [np.array([0.0] * 31 + [next(left, 0.0) for _ in range(asked[-1] - 31)], np.float32)]

    monkeypatch.setattr(speech.models, "session", lambda *_: SimpleNamespace(run=run))
    return asked


def test_the_recogniser_is_called_at_the_first_sure_voice_and_only_once(monkeypatch):
    called = []
    detector(monkeypatch, [0.9, 0.9, 0.1, 0.8, 0.8, 0.8, 0.8, 0.1, 0.9, 0.9, 0.9])
    assert len(speech.voice_chance(np.zeros(RATE, np.float32), lambda: called.append(1))) == 32 and called == [1]
    called.clear()
    detector(monkeypatch, [0.9, 0.9, 0.1] * 10)  # clicks
    speech.voice_chance(np.zeros(RATE, np.float32), lambda: called.append(1))
    assert not called


def test_long_sound_is_heard_in_pieces_that_end_with_it(monkeypatch):
    asked = detector(monkeypatch, [0.1] * 938 + [0.9] * 63)
    chance = speech.voice_chance(np.zeros(1001 * speech.STEP - 100, np.float32))
    assert asked == [31 + 938, 31 + 63] and len(chance) == 1001 and (chance[:938] < 0.5).all() and (chance[938:] > 0.5).all()


def test_a_sung_vowel_is_a_voice_and_hiss_is_none():
    t = np.arange(3 * RATE) / RATE
    throat = lambda hz: sum(size / (1 + ((hz - at) / 120) ** 2) for at, size in ((700, 1), (1200, 0.6), (2600, 0.3)))
    vowel = sum(throat(120 * h) * np.sin(h * (2 * np.pi * 120 * t + 4 * np.sin(2 * np.pi * 0.7 * t))) for h in range(1, 40)) * np.sin(2 * np.pi * 2 * t) ** 2
    hiss = np.random.default_rng(1).normal(0, 0.01, 2 * RATE)
    chance = speech.voice_chance(np.append(hiss, 0.1 * vowel).astype(np.float32))
    assert chance[:60].max() < 0.1 and np.median(chance[65:]) > 0.7


def test_a_clip_without_a_voice_never_loads_the_recogniser(monkeypatch, tmp_path):
    monkeypatch.setattr(speech, "voice_chance", lambda sound, first: np.zeros(len(sound) // speech.STEP))
    monkeypatch.setattr(speech, "main_recogniser", lambda: pytest.fail("loaded for nothing"))
    monkeypatch.setattr(prosody, "Curve", lambda *_: None)
    scores = np.zeros((1, 527))
    job = SimpleNamespace(out=tmp_path, media=SimpleNamespace(has_audio=True), mono16=np.zeros(3 * RATE, np.float32), audio=np.zeros((3 * hearing.RATE, 2), np.float32), absent=[], events=[], warnings=[], once=lambda _: (np.zeros(1), scores))
    speech.run(job)
    assert job.absent == ["Voice: no words made out, neither spoken nor sung."]


def no_model(*_, **__):
    raise models.Missing("the model could not be fetched")


def test_without_the_recogniser_it_is_still_told_when_somebody_speaks(monkeypatch, tmp_path):
    chance = np.r_[np.zeros(40), np.ones(60), np.zeros(40)]
    monkeypatch.setattr(speech, "voice_chance", lambda sound, first: first() or chance)
    monkeypatch.setattr(speech, "main_recogniser", no_model)
    monkeypatch.setattr(prosody, "Curve", lambda *_: None)
    job = SimpleNamespace(out=tmp_path, media=SimpleNamespace(has_audio=True, offset=0), mono16=np.zeros(140 * speech.STEP, np.float32), audio=np.zeros((140 * 3 * speech.STEP, 2), np.float32), absent=[], events=[], warnings=[], once=lambda _: (np.zeros(1), np.zeros((1, 527))))
    with pytest.raises(models.Missing):
        speech.run(job)
    assert job.warnings == ["A voice is heard at 0:01.3 to 0:03.2. What it says was not read."]


def test_faster_copies_of_models_are_cleared_when_nobody_uses_them_any_more(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(languages.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    place, model = tmp_path / "pavfmt", tmp_path / "model"
    model.mkdir()
    (model / "vocab.txt").write_text("a b")
    for name, days in (("of an older runtime", 40), ("in use by another", 3), ("tmphalf", 2)):
        (place / name).mkdir(parents=True)
        os.utime(place / name, (time.time() - days * 86400,) * 2)
    ready = languages.prepared(model, ["vocab.txt"], "0123456789abcdef")
    assert (ready / "vocab.txt").read_text() == "a b" and {p.name for p in place.iterdir()} == {ready.name, "in use by another"}
    os.utime(ready, (1, 1))
    assert languages.prepared(model, ["vocab.txt"], "0123456789abcdef") == ready and time.time() - ready.stat().st_mtime < 60
    assert languages.prepared(model, ["gone.txt"], "fedcba9876543210") is None and "the slow way" in capsys.readouterr().err


def test_one_missing_language_model_costs_no_word_of_the_others(monkeypatch):
    sound = np.concatenate([np.full(20 * RATE, v, np.float32) for v in (1, 2, 3, 2)])
    chance, parts = np.ones(round(80 * RATE / speech.STEP)), [(0, 20), (20, 40), (40, 60), (60, 80)]
    english = [f" {w}" for w in "and this is the end of it".split()]
    texts = {1: (english, -0.01), 2: ([" nonsense", " for", " Russian"], -0.5), 3: ([" Well,", " thank", " you."], -0.05)}
    reading(monkeypatch, texts, {2: ("ru", 0.9), 3: ("en", 0.9)})
    monkeypatch.setattr(languages, "other_words", no_model)
    found, unknown = speech.recognise(sound, parts, chance, [], None, lost := [])
    assert [w.text for w in found] == [*"and this is the end of it Well, thank you.".split()] and unknown == {"Russian": [(20, 40), (60, 80)]}
    assert lost == ["Words in another language were not read: the model could not be fetched."]
    monkeypatch.setattr(languages, "Language", no_model)
    found, unknown = speech.recognise(sound, parts, chance, [], None, lost := [])
    assert [w.text for w in found] == [*"and this is the end of it Well, thank you.".split()] and list(unknown.values()) == [[(20, 40), (60, 80)]]
    assert "could not be told" in list(unknown)[0] and lost == ["Which language is spoken was not told: the model could not be fetched."]


def test_words_stay_when_only_the_models_for_voices_and_singing_are_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(speech, "voice_chance", lambda sound, first: np.ones(125))
    monkeypatch.setattr(speech, "recognise", lambda *_: (words(("All", 0.5, 0.8, 1), ("here.", 0.9, 1.4, 1)), {}))
    monkeypatch.setattr(prosody, "Curve", lambda *_: None)
    monkeypatch.setattr(prosody, "describe", lambda *_: {})
    monkeypatch.setattr(prosody, "tones", lambda lines, _: [None] * len(lines))
    monkeypatch.setattr(voices, "assign", no_model)
    job = SimpleNamespace(out=tmp_path, media=SimpleNamespace(has_audio=True, offset=0), mono16=np.zeros(4 * RATE, np.float32), audio=np.zeros((4 * hearing.RATE, 2)), absent=[], events=[], warnings=[], once=no_model)
    speech.run(job)
    assert [e.data["text"] for e in job.events if e.kind in ("speech", "word")] == ["All here.", "All", "here."]
    assert job.warnings == ["Singing was not looked for: the model could not be fetched.", "Voices were not told apart: the model could not be fetched."]


def test_nobody_else_keeps_the_early_recogniser(monkeypatch):
    reader = reading(monkeypatch, {1: ([f" {w}" for w in "this is the end of it".split()], -0.01)}, {})
    early = speech.Future()
    early.set_result(reader)
    loading = [early]
    found, _ = speech.recognise(np.ones(4 * RATE, np.float32), [(0, 4)], np.ones(125), loading)
    assert len(found) == 6 and loading == []


def test_a_shout_that_may_be_anybody_is_marked_and_clear_or_long_talk_is_not():
    names, length = np.array([0, 1, 2]), np.array([4.0, 5.0, 0.9])
    odds = lambda a, b: np.array([[9, -9, a], [-9, 9, b], [a, b, 9]], float)
    assert voices.doubtful(names, odds(-1, -4), length) == {2: 0}
    assert voices.doubtful(names, odds(-5, -4), length) == {}
    assert voices.doubtful(names, odds(-1, -4), np.array([4.0, 5.0, 2.0])) == {}
    assert voices.doubtful(np.array([0, 1]), np.array([[9.0, -1], [-1, 9]]), np.array([0.8, 1.0])) == {0: 1}  # not each other's


def test_the_words_of_two_hours_are_kept_out_of_the_singing_at_once(monkeypatch):
    rng = np.random.default_rng(0)
    starts = np.arange(0, 7200, 3.0)
    monkeypatch.setattr(speech, "vocal", lambda scores: np.full(len(starts), 0.9))
    said = words(*[("la", a, a + d, 1) for a, d in zip(np.sort(rng.uniform(0, 7000, 4000)), rng.uniform(0.1, 1.5, 4000))], *[("le", 7100.0, 7101.0, 1)])
    begun = time.process_time()
    found = list(speech.singing(starts, None, said))
    assert time.process_time() - begun < 2
    covered = np.zeros(7200, bool)
    for w in said:
        covered |= (w.start < np.arange(7200) + 2) & (w.end > np.arange(7200) - 1)
    assert [f[:2] for f in found] == [(a, b) for a, b in hearing.runs(~covered) if b - a >= 3] and len(found) > 20


def test_a_last_word_lasts_as_long_as_its_own_sound_and_not_into_the_noise_after_it():
    t = np.arange(3 * 16000) / 16000
    vowel = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 20)).astype(np.float32) / 10
    noise = np.random.default_rng(1).normal(0, 0.2, len(t)).astype(np.float32)
    for end, after, told in ((1.0, noise, 1.0), (1.9, noise, 1.9), (1.9, noise * 0, 1.9)):  # the word is read as 0.5 to 1.0 s each time
        sound = np.where(t < end, vowel, after)
        chance = np.interp(np.arange(len(t) // 512) * 0.032, [0.45, 0.5, end, end + (1.2 if after.any() else 0.05), 3], [0, 1, 1, 0.45, 0])  # falls slowly under noise
        word = words(("so", 0.5, 1.0, 1))
        speech.hold(word, chance, sound)
        assert word[0].end == pytest.approx(told, abs=0.1)
