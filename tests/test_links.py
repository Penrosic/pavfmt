from types import SimpleNamespace

import numpy as np

from pavfmt.core import Event
from pavfmt.links import beat_sync, join, pair_effects


STILL = SimpleNamespace(ms=np.arange(0, 18000, 40.0), luma=np.full((450, 36, 64), 90, np.uint8))


def cut(ms, id):
    return Event("picture", "cut", ms, ms, id=id)


def effect(ms, shape, id, **data):
    return Event("sound", "effect", ms, ms + 100, data={"shape": shape, "onset": ms, **data}, id=id)


def test_hit_before_landing_keeps_its_sign_and_beats_a_nearer_unnatural_partner():
    landing = Event("picture", "move", 200, 1200, data={"peak": 700}, id="m1")
    links, sync = join([landing, effect(1080, "impact", "s1"), cut(4800, "c1"), effect(4900, "impact", "s2")], 9000, 33.3)
    assert [(l["picture"], l["moment"], l["offset"]) for l in links] == [("m1", "stop", -120), ("c1", "cut", 100)]
    assert sync["unpaired_sounds"] == []


def test_whoosh_is_measured_at_its_peak_and_a_lone_sound_stays_alone():
    links, sync = join([cut(3000, "c1"), effect(2700, "whoosh", "s1", peak=3010), effect(8000, "impact", "s2")], 9000, 33.3, STILL)
    assert links[0]["offset"] == 10 and links[0]["point"] == "peak"
    assert sync["unpaired_sounds"] == ["s2"]


def test_a_partner_is_near_in_time_and_arrives_while_the_video_runs():
    title = Event("text", "text", 2000, 4000, data={"text": "one", "role": "title"}, id="t1")
    there = Event("text", "text", 0, 1500, data={"text": "two", "role": "title"}, id="t2")  # it stands there from the first frame
    links, _ = join([title, there, effect(1880, "impact", "s1"), effect(1760, "pop", "s2"), effect(10, "tone", "s3")], 5000, 33.3)
    assert [(l["sound"], l["picture"], l["offset"]) for l in links] == [("s1", "t1", -120)]


def test_a_sound_is_without_a_picture_only_while_the_picture_stands_still():
    times = np.arange(0, 9000, 40.0)
    luma = np.full((len(times), 36, 64), 90, np.uint8)
    luma[(times > 1900) & (times < 2300), 8:16, 8:16] = 160  # a small thing nobody measured pops up
    luma[times > 6000, :, :] += np.minimum((times[times > 6000] - 6000) / 40, 60).astype(np.uint8)[:, None, None]  # the light comes up slowly
    sounds = [effect(at, "pop", f"s{at}") for at in (2000, 4000, 6500)]
    assert join(sounds, 9000, 40, SimpleNamespace(ms=times, luma=luma))[1]["unpaired_sounds"] == ["s4000"]
    assert join(sounds, 9000, 40)[1]["unpaired_sounds"] == []  # nobody looked


def test_a_sound_in_doubt_belongs_to_nothing():
    sounds = [effect(3010, "click", "s1"), effect(5000, "click", "s2")]
    for e in sounds:
        e.conf = 0.5
    links, sync = join([cut(3000, "c1"), *sounds], 9000, 33.3, STILL)
    assert links == [] and sync["unpaired_sounds"] == []


def test_a_sound_is_never_tied_to_what_may_not_have_happened():
    maybe = Event("picture", "appear", 3000, 3000, conf=0.5, id="a1")
    assert join([maybe, effect(3010, "click", "s1")], 9000, 33.3)[0] == []
    assert join([maybe, cut(3060, "c1"), effect(3010, "click", "s1")], 9000, 33.3)[0][0]["picture"] == "c1"


def spoken_and_shown(role, gaps):
    said = [Event("voice", "word", 1000 * i, 1000 * i + 300, data={"text": f"word{i}"}) for i in range(1, 7)]
    return said + [Event("text", "text", 1000 * i - gap, 1000 * i + 500, data={"text": f"word{i}", "role": role}) for i, gap in enumerate(gaps, 1)]


def test_a_row_of_strokes_is_held_against_its_nearest_stroke():
    row = Event("sound", "effect", 1000, 4000, 0.9, 5, "", {"shape": "impact", "onset": 1000.0, "strokes": [1000, 2000, 3000, 3900]}, "e1")
    ((link,),) = [pair_effects([row, Event("picture", "cut", 2960, 2960, 1, 16, "", {}, "c1")], 5)]
    assert (link["picture"], link["offset"]) == ("c1", 40)


def test_only_captions_can_be_early_and_only_when_they_agree():
    sync = lambda *given: join(spoken_and_shown(*given), 9000, 33.3)[1]["captions"]
    steady = [200, 210, 190, 200, 220, 180]
    assert sync("caption", steady)["median_offset"] == 200
    assert sync("ui", steady) is None  # a page that shows the same words as somebody says
    assert sync("caption", [-600, 700, 0, 500, -300, 900]) is None


def test_on_beat_needs_more_than_luck():
    beats = [Event("music", "beat", t, t) for t in range(0, 10000, 500)]
    on = beat_sync(beats + [cut(t + 10, "") for t in (1000, 2500, 4000, 6000, 7500)], 33.3)
    off = beat_sync(beats + [cut(t, "") for t in (1000, 2730, 4210, 6190, 7760)], 33.3)
    assert on["on_purpose"] and on["median_offset"] == -10
    assert not off["on_purpose"]


def test_an_hour_of_cuts_can_be_held_against_the_beat():
    beats = [Event("music", "beat", t, t) for t in range(0, 750_000, 500)]
    assert beat_sync(beats + [cut(t, "") for t in range(0, 750_000, 500)], 33.3)["on_purpose"]
    assert not beat_sync(beats + [cut(t, "") for t in range(0, 750_000, 370)], 33.3)["on_purpose"]


def test_a_picture_that_pulses_on_the_beat_is_told_without_a_single_cut():
    beats = [Event("music", "beat", t, t) for t in range(0, 10000, 500)]
    zoom = lambda t: Event("picture", "camera", t, t + 300, data={"move": "zoom_in"})
    on = join(beats + [zoom(t + 20) for t in range(1000, 9000, 1000)], 10000, 33.3)[1]
    off = join(beats + [zoom(t * 1.17) for t in range(1000, 8000, 1000)], 10000, 33.3)[1]
    assert on["beats"] is None and on["also_on_beat"] == [{"what": "zoom", "times": 8, "on_beat": 8, "within_ms": 50, "median_offset": -20, "luck": 0.0}]
    assert off["also_on_beat"] == []


def test_what_comes_with_a_cut_is_no_second_proof_of_the_beat():
    beats = [Event("music", "beat", t, t) for t in range(0, 10000, 500)]
    both = [e for t in range(1000, 9000, 1000) for e in (cut(t, f"c{t}"), Event("text", "text", t, t + 900, data={"text": "GO"}))]
    sync = join(beats + both, 10000, 33.3)[1]
    assert sync["beats"]["on_purpose"] and sync["also_on_beat"] == []


def test_new_voice_before_the_cut_is_early_and_linked():
    a = Event("voice", "speech", 0, 5000, data={"speaker": "A"}, id="v1")
    b = Event("voice", "speech", 5900, 9000, data={"speaker": "B"}, id="v2")
    links, sync = join([a, b, cut(6400, "c1")], 9000, 33.3)
    assert sync["voice_at_cuts"] == [{"cut": "c1", "voice": "early", "offset": -500, "speech": "v2", "between_words": True}]
    assert [(l["sound"], l["picture"], l["offset"]) for l in links] == [("v2", "c1", -500)]


def test_each_cut_takes_the_nearest_change_of_voice():
    talk = [(700, 2960, "A"), (3660, 5740, "B"), (6240, 8960, "A")]
    lines = [Event("voice", "speech", a, b, data={"speaker": who}, id=f"v{i}") for i, (a, b, who) in enumerate(talk)]
    _, sync = join([*lines, cut(4290, "c1"), cut(6080, "c2"), cut(8080, "c3")], 18000, 41.7)
    assert [(r["cut"], r.get("offset")) for r in sync["voice_at_cuts"]] == [("c1", -630), ("c2", 160), ("c3", None)]


def test_a_sound_is_never_tied_to_print_in_the_filmed_scene():
    sign = Event("text", "text", 1000, 3000, data={"text": "CRAZY", "role": "scene"}, id="t1")
    links, sync = join([sign, effect(1020, "pop", "s1")], 5000, 33.3, STILL)
    assert links == [] and sync["unpaired_sounds"] == ["s1"]
