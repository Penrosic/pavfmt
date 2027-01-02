import json
import re
from functools import cache

import numpy as np
import pytest
from test_pack import event, timeline

from pavfmt import style
from pavfmt.cli import main
from pavfmt.core import Event
from pavfmt.links import join
from pavfmt.pack import Pack, number
from pavfmt.style import Video, check, habits, outside, sheet, split

PLAIN = {"shot": 1500, "tempo": 110, "zooms": 0.4, "whoosh": 6, "caption": 0.06, "place": 0.7, "colour": "#ffffff", "newest": "#ffd900", "wpm": 170, "loud": -16, "lead": 40}
OTHER = PLAIN | {"shot": 4000, "tempo": 80, "caption": 0.11, "place": 0.4, "newest": "#ff2020", "wpm": 230, "loud": -24}


def video(seed: int, maker: dict = PLAIN, length: int = 30_000, name: str = "", habit: float = 0, on_beat: bool = False, whole: bool = False):
    """A made-up video of a made-up maker: every measure varies as it does between videos of one person.
    `habit` is how many of the zooms get a whoosh 40 ms before they start. All other sounds fall anywhere."""
    rng = np.random.default_rng(seed)
    vary = lambda value, by=0.1: float(value * np.exp(rng.normal(0, by)))
    beat, usual, high, pace = 60_000 / vary(maker["tempo"], 0.02), vary(maker["shot"]), round(vary(maker["caption"], 0.05) * 1080), vary(maker["wpm"], 0.04)
    events = [Event("music", "music", 0, length, data={"tempo": round(60_000 / beat, 1)})]
    events += [Event("music", "beat", t, t, data={"down": i % 4 == 0}) for i, t in enumerate(np.arange(rng.uniform(0, beat), length, beat))]
    edges, beats = [0], [e.start for e in events[1:]]
    while edges[-1] < length - usual:
        t = edges[-1] + max(200, vary(usual, 0.35))
        edges.append(min((b for b in beats if b > edges[-1] + 200), key=lambda b: abs(b - t)) if on_beat else t)
    edges[-1] = length
    zooms = []
    for n, (a, b) in enumerate(zip(edges, edges[1:]), 1):
        events.append(Event("picture", "shot", a, b, data={"n": n, "faces": 0, "camera": "still"}))
        events += [Event("picture", "cut", a, a)] if a else []
        if rng.random() < maker["zooms"]:
            zooms.append(rng.uniform(a, max(a, b - 300)))
            events.append(Event("picture", "camera", zooms[-1], zooms[-1] + 300, data={"move": "zoom_in", "amount": 1.12, "ease": "out", "made_by": "edit"}))
    peaks = [z - maker["lead"] for z in zooms if rng.random() < habit] if habit else rng.uniform(300, length - 300, rng.poisson(maker["whoosh"]))
    events += [Event("sound", "effect", max(0, p - 120), p + 150, data={"shape": "whoosh", "onset": max(0, p - 120), "peak": p}) for p in peaks]
    events += [Event("sound", "effect", t, t + 60, data={"shape": "click", "onset": t, "peak": t}) for t in rng.uniform(300, length - 300, rng.poisson(5))]
    t = rng.uniform(100, 900)
    while t < length - 2500:
        words, start = [], t
        for _ in range(int(rng.integers(3, 9))):
            words.append(Event("voice", "word", t, t + 50_000 / pace, data={"text": f"w{len(events)}n{len(words)}", "speaker": "V1"}))
            t += 60_000 / pace
        events += [Event("voice", "speech", start, words[-1].end, data={"text": " ".join(w.data["text"] for w in words), "speaker": "V1", "wpm": round(pace)}), *words]
        look = {"role": "caption", "height": high, "box": [300, 1920 * maker["place"] - high / 2, 480, high], "colour": maker["colour"], "highlight": maker["newest"]}
        events += [Event("text", "text", w.start - 30, w.start + 900, data=look | {"text": " ".join(x.data["text"] for x in words[i : i + 3])}) for i, w in enumerate(words) if i % 3 == 0]
        t += rng.uniform(300, 900)
    events.append(Event("sound", "loudness", 0, length, data={"lufs": maker["loud"] + rng.normal(0, 0.6)}))
    links, sync = join(number(events), length, 1000 / 30)
    row = timeline([e.to_json() for e in events], length, links=links, sync=json.loads(json.dumps(sync)))
    row["source"] |= {"file": name or f"v{seed}.mp4", "width": 1080, "height": 1920, "fps": 30, "id": str(seed)}
    return row if whole else Video(row)


@cache
def made(seed: int, other: bool = False, **more) -> Video:
    return video(seed, OTHER if other else PLAIN, **more)


def many(count: int, first: int = 0, **more) -> list[Video]:
    return [made(first + i, **more) for i in range(count)]


# Habits


def test_a_planted_habit_is_found_with_its_gap():
    sure, _ = habits(many(5, habit=0.8))
    assert [name for name, *_ in sure] == [("whoosh", "zoom")]
    text = sheet(many(5, habit=0.8))
    assert "whoosh 40 ms before the start of a zoom" in text and "In 5 of 5 videos" in text


def test_cutting_on_the_beat_is_a_habit_only_when_it_was_done():
    assert "cuts on the beat" in [name for name, *_ in habits(many(4, on_beat=True))[0]]
    assert not [name for name, *_ in habits(many(4))[0]]


def test_what_was_not_planted_is_not_claimed():
    assert not [found for first in range(0, 40, 5) if (found := habits(many(5, first))[0])]


def test_a_habit_of_one_video_is_not_a_style():
    assert not habits([*many(4), made(9, habit=0.9)])[0]


def test_two_videos_never_prove_a_habit():
    sure, maybe = habits(many(2, habit=0.9))
    assert not sure and [name for name, *_ in maybe] == [("whoosh", "zoom")]
    assert "too few to call a habit" in sheet(many(2, habit=0.9))


def test_luck_counts_the_room_the_others_take_up():
    assert style.accident([500], [1000, 2000], 100, 4000) == pytest.approx(0.1)
    assert style.accident([3000], [1000, 1050], 100, 4000) == pytest.approx(250 / 4000)
    assert style.gaps([90, 480, 700], [100, 500], 50) == [-10, -20]
    assert style.luck(3, 3, 0.1) == pytest.approx(0.001) and style.luck(3, 1, 0.5) == pytest.approx(7 / 8)
    assert style.luck(5000, 600, 0.1) < 1e-5 < style.luck(5000, 500, 0.1)


# Numbers


def test_numbers_come_with_their_range_and_where_they_hold():
    text = sheet([*many(4), video(4, PLAIN | {"loud": -30})])
    assert "3 words" not in text and "words in a caption 3" in text
    loud = next(part for line in text.splitlines() for part in line.split("; ") if "LUFS" in part)
    assert loud.startswith("- Effects: loudness -1") and "(-3" in loud and loud.endswith("4 of 5")
    assert "In none of them: " in text and "jump cuts" in text.split("In none of them")[1]


def test_a_number_that_wanders_is_no_target():
    text = sheet([video(i, PLAIN | {"tempo": t}) for i, t in enumerate((80, 100, 125, 150))])
    assert "tempo" in text.split("no target")[1] and "tempo" not in text.split("no target")[0]
    assert re.search(r"tempo 8\d to 15\d BPM$", text, re.M)  # a middle would be taken for what they share


def test_a_long_video_counts_no_more_than_a_short_one():
    short, long = (next(t.middle for t in style.traits([*many(4), video(9, OTHER, length)]) if t.name == "shot") for length in (30_000, 300_000))
    assert long == pytest.approx(short, rel=0.1)


def test_a_video_without_sound_leaves_the_others_to_speak():
    silent = video(4, whole=True)
    silent["source"]["sound"] = False
    silent["events"] = [e for e in silent["events"] if e["track"] in ("picture", "text")]
    text = sheet([*many(4), Video(silent)])
    assert "Not measured, or no sound: voice (v4.mp4), music (v4.mp4), effects (v4.mp4)" in text
    assert "LUFS" in text and "tempo 1" in text and "3 of 5" not in text


# One style or two


def test_two_makers_are_told_apart():
    pile = [*many(3), *many(3, 10, other=True)]
    assert split(pile)[0] == [0, 1, 2]
    text = sheet([pile[i] for i in (0, 3, 1, 4, 2, 5)])
    assert "two styles" in text and "A: v0.mp4, v1.mp4, v2.mp4." in text and "B: v10.mp4, v11.mp4, v12.mp4." in text
    assert "yellow" in text and "red" in text and "Habits" not in text


def test_one_maker_stays_one_style():
    assert not [first for first in range(0, 36, 6) if split(many(6, first)) or "unlike" in sheet(many(6, first))]


def test_a_single_odd_video_is_named_and_not_called_a_style():
    pile = [*many(5), made(10, other=True)]
    assert split(pile) is None and "v10.mp4 is unlike the others" in sheet(pile)


# One more video


def test_a_further_video_of_the_same_maker_fits():
    fits = [outside(many(5, first), made(first + 5)) for first in range(0, 36, 6)]
    assert sum(len(rows) for rows, _ in fits) <= 0.1 * sum(compared for _, compared in fits)


def test_check_says_where_a_video_leaves_and_by_how_much():
    text = check(many(5, habit=0.9), video(20, OTHER | {"zooms": 0.9}))
    assert re.search(r"- tempo: (7|8)\d here, theirs 1[01]\d BPM \(1\d\d to 1\d\d\), 0.7 times as much. Fits from \d+ to \d+", text)
    assert "newest word: red here, theirs yellow in 5 of 5" in text
    assert "habit not kept" in text and "whoosh 40 ms before" in text
    assert text.splitlines()[2].startswith("- tempo") and "words in a caption" not in text


def test_check_says_when_there_is_no_style_to_leave():
    unlike = [style.Stranger({"shot": a, "pace": b, "loud": c, "music": d}, {"size": e}, [], {}) for a, b, c, d, e in ((0.4, 250, -9, 100, "close-up"), (12, 90, -30, 5, "long shot"))]
    assert style.closeness(unlike) < 20 and style.closeness(many(3)) > 95
    assert "It fits in:" in check(many(4), made(7)) and "It fits in:" not in check(many(4), made(7, other=True))
    odd = [made(0), video(1, OTHER | {"shot": 300, "wpm": 90})]
    assert "have no style of their own" in check(odd, made(3)) or style.closeness(odd) >= 80


# Against unrelated videos


def test_what_several_share_is_told_with_how_often_and_whether_others_have_it():
    videos = many(3)
    for v, count in zip(videos, (3, 1, 4)):
        v.things = v.things | {"fade out": count, "impact": count}
    try:
        text = sheet(videos)
    finally:
        made.cache_clear()
    apart = text.split("## What sets them apart")[1].split("##")[0]
    assert "fade out in 3 of 3, 3/1/4 times: in " in apart and "impact in 3 of 3, 3/1/4 times" in apart


def test_each_video_has_a_line_of_its_own():
    lines = sheet(many(3)).splitlines()
    assert lines[1].startswith("- v0.mp4: 0:30; 1080x1920; ") and "words from 0:0" in lines[1] and "music from 0:00" in lines[1]


def test_what_most_videos_do_is_no_habit_of_a_maker(monkeypatch):
    videos = many(5, habit=0.8)
    usual = [s._replace(habits={"whoosh zoom": True}) for s in style.strangers()]
    monkeypatch.setattr(style, "strangers", lambda: usual)
    text = sheet(videos)
    assert "none that can be proven" in text and "no habit of theirs" in text


def test_the_same_film_twice_counts_once(tmp_path, capsys):
    for name, seed in (("a.mp4", 1), ("b.mp4", 1), ("c.mp4", 2)):
        row = video(seed, name=name, whole=True)
        row["source"]["id"] = name
        Pack(tmp_path / f"{name}.pavfmt", row).save()
    main(["style", str(tmp_path)])  # a folder stands for the packs in it
    told = capsys.readouterr().out
    assert told.startswith("# Style of 2 videos") and "b.mp4 is a.mp4 once more" in told


def test_check_compares_with_the_closer_of_two_styles():
    text = check([*many(3), *many(3, 10, other=True)], made(20, other=True))
    assert "the closer of two styles (v10.mp4, v11.mp4, v12.mp4)" in text and "tempo" not in text


# The command


def test_the_command_is_short_and_takes_packs_or_videos(tmp_path, capsys):
    for i in range(6):
        Pack(tmp_path / f"v{i}.mp4.pavfmt", video(i, habit=0.8, whole=True)).save()
    packs = [str(tmp_path / f"v{i}.mp4") for i in range(5)]
    main(["style", *packs])
    out = capsys.readouterr().out
    assert out.startswith("# Style of 5 videos") and len(out) < 4000
    main(["style", *packs, "--check", str(tmp_path / "v5.mp4")])
    assert capsys.readouterr().out.startswith("# v5.mp4 against the style of 5 videos")
    with pytest.raises(SystemExit, match="two or more different videos"):
        main(["style", packs[0], packs[0]])
