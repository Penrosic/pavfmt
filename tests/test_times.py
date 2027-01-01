import math

import pytest

from pavfmt import notes, times
from pavfmt.pack import SCHEMA, Pack


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        ("75", 75, 75),
        ("75.5", 75.5, 75.5),
        ("75s", 75, 75),
        ("75.5 sec", 75.5, 75.5),
        ("0:12", 12, 12),
        ("00:00:12", 12, 12),
        ("1:15", 75, 75),
        ("1:15.5", 75.5, 75.5),
        ("1:02:03", 3723, 3723),
        ("75:30", 4530, 4530),
        ("1m15s", 75, 75),
        ("1h2m3.5s", 3723.5, 3723.5),
        ("2m", 120, 120),
        ("6.4-7.1", 6.4, 7.1),
        ("1:15-1:20", 75, 80),
        ("1:15–1:20.5", 75, 80.5),
        ("1:02:03 — 1:02:05", 3723, 3725),
        ("1m15s-80", 75, 80),
        ("1:15-20", 75, 80),
        ("1:02:03-10", 3723, 3730),
    ],
)
def test_times_as_people_write_them(text, start, end):
    assert times.read(text) == (pytest.approx(start * 1000), pytest.approx(end * 1000))
    assert times.when(text) == times.read(text)


@pytest.mark.parametrize("text", ["", "-", "s", "1:75", "1:2:3:4", "12:5", "1:60:00", "one", "1.2.3", "75x", "-5", "1:15-", "19 generations", "3-2-1", "१:१५"])
def test_what_is_no_time(text):
    assert times.read(text) is None
    with pytest.raises(SystemExit, match="1:15"):
        times.when(text)


def test_a_stretch_that_ends_before_it_starts_is_told():
    assert times.read("7-6") is None
    with pytest.raises(SystemExit, match="7-6 ends before it starts"):
        times.when("7-6")


def test_a_clock_or_a_bare_number_is_a_time_only_inside_the_video():
    inside = lambda text: times.read(text, 24_000) is not None
    assert inside("0:12") and inside("23") and inside("99.5") and inside("99s") and inside("0:20-0:30")
    assert not inside("18:42") and not inside("2026") and not inside("1:15-1:20")
    assert times.read("18:42", math.inf) == (1_122_000, 1_122_000)


def test_the_clock_stands_beside_the_seconds_from_two_minutes_on():
    assert [times.on_clock(ms) for ms in (0, 119_999, 120_000, 1_325_400, 3_723_900)] == ["", "", " (2:00)", " (22:05)", " (1:02:03)"]


def test_every_line_of_a_long_video_has_it_once():
    from pavfmt import brief, find

    event = lambda kind, a, b, track, **data: {"id": f"{kind}{a}", "track": track, "kind": kind, "start": a, "end": b, "data": data}
    shots = [event("shot", t, t + 100_000, "picture", n=t // 100_000 + 1) | {"id": f"S{t // 100_000 + 1:02d}"} for t in range(0, 1_400_000, 100_000)]
    said = [event(kind, a, a + 900, "voice", text=text, speaker="V1") for a, text in ((5000, "early"), (1_325_400, "late"), (1_325_950, "later")) for kind in ("speech", "word")]
    source = {"file": "a.mp4", "width": 180, "height": 320, "fps": 25, "frames": 35_000, "duration": 1_400_000, "sound": True, "measured": ["shots", "speech"]}
    made = {"source": source, "events": [*shots, *said], "parts": [[0, 700_000], [700_000, 1_400_000]]}
    near = brief.around(made, 1_320_000, 1_327_000).splitlines()
    assert near[0].startswith("1320.00-1327.00 (22:00) · S14") and [line.count("(22:0") for line in near[1:]] == [1, 0, 0, 0]  # not again while it is the same
    assert find.lines(made, [], "late").startswith("1325.40-1326.30 (22:05) said in S14") and "(0:" not in find.lines(made, [], "early")
    overview, part = brief.render(made, []), brief.render(made, [], 1)
    assert "parts/02.md 700.00-1400.00 (11:40)" in overview and "  1325.40 (22:05) V1: “late”" in overview and "  5.00 V1: “early”" in overview
    assert "part 2 of 2, 700.00-1400.00 (11:40)" in part and "S14 1300.00-1400.00 (21:40)" in part


def pack(folder):
    shown = {"id": "text1", "track": "text", "kind": "text", "start": 2000, "end": 20_000, "data": {"text": "18:42", "box": [0, 0, 9, 9], "role": "label"}}
    shot = {"id": "S01", "track": "picture", "kind": "shot", "start": 0, "end": 24_000, "data": {"n": 1}}
    source = {"file": "a.mp4", "path": "../a.mp4", "width": 180, "height": 320, "fps": 25, "frames": 600, "duration": 24_000, "sound": True, "measured": []}
    return Pack(folder, {"version": SCHEMA, "source": source, "events": [shot, shown], "links": [], "sync": {}, "absent": [], "warnings": [], "pictures": []})


def test_every_command_takes_them_and_a_clock_in_the_picture_is_still_found(tmp_path):
    p = pack(tmp_path)
    assert notes.at(p, "0:12").startswith("12.00 · S01") and notes.at(p, "12s") == notes.at(p, "12") and notes.at(p, "0:10–0:14").startswith("10.00-14.00 · S01")
    assert "shown in S01: “18:42”" in notes.at(p, "18:42")
    assert notes.asked(p, ["0:12", "18:42", "0:10-0:14,3"]) == ["0:12", "18:42", "0:10-0:14", "3"]
    assert notes.moments(p, ["0:12", "0:10-14", "18:42"], spans=False) == ["12.000", "10.000-14.000", "11.00"]
    (tmp_path / "sheet.webp").write_bytes(b"")
    p.timeline["pictures"] = [{"file": "sheet.webp", "kind": "sheets", "start": 0, "end": 24_000}]
    found = notes.finding(p, "0:10-0:14 | sheet.webp | A man waves", {})
    assert (found["target"], found["start"], found["end"]) == ("10.00-14.00", 10_000, 14_000)
