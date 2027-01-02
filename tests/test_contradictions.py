"""Every rule finds its contradiction, and a pack that fits together has none."""

import importlib.util
from pathlib import Path

import pytest

from pavfmt.brief import STAGES, render

spec = importlib.util.spec_from_file_location("contradictions", Path(__file__).parents[1] / "evals/contradictions.py")
contradictions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contradictions)


def event(track, kind, start, end=None, conf=0.9, id="", **data) -> dict:
    return {"id": id or f"{kind}{start}", "track": track, "kind": kind, "start": start, "end": start if end is None else end, "conf": conf, "err": 20, "by": "", "data": data}


def shot(n, start, end, **data) -> dict:
    return event("picture", "shot", start, end, id=f"S{n:02d}", **{"n": n, "setup": n, "movement": "some", "colours": ["#204060"], "brightness": 40, "living": 0.1, "faces": 0} | data)


def text(words, start, end, box=(100, 100, 200, 30), **data) -> dict:
    return event("text", "text", start, end, **{"text": words, "box": list(box), "height": 30, "colour": "white", "role": "title", "enter": "cut", "exit": "cut"} | data)


def camera(move, start, end, amount, **data) -> dict:
    return event("picture", "camera", start, end, id=f"camera{move}{start}", **{"move": move, "amount": amount, "ease": "linear", "curve": ["linear"], "made_by": "edit"} | data)


def word(said, start, end, speaker="V1") -> dict:
    return event("voice", "word", start, end, text=said, speaker=speaker)


def part(label, start, end, level) -> dict:
    return event("music", "section", start, end, label=label, level=level, bass=True)


def move(start, end, a, b, **data) -> dict:
    return event("picture", "move", start, end, **{"box_from": list(a), "box_to": list(b), "ease": "linear", "curve": ["linear"]} | data)


SHOTS = [shot(1, 0, 4000), shot(2, 4000, 12000), event("picture", "cut", 4000, frame=100)]
MUSIC = [event("music", "music", 0, 12000, tempo=120, beats_per_bar=4, character="even level"), *(event("music", "beat", t, down=t % 2000 == 0, bar=t // 2000 + 1) for t in range(0, 12000, 500))]
PARTS = [part("intro", 0, 4000, -6), part("steady", 4000, 12000, 0)]
CLEAN = [*SHOTS, *MUSIC, *PARTS, text("hello there", 1000, 3000), camera("zoom_in", 4000, 8000, 1.3), event("sound", "effect", 9000, 9200, shape="pop", onset=9000, peak=9010, level=12), word("yes", 5000, 5300)]


def found(events, absent=(), links=(), sync=None) -> list[str]:
    source = {"file": "a.mp4", "path": "a.mp4", "width": 1000, "height": 600, "fps": 25, "frames": 300, "duration": 12000, "sound": True, "measured": list(STAGES)}
    pack = {"version": 2, "source": source, "events": sorted(events, key=lambda e: e["start"]), "links": list(links), "sync": sync or {}, "absent": list(absent), "warnings": [], "pictures": []}
    return [kind for kind, *_ in contradictions.check(pack, render(pack, []))]


def test_what_fits_together_is_left_alone():
    assert found(CLEAN, absent=["frozen footage"]) == []
    unsure = camera("zoom_out", 4500, 7500, 1.3) | {"conf": 0.5}
    assert found([*CLEAN, unsure]) == []  # a ? contradicts nothing
    missed = event("sound", "gap", 0, 12000, what="sound effects under the music: short and soft ones are missed")
    assert found([*CLEAN, missed], absent=["frozen footage"]) == []  # what is not known may be there


@pytest.mark.parametrize(
    "kind, events, more",
    [
        ("opposite ways at once", [*CLEAN, camera("zoom_out", 5000, 7000, 1.3)], {}),
        ("told twice, with two amounts", [*CLEAN, camera("zoom_in", 5000, 7000, 1.8)], {}),
        ("drawn on a computer", [shot(1, 0, 12000, made="graphics", camera="sways")], {}),
        ("looked for and not found", CLEAN, {"absent": ["camera movement"]}),
        ("most of a shot is living", [shot(1, 0, 12000, movement="much", living=0.9)], {"absent": ["things that travel, scale or turn inside a shot"]}),
        ("frozen, and moving", [*CLEAN, event("picture", "freeze", 5000, 7000)], {}),
        ("one thing goes two ways", [*SHOTS, move(5000, 6000, (100, 100, 90, 90), (600, 100, 90, 90)), move(5100, 6000, (100, 100, 90, 90), (400, 400, 90, 90), scale=0.5), move(5050, 6000, (110, 100, 90, 90), (20, 100, 90, 90))], {}),
        ("grows by its scale", [*SHOTS, move(5000, 6000, (300, 200, 200, 200), (350, 250, 100, 100), scale=2.0)], {}),
        ("comes twice without leaving", [*SHOTS, *(event("picture", "appear", t, box=[300, 200, 200, 200], style="cut") for t in (5000, 7000))], {}),
        ("after its shot is over", [*SHOTS, move(3000, 6000, (100, 100, 200, 200), (700, 100, 200, 200))], {}),
        ("hard cut and another join", [*SHOTS, event("picture", "transition", 3900, 4300, type="dissolve")], {}),
        ("leaves by a movement or a fade", [*SHOTS, text("hello there", 500, 1500, exit="slide"), text("hello there", 1700, 3000)], {}),
        ("told twice at the same time", [*SHOTS, text("hello there", 500, 2500), text("hello", 700, 2500, (100, 100, 100, 30))], {}),
        ("as two with hardly a gap", [*SHOTS, text("hello there", 500, 1500), text("hello there", 1520, 3000)], {}),
        ("stands over a cut told as two", [*SHOTS, text("hello there", 500, 4000), text("hello there", 4000, 6000)], {}),
        ("print in the scene that stays", [*SHOTS, text("hello there", 500, 6000, role="scene")], {}),
        ("one text with two roles", [*SHOTS, text("hello there", 500, 1500), text("hello there", 5000, 6000, role="label")], {}),
        ("a number that runs", [*SHOTS, text("1.2.3", 500, 1500, counts={"from": "1.2.3.4.5.6", "to": "5"})], {}),
        ("letters higher than the line", [*SHOTS, text("hello there", 500, 1500, height=50)], {}),
        ("text outside the picture", [*SHOTS, text("hello there", 500, 1500, (1200, 100, 200, 30))], {}),
        ("silence, and a sound in it", [*SHOTS, event("sound", "silence", 5000, 8000), word("yes", 6000, 6300)], {}),
        ("nothing on screen to match", [*SHOTS, event("sound", "effect", 4020, 4200, id="e", shape="pop", onset=4020, peak=4025, level=9)], {"sync": {"unpaired_sounds": ["e"]}}),
        ("two sounds at the same moment", [*CLEAN, event("sound", "effect", 9010, 9300, shape="click", onset=9010, peak=9020, level=9)], {}),
        ("where there is no music", [*SHOTS, event("sound", "duck", 5000, 8000, depth=10)], {}),
        ("the gap to the picture", CLEAN, {"links": [{"sound": "effect9000", "picture": "cut4000", "moment": "cut", "point": "onset", "offset": 20, "conf": 0.9, "also": []}]}),
        ("drop that is quieter", [*SHOTS, *MUSIC, part("steady", 0, 4000, 0), part("drop", 4000, 12000, -6)], {}),
        ("build that leads to something quieter", [*SHOTS, *MUSIC, part("build", 0, 4000, 0), part("steady", 4000, 12000, -6)], {}),
        ("intro that is not first", [*SHOTS, *MUSIC, part("steady", 0, 4000, 0), part("intro", 4000, 12000, 0)], {}),
        ("even level, but its parts", [*SHOTS, *MUSIC, part("steady", 0, 4000, 0), part("break", 4000, 12000, -12)], {}),
        ("no clear hits", [*SHOTS, MUSIC[0] | {"data": {"tempo": 120, "character": "no clear hits"}}, *MUSIC[1:]], {}),
        ("beats or parts where", [*SHOTS, *MUSIC[1:]], {}),
        ("tempo and beats", [*SHOTS, MUSIC[0] | {"data": {"tempo": 90}}, *MUSIC[1:]], {}),
        ("two words at once", [*SHOTS, word("yes", 5000, 5400), word("no", 5100, 5500)], {}),
        ("one sentence said by two", [*SHOTS, event("voice", "speech", 5000, 5900, text="I am", speaker="V1"), event("voice", "speech", 6100, 7000, text="on my way.", speaker="V2")], {}),
        ("a sound is named a voice", CLEAN[:-1] + [event("sound", "ambience", 0, 12000, labels=[["Singing", 0.8]], level=-20)], {"absent": ["Voice: nobody speaks or sings words."]}),
        ("a pause with a word", [*SHOTS, event("voice", "pause", 5000, 7000), word("yes", 5800, 6100)], {}),
        ("no faces, but people", [shot(1, 0, 12000, faces=2)], {"absent": ["No faces: 8 frames were searched, at least one per shot."]}),
        ("one person twice", [shot(1, 0, 12000, faces=2, people=[{"person": 1, "box": [0, 0, 90, 90], "where": "left", "conf": 0.9}, {"person": 1, "box": [500, 0, 90, 90], "where": "right", "conf": 0.9}])], {}),
        ("with two names", [*SHOTS, *(event("picture", "name", t, t + 500, name=n, sure=True, person=1, signs=[]) for t, n in ((500, "Ann Lee"), (5000, "Bob Ray")))], {}),
        ("does not fit the face", [shot(1, 0, 12000, faces=1, size="close-up", people=[{"person": 1, "box": [0, 0, 20, 30], "where": "left", "conf": 0.9}])], {}),
    ],
)
def test_each_contradiction_is_found(kind, events, more):
    assert any(kind in k for k in found(events, **more)), found(events, **more)


def test_lines_of_the_brief_that_do_not_add_up():
    source = {"file": "a.mp4", "path": "a.mp4", "width": 1000, "height": 600, "fps": 25, "frames": 300, "duration": 12000, "sound": True}
    brief = "Counted: 5 shots (7 hard cuts, 5 other joins)\n- Beat: none of 4 hard cuts within 60 ms of a beat.\n- Pace: Mean by thirds of the video: 1.00, 9.00, 2.00 s.\nS01 0.00-4.00 (4.00 s)\n  picture: some movement · camera still · camera pans left 300 px\n"
    kinds = [kind for kind, *_ in contradictions.check({"source": source, "events": SHOTS, "links": []}, brief)]
    assert len(kinds) == 4 and sum("camera still" in k for k in kinds) == 1
