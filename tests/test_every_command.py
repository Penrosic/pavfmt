"""Every command on a pack that was really measured. Packs made up in the other tests lack what nobody thought of: a command can pass all of them and fail on every real video."""

import json
import re
import shutil
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from pavfmt import cli, mcp, reframe
from pavfmt.brief import SPOKEN
from pavfmt.core import Job
from pavfmt.look import look
from pavfmt.pack import SCHEMA, Pack, fingerprint, folder_for, stamp

MEASURED = Path(__file__).with_name("measured.json")  # made by evals/measured.py

# What each tool is asked, as an app would. {v} is the video, {w} another one, {out} a folder for what is made
ASKED = {
    "watch": [{"video": "{v}"}, {"video": "{v}", "part": "1-3"}, {"video": "{dir}"}],
    "at": [{"video": "{v}", "what": ["1.2", "2-5", "lamp"]}],
    "look": [{"video": "{v}", "what": ["1.2"]}, {"video": "{v}", "what": ["lamp"], "box": "10,10,200,100"}, {"video": "{v}", "what": ["3-3.2"], "every": True}, {"video": "{v}", "what": ["1", "6"], "diff": True}, {"video": "{v}", "what": ["1.2", "6"], "save": "{out}/frames"}],
    "listen": [{"video": "{v}", "what": ["lamp"]}],
    "open": [{"video": "{v}", "files": ["sheets/01.webp", "brief.md"]}],
    "ask": [{"video": "{v}", "question": [one]} for one in (
        "Which colours does the second shot have?", "Who talks, and what is said?", "What is written on the screen?", "How many cuts are there, and when?", "What is heard at the cut?",
        "Does the camera move?", "What does the mouse click on?", "Is there a person in the picture?", "How fast is the music?", "What happens at 5 seconds?", "Is there a submarine?")],
    "find": [{"where": "{v}", "words": ["lamp"]}, {"where": "{dir}"}, {"where": "{dir}", "words": ["a white page", "orange"]}, {"where": "{v}", "words": ["submarine"]}, {"where": "{v}", "image": "{v}.pavfmt/look/6.00.webp"}]
    + [{"where": "{v}", "kind": kind} for kind in ("said", "shown", "sound", "music", "person", "picture", "note")],
    "words": [{"video": "{v}", "words": ["Nora Kettleby", "lamp -> Lampe", "V1 is Nora"]}],
    "steps": [{"video": "{v}", "save": "{out}/slides.pdf"}],
    "compare": [{"original": "{v}", "copy": "{w}"}],
    "check": [{"video": "{v}", "save": "{out}/safe.mp4", "all": True}],
    "tidy": [{"video": "{v}"}, {"video": "{v}", "also": ["0.5-1"], "save": "{out}/tidy.mp4"}],
    "trim": [{"video": "{v}", "stays": ["0:01-0:03", "0:08-end"], "save": "{out}/short.mp4"}, {"video": "{v}", "without": ["2-5"], "save": "{out}/rest.mp4"}],
    "captions": [{"video": "{v}", "as": kind} for kind in ("srt", "vtt", "ass", "txt")] + [{"video": "{v}", "look": "words", "fix": ["lamp=lantern"], "save": "{out}/said.mp4"}],
    "chapters": [{"video": "{v}"}, {"video": "{v}", "titles": ["0:00 One", "0:04 Two"]}],
    "talk": [{"video": "{v}"}],
    "export": [{"video": "{v}", "out": "{out}"}],
    "report": [{"video": "{v}"}],
    "reframe": [{"video": "{v}", "to": "1:1", "set": ["S01=whole", "S02=fit"]}, {"video": "{v}", "to": "1:1", "set": ["S01=whole", "S02=fit"], "out": "{out}/square.mp4"}],
    "build": [{"video": "{v}", "stretch": "3-5"}],
    "render": [{"page": "{out}/nothing.html"}],  # a page that plays needs a browser: test_build has it
    "style": [{"videos": ["{v}", "{w}"]}, {"videos": ["{dir}"], "check": "{w}"}],
    "note": [{"video": "{v}"}, {"video": "{v}", "lines": ["A lamp is shown", "S01 a woman smiles", "4-5 a page opens"]}],
    "answer": [{"video": "{v}"}, {"video": "{v}", "said": ["1 yes, rest no"], "by": "Test 9"}],
    "help": [{"page": name} for name in ("find", "tidy", "breakdown")],
}  # fmt: skip
REFUSED = {  # a sentence is the right end here. All others must answer, or a command that gives up too early would pass
    "chapters": "no three parts of 10 s|has to last 10 s",
    "render": "There is no file .*nothing.html",
}


def film(path: Path, source: dict, cut: float) -> None:
    """Something to look at and to hear as long and as large as what was measured: a bar that moves, then pages that stand still, and a hum."""
    with av.open(str(path), "w") as box:
        rate = Fraction(source["fps"]).limit_denominator(1001)
        wide, high = source["width"], source["height"]
        pictures, sound = box.add_stream("libx264", rate, width=wide, height=high, pix_fmt="yuv420p", options={"preset": "ultrafast"}), box.add_stream("aac", 48000, layout="stereo")
        grounds = [cv2.resize(np.random.default_rng(0).integers(40, 130, (9, 16, 3), np.uint8), (wide, high)), np.full((high, wide, 3), 240, np.uint8)]
        for row in range(high // 10, high - 40, high // 12):  # lines of a page
            cv2.putText(grounds[1], "Lamp settings and more " * 2, (wide // 12, row + 20), cv2.FONT_HERSHEY_SIMPLEX, high / 700, (40, 44, 60), 1, cv2.LINE_AA)
        cv2.rectangle(grounds[1], (wide // 2, high // 2), (wide * 3 // 4, high * 5 // 8), (60, 110, 240), -1)
        for i in range(source["frames"]):
            image = grounds[i * 1000 / source["fps"] >= cut].copy()
            if i * 1000 / source["fps"] < cut:
                cv2.rectangle(image, (40 + 2 * (i % 90), 200), (120 + 2 * (i % 90), 240), (30, 60, 160), -1)
            box.mux(pictures.encode(av.VideoFrame.from_ndarray(image, "rgb24")))
        t = np.arange(round(source["duration"] * 48)) / 48000
        block = av.AudioFrame.from_ndarray(np.tile(np.float32(0.2 * np.sin(880 * np.pi * t) * (np.sin(7 * t) > 0)), (2, 1)), "fltp", "stereo")
        block.sample_rate, block.pts = 48000, 0
        box.mux([*sound.encode(block), *pictures.encode(None), *sound.encode(None)])


@pytest.fixture(scope="module")
def measured(tmp_path_factory) -> Path:
    """A folder with three videos and their packs. The others are other edits of the first: the last cut comes later, and texts are gone."""
    timeline, place = json.loads(MEASURED.read_text("utf-8")), tmp_path_factory.mktemp("measured")
    cut = next(e["start"] for e in timeline["events"] if e["kind"] == "cut")
    for n, name in enumerate(("one.mp4", "two.mp4", "three.mp4")):
        video, folder = place / name, folder_for(place / name)
        film(video, timeline["source"], cut) if name == "one.mp4" else video.write_bytes((place / "one.mp4").read_bytes() + bytes(8 * n))  # another file
        folder.mkdir()
        made = json.loads(json.dumps(timeline))
        made["source"] |= {"file": name, "path": f"../{name}", "stamp": stamp(video), "id": fingerprint(video)}
        if not n:
            next(e for e in reversed(made["events"]) if e["kind"] == "text")["conf"] = 0.5  # something to settle with `answer`
            made = cli.finish(made, Job(video, folder), folder)
        else:
            last = max(e["start"] for e in made["events"] if e["kind"] == "cut")
            for e in made["events"]:
                if e["kind"] in ("shot", "cut"):
                    e |= {side: e[side] + 700 * n for side in ("start", "end") if e[side] == last}
            made["events"] = [e for e in made["events"] if e["id"] not in [e["id"] for e in made["events"] if e["kind"] == "text"][-n:]]
            shutil.copytree(folder_for(place / "one.mp4"), folder, dirs_exist_ok=True)
            made["pictures"] = json.loads((folder / "timeline.json").read_text("utf-8"))["pictures"]
        Pack(folder, made).save()
        if not n:
            look(Pack(folder), "6")  # a screenshot to search for
    return place


@pytest.fixture(scope="module")
def recorded(measured, tmp_path_factory) -> Path:
    """The same as recordings without a picture."""
    place = tmp_path_factory.mktemp("recorded")
    for name in ("one", "two"):
        sound, folder = place / f"{name}.m4a", folder_for(place / f"{name}.m4a")
        with av.open(str(measured / f"{name}.mp4")) as film, av.open(str(sound), "w") as box:
            copied = box.add_stream_from_template(film.streams.audio[0])
            for packet in film.demux(audio=0):
                if packet.dts is not None:
                    packet.stream = copied
                    box.mux(packet)
        sound.write_bytes(sound.read_bytes() + bytes(8 * (name == "two")))  # another file
        made = json.loads((folder_for(measured / f"{name}.mp4") / "timeline.json").read_text("utf-8"))
        made["events"] = [e for e in made["events"] if e["track"] in ("voice", "music", "sound")]
        next(e for e in made["events"] if e["kind"] == "effect")["conf"] = 0.5
        made["source"] |= {"file": sound.name, "path": f"../{sound.name}", "stamp": stamp(sound), "id": fingerprint(sound), "picture": False, "width": 0, "height": 0, "fps": 25.0, "frames": 1, "measured": ["speech", "music", "sound"]}
        folder.mkdir()
        made["pictures"] = []
        Pack(folder, cli.finish(made, Job(sound, folder), folder)).save()
    return place


def test_the_measured_pack_is_as_the_analysers_make_them_now_and_says_nothing_of_where_it_was_made():
    text = MEASURED.read_text("utf-8")
    timeline = json.loads(text)
    assert timeline["version"] == SCHEMA, "packs hold something new: python evals/measured.py"
    assert {"shot", "cut", "text", "word", "speech", "effect", "music", "beat", "loudness"} <= {e["kind"] for e in timeline["events"]}
    assert {"colours", "living", "setup", "people", "camera", "brightness"} <= set().union(*(e["data"] for e in timeline["events"] if e["kind"] == "shot"))
    assert not re.search(r"[A-Za-z]:[\\/]|/home/|/Users/|\\\\", text) and len(text) < 60_000


def test_every_tool_is_asked_something():
    assert ASKED.keys() == mcp.TOOLS.keys(), "give a new command its line in ASKED"


@pytest.mark.parametrize("of, name", [*(("films", name) for name in ASKED), *(("recordings", name) for name in ASKED if name != "watch")])
def test_a_command_answers_or_refuses_in_a_sentence(request, tmp_path, monkeypatch, capsys, of, name):
    shutil.copytree(request.getfixturevalue("measured" if of == "films" else "recorded"), tmp_path / "films")
    (tmp_path / "out").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(reframe, "watch", lambda *_: reframe.Seen(np.arange(0, 8000, 100.0), np.zeros((0, 16)), np.zeros((80, 18, 32), np.uint8)))  # the model that looks for faces is no part of this
    kind = "mp4" if of == "films" else "m4a"
    places = {"v": tmp_path / "films" / f"one.{kind}", "w": tmp_path / "films" / f"two.{kind}", "dir": tmp_path / "films", "out": tmp_path / "out"}
    fill = lambda x: [fill(y) for y in x] if isinstance(x, list) else re.sub(r"\{(\w+)\}", lambda m: str(places[m[1]]), x.replace(".mp4", f".{kind}")) if isinstance(x, str) else x
    for given in ASKED[name]:
        try:
            options, rest = mcp.command(name, {key: fill(value) for key, value in given.items()})
            if name == "open":
                told = str(mcp.opened(rest[0], rest[1:]))
            elif name == "help":
                told = mcp.page(rest[0])
            else:
                cli.main([*([] if name == "watch" else [name]), *options, *rest])
                told = capsys.readouterr().out
        except SystemExit as said:
            assert isinstance(said.code, str) and len(said.code.split()) > 3 and "Error" not in said.code, f"{given}: {said.code!r}"
            assert re.search(REFUSED.get(name, "^never$") if of == "films" else "has no picture|only sound|There is no (file|sheets)|" + REFUSED.get(name, "no picture|needs two or more different"), said.code), f"{given}: {said.code}"
        else:
            assert len(told.strip()) > 20, f"{given}: {told!r}"
            assert of == "films" or name == "help" or not re.search("pavfmt look|Open these|Who and what is seen| 0 frames", told), f"{given}: there is nothing to look at\n{told}"
            assert told.count(SPOKEN) < 2 and (told.rstrip().endswith(SPOKEN) or name in ("open", "help") or not re.search(r"\d\.\d\d-\d+\.\d\d", told)), f"{given}: a small model reads its times as minutes"


def test_no_kind_of_event_with_any_of_its_fields_stops_a_command(measured, tmp_path, monkeypatch, capsys):
    """tests/vocabulary.json holds every kind that was ever measured with every field it ever had. One name for two things once stopped `at` on each movement that comes again."""
    shutil.copytree(measured, tmp_path / "films")
    monkeypatch.chdir(tmp_path)
    video, known = tmp_path / "films" / "one.mp4", json.loads(Path(__file__).with_name("vocabulary.json").read_text("utf-8"))
    pack = Pack(folder_for(video))
    first = next(e for e in pack.timeline["events"] if e["kind"] == "shot")
    for e in known:
        if e["kind"] == "shot":
            first["data"] = e["data"] | first["data"]
    pack.timeline["events"] += [e | {"id": f"{e['kind']}-{n}", "err": 5, "by": "test"} for n, e in enumerate(known) if e["kind"] != "shot"]
    pack.save()
    length = pack.timeline["source"]["duration"] / 1000
    asked = [("watch", {}), ("at", {"what": [f"0-{length}", "1.2", "3.0"]}), ("export", {}), ("report", {}), ("check", {}), ("note", {})]
    asked += [("find", {"where": str(video), "kind": kind}) for kind in ("said", "shown", "sound", "music", "person", "picture")]
    asked += [("ask", {"question": [f"What {kind}?"]}) for kind in ("moves", "is heard", "does the camera do", "is clicked", "is written", "is said", "happens from 0 to 9 seconds", "is the music like")]
    for name, more in asked:
        options, rest = mcp.command(name, more if name == "find" else {"video": str(video)} | more)
        cli.main([*([] if name == "watch" else [name]), *options, *rest])
        assert len(capsys.readouterr().out) > 20, f"{name} {more}"
