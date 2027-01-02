import base64
import hashlib
import io
import json
import re
import shutil

import numpy as np
import pytest
from PIL import Image
from test_pack import SHOTS, event, pack, timeline, video  # noqa: F401

from pavfmt import report, sheets
from pavfmt.brief import FULL, Brief
from pavfmt.cli import main
from pavfmt.pack import Pack


def rows(events, findings=(), **more) -> list[dict]:
    return report.rows(Brief(timeline([*SHOTS, *events], **more), list(findings), FULL, 0, 3000))


def read(folder) -> tuple[str, dict]:
    text = (folder / "report.html").read_text("utf-8")
    return text, json.loads(re.search(r'id="data">(.*?)</script>', text, re.S)[1])


@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1920), (1920, 804), (320, 240), (90, 160)])
def test_every_frame_comes_back_from_its_sheet_without_what_is_written_around_it(size):
    w, h = sheets.slot(size[0] / size[1], sheets.CELL)
    shades = [40 + 20 * n for n in range(8)]
    frame = lambda shade, places=1: sheets.shrink(np.full((size[1], size[0], 3), shade, np.uint8), places * w - 2, places * (h + sheets.TILE) - sheets.TILE)
    page = sheets.sheet([sheets.Cell(100.0 * n, frame(s), n) for n, s in enumerate(shades)], w, h, 4)
    for n, shade in enumerate(shades):
        found = np.asarray(sheets.cell(page, (n % 4, n // 4, 1), size))
        assert (found == shade).all() and abs(found.shape[1] / found.shape[0] - size[0] / size[1]) < 0.05
    large = frame(90, 2)  # packs of an earlier version hold frames of two by two places
    page.paste(Image.fromarray(large), (w + (2 * w - 2 - large.shape[1]) // 2, sheets.TILE + (2 * h + sheets.TILE - large.shape[0]) // 2))
    assert (np.asarray(sheets.cell(page, (1, 0, 2), size)) == 90).all()


def test_a_thing_that_is_unsure_is_marked_and_not_told_with_a_question_mark():
    blue, green = event("effect", 1500, 1600, "sound", shape="whoosh", level=14), event("effect", 1700, 1800, "sound", shape="click", labels=[["Ding", 0.52]])
    blue["conf"] = 0.3
    whoosh, click = (r for r in rows([blue, green]) if r["k"] == "sound")
    assert (whoosh["q"], whoosh["s"], whoosh["m"]) == (1, "whoosh", "14 dB over the rest")
    assert "q" not in click and (click["s"], click["m"]) == ("click", "Ding (52% sure)")


def test_a_sound_without_a_shape_is_told_by_the_name_it_may_have_and_then_by_its_pitch():
    groan = event("effect", 100, 300, "sound", shape="other", band=[110, 1530], level=10, labels=[["Groan", 0.67], ["Wood", 0.4], ["Oink", 0.1]])
    birds = event("ambience", 1000, 2000, "sound", labels=[["Bird", 0.42]], level=-40)
    crowd = event("ambience", 2100, 2900, "sound", labels=[["Applause", 0.7]])
    first, second, third = rows([groan, birds, crowd])
    assert (first["q"], first["s"], first["m"]) == (1, "groan", "67% sure, or wood 40% sure, 110 to 1530 Hz, 10 dB over the rest")
    assert (second["q"], second["s"], second["m"]) == (1, "bird in the background", "42% sure")
    assert (third["s"], third["m"]) == ("applause", "70% sure")


def test_a_kind_of_event_the_page_does_not_know_is_shown_plainly():
    new = event("blimp", 500, 900, "sky", size=3, name="Ann, the first", parts=[1, 2])
    assert rows([new]) == [{"k": "other", "t": 500, "e": 900, "s": "blimp", "m": "size 3, name Ann, the first"}]


def test_a_click_keeps_its_place_and_where_the_mouse_rested_is_not_told():
    click = event("click", 500, 500, place=[549, 680], heard=True, on="Save, now", after=None)
    assert [(r["s"], r["m"]) for r in rows([click, event("pointer", 100, 900, place=[549, 680])])] == [("click at 549,680 on “Save, now”", "nothing changes")]


def test_a_sentence_has_its_own_words_and_not_those_of_another_voice():
    said = [event("speech", 100, 900, "voice", text="Grind one step", speaker="V1"), event("word", 100, 300, "voice", text="Grind", speaker="V1", stressed=True)]
    said += [event("word", 320, 500, "voice", text="Yes", speaker="V2"), event("word", 520, 700, "voice", text="one", speaker="V1", doubt=True), event("word", 720, 900, "voice", text="step", speaker="V1")]
    assert rows(said)[0]["w"] == [[100, "Grind", 1, 0], [520, "one", 0, 1], [720, "step", 0, 0]]


def test_what_only_repeats_stands_in_the_list_on_demand_and_a_join_is_told_at_the_head_of_its_shot():
    push = event("transition", 900, 1100, type="push", direction="left")
    quiet, music = event("silence", 2000, 2900, "sound"), event("music", 0, 3000, "music", tempo=120)
    found = rows([push, quiet, music, event("section", 0, 2000, "music", label="drop", level=-3)])
    assert [(r["k"], r["s"], r.get("c")) for r in found] == [("music", "music", 0), ("music", "at full force", 0), ("sound", "silence", 1)]


def test_what_a_reader_saw_stands_with_its_shot_its_moment_or_the_whole_video(pack, tmp_path):  # noqa: F811
    shutil.copytree(pack.folder, tmp_path / "a.pavfmt")
    saw = [("S02", 1000, 3000, "A bar slides down"), ("1.50-2.00", 1500, 2000, "It is white"), ("W3", 0, 3000, "A test")]
    lines = [json.dumps({"target": t, "start": a, "end": b, "from": "", "text": text}) + "\n" for t, a, b, text in saw]
    (tmp_path / "a.pavfmt/findings.jsonl").write_text("".join(lines), "utf-8")
    told = report.report(Pack(tmp_path / "a.pavfmt"))
    _, data = read(tmp_path / "a.pavfmt")
    assert not any("A test" in line for _, lines in data["notes"] for line in lines)  # it stands on top
    assert data["saw"] == ["A test"] and [s["saw"] for s in data["shots"]] == ["", "A bar slides down"]
    assert [(r["s"], r["t"]) for r in data["rows"] if r["k"] == "saw"] == [("It is white", 1500)]
    assert "pavfmt note" not in told
    (tmp_path / "a.pavfmt/findings.jsonl").write_text(lines[1], "utf-8")  # only on a moment: that is a note too
    assert "pavfmt note" not in report.report(Pack(tmp_path / "a.pavfmt"))


def test_the_page_holds_everything_and_what_the_video_says_cannot_run_in_it(pack):  # noqa: F811
    bad = '</script><img src=x onerror="alert(1)">'
    made = Pack(pack.folder, {**pack.timeline, "events": [*pack.timeline["events"], event("text", 1000, 2000, "text", text=bad, box=[1, 2, 30, 40])]})
    text = report.page(report.gather(made) | {"name": f"{bad}.mp4"})
    data = json.loads(re.search(r'id="data">(.*?)</script>', text, re.S)[1])
    assert any(r["s"] == bad for r in data["rows"]) and "<img" not in text and text.count("</script>") == 2
    script = re.findall(r"<script>(.*?)</script>", text, re.S)
    assert len(script) == 1 and base64.b64encode(hashlib.sha256(script[0].encode()).digest()).decode() in text.split("<title>")[0]
    assert set(re.findall(r"https?://[^'\"\s]+", text)) == {"http://www.w3.org/2000/svg"} and "{{" not in text


def test_the_command_writes_one_file_that_finds_the_video_beside_the_pack(video, pack, capsys):  # noqa: F811
    main(["report", str(video)])
    out = capsys.readouterr().out
    text, data = read(pack.folder)
    assert str(pack.folder / "report.html") in out and "pavfmt note PACK" in out and "nothing has to be copied" in out and len(text) < 5_000_000
    assert data["src"] == ["../two%20shots.mp4", "two%20shots.mp4"] and [s["id"] for s in data["shots"]] == ["S01", "S02"]
    times = [ms for ms, _ in data["frames"]]
    assert times == sorted(times) and {ms < 1000 for ms in times} == {True, False}
    assert Image.open(io.BytesIO(base64.b64decode(data["frames"][0][1]))).getpixel((20, 20)) == pytest.approx((90, 90, 90), abs=6)
    wave = np.frombuffer(base64.b64decode(data["wave"]), np.uint8)
    assert wave[: len(wave) // 3 - 5].max() < 40 and wave[len(wave) // 2 :].min() > 150


def test_the_page_stands_without_the_video(pack, tmp_path):  # noqa: F811
    shutil.copytree(pack.folder, tmp_path / "moved.pavfmt")
    assert "two shots.mp4 is not there" in report.report(Pack(tmp_path / "moved.pavfmt"))
    _, data = read(tmp_path / "moved.pavfmt")
    assert "wave" not in data and len(data["frames"]) >= 2
    shutil.rmtree(tmp_path / "moved.pavfmt/sheets")
    told = report.report(Pack(tmp_path / "moved.pavfmt"))
    assert "0 frames instead" in told and "pavfmt VIDEO --again" in told


def test_a_pack_of_an_earlier_version_shows_a_frame_of_each_shot(pack, tmp_path):  # noqa: F811
    """Its sheets do not say where their frames lie."""
    shutil.copytree(pack.folder, tmp_path / "old.pavfmt")
    old = Pack(tmp_path / "old.pavfmt")
    for p in old.timeline["pictures"]:
        p.pop("places", None)
    for f in pack.media.frames(pick={12, 50}):  # it had drawn them beforehand
        sheets.save(Image.fromarray(f.image), old.folder / f"stills/{f.index}.webp")
        old.timeline["pictures"].append({"file": f"stills/{f.index}.webp", "kind": "stills", "start": f.ms, "end": f.ms, "times": [f.ms], "tokens": 1})
    found = report.frames(old)
    assert [ms for ms, _ in found] == [480, 2000]
    first = Image.open(io.BytesIO(base64.b64decode(found[0][1])))
    assert first.getpixel((20, 20)) == pytest.approx((90, 90, 90), abs=6) and max(first.size) < 500


def test_a_video_on_another_drive_is_named_in_full():
    assert report.beside({"path": "D:/clips/a b.mp4", "file": "a b.mp4"})[0] == "file:///D:/clips/a%20b.mp4"
    assert report.beside({"path": "/home/clips/a#1.mp4", "file": "a#1.mp4"}) == ["file:///home/clips/a%231.mp4", "../a%231.mp4", "a%231.mp4"]


def test_a_very_long_video_keeps_a_frame_of_every_shot_first(monkeypatch, tmp_path):
    monkeypatch.setattr(report, "MOST", 4)
    w, h = sheets.slot(180 / 320, sheets.CELL)
    times = [0, 200, 400, 600, 1000, 1400]
    page = sheets.sheet([sheets.Cell(ms, np.zeros((h, w - 2, 3), np.uint8), 1) for ms in times], w, h, 6)
    sheets.save(page, tmp_path / "sheets/01.webp")
    made = timeline(SHOTS, pictures=[{"file": "sheets/01.webp", "kind": "sheets", "start": 0, "end": 3000, "times": times, "places": [[n, 0, 1] for n in range(6)], "closer": [[1400, 0, 0, 90, 160]]}])
    found = [ms for ms, _ in report.frames(Pack(tmp_path, made))]
    assert len(found) == 4 and {0, 1000} <= set(found)
