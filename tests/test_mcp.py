import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from threading import Event, Lock, Thread
from types import SimpleNamespace

import pytest
from test_pack import SHOTS, pack, timeline, video  # noqa: F401  (fixtures)

from pavfmt import cli, film, mcp
from pavfmt.brief import SPOKEN
from pavfmt.pack import Pack, folder_for

NEW = {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}}}


class App:
    """An AI app that talks to a server in this process."""

    def __init__(self):
        self.out = io.BytesIO()
        self.server = mcp.Server(self.out)
        self.number = 0

    def heard(self) -> list[dict]:
        return [json.loads(line) for line in self.out.getvalue().decode().splitlines()]

    def ask(self, method: str, **params) -> int:
        self.number += 1
        self.server.take({"jsonrpc": "2.0", "id": self.number, "method": method, "params": params})
        return self.number

    def answer(self, number: int) -> dict:
        for _ in range(6000):  # a minute, on a laptop that has much else to do
            if found := [m for m in self.heard() if m.get("id") == number]:
                return found[0]
            time.sleep(0.01)
        raise AssertionError("no answer")

    def call(self, name: str, _sign=None, **given) -> dict:
        meta = NEW["_meta"] | ({"progressToken": _sign} if _sign else {})
        return self.answer(self.ask("tools/call", name=name, arguments=given, _meta=meta))["result"]


def said(result: dict) -> str:
    return "\n".join(c["text"] for c in result["content"] if c["type"] == "text")


@pytest.fixture
def app() -> App:
    return App()


@pytest.fixture
def slow(tmp_path, monkeypatch):
    """A command that says what it is at and answers when it is let go. `slow.begun` counts how often it began."""
    at = SimpleNamespace(reel=str(tmp_path / "reel.mp4"), other=str(tmp_path / "other.mp4"), begun=0, go=Event())

    def work(job):
        at.begun += 1
        job.said.append("  speech: 1.0 s")
        assert at.go.wait(20)
        job.text, job.good = "# done", True

    for path in (at.reel, at.other):
        Path(path).write_bytes(path.encode())
    monkeypatch.setattr(mcp.Job, "work", work)
    monkeypatch.setattr(mcp, "WAIT", 0.6)
    monkeypatch.setattr(mcp, "TICK", 0.05)
    return at


@pytest.fixture
def here(monkeypatch):
    """Commands run in this process, which is quicker."""

    def work(job):
        with redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8")) as out:
            try:
                cli.main(job.args)
                job.good = True
            except SystemExit as said:
                print(said.code)
            out.flush()
        job.text = out.buffer.getvalue().decode().strip()

    monkeypatch.setattr(mcp.Job, "work", work)


@pytest.mark.skipif(os.name != "nt", reason="only Windows ends a program so")
@pytest.mark.parametrize(("times", "good", "told"), [(1, True, "the answer"), (9, False, "too busy to start")])
def test_a_program_that_windows_had_no_room_to_start_is_started_again(tmp_path, monkeypatch, times, good, told):
    (tmp_path / "run.py").write_text(f"import os, pathlib\nwith open('tries', 'a') as f: f.write('x')\nif pathlib.Path('tries').stat().st_size <= {times}: os._exit(0xC0000142 - 2**32)\nprint('the answer')", "utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mcp, "COMMAND", [sys.executable, "run.py"])
    monkeypatch.setattr(mcp, "AGAIN", (0.01, 0.01))
    job = mcp.Job([], nullcontext(), False)
    assert job.over.wait(40) and job.good == good and told in job.text
    assert (tmp_path / "tries").stat().st_size == (2 if good else 3)


def test_a_plan_instead_of_a_file_is_an_answer_and_no_fault(tmp_path, monkeypatch):
    (tmp_path / "run.py").write_text("print('the plan')\nraise SystemExit(3)", "utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mcp, "COMMAND", [sys.executable, "run.py"])
    job = mcp.Job([], nullcontext(), False)
    assert job.over.wait(40) and job.good and job.text == "the plan"


def test_an_answer_says_once_and_at_its_end_what_its_times_are(tmp_path):
    for name in "ab":
        (tmp_path / f"{name}.md").write_text(f"1.20-2.46 cut {name}\n{SPOKEN}\n", "utf-8")
    texts = [c["text"] for c in mcp.shown(f"S01 3.10-3.90 a lamp\n{SPOKEN}\n\nPACK is here", tmp_path, [tmp_path / "a.md", tmp_path / "b.md"])]
    assert "".join(texts).count(SPOKEN) == 1 and texts[-1].rstrip().endswith(SPOKEN)
    (alone,) = mcp.shown("x 3.10-3.90 a lamp\n" * 20_000 + SPOKEN, tmp_path, [])
    assert "More than fits" in alone["text"] and alone["text"].endswith(SPOKEN)
    (alone,) = mcp.shown(f"a lamp at 3.10-3.90\n{SPOKEN}\n\nPACK is here", tmp_path, [])
    assert alone["text"] == f"a lamp at 3.10-3.90\n\nPACK is here\n{SPOKEN}"


def test_the_desktop_is_where_windows_keeps_it(tmp_path, monkeypatch):
    home, cloud = tmp_path / "home", tmp_path / "home" / "OneDrive"
    (cloud / "Desktop").mkdir(parents=True)
    (home / "Downloads").mkdir()
    monkeypatch.setattr(mcp, "at_home", lambda: home)
    monkeypatch.setenv("OneDrive", str(cloud))
    saved = lambda given: Path(mcp.folder([given])[0])
    assert saved("Desktop/slides.pdf") == saved(str(home / "Desktop" / "slides.pdf")) == cloud / "Desktop" / "slides.pdf"
    assert saved("Downloads/a.mp4") == home / "Downloads" / "a.mp4" and saved("Guides/a.pdf") == home / "Guides" / "a.pdf"
    monkeypatch.delenv("OneDrive")
    assert saved("Desktop/slides.pdf") == home / "Desktop" / "slides.pdf"
    with pytest.raises(SystemExit, match="there is no folder .*Desktop"), film.new(saved("Desktop/slides.pdf"), (".pdf",), None):
        pass


# The protocol


def test_an_app_of_today_and_one_of_last_year_are_both_served(pack):  # noqa: F811
    asked = [
        {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "a", "version": "1"}}},
        {"method": "notifications/initialized"},
        {"id": "two", "method": "tools/list"},
        {"id": 3, "method": "tools/call", "params": {"name": "look", "arguments": {"video": str(pack.folder), "what": ["1.2"]}}},
        {"id": 4, "method": "server/discover", "params": NEW},
    ]
    server = subprocess.Popen([sys.executable, "-m", "pavfmt", "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=Path(mcp.__file__).parents[1])
    server.stdin.write(b"".join(json.dumps({"jsonrpc": "2.0"} | m).encode() + b"\n" for m in asked))
    server.stdin.flush()
    heard = {m["id"]: m["result"] for m in (json.loads(server.stdout.readline()) for _ in range(4))}
    assert server.communicate(timeout=60)[0] == b"" and server.returncode == 0  # it ends when the app closes the line
    assert heard[1]["protocolVersion"] == "2025-06-18" and "watch" in heard[1]["instructions"] and "resultType" not in heard[1]
    assert [t["name"] for t in heard["two"]["tools"]] == list(mcp.TOOLS)
    text, name, picture = heard[3]["content"]
    assert "frame 30 at 1.20" in text["text"] and name["text"] == "look/1.20.webp"
    assert picture["mimeType"] == "image/webp" and base64.b64decode(picture["data"])[:4] == b"RIFF"
    assert heard[4]["supportedVersions"] == ["2026-07-28"] and heard[4]["resultType"] == "complete"


def test_nobody_writes_while_the_server_ends():
    class Slow(io.BytesIO):
        busy = False

        def flush(self):
            self.busy = True
            time.sleep(0.2)
            self.busy = False

    out = Slow()
    server = mcp.Server(out)
    Thread(target=server.send, kwargs={"id": 1, "result": {}}, daemon=True).start()
    while not out.busy:
        time.sleep(0.001)
    server.serve([])
    Thread(target=server.send, kwargs={"id": 2, "result": {}}, daemon=True).start()
    time.sleep(0.05)
    assert not out.busy and out.getvalue().count(b"\n") == 1


def test_requests_without_a_handshake(app):
    listed = app.answer(app.ask("tools/list", **NEW))["result"]
    assert listed["ttlMs"] >= 0 and listed["cacheScope"] == "public" and listed["resultType"] == "complete"
    assert listed["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "pavfmt"
    for params, code in (({}, -32602), ({"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}}, -32602)):
        assert app.answer(app.ask("tools/list", **params))["error"]["code"] == code
    old = app.answer(app.ask("tools/list", _meta=NEW["_meta"] | {"io.modelcontextprotocol/protocolVersion": "1900-01-01"}))["error"]
    assert old["code"] == -32022 and old["data"] == {"supported": ["2026-07-28"], "requested": "1900-01-01"}
    assert app.answer(app.ask("resources/list", **NEW))["error"]["code"] == -32601
    assert app.answer(app.ask("tools/call", name="dance", arguments={}, **NEW))["error"]["code"] == -32602
    app.ask("subscriptions/listen", notifications={"toolsListChanged": True}, **NEW)
    assert app.heard()[-1]["method"] == "notifications/subscriptions/acknowledged" and app.heard()[-1]["params"]["notifications"] == {}


@pytest.mark.parametrize("line, code", [(b"[]", -32600), (b'{"id": null, "method": "ping"}', -32600), (b"{not json", -32700), (b"7", -32600), (b'{"jsonrpc": "2.0", "id": 1}', -32600), (b'{"jsonrpc": "2.0", "id": [1], "method": "ping"}', -32600), (b'{"id": 1, "method": "ping", "params": [1]}', -32600)])
def test_a_broken_line_gets_an_error_and_stops_nothing(line, code):
    out = io.BytesIO()
    mcp.Server(out).serve(io.BytesIO(line + b'\n\n{"jsonrpc": "2.0", "id": 2, "method": "ping"}\n'))
    first, second = map(json.loads, out.getvalue().splitlines())
    assert first["error"]["code"] == code and second == {"jsonrpc": "2.0", "id": 2, "result": {}}


# Long work


def test_long_work_answers_in_time_goes_on_and_is_found_again(app, slow):
    first = app.call("watch", _sign="t", video=slow.reel)
    assert not first["isError"] and "not finished" in said(first) and "speech: 1.0 s" in said(first) and "Call watch again" in said(first)
    assert "first brief" not in said(first)
    next(iter(app.server.jobs.values())).said.append("A first brief is in reel.mp4.pavfmt: read brief.md there")
    assert 'open with files ["brief.md"]' in said(app.call("watch", video=slow.reel))
    steps = [m["params"] for m in app.heard() if m.get("method") == "notifications/progress"]
    assert {s["progressToken"] for s in steps} == {"t"} and "speech" in steps[-1]["message"]
    assert all(a["progress"] < b["progress"] for a, b in zip(steps, steps[1:])) and len(steps) > 1
    waiting = app.ask("tools/call", name="watch", arguments={"video": slow.reel}, **NEW)
    slow.go.set()
    assert said(app.answer(waiting)["result"]).startswith("# done") and slow.begun == 1


def test_what_ends_while_nobody_waits_is_told_to_the_next_who_asks(app, slow):
    app.call("watch", video=slow.reel)
    slow.go.set()
    job = next(iter(app.server.jobs.values()))
    assert job.over.wait(10)
    assert "# done" in said(app.call("watch", video=slow.reel))
    app.call("watch", video=slow.reel)
    assert slow.begun == 2  # told once: after that the command decides what is still true


def test_a_cancelled_request_gets_no_answer_and_its_work_is_kept(app, slow):
    number = app.ask("tools/call", name="watch", arguments={"video": slow.reel}, **NEW)
    app.server.take({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": number}})
    time.sleep(0.2)
    slow.go.set()
    assert "# done" in said(app.call("watch", video=slow.reel))
    assert slow.begun == 1 and number not in [m.get("id") for m in app.heard()]


def test_a_call_that_is_stopped_while_its_answer_is_put_together_takes_nothing(app, slow, monkeypatch):
    put_together = mcp.shown

    def stopped(*given):
        app.server.take({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": number}})
        monkeypatch.setattr(mcp, "shown", put_together)
        return put_together(*given)

    monkeypatch.setattr(mcp, "shown", stopped)
    number = app.number + 1
    app.ask("tools/call", name="watch", arguments={"video": slow.reel}, **NEW)
    slow.go.set()
    while number in app.server.asked:
        time.sleep(0.01)
    assert "# done" in said(app.call("watch", video=slow.reel))
    assert slow.begun == 1 and number not in [m.get("id") for m in app.heard()]


def test_two_videos_are_measured_one_after_the_other(app, slow):
    asked = [app.ask("tools/call", name="watch", arguments={"video": video}, **NEW) for video in (slow.reel, slow.other)]
    told = [said(app.answer(n)["result"]) for n in asked]
    assert slow.begun == 1 and ["another call" in text for text in told].count(True) == 1 and "about a minute" in told[0]  # whichever came first
    slow.go.set()
    assert all("# done" in said(app.call("watch", video=video)) for video in (slow.reel, slow.other))


def test_a_command_that_dies_says_so(app, tmp_path, monkeypatch):
    (tmp_path / "reel.mp4").touch()
    monkeypatch.setattr(mcp, "COMMAND", [sys.executable, "-c", "import sys; print('  speech: 1 s', file=sys.stderr); raise ValueError('odd file')"])
    result = app.call("watch", video=str(tmp_path / "reel.mp4"))
    assert result["isError"] and "stopped without an answer" in said(result) and "ValueError: odd file" in said(result)


def test_work_ends_with_the_app():
    code = "import time; from pavfmt import cli, mcp; cli.main = lambda args: time.sleep(60); mcp.work([])"
    worker = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, cwd=Path(mcp.__file__).parents[1])
    worker.stdin.close()
    assert worker.wait(20) == 1


def test_a_library_that_asks_about_the_standard_input_does_not_hang():
    """On Windows that waits for as long as somebody reads from it, and some libraries do it while they load."""
    code = "import os; from pavfmt import cli, mcp; cli.main = lambda args: print(os.read(0, 1)); mcp.work([])"
    worker = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=Path(mcp.__file__).parents[1])
    try:
        assert worker.wait(20) == 0 and worker.stdout.read().strip() == b"b''"
    finally:
        worker.kill()


def test_an_old_answer_is_not_told_after_something_changed(app, slow):
    """A call that was stopped goes on, and its answer waits. By then a note may have been written."""
    app.call("watch", video=slow.reel)
    slow.go.set()
    job = next(iter(app.server.jobs.values()))
    assert job.over.wait(10)
    note = folder_for(Path(slow.reel)) / "findings.jsonl"
    note.parent.mkdir()
    note.write_text("{}", "utf-8")
    os.utime(note, (job.ended + 5, job.ended + 5))
    app.call("watch", video=slow.reel)
    assert slow.begun == 2


def test_a_command_that_measures_nothing_does_not_speak_of_a_new_video(app, slow):
    told = said(app.call("find", where=slow.reel, words=["kettle"]))
    assert "not finished" in told and "new video" not in told and "another" not in told


def test_an_app_is_told_full_paths(tmp_path, monkeypatch):
    (tmp_path / "empty").mkdir()
    monkeypatch.chdir(tmp_path)
    job = mcp.Job([str(tmp_path / "empty")], Lock(), False)
    assert job.over.wait(20) and (tmp_path / "empty").as_posix() in job.text and not job.good


# Files


def test_a_video_is_found_by_the_name_a_user_gives(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("OneDrive", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Downloads").mkdir()
    reel = tmp_path / "Downloads" / "my reel.mp4"
    reel.write_bytes(b"x")
    for given in (str(reel), "my reel.mp4", f'"{reel}"', reel.as_uri(), "Downloads/my reel.mp4", " my reel.mp4 "):
        assert mcp.locate(given) == str(reel)
    for given in ("my reel.mov", "MY REEL", "my rel.mp4", str(tmp_path / "guessed" / "my reel.mp4"), str(tmp_path / "my reel.mp4")):
        with pytest.raises(SystemExit, match="no file(.|\n)*like it:\n.*Downloads.*my reel.mp4\n.*full path"):
            mcp.locate(given)
    for given, says in (("https://example.org/a.mp4", "not links"), (str(tmp_path / "no" / "x.mp4"), "no file")):
        with pytest.raises(SystemExit, match=says):
            mcp.locate(given)
    (tmp_path / "my reel.mp4").write_bytes(b"y")
    with pytest.raises(SystemExit, match="Several files(.|\n)*Ask"):
        mcp.locate("my reel.mp4")


def test_an_app_hears_nothing_of_the_user_but_what_it_asked_for(app, here, pack, tmp_path, monkeypatch):  # noqa: F811
    home = tmp_path / "Ada Example"
    (home / "Downloads").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("OneDrive", raising=False)
    shutil.copytree(pack.folder, home / "Downloads/reel.mp4.pavfmt")
    (home / "Downloads/tax return, reel.pdf").touch()
    (home / "Downloads/reel two.mp4").touch()
    answers = [app.call("watch", video="reel.mp4"), app.call("at", video="~/Downloads/reel.mp4", what="1.2"), app.call("open", video="reel.mp4", files=["brief.md"]), app.call("at", video="real.mp4", what="1"), app.call("watch", video=str(home / "Downloads/reel tw.mp4"))]
    assert not any("Ada Example" in json.dumps(a, ensure_ascii=False) or "tax" in json.dumps(a) for a in answers) and [a["isError"] for a in answers] == [False, False, False, True, True]
    slash = os.sep
    assert f"~{slash}Downloads{slash}reel.mp4.pavfmt" in said(answers[0]) and f"~{slash}Downloads{slash}reel two.mp4" in said(answers[4])
    assert mcp.homely(f"{home}son{slash}x and {home.as_posix()}/y") == f"{home}son{slash}x and ~/y"  # another folder keeps its name


@pytest.mark.parametrize("home", [Path(Path.cwd().anchor), None])
def test_where_home_has_no_name_nothing_is_left_out(home, monkeypatch, tmp_path):
    """As in a container that runs with a number for a user: home is / there, or unknown."""

    def at() -> Path:
        if home is None:
            raise RuntimeError("Could not determine home directory.")
        return home

    monkeypatch.setattr(Path, "home", at)
    monkeypatch.delenv("OneDrive", raising=False)
    line = f"S01 0.00-3.00 /srv/a.mp4 and {tmp_path / 'b.mp4'}"
    assert mcp.homely(line) == line
    (tmp_path / "b.mp4").touch()
    assert mcp.locate(str(tmp_path / "b.mp4")) == str(tmp_path / "b.mp4")
    with pytest.raises(SystemExit, match="There is no file nowhere.mp4"):
        mcp.locate("nowhere.mp4")
    assert mcp.folder([str(tmp_path)]) == [str(tmp_path)]


def test_an_export_through_an_app_leaves_the_files_of_the_user_alone(app, here, pack, tmp_path):  # noqa: F811
    (tmp_path / "two shots.xml").write_text("mine", "utf-8")
    told = app.call("export", video=str(pack.folder), out=str(tmp_path))
    assert told["isError"] and "nothing is overwritten" in said(told) and (tmp_path / "two shots.xml").read_text("utf-8") == "mine"


def test_only_the_pack_is_opened(app, pack, tmp_path):  # noqa: F811
    shown = app.call("open", video=str(pack.folder), files=["brief.md", "sheets/01.webp"])
    assert [c["type"] for c in shown["content"]] == ["text", "text", "text", "image"] and "# two shots.mp4" in said(shown)
    for file, says in (("../two shots.mp4", "not in the pack"), (str(pack.folder.parent / "two shots.mp4"), "not in the pack"), ("timeline.json", "for programs"), ("sheets/09.webp", "no sheets/09.webp")):
        result = app.call("open", video=str(pack.folder), files=[file])
        assert result["isError"] and says in said(result)
    (tmp_path / "new.mp4").touch()
    assert "not measured yet" in said(app.call("open", video=str(tmp_path / "new.mp4"), files=["brief.md"]))


def test_the_pictures_of_steps_can_be_seen(app, pack):  # noqa: F811
    from PIL import Image

    (pack.folder / "steps").mkdir()
    Image.new("RGB", (2600, 1400), "teal").save(pack.folder / "steps/01_0.50.png")
    shown = app.call("open", video=str(pack.folder), files=["steps/01_0.50.png"])
    seen = Image.open(io.BytesIO(base64.b64decode(shown["content"][-1]["data"])))
    assert shown["content"][-1]["mimeType"] == "image/webp" and seen.size[0] < 2100


def test_every_picture_a_command_names_is_handed_over(app, pack, tmp_path, monkeypatch):  # noqa: F811
    """`compare` draws into the pack of the copy, and `render` takes a page and no video."""
    shutil.copytree(pack.folder, other := tmp_path / "copy.mp4.pavfmt")
    (other / "build/html").mkdir(parents=True)
    (other / "build/html/index.html").touch()
    (tmp_path / "secret.webp").write_bytes((other / "sheets/01.webp").read_bytes())

    def work(job):
        job.text, job.good = f"{other / 'sheets/01.webp'} · 9 tokens\n{tmp_path / 'secret.webp'} · 9 tokens", True

    monkeypatch.setattr(mcp.Job, "work", work)
    for name, given in (("compare", {"original": str(pack.folder), "copy": str(other), "show": 1}), ("render", {"page": str(other / "build/html/index.html"), "moments": "0.2"})):
        assert [c["type"] for c in app.call(name, **given)["content"]] == ["text", "text", "image"]


def test_a_video_that_is_gone_is_still_told(app, here, pack, tmp_path):  # noqa: F811
    shutil.copytree(pack.folder, tmp_path / "gone.mp4.pavfmt")
    told = app.call("watch", video=str(tmp_path / "gone.mp4"))
    assert not told["isError"] and "The video itself is gone" in said(told) and told["content"][-1]["type"] == "image"


def test_what_does_not_fit_into_one_answer_is_named(app, pack, monkeypatch):  # noqa: F811
    size = len(base64.b64encode((pack.folder / "sheets/01.webp").read_bytes()))
    monkeypatch.setattr(mcp, "BYTES", size + 10)
    shutil.copy(pack.folder / "sheets/01.webp", pack.folder / "sheets/02.webp")
    shown = app.call("open", video=str(pack.folder), files=["sheets/01.webp", "sheets/02.webp"])
    assert [c["type"] for c in shown["content"]] == ["text", "image", "text"] and 'open with files ["sheets/02.webp"]' in said(shown)


# Tools


def test_the_brief_comes_with_its_sheets_and_what_is_wrong_in_words(app, here, pack):  # noqa: F811
    shown = app.call("watch", video=str(pack.folder))
    assert said(shown).startswith("# two shots.mp4") and mcp.homely(str(pack.folder)) in said(shown) and shown["content"][-1]["type"] == "image"
    for name, given, says in (
        ("at", {"video": str(pack.folder), "what": ["x:y"]}, "not said, shown or heard"),
        ("look", {"video": str(pack.folder), "what": "1", "fps": -1}, "--fps needs"),
        ("look", {"video": str(pack.folder)}, "look needs what"),
        ("look", {"video": str(pack.folder), "when": "1"}, "look has no when"),
        ("look", {"video": str(pack.folder), "what": {"a": 1}}, "what takes"),
        ("look", {"video": str(pack.folder), "what": "1", "fps": "ten"}, "fps takes a number"),
        ("look", {"video": str(pack.folder), "what": "1", "every": "often"}, "every is true or false"),
        ("look", {"video": str(pack.folder), "what": ["-5"]}, "before the start"),
        ("captions", {"video": str(pack.folder), "as": "banana"}, "one of srt, vtt, ass"),
        ("at", {"video": "nowhere.mp4", "what": ["1"]}, "There is no file nowhere.mp4"),
    ):  # fmt: skip
        result = app.call(name, **given)
        assert says in said(result) and result["isError"] == (name != "at" or "nowhere" in given["video"]), said(result)


def test_notes_need_no_file(app, here, tmp_path):
    made = Pack(tmp_path / "a.mp4.pavfmt", timeline(SHOTS, pictures=[{"file": "sheets/01.webp", "kind": "sheets", "start": 0, "end": 3000, "tokens": 9}]))
    made.save()
    (made.folder / "sheets").mkdir()
    (made.folder / "sheets/01.webp").touch()
    assert "S01" in said(app.call("note", video=str(made.folder)))
    result = app.call("note", video=str(made.folder), lines=["S01 | sheets/01.webp | A grey page", "S02 | sheets/01.webp | Ein Mann grüßt"])
    assert "2 saved" in said(result) and "Ein Mann grüßt" in (made.folder / "brief.md").read_text("utf-8")


def test_arguments_become_a_command(tmp_path, monkeypatch):
    monkeypatch.delenv("OneDrive", raising=False)
    (one := tmp_path / "a.mp4").touch()
    a = str(one)
    for name, given, options, rest in (
        ("watch", {"video": a}, [], [a]),
        ("watch", {"video": a, "again": True, "sound": 2.0}, ["--again", "--sound=2"], [a]),
        ("at", {"video": a, "what": 6.75}, [], [a, "6.75"]),
        ("at", {"video": a, "what": ["--every"]}, [], [a, " --every"]),
        ("look", {"video": a, "what": '["6.4-7.1", "two words"]', "every": "true", "diff": False, "box": [1, 2, 3, 4]}, ["--every", "--box=1,2,3,4"], [a, "6.4-7.1", "two words"]),
        ("compare", {"copy": a, "original": a}, [], [a, a]),
        ("compare", {"copy": a, "original": a, "show": 1}, ["--show=1"], [a, a]),
        ("style", {"videos": [a, a], "check": a}, [f"--check={a}"], [a, a]),
        ("note", {"video": a, "lines": ["P3"]}, [], [a, "P3"]),
        ("look", {"video": a, "what": "1", "every": "yes"}, ["--every"], [a, "1"]),
        ("captions", {"video": a, "as": "VTT"}, ["--as=vtt"], [a]),
        ("look", {"video": a, "what": "1", "save": "Desktop/guide"}, [f"--save={Path.home() / 'Desktop/guide'}"], [a, "1"]),
        ("watch", {"video": a, "out": str(tmp_path)}, [f"--out={tmp_path}"], [a]),
        ("reframe", {"video": a, "to": "1:1", "set": ["S01=fit", "S02=640"]}, ["--to=1:1", "--set=S01=fit", "--set=S02=640"], [a]),
        ("tidy", {"video": a, "every": ["you know", "like, well"], "closer": True}, ["--every=you know", "--every=like, well", "--closer"], [a]),
        ("chapters", {"video": a, "titles": ["0:00 Roots", "2:30 Why, and how"]}, [], [a, "0:00 Roots", "2:30 Why, and how"]),
    ):  # fmt: skip
        assert mcp.command(name, given) == (options, rest)


def test_arguments_may_come_as_a_text(app, here, pack):  # noqa: F811
    asked = lambda given: app.answer(app.ask("tools/call", name="at", arguments=given, **NEW))
    assert not asked(json.dumps({"video": str(pack.folder), "what": "1.2"}))["result"]["isError"]
    for wrong in ("watch it", [1], "[1]"):
        assert "must be an object" in asked(wrong)["error"]["message"]


def test_a_command_that_refuses_an_option_is_no_crash(app, pack, monkeypatch):  # noqa: F811
    monkeypatch.setattr(mcp, "COMMAND", [sys.executable, "-c", "import argparse; argparse.ArgumentParser(prog='pavfmt').error('argument --to: bad')"])
    result = app.call("reframe", video=str(pack.folder), to="tall")
    assert result["isError"] and said(result).startswith("argument --to: bad") and "once more" not in said(result)


def test_every_tool_that_reads_a_pack_runs(app, here, pack):  # noqa: F811
    for name in ("check", "export", "note"):
        result = app.call(name, video=str(pack.folder))
        assert not result["isError"], said(result)
    assert not app.call("compare", original=str(pack.folder), copy=str(pack.folder))["isError"]
    assert "two or more different videos" in said(app.call("style", videos=[str(pack.folder)] * 2))
    sound = app.call("listen", video=str(pack.folder), what="0.5-1.5")
    assert sound["content"][-1]["type"] == "image" and ".wav" in said(sound)


def test_a_part_of_a_video_comes_with_its_own_sheets(app, here, pack, video, tmp_path):  # noqa: F811
    clip = Path(shutil.copy(video, tmp_path / "talk.mp4"))
    part = Pack(shutil.copytree(pack.folder, folder_for(clip, None, (1000, 2000))))
    part.timeline["source"] |= {"part": [1000, 2000], "file": clip.name, "path": f"../{clip.name}"}
    part.save()
    done = app.call("watch", video=str(clip), part="0:01-0:02")
    assert "only 0:01-0:02" in said(done) and f"PACK is {mcp.homely(str(part.folder))}" in said(done) and any(c["type"] == "image" for c in done["content"])


def test_given_words_may_be_typed_or_lie_in_a_file(pack, tmp_path):  # noqa: F811
    (tmp_path / "script.txt").write_text("Welcome.", "utf-8")
    given = ["Kettleby", "lumen fox -> Lumenvox", str(tmp_path / "script.txt")]
    assert mcp.command("words", {"video": str(pack.folder), "words": given}) == ([], [str(pack.folder), *given])


def test_every_command_is_a_tool():
    named = set(re.findall(r"^pavfmt ([a-z]+) ", cli.HELP, re.M)) | {"watch", "open", "help"}
    assert named - {"mcp", "describe"} == set(mcp.TOOLS), "give a new command its row in mcp.TOOLS"  # to describe is `help` and `watch`


def test_the_pages_of_the_commands_are_served(app):
    for file in Path(mcp.__file__).with_name("guide").iterdir():
        assert said(app.call("help", page=file.stem)) == file.read_text("utf-8")
    assert said(app.call("help", page="export")) == said(app.call("help", page="captions"))
    lost = app.call("help", page="../../README")
    assert lost["isError"] and " breakdown, " in said(lost)


def test_what_an_ai_reads_first_is_short_enough():
    """Apps cut the guide and each description at 2 KB, and send all of it in every conversation."""
    sent = [{k: t[k] for k in ("name", "description", "inputSchema")} for t in mcp.listed()]
    assert len(mcp.GUIDE.encode()) < 2000 and all(len(t["description"].encode()) < 500 for t in sent) and len(json.dumps(sent)) < 13_300


def test_captions_take_a_stretch_names_and_a_file_of_the_user(tmp_path, monkeypatch):
    for name in ("talk.mp4", "talk.de.srt"):
        (tmp_path / name).touch()
    monkeypatch.chdir(tmp_path)
    options, rest = mcp.command("captions", {"video": "talk.mp4", "part": "0:45-1:20", "names": True})
    assert options == ["--part=0:45-1:20", "--names"] and Path(rest[0]).name == "talk.mp4"
    (own, new), _ = mcp.command("captions", {"video": "talk.mp4", "from": "talk.de.srt", "save": str(tmp_path / "de.mp4")})
    assert own.startswith("--from=") and Path(own[7:]).is_absolute() and Path(own[7:]).samefile(tmp_path / "talk.de.srt") and new.startswith("--save=")
    with pytest.raises(SystemExit, match="There is no file nowhere.srt"):
        mcp.command("captions", {"video": "talk.mp4", "from": "nowhere.srt"})


def test_a_trimmed_video_needs_a_name(tmp_path):
    (tmp_path / "talk.mp4").touch()
    assert next(t for t in mcp.listed() if t["name"] == "trim")["inputSchema"]["required"] == ["video", "save"]
    with pytest.raises(SystemExit, match="trim needs save: The new file"):
        mcp.command("trim", {"video": str(tmp_path / "talk.mp4"), "stays": ["0-5"]})


def test_a_rare_option_is_taken_though_the_list_does_not_name_it(tmp_path):
    (tmp_path / "talk.mp4").touch()
    video = str(tmp_path / "talk.mp4")
    sent = {t["name"]: t["inputSchema"]["properties"] for t in mcp.listed()}
    assert "pause" not in sent["tidy"] and mcp.command("tidy", {"video": video, "pause": 0.3})[0] == ["--pause=0.3"]
    with pytest.raises(SystemExit, match="It takes video, also, .*pause"):
        mcp.command("tidy", {"video": video, "pauses": 0.3})


def test_a_person_is_told_how_to_set_it_up(capsys):
    cli.main(["mcp", "setup"])
    told = capsys.readouterr().out
    entry = json.loads(re.search(r"^\{.*?^\}", told, re.M | re.S)[0])["mcpServers"]["pavfmt"]
    assert entry["args"][-1] == "mcp" and os.path.isabs(entry["command"]) and "Claude Desktop" in told
