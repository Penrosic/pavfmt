import ast
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pavfmt import models, speech, unheard


def test_a_model_on_disk_is_found_without_loading_the_download_library(tmp_path):
    file = tmp_path / "models--some--model" / "snapshots" / "abc" / "onnx" / "a.onnx"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"x")
    ask = "import sys; from pavfmt import models; print(models.fetch('some/model', 'onnx/a.onnx', 'abc')); print('asyncio' in sys.modules)"
    told = subprocess.run([sys.executable, "-c", ask], capture_output=True, text=True, env={**models.os.environ, "HF_HUB_CACHE": str(tmp_path)})
    assert told.stdout.split() == [str(file), "False"]


def test_the_place_looked_at_is_where_the_download_library_puts_files(monkeypatch, tmp_path):
    from huggingface_hub import try_to_load_from_cache

    monkeypatch.setattr(models.constants, "HF_HUB_CACHE", str(tmp_path))
    file = models.kept("some/model", "onnx/a.onnx", "abc")
    file.parent.mkdir(parents=True)
    file.write_bytes(b"x")
    assert models.Path(try_to_load_from_cache("some/model", "onnx/a.onnx", cache_dir=tmp_path, revision="abc")) == file


def test_a_model_that_cannot_be_fetched_is_named_in_plain_words(monkeypatch, tmp_path):
    def no_way(*_, **__):
        raise ConnectionError("no route to host\nand a page of advice")

    monkeypatch.setattr(models.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(models, "refused", {})
    monkeypatch.setattr("huggingface_hub.hf_hub_download", no_way)
    monkeypatch.setattr("urllib.request.getproxies", lambda: {"https": "http://somewhere:8080"})
    with pytest.raises(models.Missing, match=r"^the model bells could not be fetched from huggingface.co \(no route to host\)$"):
        models.fetch("some/bells", "a.onnx", "abc")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *_, **__: pytest.fail("asked again, which takes another minute"))
    with pytest.raises(models.Missing, match="no route to host"):
        models.fetch("some/bells", "b.onnx", "abc")


def test_without_a_line_nothing_waits_for_it_and_every_model_is_refused_at_once(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(models.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(models, "refused", {})
    monkeypatch.setattr("urllib.request.getproxies", dict)
    monkeypatch.setattr("socket.create_connection", lambda place, wait: asked.append((place, wait)) or (_ for _ in ()).throw(OSError("no route to host")))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *_, **__: pytest.fail("there is no line"))
    for name in ("one", "two", "one"):
        with pytest.raises(models.Missing, match=f"the model {name} could not be fetched from huggingface.co .no route to host."):
            models.fetch(f"somebody/{name}", "model.onnx", "0" * 40)
    assert asked == [(("huggingface.co", 443), 5)]


@pytest.mark.parametrize("given, cores", [("200000 100000", 2), ("150000 100000", 2), ("max 100000", 16), ("", 16)])
def test_in_a_container_only_its_share_of_the_processor_counts(monkeypatch, tmp_path, given, cores):
    share = tmp_path / "cpu.max"
    share.write_text(given)
    monkeypatch.setattr(models, "SHARE", share)
    monkeypatch.setattr(models.os, "sched_getaffinity", lambda _: set(range(16)), raising=False)
    assert models.cores() == cores


@pytest.fixture
def empty(monkeypatch, tmp_path):
    """A computer without any model, and with a line. Gives what puts the models of some kinds there."""
    monkeypatch.setattr(models.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(models, "refused", {})
    monkeypatch.setattr("socket.create_connection", lambda *_: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *_, **__: pytest.fail("nothing is fetched yet"))

    def put(*kinds: str) -> None:
        for repo, revision, file, _ in (row for kind in kinds for row in models.WEIGHTS[kind]):
            models.kept(repo, file, revision).parent.mkdir(parents=True, exist_ok=True)
            models.kept(repo, file, revision).write_bytes(b"x")

    return put


def test_every_model_has_its_row():
    code = "\n".join(f.read_text("utf-8") for f in models.Path(models.__file__).parent.glob("*.py") if f.name != "models.py")
    pinned = {(repo, revision) for repo, revision in re.findall(r'"([\w.-]+/[\w.-]+)", (?:"[^"]+", )?"([0-9a-f]{40})"', code)}
    table = {(repo, revision) for kind in models.WEIGHTS.values() for repo, revision, *_ in kind}
    assert table == pinned, "a model is new or has another revision: its row in models.WEIGHTS"


def test_only_what_is_surely_downloaded_is_told_and_only_while_it_is_missing(empty, monkeypatch, capsys):
    def told(*kinds, **how) -> str:
        models.announce(*kinds, **how)
        return capsys.readouterr().err

    assert told("picture", "sound") == "Downloading 4 models with 50 MB, only this once: about 1 minute on a line of 50 Mbit a second.\n"
    empty("picture", "sound")
    assert told("picture", "sound") == ""  # also when nobody has ever talked in a video, and the models for that are missing
    voice = lambda: told("voice", why="A voice is heard. ", later="talk")
    assert voice() == "A voice is heard. Downloading 1 model with 489 MB, only this once: about 2 minutes on a line of 50 Mbit a second. Up to 3 more models with 224 MB may follow.\n"
    empty("voice")
    assert voice() == ""  # what only some videos need is told when one of them does
    monkeypatch.setattr("socket.create_connection", lambda *_: (_ for _ in ()).throw(OSError("no route to host")))
    assert told("faces") == "" and models.refused == {"": "no route to host"}


@pytest.mark.parametrize("quick, asked", [(False, ("picture", "faces", "sound")), (True, ("picture", "sound"))])
def test_it_is_told_before_anything_is_measured(monkeypatch, tmp_path, quick, asked):
    from pavfmt import cli

    order = []
    monkeypatch.setattr(models, "announce", lambda *kinds: order.append(kinds))
    monkeypatch.setattr(cli, "measure", lambda *_: order.append("measured") or (_ for _ in ()).throw(SystemExit))
    monkeypatch.setattr("pavfmt.core.Job", lambda *_: SimpleNamespace(media=SimpleNamespace(has_picture=True, has_audio=True, duration_ms=1000, whole=SimpleNamespace(path=tmp_path / "a.mp4")), warnings=[], once=lambda work: {}))
    with pytest.raises(SystemExit):
        cli.fresh(tmp_path / "a.mp4", tmp_path / "a.mp4.pavfmt", False, None, None, None, quick)
    assert order == [asked, "measured"]


def test_the_model_for_speech_is_told_when_it_is_opened(monkeypatch):
    order = []
    monkeypatch.setattr(models, "announce", lambda *kinds, **how: order.append(kinds))
    monkeypatch.setattr(speech.languages, "recogniser", lambda *_, **__: order.append("opened"))
    speech.main_recogniser()
    assert order == [("voice",), "opened"]


def test_what_a_library_writes_while_it_is_loaded_is_not_heard(capfd):
    with unheard():
        os.write(2, b"two long lines")
    os.write(2, b"this is")
    assert capfd.readouterr().err == "this is"


def test_what_brings_onnxruntime_is_loaded_unheard_everywhere():
    """It warns while it is loaded, and whoever is first loads it."""
    loads = lambda node: isinstance(node, (ast.Import, ast.ImportFrom)) and {n.split(".")[0] for n in (getattr(node, "module", None) or "", *(a.name for a in node.names))} & {"onnxruntime", "onnx_asr", "swift_f0"}
    found, guarded = [], []
    for file in Path(models.__file__).parent.glob("*.py"):
        tree = ast.parse(file.read_text("utf-8"))
        found += [(file.name, node.lineno) for node in ast.walk(tree) if loads(node)]
        guards = [node for node in ast.walk(tree) if isinstance(node, ast.With) and ast.unparse(node.items[0]) == "unheard()"]
        guarded += [(file.name, node.lineno) for guard in guards for node in ast.walk(guard) if loads(node)]
    assert len(found) >= 4 and sorted(found) == sorted(guarded)
