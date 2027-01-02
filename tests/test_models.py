import subprocess
import sys

import pytest

from pavfmt import models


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


def test_what_has_to_be_downloaded_is_said_in_one_line_before_anything_is(monkeypatch, tmp_path, capsys):
    import re
    from types import SimpleNamespace

    from pavfmt import cli

    code = "\n".join(f.read_text("utf-8") for f in models.Path(models.__file__).parent.glob("*.py") if f.name != "models.py")
    pinned = {(repo, revision) for repo, revision in re.findall(r'"([\w.-]+/[\w.-]+)", (?:"[^"]+", )?"([0-9a-f]{40})"', code)}
    table = {(repo, revision) for kind in models.WEIGHTS.values() for repo, revision, *_ in kind}
    assert table == pinned, "a model is new or has another revision: its row in models.WEIGHTS"

    monkeypatch.setattr(models.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *_, **__: pytest.fail("nothing is fetched yet"))
    assert models.to_come(True, True) == "First run: downloading 11 models, 811 MB in all, only this once. 713 MB of it only if somebody talks. About 3 minutes on a line of 50 Mbit a second."
    assert models.to_come(True, False) == "First run: downloading 6 models, 74 MB in all, only this once. About 1 minute on a line of 50 Mbit a second."
    for kind in ("picture", "sound"):
        for repo, revision, file, _ in models.WEIGHTS[kind]:
            models.kept(repo, file, revision).parent.mkdir(parents=True, exist_ok=True)
            models.kept(repo, file, revision).write_bytes(b"x")
    assert models.to_come(True, True) == "First run: downloading 4 models, 713 MB in all, only this once, and only if somebody talks. About 2 minutes on a line of 50 Mbit a second."
    for repo, revision, file, _ in models.WEIGHTS["voice"]:
        models.kept(repo, file, revision).parent.mkdir(parents=True, exist_ok=True)
        models.kept(repo, file, revision).write_bytes(b"x")
    assert models.to_come(True, True) == ""

    order = []
    monkeypatch.setattr(models, "to_come", lambda picture, sound: order.append((picture, sound)) or "12 models")
    monkeypatch.setattr(cli, "measure", lambda *_: order.append("measured") or (_ for _ in ()).throw(SystemExit))
    monkeypatch.setattr("pavfmt.core.Job", lambda *_: SimpleNamespace(media=SimpleNamespace(has_picture=True, has_audio=False, duration_ms=1000, whole=SimpleNamespace(path=tmp_path / "a.mp4")), warnings=[], once=lambda work: {}))
    with pytest.raises(SystemExit):
        cli.fresh(tmp_path / "a.mp4", tmp_path / "a.mp4.pavfmt", False, None, None, None, False)
    assert order == [(True, False), "measured"] and capsys.readouterr().err.startswith("12 models\n")
