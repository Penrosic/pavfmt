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
