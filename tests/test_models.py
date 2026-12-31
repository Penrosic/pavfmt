import subprocess
import sys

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
