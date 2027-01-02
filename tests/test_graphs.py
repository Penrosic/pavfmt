from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest

from pavfmt import graphs, languages
from pavfmt.graphs import Node, put, tensor


def value(name, *shape, kind=1):
    dims = b"".join(put(1, put(1, n) if n else put(2, b"n")) for n in shape)
    return put(1, name.encode()) + put(2, put(1, put(1, kind) + put(2, dims)))


def setting(name, *numbers):
    return put(1, name.encode()) + b"".join(put(8, n) for n in numbers) + put(20, 7)


def quantised(rows=3):
    """One convolution as the quantiser of onnxruntime writes it, with a bias after it."""
    weights = np.random.default_rng(0).integers(-127, 127, (rows, 2, 3)).astype(np.int8)
    whole = b"".join([*(put(1, n) for n in weights.shape), put(2, 3), put(8, b"w"), put(9, weights.tobytes())])
    zero = put(2, 3) + put(8, b"zero") + put(5, 4)
    to_float = put(1, b"to") + put(3, 1) + put(20, 2)
    nodes = [
        Node("DynamicQuantizeLinear", ["x"], ["xq", "xs", "xz"]),
        Node("ConvInteger", ["xq", "w", "xz", "zero"], ["y"], [setting("pads", 1, 1), setting("strides", 2)]),
        Node("Cast", ["y"], ["yf"], [to_float]),
        Node("Mul", ["xs", "scale"], ["scales"]),
        Node("Mul", ["yf", "scales"], ["scaled"]),
        Node("Add", ["scaled", "bias"], ["out"]),
    ]
    stored = [whole, zero, tensor("scale", np.array(0.02, np.float32)), tensor("bias", np.ones((1, rows, 1), np.float32))]
    graph = b"".join([*(put(1, n.packed()) for n in nodes), put(2, b"g"), *(put(5, s) for s in stored), put(11, value("x", 1, 2, 0)), put(12, value("out", 1, rows, 0))])
    return put(1, 8) + put(7, graph) + put(8, put(1, b"") + put(2, 17))


def test_a_quantised_convolution_becomes_a_plain_one_with_the_same_answer():
    before = quantised()
    after = graphs.float_convolutions(before)
    assert b"ConvInteger" in before and b"ConvInteger" not in after and b"DynamicQuantizeLinear" not in after
    x = np.random.default_rng(1).normal(size=(1, 2, 40)).astype(np.float32)
    old, new = (ort.InferenceSession(m, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0] for m in (before, after))
    assert new.shape == old.shape == (1, 3, 20) and np.abs(new - old).max() < 0.15 < np.abs(new).max()


def test_the_faster_copy_of_a_model_keeps_its_numbers_in_a_file_of_their_own_and_answers_the_same(tmp_path, monkeypatch):
    """Such a file is mapped and not copied into memory that has to be set aside."""
    monkeypatch.setattr(languages.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "model.onnx").write_bytes(quantised(rows=400))
    ready = languages.prepared(tmp_path / "a", ["model.onnx"], "0123456789abcdef")
    assert (ready / "model.onnx.data").stat().st_size > 400 * 2 * 3 * 4 > (ready / "model.onnx").stat().st_size / 2
    how = ort.SessionOptions()
    how.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    x = np.random.default_rng(1).normal(size=(1, 2, 40)).astype(np.float32)
    plain = ort.InferenceSession(graphs.float_convolutions(quantised(rows=400)), providers=["CPUExecutionProvider"])
    assert np.array_equal(ort.InferenceSession(str(ready / "model.onnx"), how, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0], plain.run(None, {"x": x})[0])


def test_two_runs_that_make_the_copy_at_once_share_one_and_leave_nothing_behind(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(languages.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "model.onnx").write_bytes(quantised(rows=400))
    both = Barrier(2)
    monkeypatch.setattr(languages, "float_convolutions", lambda model: both.wait(20) and False or graphs.float_convolutions(model))  # neither is through before the other has begun
    with ThreadPoolExecutor(2) as pool:
        one, two = pool.map(lambda _: languages.prepared(tmp_path / "a", ["model.onnx"], "0123456789abcdef"), range(2))
    assert one == two and [p.name for p in (tmp_path / "pavfmt").iterdir()] == [one.name] and len(list(one.iterdir())) == 3
    assert "slow way" not in capsys.readouterr().err


@pytest.mark.parametrize("harm", ["one byte", "its sums"])
def test_a_copy_that_opens_with_wrong_numbers_is_made_anew(tmp_path, monkeypatch, harm):
    monkeypatch.setattr(languages.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "model.onnx").write_bytes(quantised(rows=400))
    made = lambda: languages.prepared(tmp_path / "a", ["model.onnx"], "0123456789abcdef") / "model.onnx.data"
    right = made().read_bytes()
    first = made().stat().st_mtime_ns
    assert made().stat().st_mtime_ns == first  # a whole one stays
    if harm == "one byte":
        made().write_bytes(right[:5000] + bytes([right[5000] ^ 1]) + right[5001:])
    else:
        (made().parent / languages.SUMS).unlink()
    assert made().read_bytes() == right and made().stat().st_mtime_ns != first


@pytest.mark.parametrize("problem, stays", [(RuntimeError("External initializer: data is out of bounds"), False), (MemoryError("bad allocation"), True)])
def test_a_copy_that_is_broken_is_made_anew_and_the_words_are_read_all_the_same(tmp_path, monkeypatch, problem, stays):
    model, ready = tmp_path / "model", tmp_path / "ready"
    model.mkdir(), ready.mkdir()
    monkeypatch.setattr(languages.models, "fetch", lambda repo, file, revision: model / file)
    monkeypatch.setattr(languages, "prepared", lambda *_: ready)
    monkeypatch.setattr(languages.onnx_asr, "load_model", lambda kind, place, **_: SimpleNamespace(with_timestamps=lambda: place) if place == model else (_ for _ in ()).throw(problem))
    with pytest.raises(MemoryError) if stays else nullcontext():
        assert languages.recogniser(("some/words", "0" * 40), "words", [], keep=True) == model
    assert ready.exists() == stays


def test_a_plain_convolution_stays_as_it_is():
    model = graphs.float_convolutions(quantised())
    assert graphs.float_convolutions(model) == model
