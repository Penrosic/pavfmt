import numpy as np
import onnxruntime as ort

from pavfmt import graphs
from pavfmt.graphs import Node, put, tensor


def value(name, *shape, kind=1):
    dims = b"".join(put(1, put(1, n) if n else put(2, b"n")) for n in shape)
    return put(1, name.encode()) + put(2, put(1, put(1, kind) + put(2, dims)))


def setting(name, *numbers):
    return put(1, name.encode()) + b"".join(put(8, n) for n in numbers) + put(20, 7)


def quantised():
    """One convolution as the quantiser of onnxruntime writes it, with a bias after it."""
    weights = np.random.default_rng(0).integers(-127, 127, (3, 2, 3)).astype(np.int8)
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
    stored = [whole, zero, tensor("scale", np.array(0.02, np.float32)), tensor("bias", np.ones((1, 3, 1), np.float32))]
    graph = b"".join([*(put(1, n.packed()) for n in nodes), put(2, b"g"), *(put(5, s) for s in stored), put(11, value("x", 1, 2, 0)), put(12, value("out", 1, 3, 0))])
    return put(1, 8) + put(7, graph) + put(8, put(1, b"") + put(2, 17))


def test_a_quantised_convolution_becomes_a_plain_one_with_the_same_answer():
    before = quantised()
    after = graphs.float_convolutions(before)
    assert b"ConvInteger" in before and b"ConvInteger" not in after and b"DynamicQuantizeLinear" not in after
    x = np.random.default_rng(1).normal(size=(1, 2, 40)).astype(np.float32)
    old, new = (ort.InferenceSession(m, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0] for m in (before, after))
    assert new.shape == old.shape == (1, 3, 20) and np.abs(new - old).max() < 0.15 < np.abs(new).max()


def test_a_plain_convolution_stays_as_it_is():
    model = graphs.float_convolutions(quantised())
    assert graphs.float_convolutions(model) == model
