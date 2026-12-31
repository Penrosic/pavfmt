"""Rewrites slow steps in a model file. Works on the bytes of the file, because the package for editing models is larger than all of this one."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

GRAPH, NODE, STORED, OUTPUT = 7, 1, 5, 12  # field numbers of the format
KINDS = {1: np.float32, 2: np.uint8, 3: np.int8}


@dataclass
class Node:
    kind: str
    inputs: list[str]
    outputs: list[str]
    settings: list[memoryview] = field(default_factory=list)

    def packed(self) -> bytes:
        texts = [(1, i.encode()) for i in self.inputs] + [(2, o.encode()) for o in self.outputs] + [(4, self.kind.encode())]
        return b"".join(put(*x) for x in texts + [(5, s) for s in self.settings])


def float_convolutions(model: bytes) -> bytes:
    """The model with its ConvInteger steps as plain ones. onnxruntime has no fast code for the quantised kind and spends ten times as long on it."""
    top = list(fields(memoryview(model)))
    parts = list(fields(next(v for n, v in top if n == GRAPH)))
    nodes = [(raw, read_node(raw)) for n, raw in parts if n == NODE]
    stored = {text(raw, 8): raw for n, raw in parts if n == STORED}
    maker = {o: node for _, node in nodes for o in node.outputs}
    users = defaultdict(list)
    for _, node in nodes:
        for i in node.inputs:
            users[i].append(node)
    swapped: dict[int, Node] = {}
    weights = []
    for _, conv in nodes:
        if conv.kind != "ConvInteger":
            continue
        # x -> quantised x -> ConvInteger -> Cast -> times (scale of x, times scale of weights)
        taken, cast = maker.get(conv.inputs[0]), users[conv.outputs[0]]
        scaled = users[cast[0].outputs[0]] if len(cast) == 1 else []
        both = next((maker[i] for i in scaled[0].inputs if i in maker and maker[i].kind == "Mul"), None) if len(scaled) == 1 and scaled[0].kind == "Mul" else None
        scale = next((i for i in both.inputs if i in stored), None) if both else None
        if not taken or taken.kind != "DynamicQuantizeLinear" or not scale or conv.inputs[1] not in stored:
            continue
        name, zero = conv.inputs[1] + "_float", array(stored[conv.inputs[3]]) if len(conv.inputs) > 3 else 0
        weights.append(tensor(name, ((array(stored[conv.inputs[1]]).astype(np.int32) - zero) * array(stored[scale])).astype(np.float32)))
        swapped[id(scaled[0])] = Node("Conv", [taken.inputs[0], name], scaled[0].outputs, conv.settings)
    kept = [swapped.get(id(node), node) for _, node in nodes]
    raw = {id(node): packed for packed, node in nodes}
    ends = {text(v, 1) for n, v in parts if n == OUTPUT}
    while True:  # what nobody reads any more goes, from the end to the start
        read = {i for node in kept for i in node.inputs} | ends
        left = [node for node in kept if read & set(node.outputs)]
        if len(left) == len(kept):
            break
        kept = left
    body = [put(NODE, raw.get(id(node)) or node.packed()) for node in kept] + [put(n, v) for n, v in parts if n != NODE and not (n == STORED and text(v, 8) not in read)]
    return b"".join(put(n, b"".join(body + [put(STORED, w) for w in weights]) if n == GRAPH else v) for n, v in top)


def read_node(raw: memoryview) -> Node:
    node = Node("", [], [])
    for n, v in fields(raw):
        if n in (1, 2):
            (node.inputs if n == 1 else node.outputs).append(bytes(v).decode())
        elif n == 4:
            node.kind = bytes(v).decode()
        elif n == 5:
            node.settings.append(v)
    return node


def text(raw: memoryview, number: int) -> str:
    return next((bytes(v).decode() for n, v in fields(raw) if n == number), "")


def array(raw: memoryview) -> np.ndarray:
    """A stored tensor of 8-bit whole numbers or of floats."""
    shape, kind, value = [], 1, None
    for n, v in fields(raw):
        if n == 1:
            shape += [v] if isinstance(v, int) else numbers(v)
        elif n == 2:
            kind = v
        elif n == 9:
            value = np.frombuffer(v, KINDS[kind])
        elif n == 4:
            value = np.frombuffer(v, np.float32)
        elif n == 5:
            value = np.array([v] if isinstance(v, int) else numbers(v)).astype(KINDS[kind])
    return value.reshape(shape)


def tensor(name: str, value: np.ndarray) -> bytes:
    return b"".join([*(put(1, n) for n in value.shape), put(2, 1), put(8, name.encode()), put(9, value.tobytes())])


# ---- the format: number and kind of a field, then a number or a length and that many bytes


def fields(raw: memoryview) -> Iterator[tuple[int, memoryview | int]]:
    at = 0
    while at < len(raw):
        key, at = number(raw, at)
        if key & 7 == 0:
            value, at = number(raw, at)
        else:
            size, at = number(raw, at) if key & 7 == 2 else ({1: 8, 5: 4}[key & 7], at)
            value, at = raw[at : at + size], at + size
        yield key >> 3, value


def number(raw: memoryview, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = raw[at]
        value |= (byte & 127) << shift
        at, shift = at + 1, shift + 7
        if byte < 128:
            return value, at


def numbers(raw: memoryview) -> list[int]:
    found, at = [], 0
    while at < len(raw):
        value, at = number(raw, at)
        found.append(value)
    return found


def put(key: int, value: bytes | memoryview | int) -> bytes:
    if isinstance(value, int):
        return whole(key << 3) + whole(value)
    return whole(key << 3 | 2) + whole(len(value)) + bytes(value)


def whole(value: int) -> bytes:
    out = bytearray()
    while value > 127:
        out.append(value & 127 | 128)
        value >>= 7
    return bytes([*out, value])
