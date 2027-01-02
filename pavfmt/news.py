"""What each frame shows that its neighbours do not hold, measured with the encoder that every copy of FFmpeg brings along.

An encoder asks of each block whether it has seen it before, and where it went. We let it code small copies of the video forwards and
backwards and keep only the motion. What the moved block does not explain, after a change of light is forgiven, is new.
A cut is new both ways at one place. What comes in, goes, flashes or passes the lens is new one way only.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from typing import TYPE_CHECKING

import av
import cv2
import numpy as np
from av.sidedata.sidedata import Type

if TYPE_CHECKING:
    from .scan import Scan

LINES, SIDE = 180, 16  # height or width of the small copy, and px of a block
GRAIN = 2.0  # levels that are noise
BESIDE = 12  # steps on each side that say what is usual


def news(scan: Scan, first: int = 0, last: int | None = None) -> np.ndarray:
    """(n, rows, cols) for the frames from `first` to before `last`: the share of each block that is new both ways between a frame and the one before it, 0 to 1."""
    small = scan.small[first:last]
    size = _size(*small.shape[1:])
    there, back = _new(small, size), _new(small[::-1], size)[::-1]
    both = np.zeros_like(there)
    both[1:] = np.minimum(there[1:], back[:-1])
    return both


def at(scan: Scan, steps: list[int]) -> list[float]:
    """How much more of the picture is new at each of these frames than is usual in the steps beside it. What too little is stands in shots.NEW."""
    found: dict[int, float] = {}
    for group in _near(sorted(set(steps))):
        first = max(0, group[0] - BESIDE - 2)
        share = news(scan, first, group[-1] + BESIDE + 2).mean((1, 2))
        for step in group:
            k = step - first
            found[step] = max((_over(share, i) for i in range(max(1, k - 1), min(len(share), k + 2))), default=0.0)
    return [found[step] for step in steps]


def _near(steps: list[int]) -> list[list[int]]:
    """Steps whose neighbourhoods meet are coded in one go."""
    groups: list[list[int]] = []
    for step in steps:
        if groups and step - groups[-1][-1] <= 2 * BESIDE:
            groups[-1].append(step)
        else:
            groups.append([step])
    return groups


def _over(share: np.ndarray, i: int) -> float:
    beside = np.concatenate([share[max(1, i - BESIDE) : i], share[i + 1 : i + 1 + BESIDE], [0]])
    return float(share[i] - np.percentile(beside, 60))


def _size(high: int, wide: int) -> tuple[int, int]:
    """Whole blocks, near 180 lines at the short side."""
    by = LINES / min(high, wide)
    return tuple(max(2, round(side * by / SIDE)) * SIDE for side in (high, wide))


def _new(pictures: Iterable[np.ndarray], size: tuple[int, int]) -> np.ndarray:
    """The share of each block that the block it came from does not explain."""
    high, wide = size
    coder = av.CodecContext.create("mpeg4", "w")
    coder.width, coder.height, coder.pix_fmt, coder.time_base, coder.thread_count = wide, high, "yuv420p", Fraction(1, 25), 1
    coder.options = {"motion_est": "epzs", "me_range": "48", "g": "600", "sc_threshold": "1000000000", "qmin": "6", "qmax": "6", "flags": "+mv4"}
    reader = None
    found, last = [], None
    across, down = np.meshgrid(np.arange(wide, dtype=np.float32), np.arange(high, dtype=np.float32))
    grey = np.full((high // 2, wide), 128, np.uint8)
    for i, picture in enumerate(pictures):
        y = cv2.resize(picture, (wide, high), interpolation=cv2.INTER_AREA)
        frame = av.VideoFrame.from_ndarray(np.vstack([y, grey]), "yuv420p")
        frame.pts = i
        for packet in coder.encode(frame):
            if reader is None:
                reader = av.CodecContext.create("mpeg4", "r")
                reader.extradata, reader.thread_count, reader.options = coder.extradata, 1, {"flags2": "+export_mvs", "flags": "+low_delay"}
            for shown in reader.decode(packet):
                moves = shown.side_data.get(Type.MOTION_VECTORS)
                found.append(np.ones((high // SIDE, wide // SIDE), np.float32) if last is None or moves is None else _rest(y, last, moves.to_ndarray(), across, down))
        last = y
    return np.stack(found)


def _rest(y: np.ndarray, last: np.ndarray, moves: np.ndarray, across: np.ndarray, down: np.ndarray) -> np.ndarray:
    """How much of each block is left when the block it came from is laid over it, brighter or darker as it may be."""
    high, wide = y.shape
    rows, cols = high // SIDE, wide // SIDE
    way = np.zeros((rows, cols, 2), np.float32)
    way[moves["dst_y"] // SIDE, moves["dst_x"] // SIDE] = np.stack([moves["motion_x"], moves["motion_y"]], 1) / moves["motion_scale"][:, None]
    way = _wide(way)
    came = cv2.remap(last, across + way[..., 0], down + way[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    y = y.astype(np.float32)
    mean = lambda image: cv2.resize(image, (cols, rows), interpolation=cv2.INTER_AREA)
    level, before = mean(y), mean(came)
    y, came = y - _wide(level), came - _wide(before)
    detail = mean(np.abs(y))
    gain = np.clip((detail + 1) / (mean(np.abs(came)) + 1), 0.5, 2)
    left = mean(np.abs(y - came * _wide(gain))) + 0.15 * np.abs(level - before)
    return np.clip((left - GRAIN) / (detail + GRAIN), 0, 1)


def _wide(blocks: np.ndarray) -> np.ndarray:
    return cv2.resize(blocks, None, fx=SIDE, fy=SIDE, interpolation=cv2.INTER_NEAREST)
