"""Flicker that can harm people with photosensitive epilepsy, held against the limit of WCAG 2.3.1: three flashes in any one second."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .scan import Scan

PARTS = 2  # half the width by half the height: a flash counts where most of such a part flashes at once, as on television. In less, things that pass look the same
STEP, BRIGHT = 0.1, 0.8  # of full white: how much lighter and darker again it must get, and how dark the darker side must be
LIMIT = 3


def flicker(scan: Scan) -> list[list]:
    """Each stretch with more than three flashes in a second, as [from ms, to ms, how many in its worst second]."""
    light = np.where(np.arange(256) <= 10, np.arange(256) / 255 / 12.92, ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4)
    n, high, wide = scan.luma.shape
    tall, broad = high // PARTS, wide // PARTS
    over: list[tuple[float, float, int]] = []
    for y in range(0, high - tall + 1, max(1, tall // 2)):
        for x in range(0, wide - broad + 1, max(1, broad // 2)):
            level = light[scan.luma[:, y : y + tall, x : x + broad]].reshape(n, -1)
            level = np.partition(level, level.shape[1] // 2, axis=1)[:, level.shape[1] // 2]
            turns = scan.ms[_turns(level)]
            flashes = 2 * LIMIT + 2  # a flash is there and back
            for a, b in zip(turns, turns[flashes - 1 :]):
                if b - a <= 1000:
                    over.append((a, b, int(np.searchsorted(turns, a + 1000, "right") - np.searchsorted(turns, a)) // 2))
    found: list[list] = []
    for a, b, count in sorted(over):
        if found and a <= found[-1][1]:
            found[-1][1:] = max(float(b), found[-1][1]), max(count, found[-1][2])
        else:
            found.append([float(a), float(b), count])
    return found


def _turns(level: np.ndarray) -> list[int]:
    """Where it has got lighter or darker by a step, after it had gone the other way."""
    out, low, top, way = [], level[0], level[0], 0
    for i, now in enumerate(level.tolist()):
        low, top = min(low, now), max(top, now)
        if way <= 0 and now - low >= STEP and low < BRIGHT:
            out, way, top = [*out, i], 1, now
        elif way >= 0 and top - now >= STEP and now < BRIGHT:
            out, way, low = [*out, i], -1, now
    return out
