"""Texts that are hard to read because they are hardly lighter or darker than what is right around their letters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .media import Media

LINEAR = np.where(np.arange(256) <= 10, np.arange(256) / 255 / 12.92, ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4)
MOST = 60  # texts that are looked at


def contrasts(media: Media, texts: list[dict]) -> list[float | None]:
    """The contrast of each text, 1 to 21, as WCAG 1.4.3 works it out, in the middle of its time. None where its letters cannot be told from the rest."""
    when = [int(abs(media.times - (e["start"] + e["end"]) / 2).argmin()) for e in texts[:MOST]]
    seen = {f.index: f.image for f in media.frames(pick=set(when))}
    return [contrast(seen[i], e["data"]) if i in seen else None for i, e in zip(when, texts)]


def contrast(picture: np.ndarray, text: dict) -> float | None:
    x, y, w, h = (round(v) for v in text["box"])
    spare = max(2, round(0.3 * h))
    part = picture[max(0, y - spare) : y + h + spare, max(0, x - spare) : x + w + spare]
    code = {"white": "#ffffff", "black": "#000000"}.get(text["colour"], text["colour"])
    off = np.abs(part.astype(np.int16) - [int(code[k : k + 2], 16) for k in (1, 3, 5)]).max(2)
    light = LINEAR[part] @ [0.2126, 0.7152, 0.0722] + 0.05
    thick, one = max(1, round(text["height"] / 12)), np.ones((3, 3), np.uint8)
    found = []
    for close in (40, 15):  # the ground may have nearly the same colour
        letters = (off < close).astype(np.uint8)
        rings = [cv2.dilate(letters, one, iterations=far) - cv2.dilate(letters, one, iterations=near) for near, far in ((1, thick + 1), (thick, 2 * thick + 1))]
        if letters.mean() < 0.6 and min(quarter.mean() for quarter in np.array_split(letters, 4, axis=1)) > 0.05 and min(ring.sum() for ring in rings) > 20:
            ink, *around = (np.median(light[where > 0]) for where in (letters, *rings))  # an outline may do what the ground does not
            found += [max(ink, other) / min(ink, other) for other in around]
    return float(max(found)) if found else None
