"""Joins too quick and too blurred to follow: one picture hurries away, and another one is there."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .shots import Film

EXPLAINED = 0.42  # where a picture is never stranger than this, the path of the camera explains all that is seen
PAGE = 0.25  # share of the picture that is one plain page before and after: what moves on it are things, not pictures


def hurried(film: Film, taken: list[tuple]) -> list[tuple]:
    """Whips, spins, zooms through a blur: for some frames in a row nothing of the picture before is found again, and then another scene is there. A cut takes one frame."""
    free = np.ones(film.n, bool)
    for a, b, *_ in taken:
        free[a : b + 1] = False
    scan, near, found = film.scan, max(4, round(250 / film.frame_ms)), []
    wild = free & (np.maximum(film.jump, film.swap) > 0.3)
    edge = np.flatnonzero(np.diff(np.concatenate([[0], wild | np.append(wild[1:], False) & np.insert(wild[:-1], 0, False), [0]])))
    for a, b in zip(edge[::2].tolist(), edge[1::2].tolist()):
        if b - a < 2 or (b - a) * film.frame_ms > 900 or a < near or b > film.n - 2 or found and a < found[-1][1]:
            continue
        calm = np.median(scan.diff[a - near : a]), np.median(scan.diff[b : b + near])
        while a > 1 and free[a - 1] and scan.diff[a - 1] > 2.5 * calm[0] + 1:
            a -= 1
        while b < film.n - 1 and free[b] and scan.diff[b] > 2.5 * calm[1] + 1:
            b += 1
        if b - a > 3 and film.alien[a + 1 : b - 1].max() < EXPLAINED:  # the camera turns fast, and its path explains what is seen: one take, unless another picture stands at either end
            film.turns.append((a + (not film.same_blurred(a)), b - (not film.same_blurred(b - 1))))
            continue
        if b > film.n - near:
            continue
        gone = sum(scan.lost(k)[0] > 0.55 for k in range(a, b))
        most, second = np.sort(scan.diff[a:b])[::-1][:2]
        if second < 0.5 * most or 3 * gone < b - a:
            continue  # one frame alone parts the two, or the camera hurries, can be followed, and then there is a cut
        if b - a < 3 or gone < 2 or film.page(a - 1, b) > PAGE or film.same(a - 1, b) or film.unlike(np.array([a - 1]), np.array([b]))[0] < 0.4:
            continue
        clear = min(np.median(scan.sharp[max(0, a - near) : a]), np.median(scan.sharp[b : b + near]))
        grow = scan.step[a:b, 2]
        zooms = np.abs(grow).max() > 0.03 and np.abs(grow).sum() > 0.06
        if not zooms and (gone < 3 or scan.sharp[a:b].min() > 0.7 * clear):
            continue  # a picture shown for one frame between two cuts
        found.append((a, b, 0.55, {"type": "zoom"} if zooms else {"type": "whip"}))
    return found
