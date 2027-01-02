"""Joins that take a while: one picture becomes another as a mixture, or an edge goes over it and uncovers the next one. The parts of the picture vote on both."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from av.codec.codec import UnknownCodecError

from .news import news
from .scan import BLOCK, block_likeness, tiles, warp

if TYPE_CHECKING:
    from .shots import Film

EXPLAINED = 0.42  # where a picture is never stranger than this, the path of the camera explains all that is seen
AT_ONCE = 0.77  # new from both sides times strange to the camera's path, in the newest frame of a whip or zoom: 0.79 to 0.99 at 17 cuts in a move, 0.75 at most in all else, of 9 clips
NOTHING = 0.52  # new from both sides: 0.23 to 0.51 in 8 zooms within one picture, 0.58 and more in 6 joins hidden by blur
FAST = 0.03  # of the width or height in a frame
LAGS = (1900, 1300, 900, 530, 270, 130)  # ms between frames compared for slow changes. Longest first, to see each change whole
LONGEST = 4000  # ms
LOOKS = 7  # frames looked at between the two
DIFFERS = 6  # levels: less than that and a block cannot say which of two pictures it shows
SURE, MAYBE = 0.6, 0.42  # of the parts agree, times how unlike the two pictures are
PAGE = 0.25  # share of the picture that is one plain page before and after: what moves on it are things, not pictures
HURRY = 11.5  # levels a frame: what looks a little like a mixture while the picture changes so fast is motion. Doubtful ones that were true had 10.3 at most, 20 of 30 false ones 12.3 and more
EDGE = 8  # frames: in fewer an edge cannot be told from luck


def joins(film: Film, taken: list[tuple]) -> list[tuple]:
    """Each as (first frame touched, first frame after, how sure, data), outside of the spans in `taken`."""
    busy = np.zeros(film.n + 1, int)
    for a, b, *_ in taken:
        busy[a : b + 1] += 1
    busy, seen, found, soft = np.append(0, np.cumsum(busy)), [], [], None
    for ms in LAGS:
        lag = max(4, round(ms / film.frame_ms))
        starts = np.arange(0, film.n - lag, max(1, lag // 6))
        starts = starts[busy[starts + lag + 1] == busy[starts + 1]]
        starts = starts[film.changed(starts, starts + lag) > 0.4] if len(starts) else starts
        over = film.unlike(starts, starts + lag)
        room = max(2, lag // 2)
        beside = np.maximum(film.unlike(np.maximum(starts - room, 0), starts), film.unlike(starts + lag, np.minimum(starts + lag + room, film.n - 1)))
        new = (over > 0.4) & (over > 1.3 * beside)  # more is new than just before and just after: no camera or runner that goes on and on
        starts, over = starts[new], over[new]
        for i in range(0, len(starts), 200):
            seen += mixtures(film, starts[i : i + 200], over[i : i + 200], lag)
        if lag >= EDGE and len(starts):
            soft = breaks(film) if soft is None else soft
            seen += [edge for a in starts[over > 0.5].tolist() if (edge := travels(film, soft, a, lag))]
    refused: list[tuple[int, int]] = []
    for score, a, b, data in sorted(seen, key=lambda row: -row[0]):
        if any(a < z and b > y for y, z, *_ in found) or any(min(b, z) - max(a, y) > 0.5 * (b - a) for y, z in refused):
            continue
        low = max((z for _, z, *_ in [*taken, *found] if z <= a), default=0)
        high = min((y for y, *_ in [*taken, *found] if y >= b), default=film.n - 1)
        span = (a, b) if data else whole(film, a, b, low, high)
        if not span and score > SURE:  # surely one: perhaps the pictures stop while they mix, or its edges stay unclear
            span = whole(film, a, b, low, high, still=True) or (a, b)
        if span and 2 < span[1] - span[0] <= LONGEST / film.frame_ms and (all_of_it := exchanged(film, *span)) > 0.95 and film.page(*span) < PAGE and not film.carried(*span) and not film.same(*span) and not film.goes_on(*span):
            sure = score > SURE and all_of_it > 0.99 and (not data or "direction" in data)
            if not sure and film.scan.diff[span[0] + 1 : span[1] + 1].mean() > HURRY:
                refused.append(span)
                continue
            found.append((span[0] + 1, span[1], 0.9 if sure else 0.55, data or {"type": fade(film, *span)}))
        elif span:
            refused.append(span)
    return found


def agreed(one: list[tuple], other: list[tuple]) -> list[tuple]:
    """What two finders tell that fail in different ways. Where both see a join it is sure, and the first one says what and when; what one of them tells alone stays a doubt."""

    def seen(join: tuple, by: list[tuple]) -> bool:
        return any(a < join[1] and join[0] < b for a, b, *_ in by)

    return [(a, b, 0.9 if seen((a, b), other) else min(conf, 0.55), data) for a, b, conf, data in one] + [(a, b, 0.55, data) for a, b, _, data in other if not seen((a, b), one)]


def exchanged(film: Film, a: int, b: int) -> float:
    """Share of the blocks with any detail that show something else afterwards. A join exchanges the whole picture, a thing that is taken away or a focus that wanders does not."""
    one, two = tiles(film.scan.luma[[a, b]])
    rough = film.live(np.array([a]), np.array([b]))[0] & (np.maximum(one.var(1), two.var(1)) > 9)
    return float((((two - one) ** 2).mean(1) > DIFFERS**2)[rough].mean()) if rough.any() else 1.0


def mixtures(film: Film, starts: np.ndarray, over: np.ndarray, lag: int) -> list[tuple]:
    """(score, a, b, None) where all parts of the picture say the same share of the picture `lag` frames on, and that share rises evenly."""
    luma = film.scan.luma
    old = tiles(luma[starts])
    gap = tiles(luma[starts + lag]) - old
    size = (gap * gap).sum(2)
    tells = (size > DIFFERS**2 * gap.shape[2]) & film.live(starts, starts + lag)
    share, off = [], []
    for k in np.unique(np.round(np.arange(1, LOOKS + 1) * lag / (LOOKS + 1)).astype(int)):
        now = tiles(luma[starts + k]) - old
        share.append((now * gap).sum(2) / np.maximum(size, 1))
        miss = now - share[-1][..., None] * gap
        off.append((miss * miss).sum(2) / np.maximum(size, 1))
    share, off = np.stack(share, 2), np.stack(off, 2)
    some = tells.sum(1) > 5
    level = np.zeros((len(starts), share.shape[2]))
    level[some] = np.nanmedian(np.where(tells[some][..., None], share[some], np.nan), 1)
    agree = ((np.abs(share - level[:, None]) < 0.15) & (off < 0.15)).all(2) & tells
    steps = np.diff(np.column_stack([np.zeros(len(starts)), level, np.ones(len(starts))]), axis=1)
    even = some & (steps.max(1) < 0.5) & (steps.min(1) > -0.04) & (tells.mean(1) > 0.4)
    score = np.where(even, agree.sum(1) / np.maximum(tells.sum(1), 1) * over, 0)
    for k in np.flatnonzero((score <= MAYBE) & (over > 0.5)):
        score[k] = both_move(film, int(starts[k]), int(starts[k]) + lag)
    return [(float(score[k]), int(starts[k]), int(starts[k]) + lag, None) for k in np.flatnonzero(score > MAYBE)]


def meanwhile(film: Film, a: int, b: int, frames: np.ndarray) -> tuple[np.ndarray, ...] | None:
    """What the pictures of frame a and frame b would show at these frames, as tiles, and which blocks of both are still in sight. None when neither moves.

    Between a and b a mixture hides every step, so each keeps the pace it has just beside it.
    """
    steps, near, luma = film.scan.step, max(3, round(130 / film.frame_ms)), film.scan.luma
    scale, (high, wide) = luma.shape[2] / film.w, luma.shape[1:]
    paces = [np.median(part, 0) if len(part) else np.zeros(4) for part in (steps[max(1, a - near + 1) : a + 1], steps[b + 1 : b + near + 1])]
    if all((np.abs(pace) * (scale, scale, wide / 2, wide / 2)).sum() * (b - a) < 1 for pace in paces):
        return None
    total, shown, seen = np.cumsum(steps, 0), [], np.ones((len(frames), high, wide), bool)
    for at, way, pace in ((a, 1, paces[0]), (b, -1, paces[1])):
        picture, rows = luma[at].astype(np.float32), []
        for n, k in enumerate(frames):
            step = (pace * (k - at) if way * (k - at) > 0 else total[k] - total[at]) * (scale, scale, 1, 1)
            rows.append(warp(picture, step))
            seen[n] &= warp(np.ones((high, wide), np.float32), step, 0) > 0.99
        shown.append(tiles(np.stack(rows)))
    return *shown, tiles(seen).min(2) > 0


def both_move(film: Film, a: int, b: int) -> float:
    """Share of the parts that agree on a mixture of two pictures that move on meanwhile, times how unlike these two are once the first has moved on to where the second stands."""
    at = a + np.unique(np.round(np.arange(1, LOOKS + 2) * (b - a) / (LOOKS + 1)).astype(int))
    shown = meanwhile(film, a, b, at)
    if shown is None:
        return 0
    one, two = (rows[-1] - rows[-1].mean(1, keepdims=True) for rows in shown[:2])
    rough = (one * one).mean(1) + (two * two).mean(1)
    alike = ((2 * (one * two).mean(1) + 1) / (rough + 1))[shown[2][-1] & (rough > 9)]
    apart = 1 - np.clip(np.median(alike), 0, 1) if len(alike) > 5 else 0
    share, off, tells = (rows[:-1] for rows in mixed(tiles(film.scan.luma[at]), *shown))
    if tells.sum(1).min() < 6 or tells.mean() < 0.4:
        return 0
    level = np.array([np.median(x[use]) for x, use in zip(share, tells)])
    rises = np.diff([0, *level, 1])
    if rises.max() > 0.5 or rises.min() < -0.04:
        return 0
    agree = (np.abs(share - level[:, None]) < 0.15) & (off < 0.15)
    return float((agree & tells).sum() / tells.sum() * apart)


def mixed(now: np.ndarray, old: np.ndarray, new: np.ndarray, seen: np.ndarray) -> tuple[np.ndarray, ...]:
    """For every frame and block: how much of the new picture is in it, how much is left unexplained, and whether it can tell."""
    gap = new - old
    size = (gap * gap).sum(2)
    share = ((now - old) * gap).sum(2) / np.maximum(size, 1)
    miss = now - old - share[..., None] * gap
    return share, (miss * miss).sum(2) / np.maximum(size, 1), (size > DIFFERS**2 * gap.shape[2]) & seen


def breaks(film: Film) -> np.ndarray:
    """(frames, blocks): how much each block is another one than just before, summed over the few frames an edge takes to cross it."""
    luma, out = film.scan.luma, np.zeros(film.tone.shape, np.float32)
    for i in range(1, film.n, 500):
        t = np.arange(i, min(film.n, i + 500))
        alike = block_likeness(luma[t - 1], luma[t])
        out[t] = np.where(np.isnan(alike), np.clip(np.abs(film.tone[t] - film.tone[t - 1]) / 25, 0, 1), 1 - np.clip(alike, 0, 1))
    total, near, at = np.vstack([np.zeros(out.shape[1]), np.cumsum(out, 0)]), max(1, round(60 / film.frame_ms)), np.arange(film.n)
    return total[np.minimum(at + near + 1, film.n)] - total[np.maximum(at - near, 0)]


def travels(film: Film, soft: np.ndarray, a: int, lag: int) -> tuple | None:
    """(score, a, b, data) if the parts of the picture break one after another, just when an edge that goes over it would reach them."""
    part = film.live(np.array([a]), np.array([a + lag]))[0] & (np.ptp(film.scan.luma[a : a + lag : 3].reshape(-1, *film.scan.luma.shape[1:]), axis=0).max() > 0)
    rows, cols = film.middles / BLOCK
    tall, wide = rows.max() + 0.5, cols.max() + 0.5
    x, y = cols / wide, rows / tall
    inside = soft[a : a + lag][:, part]
    beside = np.concatenate([soft[max(0, a - lag // 2) : a], soft[a + lag : a + lag + lag // 2]])[:, part]
    if part.sum() < 12 or np.median(inside.max(0)) < max(0.4, 1.5 * np.median(beside.max(0)) if len(beside) else 0):
        return None
    when, best = inside.argmax(0).astype(float), None
    for way, place in (("plane", np.stack([x, y], 1)), ("round", np.hypot((x - 0.5) * wide / tall, y - 0.5)[:, None]), ("halves", np.abs(x - 0.5)[:, None]), ("halves", np.abs(y - 0.5)[:, None])):
        spot, good = np.column_stack([place[part], np.ones(part.sum())]), np.ones(part.sum(), bool)
        for _ in range(4):  # a few parts are disturbed by what moves in them
            line = np.linalg.lstsq(spot[good], when[good], rcond=None)[0]
            off = np.abs(when - spot @ line)
            good = off <= max(np.percentile(off, 55), 0.07 * lag)
        agree = (off <= max(1, 0.07 * lag)).mean()
        told = spot @ line
        if 0.55 < np.ptp(told) / lag < 1.5 and (best is None or agree > best[0]):
            best = agree, way, line, told
    if best is None or best[0] < 0.55:
        return None
    agree, way, line, told = best
    margin = (np.abs(line[:-1]).sum() * 0.5 / max(wide, tall)) if way == "plane" else 0  # an edge comes from beyond the middle of the outermost block
    start, end = a + int(np.floor(told.min() - margin)) - 1, a + int(np.ceil(told.max() + margin))
    stays = in_place(film, a, lag, when, part)
    data = {"type": "wipe" if stays else "push"}
    if way == "plane":
        across, down = line[:2]
        data["direction"] = ("right" if across > 0 else "left") if abs(across) > abs(down) else ("down" if down > 0 else "up")
    return float(agree) if stays else min(float(agree), SURE), max(0, start), min(film.n - 1, end), data


def in_place(film: Film, a: int, lag: int, when: np.ndarray, part: np.ndarray) -> bool:
    """Whether the old picture still stands where it was in the parts the edge has not reached: a wipe. In a push or a turning cube it travels with the edge."""
    far = np.flatnonzero(when > 0.35 * lag)
    just = np.maximum(when[far] - max(2, round(80 / film.frame_ms)), 0).astype(int)
    rows = tiles(film.scan.luma[a : a + lag])[:, part]
    old, now = rows[0, far], rows[just, far]
    old, now = old - old.mean(1, keepdims=True), now - now.mean(1, keepdims=True)
    rough = (old * old).mean(1) > 9
    alike = (2 * (old * now).mean(1) + 1) / ((old * old).mean(1) + (now * now).mean(1) + 1)
    return bool(rough.any() and np.median(alike[rough]) > 0.5)


def whole(film: Film, a: int, b: int, low: int, high: int, still: bool = False) -> tuple[int, int] | None:
    """The mixture that frames a to b are part of: the last frame that shows nothing of it and the first that is all of the next picture."""
    luma, first = film.scan.luma, (a, b)
    for _ in range(6):  # until nothing of it lies outside
        before, start = (a, b), max(low, a - max(3, (b - a) // 2))
        at = np.arange(start, min(high, b + max(3, (b - a) // 2)) + 1)
        frames = tiles(luma[at])
        shown = (None if still else meanwhile(film, a, b, at)) or (*(np.broadcast_to(frames[k - start], frames.shape) for k in (a, b)), np.ones(frames.shape[:2], bool))
        share, _, tells = mixed(frames, *shown)
        if tells[a - start : b - start + 1].sum(1).min() < 6:
            return None
        level = np.array([np.median(x[use]) if use.any() else np.nan for x, use in zip(share, tells)])
        level = np.where(np.isnan(level), np.interp(at, at[~np.isnan(level)], level[~np.isnan(level)]), level)
        a, b = (start + k for k in climb(level, a - start, b - start))
        if (a, b) == before:
            break
        if a >= first[1] or b <= first[0]:
            return None
    return a, b


def climb(level: np.ndarray, a: int, b: int) -> tuple[int, int]:
    """From where the level is half outwards, as far as it still rises: the last place at rest before it and the first one after."""
    least, top, ends = 0.2 * (level[b] - level[a]) / (b - a), len(level) - 1, []
    half = a + int(np.argmax(level[a : b + 1] >= (level[a] + level[b]) / 2))
    for way in (-1, 1):
        k = half
        while 0 <= k + way <= top and (way * (level[k + way] - level[k]) > least or 0 <= k + 2 * way <= top and way * (level[k + 2 * way] - level[k]) > 2 * least):
            k += way
        ends.append(k)
    return ends[0], ends[1]


def fade(film: Film, a: int, b: int) -> str:
    """A mixture with black is a fade. A title may stand on the black."""
    black = [(tiles(film.scan.luma[k : k + 1])[0].max(1) < 20).mean() > 0.8 for k in (a, b)]
    return "fade_out" if black[1] > black[0] else "fade_in" if black[0] > black[1] else "dissolve"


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
        fast = a + np.flatnonzero((film.leap[a:b] > FAST) & (film.alien[a:b] < EXPLAINED))
        if len(fast) > 2 and film.alien[fast[0] : fast[-1] + 1].max() < EXPLAINED:  # the camera turns, and its path explains what is seen: one take, unless another picture stands at either end
            way = scan.step[a + int(np.hypot(*scan.step[a:b, :2].T).argmax()), :2]
            first, after = fast[[0, -1]].tolist()
            first, after = first - (first > a and film.same_hurried(first - 1, way)), after + 1 + (after + 1 < b and film.same_hurried(after + 1, way))
            film.turns.append((first, after))
            if first - a < 2 and b - after < 2:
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


def looked_into(film: Film, joins: list[tuple]) -> list[tuple]:
    """Whips and zooms once more, frame by frame. What one frame brings all at once is a cut in the middle of a fast move; where nothing new comes, the camera only went somewhere else in one take."""
    scan, left = film.scan, []
    if scan.small is None:
        return joins
    for a, b, conf, data in joins:
        if data["type"] not in ("whip", "zoom"):
            left.append((a, b, conf, data))
            continue
        low = max(0, a - 3)
        try:
            new = news(scan, low, b + 5).mean((1, 2))[a - 1 - low : b + 2 - low]
        except UnknownCodecError:  # this copy of FFmpeg cannot code: nobody else can say it
            return joins
        fresh = new * film.alien[a - 1 : b + 2]  # new, and no way of the camera leads there
        at = a - 1 + int(fresh.argmax())
        alone = np.delete(fresh, at - a + 1).max() < 0.6 * fresh.max() or scan.diff[at - 1] < 0.2 * scan.diff[at]  # in a spin many frames in a row are so
        if fresh.max() > AT_ONCE and alone:
            film.within.append(at)
            film.turns += [(a, at), (at + 1, b)]
        elif new.max() < NOTHING and conf < 0.9 or new.max() < NOTHING and data["type"] == "zoom":
            film.turns.append((a, b))
        else:
            left.append((a, b, conf, data))
    return left
