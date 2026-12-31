"""Where one shot ends and the next begins: cuts, transitions and flashes, exact to the frame, and what each shot looks like."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from .core import Event, Job
from .scan import BLOCK, Scan, chain, likeness, tiles, warp

LAGS = (1600, 1000, 530, 270, 130)  # ms between frames compared for slow changes. Longest first, to see each change whole
INSERT = 5  # frames
CHUNK = 500  # frames worked on at once, so memory does not grow with the video


def run(job: Job) -> None:
    film = Film(job.scan)
    flashes = film.flashes()
    joins = film.fades(flashes)
    joins += film.rushes(flashes + joins)
    cuts = film.cuts(flashes + joins)
    joins += film.blends(sorted(flashes + joins + [(t, t) for t in cuts]))
    joins.sort(key=lambda j: j[0])
    found = [film.event("flash", a, b, conf, **data) for a, b, conf, data in flashes]
    found += [film.event("transition", a, b, conf, **data) for a, b, conf, data in joins]
    found += [film.event("cut", t, t, conf, frame=int(t), **data) for t, (conf, data) in sorted(cuts.items())]
    edges = sorted(set(cuts) | {a for a, _, _, data in joins if data["type"] != "fade_out"} - {0})
    job.events += found + film.shots(edges, joins, {t for t, (_, data) in cuts.items() if "jump_cut" in data})
    for kind, words in (("cut", "straight cut"), ("transition", "dissolve, wipe, push, whip, zoom or fade between shots"), ("flash", "flash")):
        if not any(e.kind == kind for e in found):
            job.absent.append(f"No {words}: every frame was compared with its neighbours.")


class Film:
    """The scan plus what telling shots apart needs. Spans are frame indexes: first frame touched, first frame after."""

    def __init__(self, scan: Scan):
        self.scan, self.n = scan, len(scan.ms)
        self.frame_ms, self.w, self.h = scan.media.frame_ms, scan.media.width, scan.media.height
        rows, cols = scan.luma.shape[1] // BLOCK, scan.luma.shape[2] // BLOCK
        self.tone = self.in_parts(lambda part: tiles(part).mean(2), scan.luma)
        self.mean = self.in_parts(lambda part: part.mean((1, 2)), scan.luma)
        self.spread = self.in_parts(lambda part: part.std((1, 2)), scan.luma)
        self.tint = np.stack([cv2.resize(c, (cols, rows), interpolation=cv2.INTER_AREA) for c in scan.chroma]).reshape(self.n, rows * cols, 2).astype(np.int16)
        self.bars = np.concatenate([self.edges(scan.luma), self.edges(scan.luma.swapaxes(1, 2))], 1)
        self.middles = np.stack(np.divmod(np.arange(rows * cols), cols)) * BLOCK + BLOCK // 2
        near = np.arange(1, self.n)
        self.jump = np.concatenate([[0], self.unlike(near - 1, near)])
        self.area = np.concatenate([[0], self.changed(near - 1, near)])
        self.alien = np.minimum(self.jump, 1 - scan.trust)  # what no camera move explains
        shown = 1 - self.bars.reshape(self.n, 2, 2).sum(2) / scan.luma.shape[1:]
        self.x, self.y = scan.step[:, 0] / (self.w * shown[:, 1]), scan.step[:, 1] / (self.h * shown[:, 0])
        self.leap = np.maximum.reduce([np.abs(self.x), np.abs(self.y), np.abs(scan.step[:, 2])])

    @staticmethod
    def in_parts(work, rows: np.ndarray) -> np.ndarray:
        return np.concatenate([work(rows[i : i + CHUNK]) for i in range(0, len(rows), CHUNK)])

    def edges(self, luma: np.ndarray) -> np.ndarray:
        """Thickness of the plain bars above and below the picture in every frame (n, 2)."""
        level, rough = (self.in_parts(lambda part: f(part, axis=2), luma) for f in (np.mean, np.std))
        out = []
        for way in (1, -1):
            lines = (rough[:, ::way] < 3) & (np.abs(level[:, ::way] - level[:, ::way][:, :1]) < 4)
            bar = np.where(lines.all(1), 0, (~lines).argmax(1))
            at = np.minimum(bar + 1, luma.shape[1] - 1)
            inside = np.abs(luma[:, ::way][np.arange(self.n), at].astype(np.int16) - level[:, ::way][:, 0, None]) > 8
            # Text on a plain page has margins, not bars: a picture fills the line right beside its bar.
            sure = np.flatnonzero((inside.mean(1) > 0.3) & (bar > 0))
            if len(sure):
                nearest = sure[np.searchsorted(sure, np.arange(self.n)).clip(max=len(sure) - 1)]
                bar = np.minimum(np.where(lines.all(1), luma.shape[1], bar), bar[nearest])
            else:
                bar = np.zeros(self.n, int)
            out.append(bar)
        return np.stack(out, 1)

    def live(self, one: np.ndarray, two: np.ndarray) -> np.ndarray:
        """Which blocks belong to the picture in either frame of each pair, not to bars beside it."""
        top, bottom, left, right = np.minimum(self.bars[one], self.bars[two]).T[..., None]
        (row, col), (h, w) = self.middles, self.scan.luma.shape[1:]
        return (row >= top) & (row < h - bottom) & (col >= left) & (col < w - right)

    def event(self, kind: str, a: int, b: int, conf: float, **data) -> Event:
        ends = np.append(self.scan.ms, self.scan.media.duration_ms)
        return Event("picture", kind, float(ends[a]), float(ends[b]), conf, self.frame_ms / 2, "shots", data)

    def unlike(self, one: np.ndarray, two: np.ndarray) -> np.ndarray:
        """0 same picture to 1 another, whatever the brightness. Pictures without detail are told apart by colour."""
        out = []
        for i in range(0, len(one), CHUNK):
            a, b = one[i : i + CHUNK], two[i : i + CHUNK]
            alike = likeness(self.scan.luma[a], self.scan.luma[b])
            out.append(np.where(np.isnan(alike), self.changed(a, b), 1 - alike))
        return np.concatenate(out) if out else np.zeros(0)

    def changed(self, one: np.ndarray, two: np.ndarray) -> np.ndarray:
        """Share of the picture whose average brightness or colour differs."""
        live = self.live(one, two)
        luma = (np.abs(self.tone[one] - self.tone[two]) > 6) & live
        tint = (np.abs(self.tint[one] - self.tint[two]).max(2) > 8) & live
        return np.maximum(luma.sum(1), tint.sum(1)) / np.maximum(live.sum(1), 1)

    def recoloured(self, a: int, b: int) -> float:
        """How far the brightness of the blocks is from the same mix, wherever each block sits."""
        return float(np.abs(np.sort(self.tone[a]) - np.sort(self.tone[b])).mean())

    def same(self, a: int, b: int) -> bool:
        """The same scene in both frames, perhaps from another framing."""
        if self.unlike(np.array([a]), np.array([b]))[0] < 0.4:
            return True
        top, bottom, left, right = np.minimum(self.bars[a], self.bars[b]) + 1
        one, two = (self.scan.luma[i, top:-bottom, left:-right] for i in (a, b))
        fit = max(cropped(one, two), cropped(two, one))
        # An upside-down picture shows how well these two would match by luck.
        return fit > 0.7 and fit > 0.22 + max(cropped(one, two[::-1]), cropped(two, one[::-1]))

    def carried(self, a: int, b: int) -> bool:
        """The camera's own path from frame a leads to what frame b shows."""
        step = chain(self.scan.step[a + 1 : b + 1]) * (self.scan.luma.shape[2] / self.w, self.scan.luma.shape[2] / self.w, 1, 1)
        return likeness(warp(self.scan.luma[a], step)[None], self.scan.luma[b][None])[0] > 0.5

    def flashes(self) -> list[tuple]:
        found, t, longest = [], 1, max(2, round(400 / self.frame_ms))
        while t < self.n - 1:
            before, rise = self.mean[t - 1], self.mean[t] - self.mean[t - 1]
            t += 1
            if abs(rise) < 7:
                continue
            if abs(rise) < 20:
                # A faint flash lifts nearly the whole frame at once.
                delta = (self.tone[t - 1] - self.tone[t - 2]) * np.sign(rise)
                if np.mean(delta > abs(rise) * 0.5) < 0.85:
                    continue
            a = t - 1
            off = (self.mean[a : a + longest + 1] - before) * np.sign(rise)
            back = np.flatnonzero(off < max(1.5, 0.08 * off.max()))
            if not len(back) or off[: back[0]].min() < 0:
                continue
            b = a + int(back[0])
            peak = a + int(off[: back[0]].argmax())
            blank = self.spread[peak] < 12 and not 15 < self.mean[peak] < 225
            if (blank or self.unlike(np.full(b - a, a - 1), np.arange(a, b)).min() < 0.5) and self.same(a - 1, b):
                found.append((a, b, 0.95, {"colour": "white" if rise > 0 else "black", "frame": a}))
                t = b + 1
        return found

    def fades(self, taken: list[tuple]) -> list[tuple]:
        """The picture sinks into one flat colour, or rises out of it."""
        # Contrast over most of the picture: a title can stay bright throughout.
        spread = self.in_parts(lambda x: np.ptp(np.percentile(x, (10, 90), axis=(1, 2)), axis=0), self.scan.luma)
        near, found = max(3, round(700 / self.frame_ms)), []
        around = np.lib.stride_tricks.sliding_window_view(np.pad(spread, near), near).max(1)
        before, after = around[: self.n], around[near + 1 : near + 1 + self.n]
        before, after = np.where(before == 0, after, before), np.where(after == 0, before, after)
        for p, q in runs((spread < 0.2 * np.minimum(before, after)) | (spread < 2)):
            if any(a <= p < b for a, b, *_ in taken):
                continue
            flat = np.flatnonzero(spread[p:q] < 1.2 * spread[p:q].min() + 0.5) + p
            for start, way, name in ((int(flat[0]), -1, "fade_out"), (int(flat[-1]), 1, "fade_in")):
                k = start
                for ahead in range(start + way, self.n if way > 0 else -1, way):
                    if spread[ahead] > (1 + 0.02 * abs(ahead - k)) * spread[k] + 0.1:
                        k = ahead
                    elif abs(ahead - k) > 1:
                        break
                middle = (k + start) // 2
                if abs(k - start) > 2 and spread[k] > 6 and self.unlike(np.array([k]), np.array([middle]))[0] < 0.6:
                    found.append((*sorted((k + 1, start) if way < 0 else (start + 1, k)), 0.95, {"type": name}))
        return found

    def rushes(self, taken: list[tuple]) -> list[tuple]:
        """Pushes, whips and zooms: the picture hurries for a few frames and another one is there."""
        free = np.ones(self.n, bool)
        for a, b, *_ in taken:
            free[a : b + 1] = False
        found: list[tuple] = []
        fast = np.flatnonzero(free & (self.leap > 0.04) & (self.alien < 0.5))
        for peak in fast[np.argsort(-self.leap[fast])]:
            if not free[peak]:
                continue
            a, b = self.hurry(int(peak))
            free[a:b] = False
            end = b - 1
            if end - a < 3 or a < 1 or any(a < z and b > y for y, z, *_ in found):
                continue
            odd = a + int(self.alien[a:b].argmax())
            if self.alien[odd] > 0.6 and odd in (a, end):
                continue  # a straight cut into or out of a fast move
            x, y, grow = self.x[a:b], self.y[a:b], self.scan.step[a:b, 2]
            lost, at = self.alien[a:b] > 0.5, np.arange(b - a)
            x, y = (np.interp(at, at[~lost], v[~lost]) for v in (x, y))
            travel = np.array([x.sum(), y.sum()])
            side = int(np.abs(travel).argmax())
            blurred = self.smear(a, end)[side] > 0.45
            if abs(travel[side]) < 0.8 and (self.carried(a - 1, end) or not blurred and self.same(a - 1, end)):
                continue
            way = (("left", "right"), ("up", "down"))[side][int(travel[side] > 0)]
            one_way = abs(travel[side]) > 0.8 * np.abs((x, y)[side]).sum()
            if side and self.recoloured(a - 1, end) < 6 and np.abs(grow).sum() < 0.25:
                continue  # a page scrolled up or down by a screen
            if (np.abs(grow) > 0.015).sum() > 3 and np.abs(grow).sum() > 0.25:
                if any(self.same(a - 1, k) and self.same(k, end) for k in range(a + 1, end, 2)):
                    continue  # one scene all the way: the camera went closer
                data = {"type": "zoom"}
            elif abs(travel[side]) > 0.3 and one_way and blurred:
                data = {"type": "whip", "direction": way}
            elif 0.6 < abs(travel[side]) < 1.25 and one_way and self.alien[a:b].max() < 0.6:
                data = {"type": "push", "direction": way}
            else:
                continue
            found.append((a, end, 0.9, data))
        for a, b in runs(free & (self.alien > 0.4)):  # too blurred to see which way it goes
            if b - a < 3 or a < 1:
                continue
            a, b = self.hurry((a + b) // 2)
            if b - a > 3 and max(self.smear(a, b - 1)) > 0.5 and not self.same(a - 1, b - 1):
                found.append((a, b - 1, 0.6, {"type": "whip"}))
        return found

    def smear(self, a: int, b: int) -> tuple[float, float]:
        """How much detail motion blur takes away across and down between frames a and b, against the frames beside them."""
        frames = self.scan.luma[a - 1 : b + 1].astype(np.float32)
        # Edges of fixed captions remain razor sharp in the middle of a whip.
        def detail(axis: int) -> np.ndarray:
            edges = np.abs(np.diff(frames, axis=axis))
            return np.minimum(edges, 8).mean((1, 2)) + 0.1

        lean = np.log(detail(1) / detail(2))
        usual = (lean[0] + lean[-1]) / 2
        return float(lean.max() - usual), float(usual - lean.min())

    def hurry(self, peak: int) -> tuple[int, int]:
        """The stretch around a fast moment in which the picture changes or travels more than just before or after it."""
        second = max(6, round(1000 / self.frame_ms))
        a = b = peak
        for signal, least in ((self.scan.diff, 0.4), (self.leap, 0.004)):
            left, right = signal[max(1, peak - second) : peak][::-1], signal[peak + 1 : peak + second]
            a, b = min(a, peak - reach(left, least)), max(b, peak + reach(right, least))
        return a, b + 1

    def cuts(self, taken: list[tuple]) -> dict[int, tuple[float, dict]]:
        free = np.ones(self.n, bool)
        for a, b, *_ in taken:
            free[a : b + 1] = False
        packed = np.zeros(self.n, bool)
        for a, b in runs(self.jump > 0.5):
            packed[a:b] = b - a > 2
        found = {}
        for t in np.flatnonzero(free & (self.jump > 0.1)):
            t = int(t)
            around = [k for k in range(max(1, t - 5), min(self.n, t + 6)) if k != t]
            moving = [k for k in around if not self.scan.repeat[k]]
            beside = [k for k in (t - 1, t + 1) if 0 < k < self.n]
            rushing = len(moving) > 4 and np.median(self.jump[moving]) > 0.25 or packed[t]
            if rushing and self.recoloured(t - 1, t) < 6:
                continue  # a page rushing past or heavy shake: nothing here is a new shot
            usual = np.median(self.alien[max(1, t - 8) : t + 9])
            if self.jump[t] > 0.5 and self.alien[t] > 0.4 + usual and self.area[t] > 0.25:
                if all(self.jump[k] > 0.5 or self.area[k] < 0.75 * self.area[t] for k in beside):
                    found[t] = (0.98 if self.alien[t] > 0.7 else 0.8), {}
            elif self.alien[t] < 0.4 and self.leap[t] > max(0.025, 4 * np.max(self.leap[[k for k in around if abs(k - t) < 4]])):
                if self.jump[t] > 2 * np.max(self.jump[beside]) and self.scan.diff[t] > 1.7 * np.max(self.scan.diff[beside]):
                    size = float(np.exp(self.scan.step[t, 2]))
                    found[t] = 0.9, {"jump_cut": True} | ({"punch_in": round(size, 2)} if abs(size - 1) > 0.02 else {})
        found = self.settled(found)
        for t in np.flatnonzero(free & (self.scan.diff > 0.7)):
            if not any(k in found for k in range(t - 2, t + 3)) and self.jumped(int(t)):
                found[int(t)] = 0.6, {"jump_cut": True}
        return found

    def jumped(self, t: int) -> bool:
        """Camera and light stay, but the person is suddenly posed another way: frames were taken out."""
        diff = self.scan.diff
        if not 5 <= t < self.n - 5 or diff[t] < 2 * np.median(diff[[t - 2, t - 1, t + 1, t + 2]]):
            return False
        blocks = tiles(self.scan.luma[t - 5 : t + 6])
        blocks = blocks - blocks.mean(2, keepdims=True)
        change = np.abs(np.diff(blocks, axis=0)).mean(2)
        now, beside, usual = change[4], change[[2, 3, 5, 6]].max(0), np.median(np.delete(change, 4, 0), axis=0)
        leapt = (now >= 1) & (now >= 3 * beside) & (usual >= 0.1)  # drawings and pages are quite still before they change, film never is
        rows = leapt.reshape(self.scan.luma.shape[1] // BLOCK, -1).any(1)
        if leapt.mean() < 0.14 or rows.mean() < 0.4:
            return False  # no wider than a caption
        one, two = blocks[4][leapt], blocks[5][leapt]
        alike = np.median((one * two).sum(1) / np.sqrt((one**2).sum(1) * (two**2).sum(1) + 1e-6))
        mix = np.abs(np.sort(self.scan.luma[t - 1].ravel()).astype(float) - np.sort(self.scan.luma[t].ravel())).mean()
        # A dropped frame or a sharper key frame changes as much, but moves nothing far.
        return 0.8 < alike < 0.985 and mix < 0.5 * diff[t] and np.percentile(self.scan.flow(t), 90) > 0.013

    def settled(self, found: dict[int, tuple[float, dict]]) -> dict[int, tuple[float, dict]]:
        """Several cuts with no picture at rest between them are one upheaval: a cut only if another scene comes out of it."""
        churn, change = np.zeros(self.n, bool), self.scan.diff
        churn[list(found)] = True
        for t in list(found):
            if t + 2 in found:  # calmer in between: a picture shown for two frames
                churn[t + 1] = self.jump[t + 1] > 0.3 and change[t + 1] > 0.4 * min(change[t], change[t + 2])
                if not churn[t + 1]:
                    found.pop(t + 1, None)
        for a, b in runs(churn):
            if b - a < 3:
                continue
            best = max((t for t in range(a, b) if t in found), key=lambda t: self.alien[t])
            keep = not self.same(max(0, a - 2), min(self.n - 1, b + 1))
            for t in range(a, b):
                if t in found and not (keep and t == best):
                    del found[t]
            if keep:
                found[best] = 0.5, {}
        return found

    def blends(self, taken: list[tuple]) -> list[tuple]:
        """Dissolves, wipes and fades: slow changes that end in another picture, explained by mixing or uncovering."""
        found: list[tuple] = []
        edges = [0] + [x for a, b, *_ in taken for x in (a, b)] + [self.n]
        for low, high in zip(edges[::2], edges[1::2]):
            for ms in LAGS:
                lag = max(3, round(ms / self.frame_ms))
                starts = np.arange(low, high - lag, max(1, lag // 6))
                starts = starts[self.changed(starts, starts + lag) > 0.4]
                apart = self.unlike(starts, starts + lag)
                tried = np.zeros(high - low + 2 * lag, bool)
                for k in np.argsort(-apart, kind="stable"):
                    a = int(starts[k])
                    if apart[k] < 0.5:
                        break
                    if tried[a - low + lag // 2] or any(a < z and a + lag > y for y, z, *_ in found):
                        continue
                    tried[a - low : a - low + lag] = True
                    if self.carried(a, a + lag) or np.abs(self.scan.step[a + 1 : a + lag + 1, 2]).sum() > 0.15:
                        continue
                    got = self.mixed(a, a + lag, low, high - 1)
                    if got and not any(got[0] < z and got[1] > y for y, z, *_ in found):
                        found.append(got)
        return found

    def moving_mix(self, a: int, b: int, low: int, high: int) -> tuple | None:
        """Follow the two layers independently, then measure the share of each in every frame."""
        if b - a < 5 or (b - a) * self.frame_ms > 2500:
            return None
        if np.max(self.leap[a + 1 : b + 1]) > 0.05 or self.scan.diff[a + 1 : b + 1].min() < 0.2:
            return None
        near = min(6, (b - a) // 3)
        left, right = max(low, a - near), min(high, b + near)
        frames = self.scan.luma[left : right + 1].astype(np.float32)
        _, h, w = frames.shape
        u, v = w // 6, h // 6
        # Clip the influence of letters and specular highlights on the registration.
        lo, hi = np.percentile(frames[[0, -1]], (4, 94))
        if hi - lo < 12:
            return None
        np.clip(frames, lo, hi, out=frames)
        one, two = frames[0], frames[-1]
        if cv2.matchTemplate(one, two[v:-v, u:-u], cv2.TM_CCOEFF_NORMED).max() > 0.65:
            return None

        def align(image, target):
            match = cv2.matchTemplate(image, target, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(match)
            def offset(row, i):
                if i == 0 or i == len(row) - 1:
                    return 0
                l, m, r = row[i - 1 : i + 2]
                return 0.5 * (r - l) / max(2 * m - l - r, 1e-6)

            centre = (x + offset(match[y], x) + (w - 2 * u - 1) / 2,
                      y + offset(match[:, x], y) + (h - 2 * v - 1) / 2)
            return cv2.getRectSubPix(image, (w - 2 * u, h - 2 * v), centre), score

        mask = np.ptp(frames[:, v:-v, u:-u], axis=0) > 5
        shares, errors, scores = [], [], []
        for frame in frames:
            centre = frame[v:-v, u:-u]
            first, older = align(one, centre)
            last, newer = align(two, centre)
            gap = last - first
            share = np.sum((centre - first) * gap * mask) / max(np.sum(gap**2 * mask), 1)
            shares.append(share)
            scores.append(min(older, newer))
            errors.append(np.abs(centre - first - share * gap).mean() / max(np.abs(gap).mean(), 1))
        i, j, off = ramp(np.array(shares))
        if j - i < 4 or off > 0.06 or np.median(errors[i + 1 : j]) > 0.22 or max(scores) < 0.45:
            return None
        # The faint layer is hardest to register at the ends. Extrapolate
        # from the part where both templates have substantial support.
        middle = np.flatnonzero((np.array(shares) > 0.2) & (np.array(shares) < 0.8))
        if len(middle) >= 5:
            slope, intercept = np.polyfit(middle, np.array(shares)[middle], 1)
            if slope > 0:
                i = int(np.clip(round(-intercept / slope), 0, len(frames) - 1))
                j = int(np.clip(round((1 - intercept) / slope), i, len(frames) - 1))
        return left + i + 1, left + j, 0.9, {"type": "dissolve"}

    def mixed(self, a: int, b: int, low: int, high: int) -> tuple | None:
        """The whole change that frames a to b are part of, if the frames inside are mixtures of its two ends."""
        small = self.scan.luma[:, ::2, ::2]
        tries = []
        for _ in range(8):  # until the change sits in the middle of the frames compared
            room, before = (b - a) // 2 + 2, (a, b)
            start, stop = max(low, a - room), min(high, b + room)
            frames = small[start : stop + 1].astype(np.float32).reshape(stop - start + 1, -1)
            gap = frames[-1] - frames[0]
            i, j, off = ramp((frames - frames[0]) @ gap / max(float(gap @ gap), 1))
            a, b = start + i, start + j
            loose = [np.abs(frames[x] - frames[y]).mean() for x, y in ((max(0, i - 3), i), (j, min(len(frames) - 1, j + 3)))]
            tries.append((off + sum(loose) / max(np.abs(frames[j] - frames[i]).mean(), 1), off, a, b))
            if (a, b) == before:
                break
        _, off, a, b = min(tries)
        if b - a >= 5 and self.scan.diff[a + 1 : b + 1].min() > 0.2 and (moving := self.moving_mix(a, b, low, high)):
            return moving
        if off > 0.12 or b - a < 3:
            return None
        a, b = self.widen(a, b, low, high)
        frames = small[a : b + 1].astype(np.float32).reshape(b - a + 1, -1)
        one, two, inside = frames[0], frames[-1], frames[1:-1]
        gap, size = two - one, np.abs(two - one).mean()
        ends = np.array([a]), np.array([b])
        if size < 6 or (b - a) * self.frame_ms > 4000 or self.changed(*ends)[0] < 0.5 or self.unlike(*ends)[0] < 0.4:
            return None
        share = ((inside - one) @ gap / max(float(gap @ gap), 1))[:, None]
        blend = np.median(np.abs(inside - one - share * gap).mean(1)) / size
        cover = np.median(np.minimum(np.abs(inside - one), np.abs(inside - two)).mean(1)) / size
        if min(blend, cover) > 0.25:
            return None
        conf = float(np.clip(1 - min(blend, cover), 0.5, 0.95))
        if self.same(a, b):
            return None
        if blend < cover or (b - a) * self.frame_ms < 120:
            return a + 1, b, conf, {"type": "dissolve"}
        zoomed = np.abs(self.scan.step[a + 1 : b + 1, 2]).sum() > 0.15
        if zoomed or self.jump[a + 1 : b + 1].max() > 0.35 or self.changed(*ends)[0] < 0.65:
            return None  # the edge of a wipe crosses the whole picture and leaves most of it alone at any one moment
        way = self.sweep(inside, one, two)
        return (a + 1, b, conf, {"type": "wipe", "direction": way}) if way else None

    def widen(self, a: int, b: int, low: int, high: int) -> tuple[int, int]:
        """A slow start or end is too faint for the straight climb: follow it while more changes than in the still picture beyond."""
        change, room, second = self.scan.diff, (b - a) // 2, max(6, round(700 / self.frame_ms))
        before, after = change[max(1, a - room - second) : a - room], change[b + room + 1 : b + room + second]
        for _ in range(room):
            if len(before) and a > low and change[a] > 1.5 * np.median(before) + 0.3:
                a -= 1
            if len(after) and b < high and change[b + 1] > 1.5 * np.median(after) + 0.3:
                b += 1
        return a, b

    def sweep(self, inside: np.ndarray, one: np.ndarray, two: np.ndarray) -> str | None:
        """Which way the edge of a wipe travels, from when each pixel turns. None if they turn in no such order, as in a zooming page."""
        rows, cols = self.scan.luma[0, ::2, ::2].shape
        gap = np.abs(two - one)
        told = gap > gap.mean() / 2
        turned = (np.abs(inside - two) < np.abs(inside - one)).mean(0)[told]
        down, across = np.divmod(np.arange(rows * cols), cols)
        place = np.stack([across / cols, down / rows, np.ones(rows * cols)], 1)[told]
        plane = np.linalg.lstsq(place, turned, rcond=None)[0]
        if (turned - place @ plane).var() > 0.75 * turned.var():
            return None
        x, y = plane[:2]
        return ("right" if x < 0 else "left") if abs(x) > abs(y) else ("down" if y < 0 else "up")

    def shots(self, edges: list[int], joins: list[tuple], kept: set[int]) -> list[Event]:
        out, setups, setup = [], [], None
        for n, (a, b) in enumerate(zip([0, *edges], [*edges, self.n]), 1):
            clear = np.ones(b - a, bool)
            for y, z, *_ in joins:
                clear[max(0, y - a) : max(0, z - a)] = False
            inside = a + np.flatnonzero(clear) if clear.any() else np.arange(a, b)
            still = inside[np.argsort(self.scan.diff[inside], kind="stable")[: max(1, len(inside) // 4)]]
            face = int(still[np.abs(still - inside.mean()).argmin()])
            like = [k for k, other in enumerate(setups, 1) if self.recoloured(other, face) < 8]
            setup = setup if a in kept else next((k for k in like if self.same(setups[k - 1], face)), None)
            if setup is None:
                setups.append(face)
                setup = len(setups)
            data = {"n": n, "setup": setup, "brightness": round(float(self.mean[inside].mean() / 2.55)), "colours": self.colours(face), "movement": self.movement(inside)}
            if b - a <= INSERT and edges:
                data["insert"] = True
            out.append(self.event("shot", a, b, 1.0, **data))
        return out

    def movement(self, inside: np.ndarray) -> str:
        change = self.scan.diff[inside[1:]] * 33.3 / self.frame_ms
        level = np.percentile(change, 75) if len(change) else 0
        return "still" if level < 0.4 else "some" if level < 4 else "much"

    def colours(self, i: int) -> list[str]:
        """The few colours that fill the picture, largest first."""
        small = cv2.resize(self.scan.luma[i], self.scan.chroma.shape[2:0:-1], interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(np.dstack([small, self.scan.chroma[i]]), cv2.COLOR_YUV2RGB)
        bins = (rgb // 48).reshape(-1, 3)
        top = [key for key, count in Counter(map(tuple, bins.tolist())).most_common(4) if count > 0.06 * len(bins)]
        return ["#%02x%02x%02x" % tuple(int(v) for v in rgb.reshape(-1, 3)[(bins == key).all(1)].mean(0)) for key in top]


def reach(signal: np.ndarray, least: float) -> int:
    """How many values from the start stay above what is usual further on, single dips aside."""
    if not len(signal):
        return 0
    high = np.append(signal > 1.3 * np.percentile(signal, 60) + least, [False, False])
    return int(np.argmax(~high[:-1] & ~high[1:]))


def cropped(wide: np.ndarray, tight: np.ndarray) -> float:
    """Best correlation of `tight`, shrunk by 1 to 2.2 times, anywhere inside `wide`."""
    best = -1.0
    for shrink in 1.12 ** np.arange(8):
        w, h = round(tight.shape[1] / shrink), round(tight.shape[0] / shrink)
        if min(w, h) < 16:
            break
        part = cv2.resize(tight, (w, h), interpolation=cv2.INTER_AREA)
        if shrink == 1:
            part = part[h // 8 : -(h // 8), w // 8 : -(w // 8)]
        best = max(best, float(cv2.matchTemplate(wide, part, cv2.TM_CCOEFF_NORMED).max()))
    return best


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of every stretch of True."""
    edge = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return list(zip(edge[::2].tolist(), edge[1::2].tolist()))


def ramp(share: np.ndarray) -> tuple[int, int, float]:
    """Last place still at 0, first place at 1, and how far the values stray from a straight climb between the two."""
    n = len(share)
    step = max(1, n // 40)
    best = 0, n - 1, np.inf
    starts, stops = np.arange(0, n - 2, step), np.arange(2, n, step)
    for finer in range(1 if step == 1 else 2):
        i, j = (x.ravel() for x in np.meshgrid(starts, stops, indexing="ij"))
        i, j = i[j - i > 1], j[j - i > 1]
        at = np.arange(0, n, 1 if finer else step)
        off = np.sqrt(((np.clip((at - i[:, None]) / (j - i)[:, None], 0, 1) - share[at]) ** 2).mean(1))
        k = int(off.argmin())
        best = int(i[k]), int(j[k]), float(off[k])
        starts, stops = (np.arange(max(0, x - step), min(n, x + step + 1)) for x in best[:2])
    return best
