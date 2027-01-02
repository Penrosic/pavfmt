"""Where one shot ends and the next begins: cuts, transitions and flashes, exact to the frame, and what each shot looks like."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable

import cv2
import numpy as np
from av.codec.codec import UnknownCodecError

from . import news
from .brief import colour
from .core import Event, Job
from .joins import EXPLAINED, FAST, agreed, hurried, looked_into
from .joins import joins as turned
from .scan import BLOCK, Scan, block_likeness, chain, likeness, lit, tiles, warp

LAGS = (1600, 1000, 530, 270, 130)  # ms between frames compared for slow changes. Longest first, to see each change whole
INSERT = 5  # frames
RESTS = 500  # ms: a frame that stands this long, and much longer than the others, is a picture of its own, as a slide in a talk
SLIDES = 2000  # ms: nobody shows a moving view one picture at a time this slowly
STILL = 0.5  # levels from frame to frame: a screen or a drawn page that stands
GUESSED = ("wipe", "push")  # told with doubt: of 9 that were sure in 40 films nobody had tuned on, none was true. Letters or a flame went over one picture, or the camera turned. True ones lose their certainty by it until a second witness parts them
PAGE = 0.25  # share of the picture that must be plain for it to be a page with things on it
NEW = 0.15  # how much more of the picture is new at a cut than in the steps beside it, or it is unsure. 8 of 14 false ones on film lie under it, and 6 of 349 true ones
NEW_HURRIED = 0.4  # the same beside a fast turn: 0.53 and more at 9 true cuts of 3 clips, 0.27 where things rushed out of the picture
CHUNK = 500  # frames worked on at once, so memory does not grow with the video


def run(job: Job) -> None:
    film = Film(job.scan)
    flashes = film.flashes()
    joins = film.fades(flashes)
    joins += film.rushes(flashes + joins)
    joins = looked_into(film, joins + hurried(film, flashes + joins))
    cuts = film.cuts(flashes + joins)
    cuts = witnessed(job.scan, cuts, {t for t in cuts if t not in film.within and any(a - 2 <= t <= b + 1 for a, b in film.turns)})
    joins += film.emptied(flashes + joins, cuts)
    taken = sorted(flashes + joins + film.arrivals + [(t, t) for t in cuts], key=lambda j: j[:2])
    joins += agreed(film.blends(taken), turned(film, taken))
    joins = sorted((j for j in joins if "fade" in j[3]["type"] or not film.only_moved(max(0, j[0] - 1), min(j[1], film.n - 1))), key=lambda j: j[0])
    joins = [(a, b, min(conf, 0.55) if data["type"] in GUESSED else conf, data) for a, b, conf, data in joins]
    film.dress(cuts, joins + flashes)
    for t, (_, data) in cuts.items():
        alone = film.lone(t, {k for k, (_, other) in cuts.items() if k != t and other.get("new", NEW) >= NEW})
        data |= {"alone": alone} if alone is not None else {}
    found = [film.event("flash", a, b, conf, **data) for a, b, conf, data in flashes]
    found += [film.event("transition", a, b, conf, **data) for a, b, conf, data in joins]
    found += [film.event("cut", t, t, conf, frame=int(t), **data) for t, (conf, data) in sorted(cuts.items())]
    doubts = np.unique(film.doubts + film.replaced([*cuts, *(t for a, b, *_ in joins + flashes for t in (a, b))])).astype(int)
    found += [film.event("gap", int(near[0]) - 2, int(near[-1]) + 2, 1.0, what="may be a cut") for near in np.split(doubts, np.flatnonzero(np.diff(doubts) > 4) + 1) if len(near)]
    begins = {a for a, _, _, data in joins if data["type"] != "fade_out" and not (data["type"] == "fade_in" and a <= INSERT)}  # the first shot may rise out of black
    for a, b, _, data in joins:
        after = min((t for t in {*cuts, *begins, film.n} if t > a), default=film.n)
        if data["type"] == "fade_out" and film.spread[b:after].max(initial=0) > 5:
            begins.add(b)  # what comes up out of the black by itself, as a title does
    edges = sorted(set(cuts) | begins - {0})
    job.events += found + film.shots(edges, joins, {t for t, (_, data) in cuts.items() if "jump_cut" in data})
    told = {e.kind for e in found}
    job.absent += ["flashes"] if "flash" not in told else []
    for kind, words in (("cut", "straight cuts: none found, but a jump in the same framing can be missed"), ("transition", "dissolves, wipes, whips and fades between shots: none found, but one in four such videos has some")):
        if kind not in told:
            job.events.append(Event("picture", "gap", 0, job.media.duration_ms, by="shots", data={"what": words}))


def witnessed(scan: Scan, cuts: dict[int, tuple[float, dict]], hurried: Collection[int] = ()) -> dict[int, tuple[float, dict]]:
    """A cut is sure only if the picture is new there seen from both sides. Light, smoke or a hand that passes is new from one side only, a small jump hardly at all. Beside a fast turn of the camera more of it must be new."""
    if scan.small is None:
        return cuts
    try:
        share = news.at(scan, list(cuts))
    except UnknownCodecError:  # this copy of FFmpeg cannot code: nobody else can say it
        return cuts
    return {t: (conf if new >= (NEW_HURRIED if t in hurried else NEW) else min(conf, 0.55), data | {"new": round(float(new), 2)}) for (t, (conf, data)), new in zip(cuts.items(), share)}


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
        self.glow = self.in_parts(lambda part: part.mean((1, 2)), scan.chroma)
        self.middles = np.stack(np.divmod(np.arange(rows * cols), cols)) * BLOCK + BLOCK // 2
        near = np.arange(1, self.n)
        self.jump = np.concatenate([[0], self.unlike(near - 1, near)])
        self.area = np.concatenate([[0], self.changed(near - 1, near)])
        self.alien = np.minimum(self.jump, 1 - scan.trust)  # what no camera move explains
        self.part, self.swap = self.living()
        shown = 1 - self.bars.reshape(self.n, 2, 2).sum(2) / scan.luma.shape[1:]
        self.x, self.y = scan.step[:, 0] / (self.w * shown[:, 1]), scan.step[:, 1] / (self.h * shown[:, 0])
        stands = np.diff(scan.ms, append=scan.ms[-1:] + self.frame_ms)
        usual = np.median(stands)
        self.rests = stands >= (RESTS if usual >= SLIDES or usual >= RESTS and self.strangers() else max(RESTS, 3 * usual))
        self.slide = self.rests & np.append(False, self.rests[:-1])  # it follows another that stands: what comes before and after has no say in it
        self.doubts: list[int] = []  # frames that may begin a new shot
        beside = np.pad(scan.diff, 1)
        self.alone = np.flatnonzero(np.maximum(beside[:-2], beside[2:]) < 0.5 * scan.diff)  # frames that change much more than the two beside them
        self.within: list[int] = []  # cuts in the middle of a fast move
        self.turns: list[tuple[int, int]] = []  # the camera turns so fast that all is blurred: no shot begins there
        self.arrivals: list[tuple] = []  # what fades in or out on an empty page, which is no join between pictures
        self.leap = np.maximum.reduce([np.abs(self.x), np.abs(self.y), np.abs(scan.step[:, 2])])

    def strangers(self) -> bool:
        """The pictures have nothing in common with the one before, as a row of photos. A view that goes by keeps what is far away."""
        some = np.unique(np.linspace(1, self.n - 1, 40).astype(int)) if self.n > 1 else []
        return len(some) > 0 and float(np.median([kept(self.scan.luma[k - 1], self.scan.luma[k]) for k in some])) < 0.1

    @staticmethod
    def in_parts(work, rows: np.ndarray) -> np.ndarray:
        return np.concatenate([work(rows[i : i + CHUNK]) for i in range(0, len(rows), CHUNK)])

    def living(self) -> tuple[np.ndarray, np.ndarray]:
        """Which blocks of each frame change at all within half a second, and how unlike the frame before it is there.

        A frame around the picture, a logo or a page beside it stays all the time and has no say in whether the picture is another one.
        """
        near = max(3, round(500 / self.frame_ms))
        changes = np.cumsum(np.abs(np.diff(self.tone, axis=0, prepend=self.tone[:1])) > 2, 0)
        part = np.zeros(self.tone.shape, bool)
        t = np.arange(1, self.n)
        part[1:] = (changes[np.minimum(t + near, self.n - 1)] > changes[np.maximum(t - near - 1, 0)]) & self.live(t - 1, t)
        unlike = [self.unlike_in(t[i : i + CHUNK] - 1, t[i : i + CHUNK], part[t[i : i + CHUNK]]) for i in range(0, len(t), CHUNK)]
        return part, np.concatenate([[0], *unlike])

    def unlike_in(self, one: np.ndarray, two: np.ndarray, part: np.ndarray) -> np.ndarray:
        """As `unlike`, in some of the blocks of each pair only. 0 where too few of them have anything to compare."""
        alike, step = block_likeness(self.scan.luma[one], self.scan.luma[two]), np.abs(self.tone[one] - self.tone[two])
        alike = np.where(part, np.where(np.isnan(alike) & (step > 6), 0, alike), np.nan)
        out, known = np.zeros(len(one)), (~np.isnan(alike)).sum(1) > 5
        out[known] = 1 - np.clip(np.nanmedian(alike[known], 1), 0, 1)
        return out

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

    def again(self, a: int, b: int) -> bool:
        """Would somebody say this is the picture from before? Not if only the scene is the same, or on a page with other words."""
        if self.unlike(np.array([a]), np.array([b]))[0] > 0.95:
            return False
        if self.page(a, b) < 0.6:
            return True
        one, two = (self.scan.luma if self.scan.small is None else self.scan.small)[[a, b]].astype(np.int16)
        ink = np.maximum(np.abs(one - np.median(one)), np.abs(two - np.median(two))) > 40
        return bool((np.abs(one - two)[ink] > 40).mean() < 0.15) if ink.any() else True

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

    def page(self, a: int, b: int) -> float:
        """Share of the picture that is one plain page in both frames."""
        one, two = tiles(self.scan.luma[[a, b]])
        return float(((one.std(1) < 2) & (two.std(1) < 2) & (np.abs(one.mean(1) - two.mean(1)) < 1.5)).mean())

    def lone(self, t: int, cuts: Collection[int]) -> bool | None:
        """The step to frame t stands alone: larger by far than any beside it that is no cut itself, over much of the picture, and the old picture does not come back, nor was the new one there before. Hardly anything but a cut does that. None at the ends of the video, where too little is beside it."""
        diff, near = self.scan.diff, 12
        beside = [diff[k] for k in range(max(1, t - near), min(self.n, t + near + 1)) if k != t and k not in cuts]
        if min(t, self.n - t) <= near // 2 or not beside:
            return None
        if diff[t] < max(10, 1.7 * max(beside)):
            return False
        first = max(0, t - near - 1)
        luma = self.scan.luma[first : t + near + 1].astype(np.int16)
        before, after = luma[t - 1 - first], luma[t - first]
        step = np.abs(after - before)
        if (tiles(step[None])[0].mean(1) > 8).mean() < 0.4:
            return False
        others = [np.abs(luma[: t - 1 - first] - after), np.abs(luma[t + 1 - first :] - before)]
        return bool(min(far.mean((1, 2)).min(initial=255) for far in others) > 0.5 * step.mean())

    def goes_on(self, a: int, b: int) -> bool:
        """Drawn things leap about on one plain page, or the page turns from light to dark: no other shot begins."""
        one, two = self.scan.luma[a], self.scan.luma[b]
        if self.page(a, b) < PAGE:
            return bool(likeness(255 - one[None], two[None])[0] > 0.45)
        there = max(found_again(one, two), found_again(two, one))
        return there > 0.6 and there > 0.2 + found_again(one, two[::-1])  # upside down shows how much is found by luck

    def moved_inside(self, a: int, b: int) -> float:
        """From frame a to b what a window shows is only moved, or drawn larger or smaller: points all over it agree on one shift and one size, and bars, menus or panels around it stay. Only on screens and drawn pages, which stand quite still before such a step: film never does. How much larger it is then, 1 if it is only moved, or 0 if nothing of this is so."""
        luma = self.scan.luma
        stays = (np.abs(luma[b].astype(np.int16) - luma[a]) <= 2).mean()
        rest = max((stop - start for start, stop in runs(self.scan.diff[max(1, a - 11) : a + 1] <= STILL)), default=0)
        if not 0.25 < stays < 0.87 or rest < 4:
            return 0
        pictures = self.scan.window(self.scan.ms[a], self.scan.ms[b] + 1)[2]
        share, size = carried_over(pictures[0], pictures[b - a])
        return size if share > 0.5 else 0

    def replaced(self, told: list[int]) -> list[int]:
        """Where one still page gives way to another that is built like it, as the next slide in a window: to the thumbs little changes, and no cut is told."""
        diff, near, found = self.scan.diff, round(250 / self.frame_ms), []
        for t in np.flatnonzero(diff > 4).tolist():
            if t < 5 or (diff[t - 4 : t] > STILL).any() or (diff[t + 1 : t + 13] > STILL).any() or any(abs(t - k) < near for k in told):
                continue
            if other_detail(*self.scan.window(self.scan.ms[t - 1], self.scan.ms[t] + 1)[2][:2]) > 0.2 and not self.moved_inside(t - 1, t):
                found.append(t)
        return found

    def only_moved(self, a: int, b: int) -> bool:
        """Whether a cut or join from frame a to b is none because a window shows the same, moved. If it is larger or smaller too, an edit that goes closer looks just so: that stays as a doubt."""
        size = self.moved_inside(a, b)
        if size and abs(size - 1) > 0.05:
            self.doubts.append(b)
        return size > 0

    def leaps(self, found: dict[int, tuple[float, dict]]) -> set[int]:
        """Cuts that are none: things that leap on a page, and the steps of stop motion or a time lapse, taken from one spot and shown quickly.

        What may be either, as pictures swapped on a page or a table full of things, keeps its place in `found` as a doubt.
        """
        times = sorted(t for t in found if "jump_cut" not in found[t][1])
        out = {t for t in found if not self.slide[t] and ("punch_in" not in found[t][1] and self.goes_on(t - 1, t) or self.only_moved(t - 1, t))}
        quick = {t: times[a : b + 1] for a, b in runs(np.diff(times) * self.frame_ms < 350) for t in times[a : b + 1]}
        seen: set[int] = set()
        for t in times:
            if t in seen:
                continue
            steps = self.series(quick.get(t, [t]))
            group = [k for k in times if steps[0] <= k <= steps[-1]]
            seen |= set(group)
            if len(steps) < 4 and len(group) < 3:
                continue
            stands, stays = self.one_scene(steps), [kept(self.scan.luma[k - 1], self.scan.luma[k]) for k in group]
            if np.median(stands) > 0.35:  # a scene that changes among them is a cut all the same
                out |= set(steps[stands > 0.15].tolist())
            elif len(group) > 2 and np.median(stays) > 0.2 and self.in_place(steps) > 0.36 and not self.framed(steps):
                out |= {k for n, (k, much) in enumerate(zip(group, stays)) if much > 0.1 or 0 < n < len(group) - 1} | set(steps[1:-1].tolist())
            elif len(group) > 2:
                steps = np.union1d(steps, group)
                whole = dict(zip(steps.tolist(), self.exchange(steps)))
                found |= {k: (min(found[k][0], 0.55), found[k][1]) for k in group if whole[k] < 0.8}
        return out

    def one_scene(self, steps: np.ndarray, near: int = 6) -> np.ndarray:
        """For each step: how much of the scene that stands behind the last pictures, which is their middle value, still stands in the next one, and the other way round. Things that wander hide each part of it only now and then."""
        luma = self.scan.luma
        pictures = np.concatenate([luma[steps[:1] - 1], luma[steps]])
        frame = (np.abs(tiles(luma[steps]) - tiles(luma[steps - 1])).mean(2) < 1.2).mean(0) > 0.97  # stands dead still and proves nothing
        stands = np.zeros(len(steps))
        for n in range(1, len(pictures)):
            shares = []
            for picture, beside in ((pictures[n], pictures[max(0, n - near) : n]), (pictures[n - 1], pictures[n : n + near])):
                if len(beside) < 3:
                    continue
                one, two = (rows - rows.mean(1, keepdims=True) for rows in tiles(np.stack([picture, np.median(beside, 0)])))
                rough, same = np.maximum((one**2).mean(1), (two**2).mean(1)), (2 * (one * two).mean(1) + 1) / ((one**2).mean(1) + (two**2).mean(1) + 1)
                use = (rough > 16) & ~frame
                shares += [(same[use] > 0.8).mean()] if use.sum() > 4 else []
            stands[n - 1] = np.mean(shares) if shares else 0
        return stands

    def exchange(self, steps: np.ndarray, near: int = 6) -> list[float]:
        """Of all pixels that change at the steps around it, the share that changes at each step: nearly all where one picture follows another."""
        luma = self.scan.luma
        changed = np.stack([np.abs(luma[t].astype(np.int16) - luma[t - 1]) > 6 for t in steps])
        return [float(now[changed[max(0, n - near) : n + near + 1].any(0)].mean()) if now.any() else 0.0 for n, now in enumerate(changed)]

    def series(self, cuts: list[int]) -> np.ndarray:
        """The steps that go on at the pace of these cuts, with a held picture before and after each. Not every step of a stop motion is large enough to be taken for a cut."""
        diff = self.scan.diff
        steps = self.alone[diff[self.alone] > 0.5 * np.median(diff[cuts])]
        rests = np.concatenate([[0], np.flatnonzero(np.diff(steps) * self.frame_ms >= 350) + 1, [len(steps)]])
        first = rests[np.searchsorted(rests, np.searchsorted(steps, cuts[0]), "right") - 1]
        last = rests[np.searchsorted(rests, np.searchsorted(steps, cuts[-1], "right") - 1, "right")]
        return np.union1d(cuts, steps[first:last]).astype(int)

    def framed(self, steps: np.ndarray) -> bool:
        """What changes in these steps is one filled window, and around it whole rows or columns at the edge of the picture stand dead still: pictures in a frame, a page or above a logo."""
        luma = self.scan.luma
        quiet = np.zeros(luma.shape[1:])
        for t in steps:
            quiet += np.abs(luma[t].astype(np.int16) - luma[t - 1]) <= 3
        moves = quiet < 0.97 * len(steps)
        rows, cols = (np.flatnonzero(moves.mean(axis) > 0.3) for axis in (1, 0))
        if not len(steps) or not len(rows) or not len(cols):
            return False
        high, wide = rows[-1] + 1 - rows[0], cols[-1] + 1 - cols[0]
        share = high * wide / moves.size
        return bool(0.35 < share < 0.95 and moves[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].mean() > 0.9 and moves.sum() < 1.1 * high * wide)

    def in_a_frame(self, t: int) -> bool:
        """Whether frame t exchanges a picture in a frame: then it is another picture, and no jump within one scene."""
        near = np.arange(max(1, t - round(500 / self.frame_ms)), min(self.n, t + round(500 / self.frame_ms) + 1))
        return self.framed(np.array([t])) or self.framed(near[self.scan.diff[near] > 3])

    def in_place(self, steps: np.ndarray) -> float:
        """How much of what changes in a series stays just where it is from step to step: much in stop motion, little where pictures are swapped in a frame."""
        alike = block_likeness(self.scan.luma[steps - 1], self.scan.luma[steps])
        stays = np.where(np.isnan(alike), np.abs(self.tone[steps] - self.tone[steps - 1]) < 4, alike > 0.6)
        return float(np.median(stays[:, ~stays.all(0)].mean(1))) if not stays.all() else 1.0

    def carried(self, a: int, b: int) -> bool:
        """The camera's own path from frame a leads to what frame b shows."""
        step = chain(self.scan.step[a + 1 : b + 1]) * (self.scan.luma.shape[2] / self.w, self.scan.luma.shape[2] / self.w, 1, 1)
        return likeness(warp(self.scan.luma[a], step)[None], self.scan.luma[b][None])[0] > 0.5

    def flashes(self) -> list[tuple]:
        found, t, longest = [], 1, max(2, round(400 / self.frame_ms))
        tint = self.glow
        lights = np.column_stack([self.mean, tint])  # a layer of red changes the colour more than the brightness
        leaps, second = np.abs(np.diff(lights, axis=0, prepend=lights[:1])), max(2, round(1000 / self.frame_ms))
        while t < self.n - 1:
            rises = lights[t] - lights[t - 1]
            k = int(np.abs(rises).argmax())
            before, rise = lights[t - 1, k], rises[k]
            t += 1
            if abs(rise) < 20:
                continue
            a = t - 1
            off = (lights[a : a + longest + 1, k] - before) * np.sign(rise)
            back = np.flatnonzero(off < max(4, 0.08 * off.max()))
            if not len(back) or off[: back[0]].min() < 0:
                continue
            b = a + int(back[0])
            peak = a + int(off[: back[0]].argmax())
            if leaps[a, k] < 6 * np.percentile([0, *leaps[max(1, a - second) : a, k], *leaps[b + 1 : b + second, k]], 75):
                continue  # lamps that pass: the light goes up and down all the time
            lit, left = (self.tone[peak] - self.tone[a - 1]) * np.sign(rise), (250 - self.tone[a - 1]) if rise > 0 else self.tone[a - 1]
            whole = k == 0 and (lit > np.minimum(8, 0.4 * left)).mean() > 0.85  # a light over everything, not another picture
            blank = self.spread[peak] < 12 and not 15 < self.mean[peak] < 225
            dimmed, after = self.unlike(np.array([a - 1, a - 1]), np.array([peak, b]))
            if self.spread[peak] > 25 and dimmed > 0.85 and after > 0.5:
                continue  # what is bright is another picture, and the one after it is not quite the old one
            if (blank or whole or self.unlike(np.full(b - a, a - 1), np.arange(a, b)).min() < 0.5) and self.same(a - 1, b):
                strong, was = (np.abs(tint[i] - 128).max() for i in (peak, a - 1))
                plain = "white" if self.mean[peak] > self.mean[a - 1] else "black"
                found.append((a, b, 0.95, {"colour": hue(self.mean[peak], *tint[peak]) if strong > max(30, was + 15) else plain, "frame": a}))
                t = b + 1
        return found

    def fades(self, taken: list[tuple]) -> list[tuple]:
        """The picture sinks into one flat colour, or rises out of it."""
        near, found = max(3, round(700 / self.frame_ms)), []
        around = np.lib.stride_tricks.sliding_window_view(np.pad(self.spread, near), near).max(1)
        before, after = around[: self.n], around[near + 1 : near + 1 + self.n]
        before, after = np.where(before == 0, after, before), np.where(after == 0, before, after)
        for p, q in runs((self.spread < 0.2 * np.minimum(before, after)) | (self.spread < 2)):
            if any(a <= p < b for a, b, *_ in taken):
                continue
            flat = np.flatnonzero(self.spread[p:q] < 1.2 * self.spread[p:q].min() + 0.5) + p
            for start, way, name in ((int(flat[0]), -1, "fade_out"), (int(flat[-1]), 1, "fade_in")):
                k = start
                for ahead in (*range(start + way, self.n if way > 0 else -1, way),):
                    if self.spread[ahead] > (1 + 0.02 * abs(ahead - k)) * self.spread[k] + 0.1:
                        k = ahead
                    elif abs(ahead - k) * self.frame_ms > 200:  # a slow end climbs in steps
                        break
                middle = (k + start) // 2
                if abs(k - start) > 2 and (self.unlike(np.array([k]), np.array([middle]))[0] < 0.6 or self.dims(*sorted((k, start)))):
                    span = sorted((k + 1, start) if way < 0 else (start + 1, k))
                    if self.on_a_page(start, k):
                        self.arrivals.append(tuple(span))
                        continue
                    double = [f for f in found if f[0] < span[1] and f[1] > span[0]]  # a flicker in the black: one fade, up to the first black or from the last
                    if not double or way > 0:
                        found = [f for f in found if f not in double] + [(*span, 0.95, {"type": name} | ({"colour": "white"} if self.mean[start] > 200 else {}))]
        return found

    def dims(self, a: int, b: int) -> bool:
        """The light goes evenly down to black or up from it, whatever moves in the picture meanwhile."""
        light = self.mean[a : b + 1]
        return bool(light.min() < 4 and np.ptp(light) > 30 and np.abs(light - np.linspace(light[0], light[-1], len(light))).max() < 0.1 * np.ptp(light))

    def emptied(self, taken: list[tuple], cuts: Iterable[int]) -> list[tuple]:
        """Everything on a page goes, and something else comes: a new scene, though the page itself stays."""
        near, later, found = max(1, round(700 / self.frame_ms)), max(1, round(1500 / self.frame_ms)), []
        low = np.array([x < 0.5 * min(self.spread[max(0, t - near) : t + 1].max(), self.spread[t : t + later].max()) for t, x in enumerate(self.spread)])
        for p, q in runs(low):
            if q - p < 3 or any(a < q and p < b for a, b, *_ in taken) or found and p < found[-1][1] + near:
                continue
            full, before = self.spread[max(0, p - near) : p + 1], max(0, p - near)
            a = before + int(np.flatnonzero(full > 0.93 * full.max())[-1])
            b = p + int(np.flatnonzero(self.spread[p:q] < 1.2 * self.spread[p:q].min() + 0.2)[0])
            rise = self.spread[q : q + later]
            if not len(rise) or b - a < 2 or (b - a) * self.frame_ms > 1200:
                continue
            c = q + int(np.flatnonzero(rise > 0.9 * rise.max())[0])
            if a * self.frame_ms < 500 or any(a - 3 < t < c + 3 for t in cuts):
                continue
            if self.page(b, b) > 0.6 and not self.goes_on(a, c) and not self.same(a, c):
                found.append((a + 1, b, 0.8, {"type": "fade_out"}))
        return found

    def dress(self, cuts: dict[int, tuple[float, dict]], joins: list[tuple]) -> None:
        """Say of a cut that it goes through a light: a leak, a burn or a white-out that lies over the picture just before it or just after."""
        near, lights = max(4, round(600 / self.frame_ms)), np.column_stack([self.mean, self.glow])
        white = self.in_parts(lambda part: (part > 238).mean((1, 2)), self.scan.luma)
        ends = sorted({0, self.n, *cuts, *(x for a, b, *_ in joins for x in (a, b))})
        for t, (_, data) in cuts.items():
            low, high = ends[ends.index(t) - 1], ends[ends.index(t) + 1]
            span = [t, t]
            for way in (-1, 1):
                plain = lights[max(low, t - 2 * near) : t - near] if way < 0 else lights[t + near : min(high, t + 2 * near)]
                if len(plain) < 4:
                    continue
                usual, restless = np.median(plain, 0), np.abs(np.diff(plain, axis=0)).max(0)
                for k in range(max(low + 2, t - near), t) if way < 0 else range(min(high, t + near) - 1, t, -1):
                    leap = (lights[k] - lights[k - 1]) * -way  # how much light the side by the cut has more
                    c = int(np.abs(leap[1:]).argmax()) + 1 if np.abs(leap[1:]).max() > leap[0] else 0
                    lit = lights[k:t, c] if way < 0 else lights[t:k, c]
                    if abs(leap[c]) < 9 or abs(leap[c]) < 3 * restless[c] or c and leap[0] < 0 or np.median(np.abs(lit - usual[c])) < 6:
                        continue
                    one, two = self.scan.luma[k - 1].astype(np.int16), self.scan.luma[k].astype(np.int16)
                    if self.unlike(np.array([k - 1]), np.array([k]))[0] < 0.4 and ((two - one) * -way > 5).mean() > 0.35:
                        span[way > 0] = k
                        break
            leak = span[1] > span[0]
            if not leak:  # scratches, flames or an overexposed picture: more of it is blown out at the cut than anywhere else near it
                sides = [(white[max(low, t - near) : t], white[max(low, t - 3 * near) : t - near]), (white[t : min(high, t + near)], white[t + near : min(high, t + 3 * near)])]
                burnt = [part - np.percentile(rest, 95) if len(part) and len(rest) > 2 else np.zeros(1) for part, rest in sides]
                if min(v.max() for v in burnt) > 0.05 or max(v.max() for v in burnt) > 0.4:
                    for side, v in enumerate(burnt):
                        over = np.flatnonzero(v > 0.05)
                        if len(over):
                            span[side] = t - len(v) + int(over[0]) if side == 0 else t + int(over[-1]) + 1
            if span[1] > span[0]:
                peak = span[0] + int(np.abs(self.glow[span[0] : span[1]] - 128).max(1).argmax())
                strong = leak and np.abs(self.glow[peak] - 128).max() > 15
                data |= {"light": [round(float(self.scan.ms[k])) for k in span], "colour": hue(self.mean[peak], *self.glow[peak]) if strong else "white"}

    def on_a_page(self, a: int, b: int) -> bool:
        """Most of the picture stays just as it is: a card or a title comes or goes on an empty page, and no picture fades."""
        rows, cols = np.minimum(self.bars[a], self.bars[b]).reshape(2, 2).any(1)
        live = self.live(np.array([a]), np.array([b]))[0] | (rows and cols)  # what is empty on all four sides is no bar but the page
        return bool((np.abs(self.tone[a] - self.tone[b])[live] < 1).mean() > 0.5)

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
            if abs(travel[side]) < 0.8 and (self.carried(a - 1, end) or self.same(a - 1, end)):
                continue
            way = (("left", "right"), ("up", "down"))[side][int(travel[side] > 0)]
            one_way = abs(travel[side]) > 0.8 * np.abs((x, y)[side]).sum()
            if (self.leap[a:b] > FAST).sum() > 2 and self.alien[a:b].max() < EXPLAINED and np.abs(grow).sum() < 0.06 and abs(abs(travel[side]) - 1) > 0.05:
                self.turns.append((a, b))  # a picture that is pushed in comes to fill the frame, a camera stops anywhere
                continue
            if side and self.recoloured(a - 1, end) < 6 and np.abs(grow).sum() < 0.25:
                continue  # a page scrolled up or down by a screen
            if self.page(a - 1, end) > PAGE:
                continue  # things that move on a plain page
            if (np.abs(grow) > 0.015).sum() > 3 and np.abs(grow).sum() > 0.25:
                if any(self.same(a - 1, k) and self.same(k, end) for k in range(a + 1, end, 2)):
                    continue  # one scene all the way: the camera went closer
                data = {"type": "zoom"}
            elif abs(travel[side]) > 0.3 and one_way and self.smear(a, end)[side] > 0.5:
                data = {"type": "whip", "direction": way}
            elif max(np.median(x) for x in (self.leap[max(0, a - 6) : a], self.leap[b : b + 6]) if len(x)) > 0.5 * np.median(self.leap[a:end]):
                continue  # the camera goes as fast before or after: nothing is pushed in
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
        lean = np.log((np.abs(np.diff(frames, axis=1)).mean((1, 2)) + 0.1) / (np.abs(np.diff(frames, axis=2)).mean((1, 2)) + 0.1))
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

    def swapped(self, t: int) -> float:
        """How surely everything that changes at all here is another picture from frame t on, all at once and to stay, 0 to 1."""
        diff = self.scan.diff
        if self.part[t].mean() < 0.35 or self.jump[t] - self.alien[t] > 0.3 or diff[t] < 4:
            return 0  # too little of the picture, or the camera moved
        new = np.flatnonzero(~self.scan.repeat[max(0, t - 30) : t + 31]) + max(0, t - 30)
        at = int(np.searchsorted(new, t))
        beside = np.append(new[max(0, at - 4) : at], new[at + 1 : at + 5])
        stood = at == 0 or new[at - 1] < t - 1 and self.scan.ms[t] - self.scan.ms[new[at - 1]] > 95  # one picture was repeated until now: nothing is calmer
        usual = 0 if stood else np.percentile(diff[beside], 35)
        if diff[t] < 2.5 * usual:
            return 0  # shots may last a few frames each, so not every frame beside it is calm
        if self.recoloured(t - 1, t) < 3 and np.abs(self.tint[t] - self.tint[t - 1]).mean() < 1.5 and diff[t] < 11:
            return 0  # the same mix of light and colour in another order: a pattern that is drawn anew
        if self.swap[t] < 0.5 and self.swap_in_pixels(t) < 0.55 or self.returns(t) or self.goes_on_beside(t):
            return 0
        return 0.9 if diff[t] > 4 * usual else 0.55

    def swap_in_pixels(self, t: int) -> float:
        """As `swap`, from the pixels that change near frame t alone: where the edge of a frame runs through a block, its two halves make any two pictures alike."""
        near = max(3, round(500 / self.frame_ms))
        beside = np.unique(np.linspace(max(0, t - near), min(self.n - 1, t + near), 24).astype(int))
        one, two = self.scan.luma[t - 1], self.scan.luma[t]
        changes = np.ptp(np.concatenate([self.scan.luma[beside], one[None], two[None]]), axis=0) > 6
        a, b, use = (tiles(image[None])[0] for image in (one, two, changes))
        many = use.sum(1, keepdims=True)
        a, b, use, many = (rows[many[:, 0] > 0.3 * BLOCK**2] for rows in (a, b, use, many))
        if len(a) < 6:
            return 0
        a, b = ((rows - (rows * use).sum(1, keepdims=True) / many) * use for rows in (a, b))
        both, rough = 2 * (a * b).sum(1) / many[:, 0] + 1, ((a * a).sum(1) + (b * b).sum(1)) / many[:, 0] + 1
        alike = (both / rough)[rough > 10]
        return float(1 - np.clip(np.median(alike), 0, 1)) if len(alike) > 5 else 0

    def same_hurried(self, t: int, way: np.ndarray) -> bool:
        """Frame t shows what was there before it, only smeared along the way the camera goes in a frame, or sharp again, and a little further on."""
        if self.alien[t] < EXPLAINED:
            return True
        pictures = self.scan.window(self.scan.ms[t - 1], self.scan.ms[t] + 1)[2][:2]
        one, two = (cv2.resize(p, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32) for p in pictures)
        high, wide = (side // 5 for side in one.shape)
        if min(one.std(), two.std()) < 3:
            return False  # a plain picture is found everywhere
        fits, way = [], np.asarray(way) * one.shape[1] / self.w
        for reach in np.outer((0, 0.1, 0.2, 0.35, 0.5, 0.75, 1), way / 2):  # the lens is open for a part of the time only
            long = int(np.hypot(*reach))
            smear = np.zeros((2 * long + 1, 2 * long + 1), np.float32)
            cv2.line(smear, *np.round([long - reach, long + reach]).astype(int).tolist(), 1)
            fits += [cv2.matchTemplate(cv2.filter2D(sharp, -1, smear / smear.sum()), other[high:-high, wide:-wide], cv2.TM_CCOEFF_NORMED).max() for sharp, other in ((one, two), (two, one))]
        return bool(max(fits) > 0.9)

    def goes_on_beside(self, t: int) -> bool:
        """Most of the picture stays at frame t and moves on as before: something large on it was exchanged, a panel or a caption. A frame around pictures stands still."""
        alike = block_likeness(self.scan.luma[t - 1 : t], self.scan.luma[t : t + 1])[0]
        rest = np.where(np.isnan(alike), np.abs(self.tone[t] - self.tone[t - 1]) < 6, alike > 0.5)
        if rest.mean() < 0.5:
            return False
        first = max(0, t - 4)
        steps = np.median(np.abs(np.diff(tiles(self.scan.luma[first : t + 4]), axis=0)).mean(2)[:, rest], 1)  # from one frame to the next, as the frames beside it may be cuts themselves
        now, usual = steps[t - 1 - first], np.median(np.delete(steps, t - 1 - first)) if len(steps) > 1 else 0
        return bool(usual > 0.5 and now < 2.5 * usual)

    def returns(self, t: int, scene: bool = False) -> bool:
        """The picture before frame t is there again within 0.4 s, or that of frame t was there just before: a flash, a glitch, a light. `scene`: it is the same scene anyway, so only the pixels tell."""
        soon = np.arange(1, max(2, round(400 / self.frame_ms)) + 1)
        after, before = t + soon[t + soon < self.n], t - 1 - soon[t - 1 - soon >= 0]
        one, two = np.append(np.full(len(after), t - 1), before), np.append(after, np.full(len(before), t))
        if not len(one):
            return False
        far = lambda a, b: np.abs(self.scan.luma[a].astype(np.int16) - self.scan.luma[b]).mean((1, 2))
        if far(one, two).min() < 0.47 * far([t - 1], [t])[0]:
            return True
        return not scene and self.unlike_in(one, two, np.broadcast_to(self.part[t], (len(one), self.part.shape[1]))).min() < 0.12  # the same picture in another light

    def cuts(self, taken: list[tuple]) -> dict[int, tuple[float, dict]]:
        free = np.ones(self.n, bool)
        for a, b, *_ in taken:
            free[a : b + 1] = False
        packed, turning = np.zeros((2, self.n), bool)
        for a, b in self.turns:
            turning[a:b] = True
        free &= ~turning
        for a, b in runs((self.jump > 0.5) & ~self.rests & ~turning):
            packed[a:b] = b - a > 2
        found = {}
        for t in np.flatnonzero(free & (np.maximum(self.jump, self.swap) > 0.1)):
            t = int(t)
            if sure := self.swapped(t):
                jump = 0 if self.swap[t] >= 0.5 or self.in_a_frame(t) else self.jumped(t)
                found[t] = (max(jump, sure), {"jump_cut": True}) if jump > 0.5 else (sure, {})
                continue
            around = [k for k in range(max(1, t - 5), min(self.n, t + 6)) if k != t]
            moving = [k for k in around if not self.scan.repeat[k] and not self.rests[k] and not turning[k]]
            beside = [k for k in (t - 1, t + 1) if 0 < k < self.n and not self.slide[t]]
            rushing = len(moving) > 4 and np.median(self.jump[moving]) > 0.25 or packed[t]
            if rushing and self.recoloured(t - 1, t) < 6 and self.jump[t] < 1.8 * max((self.jump[k] for k in moving if abs(k - t) < 4), default=0):
                continue  # a page rushing past or heavy shake: nothing here is a new shot
            usual = 0 if self.slide[t] else np.median(self.alien[max(1, t - 8) : t + 9])
            stands_out = self.scan.diff[t] / np.max(self.scan.diff[beside], initial=0.1)
            if self.jump[t] > 0.5 and self.alien[t] > min(0.4 + usual, 0.6 if stands_out > 1.8 else max(0.6, 2 * usual)) and self.area[t] > 0.25:
                if packed[t] and stands_out < 1.4 and self.alien[t] < 1.5 * np.max(self.alien[beside], initial=0):
                    continue  # one of many frames in a row that have little in common, as in fire and smoke
                clear = stands_out > 1.4
                if all(self.jump[k] > 0.5 or self.area[k] < 0.75 * self.area[t] or clear and self.jump[k] < 0.6 * self.jump[t] for k in beside):
                    found[t] = (0.98 if self.alien[t] > 0.7 else 0.8), {}
            elif self.alien[t] < 0.4 and self.leap[t] > max(0.025, 4 * np.max(self.leap[[k for k in around if abs(k - t) < 4]], initial=0)):
                if self.jump[t] > 2 * np.max(self.jump[beside], initial=0) and self.scan.diff[t] > 1.7 * np.max(self.scan.diff[beside], initial=0):
                    size = float(np.exp(self.scan.step[t, 2]))
                    found[t] = 0.9, {"jump_cut": True} | ({"punch_in": round(size, 2)} if abs(size - 1) > 0.02 else {})
        leaps = self.leaps(found)
        found = self.settled({t: how for t, how in found.items() if t not in leaps}) | {t: (0.9, {}) for t in self.within}
        for t in np.flatnonzero(free & (self.scan.diff > 0.7)):
            if not any(k in found or k in leaps for k in range(t - 2, t + 3)) and (sure := self.jumped(int(t))) and not self.only_moved(int(t) - 1, int(t)):
                if sure > 0.5:
                    found[int(t)] = sure, {} if self.in_a_frame(int(t)) else {"jump_cut": True}
                else:
                    self.doubts.append(int(t))
        return found

    def jumped(self, t: int) -> float:
        """How surely frames were taken out before frame t, 0 to 1: camera and light stay, but all at once much of what is filmed is somewhere else."""
        diff, new = self.scan.diff, np.flatnonzero(~self.scan.repeat)  # beside a copy of itself every picture seems to leap
        at = int(np.searchsorted(new, t))
        if not 5 <= at < len(new) - 5 or new[at] != t or self.scan.ms[t] - self.scan.ms[new[at - 1]] > 100:
            return 0  # pictures shown one by one, as in a time lapse, always leap
        beside = np.append(new[at - 4 : at], new[at + 1 : at + 5])
        usual = np.median(diff[beside])
        if usual < 0.3 or diff[t] < max(8, 2.3 * usual) or self.part[t].mean() < 0.3:
            return 0  # drawings and pages are quite still before they change, film never is
        gone, high, full = self.scan.lost(t)
        if gone - np.percentile([self.scan.lost(int(k))[0] for k in beside], 75) < 0.15 or high < 0.45 or full > 0.92:
            return 0  # a dropped frame or a sharper key frame changes as much, but everything is still there. A caption is less high, and nothing of what it covers is left
        if self.returns(t, scene=True):
            return 0
        return 0.7 if diff[t] > max(12, 4.5 * usual) else 0.55 if diff[t] > max(12, 3 * usual) else 0.5

    def settled(self, found: dict[int, tuple[float, dict]]) -> dict[int, tuple[float, dict]]:
        """Several cuts with no picture at rest between them are one upheaval: a cut only if another scene comes out of it."""
        churn, change = np.zeros(self.n, bool), self.scan.diff
        for t in sorted(found):
            if t in found and t + 1 in found and not self.rests[t] and max(self.alien[t : t + 2]) < 0.8 and self.unlike(np.array([t - 1]), np.array([t + 1]))[0] < 0.4:
                del found[t], found[t + 1]  # one odd frame in a shot: a flare or a glitch
        churn[list(found)] = True
        quick = sorted(t for t in found if not self.rests[t])
        for a, b in runs(np.diff(quick) * self.frame_ms < 85):
            if b - a > 1 and self.same(quick[a] - 1, quick[b]):  # three and more, each on the heels of the last, and the same scene after them: steps of one change, no quick montage
                churn[quick[a] : quick[b] + 1] = True
        for t in list(found):
            if t + 2 in found:  # calmer in between: a picture shown for two frames
                churn[t + 1] |= self.jump[t + 1] > 0.3 and change[t + 1] > 0.4 * min(change[t], change[t + 2])
                if not churn[t + 1]:
                    found.pop(t + 1, None)
        for a, b in runs((churn | (self.alien > 0.5)) & ~self.rests):
            if b - a < 3 or not any(t in found for t in range(a, b)):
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
        ends = np.maximum.accumulate([0, *(b for _, b, *_ in taken)]).tolist()  # what fades in on a page may outlast a cut
        for low, high in zip(ends, [*(a for a, *_ in taken), self.n]):
            for ms in LAGS if low < high else ():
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

    def mixed(self, a: int, b: int, low: int, high: int) -> tuple | None:
        """The whole change that frames a to b are part of, if the frames inside are mixtures of its two ends."""
        tries = []
        for _ in range(8):  # until the change sits in the middle of the frames compared
            room, before = (b - a) // 2 + 2, (a, b)
            start, stop = max(low, a - room), min(high, b + room)
            frames, one, two, _ = self.moving(start, stop, a, b, low, high)
            gap = two - one
            i, j, off = ramp(((frames - one) * gap).sum(1) / np.maximum((gap * gap).sum(1), 1))
            a, b = start + i, start + j
            loose = [np.abs(frames[x] - frames[y]).mean() for x, y in ((max(0, i - 3), i), (j, min(len(frames) - 1, j + 3)))]
            tries.append((off + sum(loose) / max(np.abs(frames[j] - frames[i]).mean(), 1), off, a, b))
            if (a, b) == before:
                break
        _, off, a, b = min(tries)
        if off > 0.12 or b - a < 3:
            return None
        a, b = self.widen(a, b, low, high)
        inside, one, two, seen = (x[1:-1] for x in self.moving(a, b, a, b, low, high))
        gap, ends = two - one, (np.array([a]), np.array([b]))
        whole = np.maximum(np.abs(gap).sum(1), 1)
        size = np.median(whole / np.maximum(seen.sum(1), 1))
        if size < 6 or (b - a) * self.frame_ms > 4000 or self.changed(*ends)[0] < 0.5 or self.unlike(*ends)[0] < 0.4:
            return None
        share = (((inside - one) * gap).sum(1) / np.maximum((gap * gap).sum(1), 1))[:, None]
        blend = np.median(np.abs(inside - one - share * gap).sum(1) / whole)
        cover = np.median(np.minimum(np.abs(inside - one), np.abs(inside - two)).sum(1) / whole)
        if min(blend, cover) > 0.25:
            return None
        conf = float(np.clip(1 - min(blend, cover), 0.5, 0.95))
        if self.same(a, b) or self.goes_on(a, b):
            return None
        if blend < cover or (b - a) * self.frame_ms < 120:
            black = [((tiles(self.scan.luma[k : k + 1])[0].max(1) < 20).mean() > 0.8) for k in (a, b)]  # a title may stand on it
            return a + 1, b, conf, {"type": "fade_out" if black[1] > black[0] else "fade_in" if black[0] > black[1] else "dissolve"}
        zoomed = np.abs(self.scan.step[a + 1 : b + 1, 2]).sum() > 0.15
        if zoomed or self.jump[a + 1 : b + 1].max() > 0.35 or self.changed(*ends)[0] < 0.65:
            return None  # the edge of a wipe crosses the whole picture and leaves most of it alone at any one moment
        way = self.sweep(inside, one[0], two[-1])
        return (a + 1, b, conf, {"type": "wipe", "direction": way}) if way else None

    def moving(self, start: int, stop: int, a: int, b: int, low: int, high: int) -> tuple[np.ndarray, ...]:
        """Frames start to stop, what the first and the last of them would show meanwhile, and where both are in sight.

        From a to b, where a mixture hides every step, each keeps moving as it does beside it. Small and flat, one row per frame, 0 out of sight.
        """
        steps, near = self.scan.step, max(3, round(130 / self.frame_ms))
        frames = self.scan.luma[start : stop + 1, ::2, ::2].astype(np.float32)
        scale, (h, w) = frames.shape[2] / self.w, frames.shape[1:]
        ends, seen = [], np.ones(frames.shape, bool)
        for at, hidden, beside in ((0, slice(a - start, None), steps[max(low, a - near) + 1 : a + 1]), (-1, slice(0, b - start), steps[b + 1 : min(high, b + near) + 1])):
            path = np.vstack([np.zeros(4), steps[start + 1 : stop + 1]])
            path[1:][hidden] = np.median(beside, 0) if len(beside) else 0
            path = np.cumsum(path, 0)
            path = (path - path[at]) * (scale, scale, 1, 1)
            if (np.abs(path) @ (1, 1, w / 2, w / 2)).max() < 0.5:
                ends.append(np.broadcast_to(frames[at], frames.shape))
                continue
            ends.append(np.stack([warp(frames[at], step) for step in path]))
            seen &= np.stack([warp(np.ones((h, w), np.float32), step, cv2.BORDER_CONSTANT) for step in path]) > 0.99
        return *((x * seen).reshape(len(frames), -1) for x in (frames, *ends)), seen.reshape(len(frames), -1)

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
        if (turned - place @ plane).var() > 0.5 * turned.var():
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
            blank = self.spread[face] < 4  # an empty picture is no view that anyone comes back to
            like = [k for k, other in enumerate(setups, 1) if not blank and self.spread[other] >= 4 and self.recoloured(other, face) < 8]
            setup = setup if a in kept else next((k for k in like if self.same(setups[k - 1], face) and self.again(setups[k - 1], face)), None)
            if setup is None:
                setups.append(face)
                setup = len(setups)
            data = {"n": n, "setup": setup, "brightness": round(float(self.mean[inside].mean() / 2.55)), "colours": self.colours(inside), "movement": self.movement(inside)}
            if b - a <= INSERT and edges and not self.rests[a:b].any():
                data["insert"] = True
            out.append(self.event("shot", a, b, 1.0, **data))
        return out

    def movement(self, inside: np.ndarray) -> str:
        change = self.scan.diff[inside[1:]] * 33.3 / self.frame_ms
        level = np.percentile(change, 75) if len(change) else 0
        return "still" if level < 0.4 else "some" if level < 4 else "much"

    def colours(self, inside: np.ndarray) -> list[str]:
        """Up to three colours a viewer would name, the most striking first: bars do not count, and a vivid colour counts for more than a grey or a dark one."""
        frames = inside[np.linspace(0, len(inside) - 1, 7).astype(int)[1:-1]]
        luma, chroma = self.scan.luma[frames], self.scan.chroma[frames]
        high, wide = chroma.shape[1:3]
        small = luma[:, : 2 * high, : 2 * wide].reshape(-1, high, 2, wide, 2).mean((2, 4))[..., None]
        top, bottom, left, right = lit(luma) if lit(luma)[1] else (0, 2 * high, 0, 2 * wide)
        yuv = np.concatenate([small, chroma], -1)[:, top // 2 : (bottom + 1) // 2, left // 2 : (right + 1) // 2].astype(np.uint8)
        rgb = cv2.cvtColor(yuv.reshape(-1, 1, 3), cv2.COLOR_YUV2RGB)[:, 0]
        _, bins, counts = np.unique(rgb // 16 @ (256, 16, 1), return_inverse=True, return_counts=True)
        shades = np.stack([np.bincount(bins, rgb[:, k]) for k in range(3)], 1) / counts[:, None]
        groups: dict[str, list] = defaultdict(list)
        for shade, count in zip(shades, counts):
            name = colour(_code(shade)).split()[-1]
            vivid = 0 if name in ("black", "grey", "white") else (1 - shade.min() / shade.max()) * (shade.max() / 255) ** 0.5
            groups[name].append((count * (0.5 + 2.5 * vivid), count, shade))
        weight = lambda group: sum(w for w, *_ in group)
        found = [(name, group) for name, group in groups.items() if sum(c for _, c, _ in group) > 0.12 * len(rgb)]
        found.sort(key=lambda g: -weight(g[1]))
        told = []
        for name, group in found[:3]:
            if weight(group) < 0.3 * weight(found[0][1]):
                break
            mean = _code(np.average([b for *_, b in group], axis=0, weights=[c for _, c, _ in group]))
            told.append(mean if colour(mean).split()[-1] == name else _code(max(group, key=lambda g: g[1])[2]))
        return told


def _code(rgb: np.ndarray) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


def reach(signal: np.ndarray, least: float) -> int:
    """How many values from the start stay above what is usual further on, single dips aside."""
    if not len(signal):
        return 0
    high = np.append(signal > 1.3 * np.percentile(signal, 60) + least, [False, False])
    return int(np.argmax(~high[:-1] & ~high[1:]))


def hue(y: float, u: float, v: float) -> str:
    rgb = cv2.cvtColor(np.uint8([[[y, u, v]]]), cv2.COLOR_YUV2RGB)
    turn = 2 * int(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0, 0, 0])
    ends = ((20, "red"), (45, "orange"), (70, "yellow"), (165, "green"), (200, "cyan"), (255, "blue"), (290, "purple"), (335, "pink"), (361, "red"))
    return next(name for end, name in ends if turn < end)


def other_detail(one: np.ndarray, two: np.ndarray, side: int = 16) -> float:
    """Of all places with detail in either picture, the share that holds detail in both, but another one. What only comes, as one more line, or only goes does not count. 0 if most is empty."""
    rows, cols = two.shape[0] // side, two.shape[1] // side
    cells = (image[: rows * side, : cols * side].reshape(rows, side, cols, side).swapaxes(1, 2).reshape(rows * cols, -1).astype(np.float32) for image in (one, two))
    a, b = (part - part.mean(1, keepdims=True) for part in cells)
    rough, also = (a**2).mean(1), (b**2).mean(1)
    alike = (2 * (a * b).mean(1) + 20) / (rough + also + 20)
    either = (rough > 36) | (also > 36)
    return float(((rough > 36) & (also > 36) & (alike < 0.5)).sum() / either.sum()) if either.mean() > 0.2 else 0.0


def carried_over(one: np.ndarray, two: np.ndarray, side: int = 16) -> tuple[float, float]:
    """Of all that changed between two pictures and was in view before, the share that is the first one shifted and scaled, as most of its points agree. 0 if nothing with detail stays where it was. And how much larger it is."""
    finder = cv2.SIFT_create(800)
    (at, old), (to, new) = (finder.detectAndCompute(picture, None) for picture in (one, two))
    if old is None or new is None or len(old) < 12:
        return 0, 1
    pairs = [best for best, next_best in cv2.BFMatcher(cv2.NORM_L2).knnMatch(new, old, k=2) if best.distance < 0.8 * next_best.distance]
    now, then = (np.float32([points[i].pt for i in which]).reshape(-1, 2) for points, which in ((to, [p.queryIdx for p in pairs]), (at, [p.trainIdx for p in pairs])))
    went = np.hypot(*(now - then).T) > 2
    way, agree = cv2.estimateAffinePartial2D(then[went], now[went], ransacReprojThreshold=2, maxIters=500) if went.sum() > 7 else (None, None)
    if way is None or agree.sum() < 8 or not 0.2 < (size := float(np.hypot(*way[:, 0]))) < 5:
        return 0, 1
    shape = two.shape[::-1]
    rows, cols = two.shape[0] // side, two.shape[1] // side
    cells = lambda image: image[: rows * side, : cols * side].reshape(rows, side, cols, side).swapaxes(1, 2).reshape(rows * cols, -1).astype(np.float32)
    before, after, laid, seen = (cells(image) for image in (one, two, cv2.warpAffine(one, way, shape), cv2.warpAffine(np.ones_like(one), way, shape, flags=cv2.INTER_NEAREST)))
    change = np.abs(after - before).mean(1)
    if ((np.minimum(before.std(1), after.std(1)) > 6) & (change < 1.5)).sum() < 12:
        return 0, 1
    use = (after.std(1) > 6) & (change > 2) & (seen.min(1) > 0)
    a, b = (part[use] - part[use].mean(1, keepdims=True) for part in (laid, after))
    return float(((2 * (a * b).mean(1) + 20) / ((a**2).mean(1) + (b**2).mean(1) + 20) > 0.7).mean()) if use.sum() > 7 else 0, size


def found_again(one: np.ndarray, two: np.ndarray) -> float:
    """Share of the blocks with detail in thumb `one` that are in thumb `two` as well, a little further on at most."""
    there, reach = [], BLOCK * 3 // 2
    for y in range(0, one.shape[0] - BLOCK + 1, BLOCK):
        for x in range(0, one.shape[1] - BLOCK + 1, BLOCK):
            block = one[y : y + BLOCK, x : x + BLOCK]
            if block.std() > 4:
                near = two[max(0, y - reach) : y + BLOCK + reach, max(0, x - reach) : x + BLOCK + reach]
                there.append(cv2.matchTemplate(near, block, cv2.TM_CCOEFF_NORMED).max() > 0.8)
    return float(np.mean(there)) if there else 0.0


def kept(one: np.ndarray, two: np.ndarray) -> float:
    """Share of thumb `one` that is still in `two`, without what is found by luck: an upside-down picture shows how much that is."""
    return found_again(one, two) - found_again(one, two[::-1])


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
