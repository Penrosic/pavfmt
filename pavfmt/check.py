"""Faults of one finished video: things an editor rarely means. Some are meant after all, so each line says what to look at."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from itertools import groupby

import cv2
import numpy as np

from .brief import UNSURE, clock, many, shots_of, span
from .pack import Pack
from .words import tokens

MOST = 12  # lines
HOP = 10  # ms, one step of the sound's level
READ = 5  # words a second that most people can read


def doubled(ms: np.ndarray, change: np.ndarray, shots: list[dict]) -> list[list]:
    """Frames shown again while the picture moves, as [ms, how many]. `change` is how much each frame differs from the one before."""
    found = []
    drops = np.flatnonzero(change[1:] < 0.2 * change[:-1]) + 1
    for s in shots:
        first, stop = np.searchsorted(ms, [s["start"] + 1, s["end"] - 1])  # the first frame of a shot changes by the cut
        for i in drops[(drops >= first + 4) & (drops < stop)]:
            for count in (1, 2, 3):
                before, after = change[i - 4 : i][::-1], change[i + count : i + count + 4]
                if i + count + 4 > stop:
                    break
                moving = np.concatenate([before, after])
                coming = min(2 * before[0] - before[1], 2 * after[0] - after[1])  # a swing that turns back slows down first
                if moving.min() > 1 and coming > 0.5 * np.median(moving) and change[i : i + count].max() < 0.2 * moving.min():
                    found.append([round(float(ms[i]), 1), count])
                    break
    return found


def changed(one: np.ndarray, two: np.ndarray) -> float:
    """Share of the picture that is another one, 0 to 1. In cuts most of it is, in cartoons, glares and passing things less than half. 0 when it is too dark to tell."""
    one, two = (cv2.resize(image, (96, 96), interpolation=cv2.INTER_AREA).astype(np.int16).reshape(12, 8, 12, 8, 3) for image in (one, two))
    light = np.maximum(one.mean((1, 3, 4)), two.mean((1, 3, 4))) > 16
    return float((np.abs(one - two).mean((1, 3, 4)) > 12)[light].mean()) if light.mean() > 0.5 else 0.0


class Check:
    def __init__(self, pack: Pack):
        self.pack, self.timeline, self.source = pack, pack.timeline, pack.timeline["source"]
        self.events, self.shots = pack.timeline["events"], shots_of(pack.timeline)
        self.tick, self.length = 1000 / self.source["fps"], self.source["duration"]
        self.found: list[tuple[float, str]] = []

    def of(self, *kinds: str) -> list[dict]:
        return [e for e in self.events if e["kind"] in kinds]

    def tell(self, at: float, text: str) -> None:
        self.found.append((at, text))

    def near(self, ms: float, reach: float, *kinds: str) -> bool:
        return any(min(abs(ms - e["start"]), abs(ms - e["end"])) <= reach for e in self.of(*kinds))

    # Picture

    def strays(self) -> bool:
        """A frame or two of something else, or a few black ones: left over from a cut, or slipped in."""
        found = []
        for k, s in enumerate(self.shots):
            frames, dark = max(1, round((s["end"] - s["start"]) / self.tick)), s["data"].get("brightness", 100) < 2
            if frames > (5 if dark else 2) or len(self.shots) == 1:
                continue
            try:
                film = self.pack.media
            except SystemExit:
                return False
            first = int(np.abs(film.times - s["start"]).argmin())
            edges = [(i, i + 1) for i in (first - 1, first + frames - 1) if 0 <= i < len(film.times) - 1]
            pick = {i for edge in edges for i in edge}
            seen = {f.index: f.image for f in film.frames(film.times[min(pick)] - 1, film.times[max(pick)] + 1, width=320, pick=pick)}
            if pick <= seen.keys() and all(changed(seen[a], seen[b]) > 0.65 for a, b in edges):  # a damaged frame cannot be judged
                before, after = (self.shots[n]["id"] if 0 <= n < len(self.shots) else None for n in (k - 1, k + 1))
                where = f"between {before} and {after}" if before and after else "at the start" if after else "at the end"
                found.append((s, f"{many(frames, 'black frame')} {where}" if dark else f"{s['id']} is only {many(frames, 'frame')} long, {where}"))
        if len(found) > 4:
            self.tell(found[0][0]["start"], f"{len(found)} shots are only a frame or two long: {', '.join(clock(s['start']) for s, _ in found[:8])}. Right if they are meant to flash by.")
        else:
            for s, text in found:
                self.tell(s["start"], f"{text}: a leftover? Look at it, and take it out if it is.")
        return True

    def stutter(self) -> bool:
        """Frames shown twice, which were found while the pack was made. Older packs do not say."""
        if "doubled" not in self.timeline:
            return False
        spots = self.timeline["doubled"]
        if len(spots) > 3:
            self.tell(spots[0][0], f"The picture stops and goes on {len(spots)} times while it moves: {', '.join(clock(t) for t, _ in spots[:8])}. Were frames dropped, or was the frame rate changed?")
        else:
            for t, n in spots:
                self.tell(t, f"The picture stops for {many(n, 'frame')} while it moves: a dropped frame?")
        return True

    # Text

    def texts(self) -> None:
        w, h = self.source["width"], self.source["height"]
        texts = self.of("text")
        starts, ends = (sorted(e[side] for e in texts) for side in ("start", "end"))
        for e in texts:
            d, long = e["data"], (e["end"] - e["start"]) / 1000
            crowd = bisect_left(starts, e["end"]) - bisect_right(ends, e["start"])  # shown at the same time, this one too
            if e["conf"] < UNSURE or d.get("role") not in ("title", "caption") or "box" not in d or crowd > 3:  # a page, a list or a program is not there to be read
                continue
            x, y, wide, high = d["box"]
            sides = [side for side, off in (("left", x < 0.004 * w), ("right", x + wide > 0.996 * w)) if off]
            if sides and d.get("enter") != "slide" and high > 0.035 * h:  # smaller print is part of a map or a page
                self.tell(e["start"], f"Text “{d['text']}” ({span(e)}) touches the {' and '.join(sides)} edge: is part of it cut off?")
            words = len(tokens(d["text"]))
            real = sum(len(w) > 1 and w[0].isalpha() for w in tokens(d["text"]))  # a smear read as letters has hardly any
            if d["role"] == "title" and real > 2 and words < 13 and long < words / READ / 2:
                self.tell(e["start"], f"Text “{d['text']}” stays {long:.2f} s: too short to read, {many(words, 'word')} need about {max(0.5, words / READ):.1f} s.")
        captions = (self.timeline.get("sync") or {}).get("captions") or {"median_offset": 0}
        gap = captions["median_offset"]
        if abs(gap) > 250 and captions["words"] >= 8 and captions["spread"] < abs(gap) + 150:  # all of them by about the same
            self.tell(0, f"The captions come {abs(gap)} ms {'before' if gap > 0 else 'after'} the voice: move all of them.")

    # Sound

    def sound(self) -> None:
        both = self.pack.media.audio(48000, 2)
        block, minute = 48 * HOP, 60_000 // HOP
        n = len(both) // block
        if n < 100:
            return
        blocks = both[: n * block].reshape(n, block, 2)
        power = np.concatenate([np.square(blocks[i : i + minute]).mean(1) for i in range(0, n, minute)])
        level = 10 * np.log10(power.mean(1) + 1e-12)
        sides = 10 * np.log10(power.mean(0) + 1e-12)
        if sides.max() < -70:
            return self.tell(0, "The sound track is silent.")
        if abs(sides[0] - sides[1]) > 20:
            self.tell(0, f"All sound is on the {'left' if sides[0] > sides[1] else 'right'} only.")
        self.gaps(level)
        self.jumps(level)
        for e in self.of("loudness"):
            if e["data"].get("peak", -9) > 0.5:
                self.tell(0, f"The sound peaks at {e['data']['peak']:+.1f} dBTP, which can crackle on some players. Turn it down until the peak is under -1.")
        words = [w for w in self.of("word") if not w["data"].get("doubt")]
        if words and words[-1]["end"] > self.length - 40 and level[-3:].max() > level.max() - 30:
            self.tell(words[-1]["start"], f"The last word, “{words[-1]['data']['text']}”, runs into the end: is it cut off?")

    def gaps(self, level: np.ndarray) -> None:
        """No signal at all for a moment, with sound right before and after. A stop that leads into something is meant."""
        dead = level < -85
        for off, run in groupby(range(len(level)), key=lambda k: dead[k]):
            run = list(run)
            start, end = run[0] * HOP, (run[-1] + 1) * HOP
            if not off or not 20 <= end - start <= 1000 or start < 50 or end > len(level) * HOP - 50:
                continue
            if min(level[run[0] - 2 : run[0]].max(), level[run[-1] + 1 : run[-1] + 3].max()) < -50:  # it had faded already
                continue
            if end - start >= 150 and self.near(end, 60, "effect", "section", "cut", "beat"):
                continue
            self.tell(start, f"The sound is gone from {clock(start)} to {clock(end)}, with sound before and after. Fill the hole or fade around it.")

    def jumps(self, level: np.ndarray) -> None:
        """The background gets louder or quieter at once, exactly at a cut: two recordings that were not blended."""
        wide = 30
        floor = lambda k: abs(np.percentile(level[k : k + wide], 20) - np.percentile(level[k - wide : k], 20))
        usual = np.percentile([floor(k) for k in range(wide, len(level) - wide, 7)], 95)
        for e in self.of("cut"):
            k = round(e["start"] / HOP)
            if not wide <= k <= len(level) - wide or self.near(e["start"], 100, "section", "music", "effect", "duck"):
                continue
            j = max(range(max(wide, k - 3), min(len(level) - wide, k + 3) + 1), key=lambda j: abs(level[j : j + 2].mean() - level[j - 2 : j].mean()))
            jump, step = floor(j), abs(level[j : j + 2].mean() - level[j - 2 : j].mean())
            steady = max(np.ptp(np.percentile(side, (10, 90))) for side in (level[j - wide : j], level[j : j + wide]))  # a background is, an event in a film is not
            if jump > max(12, usual) and step > 10 and steady < 10 and not self.near(e["start"], 60, "word"):
                self.tell(e["start"], f"The background sound jumps by {jump:.0f} dB at the cut at {clock(e['start'])}. Blend the two over 2 or 3 frames.")

    def run(self) -> str:
        done, blind = [], []
        if self.source.get("picture", True):
            self.texts()
            done.append("texts at the edge or too short")
            (done if self.strays() else blind).append("stray and black frames")
            (done if self.stutter() else blind).append("doubled frames")
        if self.source["sound"]:
            try:
                self.sound()
                done.append("holes, jumps, clipping and sides of the sound")
            except SystemExit:
                blind.append("the sound, because the video is gone")
        name, rows = self.source["file"], sorted(self.found)
        lines = [f"{name}: {many(len(rows), 'thing')} to look at. Any of them may be meant." if rows else f"{name}: nothing looks wrong."]
        lines += [f"{n}. {clock(at)} {text}" for n, (at, text) in enumerate(rows[:MOST], 1)]
        lines += [f"And {len(rows) - MOST} more."] if len(rows) > MOST else []
        return "\n".join([*lines, f"Checked: {', '.join(done)}." + (f" Not checked: {', '.join(blind)}." if blind else "")])
