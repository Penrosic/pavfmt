"""Faults of one finished video: things an editor rarely means. Some are meant after all, so each line says what to look at."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

from . import private
from .alike import kept
from .brief import STAGES, UNSURE, _covers, clock, hanging, listed, many, measured, shots_of, span
from .faint import contrasts
from .flicker import LIMIT
from .library import path
from .pack import Pack
from .times import told
from .words import tokens

MOST = 12  # lines
GRAVE, PLAIN, SMALL = 3, 2, 1  # a stranger could use it, everybody notices it, some do
HOP = 10  # ms, one step of the sound's level
CONTACT = "an e-mail address", "a phone number", "a street address"  # what people put into a video so that others use it
READ = 5  # words a second that most people can read
LEAST = 3  # contrast of large letters, as in WCAG 1.4.3


def changed(one: np.ndarray, two: np.ndarray) -> float:
    """Share of the picture that is another one, 0 to 1. In cuts most of it is, in cartoons, glares and passing things less than half. 0 when it is too dark to tell."""
    one, two = (cv2.resize(image, (96, 96), interpolation=cv2.INTER_AREA).astype(np.int16).reshape(12, 8, 12, 8, 3) for image in (one, two))
    light = np.maximum(one.mean((1, 3, 4)), two.mean((1, 3, 4))) > 16
    return float((np.abs(one - two).mean((1, 3, 4)) > 12)[light].mean()) if light.mean() > 0.5 else 0.0


class Check:
    def __init__(self, pack: Pack):
        self.pack, self.timeline, self.source = pack, pack.timeline, pack.timeline["source"]
        self.events, self.shots = pack.timeline["events"], shots_of(pack.timeline)
        self.tick, (self.begin, self.over) = 1000 / self.source["fps"], measured(self.source)
        self.has = set(self.source.get("measured", STAGES))
        self.found: list[tuple[int, float, str]] = []
        self.hide: list[private.Private] = []  # what is covered
        self.left: list[private.Private] = []  # what is private and stays, because it seems meant to be known
        self.after: list[str] = []  # what stands below the list
        self.contrast = "contrast of titles and captions"
        self.luggage = False  # whether the file itself was looked through

    def of(self, *kinds: str) -> list[dict]:
        return [e for e in self.events if e["kind"] in kinds]

    def tell(self, at: float, text: str, weight: int = PLAIN) -> None:
        self.found.append((-weight, at, text))

    def near(self, ms: float, reach: float, *kinds: str) -> bool:
        return any(min(abs(ms - e["start"]), abs(ms - e["end"])) <= reach for e in self.of(*kinds))

    # Picture

    def strays(self) -> bool:
        """A frame or two of something else, or a few black ones: left over from a cut, or slipped in."""
        found, doubted = [], {round(e["start"]) for e in self.of("cut") if e.get("conf", 1) < UNSURE}
        for k, s in enumerate(self.shots):
            frames, dark = max(1, round((s["end"] - s["start"]) / self.tick)), s["data"].get("brightness", 100) < 2
            if frames > (5 if dark else 2) or len(self.shots) == 1 or s["data"].keys() & {"from_before", "goes_on"} or {round(s["start"]), round(s["end"])} & doubted:  # a fast camera looks like a cut: that is a question for `answer`
                continue
            try:
                film = self.pack.media
            except SystemExit:
                return False
            first = int(np.abs(film.times - s["start"]).argmin())
            edges = [(i, i + 1) for i in (first - 1, first + frames - 1) if 0 <= i < len(film.times) - 1]
            pick = {i for edge in edges for i in edge}
            seen = {f.index: f.image for f in film.frames(film.times[min(pick)] - 1, film.times[max(pick)] + 1, width=320, pick=pick)}
            if pick <= seen.keys() and all(changed(seen[a], seen[b]) > 0.65 for a, b in edges) and (dark or not self.beside(k, seen[max(first, min(pick))])):  # a damaged frame cannot be judged
                before, after = (self.shots[n]["id"] if 0 <= n < len(self.shots) else None for n in (k - 1, k + 1))
                where = f"between {before} and {after}" if before and after else "at the start" if after else "at the end"
                found.append((s, f"{many(frames, 'black frame')} {where}" if dark else f"{s['id']} is only {many(frames, 'frame')} long, {where}"))
        if len(found) > 4:
            self.tell(found[0][0]["start"], f"{len(found)} shots are only a frame or two long: {', '.join(clock(s['start']) for s, _ in found[:8])}. Right if they are meant to flash by.")
        else:
            brief = [(s["start"], s["end"]) for s in self.shots if s["end"] - s["start"] < 5.5 * self.tick]
            ends = self.shots[0], self.shots[-1]
            alone = [(s, text) for s, text in found if s in ends or not any(a != s["start"] and (abs(a - s["end"]) < 1 or abs(b - s["start"]) < 1) for a, b in brief)]  # several side by side are an effect. At the very end or start one is what a cut left
            for s, text in alone:
                self.tell(s["start"], f"{text}: a leftover? Look at it, and take it out if it is.")
        return True

    def beside(self, k: int, image: np.ndarray) -> bool:
        """Does a short shot show what the longer ones around it show, in another light, blurred or torn? Of 375 cuts to another picture 19 are as alike as that."""
        if not (small := kept(self.pack.folder)):
            return False
        ms, frames = small
        high, wide = frames.shape[1:]
        one = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (wide, high), interpolation=cv2.INTER_AREA).astype(float)
        long = lambda s: s["end"] - s["start"] > 2.5 * self.tick
        around = [next(filter(long, row), None) for row in (reversed(self.shots[:k]), self.shots[k + 1 :])]
        nearest = [(s, int(np.searchsorted(ms, (s["start"] + s["end"]) / 2)) - 1) for s in around if s]
        looks = [frames[i].astype(float) for s, i in nearest if i >= 0 and ms[i] >= s["start"] - self.tick / 2]  # right after a jump a frame may not have been kept
        return any(min(one.std(), two.std()) > 2 and np.corrcoef(one.ravel(), two.ravel())[0, 1] > 0.7 for two in looks)

    def hangs(self) -> bool:
        """Found while the pack was made. Older packs do not say."""
        try:
            film = self.pack.media
            twice, all_ = getattr(film, "covered", 0), len(film.times)
        except SystemExit:
            twice = all_ = 0
        if twice > max(4, 0.02 * all_):
            self.tell(self.begin, f"{twice} of {all_ + twice} pictures come at the same time as another and are never seen: the file was converted badly, and it stutters all along. Make it again from the original.")
            return True
        if "hangs" not in self.timeline:
            return False
        if spots := self.timeline["hangs"]:
            at, longest, _ = max(spots, key=lambda spot: spot[1])
            self.tell(at, hanging(spots), PLAIN if longest >= 100 else SMALL)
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
                self.tell(e["start"], f"Text {private.quoted(d['text'])} ({span(e)}) touches the {' and '.join(sides)} edge: is part of it cut off?", SMALL)
            words = len(tokens(d["text"]))
            real = sum(len(w) > 1 and w[0].isalpha() for w in tokens(d["text"]))  # a smear read as letters has hardly any
            comes = any(o["end"] - o["start"] > e["end"] - e["start"] and e["start"] <= o["start"] <= e["end"] + 300 and "box" in o["data"] and _covers(d["box"], o["data"]["box"]) for o in texts)  # read while it fades in
            if d["role"] == "title" and real > 2 and words < 13 and long < words / READ / 2 and not comes:
                self.tell(e["start"], f"Text {private.quoted(d['text'])} stays {long:.2f} s: too short to read, {many(words, 'word')} need about {max(0.5, words / READ):.1f} s.", SMALL)
        captions = (self.timeline.get("sync") or {}).get("captions") or {"median_offset": 0}
        gap = captions["median_offset"]
        if abs(gap) > 250 and captions["words"] >= 8 and captions["spread"] < abs(gap) + 150:  # all of them by about the same
            self.tell(self.begin, f"The captions come {abs(gap)} ms {'before' if gap > 0 else 'after'} the voice: move all of them.")

    def faint(self) -> bool:
        """Texts laid over the picture that are hardly lighter or darker than what is around them."""
        begins = [s["start"] for s in self.shots]
        laid = [e for e in self.of("text") if e["conf"] >= UNSURE and e["end"] - e["start"] > 700 and {"box", "colour", "height"} <= e["data"].keys()]
        laid = [e for e in laid if e["data"].get("role") == "caption" or e["data"].get("role") in ("title", "label") and all(abs(e["start"] - at) > 100 for at in begins)]  # else it may be a sign
        try:
            found = contrasts(self.pack.media, laid) if laid else []
        except SystemExit:
            return False
        self.contrast = f"contrast of {sum(map(bool, found))} of {many(len(laid), 'title, caption or label', 'titles, captions and labels')}" if laid else self.contrast
        weak = [(ratio, e) for ratio, e in zip(found, laid) if ratio and ratio < LEAST]
        rows = [e["data"]["height"] for _, e in weak if e["data"].get("role") == "label"]
        weak = [(ratio, e) for ratio, e in weak if e["data"].get("role") != "label" or sum(abs(e["data"]["height"] / high - 1) < 0.2 for high in rows) > 1]  # one alone may be print on a shirt or a sign
        if weak:
            ratio, e = min(weak, key=lambda one: one[0])
            more = f", and {many(len(weak) - 1, 'more text')}" if len(weak) > 1 else ""
            self.tell(e["start"], f"Text {private.quoted(e['data']['text'])} ({span(e)}){more}: hard to read, its contrast is {ratio:.1f} to 1 and large letters need {LEAST}. Give it an outline or a darker ground.")
        return True

    def buttons(self) -> None:
        """Captions where the apps for upright videos put the name, the description and the sound."""
        low = [e for e in self.of("text") if e["data"].get("role") == "caption" and "box" in e["data"] and e["data"]["box"][1] + e["data"]["box"][3] > 0.8 * self.source["height"]]
        if self.source["height"] > 1.5 * self.source["width"] and len(low) > 1:
            self.tell(low[0]["start"], f"{len(low)} captions, the first {private.quoted(low[0]['data']['text'])}, stand in the lowest fifth, where TikTok, Reels and Shorts put the name and the description. Move them up if it goes there.", SMALL)

    def flicker(self) -> bool:
        if "flicker" not in self.timeline:
            return False
        for start, end, most in self.timeline["flicker"]:
            self.tell(start, f"A large part of the picture flashes {most} times in a second ({clock(start)}-{clock(end)}), and more than {LIMIT} can set off seizures (WCAG 2.3.1). Slow it down, make it weaker, or warn before it.", GRAVE)
        return True

    # Private things

    def private(self, save: bool = False, everything: bool = False) -> None:
        """What a stranger could use, never written out in full, and the command that covers it."""
        found = [*private.shown(self.of("text")), *private.heard(self.of("word"))]
        self.searched = True
        try:
            found += private.codes(self.pack)
        except SystemExit:  # the video is gone
            self.searched = False
        for sure in (True, False):
            kinds: dict[str, list[private.Private]] = {}
            for one in sorted((p for p in found if p.sure == sure), key=lambda p: p.start):
                if all(one.text != p.text or one.start > p.end + 1000 for p in kinds.setdefault(one.kind, [])):  # a page that scrolled: read twice
                    kinds[one.kind].append(one)
            for kind, rows in kinds.items():
                told = listed([f"{p.masked} {'heard ' if p.line is None and not p.box else ''}{clock(p.start)}{f'-{clock(p.end)}' if p.end > p.start else ''}" for p in rows[:6]] + [f"{len(rows) - 6} more"] * (len(rows) > 6))
                what = "Cover it" if len(rows) == 1 else "Cover them"
                what += ", and make a new one if anybody has seen it already." if kind in private.USABLE else "."
                self.tell(rows[0].start, f"Private: {kind}, {told}. {what if sure else 'Is it meant to be known?'}", GRAVE if sure else SMALL)
        meant = lambda p: not p.sure and p.kind in CONTACT and p.line and p.line["data"].get("role") in ("title", "caption", "scene", "mark")  # an address at the end of an advertisement
        for one in found:
            (self.left if meant(one) and not everything else self.hide).append(one)
        if not save and found:
            more = " --all, which covers what may be meant to be known as well" if self.left and not self.hide else ". With --all also what may be meant to be known" if self.left else ""
            self.after += ["", f"To cover what is private, in every frame, also while the page moves: pavfmt check {path(self.pack.folder)} --save NEW{'.mp4' if self.source.get('picture', True) else '.m4a'}{more}"]
        people = {p["person"] for s in self.shots for p in s["data"].get("people", ()) if p["person"]}
        faces = max([len(people), *(s["data"].get("faces") or 0 for s in self.shots)])
        if faces > 1:
            self.after += ["", f"At least {faces} faces can be seen. If they are real people, do all of them know?"]
        try:
            found, clean = private.luggage(self.pack.media.path, self.source.get("track", 1))
        except SystemExit:
            return
        self.luggage = True
        for grave, text in found:
            self.tell(self.begin, text, GRAVE if grave else SMALL)
        if clean:
            self.after += ["", "This makes a copy without what else is in the file, picture and sound untouched (needs ffmpeg):", clean]

    def coverable(self) -> None:
        """Stops where nobody can say what is private in the video: a covered one would be taken for safe."""
        again = f"`pavfmt {path((self.pack.folder / self.source['path']).resolve())}"
        if "part" in self.source:
            raise SystemExit(f"Nothing was written: only {told(self.begin)}-{told(self.over)} of the video was measured, and the rest may hold more that is private. {again}` measures all of it.")
        needed = {"text": "what stands on screen"} if self.source.get("picture", True) else {}
        needed |= {"speech": "what is said"} if self.source["sound"] else {}
        if missing := [what for stage, what in needed.items() if stage not in self.has]:
            raise SystemExit(f"Nothing was written: {listed(missing)} could not be measured, so nobody knows what is private there.{self.why()} {again} --again` tries once more.")

    def why(self) -> str:
        """What went wrong while measuring."""
        found = [w for w in self.timeline.get("warnings", []) if re.match("Measuring|A voice is heard|The .* could not be (read|fetched)", w)]
        return f" Why: {' '.join(found[:3])}" if found else ""

    def cover(self, out: Path) -> str:
        """Make the video in which nothing of it can be seen or heard, and say what it does not promise."""
        from . import cover

        film, places, lost = self.pack.media, [], []
        seen = [p for p in self.hide if p.box or p.line]
        for one, track in zip(seen, cover.follow(film, [(p.start, p.end, p.box or p.line["data"]["box"], "" if p.box else p.text) for p in seen])):
            if not any(cover.same(track, other) for other in places):
                places.append(track)
                lost += [f"{one.masked} could not be followed from {clock(a)} to {clock(b)}: it stays blurred where it was last, look at these seconds." for a, b in cover.unseen(track)]
        mute = [(p.start, p.end) for p in self.hide if not (p.box or p.line)]
        cover.save(film, places, mute, out, self.pack.folder)
        done = [f"{many(len(places), 'place')} blurred in every frame"] * bool(places) + [f"{many(len(mute), 'stretch', 'stretches')} silent"] * bool(mute)
        lines = [f"{out} has {listed(done)}." if done else f"Nothing is covered in {out}." if self.left else f"Nothing private was found in what can be read or is said, so nothing is covered in {out}."]
        if self.left:
            named = listed([f"{p.kind}, {p.masked} {clock(p.start)}-{clock(p.end)}" for p in self.left[:6]] + [f"{len(self.left) - 6} more"] * (len(self.left) > 6))
            lines.append(f"LEFT IN, because it seems meant to be known: {named}. To cover that too, the same with --all and another name.")
        lines += lost
        gaps = [e for e in self.of("gap") if e["track"] in ("text", "voice")]
        if gaps or self.why():
            rows = [f"{span(e)} {e['data']['what']}" for e in gaps[:6]]
            lines.append(f"May hold more: {' · '.join(rows)}{f' and {len(gaps) - 6} more' * (len(gaps) > 6)}.{self.why()}".replace(": .", ":"))
        lines.append(f"Names, number plates, faces, open tabs and tiny print were not looked for. The new file carries nothing else of what was in the old one. Look at it before you share it: pavfmt check {path(out)}")
        return "\n".join(lines)

    # Sound

    def sound(self) -> None:
        both = self.pack.media.audio(48000, 2, self.begin, self.over, mend=False)
        block, minute = 48 * HOP, 60_000 // HOP
        n = len(both) // block
        if n < 100:
            return
        blocks = both[: n * block].reshape(n, block, 2)
        power = np.concatenate([np.square(blocks[i : i + minute]).mean(1) for i in range(0, n, minute)])
        single = np.concatenate([np.square(blocks[i : i + minute].mean(2)).mean(1) for i in range(0, n, minute)])  # both sides from one loudspeaker
        level = 10 * np.log10(power.mean(1) + 1e-12)
        sides = 10 * np.log10(power.mean(0) + 1e-12)
        if sides.max() < -70:
            return self.tell(self.begin, "The sound track is silent.")
        if abs(sides[0] - sides[1]) > 20:
            self.tell(self.begin, f"All sound is on the {'left' if sides[0] > sides[1] else 'right'} only.")
        gone = (level - 10 * np.log10(single + 1e-12) > 10) & (level > level.max() - 30)  # two sides that have nothing in common lose 3 dB
        if gone.sum() > max(2000 // HOP, 0.1 * (level > level.max() - 30).sum()):
            first = self.begin + int(gone.argmax()) * HOP
            self.tell(first, f"On a phone with one loudspeaker a part of the sound is gone, in {gone.sum() * HOP / 1000:.0f} s of it: left and right are each other's opposite and cancel out. Turn one side round, or mix it anew.")
        self.gaps(level)
        self.jumps(level)
        for e in self.of("loudness"):
            lufs, peak = e["data"].get("lufs", -14), e["data"].get("peak", -9)
            if lufs < -24:
                self.tell(self.begin, f"It is at {lufs:.0f} LUFS: quieter than most, and players do not turn it up. About -14 is usual.", SMALL)
            if lufs > -9 or peak > 0.5:
                is_ = [f"is at {lufs:.0f} LUFS"] * (lufs > -9) + [f"peaks at {peak:+.1f} dBTP"] * (peak > 0.5)
                so = [f"most platforms turn it down by about {lufs + 14:.0f} dB"] * (lufs > -9) + ["the peaks can crackle on some players"] * (peak > 0.5)
                self.tell(self.begin, f"The sound {' and '.join(is_)}: {', and '.join(so)}. Turn it down{' until the peak is under -1' * (peak > 0.5)}.", SMALL)
        words = [w for w in self.of("word") if not w["data"].get("doubt")]
        if words and words[-1]["end"] > self.source["duration"] - 40 and level[-3:].max() > level.max() - 30:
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
            start, end = self.begin + start, self.begin + end
            if end - start >= 150 and self.near(end, 60, "effect", "section", "cut", "beat"):
                continue
            self.tell(start, f"The sound is gone from {clock(start)} to {clock(end)}, with sound before and after. Fill the hole or fade around it.")

    def jumps(self, level: np.ndarray) -> None:
        """The background gets louder or quieter at once, exactly at a cut: two recordings that were not blended."""
        wide = 30
        floor = lambda k: abs(np.percentile(level[k : k + wide], 20) - np.percentile(level[k - wide : k], 20))
        usual = np.percentile([floor(k) for k in range(wide, len(level) - wide, 7)], 95)
        for e in self.of("cut"):
            k = round((e["start"] - self.begin) / HOP)
            if not wide <= k <= len(level) - wide or self.near(e["start"], 100, "section", "music", "effect", "duck"):
                continue
            if any(m["start"] < e["start"] - 200 and m["end"] > e["start"] + 200 for m in self.of("music")):  # it is the music that gets louder
                continue
            j = max(range(max(wide, k - 3), min(len(level) - wide, k + 3) + 1), key=lambda j: abs(level[j : j + 2].mean() - level[j - 2 : j].mean()))
            jump, step = floor(j), abs(level[j : j + 2].mean() - level[j - 2 : j].mean())
            steady = max(np.ptp(np.percentile(side, (10, 90))) for side in (level[j - wide : j], level[j : j + wide]))  # a background is, an event in a film is not
            if jump > max(12, usual) and step > 10 and steady < 10 and not self.near(e["start"], 60, "word"):
                self.tell(e["start"], f"The background sound jumps by {jump:.0f} dB at the cut at {clock(e['start'])}. Blend the two over 2 or 3 frames.")

    def run(self, save: Path | None = None, everything: bool = False) -> str:
        """The list of faults, or with `save` the covered video: of all that is private, or without what seems meant to be known."""
        if save:
            self.coverable()
        self.private(bool(save), everything)
        if save:
            return self.cover(save)
        seen, heard, done, blind = self.source.get("picture", True), self.source["sound"], [], []
        rate = lambda well, *names: (done if well else blind).extend(names)
        if seen:
            rate("text" in self.has, "private things on screen")
            blind += ["codes to scan"] * (not self.searched)
        if heard:
            rate("speech" in self.has, "private things that are said")
        rate(self.luggage, "what else is in the file")
        if seen:
            self.texts()
            self.buttons()
            rate("text" in self.has, "texts at the edge or too short")
            well = "text" in self.has and self.faint()
            rate(well, self.contrast)
            rate(self.flicker(), "flashing")
            rate("shots" in self.has and self.strays(), "stray and black frames")
            rate(self.hangs(), "hangs in what moves")
            rate("people" in self.has, "faces")
        if heard:
            try:
                self.sound()
                rate(True, "holes, jumps, clipping and sides of the sound")
                rate("speech" in self.has, "a last word that is cut off")
            except SystemExit:
                rate(False, "the sound, because the video is gone")
        name, rows = self.source["file"], sorted(self.found)
        name += f", only {told(self.begin)}-{told(self.over)}" if "part" in self.source else ""
        quiet = "nothing wrong in what was measured, but not all was" if blind else "nothing looks wrong"
        lines = [f"{name}: {many(len(rows), 'thing')} to look at, the worst first. Any of them may be meant." if len(rows) > 1 else f"{name}: 1 thing to look at. It may be meant." if rows else f"{name}: {quiet}."]
        lines += [f"NOT CHECKED: {', '.join(blind)}.{self.why()}"] if blind else []
        lines += [f"{n}. {clock(at)} {text}" for n, (_, at, text) in enumerate(rows[:MOST], 1)]
        lines += [f"And {len(rows) - MOST} more."] if len(rows) > MOST else []
        return "\n".join([*lines, *self.after, *[""] * bool(self.after), f"Checked: {', '.join(done)}."])
