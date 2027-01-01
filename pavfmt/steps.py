"""Every state of a screen and every slide once, with what was said and done meanwhile: half a guide, or the slides of a talk."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .brief import LIMIT, UNSURE, clock, many, tell
from .times import on_clock

if TYPE_CHECKING:
    from pathlib import Path

    from .media import Media
    from .pack import Pack

RATE = 5  # looks a second
SIDE = 540  # short side at which two states are compared
CELL = 12  # px there
LIVELY = 0.4  # share of looks at which a cell changes that shows a person or a film and not a page
AROUND = 2500  # ms to either side in which that is counted
PAGE = 0.35  # share of the picture that has to stand still to be a page


@dataclass
class State:
    """A picture that stands still for a while."""

    image: np.ndarray  # as it was last seen, grey
    skip: np.ndarray  # cells that say nothing: somebody who talks, the pointer
    frame: int
    shown: list[list[float]] = field(default_factory=list)  # from and to, ms, each time it is on screen


def cells(image: np.ndarray) -> np.ndarray:
    """The mean of every cell."""
    tall, wide = (v // CELL for v in image.shape)
    return image[: tall * CELL, : wide * CELL].reshape(tall, CELL, wide, CELL).mean((1, 3))


def looks(media: Media) -> tuple[np.ndarray, np.ndarray]:
    """The frames looked at, and which cells changed at each since the one before."""
    picks = np.unique(np.searchsorted(media.times, np.arange(0, media.times[-1] + 1, 1000 / RATE) + 0.01) - 1).clip(0)
    frames, changed, before = [], [], None
    for f in media.frames(pick=set(picks.tolist()), fmt="gray", width=_width(media)):
        now = f.image
        changed.append(cells(cv2.absdiff(now, before)) > 3 if before is not None else np.zeros([v // CELL for v in now.shape], bool))
        frames.append(f.index)
        before = now
    return np.array(frames), np.array(changed)


def _width(media: Media) -> int:
    return round(media.width * min(1, SIDE / min(media.width, media.height)))


def lively(changed: np.ndarray) -> np.ndarray:
    """Which cells show something that hardly ever rests, for every look."""
    reach, found = round(AROUND * RATE / 1000), np.zeros(changed.shape, bool)
    count = np.zeros(changed.shape[1:], int)  # of the looks around this one at which each cell changed
    for i in range(-reach, len(changed)):
        if i + reach < len(changed):
            count += changed[i + reach]
        if i > reach:
            count -= changed[i - reach - 1]
        if i >= 0:
            often = count > LIVELY * (min(len(changed), i + reach + 1) - max(0, i - reach))
            found[i] = cv2.dilate(often.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return found


def resting(changed: np.ndarray, alive: np.ndarray) -> list[tuple[int, int]]:
    """Stretches of looks, first and last, in which a page stands still."""
    still = ~(changed & ~alive).any((1, 2)) & ((~alive).mean((1, 2)) > PAGE)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], still.astype(np.int8), [0]])))
    return [(max(0, a - 1), b - 1) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 2]


def relation(one: State, two: State) -> str:
    """Whether the second picture is the `same`, has `more` on it, `less`, or is another."""
    differs = (cells(cv2.absdiff(one.image, two.image)) > 3) & ~one.skip & ~two.skip
    if not differs.any():
        return "same"
    where = cv2.resize(differs.astype(np.uint8), None, fx=CELL, fy=CELL, interpolation=cv2.INTER_NEAREST) > 0
    a, b = (s.image[: where.shape[0], : where.shape[1]] for s in (one, two))
    gone = cv2.absdiff(a, b) > 25
    ink = [cv2.morphologyEx(x, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 40 for x in (a, b)]
    lost, new = ((i & gone & where).sum() for i in ink)
    if lost < 0.05 * new:
        return "more"
    return "less" if new < 0.05 * lost else "other"


def moved(one: State, two: State) -> str:
    """The same for a page that was scrolled or enlarged in between: `less` when the second picture shows little that the first does not."""
    a, b = one.image, two.image
    where = (cells(cv2.absdiff(a, b)) > 3) & ~one.skip & ~two.skip
    if where.mean() < 0.1:  # other words in the same place
        return "other"
    where = cv2.resize(cv2.dilate(where.astype(np.uint8), np.ones((3, 3), np.uint8)), b.shape[::-1], interpolation=cv2.INTER_NEAREST)
    finder = cv2.SIFT_create(1500)
    (at, old), (to, new) = (finder.detectAndCompute(x, where) for x in (a, b))
    if old is None or new is None:
        return "other"
    pairs = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(old, new)
    if len(pairs) < 20:
        return "other"
    way, fits = cv2.estimateAffinePartial2D(np.float32([at[p.queryIdx].pt for p in pairs]), np.float32([to[p.trainIdx].pt for p in pairs]), ransacReprojThreshold=2)
    if way is None or fits.sum() < max(20, 0.3 * len(pairs)):
        return "other"
    size = b.shape[::-1]
    carried, there = cv2.warpAffine(a, way, size), cv2.warpAffine(where, way, size, flags=cv2.INTER_NEAREST) & where
    left = cv2.warpAffine(where, cv2.invertAffineTransform(way), size, flags=cv2.INTER_NEAREST) & where
    ink = (cv2.morphologyEx(carried, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 40) & (there > 0)
    low, high = cv2.erode(b, np.ones((5, 5), np.uint8)), cv2.dilate(b, np.ones((5, 5), np.uint8))  # half a pixel off is no other letter
    if not ink.any() or ((carried < low.astype(int) - 40) | (carried > high.astype(int) + 40))[ink].mean() > 0.1:
        return "other"
    if left.sum() > 0.95 * where.sum() > there.sum():
        return "more"
    return "less" if there.sum() > 0.5 * where.sum() else "other"


def states(media: Media, clicks: list[float], pointers: list[dict]) -> list[State]:
    """Every picture that stands still, once. One that fills line by line is one, and so is one that comes back."""
    frames, changed = looks(media)
    alive = lively(changed)
    spans = []
    for a, b in resting(changed, alive):  # a click parts two states, however little it changes
        inside = [k for k in range(a + 1, b) if any(media.times[frames[k]] <= c < media.times[frames[k + 1]] for c in clicks)]
        spans += list(zip([a, *inside], [*inside, b]))
    images = {f.index: f.image for f in media.frames(pick={int(frames[b]) for _, b in spans}, fmt="gray", width=_width(media))}
    found: list[State] = []
    last = before = None  # the state that is on, and the picture it showed last
    for a, b in spans:
        if (image := images.get(int(frames[b]))) is None:
            continue
        start, end = float(media.times[frames[a]]), float(media.times[frames[b]])
        now = State(image, alive[b] | hidden(pointers, end, alive[b].shape, image.shape[0] / media.height), int(frames[b]), [[start, end]])
        known = relation(before, now) if before else "other"
        if known == "other" and before:
            known = moved(before, now)
        elif known == "more" and any(before.shown[0][1] - 300 < c < start + 100 for c in clicks):
            known = "other"  # what a click opens is a step of its own
        before = now
        if known != "other":
            last.shown[-1][1] = end
            if known == "more":
                last.image, last.skip, last.frame = now.image, now.skip, now.frame
        elif last := next((s for s in found if relation(s, now) in ("same", "less")), None):
            last.shown.append([start, end])
        else:
            last = State(now.image, now.skip, now.frame, now.shown)
            found.append(last)
    return found


def hidden(pointers: list[dict], ms: float, shape: tuple[int, int], ratio: float) -> np.ndarray:
    """The cells the pointer covers at a time."""
    found = np.zeros(shape, bool)
    for e in pointers:
        if e["start"] - 200 <= ms <= e["end"] + 200:
            x, y = (v * ratio / CELL for v in e["data"]["place"])
            found[max(0, int(y - 1.5)) : int(y + 4), max(0, int(x - 1.5)) : int(x + 4)] = True
    return found


def steps(pack: Pack, folder: Path) -> str:
    """Write the pictures and `steps.md` beside them. What is printed is the same text."""
    from .look import save_frames

    of = lambda *kinds: [e for e in pack.timeline["events"] if e["kind"] in kinds]
    clicks = of("click")
    found = [s for s in states(pack.media, [e["start"] for e in clicks if e["conf"] >= UNSURE or e["data"]["heard"]], of("pointer")) if is_page(s, of("shot"), of("text"))]
    if not found:
        raise SystemExit("No slide and no screen stands still in this video. For pictures of its shots: pavfmt look VIDEO 6.75 --save FOLDER")
    files = save_frames(pack, [s.frame for s in found], folder)
    turns = sorted((a, n) for n, s in enumerate(found, 1) for a, _ in s.shown)
    length = pack.timeline["source"]["duration"]
    out = [f"# {pack.timeline['source']['file']}: {many(len(found), 'step')}", f"Each slide or state of the screen once, when it was complete. “ ” quotes the video. Pictures in {folder.as_posix()}"]
    before: set[str] = set()
    for n, (s, (path, seen, _)) in enumerate(zip(found, files), 1):
        end = lambda a: min((t for t, _ in turns if t > a), default=length)
        times = [(a, end(a)) for a, _ in s.shown]
        on = printed(of("text"), seen)
        on.sort(key=lambda t: (round(t["data"]["box"][1] / 20), t["data"]["box"][0]))
        title = max(on, key=lambda t: t["data"].get("height", 0), default=None)
        out.append(f"\n## {n} · {' and again '.join(f'{clock(a)}-{clock(b)}{on_clock(a)}' for a, b in times)}" + (f" · “{title['data']['text']}”" if title else ""))
        out.append(f"![]({path.name})")
        words = [t["data"]["text"] for t in on if t is not title]
        new = [w for w in words if w not in before]
        if new:
            out.append(f"- {'also on it' if before & set(words) else 'on it'}: {shortened(new)}")
        before = set(words) | ({title["data"]["text"]} if title else set())
        said = [e["data"]["text"] for a, b in times for e in of("speech") if a <= (e["start"] + min(e["end"], e["start"] + 1500)) / 2 < b]
        if said:
            out.append(f"- said: “{' '.join(said)}”")
        done = [f"{clock(e['start'])} {tell(e)}" for a, b in times for e in clicks if a <= e["start"] < b + 50]
        done += [f"{clock(t['start'])} types “{t['data']['text']}”" for a, b in times for t in of("text") if t["data"].get("enter") == "type" and a <= t["start"] < b]
        if done:
            out.append("- done: " + " · ".join(sorted(done, key=lambda d: float(d.split()[0]))))
    text = "\n".join(out) + "\n"
    (folder / "steps.md").write_text(text, "utf-8", newline="\n")
    if len(text) > LIMIT:
        heads = [line.removeprefix("## ") for line in out if line.startswith("\n## ")]
        text = "\n".join([*out[:2], f"The words are in {(folder / 'steps.md').as_posix()}.", *(h.strip() for h in heads)])
    return text


def is_page(state: State, shots: list[dict], texts: list[dict]) -> bool:
    """A slide or a screen, and not a room in which little moves."""
    at = state.shown[-1][1]
    shot = next((s["data"] for s in shots if s["start"] <= at < s["end"]), {})
    return shot.get("made") in ("graphics", "page") or len(printed(texts, at)) > 1


def printed(texts: list[dict], ms: float) -> list[dict]:
    """The texts that belong to the page shown at a time."""
    return [t for t in texts if t["start"] <= ms + 50 and t["end"] > ms - 50 and t["data"].get("role") not in ("scene", "caption", "mark")]


def shortened(words: list[str], most: int = 700) -> str:
    found, room = [], most
    for w in words:
        room -= len(w) + 7
        if room < 0:
            found.append(f"and {len(words) - len(found)} more")
            break
        found.append(f"“{w}”")
    return " / ".join(found)
