"""Every state of a screen and every slide once, with what was said and done meanwhile: half a guide, or the slides of a talk."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .brief import LIMIT, UNSURE, clock, many, tell
from .film import free, new
from .pack import write
from .times import on_clock

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from .media import Media
    from .pack import Pack

RATE = 10  # looks a second
REST = 400  # ms without a change make a state
SIDE = 540  # short side at which two states are compared
CELL = 12  # px there
LIVELY = 0.45  # share of the half seconds in which a cell changes that shows a person or a film and not a page
STIRS = 0.2  # and of those around it, such as his arms
PASSES = 800  # ms. A whole page that stands still for less only runs past while somebody scrolls
CROWD = 0.25  # share of the picture that changes at once when a page is scrolled or goes: that shows nobody who lives in it
BUTTON = 0.02  # of the picture, what may light up under the pointer
SPECK = 2  # cells that may change while a page stands still: a letter that is typed, a mark that blinks
AROUND = 2500  # ms to either side in which that is counted
EVEN = 0.6  # of the cells of a page that are nearly of one grey are so to the last bit. In a filmed picture it is about a third
GAP = 1500  # ms without a state that are told
SHEET = 12  # pictures on a sheet of all
PAGE = 0.35  # share of the picture that has to stand still to be a page


# what programs write when something went wrong, in the languages most of them speak
MESSAGE = 120  # letters a message of a fault has at most
FAULT = re.compile(
    r"\b(?:errors?|failed|failure|cannot|can'?t|could ?n[o']t|unable|invalid|denied|forbidden|not found|crash(?:ed)?|exception|timed? ?out|went wrong|unexpected|no (?:network|connection)|offline"
    r"|fehler|fehlgeschlagen|ungültig|nicht (?:gefunden|möglich|verfügbar)|verweigert|erreur|échec|échoué|impossible|introuvable|refusé|erro|falló|falha|fallo|no se (?:puede|pudo)|inválid[oa]|denegado|errore|impossibile|fout|mislukt|błąd|hata"
    r"|ошибк[аи]|не удалось|невозможно)\b|त्रुटि|विफल|错误|錯誤|失败|失敗|无法|無法|エラー|できません|오류|실패|خطأ",
    re.I,
)


@dataclass
class State:
    """A picture that stands still for a while."""

    image: np.ndarray  # as it was last seen, grey
    skip: np.ndarray  # cells that say nothing: somebody who talks
    frame: int
    shown: list[list[float]] = field(default_factory=list)  # from and to, ms, each time it is on screen
    pointer: np.ndarray | bool = False  # cells it covers
    before: list[State] = field(default_factory=list)  # as it was before more came onto it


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
    """Which cells show something that hardly ever rests, for every look at one shot: where something changes most of the time, and all that stirs now and then around it."""
    half = RATE // 2
    changed = changed & (changed.mean((1, 2)) < CROWD)[:, None, None]
    active = np.array([changed[i : i + half].any(0) for i in range(0, len(changed), half)])  # every half second
    reach, whole = round(2 * AROUND / 1000), active.mean(0) if len(active) > 16 else np.zeros(changed.shape[1:])
    found = np.zeros(active.shape, np.uint8)
    for n in range(len(active)):
        near = active[max(0, n - reach) : n + reach + 1].mean(0)
        core, stirs = (near > LIVELY) | (whole > LIVELY), (near > STIRS) | (whole > STIRS)
        _, parts = cv2.connectedComponents(cv2.dilate(stirs.astype(np.uint8), np.ones((3, 3), np.uint8)))
        found[n] = np.isin(parts, np.unique(parts[core])) & (parts > 0)
    return found[np.arange(len(changed)) // half] > 0


def resting(changed: np.ndarray, alive: np.ndarray) -> list[tuple[int, int]]:
    """Stretches of looks at one shot, first and last, in which a page stands still."""
    still = ((changed & ~alive).sum((1, 2)) <= SPECK) & ((~alive).mean((1, 2)) > PAGE)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], still.astype(np.int8), [0]])))
    return [(max(0, a - 1), b - 1) for a, b in zip(edges[::2], edges[1::2]) if b - a >= round(REST * RATE / 1000) - 1]


def differences(one: State, two: State) -> np.ndarray:
    """The cells in which two pictures differ: not where one is only sharper, and not what lights up under the pointer, such as a button, or stirs beside somebody who talks."""
    soft = (cv2.GaussianBlur(s.image, (0, 0), 2) for s in (one, two))  # film is drawn more sharply at times, and that moves no light
    differs = (cells(cv2.absdiff(*soft)) > 2) & ~one.skip & ~two.skip
    if (pointed := one.pointer | two.pointer | one.skip | two.skip).any() and differs.any():
        _, parts = cv2.connectedComponents((differs | pointed).astype(np.uint8))
        for part in np.unique(parts[pointed]):
            if (here := differs & (parts == part)).mean() < BUTTON:
                differs &= ~here
    return differs


def relation(one: State, two: State) -> str:
    """Whether the second picture is the `same`, has `more` on it, `less`, or is another."""
    differs = differences(one, two)
    if not differs.any():
        return "same"
    where = cv2.resize(differs.astype(np.uint8), None, fx=CELL, fy=CELL, interpolation=cv2.INTER_NEAREST) > 0
    a, b = (s.image[: where.shape[0], : where.shape[1]] for s in (one, two))
    gone = cv2.absdiff(a, b) > 25
    ink = [cv2.morphologyEx(x, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 40 for x in (a, b)]
    stroked = cv2.resize((ink[0] | ink[1]).astype(np.uint8) * 255, differs.shape[::-1], interpolation=cv2.INTER_AREA) > 0
    if (differs & ~stroked).mean() > CROWD:
        return "other"  # the ground is another one, as in a filmed shot after a slide, which has few strokes to compare
    lost, new = ((i & gone & where).sum() for i in ink)
    if lost < 0.05 * new:
        return "more"
    return "less" if new < 0.05 * lost else "other"


def moved(one: State, two: State) -> tuple[str, float]:
    """The same for a page that was scrolled or enlarged in between: `less` when the second picture shows little that the first does not. And what share of it is new."""
    a, b = one.image, two.image
    where = differences(one, two)
    if where.mean() < 0.1:  # other words in the same place
        return "other", 1
    where = cv2.resize(cv2.dilate(where.astype(np.uint8), np.ones((3, 3), np.uint8)), b.shape[::-1], interpolation=cv2.INTER_NEAREST)
    finder = cv2.SIFT_create(1500)
    (at, old), (to, new) = (finder.detectAndCompute(x, where) for x in (a, b))
    if min(len(at), len(to)) < 20:  # a plain sky has nothing to follow, and the matcher fails on an empty list
        return "other", 1
    pairs = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(old, new)
    if len(pairs) < 20:
        return "other", 1
    way, fits = cv2.estimateAffinePartial2D(np.float32([at[p.queryIdx].pt for p in pairs]), np.float32([to[p.trainIdx].pt for p in pairs]), ransacReprojThreshold=2)
    if way is None or fits.sum() < max(20, 0.3 * len(pairs)) or np.abs(way - np.eye(2, 3)).max() < 3 and abs(np.hypot(*way[:, 0]) - 1) < 0.01:
        return "other", 1  # or it stands where it stood, and something lies over it
    size = b.shape[::-1]
    carried, there = cv2.warpAffine(a, way, size), cv2.warpAffine(where, way, size, flags=cv2.INTER_NEAREST) & where
    left = cv2.warpAffine(where, cv2.invertAffineTransform(way), size, flags=cv2.INTER_NEAREST) & where
    ink = (cv2.morphologyEx(carried, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 40) & (there > 0)
    low, high = cv2.erode(b, np.ones((5, 5), np.uint8)), cv2.dilate(b, np.ones((5, 5), np.uint8))  # half a pixel off is no other letter
    if not ink.any() or ((carried < low.astype(int) - 40) | (carried > high.astype(int) + 40))[ink].mean() > 0.1:
        return "other", 1
    if left.sum() > 0.95 * where.sum() > there.sum():
        return "more", 1
    fresh = 1 - float(there.sum() / where.sum())
    return "less" if fresh < 0.5 else "other", fresh


def states(media: Media, clicks: list[float], pointers: list[dict], cuts: list[float] = ()) -> list[State]:
    """Every picture that stands still, once. One that fills line by line is one, and so is one that comes back. What lies over it for a while is one of its own."""
    frames, changed = looks(media)
    at = media.times[frames]
    edges = sorted({0, *np.searchsorted(at, np.array(cuts) - 1).tolist(), len(frames)})
    alive, spans = np.zeros(changed.shape, bool), []
    for first, stop in zip(edges, edges[1:]):
        alive[first:stop] = lively(changed[first:stop])
        rests = resting(changed[first:stop], alive[first:stop])
        calm = np.median(changed[max(first, stop - RATE) : stop].mean((1, 2))) < CROWD / 2
        if not rests and stop - first > REST * RATE / 1000 and calm and (~alive[stop - 1]).mean() > PAGE:  # it was never still, such as a page that loads until the next cut
            rests = [(stop - first - 1, stop - first - 1)]
        for a, b in rests:  # a click parts two states, however little it changes
            inside = [k for k in range(a + 1, b) if any(at[first + k] <= c < at[first + k + 1] for c in clicks)]
            spans += [(first + x, first + y) for x, y in zip([a, *inside], [*inside, b])]
    images = {f.index: f.image for f in media.frames(pick={int(frames[b]) for _, b in spans}, fmt="gray", width=_width(media))}
    found: list[State] = []
    last = before = rest = None  # the state that is on, the picture it showed last, and one that shows more of a scrolled page than is kept so far
    for a, b in spans:
        if (image := images.get(int(frames[b]))) is None:
            continue
        start, end = float(at[a]), float(at[b])
        now = State(image, alive[b], int(frames[b]), [[start, end]], hidden(pointers, end, alive[b].shape, image.shape[0] / media.height))
        clicked = last and any(last.shown[-1][1] - 500 < c < start + 100 for c in clicks)
        known, earlier = relation(last, now) if last else "other", None
        if known == "less":
            earlier = next((s for s in last.before if relation(s, now) == "same"), None)
        elif known == "more" and clicked and differences(last, now).mean() > BUTTON:
            known = "other"  # what a click opens is a step of its own, but not a field that was filled in
        elif known == "more" and differences(last, now).mean() > BUTTON / 4:  # less, such as the address of a link, comes and goes and is no state of its own
            last.before.append(State(last.image, last.skip, last.frame, [[*last.shown[-1]]], last.pointer))
        elif known == "other" and last:  # a page that was scrolled or enlarged is the same until something else comes onto it
            since = relation(before, now)
            if since == "same":
                known = "less"
            elif not (since == "more" and clicked or since == "other" and moved(before, now)[0] == "other"):
                known, fresh = moved(last, now)
                rest = State(now.image, now.skip, now.frame, [[start, end]], now.pointer) if known == "less" and fresh > 0.3 and end - start > PASSES else None
        before = now
        if known == "other" and last and not clicked and end - start < PASSES and b + 1 not in edges and differences(last, now).mean() > CROWD:
            continue  # a page that only runs past
        if earlier:  # what came onto it is gone again
            over = State(last.image, last.skip, last.frame, [[earlier.shown[-1][1], last.shown[-1][1]]], last.pointer)
            last.shown[-1][1] = earlier.shown[-1][1]
            last.image, last.skip, last.frame, last.pointer, last.before = earlier.image, earlier.skip, earlier.frame, earlier.pointer, []
            last.shown.append([start, end])
            found.append(over)
        elif known != "other":
            last.shown[-1][1] = end
            if known == "more" or known == "same" and not clicked:  # the latest of two that are the same: on it the pointer is where it will click
                last.image, last.skip, last.frame, last.pointer = now.image, now.skip, now.frame, now.pointer
        elif back := next((s for s in found if relation(s, now) in ("same", "less")), None):
            back.shown.append([start, end])
            last = back
        else:
            found += [rest] if rest else []  # where the scrolling ended
            found.append(last := now)
            rest = None
    found += [rest] if rest else []
    return sorted(found, key=lambda s: s.shown[0][0])


def hidden(pointers: list[dict], ms: float, shape: tuple[int, int], ratio: float) -> np.ndarray:
    """The cells the pointer covers at a time."""
    found = np.zeros(shape, bool)
    for e in pointers:
        if e["start"] - 200 <= ms <= e["end"] + 200:
            x, y = (v * ratio / CELL for v in e["data"]["place"])
            found[max(0, int(y - 1.5)) : int(y + 4), max(0, int(x - 1.5)) : int(x + 4)] = True
    return found


def steps(pack: Pack, folder: Path, paper: Path | None = None) -> str:
    """Write the pictures and `steps.md` beside them, and `paper`, all pictures as one PDF. What is printed is the same text."""
    from .look import save_frames

    pack.need_picture("What is said, as text: pavfmt captions FILE --as txt")
    ours = folder == pack.folder / "steps"
    for file in (folder / "steps.md", *folder.glob("steps.webp"), *folder.glob("steps-[0-9]*.webp"), *folder.glob("*_click.png")):
        free(file, pack.folder, ours)
    place = lambda file: new(file, (file.suffix,), pack.folder, ours)
    of = lambda *kinds: [e for e in pack.timeline["events"] if e["kind"] in kinds]
    clicks, media = of("click"), pack.media
    found = [s for s in states(media, [e["start"] for e in clicks if e["conf"] >= UNSURE or e["data"]["heard"]], of("pointer"), [e["start"] for e in of("shot")]) if is_page(s, of("shot"), of("text"))]
    if not found:
        raise SystemExit("No slide and no screen stands still in this video. For pictures of its shots: pavfmt look VIDEO 6.75 --save FOLDER")
    files = save_frames(pack, [s.frame for s in found], folder)
    turns = sorted((a, b, n) for n, s in enumerate(found) for a, b in s.shown)
    length = pack.timeline["source"]["duration"]
    follows = [a for a, *_ in turns[1:]] + [length]
    shown = {n: [] for n in range(len(found))}  # from and to of each, up to the next one where that follows soon
    gaps = [(0, turns[0][0])] if turns[0][0] > GAP else []
    for (a, b, n), after in zip(turns, follows):
        shown[n].append((a, after if after - b < GAP else b))
        gaps += [(b, after)] if after - b >= GAP else []
    out = [f"# {pack.timeline['source']['file']}: {many(len(found), 'step')}", f"Each slide or state of the screen once, when it was complete. “ ” quotes the video as a machine read it. Pictures in {folder.as_posix()}"]
    before: set[str] = set()
    for n, (s, (path, seen, _)) in enumerate(zip(found, files)):
        times = shown[n]
        on = printed(of("text"), seen)
        on.sort(key=lambda t: (round(t["data"]["box"][1] / 20), t["data"]["box"][0]))
        title = heading(on, before, s.skip, media.width / s.image.shape[1])
        out.append(f"\n## {n + 1} · {' and again '.join(f'{clock(a)}-{clock(b)}{on_clock(a)}' for a, b in times)}" + (f" · “{title['data']['text']}”" if title else ""))
        out.append(f"![]({path.name})")
        words = [t["data"]["text"] for t in on if t is not title]
        added = [w for w in words if w not in before]
        if added:
            out.append(f"- {'also on it' if before & set(words) else 'on it'}: {shortened(added)}")
        before = set(words) | ({title["data"]["text"]} if title else set())
        said = [e["data"]["text"] for a, b in times for e in of("speech") if a <= (e["start"] + min(e["end"], e["start"] + 1500)) / 2 < b]
        if said:
            out.append(f"- said: “{' '.join(said)}”")
        pressed = [e for a, b in times for e in clicks if (a + 50 if a > 50 else 0) <= e["start"] < b + 50]  # one that begins the next state was made on this one
        if pressed:
            out.append(f"- the same with a ring where it was clicked: {ringed(path, pressed, place).name}")
        done = [(e["start"], tell(e)) for e in pressed]
        done += [(t["start"], f"types “{t['data']['text']}”") for a, b in times for t in of("text") if t["data"].get("enter") == "type" and a <= t["start"] < b]
        if done:
            out.append("- done: " + " · ".join(f"{clock(ms)} {what}" for ms, what in sorted(done)))
    out.append("")
    if wrong := [t for t in of("text") if t["data"].get("role") not in ("scene", "caption") and message(t)]:
        shown_for = lambda t: f"{clock(t['start'])} for {(t['end'] - t['start']) / 1000:.1f} s"
        out.append(f"Looks like a message of a fault, first one first: {'; '.join(f'{shown_for(t)} “{message(t)}”' for t in wrong[:8])}" + f"; {len(wrong) - 8} more" * (len(wrong) > 8))
    if gaps:
        out.append(f"Not in these pictures, because nothing stood still: {', '.join(f'{clock(a)}-{clock(b)}' for a, b in gaps)}. To see it: pavfmt look VIDEO {clock(gaps[0][0])}-{clock(gaps[0][1])}")
    if not of("pointer"):
        out.append("No mouse pointer was found in it, so clicks are not known.")
    text = "\n".join(out).rstrip() + "\n"
    with place(folder / "steps.md") as part:
        write(part, text)
    if len(text) > LIMIT:
        heads = [line.removeprefix("\n## ") for line in out if line.startswith("\n## ")]
        text = "\n".join([*out[:2], f"The words are in {(folder / 'steps.md').as_posix()}.", *heads, *out[out.index("") + 1 :]]) + "\n"
    if paper:
        with new(paper, (".pdf",), pack.folder) as part:
            for n, (path, *_) in enumerate(files):
                with Image.open(path) as image:
                    image.convert("RGB").save(part, "PDF", append=n > 0, quality=92, resolution=image.width / 10)  # ten inches wide
        text = f"{text.rstrip()}\n\nAll of them in one file, a page each: {paper}\n"
    return "\n".join([text.rstrip(), "", "All of them, small. Open it before you answer:", *overview([path for path, *_ in files], folder, place)])


def message(text: dict) -> str | None:
    """Of a text of several lines the one that tells of a fault. A message is short: in an article such a word says nothing."""
    return next((line for line in text["data"]["text"].split(" / ") if len(line) <= MESSAGE and FAULT.search(line)), None)


def heading(on: list[dict], before: set[str], skip: np.ndarray, ratio: float) -> dict | None:
    """What a picture is called: the largest of the words that came with it, the upper one of two alike. Not what is printed on somebody or something that moves."""

    def names(t: dict) -> bool:
        (x, y, w, h), text = t["data"]["box"], t["data"]["text"]
        row, col = (min(int(v / ratio / CELL), side - 1) for v, side in zip((y + h / 2, x + w / 2), skip.shape))
        return t["conf"] >= 0.7 and sum(c.isalpha() for c in text) > max(2, len(text) / 2) and not skip[max(row, 0), max(col, 0)]

    fit = [t for t in on if names(t)]
    fit = [t for t in fit if t["data"]["text"] not in before] or fit
    tall = max((t["data"].get("height", 0) for t in fit), default=0)
    return min((t for t in fit if t["data"].get("height", 0) >= 0.85 * tall), key=lambda t: t["data"]["box"][1], default=None)


def ringed(path: Path, clicks: list[dict], place: Callable) -> Path:
    """A copy of a picture with a ring around each place that was clicked, with numbers where there are several."""
    from .sheets import write

    with Image.open(path) as picture:
        image = picture.convert("RGB")
    draw, size = ImageDraw.Draw(image), max(14, min(image.size) // 32)
    for n, e in enumerate(clicks, 1):
        x, y = e["data"]["place"]
        for wide, colour in ((size // 2, (255, 255, 255)), (size // 4, (230, 30, 40))):
            reach = size + wide / 2
            draw.ellipse((x - reach, y - reach, x + reach, y + reach), outline=colour, width=wide)
        if len(clicks) > 1:
            write(draw, (x + 1.6 * size, y - 1.6 * size), str(n), round(1.3 * size), (230, 30, 40))
    with place(path := path.with_name(f"{path.stem}_click.png")) as part:
        image.save(part)
    return path


def overview(files: list[Path], folder: Path, place: Callable) -> list[str]:
    """All pictures on a few sheets, to take in at once."""
    from .sheets import Cell, save, shape_for, sheet, shrink

    lines = []
    for k in range(0, len(files), SHEET):
        cells = []
        for n, path in enumerate(files[k : k + SHEET], k + 1):
            with Image.open(path) as picture:
                w, h, cols = shape_for(max(4, min(len(files), SHEET)), picture.width / picture.height)
                cells.append(Cell(float(path.stem.split("_")[1]) * 1000, shrink(np.asarray(picture.convert("RGB")), w - 2, h), 0, note=f"step {n}"))
        name = folder / f"steps{f'-{k // SHEET + 1}' if len(files) > SHEET else ''}.webp"
        with place(name) as part:
            lines.append(f"{name} · {save(sheet(cells, w, h, cols), part):,} tokens")
    return lines


def is_page(state: State, shots: list[dict], texts: list[dict]) -> bool:
    """A slide or a screen, and not a room in which little moves: what is even there is quite even, and not only nearly."""
    tall, wide = (v // CELL for v in state.image.shape)
    block = state.image[: tall * CELL, : wide * CELL].reshape(tall, CELL, wide, CELL)
    span = (block.max((1, 3)).astype(int) - block.min((1, 3)))[~state.skip]
    if (span <= 3).sum() < EVEN * max(1, (span <= 12).sum()):
        return False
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
