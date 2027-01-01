"""Where a picture comes in a video: a screenshot, a part of one, a frame that somebody sent on.

All frames are compared small, then the likeliest ones larger, by the whole and by the detail alone: two skies are alike, their detail is not.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .brief import clock, many, shots_of
from .library import path
from .pack import Pack
from .times import on_clock

FILE = "frames.npz"
SHORT = 54  # short side of the frames that are kept, as in `scan`
GAP = 95  # ms from one kept frame to the next at least
MOST = 40_000  # frames kept of one video
CHANGED, CUT = 1.5, 12  # mean change, of 255: a frame worth keeping, and a cut, which is kept however soon it comes
PARTS = (1, 0.94, 0.88, 0.82, 0.76, 0.7, 0.64, 0.58, 0.52)  # shares of the frame's side that a picture may show
PLAIN = 12  # a picture with less contrast is like any other
TRIED = 8  # frames looked at larger
SAME = 0.8  # likeness from which it is the same picture. Strangers stay below
CLEAR = 0.9  # below it may also be a picture made alike, such as another slide of the same talk


def keep(folder: Path, ms: np.ndarray, frames: np.ndarray, start: float = 0, end: float = math.inf) -> None:
    """Save the frames of a stretch that differ from the one before, grey and small, for searches to come."""
    first = max(0, int(np.searchsorted(ms, start + 0.01, "right")) - 1)
    last = max(first + 1, int(np.searchsorted(ms, end)))
    ms, frames = ms[first:last], frames[first:last]
    at = chosen(ms, frames)
    n, (h, w) = len(at), frames.shape[1:]
    across = min(n, 16383 // w)
    sheet = np.zeros((h * math.ceil(n / across), w * across), np.uint8)
    for k, i in enumerate(at):
        y, x = k // across * h, k % across * w
        sheet[y : y + h, x : x + w] = frames[i]
    np.savez(folder / FILE, ms=ms[at], size=(h, w), sheet=cv2.imencode(".webp", sheet, [cv2.IMWRITE_WEBP_QUALITY, 80])[1])


def chosen(ms: np.ndarray, frames: np.ndarray) -> list[int]:
    apart = lambda i, j: cv2.mean(cv2.absdiff(frames[i], frames[j]))[0]
    gap, at, before = max(GAP, (ms[-1] - ms[0]) / MOST), [0], 0.0
    for i in range(1, len(ms)):
        step = apart(i, i - 1)
        if step > CUT > 2 * before or ms[i] - ms[at[-1]] >= gap and apart(i, at[-1]) > CHANGED:
            at.append(i)
        before = step
    return at


def kept(folder: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Times and frames as they were saved."""
    try:
        found = np.load(folder / FILE)
        (h, w), sheet = found["size"], cv2.imdecode(found["sheet"], cv2.IMREAD_GRAYSCALE)
        cells = sheet.reshape(sheet.shape[0] // h, h, sheet.shape[1] // w, w).swapaxes(1, 2).reshape(-1, h, w)
        return found["ms"], cells[: len(found["ms"])]
    except (OSError, ValueError, KeyError, AttributeError):
        return None


def frames_of(pack: Pack) -> tuple[np.ndarray, np.ndarray] | None:
    """The same from the video itself where a pack from before has none, or nothing when there is no picture to be had."""
    if found := kept(pack.folder):
        return found
    try:
        media = pack.media
        if not media.has_picture:
            return None
        width = max(8, round(media.width * SHORT / min(media.width, media.height)))
        seen = [(f.ms, f.image) for f in media.frames(width=width, fmt="gray")]
    except (SystemExit, OSError, ValueError) as problem:
        print(f"{pack.folder.name}: {problem}", file=sys.stderr)
        return None
    ms, frames = np.array([at for at, _ in seen]), np.stack([image for _, image in seen])
    at = chosen(ms, frames)
    return ms[at], frames[at]


def opened(file: str) -> list[np.ndarray]:
    """The picture in grey, and the same without what is plain around it: that may be the bars of a player, or the margin of a slide."""
    try:
        with Image.open(file) as image:
            grey = np.asarray(ImageOps.exif_transpose(image).convert("RGB").convert("L"))
    except (OSError, ValueError, Image.DecompressionBombError):
        raise SystemExit(f"{file} cannot be read as a picture." if Path(file).is_file() else f"There is no file {file}.") from None
    small = min(1, 400 / max(grey.shape))
    grey = cv2.resize(grey, None, fx=small, fy=small, interpolation=cv2.INTER_AREA) if small < 1 else grey
    if grey.std() < PLAIN or min(grey.shape) < 24:
        raise SystemExit(f"{Path(file).name} is almost one colour, or very small: it would be like too many frames.")
    bare, bar = grey, float(grey[0, 0])
    for _ in range(4):  # top and bottom, then the sides, and both again
        lively = np.flatnonzero((bare.std(1) > PLAIN / 2) | (np.abs(bare.mean(1) - bar) > PLAIN))
        bare = (bare[lively[0] : lively[-1] + 1] if len(lively) else bare).T
    return [grey] if bare.size > 0.97 * grey.size or min(bare.shape) < 24 else [grey, bare]


def fitted(picture: np.ndarray, part: float, w: int, h: int) -> np.ndarray | None:
    """The picture as large as that part of a frame."""
    ratio = picture.shape[0] / picture.shape[1]
    wide = w * part if ratio <= h / w else h * part / ratio
    size = round(wide), round(wide * ratio)
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA) if min(size) >= 6 and size[0] <= w and size[1] <= h else None


def match(image: np.ndarray, part: np.ndarray) -> np.ndarray:
    return np.nan_to_num(cv2.matchTemplate(image, part, cv2.TM_CCOEFF_NORMED), nan=-1, posinf=-1, neginf=-1)


def detail(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    return cv2.GaussianBlur(image, (0, 0), 0.7) - cv2.GaussianBlur(image, (0, 0), 3)


def roughly(picture: np.ndarray, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How alike every frame is at half its size, and which part of it the picture shows best. All frames lie below each other, so that one call compares them all."""
    small = np.stack([cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for f in frames])
    n, h, w = small.shape
    best, part = np.full(n, -1.0), np.ones(n)
    for share in PARTS:
        if (one := fitted(picture, share, w, h)) is None or one.std() < 5:
            continue
        rows = match(small.reshape(n * h, w), one).max(1)
        rows = np.append(rows, np.full(n * h - len(rows), -1.0)).reshape(n, h)[:, : h - len(one) + 1].max(1)
        part[rows > best] = share
        best = np.maximum(best, rows)
    return best, part


def closely(picture: np.ndarray, frame: np.ndarray, part: float) -> float:
    """How alike they are, 0 to 1, by the whole or by the detail, whichever is less so."""
    h, w = frame.shape
    found, fine = (0.0, 0.0), detail(frame)
    for share in np.arange(part - 0.06, min(part + 0.06, 1) + 0.001, 0.015):
        if (one := fitted(picture, share, w, h)) is None:
            continue
        _, whole, _, (x, y) = cv2.minMaxLoc(match(frame, one))
        near = fine[max(0, y - 1) : y + len(one) + 1, max(0, x - 1) : x + one.shape[1] + 1]
        found = max(found, (whole, float(match(near, detail(one)).max())), key=sum)
    return max(0.0, min(found))


def spots(picture: np.ndarray, ms: np.ndarray, frames: np.ndarray, end: float) -> list[tuple[float, float, float]]:
    """Likeness, start and end of each time the picture comes, or of the one time it is nearest to."""
    rough, part = roughly(picture, frames)
    until = np.append(ms[1:], end)
    found: list[tuple[float, float, float]] = []
    taken = np.zeros(len(ms), bool)
    for _ in range(TRIED):
        i = int(np.where(taken, -1, rough).argmax())
        if taken[i] or rough[i] < 0.5:
            break
        alike = rough > rough[i] - 0.03  # as long as it stays like that
        a = b = i
        while a > 0 and alike[a - 1] and not taken[a - 1]:
            a -= 1
        while b + 1 < len(ms) and alike[b + 1] and not taken[b + 1]:
            b += 1
        taken[a : b + 1] = True
        found.append((closely(picture, frames[i], part[i]), float(ms[a]), float(until[b])))
    found.sort(key=lambda f: -f[0])
    return [f for f in found if f[0] >= SAME] or found[:1]


def search(packs: list[Pack], file: str, start: float, end: float, most: int) -> str:
    """When a picture comes, in one video or in many, best first."""
    pictures, name = opened(file), Path(file).name
    rows, searched = [], 0
    for pack in packs:
        if not (seen := frames_of(pack)):
            continue
        searched += 1
        found: list[tuple[float, float, float]] = []
        source = pack.timeline["source"]
        for picture in pictures:
            found = max(found, [f for f in spots(picture, *seen, source.get("part", [0, source["duration"]])[1]) if f[1] <= end and f[2] > start], key=lambda f: f[:1])
            if found and found[0][0] >= CLEAR:
                break
        rows += [(*f, pack) for f in found]
    rows.sort(key=lambda r: -r[0])
    sure = [r for r in rows if r[0] >= SAME]
    if sure:
        videos = len({id(r[3]) for r in sure})
        told = [f"{name} comes {'once' if len(sure) == 1 else f'{len(sure)} times'}, in {videos} of {many(searched, 'video')}{', best first' if len(sure) > 1 else ''}."]
        told += [line for n, r in enumerate(sure[:most], 1) for line in told_of(f"{n}. ", *r)]
        return "\n".join(told + ([f"and {len(sure) - most} more: --max {len(sure)}"] if len(sure) > most else []))
    told = [f"{name} was not found in {many(searched, 'video')}."]
    told += ["Nearest, and most likely another picture:", *told_of("- ", *rows[0])] if rows else []
    return "\n".join([*told, "A part of less than half the width, a photo of a screen and a picture with much written or drawn over it can be missed."])


def told_of(mark: str, likeness: float, start: float, end: float, pack: Pack) -> list[str]:
    shots = shots_of(pack.timeline)
    shot = max((s for s in shots if s["start"] <= start + 50), key=lambda s: s["start"], default=shots[0])["id"]
    return [
        f"{mark}{pack.timeline['source']['file']} {clock(start)}-{clock(end)}{on_clock(start)} in {shot}, likeness {likeness:.2f}" + (", perhaps only made alike" if SAME <= likeness < CLEAR else ""),
        f"   pavfmt look {path(pack.folder)} {clock((start + end) / 2)}",
    ]
