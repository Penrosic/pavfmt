"""Looking and listening closer: cuts pictures and sound from the original video, on request."""

from __future__ import annotations

import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .brief import clock, shots_of
from .notes import at, inside, when
from .pack import Pack
from .sheets import INK, TILE, Cell, Track, capacity, fits, frame_at, full, pages, save, shape_for, sheet, shrink, sound_picture, strip_times, write

SHEETS = 4  # the most one `look` may write


def crop(image: np.ndarray, box: list[int] | None) -> np.ndarray:
    if not box:
        return image
    x, y, w, h = box
    part = image[max(0, y) : y + h, max(0, x) : x + w]
    if not part.size:
        raise SystemExit(f"The box {','.join(map(str, box))} lies outside the {image.shape[1]}x{image.shape[0]} picture.")
    return part


def enlarge(image: np.ndarray) -> np.ndarray:
    """Small crops grow by a whole number, smoothly, until they are easy to read."""
    h, w = image.shape[:2]
    times = 1
    while times < 8 and w * (times + 1) <= 1400 and h * (times + 1) <= 1400:
        times += 1
    return cv2.resize(image, None, fx=times, fy=times, interpolation=cv2.INTER_CUBIC) if times > 1 else image


def shot_of(pack: Pack, ms: float) -> tuple[int, bool]:
    """Number of the shot on screen, and whether this is its first frame."""
    shots = shots_of(pack.timeline)
    k = max((i for i, s in enumerate(shots) if s["start"] <= ms + 0.5), default=0)
    return shots[k]["data"].get("n", k + 1), k > 0 and abs(shots[k]["start"] - ms) < 1


def look(pack: Pack, given: str, box: list[int] | None = None, every: bool = False, fps: float | None = None, diff: bool = False) -> str:
    media = pack.media
    tail = "_" + "-".join(map(str, box)) if box else ""
    if diff or "-" not in given:
        points = [inside(pack, *when(t))[0] for t in given.split(",")]
        picks = {frame_at(media, ms): ms for ms in points}
        frames = {f.index: f for f in media.frames(max(0, min(points) - 1000), max(points) + 1000, pick=set(picks))}
        if diff:
            if len(frames) != 2:
                raise SystemExit("--diff needs two times that show different frames, such as 6.70,6.77.")
            a, b = (frames[i] for i in sorted(frames))
            name = f"look/{clock(a.ms)}_{clock(b.ms)}_diff{tail}.webp"
            cost = save(change(a, b, box), pack.folder / name)
            return f"{pack.folder / name} · {cost:,} tokens · {clock(a.ms)}, {clock(b.ms)}, then what changed: red got brighter, blue got darker"
        lines = []
        for i, asked in sorted(picks.items()):
            f = frames[i]
            image = enlarge(crop(f.image, box)) if box else f.image
            name = f"look/{clock(f.ms)}{tail}.webp"
            cost = save(full(image), pack.folder / name, sharp=bool(box))
            moved = "" if abs(f.ms - asked) < 6 else f" (asked {clock(asked)})"
            lines.append(f"{pack.folder / name} · {cost:,} tokens · frame {f.index} at {clock(f.ms)}{moved}")
        return "\n".join(lines)
    return stretch(pack, *inside(pack, *when(given)), given, box, every, fps, tail)


def stretch(pack: Pack, start: float, end: float, given: str, box, every: bool, fps: float | None, tail: str) -> str:
    media = pack.media
    shape = box[2:] if box else (media.width, media.height)
    ratio = shape[0] / shape[1]
    first, last = frame_at(media, start), max(frame_at(media, start), int(np.searchsorted(media.times, end - 0.5)) - 1)
    chosen = list(range(first, last + 1))
    if fps:
        chosen = sorted({frame_at(media, ms) for ms in np.arange(media.times[first], end - 0.5, 1000 / fps)})
    elif not every and len(chosen) > 12:
        chosen = [chosen[round(i)] for i in np.linspace(0, len(chosen) - 1, 12)]
    most = SHEETS * capacity(ratio)
    if len(chosen) > most:
        raise SystemExit(f"{len(chosen)} frames are too many. Ask for at most {most}: {most / media.fps:.1f} s with --every, or a lower --fps.")
    per = min(len(chosen), capacity(ratio))
    w, h, cols = shape_for(per, ratio, lane=False)
    cells = []
    for f in media.frames(max(0, start - 1000), end + 1000, pick=set(chosen)):
        number, fresh = shot_of(pack, f.ms)
        part = crop(f.image, box)
        cells.append(Cell(f.ms, shrink(enlarge(part) if box else part, w - 2, h).copy(), number, fresh))
    lines = []
    for n, page in enumerate(pages(cells, per)):
        kind = "every" if every else f"{fps:g}fps" if fps else "some"
        name = f"look/{clock(start)}-{clock(end)}_{kind}{tail}{f'_{n + 1}' if len(cells) > per else ''}.webp"
        cost = save(sheet(page, w, h, cols), pack.folder / name, sharp=bool(box))
        lines.append(f"{pack.folder / name} · {cost:,} tokens · {len(page)} frames, {clock(page[0].ms)} to {clock(page[-1].ms)}")
    skipped = last - first + 1 - len(chosen)
    return "\n".join(lines) + (f"\n{skipped} frames between them are not shown. Add --every for all." if skipped and not fps else "")


def change(a, b, box) -> Image.Image:
    """Both frames and the signed change between them, eight times stronger."""
    one, two = (enlarge(crop(f.image, box)) for f in (a, b))
    gap = cv2.cvtColor(two, cv2.COLOR_RGB2GRAY).astype(np.float32) - cv2.cvtColor(one, cv2.COLOR_RGB2GRAY)
    push = np.clip(np.abs(gap) * 8, 0, 255).astype(np.uint8)
    back = (cv2.cvtColor(one, cv2.COLOR_RGB2GRAY) // 5)[..., None].repeat(3, 2)
    back[..., 0] = np.maximum(back[..., 0], np.where(gap > 0, push, 0))
    back[..., 2] = np.maximum(back[..., 2], np.where(gap < 0, push, 0))
    h, w = one.shape[:2]
    scale = 1.0
    while not fits(3 * round(w * scale), round(h * scale) + TILE):
        scale -= 0.01
    w, h = round(w * scale), round(h * scale)
    page = Image.new("RGB", (3 * w, h + TILE))
    draw = ImageDraw.Draw(page)
    for i, (image, label) in enumerate(((one, clock(a.ms)), (two, clock(b.ms)), (back, "red brighter, blue darker"))):
        page.paste(Image.fromarray(shrink(image, w - 2, h)), (i * w, TILE))
        write(draw, (i * w + 6, 3), label, 19, INK)
    return page


def listen(pack: Pack, given: str) -> str:
    start, end = inside(pack, *when(given))
    media = pack.media
    if not media.has_audio:
        raise SystemExit("The video has no sound track.")
    if end - start < 200:
        raise SystemExit("Give a range of at least 0.2 s, such as 6-9.")
    if end - start > 60_000:
        raise SystemExit("At most 60 s at a time.")
    before = min(start, 200)  # the spectrogram's first window reaches back
    stereo = media.audio(48000, 2, start - before, end + 200)
    ratio = media.width / media.height
    wanted = {frame_at(media, ms): ms for ms in strip_times(ratio, start, end)}
    small = max(64, round(3 * TILE * ratio))
    frames = {wanted[f.index]: f.image for f in media.frames(max(0, start - 1000), end + 1000, width=small, pick=set(wanted))}
    track = Track(pack.timeline, stereo.mean(1), 48000, start - before)
    name = f"look/sound_{clock(start)}-{clock(end)}"
    cost = save(sound_picture(track, start, end, frames), pack.folder / f"{name}.webp")
    clip = np.clip(stereo[round(before * 48) : round((before + end - start) * 48)] * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(pack.folder / f"{name}.wav"), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(48000)
        f.writeframes(clip.tobytes())
    heard = [line for line in at(pack, given).splitlines() if " picture: " not in line and " text: " not in line and "beat" not in line]
    return f"{pack.folder / name}.webp · {cost:,} tokens\n{pack.folder / name}.wav · for a reader that can hear\n" + "\n".join(heard[:80])
