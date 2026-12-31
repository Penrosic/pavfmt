"""Looking and listening closer: cuts pictures and sound from the original video, on request."""

from __future__ import annotations

import hashlib
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .brief import clock, shots_of
from .notes import at, inside, when
from .pack import Pack
from .sheets import INK, TILE, Cell, Track, capacity, fits, frame_at, full, grid, save, shape_for, sheet, shrink, slot, sound_picture, strip_times, write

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
        points = [inside(pack, *when(t), picture=True)[0] for t in given.split(",")]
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
    return stretch(pack, [inside(pack, *when(g), picture=True) for g in given.split()], box, every, fps, tail)


def stretch(pack: Pack, spans: list[tuple[float, float]], box, every: bool, fps: float | None, tail: str) -> str:
    """Frames of one stretch as large as they fit, or of several on shared sheets, each beginning a new row."""
    media = pack.media
    shape = box[2:] if box else (media.width, media.height)
    ratio = shape[0] / shape[1]
    some = 12 if len(spans) == 1 else 6
    rows, skipped = [], 0
    for start, end in spans:
        first, last = frame_at(media, start), max(frame_at(media, start), int(np.searchsorted(media.times, end - 0.5)) - 1)
        chosen = list(range(first, last + 1))
        if fps:
            chosen = sorted({frame_at(media, ms) for ms in np.arange(media.times[first], end - 0.5, 1000 / fps)})
        elif not every and len(chosen) > some:
            chosen = [chosen[round(i)] for i in np.linspace(0, len(chosen) - 1, some)]
        rows.append(chosen)
        skipped += last - first + 1 - len(chosen)
    w, h, cols, per = layout([len(r) for r in rows], ratio, media.fps)
    wanted = {i for r in rows for i in r}
    seen = {}
    for a, b in reaches(spans):
        for f in media.frames(max(0, a - 1000), b + 1000, pick=wanted - set(seen)):
            part = crop(f.image, box)
            seen[f.index] = Cell(f.ms, shrink(enlarge(part) if box else part, w - 2, h).copy(), *shot_of(pack, f.ms))
    cells = [seen.get(i) for r in rows for i in r + [-1] * (-len(r) % cols if len(rows) > 1 else 0)]
    kind = "every" if every else f"{fps:g}fps" if fps else "some"
    name = f"look/{clock(spans[0][0])}-{clock(spans[-1][1])}_{kind}{tail}"
    if len(spans) > 1:
        name += f"_{len(spans)}parts-{hashlib.sha1(repr(spans).encode()).hexdigest()[:4]}"
    lines = []
    for n in range(0, len(cells), per):
        page = cells[n : n + per]
        shown = [c for c in page if c]
        file = pack.folder / f"{name}{f'_{n // per + 1}' if len(cells) > per else ''}.webp"
        cost = save(sheet(page, w, h, cols), file, sharp=bool(box))
        lines.append(f"{file} · {cost:,} tokens · {len(shown)} frames, {clock(shown[0].ms)} to {clock(shown[-1].ms)}")
    return "\n".join(lines) + (f"\n{skipped} frames between them are not shown. Add --every for all." if skipped and not fps else "")


def layout(counts: list[int], ratio: float, rate: float) -> tuple[int, int, int, int]:
    """Cell width and height, columns, and cells to a sheet."""
    if sum(counts) > SHEETS * capacity(ratio):
        most = SHEETS * capacity(ratio)
        raise SystemExit(f"{sum(counts)} frames are too many. Ask for at most {most}: {most / rate:.1f} s with --every, or a lower --fps.")
    if len(counts) == 1:
        per = min(counts[0], capacity(ratio))
        return *shape_for(per, ratio), per
    sheets = min(max(1, round(sum(counts) / 24)), SHEETS - 1)
    for area in (324, 256, 196, 144, 112, 84, 64, 46, 28):
        w, h = slot(ratio, area)
        cols = min(max(counts), grid(w, h + TILE)[0])
        rows = next(r for r in range(40, 0, -1) if r == 1 or fits(cols * w, r * (h + TILE)))
        if sum(-(-n // cols) for n in counts) <= rows * sheets:
            break
    return w, h, cols, cols * rows


def reaches(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Stretches worth decoding in one go: those less than two seconds apart."""
    found = []
    for a, b in sorted(spans):
        if found and a - found[-1][1] < 2000:
            found[-1] = found[-1][0], max(b, found[-1][1])
        else:
            found.append((a, b))
    return found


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


def listen(pack: Pack, given: str, number: int = 1) -> str:
    start, end = inside(pack, *when(given))
    media = pack.media
    if not media.has_audio:
        raise SystemExit("The video has no sound track.")
    if not 1 <= number <= len(media.audio_tracks):
        raise SystemExit(f"Choose a sound track from 1 to {len(media.audio_tracks)}.")
    info = pack.timeline["source"].get("audio_tracks", media.audio_tracks)[number - 1]
    end = min(end, max(media.duration_ms, info["end"]))
    if end - start < 200:
        raise SystemExit("Give a range of at least 0.2 s, such as 6-9.")
    if end - start > 60_000:
        raise SystemExit("At most 60 s at a time.")
    before = min(start, 200)  # the spectrogram's first window reaches back
    stereo = media.audio(48000, 2, start - before, end + 200, number)
    ratio = media.width / media.height
    wanted = {frame_at(media, ms): ms for ms in strip_times(ratio, start, end) if ms < media.duration_ms}
    small = max(64, round(3 * TILE * ratio))
    frames = {wanted[f.index]: f.image for f in media.frames(max(0, start - 1000), end + 1000, width=small, pick=set(wanted))}
    owner = info.get("same_as", number)
    mono = media.aligned(stereo.copy(), 48000, number).mean(1)
    track = Track(pack.timeline, mono, 48000, start - before, owner)
    name = f"look/sound_{clock(start)}-{clock(end)}"
    if number != 1:
        name += f"_track{number}"
    cost = save(sound_picture(track, start, end, frames), pack.folder / f"{name}.webp")
    clip = np.clip(stereo[round(before * 48) : round((before + end - start) * 48)] * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(pack.folder / f"{name}.wav"), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(48000)
        f.writeframes(clip.tobytes())
    selected = [e for e in pack.timeline["events"] if e.get("audio", owner) == owner]
    view = Pack(pack.folder, pack.timeline | {"events": selected})
    heard = [line for line in at(view, given).splitlines() if " picture: " not in line and " text: " not in line and "beat" not in line]
    return f"{pack.folder / name}.webp · {cost:,} tokens\n{pack.folder / name}.wav · for a reader that can hear\n" + "\n".join(heard[:80])
