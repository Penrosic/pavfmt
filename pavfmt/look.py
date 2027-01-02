"""Looking and listening closer: cuts pictures and sound from the original video, on request."""

from __future__ import annotations

import hashlib
import wave
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .brief import clock, many, measured, shots_of
from .film import free, new
from .notes import at, inside
from .pack import Pack
from .sheets import INK, ROW, STRIP, TILE, WIDE, Cell, Track, capacity, fits, frame_at, full, grid, heat, save, shape_for, sheet, shrink, slot, sound_picture, strip_times, tokens, write
from .times import on_clock, when

if TYPE_CHECKING:
    from .media import Media

SHEETS = 4  # the most one `look` may write
FRAME = 1_300  # tokens of one frame alone: 1280x720. Small print wants --box
MANY, FEW, TOGETHER = 64, 400, 1_600  # tiles of a frame on a sheet: with many, with few, and of all of them as long as they are few
SAME = 6  # grey levels by which a patch of 16 px must change before a frame shows something new


def crop(image: np.ndarray, box: list[int] | None) -> np.ndarray:
    if not box:
        return image
    x, y, w, h = box
    part = image[max(0, y) : y + h, max(0, x) : x + w]
    if not part.size:
        raise SystemExit(f"The box {','.join(map(str, box))} lies outside the {image.shape[1]}x{image.shape[0]} picture.")
    return part


def enlarge(image: np.ndarray) -> np.ndarray:
    """Small crops grow by a whole number, smoothly, until they are easy to read. More would only cost tokens."""
    h, w = image.shape[:2]
    times = growth(w, h)
    return cv2.resize(image, None, fx=times, fy=times, interpolation=cv2.INTER_CUBIC) if times > 1 else image


def growth(w: int, h: int) -> int:
    return max(1, min(4, 840 // max(w, h)))


def shot_of(pack: Pack, ms: float) -> tuple[int, bool]:
    """Number of the shot on screen, 0 where nothing was measured, and whether this is its first frame."""
    shots, (start, end) = shots_of(pack.timeline), measured(pack.timeline["source"])
    if not min(start, shots[0]["start"]) <= ms + 0.5 < end + 1:
        return 0, False
    k = max((i for i, s in enumerate(shots) if s["start"] <= ms + 0.5), default=0)
    return shots[k]["data"].get("n", k + 1), k > 0 and abs(shots[k]["start"] - ms) < 1


def look(pack: Pack, given: str, box: list[int] | None = None, every: bool = False, fps: float | None = None, diff: bool = False) -> str:
    media = pack.media
    if not media.has_picture:
        raise SystemExit("There is no picture in it, only sound: pavfmt listen PACK 6-9")
    tail = "_" + "-".join(map(str, box)) if box else ""
    if diff or "-" not in given:
        points = [inside(pack, *when(t))[0] for t in given.split(",")]
        picks = {frame_at(media, ms): ms for ms in points}
        if len(picks) > 2 and not box and not diff:
            name = f"look/{clock(min(picks.values()))}-{clock(max(picks.values()))}_{len(picks)}frames-{digest(sorted(picks))}"
            return drawn(pack, [sorted(picks)], None, name) + "\nOne or two frames alone, or with --box, come larger."
        frames = {f.index: f for f in media.frames(pick=set(picks))}
        if diff:
            if len(frames) != 2:
                raise SystemExit("--diff needs two times that show different frames, such as 6.70,6.77.")
            a, b = (frames[i] for i in sorted(frames))
            name = f"look/{clock(a.ms)}_{clock(b.ms)}_diff{tail}.webp"
            cost = save(change(a, b, box), pack.folder / name)
            return f"{pack.folder / name} · {cost:,} tokens · {clock(a.ms)}, {clock(b.ms)}, then what changed: red got brighter, blue got darker"
        lines = []
        for i, asked in sorted(picks.items()):
            if not (f := frames.get(i)):
                lines.append(f"The frame at {clock(asked)} cannot be read: the file is damaged there.")
                continue
            image = enlarge(crop(f.image, box)) if box else f.image
            name = f"look/{clock(f.ms)}{tail}.webp"
            cost = save(full(image, FRAME), pack.folder / name)
            moved = "" if abs(f.ms - asked) < 6 else f" (asked {clock(asked)})"
            lines.append(f"{pack.folder / name} · {cost:,} tokens · frame {f.index} at {clock(f.ms)}{on_clock(f.ms)}{moved}")
        return "\n".join(lines)
    return stretch(pack, [inside(pack, *when(g)) for g in given.split()], box, every, fps, tail)


def save_frames(pack: Pack, wanted: list[int], folder: Path, box: list[int] | None = None) -> list[tuple[Path, float, int]]:
    """Frames by their index as PNG files at the video's own size, numbered in the order given: path, ms and shot of each.

    None is written where one is not `free`: somebody may have drawn on it."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(f"The folder {folder} cannot be made: {e.strerror}. Give another one after --save.")
    paths = [folder / f"{n:0{max(2, len(str(len(wanted))))}d}_{clock(pack.media.times[i])}{'_' + '-'.join(map(str, box)) if box else ''}.png" for n, i in enumerate(wanted, 1)]
    ours = folder == pack.folder / "steps"
    for path in paths:
        free(path, pack.folder, ours)
    rows = {}
    for f in pack.media.frames(pick=set(wanted)):
        for n in (n for n, i in enumerate(wanted) if i == f.index):
            with new(paths[n], (".png",), pack.folder, ours) as part:
                Image.fromarray(crop(f.image, box)).save(part)
            rows[n] = paths[n], f.ms, shot_of(pack, f.ms)[0]
    return [rows[n] for n in sorted(rows)]


def saved(pack: Pack, asked: list[str], folder: Path, box: list[int] | None, every: bool, fps: float | None) -> str:
    """Each time, and the frames `look` would choose from each stretch, as files of their own."""
    wanted: list[int] = []
    for given in asked:
        start, end = inside(pack, *when(given))
        wanted += chosen(pack.media, start, end, every, fps, 12) if end > start else [frame_at(pack.media, start)]
    if len(wanted) > 500:
        raise SystemExit(f"{len(wanted)} pictures are too many at once. Ask for at most 500.")
    rows = save_frames(pack, wanted, folder, box)
    lost = f"\n{len(wanted) - len(rows)} frames cannot be read: the file is damaged there." if len(rows) < len(wanted) else ""
    return "\n".join(f"{path} · {clock(ms)}{on_clock(ms)} · S{shot:02d}" for path, ms, shot in rows) + lost


def chosen(media: Media, start: float, end: float, every: bool, fps: float | None, some: int) -> list[int]:
    """Which frames of a stretch are shown: all, so many a second, or `some` of them."""
    first, last = frame_at(media, start), max(frame_at(media, start), int(np.searchsorted(media.times, end - 0.5)) - 1)
    row = list(range(first, last + 1))
    if fps:
        return sorted({frame_at(media, ms) for ms in np.arange(media.times[first], end - 0.5, 1000 / fps)})
    return row if every or len(row) <= some else [row[round(i)] for i in np.linspace(0, len(row) - 1, some)]


def stretch(pack: Pack, spans: list[tuple[float, float]], box, every: bool, fps: float | None, tail: str) -> str:
    """Frames of one stretch as large as they fit, or of several on shared sheets, each beginning a new row."""
    media = pack.media
    some = 12 if len(spans) == 1 else 6
    rows, skipped = [], 0
    for start, end in spans:
        row, all_ = (chosen(media, start, end, whole, rate, some) for whole, rate in ((every, fps), (True, None)))
        rows.append(row)
        skipped += len(all_) - len(row)
    kind = f"{fps:g}fps" if fps else "every" if every else "some"
    name = f"look/{clock(spans[0][0])}-{clock(spans[-1][1])}_{kind}{tail}" + (f"_{len(spans)}parts-{digest(spans)}" if len(spans) > 1 else "")
    return drawn(pack, rows, box, name) + (f"\n{skipped} frames between them are not shown. Add --every for all." if skipped and not fps else "")


def digest(asked: list) -> str:
    """Tells two pictures apart that begin and end alike."""
    return hashlib.sha1(repr(asked).encode()).hexdigest()[:4]


def fresh(old: np.ndarray, new: np.ndarray) -> bool:
    """Does a frame show anything that the one before did not?"""
    gap = cv2.absdiff(old, new).max(2)
    return cv2.resize(gap, (max(1, gap.shape[1] // 16), max(1, gap.shape[0] // 16)), interpolation=cv2.INTER_AREA).max() > SAME


def drawn(pack: Pack, rows: list[list[int]], box, name: str) -> str:
    """Rows of frames on as few sheets as they take. A frame that shows nothing new is left out, and the one before says until when it stands."""
    media = pack.media
    shape = box[2:] if box else (media.width, media.height)
    ratio = shape[0] / shape[1]
    grown = growth(*shape) if box else 1
    count = sum(map(len, rows))
    w, h, cols, per = layout([len(r) for r in rows], ratio, media.fps, min(tokens(shape[0] * grown, shape[1] * grown), min(FEW, max(MANY, TOGETHER // count))))
    seen: dict[int, Cell] = {}
    begins, last, held = {r[0] for r in rows}, None, 0
    for f in media.frames(pick={i for r in rows for i in r}):
        part = crop(f.image, box)
        if last and f.index not in begins and not fresh(last[1], part):
            held += 1
            seen[last[0]] = seen[last[0]]._replace(note=f"to {clock(f.ms)}")
            continue
        last = f.index, part.copy()
        seen[f.index] = Cell(f.ms, shrink(enlarge(part) if box else part, w - 2, h).copy(), *shot_of(pack, f.ms))
    if not seen:
        raise SystemExit("No frame of that stretch can be read: the file is damaged there.")
    rows = [[i for i in r if i in seen] for r in rows]
    cells = [seen.get(i) for r in rows for i in r + [-1] * (-len(r) % cols if len(rows) > 1 else 0)]
    lines = []
    for n in range(0, len(cells), per):
        page = cells[n : n + per]
        if not (shown := [c for c in page if c]):
            continue
        file = pack.folder / f"{name}{f'_{n // per + 1}' if len(cells) > per else ''}.webp"
        cost = save(sheet(page, w, h, cols), file)
        lines.append(f"{file} · {cost:,} tokens · {many(len(shown), 'frame')}, {clock(shown[0].ms)} to {clock(shown[-1].ms)}{on_clock(shown[0].ms)}")
    return "\n".join(lines + [f"Left out, because they show nothing new: {many(held, 'frame')}. “to 1.50” above a frame: it stands until then."] * bool(held))


def layout(counts: list[int], ratio: float, rate: float, largest: int) -> tuple[int, int, int, int]:
    """Cell width and height, columns, and cells to a sheet. No cell needs more than `largest` tiles."""
    if sum(counts) > SHEETS * capacity(ratio):
        most = SHEETS * capacity(ratio)
        raise SystemExit(f"{sum(counts)} frames are too many. Ask for at most {most}: {most / rate:.1f} s with --every, or a lower --fps.")
    if len(counts) == 1:
        per = min(counts[0], capacity(ratio))
        return *shape_for(per, ratio, largest), per
    sheets = min(max(1, round(sum(counts) / 24)), SHEETS - 1)
    for area in (324, 256, 196, 144, 112, 84, 64, 46, 28):
        if area > max(largest, 28):
            continue
        w, h = slot(ratio, area)
        cols = min(max(counts), grid(w, h + TILE)[0])
        rows = next(r for r in range(40, 0, -1) if r == 1 or fits(cols * w, r * (h + TILE)))
        if sum(-(-n // cols) for n in counts) <= rows * sheets:
            break
    return w, h, cols, cols * rows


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


def rises(sound: np.ndarray, known: list[tuple[float, float]], most: int = 12) -> list[tuple[float, float, str]]:
    """The strongest jumps in level as (ms, dB, low, middle or high), but for those that begin with or in what is `known`: words and beats."""
    hop, wide = 240, 480  # 5 and 10 ms
    if len(sound) < 40 * hop:
        return []
    rows = np.lib.stride_tricks.sliding_window_view(sound, wide)[::hop] * np.hanning(wide).astype(np.float32)
    power = np.abs(np.fft.rfft(rows, axis=1)) ** 2
    bands = np.stack([power[:, a:b].sum(1) for a, b in ((0, 3), (3, 30), (30, None))], 1)  # 100 Hz a bin
    level = 10 * np.log10(np.maximum(bands, 1e-6 * bands.max() + 1e-12))  # what lies 60 dB under the loudest is silence
    total = np.vstack([np.zeros(3), np.cumsum(level, 0)])
    mean = lambda a, b: (total[b] - total[a]) / (b - a)[:, None]  # over the 40 ms after a moment, against the 60 ms before it
    k = np.arange(12, len(level) - 8)
    step = mean(k, k + 8) - mean(k - 12, k)
    best, found = step.max(1), []
    for i in np.argsort(-best):
        ms = float(k[i] * 5 + 5)
        if best[i] < 9 or len(found) == most:
            break
        if all(abs(ms - at) > 80 for at, _, _ in found) and not any(a - 40 < ms < b for a, b in known):
            found.append((ms, float(best[i]), " and ".join(name for name, by in zip(("low", "middle", "high"), step[i]) if by > best[i] - 6)))
    return sorted(found)


def sound_of(pack: Pack, start: float, end: float) -> tuple[np.ndarray, Track, dict[float, np.ndarray]]:
    """The sound of a stretch with a little before and after it, and the small frames drawn above it."""
    media = pack.media
    begin = max(0, start - 200)  # the spectrogram's first window reaches back
    stereo = media.audio(48000, 2, begin, end + 200)
    frames = {}
    if media.has_picture:
        ratio = media.width / media.height
        wanted = {frame_at(media, ms): ms for ms in strip_times(ratio, start, end)}
        small = max(64, round(3 * TILE * ratio))
        frames = {wanted[f.index]: f.image for f in media.frames(width=small, pick=set(wanted))}
    return stereo, Track(pack.timeline, stereo.mean(1), 48000, begin), frames


def listen(pack: Pack, given: str) -> str:
    start, end = inside(pack, *when(given))
    if not pack.media.has_audio:
        raise SystemExit("The video has no sound track.")
    if end - start < 200:
        raise SystemExit("Give a range of at least 0.2 s, such as 6-9.")
    if end - start > 60_000:
        raise SystemExit("At most 60 s at a time.")
    stereo, track, frames = sound_of(pack, start, end)
    before = start - track.begin
    name = f"look/sound_{clock(start)}-{clock(end)}"
    cost = save(sound_picture(track, start, end, frames), pack.folder / f"{name}.webp")
    clip = np.clip(stereo[round(before * 48) : round((before + end - start) * 48)] * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(pack.folder / f"{name}.wav"), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(48000)
        f.writeframes(clip.tobytes())
    heard = at(pack, given, heard=True).splitlines()
    known = [(e["start"] - start + before, max(e["end"], e["start"] + 40) - start + before) for e in pack.timeline["events"] if e["kind"] in ("word", "beat")]
    jumps = [(ms - before + start, by, band) for ms, by, band in rises(stereo.mean(1), known)]
    if len(heard) > 81:
        heard[80:] = [f"  and {len(heard) - 80} more: ask for a shorter stretch"]
    if told := [f"{clock(ms)} +{by:.0f} dB {band}" for ms, by, band in jumps if start <= ms < end]:
        heard.append(f"  sudden rises, but for words and beats, to 0.01 s: {', '.join(told)}")
    return f"{pack.folder / name}.webp · {cost:,} tokens\n{pack.folder / name}.wav · for a reader that can hear\n" + "\n".join(heard)


def against(sides: tuple[Pack, Pack], pairs: list[tuple[float | None, float | None]], boxes: tuple, name: str) -> str:
    """Moments of two videos, the first above the second. Where one of them has nothing to show its place stays dark."""
    source = sides[0].timeline["source"]
    shape = boxes[0][2:] if boxes[0] else (source["width"], source["height"])
    grown = growth(*shape) if boxes[0] else 1
    sizes = [slot(shape[0] / shape[1], area) for area in (1024, 676, 484, 324, 256, 196, 144, 112, 84, 64, 46, 28) if area <= max(28, tokens(shape[0] * grown, shape[1] * grown))]
    w, h = next((size for size in sizes if fits(len(pairs) * size[0], 2 * (size[1] + TILE))), sizes[-1])
    cells = []
    for pack, moments, box, whose in zip(sides, zip(*pairs), boxes, ("original", "copy")):
        picks = [None if ms is None else frame_at(pack.media, ms) for ms in moments]
        seen = {}
        for f in pack.media.frames(pick={i for i in picks if i is not None}):
            seen[f.index] = Cell(f.ms, shrink(enlarge(crop(f.image, box)) if box else f.image, w - 2, h).copy(), *shot_of(pack, f.ms), whose)
        cells += [seen.get(i) for i in picks]
    return written(sheet(cells, w, h, len(pairs)), sides[1], name)


def sound_against(sides: tuple[Pack, Pack], spans: tuple[tuple[float, float], tuple[float, float]], name: str) -> str:
    """Up to ten seconds of sound of two videos, on one scale of loudness."""
    page = Image.new("RGB", (WIDE, 2 * ROW))
    parts = [sound_of(pack, *span)[1:] for pack, span in zip(sides, spans)]
    peak = max(-60, *(heat(track, *span).max() for (track, _), span in zip(parts, spans)))
    for n, ((track, frames), span, whose) in enumerate(zip(parts, spans, ("original", "copy"))):
        page.paste(sound_picture(track, *span, frames, peak), (0, n * ROW))
        write(ImageDraw.Draw(page), (8, n * ROW + TILE + STRIP + 6), whose, 20)
    return written(page, sides[1], name)


def written(page: Image.Image, pack: Pack, name: str) -> str:
    file = pack.folder / f"look/{name}.webp"
    return f"{file} · {save(page, file):,} tokens · the original above, the copy below, each with its own times"
