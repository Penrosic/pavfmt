"""Music: where it plays, its tempo, beats, bars, key and sections."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
from scipy import ndimage, special

from . import hearing, models
from .core import Event, Job

FPS, WINDOW, EDGE = 50, 1500, 6  # the beat model reads 30 s at 50 steps a second and is unsure at its edges
PRICE = 0.6  # what one more section must explain, in squared steps of 6 dB
LATE = 0.008  # s, how far after a click the model puts its beat
NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
INSTRUMENTS = """Guitar;Electric guitar;Acoustic guitar;Bass guitar;Piano;Electric piano;Organ;Synthesizer;Sampler;Drum kit;Drum machine
Percussion;Orchestra;Brass instrument;Trumpet;Violin;Cello;Flute;Saxophone;Harp;Choir;Singing;Rapping;Marimba;Pop music
Hip hop music;Rock music;Heavy metal;Reggae;Country;Jazz;Disco;Classical music;Electronic music;House music;Techno;Dubstep;Drum and bass
Ambient music;Trance music;Funk;Soul music;Lullaby;Theme music;Soundtrack music""".replace("\n", ";").split(";")


# ---- where music plays


def music_spans(mono16: np.ndarray) -> tuple[list[tuple[float, float]], np.ndarray]:
    """Stretches in seconds that sound like music, and the mean score of every sound name over them."""
    size, total = 3 * 16000, len(mono16) / 16000
    hop = 1 if total < 120 else 3
    starts = np.arange(0, max(total - 3, 0) + 0.99, hop)
    clips = [mono16[int(a * 16000) :][:size] for a in starts]
    scores = hearing.name_sounds([np.pad(c, (0, size - len(c))) for c in clips])
    score = scores[:, hearing.names().index("Music")]
    second = np.array([np.max(score[(starts <= t) & (t < starts + 3)], initial=0) for t in np.arange(0, total, 0.5)])
    likely = ndimage.binary_propagation(second > 0.3, mask=second > 0.12)  # a voice on top lowers the score
    likely = ndimage.binary_closing(np.pad(likely, 6), iterations=5)[6:-6]
    spans = [(a / 2, min(b / 2, total)) for a, b in hearing.runs(likely) if b - a >= 6]
    clear = score > 0.3
    return spans, scores[clear].mean(0) if clear.any() else scores.mean(0)


def trim(span: tuple[float, float], sound: np.ndarray) -> tuple[float, float]:
    """Pull the ends in to where the sound starts and stops: the names only know it to a second or two."""
    level = hearing.levels(sound[int(span[0] * hearing.RATE) : int(span[1] * hearing.RATE)])
    if not len(level):
        return span
    loud = np.flatnonzero(level > np.percentile(level, 95) - 45)
    return span[0] + loud[0] / 100, span[0] + (loud[-1] + 1) / 100


def is_music(part: np.ndarray, beats: list[float]) -> bool:
    """A few booms also score as music and draw beats from the model. Music sounds without a break, or strikes on most of its beats."""
    level = hearing.levels(part[:, None])
    held = np.mean(ndimage.maximum_filter1d(level, 5) > np.percentile(level, 95) - 35) > 0.95
    if not beats:
        return held and len(part) >= 8 * hearing.RATE
    rise = np.maximum(level[3:] - level[:-3], 0)
    struck = sum(rise[max(0, int(b * 100) - 6) : int(b * 100) + 5].max(initial=0) > 6 for b in beats)
    return held or struck >= max(8, 0.5 * len(beats))


# ---- beats


def beat_features(mono: np.ndarray) -> np.ndarray:
    """The log-mel picture the beat model was trained on: 22,050 Hz, 128 Slaney bands, one row each 20 ms."""
    low = hearing.resample(mono, 147, 320).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(low, 512, mode="reflect"), 1024)[::441]
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(1024) / 1024)).astype(np.float32)
    grid = np.linspace(30 / (200 / 3), 15 + np.log(11) / (np.log(6.4) / 27), 130)
    edges = np.where(grid < 15, grid * 200 / 3, 1000 * np.exp(np.log(6.4) / 27 * (grid - 15)))
    f = np.linspace(0, 11025, 513)[:, None]
    bank = np.maximum(0, np.minimum((f - edges[:-2]) / np.diff(edges)[:-1], (edges[2:] - f) / np.diff(edges)[1:]))
    out = np.empty((len(frames), 128), np.float32)
    for i in range(0, len(frames), 1024):
        out[i : i + 1024] = np.log1p(1000 * (np.abs(np.fft.rfft(frames[i : i + 1024] * window)) / 32 @ bank))
    return out


def beat_logits(mono: np.ndarray) -> np.ndarray:
    """(2, steps): how sure the model is of a beat and of a downbeat, above 0 meaning yes."""
    rows = beat_features(mono)
    run = models.session(Path(__file__).parent / "weights" / "beats.onnx", min(4, models.THREADS)).run
    count = len(rows)
    starts = [0] if count <= WINDOW + 5 else list(range(-EDGE, count - EDGE, WINDOW - 2 * EDGE))
    if len(starts) > 1:
        starts[-1] = count - (WINDOW - EDGE)
    out = np.full((2, count), -99.0, np.float32)
    for at in reversed(starts):
        part = np.zeros((1, WINDOW, 128), np.float32)
        a, b = max(at, 0), min(at + WINDOW, count)
        part[0, a - at : b - at] = rows[a:b]
        a, b = (0, min(WINDOW, count)) if at == 0 else (max(at + EDGE, 0), min(at + WINDOW - EDGE, count))
        out[:, a:b] = np.stack(run(None, {"spect": part}))[:, 0, a - at : b - at]
    return out


def follow_beats(sure: np.ndarray) -> np.ndarray:
    """Steps of the most likely run of beats, 55 to 215 a minute: likely moments, evenly spaced, tempo changes allowed but costly."""
    gaps = np.arange(14, 55)
    ratio = np.abs(np.log(gaps[:, None] / gaps))
    step = np.abs(gaps[:, None] - gaps)
    cost = np.where(step <= 1, 0.02 * step, 1 + 3 * ratio)  # one step more or less is rounding, not tempo
    best = np.zeros((len(sure), len(gaps)))
    came = np.zeros(best.shape, int)
    for t in range(len(sure)):
        back = t - gaps
        ok = back >= 0
        if ok.any():
            paths = best[back[ok]] - cost[ok]
            came[t, ok] = paths.argmax(1)
            best[t, ok] = np.maximum(paths.max(1), 0)
            came[t, ok] = np.where(paths.max(1) > 0, came[t, ok], -1)
        came[t, ~ok] = -1
        best[t] += sure[t] - 0.3  # what a beat must earn, or silence and half beats would fill the path
    t, g = np.unravel_index(best.argmax(), best.shape)
    found = []
    while True:
        found.append(t)
        if came[t, g] < 0:
            return np.array(found[::-1])
        t, g = t - gaps[g], came[t, g]


def sharpen(steps: np.ndarray, logit: np.ndarray) -> np.ndarray:
    """Seconds of the peak next to each step, finer than one step."""
    at = np.array([max(range(max(s - 2, 1), min(s + 3, len(logit) - 1)), key=lambda i: logit[i], default=s) for s in steps])
    a, b, c = logit[at - 1], logit[at], logit[np.minimum(at + 1, len(logit) - 1)]
    bend = np.minimum(a - 2 * b + c, -1e-6)
    return (at + np.clip(0.5 * (a - c) / bend, -0.5, 0.5)) / FPS - LATE


def line(n: np.ndarray, t: np.ndarray) -> tuple[float, float, float]:
    """Best straight line through (n, t): slope, start, and typical distance from it."""
    slope, start = np.polyfit(n, t, 1)
    return slope, start, float(np.sqrt(np.mean((t - slope * n - start) ** 2)))


def place(seconds: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return np.clip(np.round((seconds + LATE) * FPS).astype(int), 0, rows.shape[1] - 1)


def tempo_parts(n: np.ndarray, t: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges of steady tempo. A split must change the tempo by over 3 % and leave both sides steadier."""
    if len(n) < 12:
        return [(0, len(n))]
    whole = line(n, t)[2]
    best = min((line(n[:k], t[:k])[2] ** 2 * k + line(n[k:], t[k:])[2] ** 2 * (len(n) - k), k) for k in range(5, len(n) - 4))
    k = best[1]
    before, after = line(n[:k], t[:k]), line(n[k:], t[k:])
    if whole > 0.03 and abs(before[0] / after[0] - 1) > 0.03 and np.sqrt(best[0] / len(n)) < 0.4 * whole:
        return tempo_parts(n[:k], t[:k]) + [(a + k, b + k) for a, b in tempo_parts(n[k:], t[k:])]
    return [(0, len(n))]


def find_meter(up: np.ndarray, number: np.ndarray) -> tuple[int, int, float]:
    """Beats in a bar, which beat is the first, and by how much that beats the next best phase. `up` is the downbeat score of each beat."""
    found = []
    for size in (4, 3, 2):
        by_phase = np.array([up[number % size == p].mean() if (number % size == p).any() else 0 for p in range(size)])
        order = np.sort(by_phase)[::-1]
        found.append((order[0] - order[1:].mean(), size, int(by_phase.argmax()), order[0] - order[1]))
    best = max(found)
    return best[1], best[2], float(best[3])


def track_beats(mono: np.ndarray, spans: list[tuple[float, float]]) -> list[dict]:
    """Parts of steady tempo: `tempo`, `beats` as (seconds, first of bar, bar, confidence), `unsure` when it may be half or double."""
    logits = beat_logits(mono)
    sure = special.expit(logits)
    parts, bar = [], 0
    for low, high in spans:
        a, b = int(low * FPS), int(high * FPS)
        near = ndimage.maximum_filter1d(sure, 3, axis=1)  # a beat may fall between two steps
        steps = follow_beats(near[0, a:b]) + a
        seen = near[0, steps] > 0.3
        if seen.sum() < 6 or seen.mean() < 0.4:
            continue
        times = sharpen(steps, logits[0])
        number = np.arange(len(steps))
        for a, b in tempo_parts(number[seen], times[seen]):
            n, t = number[seen][a:b], times[seen][a:b]
            slope, start, spread = line(n, t)
            for _ in range(3):  # a beat pulled off by a voice must not bend the grid
                on = np.abs(t - start - slope * n) < max(0.03, 1.5 * spread)
                slope, start, spread = line(n[on], t[on])
            steady = spread < 0.02 and on.mean() > 0.6
            full = np.arange(n[0], n[-1] + 1)
            grid = start + slope * full if steady else np.interp(full, n, t)
            clear = near[0, place(grid, near)]
            if 60 / slope > 120 and len(grid) > 8:  # every other beat much weaker: those are the half beats
                strong = int(clear[1::2].mean() > clear[::2].mean())
                if clear[1 - strong :: 2].mean() < 0.75 * clear[strong::2].mean():
                    grid, slope = grid[strong::2], 2 * slope
            size, first, lead = find_meter(near[1, place(grid, near)], np.arange(len(grid)))
            doubled = size == 2 and 60 / slope < 100
            if doubled:  # two beats to the bar is nearly always 4/4 heard at half speed
                grid = np.sort(np.concatenate([grid, grid + slope / 2]))
                slope, first, size = slope / 2, first * 2, 4
            count = np.arange(len(grid))
            bars = (count - first) // size + bar + 1
            rows = [(max(float(g), 0.0), bool((k - first) % size == 0), int(m), float(c)) for g, k, m, c in zip(grid, count, bars, near[0, place(grid, near)]) if -0.03 < g < high - 0.05]
            bar = int(bars[-1])
            parts.append({"tempo": 60 / slope, "beats": rows, "unsure": doubled, "steady": steady, "size": size, "bars_unsure": lead < 0.2, "span": (low, high)})
    return parts


# ---- key


def chroma(mono: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strength of the 12 notes every 0.1 s, from spectral peaks: 65 to 2100 Hz, and the bass alone."""
    low = hearing.resample(mono, 1, 4)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(low, 2048), 4096)[::1200]
    size = np.abs(np.fft.rfft(frames * np.hanning(4096)))
    f = np.fft.rfftfreq(4096, 4 / hearing.RATE)
    size = np.sqrt(np.where(size == ndimage.maximum_filter1d(size, 3, axis=1), size, 0))
    note = np.round(12 * np.log2(np.maximum(f, 1) / 440)).astype(int) % 12

    def fold(a: float, b: float) -> np.ndarray:
        return np.stack([size[:, (f > a) & (f < b) & (note == (p - 9) % 12)].sum(1) for p in range(12)], 1)

    return fold(65, 2100), fold(38, 125)


def first_note(mono: np.ndarray) -> int | None:
    """The lowest steady note where the music starts, 0 for C. Songs mostly start at home."""
    low = hearing.resample(mono[: 2 * hearing.RATE], 1, 4)
    if len(low) < 6000:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(low, (0, 4096)), 4096)[: len(low) : 1200]
    size = np.median(np.abs(np.fft.rfft(frames * np.hanning(4096), 16384)), 0)  # the median drops drums
    f = np.fft.rfftfreq(16384, 4 / hearing.RATE)
    tall = np.flatnonzero((f > 62) & (f < 500) & (size == ndimage.maximum_filter1d(size, 15)))
    tall = tall[size[tall] > 0.3 * size[tall].max()]
    return round(12 * np.log2(f[tall[0]] / 440) + 9) % 12


def find_key(notes: np.ndarray, bass: np.ndarray, first: int | None) -> dict:
    """The best of 24 keys, its relative, and the lead over the next key that is not the relative.

    A key and its relative hold the same notes. What tells them apart is the bass: where it rests and where it begins.
    """
    total, deep = notes.sum(0), bass.sum(0)
    if total.max() <= 0:
        return {}
    home = 0.1 * deep / max(deep.max(), 1e-9) + 0.15 * (np.arange(12) == first)
    ranked = sorted(
        ((np.corrcoef(np.roll(shape, i), total)[0, 1] + home[i], i, mode) for mode, shape in (("major", MAJOR), ("minor", MINOR)) for i in range(12)), reverse=True
    )
    score, i, mode = ranked[0]
    twin = ((i + 9) % 12, "minor") if mode == "major" else ((i + 3) % 12, "major")
    lead = score - next(r[0] for r in ranked[1:] if r[1:] != twin)
    if lead < 0.05 or score < 0.5:
        return {}
    return {"key": f"{NOTES[i]} {mode}", "or_key": f"{NOTES[twin[0]]} {twin[1]}", "key_lead": round(float(lead), 2)}


# ---- sections and character


def bar_levels(power: np.ndarray, bars: np.ndarray, talk: np.ndarray) -> np.ndarray:
    """dB per bar and band of what the bar mostly holds: the middle one of its quarters, so an effect or a word does not count."""
    rows = []
    for a, b in itertools.pairwise(bars):
        edge = np.linspace(a * 100, b * 100, 5).astype(int)
        parts = [(talk[i:j].mean(), power[i:j].mean(0)) for i, j in itertools.pairwise(edge) if len(power[i:j])]
        quiet = min(p[0] for p in parts)
        rows.append(np.median([p[1] for p in parts if p[0] <= quiet + 0.2], 0))
    return hearing.db(np.array(rows))


def section_starts(cells: np.ndarray) -> list[int]:
    """Bars where the sound changes and stays changed: the split into even stretches that explains the most for the fewest cuts."""
    cells = np.add.reduceat(cells, np.arange(0, cells.shape[1], 5), axis=1) / 5
    cells = np.maximum(cells, cells.max() - 45)
    cells = (cells - 0.5 * cells.mean(1, keepdims=True)) / 6
    total, square = (np.concatenate([np.zeros((1, cells.shape[1])), np.cumsum(c, 0)]) for c in (cells, cells**2))
    best, came = [0.0], [0]
    for b in range(1, len(cells) + 1):
        a = np.arange(b)
        inside = (square[b] - square[a] - (total[b] - total[a]) ** 2 / (b - a)[:, None]).mean(1)
        price = np.array(best) + inside + PRICE
        came.append(int(price.argmin()))
        best.append(float(price.min()))
    starts, b = [], len(cells)
    while b:
        b = came[b]
        starts.append(b)
    return starts[::-1]


def describe_sections(cells: np.ndarray, centres: np.ndarray, first: list[int]) -> list[dict]:
    """Level, bass and rise of each section, and a label where they leave no doubt."""
    power = 10 ** (cells / 10)
    rows = []
    for a, b in zip(first, first[1:] + [len(cells)]):
        level = hearing.db(power[a:b].sum(1))
        rows.append({"level": float(level.mean()), "bass": float(hearing.db(power[a:b, centres < 130].sum(1).mean())), "rise": float(level[-1] - level[0])})
    top = max(r["level"] for r in rows)
    bass = max(r["bass"] for r in rows)
    for r in rows:
        r["level"], r["has_bass"] = r["level"] - top, r["bass"] > bass - 12
    for i, r in enumerate(rows):
        before, after = rows[i - 1] if i else None, rows[i + 1] if i + 1 < len(rows) else None
        if before and after and not r["has_bass"] and r["rise"] > 2.5 and after["has_bass"]:
            r["label"] = "build"
        elif before and r["has_bass"] and r["level"] > -1.5 and (before.get("label") == "build" or i > 1 or before["has_bass"]):
            r["label"] = "drop"
        elif not i and after and r["level"] < after["level"] - 3:
            r["label"] = "intro"
        elif before and not after and r["level"] < before["level"] - 3:
            r["label"] = "outro"
        elif before and after and not r["has_bass"]:
            r["label"] = "break"
        elif r["has_bass"]:
            r["label"] = "steady"
    return rows


def describe(power: np.ndarray, centres: np.ndarray) -> str:
    """What the music is made of, in words that were measured."""
    level = hearing.db(power.sum(1))
    share = power.mean(0) / power.mean()  # per band
    hits = np.maximum(np.diff(hearing.db(power + power.max() * 1e-6), axis=0), 0).mean(1)
    per_second = len(hearing.peaks(hits, max(3.0, 4 * np.median(hits)), 8)) / (len(power) / 100)
    bass = hearing.db(power[:, centres < 130].sum() / power.sum())
    bright = float((np.log2(centres) * np.sqrt(share)).sum() / np.sqrt(share).sum())
    words = ["no clear hits" if per_second < 0.7 else f"{per_second:.0f} hits a second"]
    words += ["strong bass" if bass > -4 else "light bass" if bass < -14 else "bass"]
    words += ["bright"] if bright > 10.6 else ["dark"] if bright < 9.4 else []
    words += ["even level"] if np.percentile(level, 90) - np.percentile(level, 20) < 8 else []
    return ", ".join(words)


def run(job: Job) -> None:
    mono = job.audio.mean(1)
    if not len(mono) or np.abs(mono).max() < 1e-4:
        job.absent.append("music: the sound track is silent")
        return
    try:
        spans, scores = music_spans(job.mono16)
    except models.Unavailable as error:
        job.warnings.append(f"Music labels unavailable. Only rhythmic music could be checked: {error}")
        spans, scores = [(0, len(mono) / hearing.RATE)], None
    if not spans:
        job.absent.append("music, and so beats, tempo and key")
        return
    spans = [trim(s, job.audio) for s in spans]
    parts = track_beats(mono, spans)
    if scores is None and not parts:
        job.absent.append("a clear musical beat")
        return
    spans = [s for s in spans if is_music(mono[int(s[0] * hearing.RATE) : int(s[1] * hearing.RATE)], [b[0] - s[0] for p in parts if p["span"] == s for b in p["beats"]])]
    if not spans:
        job.absent.append("music, and so beats, tempo and key")
        return
    power, centres = hearing.mel(mono, 2048, 480, 40)
    notes, bass = chroma(mono)
    for e in job.of("word"):  # a voice sings its own notes
        notes[int(e.start / 100) : int(e.end / 100) + 1] *= 0.1
    heard = [] if scores is None else sorted(((float(scores[hearing.names().index(n)]), n) for n in INSTRUMENTS if n in hearing.names()), reverse=True)
    names = [[n, round(s, 2)] for s, n in heard[:3] if s > 0.08]
    for low, high in spans:
        mine = [p for p in parts if p["span"] == (low, high)]
        if not mine:
            add_music(job, low, high, {"tempo": None}, mono, notes, bass, power, centres, names, 0.6)
            job.absent.append(f"a beat in the music from {low:.0f} to {high:.0f} s")
        for i, p in enumerate(mine):
            a = low if not i else p["beats"][0][0]
            b = high if i + 1 == len(mine) else mine[i + 1]["beats"][0][0]
            data = {"tempo": round(p["tempo"], 1), "beats_per_bar": p["size"], "steady": p["steady"]}
            if p["unsure"]:
                data |= {"tempo_or": round(p["tempo"] / 2, 1)}
            if p["bars_unsure"]:
                data |= {"bars_unsure": True}
            add_music(job, a, b, data, mono, notes, bass, power, centres, names, 0.9)
            for at, down, bar, conf in p["beats"]:
                job.events.append(Event("music", "beat", at * 1000, at * 1000, conf * (0.7 if p["unsure"] else 1), 8 if p["steady"] else 15, "beat model", {"down": down, "bar": bar}))
        add_sections(job, low, high, mine, power, centres)
    if not any(e.kind == "section" for e in job.events):
        job.absent.append("changes of section in the music")


def add_music(job: Job, low: float, high: float, data: dict, mono, notes, bass, power, centres, names, conf: float) -> None:
    data |= find_key(notes[int(low * 10) : int(high * 10)], bass[int(low * 10) : int(high * 10)], first_note(mono[int(low * hearing.RATE) : int(high * hearing.RATE)]))
    data |= {"character": describe(power[int(low * 100) : int(high * 100)], centres), "labels": names}
    job.events.append(Event("music", "music", low * 1000, high * 1000, conf, 1000, "sound names, beat model", {k: v for k, v in data.items() if v is not None}))


def add_sections(job: Job, low: float, high: float, parts: list[dict], power: np.ndarray, centres: np.ndarray) -> None:
    downs = np.array([b[0] for p in parts for b in p["beats"] if b[1]])
    if len(downs) < 2:
        return
    gap = float(np.median(np.diff(downs)))
    before = np.arange(downs[0] - gap, low + 0.3 * gap, -gap)[::-1]
    bars = np.concatenate([before, downs, [downs[-1] + gap] if downs[-1] + 0.5 * gap < high else []])
    talk = np.zeros(len(power))
    for e in job.of("word"):
        talk[int(e.start / 10) : int(e.end / 10) + 1] = 1
    cells = bar_levels(power, bars, talk)
    first = section_starts(cells)
    starts = [low] + [float(bars[i]) for i in first[1:]]
    for s, a, b in zip(describe_sections(cells, centres, first), starts, starts[1:] + [high]):
        data = {"level": round(s["level"], 1), "bass": s["has_bass"]} | ({"label": s["label"]} if "label" in s else {})
        job.events.append(Event("music", "section", a * 1000, b * 1000, 0.8, 30, "level and spectrum per bar", data))
