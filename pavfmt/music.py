"""Music: where it plays, its tempo, beats, bars, key and sections."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from . import hearing, models
from .core import Event, Job
from .hearing import RATE

FPS, WINDOW, EDGE = 50, 1500, 6  # the beat model reads 30 s at 50 steps a second and is unsure at its edges
PRICE = 0.2  # what one more section must explain, in bars that differ
CHANGE = 9.0  # what one more change of loudness must explain, in quarters of a second that are 4 dB off
CLEAR, FAINT = 1.2, 0.6  # of `turns`: from where on a border between two parts is sure, and is told at all
SHORT = 0.03  # and more for each bar that it is shorter than four: a loop that takes turns is no change of section
LATE = 0.008  # s, how far after a click the model puts its beat
NEED = 0.3  # what a beat must earn, or silence and half beats would fill every run of beats
FAST = 0.15  # what each beat of over 150 a minute must earn on top: half beats are heard faintly in most songs
LOOSE = 0.2  # what each beat of a drifting tempo must earn on top: an even one is far more common
OFF = 0.1  # what a beat of an even run loses when it is heard one step beside its place
SWITCH = 4.0  # what another tempo or another place of the beats must explain, in sure beats
NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
# how much of each note, from home up, music of a known key holds: counted by Albrecht and Shanahan, 2013
MAJOR = [0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081]
MINOR = [0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052]
INSTRUMENTS = """Guitar;Electric guitar;Acoustic guitar;Bass guitar;Piano;Electric piano;Organ;Synthesizer;Sampler;Drum kit;Drum machine
Percussion;Orchestra;Brass instrument;Trumpet;Violin;Cello;Flute;Saxophone;Harp;Choir;Singing;Rapping;Marimba;Pop music
Hip hop music;Rock music;Heavy metal;Reggae;Country;Jazz;Disco;Classical music;Electronic music;House music;Techno;Dubstep;Drum and bass
Ambient music;Trance music;Funk;Soul music;Lullaby;Theme music;Soundtrack music""".replace("\n", ";").split(";")


# ---- where music plays


def music_spans(job: Job) -> tuple[list[tuple[float, float]], np.ndarray]:
    """Stretches in seconds that sound like music, and the mean score of every sound name over them."""
    total = len(job.mono16) / 16000
    starts, scores = job.once(hearing.over_time)
    score = scores[:, hearing.names().index("Music")]
    second = np.array([np.max(score[(starts <= t) & (t < starts + 3)], initial=0) for t in np.arange(0, total, 0.5)])
    likely = second > 0.12  # a voice on top lowers the score
    for a, b in hearing.runs(likely):
        likely[a:b] = second[a:b].max() > 0.5
    likely = hearing.bridged(likely, 10)
    spans = [(a / 2, min(b / 2, total)) for a, b in hearing.runs(likely) if b - a >= 6]
    clear = score > 0.3
    return spans, scores[clear].mean(0) if clear.any() else scores.mean(0)


def trim(span: tuple[float, float], power: np.ndarray) -> tuple[float, float]:
    """Pull the ends in to where the music can be told from what is beside it: the names only know it to a few seconds. `power` has a row every 10 ms.

    What holds on counts, the lower fifth of each second, so a word or a hit beside the music does not.
    """
    rows = hearing.db(power[: len(power) // 5 * 5].reshape(-1, 5, power.shape[1]).mean(1))
    low, high = int(span[0] * 20), min(int(span[1] * 20), len(rows))
    top = np.percentile(rows[low:high], 95, axis=0)
    after = rows[high : high + 60]
    for a, b in hearing.runs((rows[low:high] < top - 60).all(1)):
        if b - a > 15 and high - low - b < min(a, 60):  # a chime after 0.8 s of silence is not the music any more, unless it is most of what there is
            span, high, after = (span[0], (low + a) / 20), low + a, rows[:0]
            break

    def holds(a: int, b: int) -> np.ndarray:
        around = np.clip(np.arange(a, b)[:, None] + np.arange(-10, 11), 0, len(rows) - 1)
        return np.quantile(rows[around], 0.2, 1)

    def apart(a: int, b: int, beside: np.ndarray, under: float) -> np.ndarray:
        ground = np.maximum(top - under, np.median(beside, 0)) if len(beside) > 10 else top - under
        return np.flatnonzero(np.sort(holds(a, b) - ground, 1)[:, -3:].mean(1) > 6)  # in the bands where it stands out most

    first = apart(low, min(low + 240, high), holds(max(low - 60, 0), low) if low else rows[:0], 40)
    # with nothing after it a fade is heard to its very end, in the noise of a street only its first 30 dB
    last = apart(max(high - 240, low), high, holds(high, high + 60), 30) if len(after) > 10 else apart(max(high - 240, low), high, after, 60)
    end = (max(high - 240, low) + last[-1] + 1) / 20 + 0.3 if len(last) else span[1]
    start = (low + first[0]) / 20 - 0.3 if len(first) else 0.0  # four fifths of the second must be music before it counts, 0.3 s in
    if low > 60 and len(first) and not first[0]:  # the music is there already: it starts where most comes in, near by
        rise = [np.sort(np.median(rows[i : i + 20], 0) - np.median(rows[i - 20 : i], 0))[-3:].mean() for i in range(low - 40, min(low + 120, high - 20))]
        return (low - 40 + int(np.argmax(rise))) / 20 if max(rise, default=0) > 6 else span[0], min(end, span[1])
    return max(start, span[0]), min(end, span[1])


def end_under_voice(job: Job, power: np.ndarray, alone: np.ndarray, low: float, high: float) -> float:
    """Where music ends that breaks off while somebody speaks and does not come back before `high`. `trim` only hears the voice there.

    26 dB under itself is deeper than any dip, and what is left of a voice can only add to it. `alone` are the rows of `power` without words.
    """
    rows = np.arange(int(low * 100), min(int(high * 100), len(power)))
    level, heard = hearing.db(power[rows].sum(1)), alone[rows]
    if not heard.any():
        return high
    least = np.percentile(level[heard], 90) - 26
    last = low + np.flatnonzero(heard & (level > least))[-1] / 100
    if high - last < 1:
        return high
    cut = slice(int(max(last - 1, 0) * hearing.RATE), int(high * hearing.RATE))
    rest, centres = hearing.mel(job.audio[cut].mean(1) - job.once(hearing.voice)[cut], 2048, 240, 40)  # 200 rows a second
    level = hearing.db(rest[: len(rest) // 20 * 20].sum(1).reshape(-1, 20).mean(1))
    last = np.flatnonzero(hearing.rank_near(level, 3, 7) > least)[-1:] / 10 + 0.1  # a hiss the voice leaves behind is short
    if not len(last) or len(level) / 10 - last[0] < 1:
        return high
    return cut.start / hearing.RATE + steps(rest, centres, last[0], 0.5, False)[0]


def is_music(part: np.ndarray, beats: list[float]) -> bool:
    """A few booms also score as music and draw beats from the model. Music sounds without a break, or strikes on most of its beats."""
    level = hearing.levels(part[:, None])
    held = np.mean(hearing.highest_near(level, 5) > np.percentile(level, 95) - 35) > 0.95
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
    parts = [np.log1p(1000 * (np.abs(np.fft.rfft(frames[i : i + 1024] * window)) / 32 @ bank)).astype(np.float32) for i in range(0, len(frames), 1024)]
    return np.concatenate(parts)


def beat_logits(mono: np.ndarray) -> np.ndarray:
    """(2, steps): how sure the model is of a beat and of a downbeat, above 0 meaning yes."""
    rows = beat_features(mono)
    run = models.session(Path(__file__).parent / "weights" / "beats.onnx", 4).run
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


def chance(raw: np.ndarray) -> np.ndarray:
    """A raw answer of the model as a chance, 0 to 1."""
    return 1 / (1 + np.exp(-np.clip(raw, -50, 50)))


def follow_beats(sure: np.ndarray, fastest: float = 215) -> tuple[np.ndarray, np.ndarray]:
    """The most likely run of beats, 55 to `fastest` a minute, as steps, and what each adds. The tempo may drift as a player drifts, not jump."""
    fine = np.interp(np.arange(4 * len(sure)) / 4, np.arange(len(sure)), sure)
    gaps = np.round(4 * FPS * 60 / fastest * 1.01 ** np.arange(int(100 * np.log(fastest / 55)))).astype(int)
    need = NEED + FAST * (gaps < 4 * FPS * 60 / 150)
    turn = np.arange(-6, 7)  # percent
    cost = 0.02 * turn**2
    block, keep = gaps[0], gaps[-1] + gaps[0]
    best = np.full((keep, len(gaps) + 12), -np.inf, np.float32)  # only the last rows are ever read
    came = np.full((len(fine), len(gaps)), 99, np.int8)
    top = (0.0, 0, 0)
    state = np.arange(len(gaps))[:, None] + turn + 6
    for at in range(0, len(fine), block):  # no gap is shorter than a block, so its rows do not need each other
        t = np.arange(at, min(at + block, len(fine)))[:, None]
        back = t - gaps
        paths = np.where((back >= 0)[..., None], best[(back % keep)[..., None], state] - cost, -np.inf)
        pick = paths.argmax(2)
        worth = np.take_along_axis(paths, pick[..., None], 2)[..., 0]
        came[t[:, 0]] = np.where(worth > 0, turn[pick], 99)
        best[t[:, 0] % keep, 6:-6] = np.maximum(worth, 0) + fine[t] - need
        i, g = np.unravel_index(best[t[:, 0] % keep, 6:-6].argmax(), (len(t), len(gaps)))
        top = max(top, (float(best[(at + i) % keep, g + 6]), at + int(i), int(g)))
    _, t, g = top
    found, spent = [], []
    while True:
        found.append(t)
        spent.append(need[g])
        by = int(came[t, g])
        if by == 99:
            return np.array(found[::-1]) / 4, fine[found[::-1]] - spent[::-1]
        spent[-1] += 0.02 * by**2
        t, g = t - gaps[g], g + by


def sharpen(steps: np.ndarray, logit: np.ndarray) -> np.ndarray:
    """Seconds of the peak next to each step, finer than one step."""
    near = np.clip(np.asarray(steps)[:, None] + np.arange(-2, 3), 1, len(logit) - 2)
    at = near[np.arange(len(near)), logit[near].argmax(1)]
    a, b, c = logit[at - 1], logit[at], logit[at + 1]
    bend = np.minimum(a - 2 * b + c, -1e-6)
    return (at + np.clip(0.5 * (a - c) / bend, -0.5, 0.5)) / FPS - LATE


def place(seconds: np.ndarray, count: int) -> np.ndarray:
    return np.clip(np.round((seconds + LATE) * FPS).astype(int), 0, count - 1)


def best_pulse(sure: np.ndarray, fastest: float) -> np.ndarray:
    """Steps of the evenly spaced beats, 55 to `fastest` a minute, that add up to the most in a short stretch."""
    count, best = len(sure), (0.0,)
    for gap in FPS * 60 / fastest * np.exp(np.arange(0, np.log(fastest / 55), 1 / count)):  # neighbours drift apart by one step over the stretch
        need = NEED + FAST * (gap < FPS * 60 / 150)
        at = np.round(np.arange(np.ceil(gap))[:, None] + gap * np.arange(int(count / gap) + 1)).astype(int)
        total = np.where(at < count, sure[np.minimum(at, count - 1)] - need, 0).sum(1)
        best = max(best, (float(total.max()), gap, int(total.argmax())))
    return np.arange(best[2], count, best[1]) if best[0] > 0 else np.zeros(0)


def even_grid(beats: np.ndarray, sure: np.ndarray, logit: np.ndarray) -> np.ndarray:
    """Evenly spaced beats over the whole stretch, fitted to a few beats, then to twice as many, until both ends are reached."""
    size, (slope, start) = len(beats), np.polyfit(np.arange(len(beats)), beats, 1)
    first, last, whole = 0, size - 1, False
    while not whole:
        low, high = np.ceil((-0.03 - start) / slope), np.floor((len(sure) / FPS - start) / slope)
        n = np.arange(first := max(first, low), (last := min(last, high)) + 1)
        whole = (first, last) == (low, high)
        heard = sharpen(place(start + slope * n, len(sure)), logit)
        on = (np.abs(heard - start - slope * n) < 0.03) & (sure[place(start + slope * n, len(sure))] > NEED)
        if on.sum() < 4:
            break
        slope, start = np.polyfit(n[on], heard[on], 1)
        first, last, size = first - size, last + size, 2 * size
    return start + slope * np.arange(np.ceil((-0.03 - start) / slope), np.floor((len(sure) / FPS - start) / slope) + 1)


def best_grids(gain: np.ndarray) -> list[tuple[int, int, int]]:
    """Which column explains which steps, (column, from, to), when each change of column costs SWITCH."""
    count, width = gain.shape
    held, rest = np.full(width, -np.inf), 0.0
    began, ended = np.zeros(gain.shape, bool), np.full(count, -1)
    for t in range(count):
        began[t] = max(rest, SWITCH / 2) - SWITCH > held
        held = np.maximum(held, max(rest, SWITCH / 2) - SWITCH) + gain[t]
        if held.max() > rest:
            ended[t], rest = held.argmax(), held.max()
    found, t = [], count - 1
    while t >= 0:
        if ended[t] < 0:
            t -= 1
            continue
        column, end = int(ended[t]), t
        while not began[t, column]:
            t -= 1
        found.append((column, t, end))
        t -= 1
    parts = []
    for column, a, b in found[::-1]:
        parts[-1:] = [(column, parts[-1][1], b)] if parts and parts[-1][0] == column else [*parts[-1:], (column, a, b)]
    return parts


def find_meter(down: np.ndarray) -> tuple[int, int, float]:
    """Beats in a bar, which beat is the first, and by how much it beats the next best one. `down` is the raw downbeat answer at each beat."""
    count, found = np.arange(len(down)), {}
    for size in (2, 3, 4):
        by_place = np.array([down[count % size == p].mean() for p in range(size)])
        order = np.sort(by_place)[::-1]
        found[size] = float(order[0] - order[1:].mean()), int(by_place.argmax()), float(order[0] - order[1])
    size = 3 if found[3][0] > max(found[2][0], found[4][0]) and len(down) > 8 else 4  # beats one and three alike: two to the bar is nearly always 4/4
    return size, *found[size][1:]


def name_beats(times: np.ndarray, steady: bool, beat: np.ndarray, down: np.ndarray) -> dict:
    """Tempo and bars of one run of beats."""
    raw, first_ones = beat[place(times, len(beat))], down[place(times, len(beat))]
    size, first, lead = find_meter(first_ones)
    gap = (times[-1] - times[0]) / (len(times) - 1)
    if size == 4 and gap < 0.5 and len(times) > 15:
        bars = first_ones[first::4]
        strong, uneven = int(raw[1::2].mean() > raw[::2].mean()), [abs(r[::2].mean() - r[1::2].mean()) for r in (raw, bars)]
        sure, half = chance(raw[strong::2]).mean(), chance(raw[1 - strong :: 2]).mean()
        if min(uneven) > 1.75 or half < 0.75 * sure and gap < 60 / 150:  # half beats are weaker, and so is every other bar of them
            return name_beats(times[strong::2], steady, beat, down) | {"halved": True} | ({"tempo_or": 60 / gap} if half > 0.8 else {})
    k = np.arange(len(times))
    sure = chance(raw)
    rows = [(max(float(t), 0.0), bool((i - first) % size == 0), int((i - first) // size + 1), float(c)) for i, t, c in zip(k, times, sure)]
    out = {"tempo": 60 / gap, "steady": steady, "size": size, "bars_unsure": lead < 1.5, "unsure": bool(sure.mean() < 0.7), "beats": rows}
    if gap < 60 / 160:  # some count such music at half the tempo, and a fast three as one
        out["tempo_or"] = 60 / gap / (2 if size == 4 else 3)
    if not steady:
        pace = 60 / hearing.mean_near(np.diff(times), 8)
        out["range"] = float(pace.min()), float(pace.max())
    return out


def weak_stretches(parts: list[dict], low: float, high: float) -> list[tuple[float, float]]:
    """Where a stretch of over 6 s has few sure beats while the rest has many."""
    share = np.zeros(int((high - low) * 10) + 1)
    for p in parts:
        for t, *_, sure in p["beats"]:
            share[min(int(max(t - low, 0) * 10), len(share) - 1)] += sure * 60 / p["tempo"]
    share = hearing.mean_near(share, 60) * 10
    found = [(max(low, low + a / 10 - 2), min(high, low + b / 10 + 2)) for a, b in hearing.runs(share < 0.75) if b - a > 60]
    return [] if (share < 0.75).mean() > 0.8 else found


AT_ONCE = 64  # beats: the spectra of all beats of an hour take gigabytes


def late_by(mono: np.ndarray, beats: list[float]) -> float | None:
    """Seconds from our beats to where the drums strike, if they do. The model puts the beats of a whole song up to 15 ms early or late."""
    half = 170 * RATE // 1000
    padded = np.pad(mono, half)
    starts, f = [min(int(t * RATE), len(mono)) for t in beats], np.fft.rfftfreq(2 * half, 1 / RATE)
    gains = [hearing.butterworth(low, high, 2)(f) for low, high in ((30, 150), (200, 2000), (3000, None))]
    levels = []
    for i in range(0, len(starts), AT_ONCE):
        around = np.fft.rfft(np.stack([padded[at : at + 2 * half] for at in starts[i : i + AT_ONCE]]))
        power = (np.square(np.fft.irfft(around * gain, 2 * half)).reshape(len(around), -1, RATE // 1000).mean(2) for gain in gains)
        levels.append([hearing.db(p + 1e-9)[:, half // 48 - 60 : half // 48 + 80] for p in power])
    best = (0.025, None)
    for level in np.concatenate(levels, 1):
        climb = level[:, 10:] - level[:, :-10]
        found = []
        for row, k in zip(level[climb.max(1) > 6], climb.argmax(1)[climb.max(1) > 6]):
            foot = row[max(0, k - 8) : k + 4].min()
            found.append((k + np.argmax(row[k : k + 40] > (foot + row[k : k + 40].max()) / 2) - 60) / 1000)
        if len(found) >= max(8, len(beats) / 2):
            best = min(best, (float(np.subtract(*np.percentile(found, [75, 25]))), float(np.median(found))), key=lambda b: b[0])
    return best[1]


def track_beats(mono: np.ndarray, spans: list[tuple[float, float]]) -> list[dict]:
    """Parts of one tempo: `tempo`, `beats` as (seconds, first of bar, bar, confidence)."""
    whole, parts = beat_logits(mono), []
    for low, high in spans:
        found = find_parts(whole, low, high)
        for a, b in weak_stretches(found, low, high):  # the model hears another song in the light of the one before it: let it hear this one alone
            i = int(a * FPS)
            alone = beat_logits(mono[i * hearing.RATE // FPS : int(b * hearing.RATE)])[:, : whole.shape[1] - i]
            old = whole[:, i : i + alone.shape[1]]
            if np.subtract(*(follow_beats(chance(row[0]))[1].mean() for row in (alone, old))) > 0.1:
                old[:] = alone
                found = find_parts(whole, low, high)
        parts += [p | {"span": (low, high)} for p in found]
    for p in parts:
        late = late_by(mono, [b[0] for b in p["beats"]])
        p["beats"] = [(max(0.0, t + (late or 0.0)), *row) for t, *row in p["beats"]]
        p["err"] = 20 if late is None else 8 if p["steady"] else 15
    for before, after in itertools.pairwise(parts):
        settle(mono, before, after)
    bar = 0
    for p in parts:
        shift = bar + 1 - p["beats"][0][2]
        p["beats"] = [(t, d, n + shift, c) for t, d, n, c in p["beats"]]
        bar = p["beats"][-1][2]
    return parts


def settle(mono: np.ndarray, before: dict, after: dict) -> None:
    """Move the change from one tempo to the next to where the sound makes it. The model listens ahead and counts the new tempo seconds too early.

    Both grids run on past the change. It lies where the drums strike on the old one before and on the new one after, where the sound as a whole
    changes, and rather on the first beat of a bar.
    """
    at, gap = after["beats"][0][0], 60 / max(before["tempo"], after["tempo"])
    low, high = max(at - 5, before["beats"][3][0]), min(at + 5, after["beats"][-4][0])
    if at - before["beats"][-1][0] > 90 / before["tempo"] or not low < at < high:  # something else lies between them
        return
    start = max(low - 1.5, 0)
    level = hearing.db(hearing.mel(mono[int(start * RATE) : int((high + 1.5) * RATE)])[0])  # a row every 5 ms
    level = np.maximum(level, np.percentile(level, 99) - 50)
    strikes = hearing.highest_near(np.pad(np.clip(level[4:] - level[:-4], 0, 25).mean(1), 2), 9)
    strikes = (strikes - np.median(strikes)) / max(np.ptp(np.percentile(strikes, [50, 95])), 1e-6)
    row = lambda t: np.clip(np.round((np.array(t) - start) * 200).astype(int), 0, len(level) - 1)
    old, new = count_on(before, low, high), count_on(after, low, high)
    here = [b for b in new if low <= b[0] <= high]
    parted = [[np.percentile(part, (20, 50, 90), 0) for part in (level[max(k - 300, 0) : k], level[k : k + 300])] for k in row([b[0] - 0.03 for b in here])]
    change = np.array([np.abs(a - b).mean() for a, b in parted])
    hits = [strikes[row([b[0] for b in beats])] for beats in (old, here)]
    stays = [hits[0][[low <= b[0] < t - gap / 2 for b in old]].sum() for t, *_ in here]
    worth = np.array(stays) + np.cumsum(hits[1][::-1])[::-1] + [b[1] for b in here] + 4 * change / max(change.max(), 1e-6)
    at = here[int(worth.argmax())][0]
    before["beats"] = [b for b in old if b[0] < at - gap / 2]
    after["beats"] = [b for b in new if b[0] >= at]


def count_on(part: dict, low: float, high: float) -> list[tuple]:
    """The beats of a part, and how they would go on before and after it, from `low` to `high`."""
    beats, size = part["beats"], part["size"]
    times, sure = [b[0] for b in beats], float(np.mean([b[3] for b in beats]))
    first, last = float(np.median(np.diff(times[:9]))), float(np.median(np.diff(times[-9:])))
    place = next((b[2] * size - i for i, b in enumerate(beats) if b[1]), size)  # counted in beats, a bar starts where it divides by its size
    added = [(-k, times[0] - k * first) for k in range(1, int((times[0] - low) / first) + 1)][::-1]
    later = [(len(beats) - 1 + k, times[-1] + k * last) for k in range(1, int((high - times[-1]) / last) + 1)]
    return [*((t, (i + place) % size == 0, (i + place) // size, sure) for i, t in added), *beats, *((t, (i + place) % size == 0, (i + place) // size, sure) for i, t in later)]


def find_parts(logits: np.ndarray, low: float, high: float, fastest: float = 215) -> list[dict]:
    whole, start = logits, int(low * FPS) / FPS
    logits = logits[:, int(low * FPS) : int(high * FPS)]
    beat, down = (hearing.highest_near(row, 3) for row in logits)  # a beat may fall between two steps
    near, count = chance(beat), len(beat)
    steps, worth = follow_beats(near, fastest)
    path = sharpen(np.round(steps).astype(int), logits[0])
    pulses = [(i, best_pulse(near[i : i + wide], fastest)) for wide in (400, WINDOW)[: 1 + (count > 400)] for i in range(0, max(count - wide // 2, 1), wide // 2)]
    grids = [even_grid((p + i) / FPS - LATE, near, logits[0]) for i, p in pulses if len(p) > 5]
    close = np.maximum(np.maximum(chance(logits[0]), near - OFF), hearing.highest_near(near, 3) - 0.4)  # a beat a little off its place is worth less
    gain = np.zeros((count, len(grids) + 1))
    for i, grid in enumerate(grids):
        gain[place(grid, count), i] = close[place(grid, count)] - NEED - FAST * (grid[1] - grid[0] < 60 / 150)
    gain[steps.astype(int), -1] = worth - LOOSE
    parts: list[dict] = []
    for i, first, last in best_grids(gain):
        times = [*grids, path][i]
        times = times[(place(times, count) >= first) & (place(times, count) <= last)]
        if len(times) > 5:
            p = name_beats(times, i < len(grids), beat, down)
            if parts and times[0] + start - parts[-1]["beats"][-1][0] < 0.15:  # one beat, claimed by both
                parts[-1]["beats"].pop()
            parts.append(p | {"beats": [(max(t + start, 0.0), *row) for t, *row in p["beats"]]})
    if len(parts) > 1 and all("halved" in p for p in parts):  # half beats fit many tempos: look again without them
        return find_parts(whole, low, high, 1.5 * max(p["tempo"] for p in parts))
    return parts


# ---- the same song again


def beat_prints(power: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """What sounds in both halves of each beat: dB per band against the mean of the beat. `power` has a row every 10 ms."""
    at = np.interp(np.arange(2 * len(beats) - 1) / 2, np.arange(len(beats)), beats)
    at = np.clip(np.round(at * 100).astype(int), 0, len(power))
    total = np.concatenate([np.zeros((1, power.shape[1])), np.cumsum(power, 0, dtype=np.float64)])
    level = hearing.db(np.diff(total[at], axis=0) / np.maximum(np.diff(at), 1)[:, None])
    level = np.maximum(level, level.max() - 50).reshape(len(beats) - 1, -1)
    return (level - level.mean(1, keepdims=True)).astype(np.float32)


def same_song(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether eight beats or more of one lie on the other within 3.8 dB, whatever is said over them. Two songs are further apart at every place."""
    for lag in range(8 - len(other), len(one) - 7):
        a, b = max(0, lag), min(len(one), len(other) + lag)
        if np.median(np.abs(one[a:b] - other[a - lag : b - lag]).mean(1)) < 3.8:
            return True
    return False


# ---- key


def chroma(mono: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strength of the 12 notes every 0.1 s, from spectral peaks: 65 to 2100 Hz, and the bass alone."""
    low = hearing.resample(mono, 1, 4)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(low, 2048), 4096)[::1200]
    f = np.fft.rfftfreq(4096, 4 / hearing.RATE)
    note = np.round(12 * np.log2(np.maximum(f, 1) / 440)).astype(int) % 12
    whole, bass = [], []
    for i in range(0, len(frames), 1024):
        size = np.abs(np.fft.rfft(frames[i : i + 1024] * np.hanning(4096)))
        size = np.sqrt(np.where(size == hearing.highest_near(size, 3, axis=1), size, 0))
        for a, b, out in ((65, 2100, whole), (38, 125, bass)):
            out.append(np.stack([size[:, (f > a) & (f < b) & (note == (p - 9) % 12)].sum(1) for p in range(12)], 1))
    return np.concatenate(whole), np.concatenate(bass)


def find_key(notes: np.ndarray, bass: np.ndarray) -> dict:
    """The best of 24 keys, its relative, and the lead over the next key that is not one of these two.

    A key and its relative hold the same notes, so the pair can be told, but which of the two is home is a guess: the one that fits better, where the
    bass rests. Many songs go round four chords that fit both, and a video starts anywhere in them.
    """
    total, deep = notes.sum(0), bass.sum(0)
    if total.max() <= 0:
        return {}
    fits = {(i, mode): np.corrcoef(np.roll(shape, i), total)[0, 1] for mode, shape in (("major", MAJOR), ("minor", MINOR)) for i in range(12)}
    i, mode = best = max(fits, key=fits.get)
    pair = best, (((i + 9) % 12, "minor") if mode == "major" else ((i + 3) % 12, "major"))
    lead = fits[best] - max(fit for key, fit in fits.items() if key not in pair)
    if lead < 0.05 or fits[best] < 0.5:
        return {}
    home, twin = (f"{NOTES[i]} {mode}" for i, mode in sorted(pair, key=lambda key: -fits[key] - 0.1 * deep[key[0]] / max(deep.max(), 1e-9)))
    return {"key": home, "or_key": twin, "key_lead": round(float(lead), 2)}


# ---- sections and character


def bar_levels(power: np.ndarray, bars: np.ndarray, hidden: list[Event]) -> np.ndarray:
    """dB per bar, eighth of the bar and band, nan where a sound that is `hidden` lies over the music. `power` has a row every 5 ms."""
    edges = np.concatenate([np.linspace(a, b, 8, endpoint=False) for a, b in itertools.pairwise(bars)] + [bars[-1:]])
    at = np.clip(np.round(edges * 200).astype(int), 0, len(power))
    total = np.concatenate([np.zeros((1, power.shape[1])), np.cumsum(power, 0, dtype=np.float64)])
    cells = hearing.db(np.diff(total[at], axis=0) / np.maximum(np.diff(at), 1)[:, None])
    for e in hidden:
        cells[(1000 * edges[1:] > e.start + 10) & (1000 * edges[:-1] < e.end)] = np.nan
    cells = cells.reshape(-1, 8, power.shape[1])
    return np.maximum(cells, np.nanmax(middle(cells), initial=-60) - 50)


def middle(cells: np.ndarray, least: int = 1) -> np.ndarray:
    """The median over the eighths of each bar that can be heard, nan where fewer than `least` can."""
    heard = np.isfinite(cells).sum(1)
    order = np.sort(cells, 1)  # nan comes last
    low, high = (np.take_along_axis(order, np.maximum(k, 0)[:, None], 1)[:, 0] for k in ((heard - 1) // 2, heard // 2))
    return np.where(heard >= least, (low + high) / 2, np.nan)


def unlike(cells: np.ndarray, dipped: np.ndarray) -> np.ndarray:
    """The share of the bands that play something else, for each two bars, nan where nothing can be compared.

    Every band is asked by its middle eighth, so what is heard over a part of a bar hardly counts. A bar in a dip is mostly compared by its shape: the depth of the dip is only known to a few dB.
    """
    rows = []
    for bar, dip in zip(cells, dipped):
        apart = middle(cells - bar, 2) / 6
        known = np.isfinite(apart)
        apart = np.where(known, apart, 0)
        shift = np.array([np.median(row[k]) if k.any() else 0 for row, k in zip(apart, known)]) * 0.75 * (dipped | dip)
        other = (np.minimum((apart - shift[:, None]) ** 2, 1) * known).sum(1) / np.maximum(known.sum(1), 1)
        rows.append(np.where(known.any(1), other, np.nan))
    return np.array(rows)


def section_starts(apart: np.ndarray) -> list[int]:
    """Bars where the music changes and stays changed: the split into even stretches that explains the most for the fewest cuts.

    A bar can be no further off than by half of its bands, or one full of effects would be a section.
    """
    total = np.pad(np.cumsum(np.cumsum(np.minimum(np.nan_to_num(apart), 0.5), 0), 1), ((1, 0), (1, 0)))
    best, came = [0.0], [0]
    for b in range(1, len(apart) + 1):
        a = np.arange(b)
        cost = np.array(best) + (total[b, b] - 2 * total[a, b] + total[a, a]) / (2 * (b - a)) + PRICE + SHORT * np.maximum(4 - b + a, 0) * (a > 0) * (b < len(apart))
        if 1 < b < len(apart):
            cost[-1] = np.inf  # one bar alone is an effect or a stop, unless the music starts or ends with it
        came.append(int(cost.argmin()))
        best.append(float(cost.min()))
    starts, b = [], len(apart)
    while b:
        b = came[b]
        starts.append(b)
    return starts[::-1]


def name_sections(cells: np.ndarray, centres: np.ndarray, first: list[int]) -> list[dict]:
    """`level` against the loudest section, `bass`, and a `label` where level and bass leave no doubt. Bassless sections of one name are one."""
    power, rows = 10 ** (cells / 10), []
    whole, low, high = (hearing.db(middle(power[:, :, of].sum(2)[..., None])[:, 0]) for of in (centres > 0, centres < 130, centres > 1000))
    for a, b in itertools.pairwise([*first, len(cells)]):
        n, heard = np.arange(b - a), np.isfinite(high[a:b])
        rise = np.polyfit(n[heard], high[a:b][heard], 1)[0] * (b - a - 1) if heard.sum() > 1 else 0.0
        level, deep = (float(np.nanmedian(row[a:b])) if np.isfinite(row[a:b]).any() else -99.0 for row in (whole, low))
        rows.append({"first": a, "bars": b - a, "level": level, "low": deep, "rise": rise})
    top, deep = max(r["level"] for r in rows), max(r["low"] for r in rows)
    for r in rows:
        r["bass"] = r["low"] > max(deep, r["level"]) - 12
        r["level"] -= top
    with_bass = [i for i, r in enumerate(rows) if r["bass"]]
    for before, r in itertools.pairwise(rows if not with_bass else []):
        if abs(r["level"] - before["level"]) >= 3:
            r["label"] = "louder" if r["level"] > before["level"] else "quieter"
    for i, r in enumerate(rows if with_bass else []):
        before, after = rows[i - 1] if i else None, rows[i + 1] if i + 1 < len(rows) else None
        rises = r["rise"] > 3 or before and not before["bass"] and r["level"] > before["level"] + 3
        if not r["bass"]:
            leads = not after or after["bass"] and after["level"] > r["level"] + 2
            r["label"] = "build" if rises and leads else "intro" if i < with_bass[0] else "break" if after or r["bars"] > 4 else "outro"
        elif before and before["label"] != "intro" and r["level"] > before["level"] + 2 and whole[r["first"]] - top > before["level"] + 2:
            r["label"] = "drop"
        elif not before and after and r["level"] < after["level"] - 6:
            r["label"] = "intro"
        elif before and not after and r["level"] < before["level"] - 6 and r["bars"] <= 4:
            r["label"] = "outro"
        else:
            r["label"] = "steady"
    out = rows[:1]
    for r in rows[1:]:
        if not with_bass or r["bass"] or out[-1]["bass"] or r["label"] != out[-1]["label"]:
            out.append(r)
        else:
            out[-1] |= {"level": max(out[-1], r, key=lambda one: one["bars"])["level"], "bars": out[-1]["bars"] + r["bars"]}
    return out


def stops(power: np.ndarray, voice: np.ndarray, beats: np.ndarray, hidden: list[Event]) -> list[tuple[float, float]]:
    """(start, end) in seconds of the moments the music is out: half of what plays there before and after is gone, in the bands the voice leaves
    readable. Sounds that are `hidden` say nothing about the music under them."""
    if len(beats) < 8:
        return []
    edges = np.interp(np.arange(8 * len(beats) - 7) / 8, np.arange(len(beats)), beats)
    at = np.clip(np.round(edges * 200).astype(int), 0, len(power))
    size = np.maximum(np.diff(at), 1)[:, None]
    now, talk = (np.diff(np.concatenate([np.zeros((1, p.shape[1])), np.cumsum(p, 0, dtype=np.float64)])[at], axis=0) / size for p in (power, voice))
    cells = hearing.db(now).reshape(-1, 8, power.shape[1])
    sides = [[np.median(part, 0) for part in (cells[max(0, i - 8) : i], cells[i + 1 : i + 9]) if len(part)] for i in range(len(cells))]
    usual = np.array([np.minimum(side[0], side[-1]) for side in sides]).reshape(now.shape)
    read = (usual > usual.max() - 40) & (usual > hearing.db(talk) - 5)
    fall = np.array([np.median(row[ok]) if ok.sum() > 2 else 0 for row, ok in zip(hearing.db(now) - usual, read)])
    out, plays = fall < -15, (fall > -10) & (read.sum(1) > 7)
    for e in hidden:
        plays[(1000 * edges[1:] > e.start) & (1000 * edges[:-1] < e.end)] = False
    found: list[list[int]] = []
    for a, b in hearing.runs(out):
        if found and (a - found[-1][1] < 8 or not plays[found[-1][1] : a].any()):  # a word or an effect hides what is between
            found[-1][1] = b
        else:
            found.append([a, b])
    longest = 8 * np.median(np.diff(beats))
    return [(float(edges[a]), float(edges[b])) for a, b in found if a and b < len(out) and edges[b] - edges[a] < longest and (np.sort(fall[a:b])[:3] < -28).sum() == 3]  # a last hit may ring on


def usual(level: np.ndarray) -> float:
    """How loud the stronger strokes are, in dB: a quarter of all half seconds reach more. `level` has a value every 5 ms."""
    return float(np.percentile([level[i : i + 100].max() for i in range(0, len(level), 100)], 75))


def without_bass(power: np.ndarray, centres: np.ndarray, low: float, high: float) -> list[tuple[float, float]]:
    """Stretches of a second or more of the music from `low` to `high`, in seconds, in which everything under 160 Hz stays far under its usual strokes."""
    rows = power[int(low * 200) : int(high * 200)]
    bass = hearing.db(rows[:, centres < 160].sum(1))
    if len(rows) < 400 or usual(bass) < usual(hearing.db(rows.sum(1))) - 20:  # it has none to miss
        return []
    return [(low + a / 200, low + b / 200) for a, b in hearing.runs(bass < usual(bass) - 12) if b - a >= 200 and b < len(rows)]


def sunk(power: np.ndarray, low: float, high: float) -> list[tuple[float, float]]:
    """Moments in which the music sinks by 20 dB or more and strikes again at once. In some music each beat is followed by such a gap: then it is its rhythm."""
    level = hearing.db(power[int(low * 200) : int(high * 200)].sum(1))
    if len(level) < 400:
        return []
    full = usual(level)
    found = [(low + a / 200, low + b / 200) for a, b in hearing.runs(level < full - 20) if a and 50 <= b - a <= 800 and level[b : b + 12].max(initial=-200) > full - 10]
    return found if len(found) <= (high - low) / 5 else []


def hides(voice: np.ndarray, music: np.ndarray, start: float, end: float) -> bool:
    """Whether the voice from `start` to `end` s was so loud that strokes of the music may have been taken out with it: not when it stays 6 dB under them. `voice`
    is what was taken out, `music` what is left of the whole song, both as power, a value every 5 ms."""
    return np.percentile(hearing.db(voice[int(start * 200) : int(end * 200) + 1]), 95) > usual(hearing.db(music)) - 6


def repeats(apart: np.ndarray) -> float:
    """The share of the bars that are played again one, two or four bars away, of those that can be compared. Loops and songs do that, the music of a
    film does not."""
    near = np.full(len(apart), np.nan)
    for step in (1, 2, 4):
        d = np.diagonal(apart, step)
        near[:-step] = np.fmin(near[:-step], d)
        near[step:] = np.fmin(near[step:], d)
    known = near[np.isfinite(near)]
    return float(np.mean(known < 0.2)) if len(known) else 0.0


def steps(power: np.ndarray, centres: np.ndarray, start: float, reach: float, more: bool) -> tuple[float, float, float]:
    """Where within `reach` seconds of `start` the sound gets louder (or quieter) at once, by how much, and by how much at `start` itself: half a second
    against half a second, in dB, the bass counting half again."""
    near = np.arange(max(int((start - reach) * 200), 100), min(int((start + reach) * 200), len(power) - 100))
    if len(near) < 2:
        return start, 0.0, 0.0
    size = np.zeros(len(near))
    for of, weight in ((centres > 0, 1), (centres < 130, 0.5)):
        sums = np.pad(np.cumsum(hearing.db(power[near[0] - 100 : near[-1] + 100][:, of].sum(1))), (1, 0))
        k = near - near[0] + 100
        size += weight * (sums[k + 100] - 2 * sums[k] + sums[k - 100]) / 100 * (1 if more else -1)
    best = int(size.argmax())
    return near[best] / 200, float(size[best]), float(size[np.abs(near - start * 200).argmin()])


def turns(power: np.ndarray, spoken: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """How much the music changes at every 50 ms, at once and for good: in level, in its bass, or in its bands on average, whichever changes most for its kind.

    The 2.5 s before are held against the 2.5 s after, and count for no more than what half a second on each side differs. The music is only heard
    between the words, which `spoken` marks: what is left of a voice changes with who speaks.
    """
    rows, kinds = len(power) // 10, [centres > 0, centres < 130, *((centres >= a) & (centres < b) for a, b in itertools.pairwise((130, 400, 1000, 2500, 6000, 20000)))]
    level = hearing.db(np.stack([power[: rows * 10, of].sum(1).reshape(rows, 10).mean(1) for of in kinds], 1))
    level = np.maximum(level, np.percentile(level, 95, axis=0) - 45)
    level[spoken[:rows]] = np.nan

    def change(count: int) -> np.ndarray:
        around = np.sort(np.lib.stride_tricks.sliding_window_view(np.pad(level, ((count, count), (0, 0)), constant_values=np.nan), count, 0), 2)
        known = np.isfinite(around).sum(2)
        middle = np.take_along_axis(around, (0.6 * np.maximum(known - 1, 0)).astype(int)[..., None], 2)[..., 0]
        middle[known < 0.4 * count] = np.nan  # a second of music alone, or it is no witness
        return middle[count : count + rows] - middle[:rows]

    lasting, sudden = change(50), change(10)
    size = np.nan_to_num(np.where(lasting * sudden > 0, np.minimum(np.abs(lasting), 1.3 * np.abs(sudden)), 0))
    return np.maximum.reduce([size[:, 0] / 5, size[:, 1] / 10, size[:, 2:].mean(1) / 7])


def settled(moments: np.ndarray, change: np.ndarray, power: np.ndarray, centres: np.ndarray, at: float, bars: np.ndarray, effects: list[Event]) -> tuple[float, bool] | None:
    """When a border found in another way really is, in seconds, and whether it is in doubt: at the nearest of the `moments` at which the sound changes, by
    `change`. A faint one must lie where the border was found. None without one: then there is no border."""
    far = np.abs(moments - at)
    clear = (change >= CLEAR) & (far < 1.6)
    fits = clear if clear.any() else far < 0.3
    if not fits.any():
        return None
    at = float(moments[np.where(fits, far, np.inf).argmin()])
    line = float(bars[np.abs(bars - at).argmin()])
    if abs(line - at) >= 0.3:
        line = None
    when, size, here = max((steps(power, centres, line or at, 0.4, more) for more in (True, False)), key=lambda s: s[1])
    near = any(e.start < 1000 * max(at, when) + 500 and e.end > 1000 * min(at, when) - 500 for e in effects)
    return line if line and (here > 0.5 * size or near) else when, not clear.any()  # an editor may have laid the change beside the bar line


def swells(job: Job, power: np.ndarray, voice: np.ndarray, centres: np.ndarray, low: float, high: float) -> list[dict]:
    """Music without bars that repeat has no intro and no drop: only where it gets louder or quieter, or its bass comes and goes, at the moment it does."""
    first, count = int(low * 200), int((high - low) * 4)
    if count < 12:
        return []
    tone, talk = (p[first : first + 50 * count].reshape(count, 50, -1).mean(1) for p in (power, voice))
    ends = 1000 * low + 250 * np.arange(1, count + 1)
    within = lambda e: (ends > e.start - 250) & (ends - 250 < e.end + 250)
    spoken, dipped = np.zeros(count, bool), np.zeros(count)
    for e in job.of("word"):
        spoken |= within(e)
    for e in job.of("duck"):
        dipped[within(e)] = e.data["depth"]
    tone = tone / 10 ** (dipped / 10)[:, None]  # as it is heard: in the pauses of a long dip it may be back
    level, pauses = hearing.db(tone.sum(1)), np.sum(~spoken)
    told = (dipped > 0) & spoken  # that music makes way for the voice is not its own doing
    if spoken.any() and pauses > 7 and np.median(level[~spoken]) - np.median(level[spoken]) > 8:
        told = spoken
        if pauses < 0.15 * count:  # and too little is left to judge it by
            return []
    sound = []
    for of in (centres > 0, centres < 130):
        level, hidden = tone[:, of].sum(1), 0.06 * talk[:, of].sum(1)  # what stays behind of a voice
        clear = np.flatnonzero((level > hidden) & ~told)
        if len(clear) < 0.4 * (~told).sum() or len(clear) < 8:  # all of it lies under a voice
            return []
        level = hearing.db(level)
        between = np.interp(np.arange(count), clear, level[clear])
        gone = level < between - 26  # no dip is that deep: the music is out, whatever is said over it
        level = np.where(told & ~gone, between, np.minimum(level, between))  # what is left of a voice can only add to it
        if of.all():
            known = np.union1d(clear, np.flatnonzero(gone))
        sound.append(np.maximum(level, level.max() - 40))
    # the split into even stretches of 1.5 s or more that explains the most, a step in the bass counting half
    rows = np.stack(sound, 1) / (4, 8)
    total, square = (np.pad(np.cumsum(x, 0), ((1, 0), (0, 0))) for x in (rows, rows**2))
    best, came = [0.0] + [np.inf] * 5, [0] * 6
    for b in range(6, count + 1):
        a = np.arange(b - 5)
        cost = np.array(best)[a] + (square[b] - square[a] - (total[b] - total[a]) ** 2 / (b - a)[:, None]).sum(1) + CHANGE
        came.append(int(cost.argmin()))
        best.append(float(cost.min()))
    edges = [count]
    while edges[-1]:
        edges.append(came[edges[-1]])
    parts = []
    for a, b in itertools.pairwise(edges[::-1]):
        if np.sum((known >= a) & (known < b)) < 0.4 * (b - a):  # nobody can hear what it does there
            continue
        level, n = sound[0][a:b], np.arange(b - a)
        drift = (b - a) * np.polyfit(n, level, 1)[0] * (abs(np.corrcoef(n, level)[0, 1]) > 0.7) if np.ptp(level) else 0
        way = "swells" if drift > 9 else "fades" if drift < -9 else ""
        begin, end = ([float(np.median(x[i:j])) for x in sound] for i, j in ((a, a + 4 if way else b), (b - 4 if way else a, b)))
        parts.append((a, begin, end, way, drift))
    if not parts:
        return []
    a, _, end, way, drift = parts[0]
    out = [{"start": low + a / 4, "level": end[0], "low": end[1], "label": way, "drift": drift}]
    for a, begin, end, way, drift in parts[1:]:
        more, bass = begin[0] - out[-1]["level"], begin[1] - out[-1]["low"]
        both = more + bass / 2
        sudden = ("louder" if more > 0 else "quieter") if abs(more) >= 4 and more * both > 0 else "bass in" if bass > 0 else "bass out"
        if abs(more) < 5 and abs(bass) < 10:
            if not way:
                continue
            sudden = ""
        slowly = "swells" if both > 0 else "fades"
        if way == slowly:  # it only goes on the way it went
            sudden = ""
        when = at = (first + 50 * a) / 200
        if sudden:
            when, size, _ = steps(power, centres, at, 1, both > 0)
            if size < 6:
                sudden, way, when = "", slowly, at
        if way == slowly and out[-1]["label"] in ("", way) and abs(out[-1]["drift"]) > 4 and (out[-1]["drift"] > 0) == (both > 0):  # one long swell
            out[-1] |= {"level": end[0], "low": end[1], "label": way}
        elif when > out[-1]["start"] + 1:
            level = begin if sudden and way else end  # a hit that dies away is as loud as it strikes
            out.append({"start": when, "level": level[0], "low": level[1], "label": sudden or way, "drift": drift})
    if len(out) < 2 and not out[0]["label"]:
        return []
    loud, deep = max(r["level"] for r in out), max(r["low"] for r in out)
    for r in out:
        r["level"], r["bass"] = r["level"] - loud, r["low"] > deep - 12
    out[0]["label"] = out[0]["label"] or ("quiet" if out[0]["level"] < -6 else "loud")
    return out


def patterns(job: Job, power: np.ndarray, centres: np.ndarray, low: float, high: float, moments: np.ndarray, change: np.ndarray) -> list[dict]:
    """The sections of music whose bars repeat, with their start in seconds: where the bars become others and the sound changes as well, at one of the
    `moments` by that `change`. None for other music."""
    downs = np.array([e.start / 1000 for e in job.of("beat") if e.data["down"] and low <= e.start / 1000 < high])
    if len(downs) < 2:
        return []
    gap, effects = float(np.median(np.diff(downs))), job.of("effect")
    bars = np.concatenate([np.arange(downs[0] - gap, low - 0.3 * gap, -gap)[::-1], downs, np.arange(downs[-1] + gap, high + 0.3 * gap, gap)])
    whole = bar_levels(power, bars, effects)
    cells = bar_levels(np.add.reduceat(power, np.arange(0, power.shape[1], 6), axis=1), bars, effects)
    centre = 500 * (bars[:-1] + bars[1:])
    for e in job.of("fade_in", "fade_out"):  # what fades out is what played before, what fades in is what comes next
        inside, clear = np.flatnonzero((centre > e.start) & (centre < e.end)), np.flatnonzero(centre >= e.end if e.kind == "fade_in" else centre <= e.start)
        if len(inside) and len(clear):
            near = clear[0] if e.kind == "fade_in" else clear[-1]
            cells[inside], whole[inside] = cells[near], whole[near]
    dipped = np.zeros(len(cells))  # ms of each bar
    for e in job.of("duck"):
        dipped += np.maximum(np.minimum(1000 * bars[1:], e.end) - np.maximum(1000 * bars[:-1], e.start), 0)
    apart = unlike(cells, dipped > 300 * np.diff(bars))
    if repeats(apart) < 0.45:
        return []
    starts, told = [0], [(low, False)]
    for i in section_starts(apart)[1:]:
        at, doubt = settled(moments, change, power, centres, bars[i], bars, effects) or (None, False)
        here = at and int(np.abs(bars - at).argmin())  # the bar line next to it, for the names
        if at and starts[-1] < here < len(whole):
            starts.append(here)
            told.append((at, doubt))
    rows = name_sections(whole, centres, starts)
    halves = (10 ** (whole / 10)).sum(2).reshape(-1, 4)  # of each bar
    heard = np.isfinite(halves).sum(1)
    halves = np.where(heard, hearing.db(np.nansum(halves, 1) / np.maximum(heard, 1)), np.nan)
    for r, end in zip(rows, [*(r["first"] for r in rows[1:]), len(whole)]):
        level = halves[2 * r["first"] : 2 * end]
        n = np.flatnonzero(np.isfinite(level))
        a, b = 1000 * bars[r["first"]], 1000 * bars[end]
        under_talk = sum(max(min(w.end, b) - max(w.start, a), 0) for w in job.of("word")) > 0.5 * (b - a)
        if r.get("label") == "steady" and not under_talk and len(n) > 3 and abs(np.corrcoef(n, level[n])[0, 1]) > 0.8:
            drift = np.polyfit(n, level[n], 1)[0] * len(level)
            r["label"] = "swells" if drift > 6 else "fades" if drift < -6 else "steady"
    for r in rows:
        r["start"], r["doubt"] = told[starts.index(r["first"])]
    deep = hearing.db(power[int(low * 200) : int(high * 200)][:, centres < 130].sum(1))
    at = int(np.argmax(deep > np.percentile(deep, 75) - 12))
    came = low + at / 200
    if rows[0]["bass"] and 100 < at < 200 * gap and deep[: at - 10].max() < np.percentile(deep, 75) - 25 and not any(abs(e.start - 1000 * came) < 100 for e in effects):
        before, after = (hearing.db(power[int(200 * a) : int(200 * b)].sum(1).mean()) for a, b in ((low, came), (came, came + gap)))  # it opens without its bass for less than a bar
        rows[0]["start"] = came
        rows.insert(0, {"start": low, "level": min(rows[0]["level"] + float(before - after), 0.0), "bass": False, "label": "intro"})
    return rows


def talked_over(job: Job) -> bool:
    """Whether words cover so much of the time, a quarter, that what they hide may be all there was: nothing found is no fact then."""
    return sum(w.end - w.start for w in job.of("word")) > job.media.duration_ms / 4


def add_sections(job: Job, power: np.ndarray, voice: np.ndarray, centres: np.ndarray) -> None:
    """Where the music changes, and where it is out for a moment. The sound stage calls it when dips, fades and effects are known, with the
    spectrum of the music alone, the voice taken out and dips lifted, and with that of the voice."""
    spans: list[list[float]] = []
    for e in job.of("music"):
        if spans and e.start / 1000 - spans[-1][1] < 1:  # another tempo, not another start
            spans[-1][1] = e.end / 1000
        else:
            spans.append([e.start / 1000, e.end / 1000])
    for low, high in spans:
        spoken = np.zeros(int((high - low) * 20) + 1, bool)
        for w in job.of("word"):
            spoken[max(int((w.start / 1000 - low - 0.05) * 20), 0) : max(int((w.end / 1000 - low + 0.1) * 20) + 1, 0)] = True
        change = turns(power[int(low * 200) : int(high * 200)], spoken, centres)
        tops = hearing.peaks(change, FAINT, 30)
        rows = patterns(job, power, centres, low, high, low + tops / 20, change[tops]) or swells(job, power, voice, centres, low, high)
        beats = np.array([e.start / 1000 for e in job.of("beat") if low <= e.start / 1000 < high])
        silent = stops(power, voice, beats, job.of("effect"))
        song, deep = slice(int(low * 200), int(high * 200)), centres < 160
        silent += [(a, b) for a, b in sunk(power, low, high) if not any(a < d and b > c for c, d in silent) and not hides(voice.sum(1), power[song].sum(1), a, b)]
        for r in rows:  # what begins with a stop begins when the music is back
            r["start"] = next((b for a, b in silent if a - 0.5 < r["start"] < b), r["start"])
        for r, end in zip(rows, [*(r["start"] for r in rows[1:]), high]):
            data = {"level": round(r["level"], 1), "bass": bool(r["bass"])} | ({"label": r["label"]} if "label" in r else {})
            job.events.append(Event("music", "section", r["start"] * 1000, end * 1000, 0.5 if r.get("doubt") else 0.8, 30, "spectrum per bar", data))
        for a, b in silent:
            job.events.append(Event("music", "stop", a * 1000, b * 1000, 0.8, 60, "level against nearby beats"))
        for a, b in without_bass(power, centres, low, high):
            if not any(c <= a + 0.1 and b <= d + 0.1 for c, d in silent) and not hides(voice[:, deep].sum(1), power[song][:, deep].sum(1), a, b):
                job.events.append(Event("music", "bass_out", a * 1000, b * 1000, 0.8, 20, "level under 160 Hz"))
    found = any(e.kind == "section" for e in job.events)
    if spans and talked_over(job):
        words = f"changes of the music under the words: {'some' if found else 'none found, but they'} can be missed"
        job.events.append(Event("music", "gap", 0, job.media.duration_ms, by="music", data={"what": words}))
    elif spans and not found:
        job.absent.append("changes of section in the music")


def only_what_is_heard(job: Job) -> None:
    """Takes back what was told of music under a voice after its bass has gone for good. Between quick words nobody can tell whether it plays on, and a room
    takes the place of music for the sound names."""
    share = lambda kind, a, b: sum(max(min(e.end, b) - max(e.start, a), 0) for e in job.of(kind)) / max(b - a, 1)
    songs: list[list[float]] = []
    for e in job.of("music"):
        if songs and e.start - songs[-1][1] < 1000:
            songs[-1][1] = e.end
        else:
            songs.append([e.start, e.end])
    for low, high in songs:
        end = next((e.start for e in job.of("bass_out") if low + 1000 < e.start < high - 4000 and share("bass_out", e.start, high) > 0.8 and share("word", e.start, high) > 0.5), high)
        if end == high:
            continue
        kept = []
        for e in job.events:
            if e.kind in ("music", "beat", "section", "stop", "bass_out", "duck") and low <= e.start and e.end <= high:
                if e.start >= end:
                    continue
                e.end = min(e.end, end)
            kept.append(e)
        job.events = [*kept, Event("music", "gap", end, high, by="music", data={"what": "music may play on softly under the voice"})]


def add_swaps(job: Job) -> None:
    """Where each piece of music can be cut or looped. Not where a word or an effect runs across the cut."""
    over, downs = job.of("word", "effect"), np.array([e.start for e in job.of("beat") if e.data.get("down")])
    for e in job.of("music"):
        bars = downs[(downs >= e.start) & (downs < e.end)]
        if not 3 < len(bars) < 256:
            continue
        gap = float(np.median(np.diff(bars)))
        bars = np.array([t for t in bars if t + gap < e.end + 50 and not any(x.start < t + 30 and x.end > t - 30 for x in over)])
        cut = slice(int(e.start * 48), int(e.end * 48))
        groups = len(bars) > 1 and swaps(job.audio[cut].mean(1) - job.once(hearing.voice)[cut], (bars - e.start) / 1000, gap / 1000)
        if groups:
            e.data["swaps"] = [[round(float(bars[i]), 1) for i in group] for group in groups]


def swaps(mono: np.ndarray, bars: np.ndarray, gap: float) -> list[list[int]]:
    """Groups of bars that can take each other's place, the largest first: from the start of each the music can go on at the start of any other.

    What follows must be what would have come, for a whole bar of `gap` seconds: the same at every moment and as loud, in the bass, the middle and the
    top alike. Copies of a loop reach 0.98 and more, bars that are only played alike stay under 0.95.
    """
    second, size = hearing.RATE // 4, 2048
    low = np.pad(hearing.resample(mono, 1, 4), (size // 2, size + int(2 * gap * second)))
    window, frames = np.hanning(size).astype(np.float32), np.lib.stride_tricks.sliding_window_view(low, size)
    moments = (bars * second).astype(int) + np.arange(0, int(gap * second), second // 20)[:, None]  # every 50 ms, for each bar
    sizes = np.sqrt(np.abs(np.fft.rfft(frames[moments] * window)[:, :, :1000])).astype(np.float32)
    ranges = [sizes[:, :, of] for of in (slice(10, 43), slice(43, 342), slice(342, 1000))]  # up to 250, 2000 and 5900 Hz
    loud = [np.linalg.norm(rows, axis=2) for rows in ranges]
    levels = [hearing.db((length**4).sum(0)) for length in loud]
    same = np.ones((len(bars), len(bars)), bool)
    for rows, length, level in zip(ranges, loud, levels):
        weight = length[:, :, None] * length[:, None]
        alike = rows @ rows.transpose(0, 2, 1) / np.maximum(weight, 1e-9)
        worst = np.sort(np.where(weight > 0.3 * weight.max(0), alike, 1), 0)[: max(1, len(alike) // 8)].mean(0)
        fits = ((weight * alike).sum(0) / np.maximum(weight.sum(0), 1e-9) > 0.95) & (worst > 0.9) & (np.abs(level[:, None] - level) < 1.5)
        same &= fits | (np.maximum(level[:, None], level) < np.max(levels) - 30)  # too soft to matter
    groups, left = [], list(range(len(bars)))
    while left:
        group = [max(left, key=lambda i: same[i, left].sum())]  # round the bar that most are like
        for i in left:
            if i not in group and same[i, group].all():
                group.append(i)
        left = [i for i in left if i not in group]
        groups.append(sorted(group))
    return sorted((g for g in groups if len(g) > 1), key=lambda g: (-len(g), g))


def pulse(mono: np.ndarray, words: list[tuple[float, float]], low: float, high: float) -> tuple[float, float] | None:
    """The gap of the even grid that notes keep without any drums, and the first place on it, in s. None if there is no such grid.

    Heard only between the words. Notes close together say the same thing once, so every two seconds are one witness. On real notes that were shifted at
    random to have no grid, luck passes once in 150 times.
    """
    if not 6 < high - low < 300:
        return None
    size, second = 1024, hearing.RATE // 4
    part = hearing.resample(mono[int(low * hearing.RATE) : int(high * hearing.RATE)], 1, 4)
    frames = np.lib.stride_tricks.sliding_window_view(part, size)[:: second // 100]
    bins, window = slice(8, 430), np.hanning(size).astype(np.float32)  # 94 Hz to 5 kHz, fine enough to part the notes
    level = np.concatenate([hearing.db(np.square(np.abs(np.fft.rfft(frames[i : i + 1024] * window)[:, bins]))) for i in range(0, len(frames), 1024)])
    level = np.maximum(level, np.percentile(level, 99.8) - 60)
    rise = np.pad(np.partition(np.clip(level[6:] - level[:-6], 0, 25), -25, 1)[:, -25:].mean(1), 3)  # a note lifts a few bins, noise all of them a little
    tops = np.flatnonzero((rise == hearing.highest_near(rise, 13)) & (rise > hearing.rank_near(rise, 30, 61) + 2))  # a bump on the way down is no note
    at = low + tops / 100 + size / 2 / second + 0.028  # the window feels a note that long before its middle is there
    at = at[[not any(a - 0.06 < t < b + 0.12 for a, b in words) for t in at]]
    if len(at) < 12:
        return None
    witnesses = np.split(at, np.flatnonzero(np.diff(at // 2)) + 1)

    def agree(rates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each rate: how well the witnesses agree on where its grid lies, the share of the notes that are on it, and where it lies."""
        each = np.array([np.exp(2j * np.pi * np.outer(rates, notes)).sum(1) for notes in witnesses])
        whole = each.sum(0)
        return np.square(np.abs(whole)) / np.square(np.abs(each)).sum(0), np.abs(whole) / len(at), np.angle(whole) / (2 * np.pi)

    rates = np.arange(0.8, 5, 0.1 / (high - low))
    score, share, _ = agree(rates)
    best = int(np.argmax(score * (share > 0.5)))
    if share[best] <= 0.5 or score[best] < np.log(21 * (high - low)):
        return None
    rate = rates[best]
    for slower in (rate / 3, rate / 2):  # a grid also fits all that lie between its places
        if slower > 0.8 and agree(np.array([slower]))[1][0] > 0.9 * share[best]:
            rate = slower
            break
    place = agree(np.array([rate]))[2][0]
    return 1 / rate, (np.ceil(low * rate - place) + place) / rate


def describe(power: np.ndarray, centres: np.ndarray, beat: bool, alone: np.ndarray) -> str | None:
    """What the music is made of, in words that were measured. Only the rows where it is `alone` count: a voice has a bass and hits of its own."""
    if alone.sum() < 200:
        return None
    hits = np.maximum(np.diff(hearing.db(power + power.max() * 1e-6), axis=0), 0).mean(1)
    per_second = alone[hearing.peaks(hits, max(3.0, 4 * np.median(hits[alone[1:]])), 8) + 1].sum() / (alone.sum() / 100)
    power = power[alone]
    share = power.mean(0) / power.mean()  # per band
    bass = hearing.db(power[:, centres < 130].sum() / power.sum())
    bright = float((np.log2(centres) * np.sqrt(share)).sum() / np.sqrt(share).sum())
    words = [f"{per_second:.0f} hits a second"] if per_second >= 0.7 else [] if beat else ["no clear hits"]
    words += ["strong bass" if bass > -4 else "light bass" if bass < -10 else "bass"]
    words += ["bright"] if bright > 10.6 else ["dark"] if bright < 9.4 else []
    return ", ".join(words)


def ahead(job: Job) -> tuple | None:
    """All that needs no words and so can be worked out before they are known. None in silence."""
    mono = job.audio.mean(1)
    if not len(mono) or np.abs(mono).max() < 1e-4:
        return None
    try:
        spans, scores = music_spans(job)
    except models.Missing as problem:  # then the beat has to tell
        spans, scores = [(0.0, len(mono) / RATE)], problem
    return spans, scores, *((*hearing.mel(mono, 2048, 480, 40), *chroma(mono), track_beats(mono, spans)) if spans else ())


def run(job: Job) -> None:
    heard = job.once(ahead)
    if not heard:
        job.absent.append("music: the sound track is silent")
        return
    spans, scores, *more = heard
    named = not isinstance(scores, models.Missing)
    if not named:
        job.warnings.append(f"Only music with a clear beat for 10 s was looked for: {scores}.")
    if not spans:
        job.absent.append("music, and so beats, tempo and key")
        return
    mono, (power, centres, notes, bass, parts) = job.audio.mean(1), more
    notes, alone = notes.copy(), np.ones(len(power), bool)
    for e in job.of("word"):  # a voice sings its own notes
        notes[int(e.start / 100) : int(e.end / 100) + 1] *= 0.1
        alone[max(int(e.start / 10) - 10, 0) : int(e.end / 10) + 15] = False
    likely = sorted(((float(scores[hearing.names().index(n)]), n) for n in INSTRUMENTS if n in hearing.names()), reverse=True) if named else []
    names = [[n, round(s, 2)] for s, n in likely[:3] if s > 0.08]
    found = []
    for low, high in spans:
        mine = [p for p in parts if p["span"] == (low, high)]
        beats = [b[0] for p in mine for b in p["beats"]]
        whole = trim((low, high), power)
        for a, b in [*([whole] if named else []), *([(beats[0], beats[-1])] if beats else [])]:  # a tone after the music can draw its span out
            if is_music(mono[int(a * hearing.RATE) : int(b * hearing.RATE)], [t - a for t in beats]):
                mine = [p for p in mine if np.mean([b[3] for b in p["beats"]]) > 0.5]
                sure = [b[0] for p in mine for b in p["beats"] if b[3] > 0.8]
                a, b = min([a, *sure[:1]]), max([b, *sure[-1:]])
                b = end_under_voice(job, power, alone, a, b)  # the beat model counts on for a moment when the music is out
                for p in mine:
                    p["beats"] = [row for row in p["beats"] if a <= row[0] <= b]
                if named or mine and b - a >= 10:  # talk keeps a beat as well, for some seconds
                    found.append((a, b, [p for p in mine if p["beats"]]))
                break
    if not found:
        job.absent.append(f"music{'' if named else ' with a clear beat'}, and so beats, tempo and key")
        return
    known: list[tuple[float, np.ndarray, list[Event]]] = []
    for low, high, mine in found:
        if not mine:
            late = job.media.offset / 1000
            data, conf, where = {"tempo": None}, 0.6, f"music from {low + late:.0f} to {high + late:.0f} s"
            if even := pulse(mono, [(e.start / 1000, e.end / 1000) for e in job.of("word")], low, high):
                tempo, conf = 60 / even[0], 0.5
                data = {"tempo": round(tempo, 1), "steady": True} if tempo < 151 else {"tempo": round(tempo / 2, 1), "tempo_or": round(tempo, 1), "steady": True}
                job.absent.append(f"the beats of the {where}: no drums, only notes on an even grid of {even[0]:.3f} s, one at {even[1] + late:.2f} s")
            else:
                job.absent.append(f"a beat in the {where}")
            add_music(job, low, high, data, notes, bass, power, centres, alone, names, conf)
        songs: list[list[dict]] = []
        for p in mine:
            if songs and abs(p["tempo"] / songs[-1][0]["tempo"] - 1) < 0.015 and p["size"] == songs[-1][0]["size"]:
                songs[-1].append(p)  # the same tempo from another place: the music was cut or held there
            else:
                songs.append([p])
        for i, song in enumerate(songs):
            p = max(song, key=lambda p: len(p["beats"]))
            a = low if not i else song[0]["beats"][0][0]
            b = high if i + 1 == len(songs) else songs[i + 1][0]["beats"][0][0]
            data = {"tempo": round(p["tempo"], 1), "beats_per_bar": p["size"], "steady": all(p["steady"] for p in song)}
            if "tempo_or" in p:
                data["tempo_or"] = round(p["tempo_or"], 1)
            if "range" in p:
                data["tempo_range"] = [round(t) for t in p["range"]]
            if len(song) > 1:
                data["jumps"] = [round(p["beats"][0][0] * 1000) for p in song[1:]]
            if p["bars_unsure"]:
                data["bars_unsure"] = True
            add_music(job, a, b, data, notes, bass, power, centres, alone, names, 0.5 if p["unsure"] or not named else 0.9)
            prints = beat_prints(power, np.array([row[0] for p in song for row in p["beats"]]))
            again = next((k[2] for k in known if abs(k[0] / p["tempo"] - 1) < 0.01 and same_song(k[1], prints)), None)
            if again:
                again.append(job.events[-1])
            else:
                known.append((p["tempo"], prints, [job.events[-1]]))
            for at, down, bar, conf, err in ((*row, p["err"]) for p in song for row in p["beats"]):
                job.events.append(Event("music", "beat", at * 1000, at * 1000, conf, err, "beat model", {"down": down, "bar": bar}))
    for number, times in enumerate((k[2] for k in known if len(k[2]) > 1), 1):
        for e in times:
            e.data["same"] = number


def add_music(job: Job, low: float, high: float, data: dict, notes, bass, power, centres, alone, names, conf: float) -> None:
    data |= find_key(notes[int(low * 10) : int(high * 10)], bass[int(low * 10) : int(high * 10)])
    rows = slice(int(low * 100), int(high * 100))
    data |= {"character": describe(power[rows], centres, bool(data.get("tempo")), alone[rows]), "labels": names}
    job.events.append(Event("music", "music", low * 1000, high * 1000, conf, 1000, "sound names, beat model", {k: v for k, v in data.items() if v is not None}))
