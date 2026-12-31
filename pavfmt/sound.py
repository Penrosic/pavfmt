"""Everything heard that is not a word or a tune: effects, ambience, silence, fades, ducking, loudness."""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from . import hearing
from .core import Event, Job
from .hearing import RATE, db, levels, runs

STEP = 5  # ms between rows of the spectrum effects are found in
LEFT = 0.03  # share of the voice's power that may stay behind when it is taken out
SURE = 0.7  # effects are reported from here on: on mixes with known effects this kept 94 % of the real ones and 92 % of what it kept was real
GROUPS = ((0, 160), (160, 700), (700, 3000), (3000, 20000))  # Hz: a sound may fill only one of these
# Names that say nothing about an effect. The tagger lists all of music in one block, bells and gongs included.
DULL = ["Speech", "Male speech", "Female speech", "Conversation", "Narration", "Speech synthesizer", "Silence", "Sound effect", "Inside", "Outside", "Vehicle", "Sine wave", "Field recording", "Noise", "Effects unit"]
MUSIC_BLOCK = ("Music", "Scary music")
RINGING = ["Bell", "Church bell", "Jingle bell", "Bicycle bell", "Tuning fork", "Chime", "Wind chime", "Gong", "Cymbal", "Glockenspiel", "Tubular bells"]
# Names that settle a shape the measurements leave open.
TELLS = {"Whoosh": "whoosh", "Thump": "impact", "Boom": "impact", "Explosion": "impact", "Slam": "impact", "Bang": "impact", "Plop": "pop", "Tick": "click"}
TELLS |= dict.fromkeys(RINGING[:6] + ["Ding", "Ping", "Beep", "Doorbell", "Ding-dong"], "tone")

# BS.1770 loudness weighting at 48 kHz: a shelf for the head, then a high-pass.
WEIGHTING = np.array(
    [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
        [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
    ]
)


# ---- the whole track


def loudness(sound: np.ndarray) -> dict:
    """Integrated loudness, true peak and range as EBU R 128 defines them."""
    power = np.cumsum(np.square(signal.sosfilt(WEIGHTING, sound, axis=0)).sum(1))
    power = np.concatenate([[0], power])

    def windows(seconds: float) -> np.ndarray:
        size = int(seconds * RATE)
        ends = np.arange(size, len(power), RATE // 10)
        return (power[ends] - power[ends - size]) / size

    def gated(p: np.ndarray, below: float) -> np.ndarray:
        p = p[db(p) - 0.691 > -70]
        return p[db(p) > db(p.mean()) + below] if len(p) else p

    peak = max(np.abs(signal.resample_poly(sound[:, c], 4, 1)).max() for c in range(2))
    facts = {"peak": round(20 * float(np.log10(max(peak, 1e-6))), 1)}
    if len(kept := gated(windows(0.4), -10)):
        facts["lufs"] = round(float(db(kept.mean())) - 0.691, 1)
    if len(kept := gated(windows(3), -20)) > 20:
        facts["range"] = round(float(np.ptp(np.percentile(db(kept), [10, 95]))), 1)
    return facts


def silences(level: np.ndarray) -> list[tuple[float, float]]:
    """Stretches of at least 200 ms under -60 dBFS. `level` is one value each 10 ms."""
    return [(a * 10, b * 10) for a, b in runs(level < -60) if b - a >= 20]


def fades(level: np.ndarray) -> list[tuple[str, float, float]]:
    """A steady climb out of silence at the start, a steady fall into it at the end, 0.4 to 6 s long.

    A fade is a held level times a straight or curved ramp. The ramp that fits best wins, if it fits well.
    """
    def miss(gap: np.ndarray) -> float:  # an effect on top is no reason to refuse
        return float(np.sqrt(np.mean(np.clip(gap, -6, 6) ** 2)))

    found = []
    for kind, line in (("fade_out", level), ("fade_in", level[::-1])):
        loud = np.flatnonzero(line > max(-60, line.max() - 50))
        if len(loud) < 100 or line[max(0, len(line) - 10) :].max() > line.max() - 20 and len(line) - loud[-1] < 3:
            continue
        end = loud[-1] + 1
        tops = ndimage.percentile_filter(line[:end], 80, 40, mode="nearest")[:: 5]
        best = (2.7, 0, "")
        for start in range(max(20, len(tops) - 120), len(tops) - 8):
            before = tops[max(0, start - 20) : start]
            ramp = tops[start:] - np.median(before)
            if np.median(ramp[-4:]) > -14:
                continue
            t = np.maximum(np.arange(len(ramp)) - 2, 0) / len(ramp)  # the tops of a falling level lag by about 120 ms
            for shape in (20 * np.log10(1 - t), np.polyval([(t @ ramp) / (t @ t), 0], t)):
                off = miss(ramp - np.maximum(shape, -45)) + 0.5 * miss(before - np.median(before))
                if off < best[0]:
                    best = (off, start, kind)
        if best[2]:
            a, b, size = best[1] * 50, end * 10, len(level) * 10
            found.append((kind, a, b) if kind == "fade_out" else (kind, size - b, size - a))
    return found


def ducks(job: Job, mono: np.ndarray) -> list[tuple[float, float, float]]:
    """(start, end, depth) where the music goes down for the voice and comes back.

    Read from the bass, which a voice hardly touches. The music must be louder on both sides, or on one side when the other is its own start or end.
    """
    beats = np.array([e.start for e in job.of("beat")])
    words = job.of("word")
    if len(beats) < 8 or not words:
        return []
    band = signal.sosfiltfilt(signal.butter(4, [35, 80], "band", fs=RATE, output="sos"), mono)
    level = levels(band[:, None])
    bar = max(3, round(np.median(np.diff(beats)) / 5))  # two beats hold the same drums wherever they start
    smooth = db(ndimage.uniform_filter1d(10 ** (level / 10), bar))
    talk = np.zeros(len(level), bool)
    for w in words:
        talk[int(w.start / 10) : int(w.end / 10) + 1] = True
    talk = ndimage.binary_closing(np.pad(talk, 80), iterations=75)[80:-80]
    found = []
    for m in job.of("music"):
        low, high = int(m.start / 10), min(int(m.end / 10), len(level))
        free = ~ndimage.binary_dilation(talk, iterations=bar // 2)[low:high]
        part, said = smooth[low:high], talk[low:high]
        if free.sum() < 50:
            continue
        for a, b in runs(said):
            sides = [part[:a][free[:a]][-150:], part[b:][free[b:]][:150]]  # the 1.5 s of music alone next to the voice
            near = (a - 300 < np.flatnonzero(free[:a])[-1:].max(initial=-999), np.flatnonzero(free[b:])[:1].min(initial=999) < 300)
            full = [float(np.percentile(s, 25)) if len(s) >= 40 and n else None for s, n in zip(sides, near)]
            under = float(np.percentile(part[a:b], 10))  # low, because a deep voice adds to it
            full = [f if f is not None and f > under - 6 else None for f in full]  # no bass at all there: another section
            known = [f for f in full if f is not None]
            if not known or len(known) == 1 and b - a > 800:
                continue
            depth = float(np.mean(known)) - under
            if min(known) - under < 3 or depth > 26:
                continue
            i, j = a, b  # each edge is where half the power is gone, the middle of a smoothed step
            before, after = (full[0] or known[0]) - 3, (full[1] or known[-1]) - 3
            i = next((k for k in range(max(0, a - 60), b) if (part[k : k + 20] < before).all()), a)
            j = next((k for k in range(min(len(part), b + 100), i, -1) if (part[max(i, k - 20) : k] < after).all()), b)
            if j - i > 30:
                found.append(((low + i) * 10.0, (low + j) * 10.0, depth))
    return found


# ---- effects


def beat_position(beats: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Time as a number of beats, carried on past the first and last."""
    gap0, gap1 = beats[1] - beats[0], beats[-1] - beats[-2]
    k = np.arange(len(beats))
    out = np.interp(at, beats, k)
    out = np.where(at < beats[0], (at - beats[0]) / gap0, out)
    return np.where(at > beats[-1], k[-1] + (at - beats[-1]) / gap1, out)


def beat_bed(power: np.ndarray, beats: np.ndarray, lags: tuple[int, ...]) -> np.ndarray:
    """What the music plays at each moment, taken from the same place in other beats and bars. Sound that comes once is not in it."""
    at = np.arange(len(power)) * STEP
    k = np.arange(len(beats))
    where = beat_position(beats, at)
    gap0, gap1 = beats[1] - beats[0], beats[-1] - beats[-2]
    wide = ndimage.maximum_filter1d(power, 3, axis=0)  # beats are known to about one row

    def shifted(lag: int) -> np.ndarray:
        w = where + lag
        t = np.interp(w, k, beats)
        t = np.where(w < 0, beats[0] + w * gap0, np.where(w > k[-1], beats[-1] + (w - k[-1]) * gap1, t))
        i = np.round(t / STEP).astype(int)
        ok = (i >= 0) & (i < len(power))
        out = np.full_like(power, np.nan)
        out[ok] = wide[i[ok]]
        return out

    bed = np.zeros_like(power)
    for lag in lags:
        before1, before2, after1, after2 = (shifted(s * lag) for s in (-1, -2, 1, 2))
        for pair in ((before1, before2), (after1, after2), (before1, after1)):
            bed = np.fmax(bed, np.minimum(*pair))
    return np.nan_to_num(bed)


def quiet_bed(power: np.ndarray, busy: np.ndarray) -> np.ndarray:
    """The steady background: what each band falls back to within 4 s either side, words left out."""
    pick = np.arange(0, len(power), 20)
    out = np.empty((len(pick), power.shape[1]), np.float32)
    for row, i in enumerate(pick):
        a, b = max(0, i - 800), i + 800
        part = power[a:b:4][~busy[a:b:4]]
        out[row] = np.percentile(part if len(part) > 40 else power[a:b:4], 35, axis=0)
    at = np.arange(len(power))
    return np.stack([np.interp(at, pick, out[:, c]) for c in range(power.shape[1])], 1)


def leftover(voice: np.ndarray) -> np.ndarray:
    """What the voice may have left behind after it was taken out: a share of it, a little early and late."""
    return ndimage.maximum_filter1d(voice, 9, axis=0) * LEFT


def find_effects(job: Job, sound: np.ndarray) -> list[dict]:
    words = job.of("word")
    spoken = hearing.voice_alone(sound.mean(1), words)
    voice = hearing.mel(spoken)[0]
    whole, sound = sound, sound - spoken[:, None]
    mono = sound.mean(1)
    left, centres = hearing.mel(sound[:, 0])
    right, _ = hearing.mel(sound[:, 1])
    power = ndimage.uniform_filter((left + right) / 2, (3, 3), mode="nearest")
    talk = np.zeros(len(power), bool)
    for w in words:
        talk[max(0, int((w.start - 60) / STEP)) : int((w.end + 80) / STEP)] = True
    bed = np.maximum(quiet_bed(power, talk), 1e-9)
    beats = np.array([e.start for e in job.of("beat")])
    if len(beats) >= 8:
        bed = np.maximum(bed, beat_bed(power, beats, (1, 2, 4, 8)))
    bed = np.maximum(bed, leftover(voice))
    quiet = max(float(power.sum(1).max()) * 1e-6, 1e-9)
    over = db((power + quiet) / (bed + quiet))
    group = np.stack([over[:, (centres >= a) & (centres < b)].mean(1) for a, b in GROUPS])
    lines = np.partition(over, -3, axis=1)[:, -3:].mean(1)  # a chime is a few thin lines and fills no group
    playing = np.zeros(len(over), bool)
    for m in job.of("music"):
        playing[int(m.start / STEP) : int(m.end / STEP)] = True
    top = np.maximum(group.max(0), lines - np.where(playing, 15, 9))  # so they must stand out further, most of all among notes
    spans: list[list[int]] = []
    for a, b in runs(top > 5):
        if spans and a - spans[-1][1] < 8:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    found = []
    loud = float(db(np.percentile(power.sum(1), 95)))
    for a, b in spans:
        if top[a:b].max() > 9 and b - a >= 3:
            one = measure(mono, left, right, power, bed, over, centres, *reach_out(power - bed, a, b), talk)
            one["over"] = float(top[a:b].max())
            one["music"] = any(m.start <= one["peak"] <= m.end for m in job.of("music"))
            if (lines - group.max(0))[a + int(top[a:b].argmax())] > 22 and one["end"] - one["start"] > 150:
                one["shape"] = "tone"  # a few thin lines and nothing between them: a chime, however slowly it starts
            one["loud"] = float(db(np.maximum(power[a:b] - bed[a:b], 0).sum(1).max())) - loud
            opening = one["start"] < 50 and one["music"]  # music that is there from the first frame
            if not opening and not is_edge(whole, one):
                found.append(one)
    for f in found:
        f["sure"] = trust(f)
    return one_each(found)


def is_edge(sound: np.ndarray, s: dict) -> bool:
    """A sound that merely begins or ends at full level makes a click of its own. That is where the track starts or stops, not an effect."""
    if s["end"] - s["start"] > 150:
        return False

    def loud(a: float, b: float) -> float:
        part = sound[max(0, int(a * 48)) : max(0, int(b * 48))]
        return float(db(np.square(part).sum() / ((b - a) * 48 * sound.shape[1])))

    before, after = loud(s["start"] - 60, s["start"] - 10), loud(s["end"] + 10, s["end"] + 60)
    return abs(before - after) > 40 and loud(s["start"], s["start"] + 20) < max(before, after) + 3


def one_each(found: list[dict]) -> list[dict]:
    """Two stretches of one sound can widen into each other. The clearer one stays."""
    kept: list[dict] = []
    for f in sorted(found, key=lambda f: -f["over"]):
        shared = [min(f["end"], k["end"]) - max(f["start"], k["start"]) for k in kept]
        if not any(s > 0.5 * (f["end"] - f["start"]) for s in shared):
            kept.append(f)
    return sorted(kept, key=lambda f: f["start"])


def reach_out(extra: np.ndarray, a: int, b: int) -> tuple[int, int]:
    """Widen a stretch to where its own bands really start and end, at most 0.3 s: a voice hides the first and last of a sound."""
    band = extra[a:b].max(0)
    size = np.maximum(extra[:, band > 0.1 * band.max()], 0).sum(1)
    least = 0.01 * size[a:b].max()
    i, j = a, b
    while i > max(0, a - 60) and size[i - 1] > least:
        i -= 1
    while b - a > 12 and j < min(len(size), b + 60) and size[j] > least:  # a click is over when it is over
        j += 1
    return i, j


def trust(s: dict) -> float:
    """How likely this is an effect. A steep start counts for it, music under it and a very low level count against it.

    Inside words it must stand well above what the voice may have left behind, and a short burst more so: it may be a p or a t.
    """
    if s["talk"] > 0.3:
        score = s["over"] + s["loud"] - (19 if s["end"] - s["start"] < 70 else 13)
    else:
        score = s["over"] + 4 * (s["steep"] > 9) - 4 * s["music"] + 0.3 * min(0, s["loud"] + 12)
    return float(np.clip(1 / (1 + np.exp((9.5 - score) / 1.8)), 0.02, 0.97))


def band_level(mono: np.ndarray, low: float, high: float) -> np.ndarray:
    """RMS per ms inside a band, without delay."""
    if low < 60 and high > 14000:
        kept = mono
    elif low < 60:
        kept = signal.sosfiltfilt(signal.butter(2, high, "low", fs=RATE, output="sos"), mono)
    elif high > 14000:
        kept = signal.sosfiltfilt(signal.butter(2, low, "high", fs=RATE, output="sos"), mono)
    else:
        kept = signal.sosfiltfilt(signal.butter(2, [low, high], "band", fs=RATE, output="sos"), mono)
    count = len(kept) // 48
    return np.sqrt(np.square(kept[: count * 48]).reshape(count, 48).mean(1) + 1e-14)


def measure(mono, left, right, power, bed, over, centres, a: int, b: int, talk) -> dict:
    """Start, loudest moment, end, side, level and shape of the sound in rows a to b."""
    extra = np.maximum(power[a:b] - bed[a:b], 0)
    band = extra.max(0)
    use = (over[a:b].max(0) > 6) & (band > band.max() * 0.01)
    use = use if use.any() else band == band.max()
    low, high = centres[use][0] * 0.85, centres[use][-1] * 1.15
    size = np.sqrt(extra[:, use].sum(1))
    smooth = ndimage.uniform_filter1d(size, 7 if b - a > 30 else 1, mode="constant")
    p = int(smooth.argmax())
    on = smooth > 0.1 * smooth[p]
    s = p - int(np.argmin(on[: p + 1][::-1])) + 1 if not on[: p + 1].all() else 0
    e = p + int(np.argmin(on[p:])) if not on[p:].all() else b - a
    start, peak, end = ((a + i) * STEP for i in (s, p, e))
    # The attack, from the samples in the band where the sound lives.
    base = max(0, a * STEP - 100)
    fine = ndimage.uniform_filter1d(band_level(mono[base * 48 : (b * STEP + 100) * 48], low, high), 3)
    rest = float(np.median(fine[:80]))
    line = 20 * np.log10(fine + rest + 1e-6)
    rise = line[10:] - line[:-10]
    c0, c1 = max(0, int(start - 30 - base)), int(peak + 30 - base) + 1
    near = max(c0, c1 - 80)
    steep = float(rise[near:c1].max()) if len(rise[near:c1]) else 0.0
    calm = max(8, int(1000 / max(low, 40)))  # one wave of the lowest tone, or its swing looks like bursts
    bursts, armed, tops = 0, True, ndimage.uniform_filter1d(fine, calm)[c0 : int(end - base) + 1]
    for y in tops / max(tops.max(initial=0), 1e-9):
        if armed and y > 0.4:
            bursts, armed = bursts + 1, False
        elif y < 0.12:
            armed = True
    hit = steep > (9 if peak - start < 60 else 12)
    if hit:
        c = near + int(np.argmax(rise[near:c1]))
        k = c + int(np.argmax(fine[c : c + 25]))
        edge = rest + 0.1 * (fine[k] - rest)
        while k > 0 and fine[k - 1] > edge:
            k -= 1
        start, peak = base + k, base + k + int(np.argmax(fine[k : k + 40]))
    end = max(end, peak + 1)
    row = min(int(peak / STEP), len(power) - 1)
    r0, r1 = max(0, row - 4), row + 5
    sides = [np.maximum(ch[r0:r1] - bed[r0:r1], 0)[:, use].sum() + 1e-12 for ch in (left, right)]
    ratio = np.sqrt(sides[1] / sides[0])
    weight = extra.sum(1) + 1e-12
    row = {"start": float(start), "peak": float(peak), "end": float(end), "steep": steep, "bursts": bursts, "hit": hit}
    row |= {"pan": round(float(ratio - 1 if ratio < 1 else 1 - 1 / ratio), 2), "talk": float(talk[a:b].mean())}
    row |= {"level": float(min(db(np.maximum(power[r0:r1] - bed[r0:r1], 0).sum() / max(bed[r0:r1].sum(), 1e-9)), 60)), "low": float(extra[:, centres < 160].sum() / weight.sum())}
    row["centre"] = float((extra @ centres).sum() / weight.sum())
    row["shape"] = shape(row)
    return row


def shape(s: dict) -> str:
    length, attack, tail = s["end"] - s["start"], s["peak"] - s["start"], s["end"] - s["peak"]
    if s["bursts"] >= 3 and length > 100:
        return "glitch"
    if s["hit"] or attack < 60:
        if s["low"] > 0.3 and length > 100:
            return "impact"
        return "click" if length < 35 else "pop" if length < 150 else "tone"
    if length > 250 and tail < max(50, 0.12 * length) or length > 500 and tail < 0.22 * length:
        return "riser"
    return "whoosh"


def plain_names(names: list[str]) -> np.ndarray:
    """True for the names not worth telling."""
    dull = np.isin(names, DULL)
    first, last = (names.index(n) for n in MUSIC_BLOCK)
    dull[first : last + 1] = ~np.isin(names[first : last + 1], RINGING)
    return dull


def name_effects(found: list[dict], mono16: np.ndarray, words: list[Event]) -> None:
    """Give each effect the names that fit it better than what played just before. A voice that no word accounts for is not an effect."""
    size = 16000

    def crop(at: float) -> np.ndarray:
        a = max(0, min(int(at * 16), len(mono16) - size))
        return np.pad(mono16[a : a + size], (0, max(0, size - len(mono16[a : a + size]))))

    clearest = sorted(found, key=lambda f: -f["sure"])[:80]
    if not clearest:
        return
    names = hearing.names()
    dull = plain_names(names)
    now = hearing.name_sounds([crop(f["start"] - 150) for f in clearest])
    before = hearing.name_sounds([crop(f["start"] - 1050) for f in clearest])
    voice = [names.index(n) for n in ("Speech", "Singing", "Rapping", "Laughter")]
    for f, score, old in zip(clearest, now, before):
        if score[voice].max() > 0.4 and not any(w.start < f["end"] + 700 and w.end > f["start"] - 700 for w in words):
            f["sure"] *= 0.5
        gain = np.where(dull, 0, score - np.maximum(old - 0.02, 0))
        best = [i for i in gain.argsort()[::-1][:2] if gain[i] > 0.12]
        f["labels"] = [[names[i], round(float(score[i]), 2)] for i in best]
        told = next((TELLS[names[i]] for i in best if names[i] in TELLS and gain[i] > 0.2), None)
        if told and (f["shape"] == "other" or {f["shape"], told} in ({"pop", "click"}, {"pop", "tone"}, {"impact", "tone"}) and gain[best[0]] > 0.4):
            f["shape"] = told


def steady_pitch(part: np.ndarray) -> int | None:
    """Hz of a hum or a test tone in 16 kHz sound: nearly all its power in a few thin lines that never move."""
    size = np.square(np.abs(np.fft.rfft(part[:80000] * np.hanning(min(len(part), 80000)), 80000)))  # 0.2 Hz apart
    size[:100] = 0
    total, tall = size.sum(), []
    for _ in range(4):
        i = int(size.argmax())
        near = slice(max(0, i - 12), i + 13)
        tall.append((i, size[near].sum()))
        size[near] = 0
    if total <= 0 or sum(p for _, p in tall) < 0.8 * total:
        return None
    return round(min(i for i, p in tall if p > 0.05 * tall[0][1]) / 5)


def ambience(job: Job, level: np.ndarray, found: list[dict]) -> list[tuple[float, float, dict]]:
    """What is heard when nobody speaks, no music plays and no effect sounds."""
    busy = np.zeros(len(level), bool)
    for e in job.of("music"):
        busy[int(e.start / 10) : int(e.end / 10)] = True
    out = []
    for a, b in runs(~busy):
        if b - a < 200:
            continue
        calm = np.ones(b - a, bool)
        for s, e in [(w.start - 50, w.end + 100) for w in job.of("word")] + [(f["start"] - 20, f["end"] + 100) for f in found]:
            calm[max(0, int(s / 10) - a) : max(0, int(e / 10) - a)] = False
        if calm.sum() < 50:
            continue
        floor = float(np.median(level[a:b][calm]))
        if floor < -70:
            continue
        still = np.concatenate([job.mono16[(a + i) * 160 : (a + j) * 160] for i, j in runs(calm) if j - i > 10] or [np.zeros(0)])[: 10 * 16000]
        data = {"level": round(floor, 1)}
        if len(still) > 16000:
            score = hearing.name_sounds([still])[0]
            names = hearing.names()
            score[plain_names(names)] = 0
            pitch = steady_pitch(still)
            data["labels"] = [f"steady tone at {pitch} Hz"] if pitch else [[names[i], round(float(score[i]), 2)] for i in score.argsort()[::-1][:2] if score[i] > 0.1]
        out.append((a * 10.0, b * 10.0, data))
    return out


def run(job: Job) -> None:
    sound = job.audio
    level = levels(sound)
    length = job.media.duration_ms

    def add(kind: str, start: float, end: float, conf: float, err: float, by: str, **data) -> None:
        job.events.append(Event("sound", kind, float(start), min(float(end), length), conf, err, by, data))

    add("loudness", 0, length, 1.0, 0, "EBU R 128", **loudness(sound))
    for a, b in silences(level):
        add("silence", a, b, 1.0, 10, "level")
    if level.max(initial=-120) < -60:
        job.absent.append("sound: the track is there but silent")
        return
    for kind, a, b in fades(level):
        add(kind, a, b, 0.8, 250, "level")
    for a, b, depth in ducks(job, sound.mean(1)):
        add("duck", a, b, 0.8, 250, "bass level under the voice", depth=round(depth, 1))
    found = find_effects(job, sound)
    name_effects(found, job.mono16, job.of("word"))
    for a, b, data in ambience(job, level, found):
        add("ambience", a, b, 0.7, 100, "level, sound names", **data)
    kept = [f for f in found if f["sure"] >= SURE]
    for f in kept:
        data = {"shape": f["shape"], "onset": round(f["start"], 1), "peak": round(f["peak"], 1), "level": round(f["level"], 1), "pan": f["pan"]}
        add("effect", f["start"], f["end"], f["sure"], 5 if f["hit"] else 25, "sound over its bed", **data, **({"labels": f["labels"]} if f.get("labels") else {}))
    if not kept:
        job.absent.append("sound effects")
    for m in job.of("music"):
        if faint := sum(f["sure"] < SURE and m.start <= f["peak"] < m.end for f in found):
            m.data["doubtful_effects"] = faint  # drums and voices mostly, so they are counted, not listed
