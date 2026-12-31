"""Everything heard that is not a word or a tune: effects, ambience, silence, fades, ducking, loudness."""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from . import hearing, music
from .core import Event, Job
from .hearing import RATE, bridged, db, highest_near, levels, mean_near, rank_near, runs
from .media import room

STEP = 5  # ms between rows of the spectrum effects are found in
LEFT = 0.03  # share of the voice's power that may stay behind when it is taken out
SURE = 0.7  # effects are reported from here on: on mixes with known effects this kept 94 % of the real ones and 92 % of what it kept was real
GROUPS = ((0, 160), (160, 700), (700, 3000), (3000, 20000))  # Hz: a sound may fill only one of these
OCTAVES = 160 * 2 ** (np.arange(11) / 2)  # Hz: from where to twice as high
# Names that say nothing about an effect. The tagger lists all of music in one block, bells and gongs included.
DULL = ["Speech", "Male speech", "Female speech", "Conversation", "Narration", "Speech synthesizer", "Silence", "Sound effect", "Inside", "Outside", "Vehicle", "Sine wave", "Field recording", "Noise", "Effects unit"]
MUSIC_BLOCK = ("Music", "Scary music")
RINGING = ["Bell", "Church bell", "Jingle bell", "Bicycle bell", "Tuning fork", "Chime", "Wind chime", "Gong", "Cymbal", "Glockenspiel", "Tubular bells"]
# Names that settle a shape the measurements leave open.
TELLS = {"Whoosh": "whoosh", "Thump": "impact", "Boom": "impact", "Explosion": "impact", "Slam": "impact", "Bang": "impact", "Plop": "pop", "Tick": "click"}
TELLS |= dict.fromkeys(RINGING[:6] + ["Ding", "Ping", "Beep", "Doorbell", "Ding-dong"], "tone")

PART = 60 * RATE  # of long sound that is worked on at once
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
    step, weigh = RATE // 10, hearing.biquads(WEIGHTING)
    total = np.zeros(len(sound) // step)
    for at in range(0, len(total) * step, PART):
        begin, end = max(0, at - RATE), min(at + PART, len(total) * step)  # a second before and after for the filter to settle
        for c in range(2):
            weighted = hearing.filtered(sound[begin : end + RATE, c], weigh)[at - begin : end - begin]
            total[at // step : end // step] += np.square(weighted, out=weighted).reshape(-1, step).sum(1)
    power = np.concatenate([[0], np.cumsum(total)])

    def windows(steps: int) -> np.ndarray:
        return (power[steps:] - power[:-steps]) / (steps * step)

    def gated(p: np.ndarray, below: float) -> np.ndarray:
        p = p[db(p) - 0.691 > -70]
        return p[db(p) > db(p.mean()) + below] if len(p) else p

    peak = max(hearing.true_peak(sound[:, c]) for c in range(2))
    facts = {"peak": round(20 * float(np.log10(max(peak, 1e-6))), 1)}
    if len(kept := gated(windows(4), -10)):
        facts["lufs"] = round(float(db(kept.mean())) - 0.691, 1)
    if len(kept := gated(windows(30), -20)) > 20:
        facts["range"] = round(float(np.ptp(np.percentile(db(kept), [10, 95]))), 1)
    return facts


def silences(level: np.ndarray) -> list[tuple[float, float]]:
    """Stretches of at least 200 ms under -60 dBFS. `level` is one value each 10 ms."""
    return [(a * 10, b * 10) for a, b in runs(level < -60) if b - a >= 20]


def fades(level: np.ndarray, job: Job, power: np.ndarray) -> list[tuple[str, float, float]]:
    """A steady climb out of silence at the start, a steady fall into it at the end, 0.4 to 6 s long.

    Music is judged bar against bar, which drums do not disturb. Where that finds nothing, the plain level is.
    """
    found, beats, music = [], np.array([e.start for e in job.of("beat")]), job.of("music")
    heard = np.flatnonzero(level > -60) * 10.0
    if len(beats) >= 8:
        _, edges, cells = beat_cells(power, beats, music[0].start, min(music[-1].end, len(power) * STEP))
        if music[-1].end > heard[-1] - 300 and (last := song_end(edges, cells, bar_of(music[-1]))):
            found.append(("fade_out", *last))
        if music[0].start < heard[0] + 300 and (first := song_end(-edges[::-1], cells[::-1], bar_of(music[0]))):
            found.append(("fade_in", -first[1], -first[0]))
    return found + [f for f in level_fades(level) if f[0] not in {k for k, *_ in found}]


def level_fades(level: np.ndarray) -> list[tuple[str, float, float]]:
    """A fade is a held level times a straight or curved ramp. The ramp that fits best wins, if it fits well."""

    def miss(gap: np.ndarray) -> float:  # an effect on top is no reason to refuse
        return float(np.sqrt(np.mean(np.clip(gap, -6, 6) ** 2)))

    found = []
    for kind, line in (("fade_out", level), ("fade_in", level[::-1])):
        loud = np.flatnonzero(line > max(-60, line.max() - 50))
        if len(loud) < 100 or line[max(0, len(line) - 10) :].max() > line.max() - 20 and len(line) - loud[-1] < 3:
            continue
        end = loud[-1] + 1
        tops = rank_near(line[:end], 32, 40, "edge", every=5)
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


def beat_cells(power: np.ndarray, beats: np.ndarray, start: float, end: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The stretch cut into eighths of a beat: their number since the first beat, their edges in ms, and dB per band in each."""
    first, last = beat_position(beats, np.array([start, end])) * 8
    number = np.arange(int(np.ceil(first)), int(last) + 1)
    edges = beat_time(beats, number / 8)
    rows = np.minimum(np.round(edges / STEP).astype(int), len(power))
    return number[:-1], edges, db(np.add.reduceat(power[: rows[-1]], rows[:-1]) / np.diff(rows)[:, None])


def most_bands(change: np.ndarray, heard: np.ndarray) -> np.ndarray:
    """How far each row moved: what two in five of its heard bands stay below. A fader moves every band alike, an effect or a rest of a voice only lifts some."""
    ranked = np.sort(np.where(heard, change, np.inf), axis=1)
    return ranked[np.arange(len(ranked)), np.maximum(heard.sum(1) - 1, 0) * 2 // 5]


def bar_of(music: Event) -> int:
    """Eighths of a beat in a bar, or in two of two beats each: chords and drums mostly take four beats to come round."""
    size = music.data.get("beats_per_bar", 4)
    return 8 * (4 if size == 2 else size)


def played_down(number: np.ndarray, level: np.ndarray, alone: np.ndarray, bar: int) -> np.ndarray:
    """dB by which each cell is above or below the same place in the bar where the music is `alone`, close by. Empty when it never is."""
    usual = np.full_like(level, np.nan)
    for period in (bar, 8):  # or the same place in the beat, where no such bar is free
        for place in range(period):
            here = np.flatnonzero(number % period == place)
            for c in here[np.isnan(usual[here, 0])]:
                near = here[alone[here] & (here != c)]
                if len(near) > 1:
                    usual[c] = np.median(level[near[np.argsort(np.abs(near - c), kind="stable")[:4]]], 0)
    here = np.flatnonzero(~np.isnan(usual[:, 0]))
    if not len(here):
        return np.zeros(0)
    moved = most_bands(level[here] - usual[here], usual[here] > usual[here].max() - 40)
    return np.interp(np.arange(len(level)), here[np.isfinite(moved)], moved[np.isfinite(moved)])


def song_end(edges: np.ndarray, level: np.ndarray, bar: int) -> tuple[float, float] | None:
    """(start, end) of a straight fade at the end of the music, read against the same places in the two bars before it."""
    last = np.flatnonzero(level.max(1) > max(level.max() - 55, -75))[-1] + 1
    level, edges, best = level[:last], edges[: last + 1], (np.inf, None)
    for s in range(bar, last - 5):
        length = edges[-1] - edges[s]
        if not 400 <= length <= 6500:
            continue
        place = np.arange(s - bar, last)
        usual = np.minimum.reduce([level[s - back + (place - s) % bar] for back in (bar, 2 * bar) if s >= back])  # the lower one: an effect in one bar does not count
        line = most_bands(level[place] - usual, usual > usual.max() - 40)
        line = np.where(np.isfinite(line), line, 0)
        line -= np.median(line[:bar])
        if np.median(line[-3:]) > -12:
            continue
        left = (edges[-1] - (edges[s:-1] + edges[s + 1 :]) / 2) / length
        miss = np.abs(line[bar:] - 20 * np.log10(left))
        uneven = float(np.minimum(np.abs(line[:bar]), 8).mean())
        if np.median(miss) < 0.35 * np.median(np.abs(line[bar:])) and uneven < 2.5:  # the middle one, for an effect may lie on some of it
            best = min(best, (float(np.minimum(miss, 8).mean()) + uneven / 2, (float(edges[s]), float(edges[-1]))))
    return best[1]


def ramp(line: np.ndarray, before: float, after: float) -> tuple[int, int]:
    """Where a line leaves one level and where it reaches the other: the straight ramp that misses it least. What stands above both is an effect."""
    k, best = np.flatnonzero(line < max(before, after) + 3), (np.inf, 0, 0)
    for width in (5, 15, 30, 50):
        at = np.arange(max(1, len(line) - width))[:, None]
        miss = np.abs(before + (after - before) * np.clip((k - at) / width, 0, 1) - line[k]).sum(1)
        best = min(best, (float(miss.min()), int(miss.argmin()), int(miss.argmin()) + width))
    return best[1:]


def ducks(job: Job, power: np.ndarray) -> list[tuple[float, float, float]]:
    """(start, end, depth) where the music goes down for the voice and comes back. `power` is the spectrum without the voice.

    The music must be louder on both sides, or on one side when the other is its own start or end.
    """
    beats = np.array([e.start for e in job.of("beat")])
    words = [w for w in job.of("word") if not w.data.get("sung")]  # a softer verse is how the song goes
    if len(beats) < 8 or not words:
        return []
    talk = np.zeros(len(power) * STEP // 10 + 1, bool)
    for w in words:
        talk[int(w.start / 10) : int(w.end / 10) + 1] = True
    talk = bridged(talk, 150)
    clear = highest_near(talk.astype(np.uint8), 81, before=50) == 0  # a fader moves up to 0.3 s before the first word and 0.5 s after the last
    playing, music = np.zeros(len(talk), bool), job.of("music")
    for m in music:
        playing[int(m.start / 10) : int(m.end / 10) + 1] = True  # a change of tempo is no end
    found = []
    for start, end in runs(playing):
        number, edges, level = beat_cells(power, beats, start * 10, min(end * 10, len(power) * STEP))
        alone = clear[(edges[:-1] / 10).astype(int)] & clear[np.minimum(edges[1:] / 10, len(clear) - 1).astype(int)]
        low, high = int(edges[0] / 10), int(edges[-1] / 10)
        bar = bar_of(max((m for m in music if m.start < end * 10), key=lambda m: m.start))
        moved = played_down(number, level, alone, bar)
        if not len(moved):
            continue
        line = moved[np.searchsorted(edges, np.arange(low, high) * 10.0 + 5) - 1]
        free, spans = clear[low:high], runs(talk[low:high])
        for (_, since), (a, b), (until, _) in zip([(0, 0), *spans], spans, [*spans[1:], (len(line), 0)]):
            sides = [line[since:a][free[since:a]][-150:], line[b:until][free[b:until]][:150]]  # the 1.5 s of music alone next to the voice
            full = [float(np.median(s)) if len(s) >= 40 else None for s in sides]
            known = [f for f in full if f is not None]
            under = float(np.median(line[a:b]))
            if not known or len(known) == 1 and b - a > 800:
                continue
            if min(known) - under < 3 or (depth := float(np.mean(known)) - under) > 26:
                continue
            middle = (a + b) // 2
            first, last = max(since, a - 120), min(until, b + 150)
            i = first + ramp(line[first : max(middle, first + 1)], full[0] or known[0], under)[0]
            j = middle + ramp(line[middle:last], under, full[1] or known[-1])[1]
            found.append(((low + i) * 10.0, (low + min(j, len(line))) * 10.0, depth))
    return found


# ---- effects


def beat_position(beats: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Time as a number of beats, carried on past the first and last."""
    gap0, gap1 = beats[1] - beats[0], beats[-1] - beats[-2]
    k = np.arange(len(beats))
    out = np.interp(at, beats, k)
    out = np.where(at < beats[0], (at - beats[0]) / gap0, out)
    return np.where(at > beats[-1], k[-1] + (at - beats[-1]) / gap1, out)


def beat_time(beats: np.ndarray, number: np.ndarray) -> np.ndarray:
    """The way back: ms of a number of beats."""
    last = len(beats) - 1
    out = np.interp(number, np.arange(last + 1), beats)
    out = np.where(number < 0, beats[0] + number * (beats[1] - beats[0]), out)
    return np.where(number > last, beats[-1] + (number - last) * (beats[-1] - beats[-2]), out)


def beat_bed(power: np.ndarray, beats: np.ndarray, lags: tuple[int, ...]) -> np.ndarray:
    """What the music plays at each moment, taken from the same place in other beats and bars. Sound that comes once is not in it."""
    where = beat_position(beats, np.arange(len(power)) * STEP)
    wide = highest_near(power, 3)  # beats are known to about one row

    def shifted(lag: int) -> np.ndarray:
        i = np.round(beat_time(beats, where + lag) / STEP).astype(int)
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
    return highest_near(voice, 9) * LEFT


class Heard(NamedTuple):
    """The sound with the voice taken out: samples of both sides, and the power of each side and of the voice, a row every STEP ms."""

    sound: np.ndarray
    left: np.ndarray
    right: np.ndarray
    voice: np.ndarray
    centres: np.ndarray


def without_voice(sound: np.ndarray, words: list[Event]) -> Heard:
    spoken = hearing.voice_alone(sound.mean(1), words)
    rest = np.subtract(sound, spoken[:, None], out=room(sound.shape, np.float32))
    left, centres = hearing.mel(rest[:, 0])
    return Heard(rest, left, hearing.mel(rest[:, 1])[0], hearing.mel(spoken)[0], centres)


def find_effects(job: Job, whole: np.ndarray, heard: Heard, down: np.ndarray | float = 1.0) -> list[dict]:
    words = job.of("word")
    sound, left, right, voice, centres = heard
    mono = sound.mean(1)
    power = cv2.blur((left + right) / 2, (3, 3), borderType=cv2.BORDER_REPLICATE)
    talk = np.zeros(len(power), bool)
    for w in words:
        talk[max(0, int((w.start - 60) / STEP)) : int((w.end + 80) / STEP)] = True
    bed = np.maximum(quiet_bed(power, talk), 1e-9)
    beats = np.array([e.start for e in job.of("beat")])
    if len(beats) >= 8:
        bed = np.maximum(bed, beat_bed(power / down, beats, (1, 2, 4, 8)) * down)
    bed = np.maximum(bed, leftover(voice))
    quiet = max(float(power.sum(1).max()) * 1e-6, 1e-9)
    over = db((power + quiet) / (bed + quiet))
    members = [(centres >= a) & (centres < b) for a, b in GROUPS]
    group = np.stack([over[:, m].mean(1) for m in members])
    lines = np.partition(over, -3, axis=1)[:, -3:].mean(1)  # a chime is a few thin lines and fills no group
    playing = np.zeros(len(over), bool)
    for m in job.of("music"):
        playing[int(m.start / STEP) : int(m.end / STEP)] = True
    octave = np.max([over[:, (centres >= a) & (centres < 2 * a)].mean(1) for a in OCTAVES], 0)  # a pop fills no more, and beside it the music may rest
    top = np.maximum(np.maximum(group.max(0), octave), lines - np.where(playing, 15, 9))  # so they must stand out further, most of all among notes
    spans: list[list[int]] = []
    for a, b in runs(top > 5):
        if spans and a - spans[-1][1] < 8:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    found = []
    loud = float(db(np.percentile(power.sum(1), 95)))
    # a sound jumps up itself and out of its bed: when only one is so, the voice came or went
    risen = np.minimum(attacks(np.maximum(group, 0)), attacks(np.stack([db(power[:, m].sum(1) + quiet) for m in members])))
    jumps = np.flatnonzero(risen.max(0) > 8)
    for a, b, first, last in (piece for span in spans for piece in at_attacks(jumps, *span)):
        if top[a:b].max() > 9 and b - a >= 3:
            i, j = reach_out(power - bed, a, b)
            one = measure(mono, left, right, voice, power, bed, over, centres, i if first else a, j if last else b, talk)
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
    """Two stretches of one sound can widen into each other, or one be the tail of the other. The clearer one stays."""
    kept: list[dict] = []
    for f in sorted(found, key=lambda f: -f["over"]):
        shared = [min(f["end"], k["end"]) - max(f["start"], k["start"]) for k in kept]
        tail = any(k["start"] < f["start"] < k["end"] and alike(f["bands"], k["bands"]) > 0.8 for k in kept) and not f["hit"]
        if not tail and not any(s > 0.5 * (f["end"] - f["start"]) for s in shared):
            kept.append(f)
    return sorted(kept, key=lambda f: f["start"])


def attacks(group: np.ndarray) -> np.ndarray:
    """dB by which each row of each group stands above the 20 ms before it."""
    before = np.roll(highest_near(np.pad(group, ((0, 0), (3, 0)), "edge"), 4, axis=1, before=3)[:, 3:], 1, 1)
    return np.maximum(np.roll(group, -1, 1), np.roll(group, -2, 1)) - before


def at_attacks(jumps: np.ndarray, a: int, b: int) -> list[tuple[int, int, bool, bool]]:
    """One stretch may hold a riser and the hit it leads to: a new sound starts at a jump after 0.2 s without one.

    Quicker bursts are one stuttering sound. Each piece also says whether it is the first and the last.
    """
    at = jumps[(jumps > a) & (jumps < b)]
    starts = [int(j) for i, j in enumerate(at) if j - (at[i - 1] if i else a) > 40]
    edges = [a, *starts, b]
    return [(i, j, i == a, j == b) for i, j in zip(edges, edges[1:])]


def used_again(kept: list[dict]) -> None:
    """Numbers the sounds that are heard more than once: the same bands, the same shape, about the same length."""
    kinds: list[list[dict]] = []
    for f in kept:
        length = f["end"] - f["start"]
        for kind in kinds:
            first = kind[0]
            if first["shape"] == f["shape"] and 0.5 < length / (first["end"] - first["start"]) < 2 and alike(f["bands"], first["bands"]) > 0.95:
                kind.append(f)
                break
        else:
            kinds.append([f])
    for number, kind in enumerate((k for k in kinds if len(k) > 1), 1):
        for f in kind:
            f["same"] = number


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

    Inside words it may be what the voice left behind: that is weak against its bed as a whole, and sits in the bands the voice is in.
    """
    if s["talk"] > 0.3:
        score = 8 + 0.4 * s["over"] + 0.6 * s["level"] - 12 * s["like"]
    else:
        score = s["over"] - 1 + 4 * (s["steep"] > 9) - 4 * s["music"] + 0.3 * min(0, s["loud"] + 12)
    return float(np.clip(1 / (1 + np.exp((9.5 - score) / 1.8)), 0.02, 0.97))


def band_level(mono: np.ndarray, low: float, high: float) -> np.ndarray:
    """RMS per ms inside a band, without delay."""
    edges = low if low >= 60 else None, high if high <= 14000 else None
    kept = hearing.filtered(mono, hearing.butterworth(*edges, 2, twice=True), mirrored=True) if any(edges) else mono
    count = len(kept) // 48
    return np.sqrt(np.square(kept[: count * 48]).reshape(count, 48).mean(1) + 1e-14)


def measure(mono, left, right, voice, power, bed, over, centres, a: int, b: int, talk) -> dict:
    """Start, loudest moment, end, side, level and shape of the sound in rows a to b."""
    extra = np.maximum(power[a:b] - bed[a:b], 0)
    band = extra.max(0)
    use = (over[a:b].max(0) > 6) & (band > band.max() * 0.01)
    use = use if use.any() else band == band.max()
    low, high = centres[use][0] * 0.85, centres[use][-1] * 1.15
    size = np.sqrt(extra[:, use].sum(1))
    smooth = mean_near(size, 7 if b - a > 30 else 1, cv2.BORDER_CONSTANT)
    p = int(smooth.argmax())
    on = smooth > 0.1 * smooth[p]
    s = p - int(np.argmin(on[: p + 1][::-1])) + 1 if not on[: p + 1].all() else 0
    e = p + int(np.argmin(on[p:])) if not on[p:].all() else b - a
    start, peak, end = ((a + i) * STEP for i in (s, p, e))
    # The attack, from the samples in the band where the sound lives.
    base = max(0, a * STEP - 100)
    fine = mean_near(band_level(mono[base * 48 : (b * STEP + 100) * 48], low, high), 3)
    rest = float(np.median(fine[:80]))
    line = 20 * np.log10(fine + rest + 1e-6)
    rise = line[10:] - line[:-10]
    c0, c1 = max(0, int(start - 30 - base)), int(peak + 30 - base) + 1
    near = max(c0, c1 - 80)
    steep = float(rise[near:c1].max()) if len(rise[near:c1]) else 0.0
    calm = max(8, int(1000 / max(low, 40)))  # one wave of the lowest tone, or its swing looks like bursts
    bursts, armed, tops = 0, True, mean_near(fine, calm)[c0 : int(end - base) + 1]
    for y in tops / max(tops.max(initial=0), 1e-9):
        if armed and y > 0.4:
            bursts, armed = bursts + 1, False
        elif y < 0.12:
            armed = True
    hit = steep > (9 if peak - start < 60 else 12)
    if hit:
        c = near + int(np.argmax(rise[near:c1]))
        if bursts >= 3:  # a stutter starts with its first burst, wherever its loudest one is
            c = c0 + int(np.argmax(rise[c0:c1] > 0.5 * steep))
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
    kept = np.sqrt(extra[max(0, int(start / STEP) - a) : int(end / STEP) - a + 1])
    kept /= np.linalg.norm(kept, axis=1, keepdims=True) + 1e-9
    row["turns"] = len(runs((kept[4:] * kept[:-4]).sum(1) < 0.5))  # how often its bands become others within 20 ms
    row["bands"] = extra.mean(0)
    row["like"] = alike(row["bands"], voice[a:b].mean(0))
    row["shape"] = shape(row)
    return row


def alike(one: np.ndarray, other: np.ndarray) -> float:
    """0 to 1: how much two spectra have the same bands."""
    return float(np.sqrt(one) @ np.sqrt(other) / np.sqrt(one.sum() * other.sum() + 1e-18))


def shape(s: dict) -> str:
    length, attack, tail = s["end"] - s["start"], s["peak"] - s["start"], s["end"] - s["peak"]
    if length > 100 and (s["bursts"] >= 3 or s["turns"] >= max(5, length / 60)):
        return "glitch"
    deep = s["low"] > 0.3
    if s["hit"] or attack < (120 if deep else 60):  # a deep boom needs a few waves to be at its loudest
        if deep and length > 100:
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
    """Give each effect the names that fit it better than what played just before.

    A voice that no word accounts for is not an effect. Neither is one in some doubt, without an attack, that sounds just like the same music a second or two away.
    """
    size = 16000

    def crop(at: float) -> np.ndarray:
        a = max(0, min(int(at * 16), len(mono16) - size))
        return np.pad(mono16[a : a + size], (0, max(0, size - len(mono16[a : a + size]))))

    clearest = sorted((f for f in found if f["sure"] >= SURE), key=lambda f: -f["sure"])[:80]
    if not clearest:
        return
    names = hearing.names()
    dull = plain_names(names)
    now = hearing.name_sounds([crop(f["start"] - 150) for f in clearest])
    before = hearing.name_sounds([crop(f["start"] - 1050) for f in clearest])
    last = len(mono16) / 16 - 1000
    away = [(i, f["start"] - 150 + ms) for i, f in enumerate(clearest) if f["music"] and f["talk"] <= 0.3 and f["sure"] < 0.9 and not f["hit"] for ms in (-2000, -1000, 1000, 2000)]
    away = [(i, at) for i, at in away if 0 <= at <= last and not any(f["start"] < at + 1000 and f["end"] > at for f in clearest)]
    for (i, _), score in zip(away, hearing.name_sounds([crop(at) for _, at in away]) if away else []):
        one, other = np.log1p(1000 * now[i]), np.log1p(1000 * score)
        if one @ other > 0.89 * np.linalg.norm(one) * np.linalg.norm(other):
            clearest[i]["sure"] = min(clearest[i]["sure"], 0.5)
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


def ahead(job: Job) -> dict:
    """What needs no words and so can be worked out before they are known."""
    return loudness(job.audio)


def run(job: Job) -> None:
    sound = job.audio
    level = levels(sound)
    length = job.media.duration_ms

    def add(kind: str, start: float, end: float, conf: float, err: float, by: str, **data) -> None:
        job.events.append(Event("sound", kind, float(start), min(float(end), length), conf, err, by, data))

    add("loudness", 0, length, 1.0, 0, "EBU R 128", **job.once(ahead))
    for a, b in silences(level):
        add("silence", a, b, 1.0, 10, "level")
    if level.max(initial=-120) < -60:
        job.absent.append("sound: the track is there but silent")
        return
    heard = without_voice(sound, job.of("word"))
    rest = (heard.left + heard.right) / 2
    dips = ducks(job, rest)
    down = np.ones((len(heard.left), 1), np.float32)
    for a, b, depth in dips:
        add("duck", a, b, 0.8, 300, "level of the music, bar against bar", depth=round(depth, 1))
        down[int(a / STEP) : int(b / STEP)] = 10 ** (-depth / 10)
    faded = fades(level, job, rest / down)
    for kind, a, b in faded:
        add(kind, a, b, 0.8, 500, "level")
    music.add_sections(job, rest / down, heard.voice, heard.centres, faded)
    found = find_effects(job, sound, heard, down)
    name_effects(found, job.mono16, job.of("word"))
    for a, b, data in ambience(job, level, found):
        add("ambience", a, b, 0.7, 100, "level, sound names", **data)
    kept = [f for f in found if f["sure"] >= SURE]
    used_again(kept)
    for f in kept:
        data = {"shape": f["shape"], "onset": round(f["start"], 1), "peak": round(f["peak"], 1), "level": round(f["level"], 1), "pan": f["pan"]}
        add("effect", f["start"], f["end"], f["sure"], 5 if f["hit"] else 25, "sound over its bed", **data, **{k: f[k] for k in ("same", "labels") if f.get(k)})
    if not kept:
        job.absent.append("sound effects")
    for m in job.of("music"):
        if faint := sum(f["sure"] < SURE and m.start <= f["peak"] < m.end for f in found):
            m.data["doubtful_effects"] = faint  # drums and voices mostly, so they are counted, not listed
