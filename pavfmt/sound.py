"""Everything heard that is not a word or a tune: effects, ambience, silence, fades, ducking, loudness."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace
from typing import NamedTuple

import cv2
import numpy as np

from . import hearing, models, music
from .core import Event, Job
from .hearing import RATE, bridged, db, highest_near, levels, mean_near, rank_near, runs
from .media import room

STEP = 5  # ms between rows of the spectrum effects are found in
LEFT = 0.03  # share of the voice's power that may stay behind when it is taken out
CLEAR = 1.4  # dB a fade may be off its ramp and still leave no doubt
SURE = 0.7  # effects are reported from here on: on mixes with known effects this kept 94 % of the real ones and 92 % of what it kept was real
STROKE = 24  # bands of 64 that rise fourfold at once: of 21 sounds a place had hidden 14 were real then, with 16 to 24 bands 3 of 10, the rest shouts
ROW = 6  # like strokes make a row: in 18 clips every group of so many was one, smaller ones were not always
SYLLABLE = 400  # ms, hardly any lasts longer
# dB: inside a word, what stands so far over its bed (and a quarter of what it is louder than the track) is a sound of its own, from the first on maybe, from the
# second on surely. Learned from 215 sounds laid into the words of 20 real talking clips, against all their syllables: right 9 in 10, and 19 in 20.
APART = (24, 32)
GROUPS = ((0, 160), (160, 700), (700, 3000), (3000, 20000))  # Hz: a sound may fill only one of these
OCTAVES = 160 * 2 ** (np.arange(11) / 2)  # Hz: from where to twice as high
# Names that say nothing about an effect. The tagger lists all of music in one block, bells and gongs included.
DULL = ["Speech", "Male speech", "Female speech", "Conversation", "Narration", "Speech synthesizer", "Silence", "Sound effect", "Inside", "Outside", "Vehicle", "Sine wave", "Field recording", "Noise", "Effects unit"]
DULL += ["Echo", "Reverberation", "Throbbing", "Hum", "Static", "White noise", "Pink noise", "Distortion", "Pulse", "Vibration", "Harmonic", "Cacophony", "Radio", "Television", "Mantra", "Chant", "Heart sounds", "Heart murmur", "Environmental noise", "Rumble", "Clicking"]
MUSIC_BLOCK = ("Music", "Scary music")
RINGING = ["Bell", "Church bell", "Jingle bell", "Bicycle bell", "Tuning fork", "Chime", "Wind chime", "Gong", "Cymbal", "Glockenspiel", "Tubular bells"]
# Names that settle a shape the measurements leave open.
TELLS = {"Whoosh": "whoosh", "Thump": "impact", "Boom": "impact", "Explosion": "impact", "Slam": "impact", "Bang": "impact", "Plop": "pop", "Tick": "click"}
TELLS |= dict.fromkeys(RINGING[:6] + ["Ding", "Ping", "Beep", "Doorbell", "Ding-dong"], "tone")

# Names that say the same of a place, and those that are only somebody who speaks while there are words.
ALIKE = {"Laughter": ("Laughter", "Giggle", "Chuckle", "Snicker", "Belly laugh"), "Applause": ("Applause", "Clapping", "Cheering")}
SPEAKERS = ("Chatter", "Hubbub", "Babbling", "Whispering", "Shout", "Yell", "Screaming", "Children shouting", "Groan", "Sigh", "Breathing", "Gasp")

# What a shape must also be heard as to be told, and from which score on: what only looks like a whoosh may be typing, and like a pop a knock.
PROOF = {"whoosh": ("Whoosh", 0.05), "pop": ("Plop", 0.3)}

# Names that say nothing by themselves, or that any hiss is given.
VAGUE = ["Animal", "Domestic animals", "Livestock", "Wild animals", "Engine", "Liquid", "Water", "Tools", "Environmental noise", "Human sounds", "Bird vocalization", "Chirp", "Insect", "Fowl"]
VAGUE += ["White noise", "Pink noise", "Static", "Hiss", "Hum", "Waterfall", "Rustle", "Rustling leaves", "Spray", "Steam", "Sizzle", "Rain", "Rain on surface", "Raindrop", "Ocean", "Waves", "Stream", "Gurgling"]
VAGUE += ["Wind", "Wind noise (microphone)", "Air conditioning", "Mechanical fan", "Singing", "Female singing", "Male singing", "Child singing", "Rapping", "Choir"]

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
    if "lufs" in facts:
        short = db(windows(4)) - 0.691
        at = int(short.argmax())
        rest = short[np.abs(np.arange(len(short)) - at) > 10]  # a second away it is another moment
        if len(rest):
            facts |= {"loudest": [at * 100, at * 100 + 400], "loudest_lufs": round(float(short[at]), 1), "loudest_lead": round(float(short[at] - rest.max()), 1)}
    return facts


def silences(level: np.ndarray) -> list[tuple[float, float]]:
    """Stretches of at least 200 ms under -60 dBFS. `level` is one value each 10 ms."""
    return [(a * 10, b * 10) for a, b in runs(level < -60) if b - a >= 20]


def rests(quiet: list[tuple[float, float]], faded: list[tuple[str, float, float]], length: float) -> list[tuple[float, float]]:
    """The silences without the last or first moment of a fade, which is under -60 dBFS as well."""
    edge = lambda a, b: b - a < 500 and any(a < end + 100 and start - 100 < b for _, start, end in faded) and (a < 50 or b > length - 50)
    return [(a, b) for a, b in quiet if not edge(a, b)]


def fades(level: np.ndarray, job: Job, power: np.ndarray) -> list[tuple[str, float, float]]:
    """A steady climb out of silence at the start, a steady fall into it at the end or where music stops, 0.4 to 6 s long.

    Read three ways: from the level, from the level of the music alone, and from the music bar against bar, which drums do not disturb. The last
    is the most exact and goes first, unless a level that fits very well holds until another moment.
    """
    beats, music = np.array([e.start for e in job.of("beat")]), job.of("music")
    songs: list[Stretch] = []
    for m in music:  # a change of tempo starts no other song
        low = songs.pop().low if songs and m.start - songs[-1].high < 1000 else int(m.start // 10 * 10)
        songs.append(Stretch(low, int(m.end), low, int(m.end)))
    if len(songs) > 1:  # each on its own: what follows one may be a room or a voice, and no silence
        found = [f[:3] for f in level_fades(level) if f[1] > songs[-1].high or f[2] < songs[0].low]
        for one in songs:
            own = fades(level[one.low // 10 : one.high // 10], one.of(job), power[one.low // STEP : one.high // STEP])
            found += [(kind, one.low + a, one.low + b) for kind, a, b in own]
        return found
    if len(beats) < 8:
        return [f[:3] for f in level_fades(level)]
    alone = db(power[: len(power) // 2 * 2].reshape(-1, 2 * power.shape[1]).sum(1))[: len(level)]
    alone += np.percentile(level, 95) - np.percentile(alone, 95)
    start, end = music[0].start, min(music[-1].end, len(power) * STEP)
    _, edges, cells = beat_cells(power, beats, start, end)
    still = lambda a, b: level[max(int(a / 10), 0) : max(int(b / 10), 0)].max(initial=-120) < -60

    def best(kind: str, fits: list[tuple], bar: tuple[float, float, float] | None) -> list[tuple[str, float, float]]:
        off, *fit = min(((off, a, b) for k, a, b, off in fits if k == kind), default=(np.inf,))
        held = 0 if kind == "fade_out" else 1  # which end of it meets the full level
        if bar and (off > max(CLEAR, bar[2]) or abs(fit[held] - bar[held]) <= 300):
            fit = bar[:2]
        return [(kind, *fit)] if fit else []

    fits = level_fades(level) + level_fades(alone)
    first = song_end(-edges[::-1], cells[::-1], bar_of(music[0])) if still(start - 600, start - 300) else None
    found = best("fade_in", fits, first and (-first[1], -first[0], first[2]))
    for a, b in silences(level):  # the song may be over before the sound is
        if b - a >= 300 and start + 3000 < a < end - 1000:
            until, count = int(a / 10), int(np.searchsorted(edges, a))
            clear = [f for f in level_fades(level[:until]) + level_fades(alone[:until]) if f[3] < CLEAR]
            found += best("fade_out", clear, song_end(edges[: count + 1], cells[:count], bar_of(music[-1])) if count > 40 else None)
    last = song_end(edges, cells, bar_of(music[-1])) if still(end + 300, end + 600) else None
    return found + best("fade_out", fits, last)


def level_fades(level: np.ndarray) -> list[tuple[str, float, float, float]]:
    """A fade is a held level times a straight or curved ramp. The ramp that fits best wins, if it fits well. The last number is how far it is off."""

    def miss(gap: np.ndarray) -> float:  # an effect on top is no reason to refuse
        return float(np.sqrt(np.mean(np.clip(gap, -6, 6) ** 2)))

    found = []
    for kind, line in (("fade_out", level), ("fade_in", level[::-1])):
        loud = np.flatnonzero(line > max(-60, line.max() - 50))
        if len(loud) < 100 or line[max(0, len(line) - 10) :].max() > line.max() - 20 and len(line) - loud[-1] < 3:
            continue
        end = loud[-1] + 1
        skip = max(0, (end - 1) // 5 - 144) * 5  # a fade and what is before it take 7 s at the most
        tops = rank_near(line[skip:end], 32, 40, "edge", every=5)
        best = (2.7, 0, "")
        for start in range(max(20, len(tops) - 120), len(tops) - 8):
            before = tops[max(0, start - 20) : start]
            ramp = tops[start:] - np.median(before)
            deep = np.median(ramp[-4:])
            if deep > -10:
                continue
            t = np.maximum(np.arange(len(ramp)) - 2, 0) / len(ramp)  # the tops of a falling level lag by about 120 ms
            for shape in (20 * np.log10(1 - t), np.polyval([(t @ ramp) / (t @ t), 0], t)):
                off = miss(ramp - np.maximum(shape, -45)) + 0.5 * miss(before - np.median(before))
                if off < best[0] and (deep <= -14 or off < CLEAR):
                    best = (off, start, kind)
        if best[2]:
            a, b, size = skip * 10 + best[1] * 50, end * 10, len(level) * 10
            found.append((kind, a, b, best[0]) if kind == "fade_out" else (kind, size - b, size - a, best[0]))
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


def usual_level(number: np.ndarray, level: np.ndarray, alone: np.ndarray, bar: int) -> np.ndarray:
    """What each cell mostly holds: the same place in the four nearest bars where the music is `alone`. Not a number where there are none.

    Music without a beat (`bar` 0) has no places: there it is what the nearest second of it holds.
    """
    usual = np.full_like(level, np.nan)
    count = 4 if bar else 16
    for period in (bar, 8) if bar else (1,):  # or the same place in the beat, where no such bar is free
        for place in range(period):
            here = np.flatnonzero(number % period == place)
            free = here[alone[here]]
            for c in here[np.isnan(usual[here, 0])]:
                at = np.searchsorted(free, c)
                near = free[max(0, at - count) : at + count + 1]
                near = near[near != c]
                if len(near) > 1:
                    usual[c] = np.median(level[near[np.argsort(np.abs(near - c), kind="stable")[:count]]], 0)
    return usual


def played_down(number: np.ndarray, level: np.ndarray, alone: np.ndarray, bar: int) -> np.ndarray:
    """dB by which each cell is above or below what it mostly holds. Empty when the music is never alone."""
    usual = usual_level(number, level, alone, bar)
    here = np.flatnonzero(~np.isnan(usual[:, 0]))
    if not len(here):
        return np.zeros(0)
    moved = most_bands(level[here] - usual[here], usual[here] > usual[here].max() - 40)
    return np.interp(np.arange(len(level)), here[np.isfinite(moved)], moved[np.isfinite(moved)])


def song_end(edges: np.ndarray, level: np.ndarray, bar: int) -> tuple[float, float, float] | None:
    """(start, end, dB it is off) of a straight fade at the end of the music, read against the same places in the two bars before it."""
    last = np.flatnonzero(level.max(1) > max(level.max() - 55, -75))[-1] + 1
    level, edges, best = level[:last], edges[: last + 1], (np.inf, np.inf, None, None)
    for s in range(max(bar, int(np.searchsorted(edges, edges[-1] - 6500))), last - 5):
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
            off = float(np.minimum(miss, 8).mean())
            best = min(best, (off + uneven / 2, off, (float(edges[s]), float(edges[-1])), line[bar:]), key=lambda b: b[0])
    _, off, fade, line = best
    if not fade or off > min(np.minimum(np.abs(line - np.median(line[k:]) * (np.arange(len(line)) >= k)), 8).mean() for k in range(1, len(line) - 2)):
        return None  # one step explains it better: a softer part, and no fader
    return *fade, off


def ramp(line: np.ndarray, before: float, after: float) -> tuple[int, int]:
    """Where a line leaves one level and where it reaches the other: the straight ramp that misses it least. What stands above both is an effect."""
    k, best = np.flatnonzero(line < max(before, after) + 3), (np.inf, 0, 0)
    for width in (5, 15, 30, 50):
        at = np.arange(max(1, len(line) - width))[:, None]
        miss = np.abs(before + (after - before) * np.clip((k - at) / width, 0, 1) - line[k]).sum(1)
        best = min(best, (float(miss.min()), int(miss.argmin()), int(miss.argmin()) + width))
    return best[1:]


def pulled_down(number: np.ndarray, edges: np.ndarray, level: np.ndarray, bar: int) -> list[tuple[float, float]]:
    """(start, end) in ms where the music is lower than in the bars around, for 0.3 s to two bars.

    All its bands go down alike: when only some do, players rest, and that is how the song goes. Longer is another part of the song.
    """
    alone = np.ones(len(level), bool)
    for _ in range(2):  # the second time without the low cells, or they pull down what their neighbours are held against
        usual = usual_level(number, level, alone, bar)
        change, heard = np.nan_to_num(level - usual), usual > np.nanmax(usual, initial=-120) - 40
        line = most_bands(change, heard)
        low = np.convolve(np.pad(np.where(np.isfinite(line), line, 0), 1, "edge"), np.ones(3) / 3, "valid") < -4
        alone = ~low
    found = []
    for a, b in runs(low):
        bands = heard[a:b].mean(0) > 0.5
        inner = bar // 2 <= a and b <= len(level) - bar // 2  # a start or an end that is softer is a fade or an intro
        if inner and edges[b] - edges[a] >= 300 and b - a <= 2 * bar and bands.any():
            before, down, after = (-np.median(change[i:j][:, bands], 0) for i, j in ((a - bar // 2, a), (a, b), (b, b + bar // 2)))
            depth = float(np.median(down))
            bass = bands[:3].sum()  # up to 160 Hz
            whole = all(np.percentile(x, 80) < 4.5 and (not bass or np.median(x[:bass]) < 4) for x in (before, after))  # everybody plays on both sides
            if whole and depth >= 5 and np.ptp(np.percentile(down, [20, 80])) < min(6, 0.75 * depth):
                found.append((float(edges[a]), float(edges[b])))
    return found


def ducks(job: Job, power: np.ndarray) -> list[tuple[float, float, float]]:
    """(start, end, depth) where the music goes down, mostly for a voice, and comes back. `power` is the spectrum without the voice.

    The music must be louder on both sides, or after it on one when it ends so. What begins softly was not turned down, and less than 5 dB or half a second is
    within the error, or the gap between two strokes.
    """
    beats = np.array([e.start for e in job.of("beat")])
    has_beat = len(beats) >= 8
    if not has_beat:
        beats = np.arange(0.0, len(power) * STEP + 500, 500)
    talk, sung = np.zeros((2, len(power) * STEP // 10 + 1), bool)
    words = job.of("word")
    song = sum(bool(w.data.get("sung")) for w in words) > len(words) / 2  # then a line that is not marked is sung as well
    for w in words:
        (sung if song or w.data.get("sung") else talk)[int(w.start / 10) : int(w.end / 10) + 1] = True  # a softer verse is how the song goes
    pause = ~bridged(talk, 20)
    talk = bridged(talk, 150)
    dips = talk.copy()
    playing, music = np.zeros(len(talk), bool), job.of("music")
    for m in music:
        playing[int(m.start / 10) : int(m.end / 10) + 1] = True  # a change of tempo is no end
        number, edges, level = beat_cells(power, beats, m.start, min(m.end, len(power) * STEP))
        for a, b in pulled_down(number, edges, level, bar_of(m)) if has_beat and len(level) > 3 * bar_of(m) else []:
            part = slice(int(a / 10), int(b / 10))
            if talk[part].mean() < 0.2 and sung[part].mean() < 0.5:
                dips[part] = True
    talk = dips
    clear = highest_near(talk.astype(np.uint8), 81, before=50) == 0  # a fader moves up to 0.3 s before the first word and 0.5 s after the last
    rows = []
    for start, end in runs(playing):
        number, edges, level = beat_cells(power, beats, start * 10, min(end * 10, len(power) * STEP))
        alone = clear[(edges[:-1] / 10).astype(int)] & clear[np.minimum(edges[1:] / 10, len(clear) - 1).astype(int)]
        low, high = int(edges[0] / 10), int(edges[-1] / 10)
        bar = bar_of(max((m for m in music if m.start < end * 10), key=lambda m: m.start)) if has_beat else 0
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
            if not known or min(known) - under < 3 or (depth := float(np.mean(known)) - under) > 26:
                continue
            short = [(a + i, a + j, min(known) - float(np.median(line[a + i + 5 : a + j - 5]))) for i, j in runs(pause[low + a : low + b]) if j - i >= 40]
            rests = [r for r in short if r[2] > -4]  # an effect in a pause says nothing about the music
            back = [(i, j) for i, j, missing in rests if missing < depth / 3]
            opens = len(known) == 1 and b - a > 800  # a long quiet start under a voice may just be how the music begins
            rows.append((low, line, since, a, b, until, (full[0] or known[0], full[1] or known[-1]), under, depth, rests, back, opens))
    returns = sum(len(r[-2]) for r in rows)
    each = returns >= 3 and returns >= sum(len(r[-3]) for r in rows) / 2  # the music is ducked phrase by phrase: that is set once for a video
    found = []
    for low, line, since, a, b, until, full, under, depth, _, back, opens in rows:
        if opens and not (each and back):
            continue
        for (before, left), (right, after) in pairwise([(since, a), *(back if each else []), (b, until)]):
            if right - left < 20:
                continue
            middle = (left + right) // 2
            first = max((before + left) // 2 if left > a else before, left - 120)
            last = min((right + after) // 2 if right < b else after, right + 150)
            i = first + ramp(line[first : max(middle, first + 1)], full[0], under)[0]
            j = middle + ramp(line[middle:last], under, full[1])[1]
            if i >= 50 and min(j, len(line)) - i >= 50 and depth >= 5:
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


def quiet_bed(power: np.ndarray, busy: np.ndarray, share: np.ndarray | int) -> np.ndarray:
    """The steady background: what each band stays below for a `share` of the time within 4 s either side, in percent, words left out."""
    share = np.broadcast_to(share, len(power))
    pick = np.arange(0, len(power), 20)
    out = np.empty((len(pick), power.shape[1]), np.float32)
    for row, i in enumerate(pick):
        a, b = max(0, i - 800), i + 800
        part = power[a:b:4][~busy[a:b:4]]
        out[row] = np.percentile(part if len(part) > 40 else power[a:b:4], share[i], axis=0)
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


def without_voice(sound: np.ndarray, spoken: np.ndarray) -> Heard:
    """`spoken` is the voice in the sound, as `voice_alone` estimates it."""
    rest = sound - spoken[:, None]
    left, centres = hearing.mel(rest[:, 0])
    return Heard(rest, left, hearing.mel(rest[:, 1])[0], hearing.mel(spoken)[0], centres)


class Stretch(NamedTuple):
    """Part of a long sound with some of what is around it. All in ms: where it is cut out, and from where to where it is answered for."""

    low: int
    high: int
    first: int
    last: int

    def of(self, job: Job) -> SimpleNamespace:
        """The job as if this were the whole of it."""
        shift = lambda e: replace(e, start=max(e.start - self.low, 0), end=min(e.end, self.high) - self.low)
        return SimpleNamespace(of=lambda *kinds: [shift(e) for e in job.of(*kinds) if e.end >= self.low and e.start < self.high])


def stretches(length: int) -> list[Stretch]:
    """Five minutes at a time, or two hours of spectra fill the memory. The bars and the quiet that a sound is held against are within 40 s."""
    size, around = 300_000, 40_000
    starts = range(0, max(length - 2 * around, 1), size)
    return [Stretch(max(a - around, 0), length if b is None else b + around, a, length if b is None else b) for a, b in zip(starts, [*starts[1:], None])]


def find_effects(job: Job, whole: np.ndarray, heard: Heard, down: np.ndarray | float = 1.0) -> list[dict]:
    words = job.of("word")
    sound, left, right, voice, centres = heard
    mono = sound.mean(1)
    power = cv2.blur((left + right) / 2, (3, 3), borderType=cv2.BORDER_REPLICATE)
    talk = np.zeros(len(power), bool)
    for w in words:
        talk[max(0, int((w.start - 120) / STEP)) : int((w.end + 120) / STEP)] = True  # its last s may sound on
    playing, music = np.zeros(len(power), bool), job.of("music")
    for m in music:
        playing[int(m.start / STEP) : int(m.end / STEP)] = True
    beats = np.array([e.start for e in job.of("beat")])
    if len(beats) >= 8:
        bed = np.maximum(quiet_bed(power, talk, 35), beat_bed(power / down, beats, (1, 2, 4, 8)) * down)
    else:
        bed = quiet_bed(power / down, talk, np.where(playing, 75, 35)) * down  # of music without a beat, what it mostly reaches
    bed = np.maximum(bed, 1e-9)
    bed = np.maximum(bed, leftover(voice))
    quiet = max(float(power.sum(1).max()) * 1e-6, 1e-9)
    over = db((power + quiet) / (bed + quiet))
    members = [(centres >= a) & (centres < b) for a, b in GROUPS]
    group = np.stack([over[:, m].mean(1) for m in members])
    lines = np.partition(over, -3, axis=1)[:, -3:].mean(1)  # a chime is a few thin lines and fills no group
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
            one["music"] = any(m.start <= one["peak"] <= m.end for m in music)
            if one["shape"] != "riser" and (lines - group.max(0))[a + int(top[a:b].argmax())] > 22 and one["end"] - one["start"] > 150:
                one["shape"] = "tone"  # a few thin lines and nothing between them: a chime, however slowly it starts
            one["loud"] = float(db(np.maximum(power[a:b] - bed[a:b], 0).sum(1).max())) - loud
            opening = one["start"] < 50 and one["music"]  # music that is there from the first frame
            if not opening and not is_edge(whole, one):
                found.append(one)
    for f in found:
        f["sure"] = trust(f)
        f["hidden"] = False
        if f["talk"] > 0.3:
            among_words(f)
    found = one_each(found)
    settle(found, len(power) * STEP)
    for f in found:
        if f["sure"] >= SURE and not f["music"] and f["talk"] <= 0.3:  # a market or a street is never at rest: what stands out there rises over its bustle
            f["end"], long = lasts(power, f)
            f["steady"] = long and f["shape"] != "riser"
            f["shape"] = "other" if f["steady"] else f["shape"]  # a motor, not something that passes
            usual, busy = bustle(power, f)
            if usual < 16 and busy < 10:
                f["doubt"] = True
                at = struck(power, f) if busy < 6 else f["start"]
                if at is not None and at > f["start"] + 30:  # what came before it was the place
                    f |= measure(mono, left, right, voice, power, bed, over, centres, at // STEP, max(int(f["end"]), at + 30) // STEP, talk) | {"doubt": True}
                if at is None or any(g is not f and g["sure"] >= SURE and abs(g["start"] - f["start"]) < 30 for g in found):
                    f["sure"] = 0.5
        if f["shape"] in ("whoosh", "tone"):
            share = pitched(mono, f["start"], f["end"])
            if share > 0.35 if f["shape"] == "whoosh" else share < 0.8:
                f["shape"] = "other"
        f["towers"] = f["music"] and f["talk"] <= 0.3 and f["sure"] < SURE and towers(power, f) > 2.5
    asked = [f for f in found if f["music"] and f["talk"] <= 0.3 and (f["sure"] >= SURE or f["towers"])]
    for f, drum in zip(asked, comes_back((left + right) / 2, [f["start"] for f in asked], beats)):
        if drum and f["shape"] != "riser":  # that one creeps in
            f["sure"], f["towers"] = 0.0, False
    for usual, row in rows_of((left + right) / 2, ~talk & ~playing):
        one = measure(mono, left, right, voice, power, bed, over, centres, usual, min(usual + 16, len(power)), talk)
        times, length = row * float(STEP), max(one["end"] - one["start"], 30.0)
        one |= {"times": times.tolist(), "start": times[0], "peak": times[0], "end": times[-1] + length, "sure": 0.97, "doubt": False, "hidden": False, "towers": False, "music": False}
        inside = lambda f: (np.abs(times - f["start"]) < 120).any() or ((times > f["start"]) & (times < f["end"])).sum() > 1
        found = [f for f in found if "times" in f or not inside(f)] + [one]
    return sorted(found, key=lambda f: f["start"])


def comes_back(power: np.ndarray, starts: list[float], beats: np.ndarray) -> list[bool]:
    """Whether the energy that is new at each of `starts` sets in again and again, at least every 2.5 s within 20 s on both sides, and on the beat or an even part of it:
    a drum, or a note of a loop. Blows of somebody at work come again as well, but not in time."""
    if not starts or len(beats) < 8:
        return [False] * len(starts)
    _, level, shape = fresh(power)
    found = []
    for start in starts:
        at = round(start / STEP)
        at = max(range(max(at - 4, 0), min(at + 5, len(power))), key=lambda i: level[i])
        low, high = max(at - 4000, 0), min(at + 4000, len(power))
        alike = (shape[low:high] @ shape[at] > 0.9) & (np.abs(level[low:high] - level[at]) < 6)
        alike[max(at - low - 16, 0) : at - low + 16] = False
        times = (low + np.array([a for a, _ in runs(bridged(alike, 14))] or [0])) * STEP
        after = np.clip(np.searchsorted(beats, times), 1, len(beats) - 1)
        phase = (times - beats[after - 1]) / (beats[after] - beats[after - 1])
        in_time = max(abs(np.exp(2j * np.pi * part * phase).mean()) for part in (1, 2, 3, 4))
        found.append(bool(len(times) >= max(8, 0.4 * (high - low) * STEP / 1000) and in_time > 0.75))
    return found


def fresh(power: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What is new at each row, the next 60 ms against the 40 ms before: in how many bands the power rises at least fourfold, how much is new in dB, and its spectrum
    with the soft bands lifted and the length 1, so that two can be compared."""
    sums, rows = np.cumsum(np.pad(power, ((1, 0), (0, 0))), 0, dtype=np.float64), np.arange(len(power))
    after, before = (sums[np.minimum(rows + 12, len(power))] - sums[rows]) / 12, (sums[rows] - sums[np.maximum(rows - 8, 0)]) / 8
    new = np.maximum(after - before, 0)
    shape = new**0.3
    return (new > 3 * before + 1e-12).sum(1), db(new.sum(1) + 1e-12), shape / (np.linalg.norm(shape, axis=1, keepdims=True) + 1e-9)


def rows_of(power: np.ndarray, free: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Strokes that are alike, six or more: the most usual one and all of them, as rows of `power`. A row ends where six in turn are left out, and not before 2 s. Only
    where it is `free` of words and music. A stroke rises in many bands at once, which the noise of a place does not. By chance some calls and knocks of a street are
    alike too, but they keep no time and others sound between them."""
    wide, level, shape = fresh(power)
    at = np.flatnonzero((level >= highest_near(level, 51)) & (wide >= 16) & free & (level > np.percentile(level, 99.5) - 25))
    at = at[(np.diff(at, prepend=-99) > 12) & (at > 10)]  # where the sound sets in nothing strikes
    alike = (shape[at] @ shape[at].T > 0.9) & (np.abs(level[at][:, None] - level[at]) < 9)
    every = np.flatnonzero((level >= highest_near(level, 13)) & (wide >= 16))
    every = every[np.diff(every, prepend=-99) > 5]
    left, found = np.ones(len(at), bool), []
    while left.sum() >= ROW:
        usual = int((alike & left).sum(1).argmax())
        same = np.flatnonzero(alike[usual] & left)
        if len(same) < ROW:
            break
        gaps = np.diff(at[same])
        for run in np.split(same, np.flatnonzero(gaps > max(2000 / STEP, 6 * np.median(gaps))) + 1):
            if len(run) < ROW:
                continue
            row, usually = at[run], np.median(np.diff(at[run]))
            within = every[(every >= row[0]) & (every <= row[-1])]
            in_time = (np.abs(np.diff(row) / usually - 1) < 0.15).mean() >= (0.4 if usually < 700 / STEP else 0.7)
            if in_time and (level[within] > np.median(level[row]) - 6).sum() <= 1.5 * len(row):
                found.append((at[usual], all_strokes(row, usually, at[usual], level, shape)))
        left[same] = False
    return found


def all_strokes(row: np.ndarray, pace: float, usual: int, level: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """The row with the strokes between that something half covers: where its beat expects one, and something like one sets in."""
    found = list(row)
    for a, b in pairwise(row):
        for n in range(1, steps := round((b - a) / pace)):
            near = np.arange(round(a + n * (b - a) / steps) - 12, round(a + n * (b - a) / steps) + 13)
            like = np.where(np.abs(level[near] - level[usual]) < 12, shape[near] @ shape[usual], 0)
            if like.max() > 0.75:
                found.append(int(near[like.argmax()]))
    return np.array(sorted(found))


def pitched(mono: np.ndarray, start: float, end: float) -> float:
    """Share of a sound's power in thin lines, without what sounds beside it: rushing air has next to none, a bell nothing else, voices and motors much."""
    size, quarter = 8192, 2048

    def spectra(a: float, b: float) -> np.ndarray:
        at = np.arange(max(0, int(a * 48) - quarter), max(int(b * 48) - 3 * quarter, int(a * 48) - quarter + 1), quarter)
        whole = [i for i in at if i + size <= len(mono)] or at[:1]  # a sound in the last moment: silence follows it
        rows = [np.fft.rfft(mono[i : i + size] * np.hanning(size)[: max(0, len(mono) - i)], size) for i in whole if i < len(mono)]
        return np.square(np.abs(np.array(rows).reshape(-1, size // 2 + 1)))

    hz = np.fft.rfftfreq(size, 1 / RATE)
    keep = (hz > 80) & (hz < 14000)
    beside = [x.mean(0) for x in (spectra(max(0, start - 400), start - 40), spectra(end + 40, end + 400)) if len(x)]
    hz, own = hz[keep], np.maximum(spectra(start, end) - 2 * np.max(beside or [np.zeros(len(hz))], 0), 0)[:, keep]
    if not own.any():
        return 0.5
    own = own[own.sum(1) > 0.05 * own.sum(1).max()]
    places = np.geomspace(80, 14000, 60)
    usual = np.stack([np.percentile(own[:, np.abs(hz - p) < max(70, 0.2 * p)], 60, axis=1) for p in places], 1)
    floor = np.stack([np.interp(hz, places, row) for row in usual])
    return float(own[own > 6 * np.maximum(floor, 1e-5 * own.max(1, keepdims=True))].sum() / own.sum())


def towers(power: np.ndarray, f: dict) -> float:
    """dB by which a sound stands over everything in its bands within 8 s before it, and after it. The first of many strokes does not."""
    a, b = int(f["start"] / STEP), max(int(f["end"] / STEP), int(f["start"] / STEP) + 3)
    low = max(0, a - 1600)
    line = mean_near(db(power[low : b + 1600][:, f["bands"] > f["bands"].max() * 0.05].sum(1) + 1e-12), 5)
    sides = line[: max(0, a - 30 - low)], line[b + 30 - low :]
    return float(line[a - low : b - low].max()) - max((float(np.percentile(s, 99)) for s in sides if len(s) > 100), default=np.inf)


def nothing_but_voice(level: np.ndarray, words: list[Event], found: list[dict]) -> bool:
    """Whether the track holds a voice and silence, and no sound away from the words or longer than a syllable: then what stands out in a word is one."""
    if not words:
        return False
    talk = np.zeros(len(level), bool)
    for w in words:
        talk[int(w.start / 10) : int(w.end / 10) + 1] = True
    syllable = lambda f: f["end"] - f["start"] < 300 and any(w.start - 250 < f["end"] and f["start"] < w.end + 250 for w in words)
    return bool(np.percentile(level, 10) < np.percentile(level[talk], 95) - 45) and all(syllable(f) for f in found if f["sure"] >= SURE)


def unbroken(found: list[dict]) -> list[dict]:
    """Joins pieces of one noise that only jumped in between: one follows the other at once, with the same name in the same bands."""
    out: list[dict] = []
    for f in sorted(found, key=lambda f: f["start"]):
        last = out[-1] if out else None
        if last and min(last["sure"], f["sure"]) >= SURE and last["shape"] == f["shape"] and abs(f["start"] - last["end"]) < 50 and alike(last["bands"], f["bands"]) > 0.9:
            louder = max(last, f, key=lambda x: x["over"])
            out[-1] = last | {k: louder[k] for k in ("peak", "sure", "over", "level")} | {"end": max(last["end"], f["end"]), "shape": "other"}
        else:
            out.append(f)
    return out


def lasts(power: np.ndarray, f: dict) -> tuple[float, bool]:
    """When a noise of a second or more really ends, and whether it is steady: it has not ended while its bands hold well over what was there before it.
    Its own bed rises with it."""
    a, b = int(f["start"] / STEP), int(f["end"] / STEP)
    low = max(0, a - 120)
    line = mean_near(db(power[low : b + 3000][:, f["bands"] > f["bands"].max() * 0.05].sum(1) + 1e-12), 9)
    a, b, before = a - low, b - low, line[: max(0, a - low - 10)]
    if b - a < 200 or len(before) < 50 or np.ptp(np.percentile(line[a + (b - a) // 5 : b - 10], [10, 90])) > 12:  # too short, or it rings out
        return f["end"], False
    under = float(np.median(before))
    here = float(np.median(line[(a + b) // 2 : b]))
    over = np.flatnonzero(line[b:] < under + 0.4 * (here - under))
    end = f["end"] + int(over[0]) * STEP if here - under > 10 and len(over) else f["end"]
    return end, end - f["start"] > 1500


def bustle(power: np.ndarray, f: dict) -> tuple[float, float]:
    """dB by which a sound stands over what its bands mostly hold within 8 s, and over what they hold in their loudest tenth of that time."""
    a, b = int(f["start"] / STEP), max(int(f["end"] / STEP), int(f["start"] / STEP) + 3)
    low = max(0, a - 1600)
    line = mean_near(db(power[low : b + 1600][:, f["bands"] > f["bands"].max() * 0.05].sum(1) + 1e-12), 5)
    around = np.concatenate([line[: max(0, a - 20 - low)], line[b + 20 - low :]])
    if len(around) < 200:
        return np.inf, np.inf
    usual, busy = np.percentile(around, [50, 90])
    top = float(line[a - low : b - low].max())
    return top - usual, top - busy


def struck(power: np.ndarray, f: dict) -> int | None:
    """When a sound strikes, in ms: there it rises in many bands at once, which calls and the noise of a place do not."""
    first, last = max(int(f["start"] / STEP) - 6, 0), int(f["end"] / STEP) + 1
    low = max(first - 8, 0)
    wide, level, _ = fresh(power[low : last + 12])
    at = first - low + int(level[first - low : last - low].argmax())
    return (low + at) * STEP if wide[at] >= STROKE and low + at > 10 else None  # where the sound sets in nothing strikes


def settle(found: list[dict], length: int) -> None:
    """Takes the trust from faint sounds among other faint sounds: a street, a kitchen, drums nobody recognised. An effect is mixed to be heard.

    Quick ones in a row, as of typing, are one of them.
    """
    faint = np.array([f["start"] for f in found if f["over"] < 20])
    first = faint[np.diff(faint, prepend=-np.inf) > 300]
    for f in found:
        own = first[first <= f["start"]][-1:] if f["over"] < 20 else []
        low = max(0, min(f["start"] - 4000, length - 8000))
        others = int(((first >= low) & (first < low + 8000)).sum()) - len(own)
        if f["over"] < 20 and others >= 8 or f["over"] < 22 and f["loud"] < -9 and others >= 3:
            f["sure"] = min(f["sure"], 0.5)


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
        own = s["like"] > (0.6 if s["loud"] < 0 else 0.8)  # just the voice's bands: somebody else speaks as well, or the room answers
        score = 0 if own else 8 + 0.4 * s["over"] + 0.6 * s["level"] - 12 * s["like"]
    else:
        score = s["over"] - 1 + 4 * (s["steep"] > 9) - 4 * s["music"] + 0.3 * min(0, s["loud"] + 12)
    return float(np.clip(1 / (1 + np.exp((9.5 - score) / 1.8)), 0.02, 0.97))


def among_words(s: dict) -> None:
    """Settles what is heard inside a word, where most of it is that word: a syllable the enhancer left, another voice, or breath on the microphone at a p or t."""
    length, apart = s["end"] - s["start"], s["over"] + 0.28 * min(s["loud"], 10)  # beside a voice alone everything is loud
    voice, breath = s["like"] > 0.95, s["low"] > 0.5 and length < 200
    if apart >= APART[1] and not voice and not breath:
        s["sure"], s["doubt"] = 0.97, s["like"] > 0.8 or s["start"] < 50
    elif apart >= APART[0] and not voice and not breath or length >= SYLLABLE and s["sure"] >= SURE:
        s["sure"], s["doubt"] = max(s["sure"], SURE), True
    else:
        s["hidden"], s["sure"] = s["sure"] >= SURE, 0.0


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
    quarter = (p - s) // 4
    row["climb"] = float(db(np.square(size[p - quarter : p]).mean()) - db(np.square(size[s : s + quarter]).mean() + 1e-12)) if quarter > 5 else 0.0
    if row["shape"] == "riser" and row["climb"] < 4:
        row["shape"] = "other"  # its loudest moment is its last, and that is all
    row["band"] = [int(round(x, -1)) for x in centres[row["bands"] > 0.1 * row["bands"].max()][[0, -1]]]
    row["doubt"] = start < 50
    if row["shape"] == "riser":
        first, before = foot(power, bed, use, int(start / STEP), a + p)
        row["start"], row["earlier"] = first * STEP, round(before * STEP)  # not in `err`: its end, by which it is placed, is exact
    return row


def foot(power: np.ndarray, bed: np.ndarray, use: np.ndarray, start: int, peak: int) -> tuple[int, float]:
    """The row a riser is heard from, and how many rows earlier it may begin at the most, for music covers the start of most.

    It is heard as far back as its bands are above their bed, 36 dB under its peak at the least. Where it is covered before that, it is taken to
    climb as evenly in dB as from there on: those that climb by another curve begin later.
    """
    low = max(0, peak - 5000 // STEP)
    whole, under = (mean_near(x[low : peak + 1][:, use].sum(1), 21) for x in (power, bed))
    own = mean_near(np.maximum(power[low : peak + 1][:, use] - bed[low : peak + 1][:, use], 0).sum(1), 21)
    top = own[-20:].max()
    clear = (whole > 1.25 * under) & (own > 10**-3.6 * top)
    first = start - low
    while first > 0 and clear[max(0, first - 20) : first].any():  # a drum in between is no end
        first -= 1
    climbed = max(float(db(top / own[first : first + 20].mean())), 3)
    return low + first, min(max(36 / climbed - 1, 0) * (len(own) - first), first)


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
    voice, shout = ([names.index(n) for n in kinds if n in names] for kinds in (("Speech", "Singing", "Rapping", "Laughter"), ("Shout", "Yell", "Screaming", "Groan")))
    for f, score, old in zip(clearest, now, before):
        if score[voice].max() > 0.4 and not any(w.start < f["end"] + 700 and w.end > f["start"] - 700 for w in words):
            f["sure"] *= 0.5
        if f["talk"] > 0.3 and score[shout].max(initial=0) > 0.3:  # a word that is drawn out
            f["sure"] *= 0.5
        gain = np.where(dull, 0, score - np.maximum(old - 0.02, 0))
        best = [i for i in gain.argsort()[::-1][:2] if gain[i] > 0.2]
        f["names"] = [[names[i], round(float(score[i]), 3)] for i in np.where(dull, 0, score).argsort()[::-1][:10] if score[i] >= 0.005]  # to be asked for, not to be told: on film 3 of 11 from 0.3 on were right
        told = next((TELLS[names[i]] for i in best if names[i] in TELLS), None)
        if told and (f["shape"] == "other" or {f["shape"], told} in ({"pop", "click"}, {"pop", "tone"}, {"impact", "tone"}) and gain[best[0]] > 0.4):
            f["shape"] = told
        name, least = PROOF.get(f["shape"], ("Whoosh", 0))
        if score[names.index(name)] < least or f["shape"] in ("whoosh", "impact") and not told and best:
            f["shape"] = "other"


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


def levels_of(level: np.ndarray) -> list[tuple[int, int]]:
    """Stretches of a background, in rows of `level`, each at least 6 dB louder or quieter than its neighbours for 1.5 s and more. Not a number where it cannot be heard."""
    size = 50
    halves = [part[np.isfinite(part)] for part in (level[i : i + size] for i in range(0, len(level) - size + 1, size))]
    known = np.array([i for i, part in enumerate(halves) if len(part) >= 10], int)
    steps = np.array([np.median(halves[i]) for i in known])
    cuts, todo = {0, len(steps)}, [(0, len(steps))]
    while todo:  # split where the two sides differ most for their length
        a, b = todo.pop()
        if b - a < 6:
            continue
        total, left = np.cumsum(steps[a:b]), np.arange(3, b - a - 2)
        apart = total[left - 1] / left - (total[-1] - total[left - 1]) / (b - a - left)
        gain = left * (b - a - left) / (b - a) * apart**2
        if gain.max() > 100:
            cut = a + int(left[gain.argmax()])
            cuts.add(cut)
            todo += [(a, cut), (cut, b)]
    edges = sorted(cuts)
    while len(edges) > 2:
        middle = [float(np.median(steps[a:b])) for a, b in pairwise(edges)]
        gaps = np.abs(np.diff(middle))
        if gaps.min() >= 6:
            break
        edges.pop(int(gaps.argmin()) + 1)
    rows = [0, *(int(known[e]) * size for e in edges[1:-1]), len(level)]
    for k in range(1, len(rows) - 1):  # to the 10 ms
        low, high = max(rows[k - 1], rows[k] - 2 * size), min(rows[k + 1], rows[k] + 2 * size)
        near = level[low:high]
        miss = [np.cumsum(np.nan_to_num(np.abs(near - np.median(steps[a:b])))) for a, b in (edges[k - 1 : k + 1], edges[k : k + 2])]
        rows[k] = low + int((miss[0] - miss[1]).argmin()) + 1
    return list(pairwise(rows))


def ambience(job: Job, rest: np.ndarray, found: list[dict]) -> list[tuple[float, float, dict]]:
    """The place that is heard behind talk and effects, in stretches of one level. `rest` is the level without the voice, one value each 10 ms.

    Somebody who talks leaves gaps between the syllables, and there the place is heard: in the quietest tenth of every half second. In the pauses it is heard
    better, without the voice's echo: where there are any, they say how loud it is.
    """
    size = 50
    count = len(rest) // size
    if not count:
        return []
    low = np.repeat(np.percentile(rest[: count * size].reshape(count, size), 10, axis=1), size)
    low = np.pad(low, (0, len(rest) - len(low)), "edge")
    calm, busy = np.ones(len(low), bool), np.zeros(len(low), bool)
    told = [(f["start"], f["end"]) for f in found if f["sure"] >= SURE]
    for a, b in [(w.start - 50, w.end + 100) for w in job.of("word")] + [(a - 20, b + 100) for a, b in told]:
        calm[max(0, int(a / 10)) : max(0, int(b / 10))] = False
    for m in job.of("music"):
        busy[int(m.start / 10) : int(m.end / 10)] = True
    out: list[tuple[float, float, dict]] = []
    free = rest[calm & ~busy]
    place = float(np.median(free)) if len(free) >= 30 else -np.inf  # what is heard when nobody speaks: where that is silence, taking out the voice left the rest
    for first, last in runs(~busy):
        if last - first < 200:
            continue
        for a, b in ((first + a, first + b) for a, b in levels_of(low[first:last])):
            known = calm[a:b]
            paused = known.sum() >= 30
            floor = float(np.median(rest[a:b][known] if paused else low[a:b]))
            if (floor if paused else min(place, floor)) < -58 or paused and np.subtract(*np.percentile(rest[a:b][known], [90, 10])) > 10:
                continue  # hardly to be heard, or no steady noise but one thing after the other
            if any(min(e / 10, b) - max(s / 10, a) > 0.7 * (b - a) for s, e in told):  # a sound that is told already
                continue
            data = {"level": round(floor, 1)}
            if out and out[-1][1] == a * 10:
                data["step"] = round(floor - out[-1][2]["level"], 1)
                if abs(data["step"]) < 6:  # only the echo of the voice made two of it
                    out[-1] = (out[-1][0], b * 10.0, out[-1][2])
                    continue
            still = np.concatenate([job.mono16[(a + i) * 160 : (a + j) * 160] for i, j in runs(known) if j - i > 10] or [np.zeros(0)])[: 10 * 16000]
            if len(still) > 16000:
                score = hearing.name_sounds([still])[0]
                names = hearing.names()
                score[plain_names(names) | np.isin(names, VAGUE)] = 0
                pitch = steady_pitch(still)
                data["labels"] = [f"steady tone at {pitch} Hz"] if pitch else [[names[i], round(float(score[i]), 2)] for i in score.argsort()[::-1][:2] if score[i] > 0.3]
            out.append((a * 10.0, b * 10.0, data))
    return out


def overheard(job: Job) -> Iterator[tuple[float, float, str, float]]:
    """Start, end, name and score of what anybody would hear at once in a place: typing, an engine, applause. The times are good to a second or so.

    Held against what is seen at that moment in known videos, no name from 0.6 on was plainly wrong, and a few were from 0.4 on.
    """
    starts, scores = job.once(hearing.over_time)
    names, scores = hearing.names(), scores.copy()
    for name, same in ALIKE.items():
        same = [names.index(n) for n in same if n in names]
        if same and name in names:
            together = 1 - np.prod(1 - scores[:, same], axis=1)
            scores[:, same] = 0
            scores[:, names.index(name)] = together
    skip, words = plain_names(names) | np.isin(names, [*VAGUE, *TELLS]), job.of("word")
    told: list[tuple[float, float]] = []
    for i in sorted(np.flatnonzero(~skip & (scores.max(0, initial=0) >= 0.4)), key=lambda i: -scores[:, i].max()):
        for a, b in runs(scores[:, i] > 0.25):
            sure, start, end = float(scores[a:b, i].max()), 1000.0 * (starts[a] + 1), 1000.0 * (starts[b - 1] + 2)  # the middle of its 3 s
            busy = names[i] in SPEAKERS and any(w.start < end and w.end > start for w in words)
            if sure >= 0.4 and not busy and not any(min(end, d) - max(start, c) > 0.5 * (end - start) for c, d in told):
                told.append((start, end))
                yield start, end, names[i], sure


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
    quiet = silences(level)
    if level.max(initial=-120) < -60:
        for a, b in quiet:
            add("silence", a, b, 1.0, 10, "level")
        job.absent.append("sound: the track is there but silent")
        return
    spoken, parts = job.once(hearing.voice), stretches(len(sound) // 48)
    power, voice, lifted = (room((len(sound) // (48 * STEP) + 1, 64), np.float32) for _ in range(3))
    for part in parts:
        cut = slice(part.low * 48, part.high * 48 if part is not parts[-1] else None)
        heard = without_voice(sound[cut], spoken[cut])
        rows = slice((part.first - part.low) // STEP, (part.last - part.low) // STEP + (part is parts[-1]))
        whole = slice(part.first // STEP, part.first // STEP + rows.stop - rows.start)
        power[whole], voice[whole] = (heard.left[rows] + heard.right[rows]) / 2, heard.voice[rows]
    dips = ducks(job, power)
    down = np.ones((len(power), 1), np.float32)
    for a, b, depth in dips:
        add("duck", a, b, 0.8, 300, "level of the music, bar against bar", depth=round(depth, 1))
        down[int(a / STEP) : int(b / STEP)] = 10 ** (-depth / 10)
    np.divide(power, down, out=lifted)
    faded = fades(level, job, lifted)
    for kind, a, b in faded:
        add(kind, a, b, 0.8, 500, "level")
    for a, b in rests(quiet, faded, length):
        add("silence", a, b, 1.0, 10, "level")
    found = []
    for part in parts:
        cut = slice(part.low * 48, part.high * 48 if part is not parts[-1] else None)
        if len(parts) > 1:
            heard = without_voice(sound[cut], spoken[cut])
        here = find_effects(part.of(job), sound[cut], heard, down[part.low // STEP :][: len(heard.left)])
        found += [f | {k: f[k] + part.low for k in ("start", "peak", "end")} for f in here if part.first <= f["start"] + part.low < part.last]
    found = unbroken(found)
    if not job.of("music") and nothing_but_voice(level, job.of("word"), found):
        for f in found:
            f["sure"] = min(f["sure"], 0.5)
    name_effects(found, job.mono16, job.of("word"))
    minutes = [slice(i, i + PART) for i in range(0, len(sound), PART)]
    for a, b, data in ambience(job, np.concatenate([levels(sound[m] - spoken[m, None]) for m in minutes]), found):
        add("ambience", a, b, 0.7, 250, "level without the voice, sound names", **data)
    known = [(e.start, e.end, [x[0] for x in e.data.get("labels") or []]) for e in job.of("ambience")]
    for a, b, name, sure in models.unless_missing(job.warnings, "What is heard in a place was not named", lambda: list(overheard(job))) or ():
        if not any(start < b and end > a and name in names for start, end, names in known):
            add("ambience", a, b, 0.8 if sure >= 0.6 else 0.5, 1000, "sound names", labels=[[name, round(sure, 2)]])
    kept = [f for f in found if f["sure"] >= SURE or f["towers"]]
    used_again([f for f in kept if not f["doubt"]])
    for f in kept:
        data = {"shape": f["shape"], "onset": round(f["start"], 1), "peak": round(f["peak"], 1), "level": round(f["level"], 1), "pan": f["pan"]} | ({"band": f["band"]} if f["shape"] == "other" else {}) | ({"sudden": True} if f["hit"] and f["shape"] == "other" else {})
        if row := f.get("times"):
            data |= {"strokes": [round(t) for t in row], "count": len(row), "every": round(float(np.median(np.diff(row))))}
        add("effect", f["start"], f["end"], min(f["sure"], 0.5) if f["doubt"] else 0.5 if f["towers"] else f["sure"], 5 if f["hit"] else 25, "sound over its bed", **data, **{k: f[k] for k in ("steady", "earlier", "same", "names") if f.get(k)})
    hidden = [f for f in found if f["hidden"]]
    much = [name for name, kind in (("the words", "word"), ("the music", "music")) if sum(e.end - e.start for e in job.of(kind)) > job.media.duration_ms / 4]
    what = f"{len(hidden)} short sound{'s' * (len(hidden) > 1)} under the words: effects or syllables, not told" if hidden else f"sound effects under {' and '.join(much)}: short and soft ones are missed"
    if much:
        add("gap", 0, job.media.duration_ms, 1, 0, "sound over its bed", what=what)
    elif hidden:
        add("gap", hidden[0]["start"], max(f["end"] for f in hidden), 1, 0, "sound over its bed", what=what)
    elif not kept:
        job.absent.append("sound effects")
    music.add_sections(job, lifted, voice, heard.centres)
    music.only_what_is_heard(job)
    music.add_swaps(job)
    for m in job.of("music"):
        if faint := sum(f["sure"] < SURE and m.start <= f["peak"] < m.end for f in found):
            m.data["doubtful_effects"] = faint  # drums and voices mostly, so they are counted, not listed
