"""How it was said: pitch, level and pace of every word against the speaker's own norm."""

from __future__ import annotations

import re

import numpy as np
from scipy import signal
from swift_f0 import SwiftF0

from .hearing import db, runs

RATE = 16000
PITCH_STEP, LEVEL_STEP = 0.016, 0.01  # s
VOWELS = re.compile(r"[aeiouyàâäáãåæèéêëìíîïòóôöõøœùúûüýÿ]+|[\u0905-\u0914\u093e-\u094c]|[\u3040-\u30ff\u4e00-\u9fff]")
TONAL = {"zh", "vi", "th"}  # here pitch makes the word, not the mood
ENGLISH_PACE = 5.0  # syllables a second without pauses in ordinary talk


class Curve:
    """Pitch in Hz (nan where unvoiced) and level in dB of a whole soundtrack, measured only where asked."""

    def __init__(self, sound: np.ndarray, parts: list[tuple[float, float]]):
        self.pitch = np.full(int(len(sound) / RATE / PITCH_STEP) + 2, np.nan, np.float32)
        self.any, self.clear = self.pitch, np.zeros(len(self.pitch), bool)
        self.level = np.full(int(len(sound) / RATE / LEVEL_STEP) + 2, -120, np.float32)
        voice, band = SwiftF0(threads=4), signal.butter(4, [100, 5000], "band", fs=RATE, output="sos")
        for start, end in parts:
            a = int(start / 0.08) * 1280  # a whole number of steps of both curves
            clip = sound[a : int(end * RATE)]
            peak = np.abs(clip).max(initial=0)
            if peak < 1e-4:
                continue
            heard = voice.detect(clip * (0.5 / peak), RATE, fmin=60, fmax=500)
            at = a // 256
            self.pitch[at : at + len(heard.pitch_hz)] = np.where(heard.confidence >= 0.5, heard.pitch_hz, np.nan)[: len(self.pitch) - at]
            self.clear[at : at + len(heard.pitch_hz)] = (heard.confidence >= 0.8)[: len(self.pitch) - at]
            low = signal.sosfilt(band, clip)
            steps = db(np.square(low[: len(low) // 160 * 160]).reshape(-1, 160).mean(1))
            self.level[a // 160 : a // 160 + len(steps)] = steps[: len(self.level) - a // 160]

    def keep(self, words: list) -> None:
        """Forgets pitch that is not the speaker's: hum and engines between and under words, and slips of an octave."""
        voice = np.full_like(self.pitch, np.nan)
        for who in {w.speaker for w in words}:
            spans = [slice(round(w.start / PITCH_STEP), round(w.end / PITCH_STEP) + 1) for w in words if w.speaker == who]
            pitch = np.concatenate([self.pitch[s] for s in spans])
            sure = pitch[np.concatenate([self.clear[s] for s in spans])]
            usual = np.nanmedian(sure if len(sure) >= 20 else pitch) if np.isfinite(pitch).any() else np.nan
            for s in spans:
                near = np.abs(12 * np.log2(self.pitch[s] / usual) - 2.5) < 11.5  # voices jump up further than down
                voice[s] = np.where(near, self.pitch[s], np.nan)
        self.any, self.pitch = self.pitch, voice

    def sure(self, start: float, end: float) -> bool:
        """False when other pitched sound, an engine or a tune, is mixed into this stretch."""
        a, b = round(start / PITCH_STEP), round(end / PITCH_STEP) + 1
        return np.isfinite(self.pitch[a:b]).sum() > 0.85 * np.isfinite(self.any[a:b]).sum()

    def pitches(self, start: float, end: float) -> np.ndarray:
        found = self.pitch[round(start / PITCH_STEP) : round(end / PITCH_STEP) + 1]
        return found[~np.isnan(found)]

    def loud(self, start: float, end: float) -> float:
        a = int(start / LEVEL_STEP)
        return float(db(np.mean(10 ** (self.level[a : max(a + 1, int(end / LEVEL_STEP))] / 10))))


ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
MONEY = {"$": "dollars", "£": "pounds", "€": "euros", "₹": "rupees"}


def number(n: int) -> str:
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            return f"{number(n // size)} {name}" + (f" {number(n % size)}" if n % size else "")
    return ONES[n] if n < 20 else TENS[n // 10] + (f" {ONES[n % 10]}" if n % 10 else "")


def said(text: str) -> str | None:
    """The usual English reading of a number written in digits."""
    found = re.fullmatch(r"([$£€₹]?)(\d{1,3}(?:,\d{3})+|\d{1,12})(?:\.(\d+))?(%?)", text.strip(".,!?;:\"'()"))
    if not found:
        return None
    coin, whole, part, share = found.groups()
    n = int(whole.replace(",", ""))
    if len(whole) == 4 and 1100 <= n < 2100 and n % 1000 > 9 and not (coin or part or share):
        read = f"{number(n // 100)} {number(n % 100) if n % 100 > 9 else f'oh {ONES[n % 10]}' if n % 100 else 'hundred'}"
    else:
        read = {100: "a hundred", 1000: "a thousand"}.get(n, number(n)) + (" point " + " ".join(ONES[int(d)] for d in part) if part else "")
    return read + (" percent" if share else "") + (f" {MONEY[coin]}" if coin else "")


def read_numbers(words: list) -> None:
    """Adds `said` to numbers in English. In "$5 million" the coin is said last."""
    for w, after in zip(words, [*words[1:], None]):
        if w.language != "en" or not (read := said(w.text)):
            continue
        coin = MONEY.get(w.text.lstrip("('\"")[:1])
        if coin and after and (scale := re.match("hundred|thousand|million|billion|trillion", after.text.lower())):
            read, after.data["said"] = read.removesuffix(f" {coin}"), f"{scale[0]} {coin}"
        w.data["said"] = read


def syllables(text: str) -> int:
    return sum(map(beats, text.split())) or 1


def beats(word: str) -> int:
    word = re.sub(r"[^\w']", "", word.lower())
    count = len(VOWELS.findall(word))
    if count > 1 and re.search(r"[^aeiouyl]e$|[^aeiouytd]ed$|[^aeiouyscxz]es$", word):
        count -= 1
    return max(count, 1)


def expected(text: str) -> float:
    """Seconds a word takes in ordinary read speech, by its letters and syllables."""
    letters = sum(c.isalnum() for c in text)
    return 0.005 + 0.055 * letters + 0.034 * syllables(text)


def describe(words: list, curve: Curve) -> None:
    """Adds pitch, level and stretch against the speaker's norm, and marks the words that stand out from those around them."""
    curve.keep(words)
    for who in {w.speaker for w in words}:
        mine = [w for w in words if w.speaker == who and "sung" not in w.data]
        voiced = [curve.pitches(w.start, w.end) for w in mine]
        if len(mine) < 5 or len(everything := np.concatenate(voiced)) < 20:
            continue
        base = float(np.median(everything))
        steps = [12 * np.log2(p / base) for p in voiced]
        top = np.array([np.percentile(p, 90) if len(p) >= 3 else np.nan for p in steps])
        level = np.array([curve.loud(w.start, w.end) for w in mine])
        length = np.log2([max(w.end - w.start, 0.03) / expected(w.data.get("said", w.text)) for w in mine])
        length[[w.err >= 100 for w in mine]] = np.nan
        after = np.array([b.start - a.end for a, b in zip(mine, mine[1:])] + [9.0])
        length -= np.nanmedian(length[after < 0.15] if np.isfinite(length[after < 0.15]).any() else length) if np.isfinite(length).any() else 0
        for w, p, loud, slow in zip(mine, steps, level - np.median(level), length):
            if len(p) >= 3:
                w.data["pitch"] = round(float(np.median(p)), 1)
            w.data["level"] = round(float(loud), 1)
            if np.isfinite(slow):
                w.data["stretch"] = round(float(2**slow), 2)
        score = np.array([standout(i, top, level, length, after) for i in range(len(mine))])
        for i, w in enumerate(mine):
            if score[i] >= 2.8 and score[i] == score[max(0, i - 3) : i + 4].max() and not {"filler", "doubt"} & w.data.keys():
                w.data["stressed"] = True


def standout(i: int, top: np.ndarray, level: np.ndarray, length: np.ndarray, after: np.ndarray) -> float:
    """How much higher, louder and longer a word is than the four on each side."""
    near = [k for k in range(max(0, i - 4), min(len(top), i + 5)) if k != i]
    higher = top[i] - np.median(top[near][np.isfinite(top[near])]) if np.isfinite(top[near]).any() else 0
    louder = level[i] - np.median(level[near])
    longer = length[i] * (0.5 if after[i] > 0.15 else 1)  # everyone slows down before a pause
    return float(np.clip(np.nan_to_num([higher / 3, louder / 3, longer / 0.5]), -1, 3).sum())


def tones(lines: list[list], curve: Curve) -> list[str]:
    """What sets each sentence apart, only as measured comparisons."""
    facts = []
    for line in lines:
        pitch = curve.pitches(line[0].start, line[-1].end)
        spoken = [w for w in line if not re.search(r"\d", w.data.get("said", w.text))]
        facts.append(
            {
                "who": line[0].speaker,
                "pitch": 12 * np.log2(np.median(pitch)) if len(pitch) >= 8 else None,
                "level": curve.loud(line[0].start, line[-1].end),
                "pace": sum(syllables(w.data.get("said", w.text)) for w in spoken) / max(sum(w.end - w.start for w in spoken), 0.05) if len(spoken) >= 2 else None,
            }
        )
    return [tone(line, fact, [f for f in facts if f["who"] == fact["who"]], curve) for line, fact in zip(lines, facts)]


def tone(line: list, fact: dict, same: list[dict], curve: Curve) -> str:
    if "sung" in line[0].data:
        return ""
    told, clean = [], curve.sure(line[0].start, line[-1].end)
    usual = lambda key: float(np.median([f[key] for f in same if f[key] is not None]))
    if fact["pace"] and line[0].err < 100:
        if len(same) >= 5:
            ratio, against = fact["pace"] / usual("pace"), "than usual"
        else:
            ratio, against = (fact["pace"] / ENGLISH_PACE if line[0].language == "en" else 1), "than ordinary talk"
        if ratio >= 1.3:
            told.append(f"faster {against}, {ratio:.1f}x")
        elif ratio <= 0.7:
            told.append(f"slower {against}, {ratio:.1f}x")
    if len(same) >= 3:
        louder = fact["level"] - usual("level")
        if abs(louder) >= 4:
            told.append(f"{abs(louder):.0f} dB {'louder' if louder > 0 else 'quieter'} than usual")
        if fact["pitch"] is not None and clean and abs(higher := fact["pitch"] - usual("pitch")) >= 2:
            told.append(f"{abs(higher):.0f} semitones {'higher' if higher > 0 else 'lower'} than usual")
    pitch = curve.pitches(line[0].start, line[-1].end)
    if len(pitch) >= 40 and clean and line[0].language not in TONAL:
        low, middle, high = 12 * np.log2(np.percentile(pitch, [10, 50, 90]))
        if high - low <= 3:
            told.append(f"flat, pitch moves {high - low:.0f} semitones")
        elif high - low >= 10:
            told.append(f"lively, pitch moves {high - low:.0f} semitones")
        close = curve.pitches(max(line[-1].start, line[-1].end - 0.25), line[-1].end)
        turn = 12 * np.log2(np.median(close[len(close) // 2 :])) - middle if len(close) >= 4 else 0
        if 3 <= turn <= 14 or -14 <= turn <= -7:  # a fall of a few semitones is how most sentences end
            told.append(f"ends {abs(turn):.0f} semitones {'higher' if turn > 0 else 'lower'}")
    return ", ".join(told)


def breaths(sound: np.ndarray, words: list) -> list[tuple[float, float, float]]:
    """Noisy, pitchless stretches of 0.12 to 0.8 s between words. Silent when something else plays under the voice."""
    found = []
    f = np.fft.rfftfreq(400, 1 / RATE)
    body, high, low = (f > 300) & (f < 7000), (f > 1000) & (f < 7000), (f > 80) & (f < 500)
    for a, b in zip(words, words[1:]):
        if not 0.2 <= b.start - a.end <= 3:
            continue
        clip = sound[int(a.start * RATE) : int(b.end * RATE)]
        frames = np.lib.stride_tricks.sliding_window_view(clip, 400)[::80]
        spectrum = np.square(np.abs(np.fft.rfft(frames * np.hanning(400)))) + 1e-10
        level = db(spectrum[:, body].sum(1))
        flat = np.exp(np.log(spectrum[:, body]).mean(1)) / spectrum[:, body].mean(1)
        tilt = db(spectrum[:, high].sum(1)) - db(spectrum[:, low].sum(1))
        i, j = int((a.end - a.start) * 200) + 4, int((b.start - a.start) * 200) - 4
        speech, floor = np.median(np.concatenate([level[:i], level[j:]])), np.percentile(level[i:j], 10) if j > i else 0
        if j - i < 24 or speech - floor < 35:
            continue
        noisy = (level > max(floor + 8, speech - 42)) & (level < speech - 8) & (flat > 0.12) & (tilt > -3)
        for p, q in runs(noisy[i:j]):
            if 24 <= q - p <= 160:
                found.append((a.start + (i + p) / 200, a.start + (i + q) / 200, 0.6))
    return found
