"""Voice: which words, exactly when, by whom, and how they were said."""

from __future__ import annotations

import gc
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import hearing, languages, models, prosody, voices
from .core import Event, Job
from .hearing import runs

RATE, STEP = 16000, 512  # the voice detector gives one answer per 512 samples, 32 ms
WORDS = ("istupakov/cohere-transcribe-2.0-nano-onnx", "973ca64d832712b3f731cf6c3aa6e36235400fe4")
FILLERS = {"um", "umm", "uh", "uhm", "erm", "er", "hmm", "hm", "mm", "mhm", "ah", "eh", "euh", "äh", "ähm", "eeh", "ehm"}
SHORT_FORMS = {"mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "e.g.", "i.e.", "no.", "prof.", "sr.", "jr."}
UNSPACED = {"zh", "ja"}  # written without spaces: every token is a word
PAUSE, LONGEST_PAUSE = 0.25, 4.0  # s, a longer gap is not a pause in talk but its end


@dataclass
class Word:
    """Times in seconds."""

    text: str
    start: float
    end: float
    prob: float
    err: float = 20
    language: str = "en"
    speaker: int = 0
    data: dict = field(default_factory=dict)


def run(job: Job) -> None:
    if not job.media.has_audio:
        job.absent.append("Voice: the file has no sound.")
        return
    sound = job.mono16
    if len(sound) < RATE:
        job.absent.append(f"Voice: {len(sound) / RATE:.1f} s of sound is too short to tell.")
        return
    chance = voice_chance(sound)
    heard = lambda a, b: chance[int(a * RATE / STEP) : int(b * RATE / STEP) + 1].max(initial=0) >= 0.3
    parts = [(a, b) for a, b in chunks(chance, len(sound) / RATE) if heard(a, b)]
    with ThreadPoolExecutor(1) as aside:
        curve = aside.submit(prosody.Curve, sound, parts)
        try:
            words, unknown = recognise(sound, parts, chance)
        except models.Unavailable as error:
            job.warnings.append(f"Voice activity only. Could not transcribe words: {error}")
            for a, b in runs(chance >= 0.5):
                if b - a >= 3:
                    job.events.append(Event("voice", "voice_activity", a * 32, min(b * 32, len(sound) / 16),
                                            float(chance[a:b].mean()), 32, "Silero VAD"))
            return
        curve = curve.result()
    words = backed(words, chance)
    hold(words, chance)
    prosody.read_numbers(words)
    for name, spans in unknown.items():
        job.warnings.append(f"Someone speaks {name} at {clock(spans)}. Its words are missing: no word recogniser for it here.")
    if stray := unworded(words, chance, [s for v in unknown.values() for s in v]):
        job.absent.append(f"Words: a voice-like sound with no clear words at {clock(stray)}.")
    if not words:
        job.absent.append("Voice: nobody speaks or sings words.")
        return
    try:
        voices.assign(sound, words)
    except models.Unavailable as error:
        job.warnings.append(f"Could not separate speakers: {error}")
    lines = list(sentences(words))
    try:
        mark_sung(sound, lines)
    except models.Unavailable as error:
        job.warnings.append(f"Could not check for singing: {error}")
    prosody.describe(words, curve)
    tones = prosody.tones(lines, curve)
    names = {v: f"V{i + 1}" for i, v in enumerate(dict.fromkeys(w.speaker for w in words))}
    for line, tone in zip(lines, tones):
        spaced = line[0].language not in UNSPACED
        data = {"text": (" " if spaced else "").join(w.text for w in line), "speaker": names[line[0].speaker], "language": line[0].language}
        data |= {"wpm": round(60 * len(line) / max(line[-1].end - line[0].start, 0.1))} if spaced else {}
        data |= {"tone": tone} if tone else {}
        data |= {"sung": True} if "sung" in line[0].data else {}
        job.events.append(event("speech", line[0].start, line[-1].end, float(np.mean([w.prob for w in line])), line[0].err, data))
    for w in words:
        job.events.append(event("word", w.start, w.end, w.prob, w.err, {"text": w.text, "speaker": names[w.speaker]} | w.data))
    for a, b in zip(words, words[1:]):
        if PAUSE <= b.start - a.end <= LONGEST_PAUSE:
            job.events.append(event("pause", a.end, b.start, 1, a.err, {}))
    for a, b, sure in prosody.breaths(sound, words):
        job.events.append(event("breath", a, b, sure, 40, {}))


def event(kind: str, start: float, end: float, conf: float, err: float, data: dict) -> Event:
    return Event("voice", kind, start * 1000, end * 1000, conf, err, "speech", data)


def clock(spans: list[tuple[float, float]]) -> str:
    told = [f"{int(a // 60)}:{a % 60:04.1f} to {int(b // 60)}:{b % 60:04.1f}" for a, b in spans[:6]]
    return ", ".join(told) + (f" and {len(spans) - 6} more" if len(spans) > 6 else "")


# ---- where a voice is


def voice_chance(sound: np.ndarray) -> np.ndarray:
    """One probability per 32 ms, in bounded sequences with a second of run-up."""
    run = models.session(Path(__file__).parent / "weights" / "silero_vad_16k_sequence.onnx", 1).run
    size, lead = 938, 31
    padded = np.pad(sound, (64 + lead * STEP, STEP - 1))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 64 + STEP)[::STEP]
    state = np.zeros((1, 1, 128), np.float32)
    out = np.empty(len(windows) - lead, np.float32)
    for i in range(0, len(out), size):
        rows = windows[i : i + size + lead]
        out[i : i + size] = run(None, {"input": rows, "h": state, "c": state})[0][lead:]
    return out


def chunks(chance: np.ndarray, length: float, least: float = 8, most: float = 30) -> list[tuple[float, float]]:
    """Up to 35 s goes in whole. Longer sound is cut in the widest quiet stretch of the next 8 to 30 s."""
    second = RATE / STEP
    quiet = np.array([(a / second, b / second) for a, b in runs(chance < 0.3)]).reshape(-1, 2)
    cuts = [0.0]
    while length - cuts[-1] > most + 5:
        middle = quiet.mean(1)
        near = quiet[(middle > cuts[-1] + least) & (middle < cuts[-1] + most)]
        cuts.append(float(near[np.argmax(near[:, 1] - near[:, 0])].mean()) if len(near) else cuts[-1] + most)
    return list(zip(cuts, [*cuts[1:], length]))


# ---- which words


def recognise(sound: np.ndarray, parts: list[tuple[float, float]], chance: np.ndarray) -> tuple[list[Word], dict[str, list[tuple[float, float]]]]:
    """Every word with its times, and the stretches in a language nothing here can read."""
    words, other, unknown = [], [], {}
    if not parts:
        return words, unknown
    language = None
    model = languages.recogniser(WORDS, "cohere-transcribe-2", ["encoder-model.int8.onnx", "decoder-model.int8.onnx", "alignment.json"], main=True)
    for a, b in parts:
        clip = sound[int(a * RATE) : int(b * RATE)]
        heard = model.recognize(clip, sample_rate=RATE)
        if languages.plainly_english(heard):
            words += timed(heard, a, b, "en")
            continue
        language = language or languages.Language()
        name, sure = language(clip)
        if name == "hi" and sure >= 0.4:  # mixed Hindi and English reads as fluent nonsense in the main recogniser
            other.append((a, b, name))
            continue
        fluent = bool(heard.logprobs) and np.mean(heard.logprobs) > -0.1
        if name in languages.KNOWN or sure < 0.4 or fluent:
            words += timed(heard, a, b, name if name in languages.KNOWN else "en")
        elif name in languages.KNOWN_TO_OTHER:
            other.append((a, b, name))
        else:
            unknown.setdefault(languages.NAMES.get(name, f"a language with the code {name}"), []).append((a, b))
    del model, language
    gc.collect()
    if other:
        words += [Word(text, start, end, prob, err, name) for text, start, end, prob, err, name in languages.other_words(sound, chance, other)]
        words.sort(key=lambda w: w.start)
    return words, unknown


def timed(heard, start: float, end: float, language: str) -> Iterator[Word]:
    """Joins tokens to words. When the model could not place them, spreads them evenly and says so in `err`."""
    texts, spans, probs = [], [], []
    count = len(heard.tokens or [])
    placed = heard.timestamps is not None
    for i, token in enumerate(heard.tokens or []):
        if not token:
            continue
        a = heard.timestamps[i] if placed else (end - start) * i / count
        b = heard.end_timestamps[i] if placed else (end - start) * (i + 1) / count
        if token.startswith(" ") or not texts or language in UNSPACED and any(c.isalnum() for c in token):
            texts.append(""), spans.append([a, b]), probs.append(0.0)
        texts[-1] += token
        spans[-1][1] = b
        probs[-1] = min(probs[-1], heard.logprobs[i])
    for text, (a, b), p in zip(texts, spans, probs):
        if text.strip():
            yield Word(text.strip(), start + a, start + b, float(np.exp(p)), 20 if placed else 1000, language)


# ---- which words to believe


def plain(text: str) -> str:
    return re.sub(r"[^\w']+", "", text.lower())


def stuck(texts: list[str], times: int = 4) -> set[int]:
    """Places where the same one to three words come four times running: a recogniser caught on sound without words."""
    found = set()
    for size in (1, 2, 3):
        run = 0
        for i in range(size, len(texts)):
            run = run + 1 if texts[i] == texts[i - size] else 0
            if run >= size * (times - 1):
                found |= set(range(i - run - size + 1, i + 1))
    return found


def backed(words: list[Word], chance: np.ndarray) -> list[Word]:
    """Drops words the sound does not carry, and marks the ones that stay in doubt."""
    second = RATE / STEP
    voice = [float(chance[int(max(w.start - 0.03, 0) * second) : int((w.end + 0.03) * second) + 1].max(initial=0)) for w in words]
    loop = stuck([plain(w.text) for w in words])
    kept = []
    for i, w in enumerate(words):
        silent = voice[i] < 0.3
        alone = silent and not any(0 <= k < len(words) and voice[k] < 0.3 for k in (i - 1, i + 1))
        if i in loop and np.median([voice[k] for k in loop]) < 0.5 or silent and not (alone and w.prob > 0.5):
            continue
        if silent or w.prob < 0.35:
            w.data["doubt"] = True
        if plain(w.text) in FILLERS:
            w.data["filler"] = True
        kept.append(w)
    return kept


def hold(words: list[Word], chance: np.ndarray) -> None:
    """Lets a drawn-out last word last as long as the voice does."""
    second = RATE / STEP
    for i, w in enumerate(words):
        limit = min(words[i + 1].start - 0.05 if i + 1 < len(words) else len(chance) / second, w.end + 2)
        at = int(w.end * second)
        while at / second < limit and at < len(chance) and chance[at] > 0.5:
            at += 1
        if at / second - w.end > 0.25:  # the detector itself lingers for up to 0.1 s
            w.end = min(at / second - 0.06, limit)


def mark_sung(sound: np.ndarray, lines: list[list[Word]]) -> None:
    """Marks lines whose middle two seconds sound like music with singing and not like talk."""
    size, middle = 2 * RATE, [(line[0].start + line[-1].end) / 2 for line in lines]
    clips = [sound[max(0, int(m * RATE) - size // 2) :][:size] for m in middle]
    scores = hearing.name_sounds([np.pad(c, (0, size - len(c))) for c in clips])
    names = hearing.names()
    singing = scores[:, [names.index(n) for n in ("Singing", "Female singing", "Male singing", "Child singing", "Rapping", "Choir")]].max(1)
    for line, talk, music, sung in zip(lines, scores[:, names.index("Speech")], scores[:, names.index("Music")], singing):
        if talk < 0.1 and music > 0.5 and sung > 0.04:
            for w in line:
                w.data["sung"] = True


def unworded(words: list[Word], chance: np.ndarray, known: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Stretches of 0.3 s or more that sound like a voice but gave no words."""
    second = RATE / STEP
    voice = chance > 0.5
    for a, b in [(w.start - 0.15, w.end + 0.15) for w in words] + known:
        voice[int(max(a, 0) * second) : int(b * second) + 1] = False
    return [(a / second, b / second) for a, b in runs(voice) if b - a >= 0.3 * second]


def sentences(words: list[Word]) -> Iterator[list[Word]]:
    """Ends a line at closing punctuation, at a new speaker, or at a second of silence."""
    line: list[Word] = []
    for w in words:
        if line and (ends(line[-1].text) or w.speaker != line[-1].speaker or w.start - line[-1].end >= 1 or w.language != line[-1].language):
            yield line
            line = []
        line.append(w)
    if line:
        yield line


def ends(text: str) -> bool:
    return text.rstrip("\"'”’)»").endswith((".", "?", "!", "…", "。", "？", "！", "।", "؟")) and text.lower() not in SHORT_FORMS
