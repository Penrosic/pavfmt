"""Which language is spoken, and words for the languages the main recogniser does not know."""

from __future__ import annotations

import gc
import json
from difflib import SequenceMatcher

import numpy as np
import onnx_asr

from . import models, voices
from .hearing import runs

RATE = 16000
TONGUE = ("onnx-community/whisper-base", "27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c")
OTHER = ("istupakov/qwen3-asr-0.6b-onnx", "03725e0c15add5ec3431d837ddb72394cab1e9b9")
HINDI = ("OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-hi-onnx", "8960b8611af5b8c375d442d52907360176410c8b")
KNOWN = set("ar de el en es fr it ja ko nl pl pt vi zh".split())
KNOWN_TO_OTHER = set("cs da fa fi hi hu id mk ms ro ru sv th tl tr".split())
NAMES = {"hi": "Hindi", "ta": "Tamil", "te": "Telugu", "bn": "Bengali", "mr": "Marathi", "ur": "Urdu", "pa": "Punjabi", "gu": "Gujarati", "kn": "Kannada", "ml": "Malayalam", "uk": "Ukrainian", "he": "Hebrew"}


class Language:
    """The spoken language of a clip and how sure that is, from its first 30 s."""

    def __init__(self):
        get = lambda f: models.fetch(TONGUE[0], f, TONGUE[1])
        self.hear = models.session(get("onnx/encoder_model_quantized.onnx"), 4).run
        self.name = models.session(get("onnx/decoder_model_quantized.onnx"), 4).run
        self.ids = {k.strip("<|>"): v for k, v in json.loads(get("generation_config.json").read_text())["lang_to_id"].items()}

    def __call__(self, clip: np.ndarray) -> tuple[str, float]:
        size = 30 * RATE
        clip = np.pad(clip[:size], (200, 200 + max(0, size - len(clip))))
        power = voices.power(clip, np.hanning(401)[:400], 400, 160)[:3000]
        level = np.log10(np.maximum(power @ voices.slaney(80, 400).T, 1e-10))
        level = (np.maximum(level, level.max() - 8) + 4) / 4
        states = self.hear(None, {"input_features": level.T[None].astype(np.float32)})[0]
        score = self.name(["logits"], {"input_ids": np.array([[50258]]), "encoder_hidden_states": states})[0][0, -1, list(self.ids.values())]
        score = np.exp(score - score.max())
        return list(self.ids)[score.argmax()], float(score.max() / score.sum())


def recogniser(source: tuple[str, str], kind: str, files: list[str]):
    """A recogniser from pinned files."""
    folder = [models.fetch(source[0], f, source[1]) for f in ["config.json", "vocab.txt", *files]][0].parent
    return onnx_asr.load_model(kind, folder, quantization="int8", sess_options=models.options(4)).with_timestamps()


def other_words(sound: np.ndarray, chance: np.ndarray, parts: list[tuple[float, float, str]]) -> list[tuple[str, float, float, float, float, str]]:
    """(text, start, end, prob, err, language) for stretches the main recogniser cannot read.

    This recogniser gives no times. Hindi words are placed with a second one, the rest are spread over the voiced time.
    """
    model = recogniser(OTHER, "qwen3-asr", ["encoder-model.int8.onnx", "decoder-model.int8.onnx"])
    read = [model.recognize(sound[int(a * RATE) : int(b * RATE)], sample_rate=RATE) for a, b, _ in parts]
    del model
    gc.collect()
    guide = recogniser(HINDI, "nemo-conformer-ctc", ["model.int8.onnx"]) if any(name == "hi" for *_, name in parts) else None
    found = []
    for (a, b, name), heard in zip(parts, read):
        texts = heard.text.split()
        if not texts:
            continue
        prob = float(np.exp(np.mean(heard.logprobs))) if heard.logprobs else 0.5
        places = guided(guide.recognize(sound[int(a * RATE) : int(b * RATE)], sample_rate=RATE)) if name == "hi" else []
        for text, (start, end, err) in zip(texts, spread(texts, places, voiced(chance, a, b))):
            found.append((text, a + start, a + end, prob, err, name))
    return found


def guided(heard) -> list[tuple[str, float, float]]:
    """Words of the guide with their first and last sound."""
    words = []
    for token, at in zip(heard.tokens or [], heard.timestamps or []):
        if token.startswith(" ") or not words:
            words.append(["", at, at])
        words[-1][0] += token.strip()
        words[-1][2] = at + 0.08
    return [tuple(w) for w in words]


def voiced(chance: np.ndarray, start: float, end: float) -> np.ndarray:
    """Seconds after `start` of every 32 ms step that carries a voice."""
    a = int(start * 31.25)
    steps = np.flatnonzero(chance[a : int(end * 31.25) + 1] > 0.5) / 31.25
    return steps if len(steps) else np.linspace(0, end - start, 50)


def spread(texts: list[str], places: list[tuple[str, float, float]], voice: np.ndarray) -> list[tuple[float, float, float]]:
    """Start, end and error in ms of each word: exact where the guide heard the same word, by length of word between."""
    size = np.cumsum([0, *(len(t) + 1 for t in texts)])
    at = voice[np.ceil(size / size[-1] * (len(voice) - 1)).astype(int)]
    same = pair(texts, [p[0] for p in places])
    if same:
        known = {0: min(at[0], places[0][1]), len(texts): max(places[-1][2], places[same[-1][1]][2])} | {i: places[j][1] for i, j in same}
        at = np.interp(size, size[sorted(known)], [known[i] for i in sorted(known)])
    ends = dict((i, places[j][2]) for i, j in same)
    exact = {i for i, _ in same}
    return [(at[i], max(at[i] + 0.04, min(ends.get(i, at[i + 1]), at[i + 1])), 80 if i in exact else 250 if same else 500) for i in range(len(texts))]


def pair(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    """Places where two readings of the same sound have the same word, in order."""
    clean = lambda t: "".join(c for c in t if c.isalnum() or "\u0900" <= c <= "\u097f" and c not in "।॥")
    a, b = [clean(t) for t in a], [clean(t) for t in b]
    alike = np.array([[SequenceMatcher(None, x, y).ratio() for y in b] for x in a]).reshape(len(a), len(b))
    alike[alike < 0.6] = 0
    best = np.zeros((len(a) + 1, len(b) + 1))
    for i in range(len(a)):
        for j in range(len(b)):
            best[i + 1, j + 1] = max(best[i, j + 1], best[i + 1, j], best[i, j] + alike[i, j])
    i, j, found = len(a), len(b), []
    while i and j:
        if best[i, j] == best[i - 1, j]:
            i -= 1
        elif best[i, j] == best[i, j - 1]:
            j -= 1
        else:
            i, j = i - 1, j - 1
            found.append((i, j))
    return found[::-1]
