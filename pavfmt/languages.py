"""Which language is spoken, and words for the languages the main recogniser does not know."""

from __future__ import annotations

import gc
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from huggingface_hub import constants

from . import models, unheard, voices
from .graphs import float_convolutions
from .hearing import runs

with unheard():
    import onnx_asr
    import onnxruntime as ort

RATE = 16000
TONGUE = ("onnx-community/whisper-base", "27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c")
OTHER = ("istupakov/qwen3-asr-0.6b-onnx", "03725e0c15add5ec3431d837ddb72394cab1e9b9")
HINDI = ("OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-hi-onnx", "8960b8611af5b8c375d442d52907360176410c8b")
SUMS, PIECE = "sums.json", 1 << 22  # of a prepared model: what every 4 MB of it add up to
STOPS = " ,.;:?!…।॥，。？！、"
KNOWN = set("ar de el en es fr it ja ko nl pl pt vi zh".split())
KNOWN_TO_OTHER = set("cs da fa fi hi hu id mk ms ro ru sv th tl tr".split())
SCRIPTS = {name: re.compile(f"[{signs}]") for name, signs in (("ja", "\u3040-\u30ff"), ("ko", "\uac00-\ud7af"), ("el", "\u0370-\u03ff"), ("zh", "\u3400-\u9fff"))}
COMMON = set("the a an and of to in is it that you for with this are was be we i at have not but they from as so my your our what".split())
NAMES = {"hi": "Hindi", "ta": "Tamil", "te": "Telugu", "bn": "Bengali", "mr": "Marathi", "ur": "Urdu", "pa": "Punjabi", "gu": "Gujarati", "kn": "Kannada", "ml": "Malayalam", "uk": "Ukrainian", "he": "Hebrew", "ru": "Russian", "tr": "Turkish", "th": "Thai", "id": "Indonesian", "cs": "Czech", "da": "Danish", "sv": "Swedish", "fi": "Finnish", "hu": "Hungarian", "ro": "Romanian"}


def named(code: str) -> str:
    return NAMES.get(code, f"a language with the code {code}" if code else "a language that could not be told")


class Language:
    """The spoken language of a clip and how sure that is, from its first 30 s."""

    def __init__(self):
        get = lambda f: models.fetch(TONGUE[0], f, TONGUE[1])
        self.hear = models.session(get("onnx/encoder_model_quantized.onnx"), 2).run
        self.name = models.session(get("onnx/decoder_model_quantized.onnx"), 1).run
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


def plainly(heard) -> str | None:
    """The language of sure words that can be in no other: a quarter of them the commonest of English, or a script that one language alone is written in.
    Hindi heard as English fails one or the other."""
    sure = [p for token, p in zip(heard.tokens or [], heard.logprobs or []) if token.strip(STOPS)]  # where a comma goes says nothing about the language
    if not sure or np.mean(sure) <= -0.07:
        return None
    words = [w.strip(".,!?").lower() for w in heard.text.split()]
    if len(words) >= 5 and sum(w in COMMON for w in words) >= len(words) / 4:
        return "en"
    signs = [c for c in heard.text if c.isalpha()]
    return next((name for name, script in SCRIPTS.items() if len(signs) >= 10 and sum(bool(script.match(c)) for c in signs) >= len(signs) / 4), None)


def recogniser(source: tuple[str, str], kind: str, files: list[str], keep: bool = False):
    """A recogniser from pinned files. With `keep` a prepared copy stays on disk, which needs far less memory."""
    names = ["config.json", "vocab.txt", *files]
    folder = [models.fetch(source[0], f, source[1]) for f in names][0].parent

    def opened(place: Path, level: ort.GraphOptimizationLevel):
        encoder, decoder = models.options(4), models.options(1)  # a decoder's steps, one word piece each, are too small to share out
        encoder.graph_optimization_level = decoder.graph_optimization_level = level
        return onnx_asr.load_model(kind, place, quantization="int8", sess_options=encoder, decoder_config={"sess_options": decoder}).with_timestamps()

    if keep and (ready := prepared(folder, names, source[1])):
        try:
            return opened(ready, ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
        except Exception as problem:
            from .cli import starving

            if starving(problem):
                raise
            shutil.rmtree(ready, ignore_errors=True)  # a part of it is gone: the next run makes it anew
    return opened(folder, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)


def sums(folder: Path) -> list[list]:
    """File, place and sum of every piece of a prepared model. Read side by side, it is in memory before the runtime asks for it page by page: that opens it faster."""

    def one(part: tuple[Path, int]) -> list:
        with part[0].open("rb") as f:
            f.seek(part[1])
            return [part[0].name, part[1], zlib.crc32(f.read(PIECE))]

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(one, [(p, at) for p in sorted(folder.iterdir()) if p.name != SUMS for at in range(0, p.stat().st_size, PIECE)]))


def prepared(folder: Path, names: list[str], revision: str) -> Path | None:
    """The model with its graphs already optimised for this processor and runtime. Made when it is not there, None when it cannot be."""
    machine = "".join(c for c in platform.processor() or platform.node() if c.isalnum())  # many Linux systems do not name the processor
    ready = Path(constants.HF_HUB_CACHE).parent / "pavfmt" / f"{revision[:12]}-{ort.__version__}-{machine}-mapped"

    def whole() -> bool:
        with suppress(OSError, ValueError):
            return json.loads((ready / SUMS).read_text("utf-8")) == sums(ready)
        return False

    if whole():
        with suppress(OSError):
            os.utime(ready)  # so that it is known to be in use
        return ready
    shutil.rmtree(ready, ignore_errors=True)  # after a power cut a file can have its size and not its content
    making = None
    try:
        ready.parent.mkdir(parents=True, exist_ok=True)
        for old in ready.parent.iterdir():  # each is hundreds of MB, and every new version of the runtime needs its own
            if old.name == ready.name.removesuffix("-mapped") or time.time() - old.stat().st_mtime > (1 if old.name.startswith("tmp") else 30) * 86400:  # the first is the form of earlier versions
                shutil.rmtree(old, ignore_errors=True)
        if shutil.disk_usage(ready.parent).free < 3e9:
            raise OSError("less than 3 GB are free")
        making = Path(tempfile.mkdtemp(dir=ready.parent))
        print("  preparing a model for speech, only this once: about half a minute", file=sys.stderr, flush=True)
        for name in names:
            if name.endswith(".onnx"):
                how = models.options(4)
                how.optimized_model_filepath = str(making / name)
                # its numbers in a file of their own, laid out as the processor wants them: that is mapped, where a copy has to be set aside in memory
                how.add_session_config_entry("session.optimized_model_external_initializers_file_name", f"{name}.data")
                how.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes", "1024")
                how.add_session_config_entry("session.save_external_prepacked_constant_initializers", "1")
                model = (folder / name).read_bytes()
                model = float_convolutions(model) if b"ConvInteger" in model else str(folder / name)
                ort.InferenceSession(model, how, providers=["CPUExecutionProvider"])
            else:
                shutil.copyfile(folder / name, making / name)
        (making / SUMS).write_text(json.dumps(sums(making)), "utf-8")
        return making.rename(ready)
    except Exception as problem:  # a read-only disk or a second run doing the same must not stop the analysis
        if making:
            shutil.rmtree(making, ignore_errors=True)
        if whole():
            return ready  # a second run has made it meanwhile
        print(f"  a model is loaded the slow way, no faster copy could be kept: {problem}"[:200], file=sys.stderr, flush=True)
        return None


def other_words(sound: np.ndarray, chance: np.ndarray, parts: list[tuple[float, float, str]]) -> list[tuple[str, float, float, float, float, str]]:
    """(text, start, end, prob, err, language) for stretches the main recogniser cannot read.

    This recogniser gives no times. Hindi words are placed with a second one, which also settles doubtful ones. The rest are spread over the voiced time.
    """
    model = recogniser(OTHER, "qwen3-asr", ["encoder-model.int8.onnx", "decoder-model.int8.onnx"])
    read = [model.recognize(sound[int(a * RATE) : int(b * RATE)], sample_rate=RATE) for a, b, _ in parts]
    del model
    gc.collect()
    guide = models.unless_missing([], "", lambda: recogniser(HINDI, "nemo-conformer-ctc", ["model.int8.onnx"], keep=True)) if any(name == "hi" for *_, name in parts) else None  # without it their times are rough, and say so
    found = []
    for (a, b, name), heard in zip(parts, read):
        words, places = scored(heard), []
        if guide and name == "hi":
            second = guide.recognize(sound[int(a * RATE) : int(b * RATE)], sample_rate=RATE)
            words, places = settled(words, scored(second)), guided(second)
        if not words:
            continue
        texts = [text for text, _ in words]
        for (text, prob), (start, end, err) in zip(words, spread(texts, places, voiced(chance, a, b))):
            found.append((text, a + start, a + end, prob, err, name))
    return found


def scored(heard) -> list[tuple[str, float]]:
    """Words with the chance of their least sure part. Stops do not count."""
    words = [["", 0.0]]
    for token, sure in zip(heard.tokens or [], heard.logprobs or [np.log(0.5)] * len(heard.tokens or [])):
        first, *more = token.split(" ")
        words[-1][0] += first
        words += [[part, 0.0] for part in more]
        if token.strip(STOPS):
            words[-1][1] = min(words[-1][1], sure)
    return [(text, float(np.exp(sure))) for text, sure in words if text]


def settled(words: list[tuple[str, float]], second: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """The first reading, with the second one's wording where the first is unsure and both sound alike. English words inside Hindi stay as they are."""
    alike = lambda one, two: SequenceMatcher(None, *("".join(clean(t) for t, _ in side) for side in (one, two)), autojunk=False).ratio()
    found = []
    for how, a, b, c, d in SequenceMatcher(None, [clean(t) for t, _ in words], [clean(t) for t, _ in second], autojunk=False).get_opcodes():
        mine, other, rest = words[a:b], second[c:d], []
        while how == "replace" and len(mine) > 1 < len(other) and mine[-1][1] >= 0.9 and alike(mine[-1:], other[-1:]) >= 0.6:  # sure, and only spelled otherwise
            rest, mine, other = [mine[-1], *rest], mine[:-1], other[:-1]
        if how == "replace" and min(sure for _, sure in mine) < 0.6 and not any(clean(t).isascii() for t, _ in mine) and alike(mine, other) >= 0.5:
            last = mine[-1][0]
            mine = [*other[:-1], (other[-1][0] + last[len(last.rstrip(STOPS)) :], other[-1][1])]
        found += mine + rest
    return found


def clean(text: str) -> str:
    return "".join(c for c in text if c.isalnum() or "\u0900" <= c <= "\u097f" and c not in "।॥")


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
