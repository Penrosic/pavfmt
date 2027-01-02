"""Voice: which words, exactly when, by whom, and how they were said."""

from __future__ import annotations

import gc
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import takewhile
from math import ceil, floor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import hearing, languages, models, prosody, voices
from .core import Event, Job
from .hearing import runs
from .pack import Kept

RATE, STEP = 16000, 512  # the voice detector gives one answer per 512 samples, 32 ms
WORDS = ("istupakov/cohere-transcribe-2.0-nano-onnx", "973ca64d832712b3f731cf6c3aa6e36235400fe4")
FILLERS = {"um", "umm", "uh", "uhm", "erm", "er", "hmm", "hm", "mm", "mhm", "ah", "eh", "euh", "äh", "ähm", "eeh", "ehm"}
ENGLISH_FILLERS = {"um", "er"}  # elsewhere these are words: "um acht", "er sagt", "um carro"
SHORT_FORMS = {"mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "e.g.", "i.e.", "no.", "prof.", "sr.", "jr."}
VOICES = ("Speech", "Male speech", "Female speech", "Child speech", "Shout", "Yell", "Screaming", "Children shouting")
UNSPACED = {"zh", "ja"}  # written without spaces: every token is a word
COMMAS = (",", ";", ":", "،", "؛", "、", "，", "；", "：")
PAUSE, LONGEST_PAUSE = 0.25, 4.0  # s, a longer gap is not a pause in talk but its end
LONGEST, PIECE = 30, 10  # s of talk read in one go. A quick look reads several short pieces at a time: twice as fast, and no more words are wrong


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
    length, two = len(sound) / RATE, apart(job.audio)
    back = lambda t: t - length - 1 if two is not None and t >= length else t
    if two is not None:  # one after the other, or the words of two who talk at once are lost
        sound = two
    kept = answers(job)
    with ThreadPoolExecutor(2) as aside:
        loading: list[Future] = []
        chance = voice_chance(sound, lambda: loading.append(aside.submit(Recalled, kept) if kept.known else aside.submit(main_recogniser)))
        sounds = models.unless_missing(job.warnings, "Singing was not looked for", lambda: job.once(hearing.over_time))
        talk = Talk(sound, chance, PIECE if kept.known else LONGEST, unheard(chance, *sounds) if sounds and two is None else [])
        curve = aside.submit(prosody.Curve, sound, [span for part in talk.parts for span in talk.spans(*part)])
        try:
            words, unknown = recognise(talk.sound, talk.parts, talk.chance, loading, None, job.warnings)
        except models.Missing:
            heard = [(a * STEP / RATE, b * STEP / RATE) for a, b in runs(hearing.bridged(chance > 0.5, 10)) if b - a > 2]
            job.warnings.append(f"A voice is heard at {clock([(back(a), back(b)) for a, b in heard], job.media.offset)}. What it says was not read.")
            kept.close()
            raise
        curve = curve.result()
    kept.close()
    words = settle(job, talk, chance, words, unknown, back=back)
    if two is not None:
        words = one_side_each(words, job.audio, back)
    for a, b, sure in singing(*sounds, words) if sounds else ():
        job.events.append(event("singing", a, min(b, len(sound) / RATE), sure, 1000, {}))
    if not words:
        job.absent.append("Voice: no words made out, neither spoken nor sung.")
        return
    over, doubtful = models.unless_missing(job.warnings, "Voices were not told apart", lambda: voices.assign(sound, words)) or ([], {})
    lines = list(sentences(words))
    if sounds and two is None:
        mark_sung(*sounds, lines)
        if rest := wordless(*sounds, words):
            what = f"sung words: {rest} s of the song are without any, and there may be more to hear there"
            job.events.append(event("gap", 0, job.media.duration_ms / 1000, 1, 50, {"what": what}))
    usual = prosody.describe(words, curve)
    tones = prosody.tones(lines, curve)
    sides = one_sided(job.audio, words) if two is None else {w.speaker: "left" if back(w.start) == w.start else "right" for w in words}
    if two is not None:
        for w in words:
            w.start, w.end = back(w.start), w.end - w.start + back(w.start)
        words.sort(key=lambda w: w.start)
        over = crossings(words)
    names = {v: f"V{i + 1}" for i, v in enumerate(dict.fromkeys(w.speaker for w in words))}
    for line, tone in zip(lines, tones):
        spaced = line[0].language not in UNSPACED
        data = {"text": (" " if spaced else "").join(w.text for w in line), "speaker": names[line[0].speaker], "language": line[0].language}
        data |= {"wpm": round(60 * len(line) / max(line[-1].end - line[0].start, 0.1))} if spaced else {}
        data |= {"hz": usual[line[0].speaker]} if line[0].speaker in usual else {}
        data |= {"tone": tone} if tone else {}
        data |= {"sung": True} if "sung" in line[0].data else {}
        data |= {"side": sides[line[0].speaker]} if line[0].speaker in sides else {}
        data |= {"maybe": names[doubtful[line[0].speaker]]} if doubtful.get(line[0].speaker) in names else {}
        job.events.append(event("speech", line[0].start, line[-1].end, float(np.mean([w.prob for w in line])), line[0].err, data))
    for w in words:
        job.events.append(event("word", w.start, w.end, w.prob, w.err, {"text": w.text, "speaker": names[w.speaker]} | w.data))
    silent = 0.0
    for a, b in zip(words, words[1:]):
        silent = max(silent, a.end)  # of two who talk at once the other may still speak
        if PAUSE <= b.start - silent <= LONGEST_PAUSE:
            job.events.append(event("pause", silent, b.start, 1, a.err, {}))
    for a, b, who, begins in entrances(over, words):
        job.events.append(event("overlap", a, b, 0.8, 50, ({"speaker": names[who]} if who in names else {}) | ({"begins": True} if begins else {})))


def settle(job: Job, talk: Talk, chance: np.ndarray, words: list[Word], unknown: dict[str, list[tuple[float, float]]], later: dict = {}, back: Callable[[float], float] = lambda t: t) -> list[Word]:
    """The words on the clock of the whole sound, without those it does not carry. Says where somebody speaks in a language that could not be read, here or only `later`, in times that `back` puts on the clock of the video."""
    words, extra = ([w for w in words if (w.start >= talk.end) == late] for late in (False, True))
    for w in (*words, *extra):
        start = talk.when(w.start)
        w.start, w.end = start, start + w.end - w.start
    unknown, later = ({name: [span for part in parts for span in talk.spans(*part)] for name, parts in found.items()} for found in (unknown, later))
    words, lost = backed(words, chance), []
    for a, b in talk.more:
        said = [w for w in extra if a - 0.5 <= w.start < b + 0.5]
        if any(w.start < b and w.end > a for w in words):
            continue
        if said and np.mean([w.prob for w in said]) >= 0.7:
            words += said
        else:  # out of noise a recogniser makes words, but no sure ones
            lost.append((a, b))
    words.sort(key=lambda w: w.start)
    to_voice(words, chance)
    hold(words, chance, talk.whole)
    prosody.read_numbers(words)
    at = lambda spans: clock([(back(a), back(b)) for a, b in spans], job.media.offset)
    for name, spans in unknown.items():
        job.warnings.append(f"Someone speaks {name} at {at(spans)}. Its words are missing: no word recogniser for it here.")
    for name, spans in later.items():
        job.warnings.append(f"Someone speaks {name} at {at(spans)}. A quick look cannot read it, the full run can.")
    for a, b in [*unworded(words, chance, [s for v in (*unknown.values(), *later.values()) for s in v]), *lost]:
        if b - a >= 0.5:
            once = (a, b) in lost and b - a < 1.5  # one look of the sound names, and they take knocks and a crowd for a voice too
            what = "perhaps a voice, no words made out" if once else "a voice, its words not made out"
            job.events.append(event("gap", back(a), back(a) + b - a, 1, 50, {"what": what}))
    return words


def entrances(over: list[tuple[float, float, int | None]], words: list[Word]) -> Iterator[tuple[float, float, int | None, bool]]:
    """Talk under another voice, joined over short breaks, and whether a turn begins there, whose first words nobody could read."""
    joined: list[list] = []
    for a, b, who in over:
        if joined and joined[-1][2] == who and a - joined[-1][1] < 0.3:
            joined[-1][1] = b
        else:
            joined.append([a, b, who])
    for a, b, who in joined:
        own = [w for w in words if w.speaker == who]
        silent = not any(a - 1 < w.end and w.start < a + 0.1 for w in own)
        yield a, b, who, silent and any(a + 0.15 < w.start < b + 0.4 for w in own)


def event(kind: str, start: float, end: float, conf: float, err: float, data: dict) -> Event:
    return Event("voice", kind, start * 1000, end * 1000, conf, err, "speech", data)


def clock(spans: list[tuple[float, float]], offset: float = 0) -> str:
    told = [f"{int(a // 60)}:{a % 60:04.1f} to {int(b // 60)}:{b % 60:04.1f}" for a, b in np.array(spans[:6]) + offset / 1000]
    return ", ".join(told) + (f" and {len(spans) - 6} more" if len(spans) > 6 else "")


# ---- two voices, each on a side of its own


def apart(sound: np.ndarray) -> np.ndarray | None:
    """The left side, a second of silence and the right side, at 16 kHz, where one person speaks on the left and another on the right. None for all other sound."""
    left, right = (hearing.levels(sound[:, [c]], 100) for c in (0, 1))
    loud = np.maximum(left, right)
    more = (right - left)[loud > np.percentile(loud, 95) - 20] if len(loud) else loud  # without the room between the sentences
    if not len(more) or min((more > 12).mean(), (more < -12).mean()) < 0.1 or (np.abs(more) > 12).mean() < 0.5:
        return None
    both = [hearing.resample(sound[:, c], 1, 3) for c in (0, 1)]
    speaks = loud > np.percentile(loud, 95) - 20
    both = [without(both[0], both[1], speaks & (right - left > 12)), without(both[1], both[0], speaks & (left - right > 12))]
    if min((voice_chance(side) > 0.5).sum() for side in both) < RATE / STEP:  # a second of voice
        return None
    return np.concatenate([both[0], np.zeros(RATE, np.float32), both[1]])


def without(side: np.ndarray, other: np.ndarray, silent: np.ndarray) -> np.ndarray:
    """A side without what it hears of the other one: as much of it as where only the other speaks, which `silent` marks for every 0.1 s."""
    step = RATE // 10
    count = min(len(side) // step, len(silent))
    mine, theirs = (x[: count * step].reshape(count, step)[silent[:count]] for x in (side, other))
    return side - float((mine * theirs).sum() / max((theirs * theirs).sum(), 1e-9)) * other


def louder(word: Word, sound: np.ndarray, back: Callable[[float], float]) -> float:
    """dB by which a word of one side is louder there than on the other side at that moment."""
    at = back(word.start)
    left, right = hearing.db(np.square(sound[int(at * hearing.RATE) : int((at + word.end - word.start) * hearing.RATE) + 1]).mean(0))
    return float(left - right if at == word.start else right - left)


def one_side_each(words: list[Word], sound: np.ndarray, back: Callable[[float], float]) -> list[Word]:
    """Without the words that are only the other side's voice, heard from afar: much softer than there, or the same word at the same moment as there."""
    here = [(w, back(w.start), back(w.start) == w.start, louder(w, sound, back)) for w in words]
    alike = defaultdict(list)
    for row in here:
        alike[plain(row[0].text)].append(row)
    twin = lambda w, at, side, level: any(side != other and abs(at - when) < 0.3 and level < there for _, when, other, there in alike[plain(w.text)])
    return [row[0] for row in here if row[3] > -12 and not twin(*row)]


def crossings(words: list[Word]) -> list[tuple[float, float, int]]:
    """When two speakers have words at the same time, for 0.1 s and more, and which of them came in later."""
    turns: list[list] = []
    for w in words:
        last = next((t for t in reversed(turns) if t[2] == w.speaker), None)
        if last and w.start - last[1] < 0.5:
            last[1] = max(last[1], w.end)
        else:
            turns.append([w.start, w.end, w.speaker])
    found = [(b[0], min(a[1], b[1]), b[2]) for i, a in enumerate(turns) for b in takewhile(lambda b: b[0] < a[1], turns[i + 1 :]) if b[2] != a[2]]
    return sorted(f for f in found if f[1] - f[0] >= 0.1)


# ---- where a voice is


def voice_chance(sound: np.ndarray, first: Callable[[], object] = lambda: None) -> np.ndarray:
    """Chance of a voice for every 32 ms. Reads 30 s at a time, each with a second of run-up. Calls `first` once at the first sure voice."""
    run = models.session(Path(__file__).parent / "weights" / "silero_vad_16k_sequence.onnx", 1).run
    size, lead = 938, 31
    padded = np.zeros(64 + (lead - (-len(sound) // STEP)) * STEP, np.float32)
    padded[64 : 64 + lead * STEP] = np.resize(sound, lead * STEP)  # out of silence, any sound that sets in passes for a voice
    padded[64 + lead * STEP :][: len(sound)] = sound
    rows, state = np.lib.stride_tricks.sliding_window_view(padded, 64 + STEP)[::STEP], np.zeros((1, 1, 128), np.float32)
    out = []
    for at in range(0, len(rows) - lead, size):
        out.append(run(None, {"input": rows[at : at + size + lead], "h": state, "c": state})[0][lead:])
        if first and any(b - a > 2 for a, b in runs(out[-1] > 0.5)):
            first()
            first = None
    return np.concatenate(out)


def unheard(chance: np.ndarray, starts: np.ndarray, scores: np.ndarray) -> list[tuple[float, float]]:
    """Where the sound names hear somebody speak or shout and the voice detector nobody: it sleeps in loud music and noise."""
    names, second = hearing.names(), RATE / STEP
    likely = scores[:, [names.index(n) for n in VOICES if n in names]].max(1) >= 0.4
    likely &= np.array([(chance[int(at * second) : int((at + 3) * second)] > 0.5).sum() < 4 for at in starts])
    return [(float(starts[a]) + 1, float(starts[b - 1]) + 2) for a, b in runs(likely)]  # the middle of its 3 s


class Talk:
    """The sound with long stretches without a voice cut down to a second, so that words cost by how much is said. And behind it, each to be read by itself,
    the stretches of `more`, half a second longer on both sides."""

    def __init__(self, sound: np.ndarray, chance: np.ndarray, longest: float = LONGEST, more: list[tuple[float, float]] = []):
        keep = np.ones(len(chance), bool)
        for a, b in runs(chance < 0.3):
            if b - a > 3 * RATE / STEP:
                keep[a + 16 * (a > 0) : b - 16 * (b < len(chance))] = False
        self.whole, self.steps, self.chance = sound, np.flatnonzero(keep), chance[keep]
        self.sound = sound if keep.all() else np.concatenate([sound[a * STEP : b * STEP] for a, b in runs(keep)] or [sound[:0]])
        heard = lambda a, b: (self.chance[int(a * RATE / STEP) : int(b * RATE / STEP) + 1] > 0.5).sum() > 2  # 0.1 s, less is no word
        self.parts = [(a, b) for a, b in chunks(self.chance, len(self.sound) / RATE, 8 * longest / LONGEST, longest) if heard(a, b)]
        self.more, self.end = more, len(self.steps) * STEP / RATE
        for a, b in more:
            steps, begin = np.arange(max(int((a - 0.5) * RATE / STEP), 0), min(int((b + 0.5) * RATE / STEP), len(chance))), len(self.steps) * STEP
            self.sound = np.concatenate([self.sound, np.zeros(begin - len(self.sound), sound.dtype), sound[steps[0] * STEP : (steps[-1] + 1) * STEP]])
            self.steps, self.chance = np.append(self.steps, steps), np.append(self.chance, np.zeros(len(steps)))
            self.parts.append((begin / RATE, len(self.sound) / RATE))

    def clip(self, start: float, end: float) -> np.ndarray:
        return self.sound[int(start * RATE) : int(end * RATE)]

    def when(self, at: float) -> float:
        """Second of the whole sound for a second of the shortened one."""
        step = min(int(at * RATE / STEP), len(self.steps) - 1)
        return at + float(self.steps[step] - step) * STEP / RATE

    def spans(self, start: float, end: float) -> list[tuple[float, float]]:
        """The stretches of the whole sound that a stretch of the shortened one is made of."""
        steps = self.steps[int(start * RATE / STEP) : -(-int(end * RATE) // STEP)]
        return [(float(s[0]) * STEP / RATE, float(s[-1] + 1) * STEP / RATE) for s in np.split(steps, np.flatnonzero(np.diff(steps) != 1) + 1)]


def chunks(chance: np.ndarray, length: float, least: float = 8, most: float = LONGEST) -> list[tuple[float, float]]:
    """Up to 5 s more than `most` goes in whole. Longer sound is cut in the widest quiet stretch of the next `least` to `most` s."""
    second = RATE / STEP
    quiet = np.array([(a / second, b / second) for a, b in runs(chance < 0.3)]).reshape(-1, 2)
    cuts = [0.0]
    while length - cuts[-1] > most + 5:
        middle = quiet.mean(1)
        near = quiet[(middle > cuts[-1] + least) & (middle < cuts[-1] + most)]
        cuts.append(float(near[np.argmax(near[:, 1] - near[:, 0])].mean()) if len(near) else cuts[-1] + most)
    return list(zip(cuts, [*cuts[1:], length]))


# ---- which words


def main_recogniser():
    models.announce("voice", why="A voice is heard. ", later="talk")
    return languages.recogniser(WORDS, "cohere-transcribe-2", ["encoder-model.int8.onnx", "decoder-model.int8.onnx", "alignment.json"], keep=True)


def answers(job: Job) -> Kept:
    """What the recogniser has answered to a quick look."""
    return Kept(job.out / ".work" / "heard.jsonl")


class Recalled:
    """The main recogniser, not asked again about sound it has read before. Loaded only for what is new."""

    def __init__(self, kept: Kept, model=None):
        self.kept, self.known, self.model = kept, dict(kept.known), model

    def recognize(self, clip: np.ndarray, sample_rate: int) -> SimpleNamespace:
        key = sha256(np.ascontiguousarray(clip)).hexdigest()
        if key not in self.known:
            self.model = self.model or main_recogniser()
            heard = self.model.recognize(clip, sample_rate=sample_rate)
            told = json.dumps({name: getattr(heard, name) for name in ("text", "tokens", "timestamps", "end_timestamps", "logprobs")}, default=float)
            self.known[key] = json.loads(told)
            self.kept.add(key, told)
        return SimpleNamespace(**self.known[key])


def recognise(sound: np.ndarray, parts: list[tuple[float, float]], chance: np.ndarray, loading: list[Future] = [], unread: list | None = None, lost: list[str] | None = None) -> tuple[list[Word], dict[str, list[tuple[float, float]]]]:
    """Every word with its times, and the stretches in a language nothing here can read. Takes the recogniser out of `loading`, so that nobody else keeps it in memory.

    With `unread`, as for a quick look, what needs another recogniser is only noted there, and no stretch is read a second time.
    What a model that is missing would have told is said in `lost`. The words of the main recogniser stay."""
    words, other, unknown = [], [], {}
    if not parts:
        return words, unknown
    language = before = None
    lost = [] if lost is None else lost
    model = loading.pop().result() if loading else main_recogniser()

    def read(a: float, b: float, least: float = 0) -> None:
        nonlocal language, before
        clip, heard = sound[int(a * RATE) : int(b * RATE)], None
        name, sure = language(clip) if before else (None, 0)
        if not (name == before and sure >= 0.4):  # else it goes on in a language the main recogniser has just failed at
            before, heard = None, model.recognize(clip, sample_rate=RATE)
            if only := languages.plainly(heard):
                words.extend(timed(heard, a, b, only))
                return
            language = language or models.unless_missing(lost, "Which language is spoken was not told", languages.Language) or (lambda _: ("", 0.0))
            name, sure = (name, sure) if name else language(clip)
            if sure < least:
                return
            fluent = bool(heard.logprobs) and np.mean(heard.logprobs) > -0.1
            mixed = name == "hi" and sure >= 0.4  # Hindi and English together read as fluent nonsense in the main recogniser
            if not mixed and (name in languages.KNOWN or name and sure < 0.4 or fluent):
                words.extend(timed(heard, a, b, name if name in languages.KNOWN else "en"))
                return
            before = name
        if name in languages.KNOWN_TO_OTHER:
            other.append((a, b, name))
        else:
            unknown.setdefault(languages.named(name), []).append((a, b))

    for a, b in parts:
        read(a, b)
    for a, b in unworded(words, chance, [part[:2] for part in other] + [part for v in unknown.values() for part in v]) if unread is None else ():
        if b - a >= 1:  # a sentence in another language than those around it is passed over without a word
            read(a, b, 0.7)
    words.sort(key=lambda w: w.start)
    del model, language
    gc.collect()
    if unread is not None:
        unread += other
    elif other:
        read_there = models.unless_missing(lost, "Words in another language were not read", lambda: languages.other_words(sound, chance, other))
        for a, b, name in other if read_there is None else ():
            unknown.setdefault(languages.named(name), []).append((a, b))
        words += [Word(text, start, end, prob, err, name) for text, start, end, prob, err, name in read_there or ()]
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
        if any(c.isalnum() for c in token):  # where a comma goes is another question than which word it was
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
    scripts = {(w.language, name) for w in words for name, script in languages.SCRIPTS.items() if script.search(w.text)}
    if len(words) < 3 and any(name != language != "ja" for language, name in scripts):
        return kept  # out of a thump a recogniser makes a word of any language
    for i, w in enumerate(words):
        silent = voice[i] < 0.3
        alone = silent and not any(0 <= k < len(words) and voice[k] < 0.3 for k in (i - 1, i + 1))
        if i in loop and np.median([voice[k] for k in loop]) < 0.5 or silent and not (alone and w.prob > 0.5):
            continue
        if silent or w.prob < 0.5:
            w.data["doubt"] = True
        if (said := plain(w.text)) in FILLERS and (w.language == "en" or said not in ENGLISH_FILLERS):
            w.data["filler"] = True
        kept.append(w)
    return kept


def to_voice(words: list[Word], chance: np.ndarray) -> None:
    """Lets a word that reaches over a silence begin and end where the voice does, and a number take the voice beside it that no word accounts for:
    the recogniser draws a word across the silence next to it, and knows the time of a number only by its few signs."""
    second = RATE / STEP
    voice = np.array(runs(hearing.bridged(chance > 0.5, 3))).reshape(-1, 2) / second
    for i, w in enumerate(words):
        own = voice[(voice[:, 1] > w.start) & (voice[:, 0] < w.end)]
        if not len(own):  # the detector sleeps in loud music
            continue
        a, b = own[np.argmax(np.minimum(own[:, 1], w.end) - np.maximum(own[:, 0], w.start))]
        if a - w.start > 0.6:  # the detector wakes up to half a second late over music
            w.start = float(a)
        if w.end - b > 0.6:
            w.end = float(b)
        if any(c.isdigit() for c in w.text):
            before, after = words[i - 1].end if i else 0, words[i + 1].start if i + 1 < len(words) else np.inf
            if w.start - max(a, before) > 0.25:
                w.start = float(max(a, before))
            if min(b, after) - w.end > 0.25:
                w.end = float(min(b, after))


def hold(words: list[Word], chance: np.ndarray, sound: np.ndarray) -> None:
    """Lets a drawn-out last word last as long as the voice does. The detector goes on into loud noise, so the sound has to stay like the word's own ending."""
    second = RATE / STEP
    for i, w in enumerate(words):
        limit = min(words[i + 1].start - 0.05 if i + 1 < len(words) else len(chance) / second, w.end + 2)
        first = at = int(w.end * second)
        while at / second < limit and at < len(chance) and chance[at] > 0.5:
            at += 1
        if at / second - w.end <= 0.25:  # the detector itself lingers for up to 0.1 s
            continue
        same = first
        for k in np.flatnonzero(alike(sound, first, at) > 0.8) + first:
            if k > same + 3:
                break
            same = k + 1
        at = at if at - same <= 0.4 * second else same  # the last consonant of a long vowel sounds different
        if at / second - w.end > 0.25:
            w.end = min(at / second - 0.06, limit)


def alike(sound: np.ndarray, first: int, last: int) -> np.ndarray:
    """How much the colour of the sound in each step from `first` to `last` is like that of the 0.13 s before, 1 for the same."""
    bank, _ = hearing.mel_bank(RATE, 2 * STEP, 24, 60, 4000)
    begin = max(first - 4, 0)
    near = np.pad(sound[max(begin * STEP - STEP // 2, 0) : last * STEP + STEP // 2], (max(STEP // 2 - begin * STEP, 0), 2 * STEP))
    frames = np.lib.stride_tricks.sliding_window_view(near, 2 * STEP)[::STEP][: last - begin] * np.hanning(2 * STEP)
    rows = hearing.db(np.square(np.abs(np.fft.rfft(frames, axis=1))) @ bank.T)
    rows -= rows.mean(1, keepdims=True)
    ending = rows[: first - begin].mean(0) if first > begin else rows[0]
    return rows[first - begin :] @ ending / (np.linalg.norm(rows[first - begin :], axis=1) * np.linalg.norm(ending) + 1e-9)


def mark_sung(starts: np.ndarray, scores: np.ndarray, lines: list[list[Word]]) -> None:
    """Marks lines whose middle sounds like music with singing and not like talk."""
    names, sung = hearing.names(), vocal(scores)
    for line in lines:
        i = np.abs(starts + 1.5 - (line[0].start + line[-1].end) / 2).argmin()
        if scores[i, names.index("Speech")] < 0.1 and scores[i, names.index("Music")] > 0.5 and sung[i] > 0.04:
            for w in line:
                w.data["sung"] = True


def vocal(scores: np.ndarray) -> np.ndarray:
    """How much each clip sounds like singing."""
    return scores[:, [hearing.names().index(n) for n in ("Singing", "Female singing", "Male singing", "Child singing", "Rapping", "Choir")]].max(1)


def singing(starts: np.ndarray, scores: np.ndarray, words: list[Word]) -> Iterator[tuple[float, float, float]]:
    """Stretches of 3 s or more that sound like singing of which no word was read: no more than a maybe."""
    sung = vocal(scores)
    seconds = np.arange(0, starts[-1] + 3)
    likely = np.array([sung[(starts <= t) & (t < starts + 3)].mean() for t in seconds])
    for a, b in runs((likely > 0.2) & unread(words, len(seconds))):
        if b - a >= 3:
            yield float(a), float(b), 0.6


def unread(words: list[Word], seconds: int) -> np.ndarray:
    """Which seconds are without a word, and not beside one either."""
    free = np.ones(seconds, bool)
    for w in words:
        free[max(0, floor(w.start) - 1) : ceil(w.end) + 1] = False
    return free


def wordless(starts: np.ndarray, scores: np.ndarray, words: list[Word]) -> int:
    """Seconds of a song, in stretches of 3 or more, in which no word was read though words are sung elsewhere in it."""
    if not any("sung" in w.data for w in words):
        return 0
    middle = starts[scores[:, hearing.names().index("Music")] > 0.5].astype(int) + 1  # of its 3 s
    free = unread(words, int(starts[-1]) + 3)
    return sum(int(b - a) for a, b in runs(np.isin(np.arange(len(free)), [middle - 1, middle, middle + 1]) & free) if b - a >= 3)


def one_sided(sound: np.ndarray, words: list[Word]) -> dict[int, str]:
    """Voices that come out of one side alone, at least 12 dB over the other in nearly every tenth of a second."""
    found, size = {}, hearing.RATE // 10
    for who in {w.speaker for w in words}:
        cells = [sound[int(w.start * hearing.RATE) : int(w.end * hearing.RATE)] for w in words if w.speaker == who]
        cells = [np.square(c[i : i + size]).mean(0) + 1e-12 for c in cells for i in range(0, len(c) - size + 1, size)]
        if len(cells) < 5:
            continue
        right = 10 * np.log10([r / l for l, r in cells])
        low, high = np.percentile(right, [20, 80])
        if low > 12 or high < -12:
            found[who] = "right" if low > 12 else "left"
    return found


def unworded(words: list[Word], chance: np.ndarray, known: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Stretches of 0.3 s or more that sound like a voice but gave no words."""
    second = RATE / STEP
    voice = chance > 0.5
    for a, b in [(w.start - 0.15, w.end + 0.15) for w in words] + known:
        voice[int(max(a, 0) * second) : int(b * second) + 1] = False
    return [(a / second, b / second) for a, b in runs(voice) if b - a >= 0.3 * second]


def sentences(words: list[Word]) -> Iterator[list[Word]]:
    """Ends a line at closing punctuation, at a new speaker, or at a second of silence. Long talk without any stops is cut at its pauses."""
    line: list[Word] = []
    for w in words:
        if line and (ends(line[-1].text) or w.speaker != line[-1].speaker or w.start - line[-1].end >= 1 or w.language != line[-1].language):
            yield from breathed(line)
            line = []
        line.append(w)
    yield from breathed(line)


def breathed(line: list[Word], longest: float = 12) -> Iterator[list[Word]]:
    """A line, or its parts when it runs on and on: cut at a comma, or without any at a pause, long and far from both ends."""
    if not line:
        return
    first, last = line[0].start, line[-1].end
    commas = any(w.text.endswith(COMMAS) for w in line[:-1])
    worth = [(b.start - a.end) * min(a.end - first, last - b.start) * (not commas or a.text.endswith(COMMAS)) for a, b in zip(line, line[1:])]
    if last - first <= longest or max(worth, default=0) < 0.1:
        yield line
        return
    at = int(np.argmax(worth)) + 1
    yield from breathed(line[:at])
    yield from breathed(line[at:])


def ends(text: str) -> bool:
    return text.rstrip("\"'”’)»").endswith((".", "?", "!", "…", "。", "？", "！", "।", "؟", "۔", "։", "።", "။")) and text.lower() not in SHORT_FORMS
