"""The sound side of a quick look: what is said and when, how loud it is, where it is silent, and roughly where music plays.

Who speaks and how, beats and effects are left to the full run. It does not have to ask the recogniser again.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from . import hearing, languages, speech
from .core import Event, Job
from .music import music_spans
from .sound import loudness, silences
from .speech import RATE, Word

TOGETHER = 4  # pieces of talk that are read at the same time


def run(job: Job) -> None:
    length = job.media.duration_ms

    def add(track: str, kind: str, start: float, end: float, conf: float = 1, err: float = 10, **data) -> None:
        job.events.append(Event(track, kind, start, min(end, length), conf, err, "heard", data))

    with ThreadPoolExecutor(3) as aside:
        words = aside.submit(said, job)  # takes longest, so it begins first
        names = aside.submit(job.once, hearing.over_time)
        loud = aside.submit(lambda: loudness(job.audio))
        level = hearing.levels(job.audio)
        words, names = words.result(), names.result()
        add("sound", "loudness", 0, length, err=0, **loud.result())
    for a, b in silences(level):
        add("sound", "silence", a, b)
    if level.max(initial=-120) < -60:
        job.absent[:] = ["sound: the track is there but silent"]
        return
    spans = music_spans(job)[0]
    for a, b in spans:
        add("music", "music", a * 1000, b * 1000, err=3000)
    if not spans:
        job.absent.append("music")
    lines = list(speech.sentences(words))
    speech.mark_sung(*names, lines)
    for line in lines:
        data = {"text": ("" if line[0].language in speech.UNSPACED else " ").join(w.text for w in line), "language": line[0].language}
        add("voice", "speech", line[0].start * 1000, line[-1].end * 1000, float(np.mean([w.prob for w in line])), line[0].err, **data)
    for w in words:
        add("voice", "word", w.start * 1000, w.end * 1000, w.prob, w.err, text=w.text, **w.data)
    for a, b, sure in speech.singing(*names, words):
        add("voice", "singing", a * 1000, b * 1000, sure, 1000)


def said(job: Job) -> list[Word]:
    """Every word with its times. What the recogniser answers is written down for the full run."""
    sound, kept, unread = job.mono16, speech.answers(job), []
    if len(sound) < RATE:
        job.absent.append(f"Voice: {len(sound) / RATE:.1f} s of sound is too short to tell.")
        return []
    try:
        with ThreadPoolExecutor(1 if job.alone else TOGETHER) as pool:
            loading: list[Future] = []
            chance = speech.voice_chance(sound, lambda: loading.append(pool.submit(lambda: speech.Recalled(kept, None if kept.known else speech.main_recogniser()))))
            talk = speech.Talk(sound, chance, speech.PIECE)
            if loading and talk.parts:
                reader = loading[0].result()
                list(pool.map(lambda part: reader.recognize(talk.clip(*part), sample_rate=RATE), talk.parts))  # `recognise` gets these answers at once
                del reader
            found = speech.recognise(talk.sound, talk.parts, talk.chance, loading, unread, job.warnings)
    finally:
        kept.close()
    later: dict[str, list] = {}
    for a, b, code in unread:
        parts = later.setdefault(languages.named(code), [])
        if parts and parts[-1][1] == a:  # it goes on
            a = parts.pop()[0]
        parts.append((a, b))
    words = speech.settle(job, talk, chance, *found, later)
    if not words and not unread:
        job.absent.append("Voice: no words made out, neither spoken nor sung.")
    return words
