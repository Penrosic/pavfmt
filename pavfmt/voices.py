"""Whose voice: turns from a speaker-activity model, identity from voice fingerprints."""

from __future__ import annotations

import gc
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np

from . import models
from .hearing import runs

RATE = 16000
LONE, MAYBE = 1.5, -2  # s of talk that prove a voice of its own, and the odds down to which a shorter one may be another
LONG = 4  # s of one piece that are enough for its fingerprint
TURNS = ("onnx-community/Nemotron-3-Diarization-ONNX", "353b6f8ad2cac3580e982d7fbdf0a010786b0406")
PRINT = ("onnx-community/wespeaker-voxceleb-resnet34-LM", "6a61a1833ff2583aabeba044f5c8221f00b67ceb")

REPLIES = {"yeah", "yep", "yes", "no", "right", "ok", "okay", "sure", "exactly", "wow", "true", "really", "ja", "sí", "oui"}


def power(sound: np.ndarray, window: np.ndarray, size: int, hop: int) -> np.ndarray:
    """Power spectrum of every window, first window at sample 0."""
    frames = np.lib.stride_tricks.sliding_window_view(sound, len(window))[::hop]
    return np.concatenate([np.square(np.abs(np.fft.rfft(frames[i : i + 2048] * window, size))).astype(np.float32) for i in range(0, len(frames), 2048)])


@cache
def slaney(bands: int, size: int) -> np.ndarray:
    """Mel bands, linear up to 1 kHz and logarithmic above, each of unit area."""
    top = 15 + np.log(8) * 27 / np.log(6.4)
    grid = np.linspace(0, top, bands + 2)
    edges = np.where(grid < 15, grid * 200 / 3, 1000 * np.exp((grid - 15) * np.log(6.4) / 27))
    f, gap = np.linspace(0, RATE / 2, size // 2 + 1), np.diff(edges)
    rise, fall = (f - edges[:-2, None]) / gap[:-1, None], (edges[2:, None] - f) / gap[1:, None]
    return (np.maximum(0, np.minimum(rise, fall)) * (2 / (edges[2:] - edges[:-2]))[:, None]).astype(np.float32)


class Turns:
    """Who of up to eight local speakers is active, every 10 ms, for a clip of up to about a minute."""

    def __init__(self):
        get = lambda f: models.fetch(TURNS[0], f, TURNS[1])
        get("onnx/model_quantized.onnx_data")
        self.run = models.session(get("onnx/model_quantized.onnx"), 2).run

    def __call__(self, clip: np.ndarray) -> np.ndarray:
        sharp = np.append(clip[:1], clip[1:] - 0.97 * clip[:-1])
        level = np.log(power(np.pad(sharp, 256), np.pad(np.hanning(400), 56), 512, 160) @ slaney(128, 512).T + 2**-24)
        count = -(-len(level) // 8)
        level = np.pad(level, ((0, count * 8 - len(level)), (0, 0)), constant_values=np.log(2**-24)).astype(np.float32)
        given = {"input_features": level[None], "cached_embeds": np.zeros((1, 0, 512), np.float32), "attention_mask": np.ones((1, count), np.int64)}
        return 1 / (1 + np.exp(-self.run(["logits"], given)[0][0]))


class Fingerprint:
    def __init__(self):
        self.run = models.session(models.fetch(PRINT[0], "onnx/model.onnx", PRINT[1]), 2).run
        mel = lambda f: 1127 * np.log1p(np.asarray(f) / 700)
        edges, at = np.linspace(mel(20), mel(8000), 82), mel(np.arange(257) * RATE / 512)
        self.bank = np.maximum(0, np.minimum(at - edges[:-2, None], edges[2:, None] - at) / (edges[1] - edges[0])).astype(np.float32)

    def __call__(self, clip: np.ndarray) -> np.ndarray:
        frames = np.lib.stride_tricks.sliding_window_view(clip * 32768, 400)[::160]
        frames = frames - frames.mean(1, keepdims=True)
        frames = np.concatenate([frames[:, :1] * 0.03, frames[:, 1:] - 0.97 * frames[:, :-1]], 1) * np.hamming(400)
        level = np.log(np.maximum(np.square(np.abs(np.fft.rfft(frames, 512))) @ self.bank.T, 1.2e-7))
        given = {"input_features": (level - level.mean(0))[None].astype(np.float32)}
        found = self.run(None, given)[0][0]
        return found / np.linalg.norm(found)


def assign(sound: np.ndarray, words: list) -> tuple[list[tuple[float, float, int | None]], dict[int, int]]:
    """Sets `speaker` on every word. Returns when somebody else speaks at the same time, and who, if this voice has words of its own.
    Then the voices of so few words that they may be another one, and which."""
    print_of, over = Fingerprint(), []

    @cache
    def heard(first: int, last: int) -> np.ndarray:
        length = max(words[last].end - words[first].start, 0.2)
        begin = min(words[first].start, max(len(sound) / RATE - length, 0))
        return print_of(sound[int(begin * RATE) : int((begin + min(length, LONG)) * RATE)])

    def compare(stretch: np.ndarray, local: np.ndarray, sure: np.ndarray, trust: float) -> tuple[list[list[int]], np.ndarray, np.ndarray]:
        pieces = one_voice(words, stretch, local, sure)
        length = np.maximum([words[p[-1]].end - words[p[0]].start for p in pieces], 0.2)
        with ThreadPoolExecutor(3) as pool:
            prints = np.stack(list(pool.map(lambda p: heard(p[0], p[-1]), pieces)))
        busiest = np.array([np.bincount(local[p], sure[p]).argmax() for p in pieces])
        return pieces, length, same_voice(prints @ prints.T, length, stretch[[p[0] for p in pieces]], busiest, trust * np.array([sure[p].mean() for p in pieces]))

    same = np.zeros(len(words), int)
    pieces, length, likeness = compare(same, same, np.ones(len(words)), 0)
    if len(pieces) == 1 or others(likeness).min() < 3:  # otherwise every piece is clearly the same person as the rest
        stretch, local, sure, over = local_speakers(sound, words)
        pieces, length, likeness = compare(stretch, local, sure, 1)
        seat = list(zip(stretch.tolist(), local.tolist()))
    names = group(likeness)
    for piece, who in zip(pieces, names):
        for i in piece:
            words[i].speaker = int(who)
    take_back(words)
    del print_of
    gc.collect()
    found = []
    for start, end, *seats in over:
        first, second = ({w.speaker for w, s in zip(words, seat) if s == mine} for mine in seats)
        if not first & second:
            found.append((start, end, min(second, default=None)))
    return found, doubtful(names, likeness, length)


def doubtful(names: np.ndarray, odds: np.ndarray, length: np.ndarray) -> dict[int, int]:
    """Voices of little talk that do not clearly differ from another one: a shout or a short answer proves nobody new."""
    found: dict[int, int] = {}
    time = {who: length[names == who].sum() for who in names.tolist()}
    for who in sorted(time, key=time.get):
        rest = {other: odds[np.ix_(names == who, names == other)].mean() for other in time if other != who and other not in found}
        if time[who] < LONE and rest and max(rest.values()) > MAYBE:
            found[who] = max(rest, key=rest.get)
    return found


def others(likeness: np.ndarray) -> np.ndarray:
    """How much each piece is like all the others, on average."""
    return (likeness.sum(0) - likeness.diagonal()) / (len(likeness) - 1)


def take_back(words: list) -> None:
    """A short word in the middle of somebody's sentence is his own, however it was heard, unless it is one that listeners throw in."""
    from .speech import FILLERS, ends, plain

    for before, w, after in zip(words, words[1:], words[2:]):
        lone = before.speaker == after.speaker != w.speaker and w.end - w.start < 0.5 and after.start - before.end < 2
        if lone and not ends(before.text) and not ends(w.text) and plain(w.text) not in FILLERS | REPLIES:
            w.speaker = before.speaker


def one_voice(words: list, stretch: np.ndarray, local: np.ndarray, sure: np.ndarray) -> list[list[int]]:
    """Cuts the words into runs that one person surely says. Where the speaker model is lost, as in a fast montage, every small gap may hide a new voice."""
    from .speech import ends

    pieces = [[0]]
    for i, (a, b) in enumerate(zip(words, words[1:]), 1):
        gap = b.start - a.end
        lost = max(sure[i - 1], sure[i]) < 0.5
        turn = (gap >= 0.03 and a.end - words[pieces[-1][0]].start >= 0.3) if lost else (stretch[i], local[i]) != (stretch[i - 1], local[i - 1])
        if ends(a.text) or gap >= 0.5 or turn:
            pieces.append([])
        pieces[-1].append(i)
    return pieces


def local_speakers(sound: np.ndarray, words: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple]]:
    """For each word: the 40 s stretch it was judged in, the busiest speaker there, and how sure that is.
    Then the times when two speak at once, with the (stretch, speaker) of the stronger and of the weaker voice."""
    turns, found, over = Turns(), [], []
    at = stretch = 0
    while at < len(words):
        begin = max(words[at].start - 0.3, 0)
        last = at
        while last + 1 < len(words) and words[last + 1].end - begin < 40:
            last += 1
        active = turns(sound[int(begin * RATE) : int((words[last].end + 0.3) * RATE)])
        for w in words[at : last + 1]:
            a = min(int((w.start - begin) * 100), len(active) - 1)
            mean = active[a : max(a + 1, int((w.end - begin) * 100))].mean(0)
            found.append((stretch, int(mean.argmax()), float(mean.max())))
        over += [(begin + a / 100, begin + b / 100, (stretch, strong), (stretch, weak)) for a, b, strong, weak in together(active)]
        at, stretch = last + 1, stretch + 1
    del turns
    gc.collect()
    a, b, c = zip(*found)
    stretch, local, sure = np.array(a), np.array(b), np.array(c)
    turn_at_stops(words, stretch, local, sure)
    return stretch, local, sure, over


def turn_at_stops(words: list, stretch: np.ndarray, local: np.ndarray, sure: np.ndarray) -> None:
    """Moves a change of speaker to the end of the sentence where one lies a word or two away: the model notices a new voice up to a third of a second late."""
    from .speech import ends

    stops = [i for i in range(1, len(words)) if ends(words[i - 1].text)]
    for i in (i for i in range(1, len(words)) if stretch[i] == stretch[i - 1] and local[i] != local[i - 1]):
        for stop in stops:
            a, b = min(stop, i), max(stop, i)
            if 0 < b - a <= 2 and words[b - 1].end - words[a].start < 0.4 and len(set(local[a:b])) == 1:
                near = i if stop < i else i - 1
                local[a:b], sure[a:b] = local[near], sure[near]
                break


def together(active: np.ndarray) -> list[tuple[int, int, int, int]]:
    """First and last step of every 0.1 s or more with two speakers, the stronger and the weaker. One voice that could be either adds up to one."""
    both = np.sort(active, 1)[:, -2:].sum(1) > 1.35
    return [(a, b, *active[a:b].mean(0).argsort()[:-3:-1].tolist()) for a, b in runs(both) if b - a >= 10]


def same_voice(alike: np.ndarray, length: np.ndarray, stretch: np.ndarray, local: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """Log odds that two pieces are one person: likeness of the fingerprints for pieces that short, and the speaker model's own view."""
    short = np.minimum.outer(length, length)
    expect, spread = 0.85 * short / (short + 1.1), np.interp(short, [2, 3], [0.17, 0.07])
    odds = np.square((alike - 0.08) / 0.13) / 2 - np.square(np.minimum(alike - expect, 0) / spread) / 2 + np.log(0.13 / spread)
    odds = np.where(alike < 0.08, np.minimum(odds, 0), odds)
    view = np.multiply.outer(sure, sure) * np.where(np.equal.outer(local, local), 1.5, -2.5)
    return odds + np.where(np.equal.outer(stretch, stretch), view, 0) - 0.5


def group(odds: np.ndarray) -> np.ndarray:
    """One number per voice, joining the likeliest pair, by the average over its pieces, while one person is likelier than two."""
    link, size, names = np.clip((odds + odds.T) / 2, -50, 50), np.ones(len(odds)), np.arange(len(odds))
    np.fill_diagonal(link, -np.inf)
    while link.max() > 0:
        a, b = np.unravel_index(link.argmax(), link.shape)
        link[a] = link[:, a] = (link[a] * size[a] + link[b] * size[b]) / (size[a] + size[b])
        link[b] = link[:, b] = link[a, a] = -np.inf
        size[a] += size[b]
        names[names == b] = a
    return names
