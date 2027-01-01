"""The spoken words as captions that are easy to read: whole thoughts, at most two lines, and no word left alone."""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from itertools import accumulate, pairwise
from pathlib import Path
from typing import NamedTuple

from .brief import NO_SPACES, UNSURE, many
from .pack import Pack, write
from .words import tokens

TALL, WIDE = 24, 42  # signs in a line of an upright and of a wide picture
DOUBT = 0.6  # words heard with less than this are told to be looked over
GAP = 700  # ms of silence that end a caption
LONGEST, SHORTEST, LINGER = 7000, 1000, 500  # ms. A caption stays a little after its last word, if the next one leaves it the time
STOP, COMMA = re.compile(r"[.!?…。！？।؟۔][\"'”’)»]*$"), re.compile(r"[,;:–—،؛、，；：][\"'”’)»]*$")
SMALL = re.compile(r"[A-Za-zÀ-ÿ']{1,3}$")  # the, of, and, der, la: they belong to what follows


class Said(NamedTuple):
    start: float
    end: float
    text: str
    last: bool = False  # of its sentence


class Cue(NamedTuple):
    start: float
    end: float
    lines: list[list[Said]]


def spoken(events: list[dict]) -> list[list[Said]]:
    """The sure words, in stretches that one voice says without a stop."""
    words = sorted((e for e in events if e["kind"] == "word"), key=lambda e: e["start"])
    starts = [w["start"] for w in words]
    found: list[list[Said]] = []
    last = None
    for said in sorted((e for e in events if e["kind"] == "speech"), key=lambda e: e["start"]):
        who = said["data"].get("speaker")
        near = words[bisect_left(starts, said["start"]) : bisect_left(starts, said["end"])]
        own = [w for w in near if w["data"].get("speaker") == who and not w["data"].get("doubt")]
        for w in own:
            word = Said(w["start"], w["end"], w["data"]["text"], w is own[-1] and STOP.search(w["data"]["text"]) is not None)
            if last == who and 0 <= word.start - found[-1][-1].end < GAP:
                found[-1].append(word)
            else:
                found.append([word])
            last = who
    return found


def text(words: list[Said]) -> str:
    """Words in a row, with spaces where the script has them."""
    return "".join(w.text + between(w, after) for w, after in pairwise(words)) + words[-1].text


def between(one: Said, other: Said) -> str:
    return "" if NO_SPACES.search(one.text) and NO_SPACES.search(other.text) else " "


def line_of(size: tuple[int, int]) -> int:
    """How many signs a line may have in a picture of this width and height. A recording without one has room."""
    return WIDE if size[0] > size[1] or not size[0] else TALL


def width(text: str) -> int:
    """Signs as wide as a letter. Chinese and Japanese ones count twice, vowel signs not at all."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else unicodedata.category(c) != "Mn" for c in text)


def captions(talk: list[list[Said]], line: int) -> list[Cue]:
    cues = sorted((cue for words in talk for cue in cut(words, line)), key=lambda c: c.start)
    nexts = [c.start for c in cues[1:]] + [float("inf")]
    ends = [min(after, max(c.end + LINGER, c.start + SHORTEST)) for c, after in zip(cues, nexts)]
    return [c._replace(end=after if after - end < 200 else end) for c, end, after in zip(cues, ends, nexts)]  # a shorter hole only flickers


def one_by_one(talk: list[list[Said]]) -> list[Cue]:
    words = sorted(w for words in talk for w in words)
    return [Cue(w.start, min(w.end, after.start), [[w]]) for w, after in zip(words, [*words[1:], Said(float("inf"), 0, "")])]


def cut(words: list[Said], line: int) -> list[Cue]:
    """The way to cut a stretch of talk that costs a reader the least: captions end with a thought, and lines are of one length."""
    count = len(words)
    ends = list(accumulate(width(w.text + between(w, after)) for w, after in zip(words, [*words[1:], words[-1]])))
    wide = lambda a, b: ends[b - 1] - (ends[a - 1] if a else 0) - 1  # without the space after it
    loose = [0.0] + [_break(a, b) for a, b in pairwise(words)] + [0.0]
    best: list[tuple[float, int, int]] = [(0, 0, 0)]  # what it costs up to here, where the last caption starts and where its second line does
    for stop in range(1, count + 1):
        found = []
        for start in range(stop - 1, -1, -1):
            if start < stop - 1 and (wide(start, stop) > 2 * line or words[stop - 1].end - words[start].start > LONGEST):
                break
            cost = best[start][0] + 0.5 + loose[stop] + 0.4 * sum(w.last for w in words[start : stop - 1])
            cost += 2 * (stop - start == 1 and count > 1)
            cost += stop < count and words[stop].start - words[start].start < SHORTEST
            if wide(start, stop) <= line or stop - start == 1:
                found.append((cost, start, start))
                continue
            for turn in range(start + 1, stop):
                one, two = wide(start, turn), wide(turn, stop)
                if max(one, two) <= line:
                    alone = (turn - start == 1) + (stop - turn == 1)
                    found.append((cost + 0.3 + loose[turn] / 2 + abs(one - two) / line + 1.5 * alone, start, turn))
        best.append(min(found))
    cues, stop = [], count
    while stop:
        _, start, turn = best[stop]
        cues.append(Cue(words[start].start, words[stop - 1].end, [part for part in (words[start:turn], words[turn:stop]) if part]))
        stop = start
    return cues[::-1]


def _break(before: Said, after: Said) -> float:
    """What it costs a reader when a caption ends between two words."""
    if before.last:
        return 0
    if COMMA.search(before.text) or after.start - before.end > 300:
        return 0.5
    return 4 if SMALL.match(before.text) else 1.5


# ---- the three kinds of files


def srt(cues: list[Cue]) -> str:
    return "\n".join(f"{n}\n{clock(c.start)} --> {clock(c.end)}\n{_lines(c)}\n" for n, c in enumerate(cues, 1))


def vtt(cues: list[Cue]) -> str:
    safe = lambda text: text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return "WEBVTT\n\n" + "\n".join(f"{clock(c.start, '.')} --> {clock(c.end, '.')}\n{safe(_lines(c))}\n" for c in cues)


def _lines(cue: Cue) -> str:
    return "\n".join(map(text, cue.lines))


def clock(ms: float, point: str = ",") -> str:
    seconds, ms = divmod(round(ms), 1000)
    return f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}{point}{ms:03}"


def drawn(size: tuple[int, int]) -> tuple[int, int]:
    """Height of the letters in a picture, and how far over its foot the captions stand."""
    wide, high = size
    letters = round(0.9 * wide / line_of(size) / 0.56)  # a bold letter is a little more than half as wide as it is high
    return letters, round(high * (0.22 if high > wide else 0.06))  # apps lay their buttons over the foot of an upright picture


def covered(events: list[dict], cues: list[Cue], size: tuple[int, int]) -> list[dict]:
    """Texts of the picture that captions would lie on."""
    letters, low = drawn(size)
    foot = size[1] - low
    texts = [e for e in events if e["kind"] == "text" and e.get("conf", 1) >= UNSURE and e["data"].get("box") and e["data"].get("role") != "scene"]
    return [e for e in texts if e["data"]["box"][1] < foot and e["data"]["box"][1] + e["data"]["box"][3] > foot - 2.4 * letters and any(c.start < e["end"] and c.end > e["start"] for c in cues)]


def ass(cues: list[Cue], size: tuple[int, int]) -> str:
    """Captions as part of the picture, with the word that is being said in yellow."""
    wide, high = size
    letters, low = drawn(size)
    style = f"Words,Arial,{letters},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{letters / 14:.1f},{letters / 28:.1f},2,{wide // 20},{wide // 20},{low},1"
    rows = []
    for cue in cues:
        words = [w for part in cue.lines for w in part]
        for now, after in zip(words, [*words[1:], Said(cue.end, 0, "")]):
            lit = r"\N".join(text([w._replace(text=_lit(w.text, w is now)) for w in part]) for part in cue.lines)
            rows.append(f"Dialogue: 0,{_short(now.start)},{_short(after.start)},Words,,0,0,0,,{lit}")
    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {wide}", f"PlayResY: {high}", "WrapStyle: 2", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: {style}", "",
        "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text", *rows, "",
    ])  # fmt: skip


def _lit(word: str, now: bool) -> str:
    word = word.replace("\\", "/").replace("{", "(").replace("}", ")")  # these would be read as commands
    return f"{{\\c&H00D7FF&}}{word}{{\\c}}" if now else word


def _short(ms: float) -> str:
    """Hundredths of a second, which is all this format has."""
    hundredths = round(ms / 10)
    return f"{hundredths // 360000}:{hundredths // 6000 % 60:02}:{hundredths // 100 % 60:02}.{hundredths % 100:02}"


def mended(talk: list[list[Said]], fixes: list[str]) -> list[list[Said]]:
    """The talk with words written otherwise: each fix is `as heard=as it should be`."""
    for fix in fixes:
        heard, found, right = fix.partition("=")
        want, new, count = tokens(heard), right.split(), 0
        if not (found and want and new):
            raise SystemExit(f'--fix takes what was heard, a sign and what it should be: --fix "Joan Doe=Joanne Dow", not {fix!r}.')
        for words in talk:
            at = 0
            while at < len(words):
                stop, said = at, []
                while stop < len(words) and len(said) < len(want):
                    said += tokens(words[stop].text)
                    stop += 1
                if said == want:
                    start, each = words[at].start, (words[stop - 1].end - words[at].start) / len(new)
                    sign = re.search(r"[^\w'’]*$", words[stop - 1].text)[0] if new[-1][-1].isalnum() else ""
                    words[at:stop] = [Said(start + i * each, start + (i + 1) * each, w) for i, w in enumerate(new)]
                    at += len(new) - 1
                    words[at] = words[at]._replace(text=new[-1] + sign, last=bool(STOP.search(new[-1] + sign)))
                    count += 1
                at += 1
        if not count:
            raise SystemExit(f"--fix {fix!r}: nobody says “{heard}”, as measured. Write it as it stands in the captions.")
    return talk


def save(pack: Pack, kind: str, fixes: list[str] = [], film: Path | None = None) -> str:
    source, name = pack.timeline["source"], Path(pack.timeline["source"]["file"]).stem
    events, size = pack.timeline["events"], (source["width"], source["height"])
    if kind == "ass" and not size[0]:
        raise SystemExit(f"{source['file']} has no picture to burn captions into. Take --as srt.")
    cues = captions(mended(spoken(events), fixes), line_of(size))
    if not cues:
        raise SystemExit(f"Nobody talks in {source['file']}, as measured: there is nothing to write down.")
    path = pack.folder / "export" / f"{name}.{kind}"
    write(path, {"srt": srt, "vtt": vtt}[kind](cues) if kind != "ass" else ass(cues, size))
    told = [f"{many(len(cues), 'caption')} in {path}, at most two lines of {line_of(size)} signs."]
    unsure = [f"{clock(e['start'])[3:-4]} {e['data']['text']}" for e in events if e["kind"] == "word" and e.get("conf", 1) < DOUBT and not e["data"].get("doubt")]
    if unsure:
        told.append(f"Look over these words, they may be misheard: {', '.join(unsure[:30])}. --fix \"as heard=as it should be\" mends them everywhere.")
    if sum(e["kind"] == "text" and e["data"].get("role") == "caption" for e in events) > 2:
        told.append("The picture shows captions already, so these would be there twice if they are burnt in.")
    elif kind == "ass" and (under := covered(events, cues, size)):
        at = list(dict.fromkeys(clock(e["start"])[3:-4] for e in under))
        told.append(f"They lie over text of the picture at {', '.join(at[:8])}{' and later' if len(at) > 8 else ''}: look there, and tell the user.")
    if film:
        burn(pack, path, film)
        told.append(f"{film} has them in the picture. {source['file']} is as it was.")
    elif kind == "ass":
        told.append("To burn them into the picture: the same again with --save NEW.mp4.")
    return "\n".join(told)


def burn(pack: Pack, captions: Path, path: Path) -> None:
    from .export import Edit  # which uses this module too
    from .film import FILMS, HERTZ, film, new

    media, edit = pack.media, Edit(pack)
    count, step = edit.whole // edit.fill, round(5 * edit.own)
    parts = [(a, min(a + step, count)) for a in range(0, count, step)]
    sound = media.audio(HERTZ, 2)
    place = lambda frame: round(frame * HERTZ / edit.own)
    with new(path, FILMS) as part:
        film(media, edit.own, parts, (sound[place(a) : place(b)] for a, b in parts), part, captions)
