"""The spoken words as captions that are easy to read: whole thoughts, at most two lines, and no word left alone."""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from collections import Counter
from itertools import accumulate, pairwise
from pathlib import Path
from typing import NamedTuple

from .brief import NO_SPACES, UNSURE, many
from .pack import Pack, typed, wordless
from .slips import slips
from .times import told as on_clock, within
from .words import tokens

KINDS = "srt", "vtt", "ass", "txt"
LOOKS = {"lit": "the word that is said in yellow", "words": "a few large words at a time, the one that is said in yellow", "plain": "in white", "box": "white on a dark box"}
PLACES = {"bottom": 2, "middle": 5, "top": 8}  # with their numbers in an .ass file
TALL, WIDE = 24, 42  # signs in a line of an upright and of a wide picture
DOUBT = 0.6  # words heard with less than this are told to be looked over
GAP = 700  # ms of silence that end a caption
LONGEST, SHORTEST, LINGER = 7000, 1000, 500  # ms. A caption stays a little after its last word, if the next one leaves it the time
FEW = 14  # signs that stand in the picture at once where there are few
PARAGRAPH = 45_000  # ms of a transcript under one time
SPEED = 17  # signs a second that everybody can read
STOP, COMMA = re.compile(r"[.!?…。！？।؟۔][\"'”’)»]*$"), re.compile(r"[,;:–—،؛、，；：][\"'”’)»]*$")
HESITATES = {"um", "umm", "uh", "uhm", "erm", "er", "euh", "äh", "ähm", "eeh", "ehm"}  # other fillers, such as "hmm" and "ah", may say something
ENTRY = re.compile(r"(?:(\d+):)?(\d+):(\d\d)[.,](\d+)\s*-->\s*(?:(\d+):)?(\d+):(\d\d)[.,](\d+)")
TAG = re.compile(r"<[^>]*>|\{[^}]*\}")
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


def spoken(events: list[dict], named: bool = False) -> list[list[Said]]:
    """What is said, in stretches that one voice says without a stop. "Um" and "uh" are left out, as in published subtitles. `named`: a name stands where somebody else begins."""
    names = called(events)
    words = sorted((e for e in events if e["kind"] == "word"), key=lambda e: e["start"])
    starts = [w["start"] for w in words]
    found: list[list[Said]] = []
    last = None
    for said in sorted((e for e in events if e["kind"] == "speech"), key=lambda e: e["start"]):
        who = said["data"].get("speaker")
        near = words[bisect_left(starts, said["start"]) : bisect_left(starts, said["end"])]
        own = fluent([w for w in near if w["data"].get("speaker") == who])
        if named and own and who and (who != last or not found):
            own[0] = own[0]._replace(text=f"{names.get(who, who)}: {own[0].text}")
        for word in own:
            gap = word.start - found[-1][-1].end if found else GAP
            slipped = gap < 300 and word.text[0].islower() and not STOP.search(found[-1][-1].text) and 1 in (len(own), len(found[-1]))  # one word of a sentence that was given to another voice
            if 0 <= gap < GAP and (last == who or slipped):
                found[-1].append(word)
            else:
                found.append([word])
            last = who
    return found


def stretch(events: list[dict], start: float, end: float) -> list[dict]:
    """What is said from here to there, on a clock that begins at `start`, for somebody who cut this part out. A word at the edge is in if most of it is."""
    found = [e for e in events if e["kind"] not in ("word", "speech") or e["start"] < end and e["end"] > start]
    found = [e for e in found if e["kind"] != "word" or start <= (e["start"] + e["end"]) / 2 < end]
    return [e | {"start": max(e["start"] - start, 0.0), "end": min(e["end"], end) - start} if e["kind"] in ("word", "speech") else e for e in found]


def called(events: list[dict]) -> dict[str, str]:
    """The names of the voices, as far as they are known."""
    return {e["data"]["speaker"]: e["data"]["name"] for e in events if e["kind"] == "name" and e["data"].get("speaker")}


def fluent(words: list[dict]) -> list[Said]:
    """The words of a sentence without its fillers, whose capital or stop goes to the word beside them."""
    left: list[Said] = []
    capital = False
    for w in words:
        text = w["data"]["text"]
        if hesitates(w):
            capital |= text[0].isupper() and not (left and not STOP.search(left[-1].text))
            if left and (stop := STOP.search(text)):
                left[-1] = left[-1]._replace(text=left[-1].text.rstrip(",;:") + stop[0])
            continue
        left.append(Said(w["start"], w["end"], text[0].upper() + text[1:] if capital else text))
        capital = False
    return left[:-1] + [left[-1]._replace(last=bool(STOP.search(left[-1].text)))] if left else []


def hesitates(word: dict) -> bool:
    return bool(word["data"].get("filler")) and " ".join(tokens(word["data"]["text"])) in HESITATES


def text(words: list[Said]) -> str:
    """Words in a row, with spaces where the script has them."""
    return "".join(w.text + between(w, after) for w, after in pairwise(words)) + words[-1].text


def in_a_row(words: list[str]) -> str:
    """The same of bare words."""
    return text([Said(0, 0, w) for w in words]) if words else ""


def between(one: Said, other: Said) -> str:
    return "" if NO_SPACES.search(one.text) and NO_SPACES.search(other.text) else " "


def line_of(size: tuple[int, int]) -> int:
    """How many signs a line may have in a picture of this width and height. A recording without one has room."""
    return WIDE if size[0] > size[1] or not size[0] else TALL


def width(text: str) -> int:
    """Signs as wide as a letter. Chinese and Japanese ones count twice, vowel signs not at all."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else unicodedata.category(c) != "Mn" for c in text)


def captions(talk: list[list[Said]], line: int, length: float = float("inf")) -> list[Cue]:
    """The captions of a video of this length in ms."""
    cues: list[Cue] = []
    for cue in sorted((cue for words in talk for cue in cut(words, line)), key=lambda c: c.start):
        if cues and cue.start < cues[-1].end - 100 and (both := together(cues[-1], cue, line)):
            cues[-1] = both
        else:
            cues.append(cue)
    timed = []
    for c, after in zip(cues, [*(c.start for c in cues[1:]), float("inf")]):
        end = max(c.end + LINGER, c.start + SHORTEST, c.start + sum(width(text(part)) for part in c.lines) * 1000 / SPEED)
        end = max(after if after - end < 200 else end, c.end)  # a shorter hole only flickers, and who is cut in on is read to the end
        timed.append(c._replace(end=max(c.start, min(end, length))))
    return timed


def together(one: Cue, other: Cue, line: int) -> Cue | None:
    """Two who talk at the same time in one caption, a line and a dash for each, if there is room."""
    lines = [[part[0]._replace(text=f"- {part[0].text}"), *part[1:]] for cue in (one, other) for part in cue.lines]
    return Cue(one.start, max(one.end, other.end), lines) if len(lines) == 2 and max(width(text(part)) for part in lines) <= line else None


def one_by_one(talk: list[list[Said]]) -> list[Cue]:
    words = sorted(w for words in talk for w in words)
    return [Cue(w.start, min(w.end, after.start), [[w]]) for w, after in zip(words, [*words[1:], Said(float("inf"), 0, "")])]


def few(talk: list[list[Said]], length: float = float("inf")) -> list[Cue]:
    """One to three words at a time, as short upright videos have them: none too quick to read, and none over a stop."""
    cues: list[Cue] = []
    for words in talk:
        part: list[Said] = []
        for w, after in zip(words, [*words[1:], None]):
            part.append(w)
            if not after or after.start - w.end > 300 or width(text([*part, after])) > FEW or STOP.search(w.text) or COMMA.search(w.text) or len(part) == 3 or len(part) > 1 and after.end - part[0].start > 800 and not SMALL.match(w.text):
                cues.append(Cue(part[0].start, w.end, [part]))
                part = []
    cues.sort(key=lambda c: c.start)
    return [c._replace(end=min(max(c.end, min(after, c.end + LINGER)), length)) for c, after in zip(cues, [*(c.start for c in cues[1:]), float("inf")])]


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
    return 4 if SMALL.match(before.text) or before.text[0].isupper() and after.text[0].isupper() else 1.5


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


def transcript(events: list[dict]) -> str:
    """All that is said, to be read: a time and a name where somebody else begins, after a silence, and every minute or so."""
    words = sorted((e for e in events if e["kind"] == "word"), key=lambda e: e["start"])
    starts = [w["start"] for w in words]
    names = called(events)
    lines = sorted((e for e in events if e["kind"] == "speech"), key=lambda e: e["start"])
    several = len({e["data"].get("speaker") for e in lines}) > 1
    rows: list[str] = []
    who, begun, until = None, 0.0, 0.0
    for e in lines:
        voice = e["data"].get("speaker")
        own = fluent([w for w in words[bisect_left(starts, e["start"]) : bisect_left(starts, e["end"])] if w["data"].get("speaker") == voice])
        if not own:
            continue
        if not rows or voice != who or e["start"] - until > 2000 or e["start"] - begun > PARAGRAPH:
            rows.append(f"{on_clock(own[0].start // 1000 * 1000)} {f'{names.get(voice, voice)}: ' if several or voice in names else ''}{text(own)}")
            who, begun = voice, e["start"]
        else:
            rows[-1] += between(Said(0, 0, rows[-1]), own[0]) + text(own)
        until = e["end"]
    return "\n\n".join(rows) + "\n" if rows else ""


def drawn(size: tuple[int, int], look: str = "lit", place: str = "bottom") -> tuple[int, int, float]:
    """Height of the letters in a picture, how far the captions stand from its edge, and where their foot is."""
    wide, high = size
    letters = round(0.9 * wide / line_of(size) / 0.56 * (1.5 if look == "words" else 1))  # a bold letter is a little more than half as wide as it is high
    edge = round(high * (0.06 if wide >= high else 0.12 if place == "top" else 0.22))  # apps lay their buttons over the foot of an upright picture, and a line over its head
    return letters, edge, {"bottom": high - edge, "middle": high / 2 + 1.2 * letters, "top": edge + 2.4 * letters}[place]


def covered(events: list[dict], cues: list[Cue], size: tuple[int, int], look: str = "lit", place: str = "bottom") -> list[dict]:
    """Texts of the picture that captions would lie on."""
    letters, _, foot = drawn(size, look, place)
    texts = [e for e in events if e["kind"] == "text" and e.get("conf", 1) >= UNSURE and e["data"].get("box") and e["data"].get("role") != "scene"]
    return [e for e in texts if e["data"]["box"][1] < foot and e["data"]["box"][1] + e["data"]["box"][3] > foot - 2.4 * letters and any(c.start < e["end"] and c.end > e["start"] for c in cues)]


def ass(cues: list[Cue], size: tuple[int, int], look: str = "lit", place: str = "bottom") -> str:
    """Captions as part of the picture."""
    wide, high = size
    letters, edge, _ = drawn(size, look, place)
    most = FEW if look == "words" else line_of(size)
    border = f"4,0,{letters / 5:.1f}" if look == "box" else f"1,{letters / 14:.1f},{letters / 28:.1f}"
    style = f"Words,Arial,{letters},&H00FFFFFF,&H00FFFFFF,&H00000000,&H{'40' if look == 'box' else '80'}000000,-1,0,0,0,100,100,0,0,{border},{PLACES[place]},{wide // 20},{wide // 20},{edge},-1"  # -1: each line in the direction of its script
    rows = []
    for cue in cues:
        words = sorted(w for part in cue.lines for w in part)
        wide_as = max(sum(1.3 if c.isupper() else width(c) for c in text(part)) for part in cue.lines)
        small = f"{{\\fs{letters * most / wide_as:.0f}}}" if wide_as > most else ""  # else it runs out of the picture
        if look in ("plain", "box"):
            words = [Said(cue.start, cue.end, "")]  # one row for all of it, and none of them lit
        for now, after in zip(words, [*words[1:], Said(cue.end, 0, "")]):
            lit = r"\N".join(text([w._replace(text=_lit(w.text, w is now)) for w in part]) for part in cue.lines)
            rows.append(f"Dialogue: 0,{_short(now.start)},{_short(after.start)},Words,,0,0,0,,{small}{lit}")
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


def mend(pack: Pack, fixes: list[str]) -> str:
    """Writes words of a pack otherwise, for good: each fix is `as heard=as it should be`. What came of it."""
    from .script import words

    for fix in fixes:
        heard, _, right = fix.partition("=")
        if not (tokens(heard) and right.strip()):
            raise SystemExit(f'--fix takes what was heard, a sign and what it should be: --fix "Joan Doe=Joanne Dow", not {fix!r}.')
    return words(pack, [" -> ".join(part.strip() for part in fix.split("=", 1)) for fix in fixes], sure=True) if fixes else ""


def entries(file: str, line: int) -> list[Cue]:
    """The captions of an .srt or .vtt file, such as a translation. One with too long lines is cut anew, its words spread over its time."""
    cues, file = [], "\n".join(file.splitlines())
    marks = [*ENTRY.finditer(file), None]
    for found, after in pairwise(marks):
        body, *more = re.split(r"\n\s*\n", file[found.end() : after.start() if after else None], maxsplit=1)
        if after and not more:  # no empty line, so the number of the next one is still there
            body = re.sub(r"\n\s*\d*\s*$", "", body)
        start, end = (sum(int(n or 0) * unit for n, unit in zip(part[:3], (3_600_000, 60_000, 1000))) + int(part[3].ljust(3, "0")[:3]) for part in (found.groups()[:4], found.groups()[4:]))
        rows = [" ".join(TAG.sub("", row).split()) for row in body.split("\n")[1:]]
        rows = [row for row in rows if row]
        if not rows or end <= start:
            continue
        if len(rows) <= 2 and max(map(width, rows)) <= line:
            cues.append(Cue(start, end, [[Said(start, end, row)] for row in rows]))
            continue
        words = re.findall(rf"{NO_SPACES.pattern}[^\w\s]*|(?:(?!{NO_SPACES.pattern})\S)+", " ".join(rows))
        ends = [0, *accumulate(width(w) for w in words)]
        at = [start + (end - start) * n / ends[-1] for n in ends]
        said = [Said(a, b, w, bool(STOP.search(w))) for w, a, b in zip(words, at, at[1:])]
        wide = [(width(text(said[:k])), width(text(said[k:])), k) for k in range(1, len(said))]
        if fits := [(_break(said[k - 1], said[k]) / 2 + abs(a - b) / line, k) for a, b, k in wide if max(a, b) <= line]:  # it stays one caption
            cues.append(Cue(start, end, [said[: min(fits)[1]], said[min(fits)[1] :]]))
        else:
            cues += cut(said, line)
    return sorted(cues, key=lambda c: c.start)


def save(pack: Pack, kind: str | None, fixes: list[str] = [], out: Path | None = None, look: str | None = None, place: str = "bottom", named: bool = False, part: tuple[float, float] | None = None, own: Path | None = None, track: bool = False) -> str:
    """Writes the captions as a file, and into a new video if `out` is the name of one: drawn, or as a `track`. `kind` is that of the file, if it was named. `part`: only those of this stretch, from 0 on. `own`: a file with captions, in place of what was heard.

    What does not go together is refused before anything is written."""
    source, name = pack.timeline["source"], Path(pack.timeline["source"]["file"]).stem
    size, ending = (source["width"], source["height"]), out.suffix.lower()[1:] if out else ""
    film = out if ending not in KINDS else None
    if track and not film:
        raise SystemExit("--track puts captions into a copy of the video: add --save NEW.mp4.")
    if film and part:
        here, half = typed(next(iter(pack.places), Path(source["file"]))), "-".join(f"{at / 1000:g}" for at in part)
        raise SystemExit(f"--part writes a file of captions, not a video. Cut the part out first: pavfmt trim {here} {half} --save PART.mp4, then pavfmt captions {here} --part {half} --save PART.srt, then pavfmt captions PART.mp4 --from PART.srt --save NEW.mp4{' --track' * track}")
    if film and kind and (track or kind != "ass"):
        raise SystemExit(f"--as {kind} writes a file, and {film.name} is a video: leave --as out, or give --save a name that ends in .{kind}.")
    if out and not film and kind not in (None, ending):
        raise SystemExit(f"{out.name} ends in .{ending}, and --as says {kind}: leave one of them out.")
    if own:
        if not own.is_file():
            raise SystemExit(f"There is no file {own}.")
        if fixes or part or named or kind == "txt":
            raise SystemExit("--from takes the file as it is: --fix, --part, --names and --as txt are for what was heard.")
        if own.suffix.lower() == ".ass":
            if not film or track or look or place != "bottom":
                raise SystemExit(f"{own.name} is drawn as it is, with its own looks and places: pavfmt captions VIDEO --from {typed(own)} --save NEW.mp4")
            burn(pack, own, film)
            return f"{film} has {own.name} in the picture, drawn as it is. {source['file']} is as it was."
        if look in ("lit", "words"):
            raise SystemExit(f"--look {look} needs the time of every word, which a file of captions does not have. Take plain or box.")
        name = own.stem
    if track and (look or place != "bottom"):
        raise SystemExit("With --track nothing is drawn: how captions look is for the player to say. Leave --look and --place out.")
    kind = "srt" if track else "ass" if film else ending or kind or ("ass" if own else "srt")
    if kind != "ass" and (look or place != "bottom"):
        raise SystemExit("--look and --place are for captions that are drawn into the picture: add --save NEW.mp4, or --as ass for the file alone.")
    look = look or ("plain" if own else "lit")
    if kind == "ass" and not size[0]:
        raise SystemExit(f"{source['file']} has no picture to burn captions into. Take --as srt.")
    length = source["duration"]
    if part:
        part = within(*part, length)
        length, name = part[1] - part[0], f"{name}.{part[0] / 1000:g}-{part[1] / 1000:g}"
    path = out if out and not film else own if own and track else pack.folder / "export" / f"{name}.{kind}"
    if own and not track and path.resolve() == own.resolve():
        raise SystemExit(f"{own} is that file already. Give the new one another name with --save.")
    mended = mend(pack, fixes)
    events = pack.timeline["events"]
    events = stretch(events, *part) if part else events
    talk = [] if own else spoken(events, named)
    if own:
        from .script import plain

        if not (cues := entries(plain(own), line_of(size))):
            raise SystemExit(f"{own} holds no captions with times, as .srt and .vtt files have them.")
        if cues[0].start >= length:
            raise SystemExit(f"{own} begins after the end of {source['file']}: it belongs to another video.")
    else:
        cues = few(talk, length) if kind == "ass" and look == "words" else captions(talk, line_of(size), length)
    if not cues:
        raise SystemExit(wordless(pack.timeline, part) + (" There is nothing to write down: say so to the user." if "part" not in source else ""))
    made = {"srt": srt, "vtt": vtt}[kind](cues) if kind in ("srt", "vtt") else transcript(events) if kind == "txt" else ass(cues, size, look, place)
    from .film import new, put, stays

    asked = path
    if own and track:
        pass  # they come from there, and nobody asked for another file
    elif path == out:
        with new(path, (path.suffix.lower(),), pack.folder) as half:
            half.write_text(made, "utf-8", newline="\n")
    else:
        path = put(path, made, pack.folder)
    told = [f"ONLY {' to '.join(map(on_clock, source['part']))} was measured: these captions are for that part, in the times of the whole video. `pavfmt VIDEO` measures the rest."] if "part" in source else []
    if part:
        told.append(f"Only {on_clock(part[0])} to {on_clock(part[1])}, and its times begin at 0, for a video of this part alone.")
    if kind == "txt":
        told.append(f"The transcript is in {path}: {many(sum(len(part) for cue in cues for part in cue.lines), 'word')}, with times{' and who speaks' if len({e['data'].get('speaker') for e in events if e['kind'] == 'speech'}) > 1 else ''}.")
    else:
        told.append(f"{many(len(cues), 'caption')} in {path}, {'up to three words at a time' if kind == 'ass' and look == 'words' else f'at most two lines of {line_of(size)} characters'}.")
    if own:
        late = sum(c.start >= length for c in cues)
        told += [f"{late} of them come after the end of the video."] if late else []
        told += [] if "text" in source.get("measured", ["text"]) or kind != "ass" else ["Look whether they lie over text of the picture: nobody has measured it."]
        events = [e for e in events if e["kind"] not in ("word", "speech")]  # nothing to say about what was heard
    words = [e for e in events if e["kind"] == "word"]
    words.sort(key=lambda e: e["start"])
    heard = lambda n: "".join(w["data"]["text"] for w in words[max(n - 1, 0) : n + 2]) if NO_SPACES.search(words[n]["data"]["text"]) else words[n]["data"]["text"]  # one Chinese sign alone says nothing
    plain = lambda text: re.sub(r"[^\w\s]", "", text).casefold().strip()
    shown = [(e["start"], e["end"], plain(e["data"]["text"])) for e in events if e["kind"] == "text" and e["data"].get("role") == "caption" and e.get("conf", 1) >= DOUBT]
    proven = lambda word, text: word in text if NO_SPACES.search(word) else word in text.split()  # the captions in the picture say it too
    poor = [n for n, e in enumerate(words) if (e["data"].get("doubt") or e.get("conf", 1) < DOUBT) and not any(a - 300 < e["start"] < b and proven(plain(heard(n)), text) for a, b, text in shown)]
    if unsure := [f"{on_clock(words[n]['start'] // 1000 * 1000)} {heard(n).strip(' .,;:!?…，。、')}" for n in sorted(poor, key=lambda n: not words[n]["data"].get("doubt"))]:
        told.append(f"These words may be misheard: {', '.join(unsure[:30])}{f' and {len(unsure) - 30} more' if len(unsure) > 30 else ''}. Nobody has checked them by ear, and `at` only shows the same reading again: tell the user so, unless the picture shows them written. --fix \"as heard=as it should be\" mends them everywhere.")
    told += stays(asked, path)
    spoken_in = Counter(e["data"].get("language") for e in events if e["kind"] == "speech" for _ in e["data"]["text"].split())
    if len(spoken_in) > 1:
        told.append(f"Several languages are spoken: {', '.join(f'{code} {n / spoken_in.total():.0%}' for code, n in spoken_in.most_common())}. Each caption is in its own, none is translated.")
    told += [line for line in mended.splitlines() if line.startswith("Written anew")]
    if left := sum(map(hesitates, words)):
        told.append(f"Left out, as in published subtitles: {left} “um” and the like.")
    if twice := [f"{on_clock(words[s.first]['start'] // 1000 * 1000)} {words[s.first]['data']['text'].strip(',')}" for s in slips(words) if s.kind == "stutter" and not words[s.first]["data"].get("sung")]:
        told.append(f"Word for word, repeats too. Said twice: {', '.join(twice[:12])}{f' and {len(twice) - 12} more' if len(twice) > 12 else ''}.")
    if kind != "txt" and sum(e["kind"] == "text" and e["data"].get("role") == "caption" for e in events) > 2:
        told.append("The picture shows captions already. With these as well, viewers read them twice. They are part of the picture: pavfmt cannot switch them off, take them out or cover them, so offer nothing of the kind.")
    elif kind == "ass" and (under := covered(events, cues, size, look, place)):
        at = list(dict.fromkeys(on_clock(e["start"] // 1000 * 1000) for e in under))
        told.append(f"They lie over text of the picture at {', '.join(at[:8])}{' and later' if len(at) > 8 else ''}: look there, and take another --place, or tell the user.")
    if film and track:
        from .film import with_captions

        spoken_as = Counter(e["data"].get("language") or "" for e in events if e["kind"] == "speech").most_common(1)
        language = Path(own.stem).suffix[1:] if own else spoken_as[0][0] if spoken_as else ""
        with_captions(pack, [(c.start, c.end, _lines(c)) for c in cues], language.lower(), film)
        told.append(f"{film} has them as a track that players switch on and off. Picture and sound are those of {source['file']}.")
        told.append("Not every player shows it: Chrome shows none, and those that come with Windows only one in an .mkv" + (": for them --save NEW.mkv." if film.suffix.lower() != ".mkv" else "."))
    elif film:
        from .film import left_behind

        burn(pack, path, film)
        told.append(f"{film} has them in the picture, {LOOKS[look]}. {source['file']} is as it was.{left_behind(pack.media)}")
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
    with new(path, FILMS, pack.folder) as part:
        film(media, edit.own, parts, (sound[place(a) : place(b)] for a, b in parts), part, captions)
