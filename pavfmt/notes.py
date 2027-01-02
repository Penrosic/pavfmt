"""Text in and out of a pack: what was measured at a moment, and what a reader saw there."""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path

from .brief import LIMIT, all_items, around, clock, left, measured, settle, shots_of
from .find import FOUND, find, hits, lines
from .library import shelf, unseen
from .pack import Pack
from .times import read, told, when, wrong


def inside(pack: Pack, start: float, end: float) -> tuple[float, float]:
    """A stretch as far as the video has it. What lies behind its end becomes its last moment."""
    length = pack.timeline["source"]["duration"]
    return min(start, length - 1), min(end, length if end > start else length - 1)


def called(number: str) -> str:
    """S04 for 4, and S04b for a shot that a reader has split off."""
    digits, letter = re.fullmatch(r"(\d+)([b-z]?)", number.lower()).groups()
    return f"S{int(digits):02d}{letter}"


def shot(pack: Pack, name: str) -> str:
    """The stretch of a shot or of several, asked for as S03, shot 3 or S02-S05. Anything else stays as it is."""
    found, known = re.fullmatch(rf"{SHOT}(?:\s*[-–]\s*(?:S|shot\s*)?(\d+[b-z]?))?", name.strip(), re.I), {s["id"]: s for s in shots_of(pack.timeline)}
    first, last = (known.get(called(n)) for n in (found[1], found[2] or found[1])) if found else (None, None)
    return f"{first['start'] / 1000:.3f}-{last['end'] / 1000:.3f}" if first and last and first["start"] < last["end"] else name


def asked(pack: Pack, what: list[str]) -> list[str]:
    """Times, shots and phrases as they were meant: words in a row are one phrase, or several when nobody says them together."""
    found: list[str] = []
    length = pack.timeline["source"]["duration"]
    what = [",".join(shot(pack, t) for t in w.split(",")) for w in what]
    for timed, run in groupby(what, key=lambda w: all(read(t, length) or wrong(t, length) and not lines(pack.timeline, pack.findings, t, near=False) for t in w.split(",") if t)):
        run = list(run)
        if timed:
            found += [t for w in run for t in w.split(",") if t]
        else:
            whole = " ".join(run)
            found += [whole] if len(run) == 1 or lines(pack.timeline, pack.findings, whole, near=False) else run
    return found


def at(pack: Pack, given: str, heard: bool = False) -> str:
    """What was measured at a time, or only what is `heard` then, or where a phrase is said or shown."""
    length, part = pack.timeline["source"]["duration"], pack.timeline["source"].get("part")
    if re.fullmatch(r"V\d+|person \d+", given, re.I):
        return find([str(pack.folder), "--by", given])
    if not (time := read(given, length)) or wrong(given, length):
        if problem := wrong(given, length):
            return lines(pack.timeline, pack.findings, given, near=False) or problem
        advice = "Try one word of it: names are often misheard."
        advice += f" Only {clock(part[0])}-{clock(part[1])} of the video was measured." if part else ""
        return lines(pack.timeline, pack.findings, given) or f"“{given}” is not said, shown or heard as measured. {advice}"
    if part and not (time[0] < part[1] and time[1] >= part[0]):
        return f"{given} was not measured: this pack holds only {clock(part[0])}-{clock(part[1])} ({told(part[0])} to {told(part[1])}) of the video, in the times of the whole video. For another part: pavfmt VIDEO --part 30:00-32:00"
    text = around(pack.timeline, *inside(pack, *time), heard, pack.findings)
    if len(text) > LIMIT:
        text = text[:LIMIT].rsplit("\n", 1)[0] + "\nMore than fits. Ask for a shorter stretch."
    return text


def moments(pack: Pack, what: list[str], spans: bool, around: float = 0) -> list[str]:
    """What `look` and `listen` are asked for, phrases turned into the time they are said or shown: a stretch, or a moment in each shot it runs through."""
    found: list[str] = []
    lost: list[str] = []
    length = pack.timeline["source"]["duration"]
    for given in asked(pack, what):
        problem = wrong(given, length)
        if (time := read(given, length)) and not problem:
            found.append("-".join(f"{ms / 1000:.3f}" for ms in dict.fromkeys(time)))
            continue
        like, rows = hits(pack.timeline, pack.findings, given, 0.99 if problem else FOUND)
        if like:
            lost.append(problem or f"{at(pack, given)}\nGive a time as 6.75 or 1:15, a range as 6.4-7.1, a shot as S03, or words as they are said.")
            continue
        times: list[tuple[float, float]] = []
        for start, end, _ in sorted(rows, key=lambda row: row[1] - row[0]):  # what is said and shown at once counts where it is said
            if end - start < 60_000 and all(end <= a or start >= b for a, b in times):
                times.append((start, end))
        for start, end in sorted(times)[:12]:
            inside = [(max(start, s["start"]), min(end, s["end"])) for s in shots_of(pack.timeline) if s["start"] < max(end - 1, start + 1) and s["end"] > start + 1]
            found += [f"{clock(max(0, start - around))}-{clock(end + around)}"] if spans else [clock((a + b) / 2) for a, b in inside[:6]]
    if lost and not found:
        raise SystemExit("\n".join(lost))
    print(*lost, sep="\n", end="\n" * bool(lost), file=sys.stderr)  # the rest is shown all the same
    return found


def open_items(pack: Pack, part: str) -> str:
    """What a reader with eyes should still answer, in the whole pack or in one part."""
    rows = [i for i in left(pack.timeline, pack.findings) if i["id"].startswith(part)]
    return settle(rows) or "Nothing is open."


def given(what: list[str]) -> list[str]:
    """Lines as they stand in the command, in a file, or on standard input, written as `-`."""
    found = []
    for text in what:
        if text == "-":
            text = sys.stdin.read()
        elif Path(text[:200]).is_file():
            data = Path(text).read_bytes()
            try:  # PowerShell likes to write UTF-16
                text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
            except UnicodeDecodeError:
                raise SystemExit(f"{what[0]} is not UTF-8 text.") from None
        elif re.fullmatch(r"\S+\.(txt|md|jsonl?|csv|notes?)", text):
            raise SystemExit(f"There is no file {text}. Write the lines to a file first, or into the command.")
        found += [line.strip() for line in text.splitlines() if line.strip()]
    return found


def note(pack: Pack, what: list[str]) -> str:
    """Save what was seen, one line each. A bad line stops nothing: the good ones are kept."""
    rows, wrong = [], []
    known = {s["id"]: s for s in shots_of(pack.timeline)} | {i["id"]: i for i in all_items(pack.timeline)}
    known |= {f"P{n + 1}": {"start": a, "end": b} for n, (a, b) in enumerate(pack.timeline.get("parts") or [])}
    for line in given(what):
        try:
            row = finding(pack, line, known)
            if row["target"] == "video" and any(r["target"] == "video" for r in rows):
                raise ValueError("it names no shot and no time, and what the whole video is stands in another line. Begin it with S04 or 6.1-7.4")
            if same := next((r for r in rows if r["target"] == row["target"]), None):  # a later command would replace it
                same["text"] += f" · {row['text']}"
            else:
                rows.append(row)
        except ValueError as problem:
            wrong.append(f"not saved: {line[:80]}\n  {problem}")
    if rows:
        pack.add(rows)
    names = ", ".join("the video" if r["target"] == "video" else r["target"] for r in rows)
    out = [f"{len(rows)} saved{': ' if names else ''}{names}. It stands in the brief now, and `pavfmt find` finds it." if rows else "0 saved", *wrong]
    still = [i["id"] for i in left(pack.timeline, pack.findings)]
    return "\n".join(out + ([f"open: {', '.join(still) if len(still) < 9 else f'{len(still)} questions, listed by `pavfmt note PACK`'}"] if still else []))


def shared(place: Path, what: list[str]) -> str:
    """Notes on several videos of a folder: each line begins with the name of its video. Without lines, which videos wait for some."""
    packs, _ = shelf(place)
    if not what:
        return "\n".join(unseen(packs, place)) or "All videos here have notes."
    files = [pack.timeline["source"]["file"].lower() for pack in packs]
    names = {file: pack for file, pack in zip(files, packs) if files.count(file) == 1} | {pack.folder.relative_to(place).as_posix().lower().removesuffix(".pavfmt"): pack for pack in packs}  # of two with one name only the path tells which
    mine: dict[str, list[str]] = defaultdict(list)
    lost = []
    for line in given(what):
        line = re.sub(r"^[-*•\s]+|\*\*", "", line)
        name = max((n for n in names if line.lower().startswith(n)), key=len, default="")
        if name:
            mine[name].append(re.sub(r"^(\.pavfmt)?[\s:|]*", "", line[len(name) :]))
        else:
            lost.append(f"not saved: {line[:80]}\n  it does not begin with the name of a video, such as {next(iter(names))}")
    return "\n".join([f"{name}: {note(names[name], lines)}" for name, lines in mine.items()] + lost)


SHOT = r"(?:S|shots?\s*)(\d+[b-z]?)"
TIME = r"\d+(?::\d+)*(?:\.\d+)?s?"
LINE = re.compile(
    rf"(?P<shots>{SHOT}(?:\s*[-–]\s*(?:S|shot\s*)?(\d+[b-z]?))?)(?![\w'’]) | (?P<item>(?:P\d+)?W\d+|P\d+)\b | (?P<video>(?:the\ |whole\ )*video|about|summary|overview)(?=\s*[:|]) | (?P<time>{TIME}(?:\s?[-–—]\s?{TIME})?)(?=\s|[:|])",
    re.I | re.X,
)


def parsed(line: str) -> tuple[str, str, str]:
    """What a line is about, the picture it names, if any, and what was seen."""
    line = re.sub(r"^[-*•\s]+|\*\*", "", line)
    found = LINE.match(line)
    if not found or (found["time"] or "").isdigit() and not re.match(r"\s*[:|]", line[found.end() :]):  # "3 people argue" is no time
        return "video", "", line
    text = re.sub(r"^[\s:|·.–—-]+", "", line[found.end() :])
    if "|" in text and re.fullmatch(r"\S+\.\w+", (source := text.split("|", 1)[0].strip())):
        text = text.split("|", 1)[1].strip()
    else:
        source = ""
    if found["shots"]:
        first, last = found[2], found[3]
        target = called(first) + (f"-{called(last)}" if last and called(last) != called(first) else "")
    else:
        target = "video" if found["video"] else (found["item"] or found["time"]).upper()
    return target, source, text


def finding(pack: Pack, line: str, known: dict[str, dict]) -> dict:
    target, source, text = parsed(line)
    length, (first, last) = pack.timeline["source"]["duration"], measured(pack.timeline["source"])
    if not text:
        raise ValueError("it says nothing. Write it as: S04 what you saw")
    if len(text) > 400:
        raise ValueError(f"{len(text)} characters. Keep it under 400, or split it by shot or time")
    if target == "video":
        start, end = first, last
    elif target[0].isdigit():
        try:
            start, end = when(target)
        except SystemExit as problem:
            raise ValueError(str(problem)) from None
        if start >= length:
            raise ValueError(f"the video ends at {clock(length)}")
        target = clock(start) if start == end else f"{clock(start)}-{clock(end)}"
    else:
        ends = target.split("-")
        if lost := [name for name in ends if name not in known]:
            shots = shots_of(pack.timeline)
            raise ValueError(f"{lost[0]} is no {'shot' if lost[0][0] == 'S' else 'item'} of this video" + (f": it has {shots[0]['id']} to {shots[-1]['id']}" if lost[0][0] == "S" else ""))
        start, end = known[ends[0]]["start"], known[ends[-1]]["end"]
    if source and not covers(pack, source, start, end):
        raise ValueError(f"{source} does not show {clock(start)}-{clock(end)}. Name the picture you saw it in, or none")
    return {"target": target, "start": start, "end": end, "from": source, "text": " ".join(text.split())}


def covers(pack: Pack, source: str, start: float, end: float) -> bool:
    """Does this file of the pack show any of that time?"""
    source = source.replace("\\", "/").split(".pavfmt/")[-1]
    if not (pack.folder / source).is_file():
        return False
    row = next((p for p in pack.timeline.get("pictures", []) if p["file"] == source), None)
    if row:
        return row["start"] < max(end - 1, start + 1) and row["end"] > start + 1
    times = [float(t) * 1000 for t in re.findall(r"(?<![\d.])\d+\.\d\d(?!\d)", source)]
    return bool(times) and min(times) - 50 <= end and max(times) + 50 >= start
