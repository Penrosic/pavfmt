"""Text in and out of a pack: what was measured at a moment, and what a reader saw there."""

from __future__ import annotations

import re
from itertools import groupby
from pathlib import Path

from .brief import LIMIT, all_items, around, clock, find, hits, left, settle, shots_of
from .pack import Pack


def when(text: str) -> tuple[float, float]:
    """`6.4-7.1` or `6.75` in seconds, as ms."""
    found = re.fullmatch(r"(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?", text.strip())
    if not found:
        raise SystemExit(f"Give a time as 6.75 or a range as 6.4-7.1, in seconds, not {text!r}.")
    start = float(found[1]) * 1000
    end = float(found[2]) * 1000 if found[2] else start
    if end < start:
        raise SystemExit(f"{text} ends before it starts.")
    return start, end


def is_time(text: str) -> bool:
    return bool(re.fullmatch(r"[\d.\s-]+", text))


def inside(pack: Pack, start: float, end: float) -> tuple[float, float]:
    """A stretch as far as the video has it. What lies behind its end becomes its last moment."""
    length = pack.timeline["source"]["duration"]
    return min(start, length - 1), min(end, length if end > start else length - 1)


def asked(pack: Pack, what: list[str]) -> list[str]:
    """Times and phrases as they were meant: words in a row are one phrase, or several when nobody says them together."""
    found: list[str] = []
    for timed, run in groupby(what, key=lambda w: all(map(is_time, filter(None, w.split(","))))):
        run = list(run)
        if timed:
            found += [t for w in run for t in w.split(",") if t]
        else:
            whole = " ".join(run)
            found += [whole] if len(run) == 1 or find(pack.timeline, pack.findings, whole, near=False) else run
    return found


def at(pack: Pack, given: str, heard: bool = False) -> str:
    """What was measured at a time, or only what is `heard` then, or where a phrase is said or shown."""
    length = pack.timeline["source"]["duration"]
    late = given.isdigit() and int(given) * 1000 >= length  # "2026" is a word here
    if late or not is_time(given):
        advice = f"And the video is only {clock(length)} s long." if late else "Try one word of it: names are often misheard."
        return find(pack.timeline, pack.findings, given) or f"“{given}” is not said, shown or heard as measured. {advice}"
    text = around(pack.timeline, *inside(pack, *when(given)), heard)
    if len(text) > LIMIT:
        text = text[:LIMIT].rsplit("\n", 1)[0] + "\nMore than fits. Ask for a shorter stretch."
    return text


def moments(pack: Pack, what: list[str], spans: bool, around: float = 0) -> list[str]:
    """What `look` and `listen` are asked for, phrases turned into the time they are said or shown: a stretch, or a moment in each shot it runs through."""
    found: list[str] = []
    for given in asked(pack, what):
        if is_time(given):
            found.append(given)
            continue
        like, rows = hits(pack.timeline, pack.findings, given)
        if like:
            raise SystemExit(f"{at(pack, given)}\nGive a time as 6.75, a range as 6.4-7.1, or words as they are said.")
        times: list[tuple[float, float]] = []
        for start, end, _ in sorted(rows, key=lambda row: row[1] - row[0]):  # what is said and shown at once counts where it is said
            if end - start < 60_000 and all(end <= a or start >= b for a, b in times):
                times.append((start, end))
        for start, end in sorted(times)[:12]:
            inside = [(max(start, s["start"]), min(end, s["end"])) for s in shots_of(pack.timeline) if s["start"] < end - 1 and s["end"] > start + 1]
            found += [f"{clock(max(0, start - around))}-{clock(end + around)}"] if spans else [clock((a + b) / 2) for a, b in inside[:6]]
    return found


def open_items(pack: Pack, part: str) -> str:
    """What a reader with eyes should still answer, in the whole pack or in one part."""
    rows = [i for i in left(pack.timeline, pack.findings) if i["id"].startswith(part)]
    return settle(rows) or "Nothing is open."


def note(pack: Pack, file: Path) -> str:
    """Lines of `target | picture | what was seen`. A bad line stops nothing: the good ones are kept."""
    data = file.read_bytes()
    try:  # PowerShell likes to write UTF-16
        text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError:
        raise SystemExit(f"{file} is not UTF-8 text.") from None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    rows, wrong = [], []
    known = {s["id"]: s for s in shots_of(pack.timeline)} | {i["id"]: i for i in all_items(pack.timeline)}
    for line in lines:
        try:
            rows.append(finding(pack, line, known))
        except ValueError as problem:
            wrong.append(f"not saved: {line[:80]}\n  {problem}")
    if rows:
        pack.add(rows)
    still = [i["id"] for i in left(pack.timeline, pack.findings)]
    return "\n".join([f"{len(rows)} saved in {pack.folder / 'brief.md'}", *wrong] + ([f"open: {', '.join(still)}"] if still else []))


def finding(pack: Pack, line: str, known: dict[str, dict]) -> dict:
    parts = [p.strip() for p in line.split("|", 2)]
    if len(parts) != 3 or not parts[2]:
        raise ValueError("write it as: S04 | sheets/01.webp | what you saw")
    target, source, text = parts
    if len(text) > 400:
        raise ValueError(f"{len(text)} characters. Keep it under 400, or split it by time")
    if target in known:
        start, end = known[target]["start"], known[target]["end"]
    else:
        try:
            start, end = when(target)
        except SystemExit:
            raise ValueError(f"{target} is no shot, item or time") from None
        target = clock(start) if start == end else f"{clock(start)}-{clock(end)}"
    whole = end - start >= pack.timeline["source"]["duration"] - 1
    if not whole and not covers(pack, source, start, end):
        raise ValueError(f"{source} does not show {clock(start)}-{clock(end)}. Name the picture you saw it in")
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
