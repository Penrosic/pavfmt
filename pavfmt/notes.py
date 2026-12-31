"""Text in and out of a pack: what was measured at a moment, and what a reader saw there."""

from __future__ import annotations

import re
from pathlib import Path

from .brief import LIMIT, all_items, around, clock, find, shots_of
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


def inside(pack: Pack, start: float, end: float, picture: bool = False) -> tuple[float, float]:
    source = pack.timeline["source"]
    length = source.get("picture_duration", source["duration"]) if picture else source["duration"]
    if start >= length:
        raise SystemExit(f"The video ends at {clock(length)}.")
    return start, min(end, length)


def at(pack: Pack, given: str) -> str:
    """What was measured at a time, or where a phrase is said or shown."""
    late = given.isdigit() and int(given) * 1000 >= pack.timeline["source"]["duration"]  # "2026" is a word here
    if late or not is_time(given):
        return find(pack.timeline, pack.findings, given)
    text = around(pack.timeline, *inside(pack, *when(given)))
    if len(text) > LIMIT:
        text = text[:LIMIT].rsplit("\n", 1)[0] + "\nMore than fits. Ask for a shorter stretch."
    return text


def note(pack: Pack, file: Path) -> str:
    """Lines of `target | picture | what was seen`. A bad line stops nothing: the good ones are kept."""
    data = file.read_bytes()
    try:  # PowerShell likes to write UTF-16
        text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError:
        raise SystemExit(f"{file} is not UTF-8 text.") from None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    rows, wrong = [], []
    for line in lines:
        try:
            rows.append(finding(pack, line))
        except ValueError as problem:
            wrong.append(f"not saved: {line[:80]}\n  {problem}")
    if rows:
        pack.add(rows)
    told = {f["target"] for f in pack.findings}
    left = [i["id"] for i in all_items(pack.timeline) if i["id"] not in told and not (i["shots"] and told.issuperset(i["shots"]))]
    return "\n".join([f"{len(rows)} saved in {pack.folder / 'brief.md'}", *wrong] + ([f"open: {', '.join(left)}"] if left else []))


def finding(pack: Pack, line: str) -> dict:
    parts = [p.strip() for p in line.split("|", 2)]
    if len(parts) != 3 or not parts[2]:
        raise ValueError("write it as: S04 | sheets/01.webp | what you saw")
    target, source, text = parts
    if len(text) > 400:
        raise ValueError(f"{len(text)} characters. Keep it under 400, or split it by time")
    known = {s["id"]: s for s in shots_of(pack.timeline)} | {i["id"]: i for i in all_items(pack.timeline)}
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
