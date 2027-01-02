"""Times as people write them: 75, 75.5s, 1:15, 1:02:03.5, 1m15s, and two of them with a dash between."""

from __future__ import annotations

import math
import re

NUMBER = r"([0-9]+(?:\.[0-9]+)?)"
CLOCK = re.compile(r"(?:(?:([0-9]+):(?=[0-5]?[0-9]:))?([0-9]+):(?=[0-5][0-9](?:\.|$)))?" + NUMBER)
UNITS = re.compile(rf"(?=[0-9])(?:{NUMBER}\s*h)?\s*(?:{NUMBER}\s*m(?:in)?)?\s*(?:{NUMBER}\s*s(?:ec)?)?")


def read(text: str, length: float = math.inf) -> tuple[float, float] | None:
    """Start and end in ms, the same for one moment, or None when it is no time.

    What may as well be words, such as 18:42 or 2026, is a time only inside a video of `length` ms. Only there `start` and `end` have a time too, in a stretch."""
    if length < math.inf and re.search("[-–—]", text):
        text = re.sub(r"\bstart\b", "0", re.sub(r"\bend\b", f"{length / 1000:.3f}", text))
    found = _ends(text)
    if not found or found[1] < found[0]:
        return None
    wordy = ":" in text or text.strip().isdigit()
    return None if wordy and found[0] >= length else found


def wrong(text: str, length: float) -> str:
    """Why what is written as a time names none in a video of `length` ms. Nothing when it names one, or is no time at all."""
    found = _ends(text)
    if found and found[1] < found[0]:
        return f"{text} ends before it starts."
    return f"The video is only {length / 1000:.2f} s long: there is nothing at {text}." if found and found[0] > length + 10 else ""


def when(text: str) -> tuple[float, float]:
    """The same where nothing but a time will do."""
    if found := read(text):
        return found
    wrong = f"{text} ends before it starts." if _ends(text) else f"Give a time as 75.5 or 1:15, or a stretch as 6.4-7.1 or 1:15-1:20, not {text!r}."
    raise SystemExit(wrong)


def on_clock(ms: float) -> str:
    """The same moment as people read it, to stand behind the seconds from two minutes on."""
    return "" if ms < 120_000 else f" ({told(ms // 1000 * 1000)})"


def within(start: float, end: float, length: float) -> tuple[float, float]:
    """A part as far as a video of `length` ms has it."""
    if start >= length:
        raise SystemExit(f"The video is only {told(length)} long: there is nothing at {told(start)}.")
    if end <= start:
        raise SystemExit("A part needs a start and an end, such as --part 30:00-32:00.")
    return start, min(end, length)


def told(ms: float) -> str:
    """A time as people write it: 0:07.5, 30:00 or 1:02:03."""
    minutes, seconds = divmod(round(ms / 1000, 2), 60)
    hours, rest = divmod(int(minutes), 60)
    whole, _, part = f"{seconds:05.2f}".rstrip("0").partition(".")
    return (f"{hours}:{rest:02d}" if hours else f"{rest}") + f":{whole:0>2}" + (f".{part}" if part else "")


def _ends(text: str) -> tuple[float, float] | None:
    parts = [part.strip() for part in re.split("[-–—]", text)]
    found = [_moment(part) for part in parts]
    if len(parts) > 2 or None in found:
        return None
    start, end = found[0], found[-1]
    if end < start and ":" in parts[0] and end < 60_000 and re.fullmatch(NUMBER, parts[1]):  # 1:15-20 is up to 1:20
        end += start // 60_000 * 60_000
    return start, end


def _moment(text: str) -> float | None:
    found = CLOCK.fullmatch(text) or UNITS.fullmatch(text)
    return 1000 * sum(float(n or 0) * size for n, size in zip(found.groups(), (3600, 60, 1))) if found else None
