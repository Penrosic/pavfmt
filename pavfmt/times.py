"""Times as people write them: 75, 75.5s, 1:15, 1:02:03.5, 1m15s, and two of them with a dash between."""

from __future__ import annotations

import math
import re

NUMBER = r"([0-9]+(?:\.[0-9]+)?)"
CLOCK = re.compile(r"(?:(?:([0-9]+):(?=[0-5]?[0-9]:))?([0-9]+):(?=[0-5][0-9](?:\.|$)))?" + NUMBER)
UNITS = re.compile(rf"(?=[0-9])(?:{NUMBER}\s*h)?\s*(?:{NUMBER}\s*m(?:in)?)?\s*(?:{NUMBER}\s*s(?:ec)?)?")


def read(text: str, length: float = math.inf) -> tuple[float, float] | None:
    """Start and end in ms, the same for one moment, or None when it is no time.

    What may as well be words, such as 18:42 or 2026, is a time only inside a video of `length` ms."""
    found = _ends(text)
    if not found or found[1] < found[0]:
        return None
    wordy = ":" in text or text.strip().isdigit()
    return None if wordy and found[0] >= length else found


def when(text: str) -> tuple[float, float]:
    """The same where nothing but a time will do."""
    if found := read(text):
        return found
    wrong = f"{text} ends before it starts." if _ends(text) else f"Give a time as 75.5 or 1:15, or a stretch as 6.4-7.1 or 1:15-1:20, not {text!r}."
    raise SystemExit(wrong)


def on_clock(ms: float) -> str:
    """The same moment as people read it, to stand behind the seconds from two minutes on."""
    minutes, seconds = divmod(int(ms / 1000), 60)
    hours, rest = divmod(minutes, 60)
    return "" if minutes < 2 else f" ({hours}:{rest:02d}:{seconds:02d})" if hours else f" ({minutes}:{seconds:02d})"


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
