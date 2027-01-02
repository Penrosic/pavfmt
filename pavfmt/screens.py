"""Dense screens: hundreds of small texts told as the few paragraphs, lists and counters a viewer sees."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right

from .words import tokens

DENSE = 8  # texts in a shot from which they are told as screens
LEAST = 3  # weight from which a block is worth a word
TOGETHER = 180  # ms between texts that come or go as one


def _plain(text: str) -> str:
    return "".join(tokens(text))


def _place(b: list[float]) -> tuple[float, float]:
    return b[0] + b[2] / 2, b[1] + b[3] / 2


def _near(a: dict, b: dict, reach: float) -> bool:
    (ax, ay), (bx, by) = _place(a["box"]), _place(b["box"])
    return abs(ax - bx) < reach and abs(ay - by) < reach


def _union(a: list[float], b: list[float]) -> list[float]:
    left, top = min(a[0], b[0]), min(a[1], b[1])
    return [left, top, max(a[0] + a[2], b[0] + b[2]) - left, max(a[1] + a[3], b[1] + b[3]) - top]


def _seen_again(rows: list[dict]) -> list[dict]:
    """The same words lost for a moment, or carried along by a scroll, are one text."""
    found: list[dict] = []
    last: dict[str, dict] = {}
    for row in rows:
        old = last.get(_plain(row["text"]))
        if old and row["start"] - old["end"] < 700:
            old["end"], old["conf"], old["unsure"] = max(old["end"], row["end"]), max(old["conf"], row["conf"]), old["unsure"] and row["unsure"]
            continue
        last[_plain(row["text"])] = row
        found.append(row)
    return found


def _counters(rows: list[dict]) -> list[dict]:
    """A number that runs, such as 19% to 78%, is one text."""
    found: list[dict] = []
    open_: dict[str, dict] = {}
    for row in rows:
        shape = re.sub(r"\d[\d.,]*", "#", row["text"])
        old = open_.get(shape) if "#" in shape and len(shape) < 30 else None
        if old and row["start"] - old["end"] < 300 and _near(old, row, 2.5 * row["height"]):
            old["last"], old["end"], old["steps"] = row["text"], row["end"], old["steps"] + 1
            continue
        open_[shape] = row
        found.append(row)
    for row in found:
        if row["steps"] and row["last"] != row["text"]:
            row["text"] += f" → {row['last']}"
    return found


def _paragraphs(rows: list[dict]) -> list[dict]:
    """Lines that come and go together, one under the other in one column or side by side, are read as one."""
    found: list[dict] = []
    for row in sorted(rows, key=lambda r: (r["box"][1], r["box"][0])):
        for block in reversed(found[-60:]):
            tall = min(row["height"], block["height"])
            if abs(row["start"] - block["start"]) > TOGETHER or abs(row["end"] - block["end"]) > TOGETHER or max(row["height"], block["height"]) > 1.5 * tall:
                continue
            a, b = block["tail"], row["box"]
            under = 0 <= b[1] - (a[1] + a[3]) + tall < 2.8 * tall and abs(a[0] - b[0]) < 2 * tall
            beside = abs(_place(a)[1] - _place(b)[1]) < 0.6 * tall and -tall < b[0] - (a[0] + a[2]) < 1.5 * tall
            if under or beside:
                block["text"] += " " + row["text"]
                block["box"], block["tail"] = _union(block["box"], b), b
                block["end"], block["conf"], block["unsure"] = max(block["end"], row["end"]), min(block["conf"], row["conf"]), block["unsure"] or row["unsure"]
                break
        else:
            found.append(row)
    return found


def blocks(texts: list[dict], side: float) -> list[dict]:
    """Text events as blocks with a `weight`: how large, how long shown, how much to read, and whether it came alone."""
    rows = []
    for e in sorted(texts, key=lambda e: (e["start"], e["data"]["box"][1])):
        d = e["data"]
        row = {"text": d["text"], "last": d["text"], "start": e["start"], "end": e["end"], "conf": e.get("conf", 1), "unsure": bool(e.get("unearned"))}
        rows.append(row | {"box": d["box"], "tail": d["box"], "height": max(d.get("height", 1), 1), "steps": int("counts" in d)})
    rows = _counters(_seen_again(rows))
    starts = [r["start"] for r in rows]
    for r in rows:
        r["alone"] = bisect_left(starts, r["start"] + TOGETHER) - bisect_right(starts, r["start"] - TOGETHER) <= 3
    found = _paragraphs(rows)
    for b in found:
        words = len(b["text"].split())
        b["weight"] = b["height"] / side * 1000 * min((b["end"] - b["start"]) / 1000, 6) * min(words, 40) ** 0.5 * b["conf"] ** 3
        b["weight"] *= 1.5 if b["alone"] or b["steps"] else 1
    return found


def cost(block: dict) -> int:
    return len(block["text"]) + 9


def shares(screens: dict[str, list[dict]], room: int) -> dict[str, int]:
    """Characters for each screen: what it needs, or an even part of what the smaller ones leave."""
    needs = {k: sum(cost(b) for b in blocks if b["weight"] >= LEAST) for k, blocks in screens.items()}
    found = {}
    for left, (k, need) in zip(range(len(needs), 0, -1), sorted(needs.items(), key=lambda n: n[1])):
        found[k] = min(need, room // left)
        room -= found[k]
    return found
