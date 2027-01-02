"""Which lines of a brief may be told as sure? Learns it from judged lines and writes the table of `pavfmt/earned.py`.

    uv run python evals/earned.py VERDICTS=PACKS [VERDICTS=PACKS ...] [--write]

VERDICTS is the folder of a run of judges: plan.json with the lines, answers/ with a verdict on each. PACKS holds the packs the lines came from.
`mended.json` in VERDICTS may say what has changed since: {"right": ids of lines that were false only in a part that is not told any more,
"old": kinds or ids of lines that are measured or told in another way now, and do not count, "labels": [[kind, sort, video, right, of]], counted by
hand-made labels where the judges met too few}.
Prints, for each set of videos, what a table learned from all the others does to it: the share of sure lines that is true, and how many are left.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pavfmt import earned
from pavfmt.brief import UNSURE

EVENTS = {  # kind of a judged line -> kinds of the event it was written from
    "cut": ("cut",), "transition": ("transition",), "camera": ("camera",), "flash": ("flash",), "freeze": ("freeze",), "speed": ("speed",), "text": ("text",), "scene text": ("text",),
    "effect": ("effect",), "named effect": ("effect",), "section": ("section",), "music": ("music",), "ambience": ("ambience",), "silence": ("silence",), "duck": ("duck",), "fade_in": ("fade_in",), "fade_out": ("fade_out",),
    "click": ("click",), "pointer": ("pointer",), "appear": ("appear",), "vanish": ("vanish",), "change": ("change",), "move": ("move",), "whole picture": ("change", "flash"),
}  # fmt: skip
LINES = (  # what has no event of its own, by its words
    (r"L-cut", "L-cut"), (r"J-cut", "J-cut"), (r"back to the view", "same view"), (r"frame insert", "insert"), (r"jump in the same framing", "framing"), (r"mid-word", "mid-word"), (r"cut: .*beat", "beat at a cut"),
    (r"camera still", "still"), (r"camera (drifts|sways)", "by hand"), (r"camera not judged", "not judged"), (r": person \d", "person"), (r"faces? ?(come|$)|\d+ faces?", "faces"),
    (r" ms (after|before) the (cut|flash)", "link to a cut"), (r" ms (after|before) ", "link"), (r"^Captions: \d", "usual look"), (r"^Pace", "pace"), (r"the only (one|two)", "only one"), (r"(nothing moves|movement)$", "how much moves"), (r"picture hangs", "hang"),
    (r"^things that travel", "no travel"), (r"^camera movement", "no camera move"), (r"^sound effects$", "no effect"), (r"^(flashes$|No flash)", "no flash"), (r"^frozen footage", "no freeze"), (r"^sudden changes of playback speed$", "no speed change"),
    (r"^sudden changes of playback speed: none", "maybe speed change"), (r"^dissolves, wipes", "maybe joins"), (r"may be a cut", "may be a cut"),
)  # fmt: skip


def near(line: dict, events: list[dict]) -> dict | None:
    """The event a line was written from: of its kind, and nearest in time, for a text with the same first letters."""
    said, best = re.search(r"“([^”]{1,8})", line["text"]), None
    for e in events:
        if e["kind"] in EVENTS[line["kind"]] and e["start"] < line["end"] + 900 and e["end"] > line["start"] - 900:
            off = abs(e["start"] - line["start"]) + 0.3 * abs(e["end"] - line["end"]) * (e["kind"] != "section")  # of a part only the start is told
            off += 1e6 * (e["kind"] == "text" and bool(said) and said[1].lower() not in e["data"]["text"].lower())  # fmt: skip
            best = min(best or (1e9, e), (off, e), key=lambda b: b[0])
    return best[1] if best and best[0] < (30_000 if line["kind"] in ("text", "scene text", "music", "ambience") else 900) else None


def read(given: str) -> list[dict]:
    """The lines of a set that were judged, but for those with a `?` because the measurement had doubts: kind, sort, right, and how many lines of briefs each stands for.
    Lines that have their `?` from an older table are among them, or none could ever lose it."""
    verdicts, packs = map(Path, given.split("="))
    plan, mended = json.loads((verdicts / "plan.json").read_text("utf-8")), verdicts / "mended.json"
    version, good = list(plan["versions"])[-1], json.loads(mended.read_text("utf-8")) if mended.is_file() else {"right": [], "old": []}
    words = {int(i): v["verdict"] for f in (verdicts / "answers").glob("*.json") for a in [json.loads(f.read_text("utf-8"))] if a["turn"] == "first" for i, v in a["verdicts"].items()}
    lines = [s for s in plan["statements"] if version in s["by"] and not {s["kind"], s["id"]} & set(good["old"]) and words.get(s["id"]) in ("true", "false", "misleading")]
    judged, timelines, sorts, found = Counter((s["group"], s["by"][version]) for s in lines), {}, {}, []
    for s in lines:
        if s["clip"] not in timelines:
            t = timelines[s["clip"]] = json.loads(next(packs.glob(f"{s['clip']}.*.pavfmt/timeline.json")).read_text("utf-8"))
            sorts[s["clip"]] = earned.Sorts(t)
        key = next(((kind, "") for pattern, kind in LINES if re.search(pattern, s["text"])), None) if s["kind"] not in EVENTS else None
        if s["kind"] in EVENTS and (e := near(s, timelines[s["clip"]]["events"])) and (e.get("conf", 1) >= UNSURE or sorts[s["clip"]].of(e) in earned.PROVEN):
            key = sorts[s["clip"]].of(e)
        if not key and not s["by"][version]:
            continue
        right = words[s["id"]] == "true" or s["id"] in good["right"]
        found.append({"key": key, "right": right, "sure": s["by"][version], "weight": plan["told"][version][s["group"]][not s["by"][version]] / judged[s["group"], s["by"][version]], "group": s["group"], "id": s["id"], "clip": s["clip"], "text": s["text"]})
    for kind, sort, clip, right, of in good.get("labels", []):
        found += [{"key": (kind, sort), "right": n < right, "sure": True, "weight": 0, "group": kind, "clip": clip} for n in range(of)]
    return found


def learn(sets: list[list[dict]]) -> dict[str, dict[str, tuple]]:
    cases: dict = defaultdict(lambda: defaultdict(lambda: [[0, 0] for _ in sets]))
    for n, rows in enumerate(sets):
        videos = defaultdict(list)
        for row in rows:
            if row["key"]:
                videos[*row["key"], row["clip"]].append(row["right"])
        for (kind, sort, _), right in videos.items():
            count = min(len(right), earned.MOST)
            pair = cases[kind][sort][n]
            pair[0], pair[1] = round(pair[0] + count * sum(right) / len(right), 1), pair[1] + count
    return {kind: {sort: tuple(map(tuple, pairs)) for sort, pairs in sorted(sorts.items())} for kind, sorts in sorted(cases.items())}


def judge(rows: list[dict], cases: dict) -> str:
    """What a table does to lines it has not learned from."""
    earned.CASES = cases
    return shares([r | {"level": level(r)} for r in rows])


def level(r: dict) -> str:
    return "sure" if not r["key"] or earned.sure(*r["key"]) else "with ?" if earned.told(*r["key"]) else "not told"


def shares(rows: list[dict]) -> str:
    share = lambda some: f"{sum(r['weight'] * r['right'] for r in some) / max(1e-9, sum(r['weight'] for r in some)):.1%} of {sum(r['weight'] for r in some):.0f}"
    return f"before {share([r for r in rows if r['sure']])} | " + " | ".join(f"{name} {share([r for r in rows if r['level'] == name])}" for name in ("sure", "with ?", "not told"))


def main(args: list[str]) -> None:
    sets = [read(given) for given in args if "=" in given]
    for n, rows in enumerate(sets):
        others = [s for k, s in enumerate(sets) if k != n]
        if others:
            print(f"{args[n].split('=')[0]}: {judge(rows, learn(others))}")
    rows = [r for s in sets for r in s]
    videos = sorted({r["clip"] for r in rows})
    random.Random(1).shuffle(videos)
    unseen = []  # each fifth of the videos by a table learned from the others
    for k in range(5):
        fold = set(videos[k::5])
        earned.CASES = learn([[r for r in s if r["clip"] not in fold] for s in sets])
        unseen += [r | {"level": level(r)} for r in rows if r["clip"] in fold]
    print("each fifth by a table of the rest:", shares(unseen))
    cases = learn(sets)
    print("the table on its own cases:", judge(rows, cases))
    left = Counter()
    for r in rows:
        left[r["group"]] += r["weight"] * (not r["right"] and level(r) == "sure")
    print("  still sure and wrong, lines:", ", ".join(f"{group} {n:.0f}" for group, n in left.most_common(14)))
    for kind, sorts in cases.items():
        for sort, pairs in sorts.items():
            verdict = "not told" if not earned.told(kind, sort) else "sure" if earned.sure(kind, sort) else "?"
            print(f"  {kind:20} {sort or '-':22} {' '.join(f'{r:g}/{n}' for r, n in pairs):14} {earned.share(kind, sort):.2f} {verdict}")
    if "--write" in args:
        file = Path(earned.__file__)
        table = "CASES: dict[str, dict[str, tuple[tuple[int, int], ...]]] = {\n" + "".join(f"    {json.dumps(k)}: {{{', '.join(f'{json.dumps(s)}: {p}' for s, p in v.items())}}},\n" for k, v in cases.items()) + "}\n"
        file.write_text(re.sub(r"^CASES: .*?(?:\{\}|^\})\n", lambda _: table, file.read_text("utf-8"), count=1, flags=re.M | re.S), "utf-8", newline="\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
