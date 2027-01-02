"""One page for people: the video beside everything that was measured in it, in a single file that opens from disk.

It says what the brief says, in the same words. How it looks and what it does is in page.html.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import re
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, groupby
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image

from . import sheets
from .brief import FULL, SEEN, UNSURE, Brief, called, doubt, many, render, span
from .pack import Pack, write

LANES = {
    "move": ("click", "camera", "move", "appear", "vanish", "change", "freeze", "speed", "flash", "transition"),
    "text": ("text",),
    "said": ("speech", "overlap", "singing"),
    "sound": ("effect", "ambience", "duck", "silence", "fade_in", "fade_out"),
    "music": ("music", "section", "stop", "bass_out"),
}
ELSEWHERE = {"shot", "cut", "name", "word", "pause", "beat", "loudness", "ending", "pointer"}  # kinds the page tells in other ways, and where the mouse rested
TOLD = ("Who is who", "Across shots", "Unlike the rest", "Patterns", "None found", "Not known", "Limits")  # the parts of the brief that are not told moment by moment
MOST = 400  # frames. Half an hour has about 340
STEPS = 90_000  # of the loudness, at most


def words(b: Brief, e: dict) -> list[list]:
    """The words of a sentence as [start, text, stressed, unsure]."""
    own = [w for w in b.words(e["start"] - 1, e["end"]) if w["data"].get("speaker") == e["data"].get("speaker")]
    return [[w["start"], w["data"]["text"], int(bool(w["data"].get("stressed"))), int(bool(w["data"].get("doubt")))] for w in own]


def odds(text: str) -> str:
    """How sure a model is of its label, as people say it."""
    return re.sub(r"~0\.(\d\d)", r" (\1% sure)", text)


def small(label: str | list) -> str:
    name = label if isinstance(label, str) else label[0]
    return name[:1].lower() + name[1:]


def chance(label: str | list) -> str:
    return "" if isinstance(label, str) else f"{label[1]:.0%} sure"


def row(b: Brief, lane: str, e: dict) -> dict:
    """One thing that happens: `s` says what, `m` what else is known of it, `q` that it is unsure, `b` where it is or arrives, `a` where it came from.
    `c` marks what stands in the list only when asked for, `z` what gives way where the timeline is full."""
    found = {"k": lane, "t": e["start"], "e": e["end"]} | ({"q": 1} if doubt(e) else {})
    e = e | {"conf": max(UNSURE, e.get("conf", 1)), "unearned": False}  # the page marks what is unsure in its own way
    d, kind = e["data"], e["kind"]
    if kind == "speech":
        found |= {"s": d["text"], "v": d.get("speaker"), "w": words(b, e)}
        more = ", ".join(filter(None, [d.get("tone"), *b.pace(e)]))
    elif kind == "text":
        found |= {"s": d["text"], "c": int(b.spoken(e)), "z": int(d.get("role") == "scene")}
        more = b.plain(e).removeprefix(f"“{d['text']}”") + b.look(e)
    elif lane == "sound" and d.get("shape", "other") == "other" and (names := b.apt(e)["data"].get("labels")):  # only a model's guess says what it is
        found |= {"q": 1, "s": small(names[0]) + " in the background" * (kind == "ambience" and "level" in d)}
        rest = b.told({**e, "data": d | {"labels": []}}).removeprefix("sound of ").removeprefix("background: steady noise")
        more = ", ".join(filter(None, [*map(chance, names[:1]), *(f"or {small(x)} {chance(x)}".strip() for x in names[1:3]), rest]))
    elif lane == "other":
        line = b.told(e)
        rest = ", ".join(f"{name} {value}" for name, value in d.items() if isinstance(value, str | int | float)) if line == kind else ""  # a kind without words of its own
        found["s"], _, more = (f"{line}, {rest}" if rest else line).partition(", ")
    else:
        line = odds(b.plain(e) if lane == "move" else b.told(b.apt(e)).removeprefix("music: "))
        line = re.sub(r"only what is in [\d,-]+\d, the rest stands still", "only a part of the picture", line)  # the page can draw it
        found |= {"s": re.match(r"(?:“[^”]*”|,(?=\d)|[^,“])*", line)[0], "c": int(kind == "silence")}
        more = line.removeprefix(found["s"])
    if box := d.get("box_to") or d.get("box") or d.get("part"):
        found |= {"b": box} | ({"a": d["box_from"]} if "box_from" in d else {})
    return found | ({"m": more} if (more := more.removeprefix(", ")) else {})


def rows(b: Brief) -> list[dict]:
    """Everything that happens, in time order. Movements nobody would notice stay out, as in the brief."""
    joined = {e["id"] for e in b.of("transition") if any(e["start"] - 1 <= s["start"] <= e["end"] + 1 for s in b.shots[1:])}  # told at the head of the shot
    moved = b.tidy([e for e in b.of(*LANES["move"]) if e["id"] not in joined and not b.faint(e)])
    found = [row(b, "move", e) for e in moved if b.notice(e) >= SEEN]
    found += [row(b, "said", e) for e in [*b.whole_sentences(), *b.of("overlap", "singing")]]
    found += [row(b, lane, e) for lane in ("text", "sound", "music") for e in b.of(*LANES[lane])]
    found += [row(b, "other", e) for e in b.of(*b.kinds.keys() - ELSEWHERE - {kind for kinds in LANES.values() for kind in kinds})]
    shots = {s["id"] for s in b.shots}
    length = b.source["duration"]
    found += [{"k": "saw", "t": f["start"], "e": f["end"], "s": f["text"]} for t, f in b.findings.items() if t not in shots and f["end"] - f["start"] < length - 1]
    return sorted(found, key=lambda r: (r["t"], -r["e"]))


def shots(b: Brief, happens: list[dict]) -> list[dict]:
    """The shots as the brief tells them: how each begins, what it is like, what a reader saw in it."""
    told = {", ".join(filter(None, (r["s"], r.get("m")))) + "?" * r.get("q", 0) for r in happens if r["k"] == "move"}
    found = []
    for s in b.told_shots:
        how = b.heading(s).removeprefix(f"{s['id']} {span(s)}").strip(" ·")
        like = [x for x in b.picture(s) if x not in told and not re.match(r"\d+\.\d\d\b", x)]
        found.append({"id": s["id"], "t": s["start"], "e": s["end"], "how": how, "like": " · ".join(like), "saw": b.findings.get(s["id"], {}).get("text", "")})
    return found


def frames(pack: Pack) -> list[list]:
    """The frames of the sheets as [time, WebP in letters], so that the page needs neither the video nor the time to read it."""
    timeline, starts = pack.timeline, [s["start"] for s in Brief(pack.timeline, [], FULL, 0, pack.timeline["source"]["duration"]).shots]
    parts = bool(timeline.get("parts"))
    pages = [p for p in timeline.get("pictures", []) if p["kind"] == "sheets" and ("part" in p) == parts and (pack.folder / p["file"]).is_file()]
    parts_only = [{ms for ms, *_ in p.get("closer", ())} for p in pages]  # not all of the picture is there
    cells = sorted((ms, n, i) for n, p in enumerate(pages) if "places" in p for i, ms in enumerate(p["times"]) if ms not in parts_only[n])
    first = [next(group) for _, group in groupby(cells, key=lambda c: bisect_right(starts, c[0] + 1))]
    evenly = lambda some, most: some if len(some) <= most else [some[i] for i in np.linspace(0, len(some) - 1, most).astype(int)] if most > 0 else []
    if not cells:  # an earlier version did not write down where the frames of its sheets lie
        return evenly(stills(pack), MOST)
    kept = evenly(first, MOST)
    kept += evenly([c for c in cells if c not in first], MOST - len(kept))
    size = timeline["source"]["width"], timeline["source"]["height"]

    def cut(n: int) -> list[list]:
        found = []
        with Image.open(pack.folder / pages[n]["file"]) as sheet:
            for ms, _, i in (c for c in kept if c[1] == n):
                out = io.BytesIO()
                sheets.cell(sheet, pages[n]["places"][i], size).save(out, "webp", method=2, quality=78)
                found.append([ms, base64.b64encode(out.getvalue()).decode()])
        return found

    with ThreadPoolExecutor(4) as pool:
        return sorted(chain(*pool.map(cut, range(len(pages)))))


def stills(pack: Pack) -> list[list]:
    """One frame of each shot in the same form, from the pictures of the shots."""
    source, found = pack.timeline["source"], []
    for p in pack.timeline.get("pictures", []):
        if p["kind"] == "stills" and (file := pack.folder / p["file"]).is_file():
            with Image.open(file) as image:
                image.thumbnail(sheets.slot(source["width"] / source["height"], sheets.CELL))
                image.convert("RGB").save(out := io.BytesIO(), "webp", method=2, quality=78)
            found.append([p["times"][0], base64.b64encode(out.getvalue()).decode()])
    return sorted(found)


def loudness(media) -> str:
    """The highest level in each of many short steps, a byte each, with quiet sounds lifted so that they can be seen."""
    sound = np.abs(media.audio(8000, 1)[:, 0])
    step = max(40, -(-len(sound) // STEPS))
    top = np.maximum.reduceat(sound, np.arange(0, len(sound), step)) if len(sound) else sound
    return base64.b64encode((255 * (top / max(top.max(initial=0), 1e-6)) ** 0.6).astype(np.uint8).tobytes()).decode()


def beside(source: dict) -> list[str]:
    """Where a browser finds the video: where it was, beside the pack, or beside the page if somebody moved both."""
    where = source["path"]
    first = f"file:///{quote(where, safe='/:')}" if re.match(r"\w:", where) else f"file://{quote(where)}" if where.startswith("/") else quote(where)
    return list(dict.fromkeys([first, f"../{quote(source['file'])}", quote(source["file"])]))


def gather(pack: Pack) -> dict:
    timeline, source = pack.timeline, pack.timeline["source"]
    b = Brief(timeline, pack.findings, FULL, 0, source["duration"])
    about, counted = b.facts()
    parts = dict(part.split("\n", 1) for part in re.split(r"^## ", render(timeline, pack.findings), flags=re.M)[1:])
    names = {d["speaker"]: called(d["name"]) for e in b.of("name") if (d := e["data"]).get("sure") and d.get("speaker")}
    happens = rows(b)
    found = {
        "name": source["file"],
        "size": [source["width"], source["height"]],
        "length": source["duration"],
        "src": beside(source),
        "about": about,
        "counted": re.sub(r": `pavfmt [^`]*`", "", counted).removeprefix("Counted: ").split(" · "),  # a command is for the AI, not for who reads the page
        "saw": [f["text"] for f in b.findings.values() if f["end"] - f["start"] >= source["duration"] - 1],
        "shots": shots(b, happens),
        "cuts": [[s["id"], s["start"], s["end"]] for s in b.shots],
        "joins": [[e["start"], e["end"]] for e in b.of("transition")],
        "rows": happens,
        "beats": [[e["start"], int(bool(e["data"].get("down")))] for e in b.of("beat")],
        "voices": {v: names.get(v, v.replace("V", "Voice ")) for v in b.speakers} if len(b.speakers) > 1 or names else {},
        "notes": [[title, lines] for title in TOLD if (lines := [odds(x) for x in parts.get(title, "").split("\n") if x and not x.startswith("- saw: ")])],
    }
    with ThreadPoolExecutor(1) as aside:
        drawn = aside.submit(frames, pack)
        try:
            media = pack.media
            found |= {"origin": media.origin} | ({"wave": loudness(media)} if media.has_audio else {})
        except (SystemExit, ValueError, OSError):  # the page stands without the video
            pass
        return found | {"frames": drawn.result()}


def page(found: dict) -> str:
    """The page with its data. Nothing in it can load from elsewhere, and no script runs but its own, whatever the video says."""
    text = Path(__file__).with_name("page.html").read_text("utf-8")
    script = re.search(r"<script>(.*?)</script>", text, re.S)[1]
    mark = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    data = json.dumps(found, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    fill = {"TITLE": html.escape(found["name"]), "SCRIPT": mark, "DATA": data}
    return re.sub(r"\{\{(\w+)\}\}", lambda m: fill[m[1]], text)


def report(pack: Pack) -> str:
    found = gather(pack)
    file = pack.folder / "report.html"
    write(file, page(found))
    name, still = found["name"], f"shows {many(len(found['frames']), 'frame')} instead"
    plays = f"It plays {name} from where that is now: nothing has to be copied. To send it, put report.html and {name} into one folder. Without the video it {still}."
    lines = [
        f"{file}: one page for a person, {file.stat().st_size / 1e6:.1f} MB. It opens in any browser, without a network.",
        plays if "origin" in found else f"{name} is not there, so it {still}. Put {name} beside report.html and it plays.",
        "To open it at a moment, put the seconds behind it: report.html#12.40",
    ]
    if not found["frames"] and pack.timeline["source"]["width"]:
        lines.append("No picture of it is left in the pack: pavfmt VIDEO --again makes them anew.")
    if not (found["saw"] or any(s["saw"] for s in found["shots"]) or any(r["k"] == "saw" for r in found["rows"])):
        lines.append("It does not say what is to be seen: nobody has written that down yet. `pavfmt note PACK` asks for it. Then run this again.")
    return "\n".join(lines)
