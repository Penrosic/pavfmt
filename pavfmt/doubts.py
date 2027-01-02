"""What was measured but is not sure: one picture that puts it to a reader with eyes, and what becomes of the answers.

Code knows where it is unsure, a reader sees at a glance what it is. Closed questions, all at once, cost a few hundred tokens,
and the answers stay in the pack for the next reader, also for one without eyes.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from . import earned
from .brief import MAYBE, MOVES, UNSURE, clock, doubt, listed, many, named

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image

    from .media import Media
    from .pack import Pack
    from .sheets import Track

MOST = 16  # strips on one picture
LINE = (150, 150, 150)
AROUND = 500  # ms shown before and after a sound
NEAR = 50  # ms within which a doubt is the same one when a video is measured again
LARGE = r"opus|fable|astra|gemini.*(pro|neon)|gpt[-_ ]?[5-9](?!.*(mini|nano|luna))"  # models that miss little, by name
SEEN = {"camera": 0.7, "effect": 0.7}  # how sure a yes makes it, if not quite: that it moved this way can be seen on three small pictures, how far cannot, and that it is a sound, not which
CELLS, ROOM = (40, 28), 1200  # tiles of one picture: the larger one while all stay under so many tokens. At 18 a large model said yes to 4 wrong moves of 10, at 28 to 1 of 27
KINDS = {  # what is asked of each kind, and how many of them are counted in the brief
    "cut": ("Does another shot or another take begin at the yellow line? Movement, a flash, a text or a window that comes is none", "may be a cut", "may be cuts"),
    "transition": ("Has another shot taken over from the first picture to the last?", "join"),
    "camera": (
        "Did the camera, or the whole picture in the edit, really go this way from the first to the last picture? The lines over it stand still. Camera left: all in the picture shifts to the right. Camera up: all sinks. Zoom in: all grows "
        "away from the middle. No, if only a person or a thing moved, if it is another picture, if nothing moved, or if it went another way",
        "camera move",
    ),
    "flash": ("Does light fill the picture for a moment, and go again?", "flash", "flashes"),
    "text": ("Does it read exactly this, letter by letter? If not, answer with what it reads: 4=KETTLE", "text"),
    "effect": (
        "Is there a sound of its own between the yellow marks, such as a click, a thing that is hit, a rustle, laughter or a crowd? Bright is loud, low notes are at the bottom. No, if it is the voice (stacked wavy lines; s and sh are clouds "
        "at the top, p and t thin upright lines in or before a word), a breath, or a note or drum of the music",
        "sound",
    ),
}
ORDER = list(KINDS)
PART = r"[,;]\s*(?=\d+\s*=|(?:\d[\d\s,–-]*|rest\s*)(?:yes|no)\b)"  # where the next answer begins behind a comma: a text may hold commas of its own


def kind(e: dict) -> str:
    return "cut" if e["kind"] == "gap" else e["kind"]


def doubtful(e: dict, sorts: earned.Sorts) -> bool:
    d = e["data"]
    if e["kind"] == "gap":
        return d["what"] == MAYBE
    if e["kind"] == "effect" and not sorts.told(e):
        return False
    # of texts only those that were hardly read: most others have a `?` for a letter, and there are too many of them
    return bool(doubt(sorts.weighed(e))) and (e["kind"] != "text" or e.get("conf", 1) < UNSURE) and (e["kind"] in ("cut", "transition", "flash", "effect") or e["kind"] == "text" and "box" in d or e["kind"] == "camera" and d["move"] not in ("shake", "rotate"))


def doubts(timeline: dict) -> dict[int, dict]:
    """All of them by number, kind by kind and in the order of time. Those that were answered keep theirs, so that a number means the same for every reader."""
    answered = timeline.get("answers", [])
    known, sorts = {a["id"] for a in answered}, earned.sorts(timeline)
    rows = [e for e in timeline["events"] if doubtful(e, sorts) and e["id"] not in known] + answered
    return {n: row for n, row in enumerate(sorted(rows, key=lambda r: (ORDER.index(kind(r)), r["start"], r["end"], r["id"])), 1)}


def left(timeline: dict) -> dict[int, dict]:
    return {n: e for n, e in doubts(timeline).items() if "said" not in e}


def offer(timeline: dict) -> str:
    """The line in the brief: how many there are, of what, and what it costs to settle them."""
    rows = left(timeline).values()
    if not rows:
        return ""
    counts = [(sum(kind(e) == k for e in rows), *words) for k, (_, *words) in KINDS.items()]
    picture, each = ("one picture", "") if len(rows) <= MOST else (f"pictures of {MOST}", " each")
    cost = price(timeline["source"], min(len(rows), MOST))
    return f"{many(len(rows), 'doubt')} to settle with yes or no on {picture} ({', '.join(many(n, *words) for n, *words in counts if n)}), about {cost:,} tokens{each}: `pavfmt answer PACK`"


def layout(source: dict, n: int) -> tuple[int, int, int, int]:
    """Width and height of one picture in a strip, and how many strips stand beside and below each other."""
    from .sheets import SIDE, TILE, slot, tokens

    for area in CELLS:
        w, h = slot(source["width"] / source["height"] if source["height"] else 16 / 9, area)  # a recording has sounds to show
        cols = next(c for c in range(1 if n < 4 else 2, n + 2) if -(-n // c) * h <= SIDE or (c + 1) * (4 * w + TILE) > SIDE)
        if cols * (4 * w + TILE) <= SIDE and tokens(cols * (4 * w + TILE), -(-n // cols) * h) <= ROOM:
            break
    return w, h, cols, -(-n // cols)


def price(source: dict, n: int) -> int:
    from .sheets import TILE, tokens

    w, h, cols, rows = layout(source, n)
    return tokens(cols * (4 * w + TILE), rows * h)


# The picture


def ask(pack: Pack) -> str:
    """Draws what is still open, and says what to answer to each number."""
    from .sheets import save

    rows = left(pack.timeline)
    if not rows:
        return "Nothing is in doubt here that a yes or a no could settle."
    more, rows = len(rows) - MOST, dict(list(rows.items())[:MOST])
    w, *_ = layout(pack.timeline["source"], len(rows))
    file = pack.folder / "look" / f"doubts-{min(rows)}-{max(rows)}.webp"
    cost = save(drawn(pack.timeline["source"], rows, strips(pack, rows, 2 * w)), file)
    lines = [f"{file} · {cost:,} tokens. Open it. The number of each strip stands on its left, time runs to the right.", *questions(rows)]
    rest = f"{min(rows) + 1}-{max(rows)}" if more > 0 else "rest"
    text = next((f' "{n}=what it reads"' for n, e in rows.items() if e["kind"] == "text"), "")
    lines.append(f'Then, with your name: pavfmt answer PACK "{min(rows)} yes, {rest} no"{text} --by YOUR_MODEL')
    return "\n".join(lines + ([f"{more} more come after these: answer them, and ask again."] if more > 0 else []))


def questions(rows: dict[int, dict]) -> list[str]:
    asked = {k: [f"{n} {about(e)}" for n, e in rows.items() if kind(e) == k] for k in KINDS}
    return [f"{KINDS[k][0]}: {' · '.join(mine)}" for k, mine in asked.items() if mine]


def drawn(source: dict, rows: dict[int, dict], found: dict[int, list[np.ndarray]]) -> Image.Image:
    """The strips with their numbers, two beside each other."""
    from PIL import Image, ImageDraw

    from .sheets import CUT, DARK, TILE, shrink, write

    w, h, cols, high = layout(source, len(rows))
    wide = TILE + 4 * w
    page = Image.new("RGB", (cols * wide, high * h), DARK)
    draw = ImageDraw.Draw(page)
    for i, (n, e) in enumerate(rows.items()):
        x, y = i % cols * wide, i // cols * h
        write(draw, (x + 2, y + h // 2 - 12), str(n), 20)
        rooms = [3 * w, w] if e["kind"] == "effect" else [4 * w // max(1, len(found[n]))] * 4
        for k, picture in enumerate(found[n]):
            picture = shrink(picture, rooms[k] - 2, h - 2)
            at, top = x + TILE + sum(rooms[:k]) + 1, y + 1
            page.paste(Image.fromarray(picture), (at, top))
            for part in (1, 2, 3) if e["kind"] == "camera" else ():  # so that the eye sees what shifts
                across, down = at + picture.shape[1] * part // 4, top + picture.shape[0] * part // 4
                draw.line((across, top, across, top + picture.shape[0] - 1), LINE)
                draw.line((at, down, at + picture.shape[1] - 1, down), LINE)
        if kind(e) == "cut":
            draw.rectangle((x + TILE + 2 * w - 2, y, x + TILE + 2 * w, y + h - 2), CUT)
    return page


def about(e: dict) -> str:
    d, at = e["data"], clock((e["start"] + e["end"]) / 2)
    if e["kind"] == "text":
        return f"“{d['text']}”"
    if e["kind"] == "effect":
        return f"{d.get('shape', 'other').replace('other', 'sound')}, {clock(e['start'])}"
    if e["kind"] == "camera":
        return f"{MOVES[d['move']].removeprefix('camera ')}, {clock(e['start'])}-{clock(e['end'])}"
    return f"{d['type'].replace('_', ' ')}, {at}" if d.get("type") else at


def strips(pack: Pack, rows: dict[int, dict], side: int) -> dict[int, list[np.ndarray]]:
    """Up to four pictures for each doubt, no wider than `side`, the cut-out of a text at full size, or a sound and the picture of its moment."""
    import numpy as np

    from .sheets import Track

    media = pack.media
    wanted, small = {n: frames(media, e) if media.has_picture else [] for n, e in rows.items()}, min(2 * side, media.width)
    widths: dict[int, set[int | None]] = {}
    for n, row in wanted.items():
        for f in row:
            widths.setdefault(f, set()).add(None if rows[n]["kind"] == "text" else small)
    seen: dict[tuple[int, int], np.ndarray] = {}
    for frame in media.frames(pick=widths) if widths else ():
        for n, k in ((n, k) for n, row in wanted.items() for k, f in enumerate(row) if f == frame.index):
            seen[n, k] = around(frame.image[None], rows[n]["data"]["box"]) if rows[n]["kind"] == "text" else frame.image[small]
    found = {n: [seen[n, k] for k in range(len(row)) if (n, k) in seen] for n, row in wanted.items()}
    w, h, *_ = layout(pack.timeline["source"], len(rows))
    for n, e in rows.items():
        if kind(e) == "cut" and len(found[n]) == 4:
            found[n] = closer(found[n])
        elif e["kind"] == "effect":
            begin = max(0, e["start"] - AROUND - 200)
            sound = media.audio(48000, 1, begin, max(e["end"], e["start"] + 100) + AROUND + 200)
            found[n] = [np.asarray(heard(Track(pack.timeline, sound.reshape(-1), 48000, begin), e, 3 * w - 2, h - 2)), *found[n]]
    return found


def frames(media: Media, e: dict) -> list[int]:
    from .sheets import frame_at

    last = len(media.times) - 1
    a, b = frame_at(media, e["start"]), frame_at(media, e["end"])
    if kind(e) == "cut":
        f = frame_at(media, (e["start"] + e["end"]) / 2)
        row = [f - 3, f - 1, f, f + 2]
    elif e["kind"] in ("transition", "flash"):
        row = [a - 1, a + (b - a) // 3, a + 2 * (b - a) // 3, b]
    else:
        row = {"text": [(a + b) // 2], "effect": [a]}.get(e["kind"], [a, (a + b) // 2, max(a, b - 1)])
    return [min(max(f, 0), last) for f in row]


def around(image: np.ndarray, box: list[float]) -> np.ndarray:
    x, y, w, h = map(round, box)
    edge = round(h / 3) + 2
    return image[max(0, y - edge) : y + h + edge, max(0, x - edge) : x + w + edge]


def closer(row: list[np.ndarray]) -> list[np.ndarray]:
    """The same four, cut to the half of the picture where the change is, if nearly all of it is there."""
    import cv2
    import numpy as np

    small = [cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) for image in row]
    usual = np.maximum(np.abs(small[0] - small[1]), np.abs(small[2] - small[3]))
    total = cv2.integral(np.maximum(np.abs(small[1] - small[2]) - usual, 0))
    part = total[8:, 8:] - total[:-8, 8:] - total[8:, :-8] + total[:-8, :-8]
    y, x = np.unravel_index(part.argmax(), part.shape)
    if part[y, x] < 0.8 * total[-1, -1]:
        return row
    h, w = row[0].shape[:2]
    return [image[y * h // 16 : (y + 8) * h // 16, x * w // 16 : (x + 8) * w // 16] for image in row]


def heard(track: Track, e: dict, w: int, h: int) -> Image.Image:
    """The sound around an event as colours, low notes at the bottom, with yellow marks where it begins and ends and the words that are said."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    from .sheets import CUT, STOPS, TILE, heat, write

    start, end = e["start"] - AROUND, max(e["end"], e["start"] + 100) + AROUND
    level = heat(track, start, end)[::-1]
    level = np.clip((cv2.resize(level, (w, h - TILE), interpolation=cv2.INTER_AREA) - level.max()) / 70 + 1, 0, 1)
    colours = np.stack([np.interp(level, np.linspace(0, 1, len(STOPS)), STOPS[:, c]) for c in range(3)], -1).astype(np.uint8)
    page = Image.new("RGB", (w, h))
    page.paste(Image.fromarray(colours), (0, 0))
    draw, by = ImageDraw.Draw(page), w / (end - start)
    for ms in (e["start"], max(e["end"], e["start"] + 30)):
        x = (ms - start) * by
        draw.line((x, 0, x, 12), CUT, 2)
        draw.line((x, h - TILE - 12, x, h - TILE), CUT, 2)
    free = 0.0
    for at, until, word in track.words:
        if until > start and at < end:
            x = max(0.0, (at - start) * by)
            draw.line((x, h - TILE + 2, max(x + 2, (until - start) * by - 2), h - TILE + 2), (190, 225, 255), 3)
            if x >= free:
                free = x + write(draw, (x, h - TILE + 6), word, 16, bold=False) + 6
    return page


# The answers


def answer(pack: Pack, said: list[str], by: str = "") -> str:
    """Writes answers into the pack. A yes makes a line sure. A no takes it out, if it comes from a model that misses little. `4=KETTLE` puts a text right."""
    if re.fullmatch(r"(your[ _-]?)?model", by.strip(), re.I):  # copied from the guide as it stands
        raise SystemExit(f"Put the name of your model in the place of {by}.")
    with pack.lock():
        timeline = pack.timeline = pack._read()
        rows, all_ = left(timeline), doubts(timeline)
        parts = [part for given in said for part in re.split(PART, given)]
        texts = {int(found[1]): found[2] for part in parts if (found := re.fullmatch(r"\s*(\d+)\s*=\s*(\S.{,399})", part, re.S))}
        if unread := [part.strip() for part in parts if "=" in part and not re.fullmatch(r"\s*\d+\s*=\s*\S.{,399}", part, re.S)]:
            raise SystemExit(f"What does {listed([repr(part) for part in unread])} mean? A text that reads something else is answered like this: 4=KETTLE.")
        if odd := [str(n) for n in texts if all_.get(n, {}).get("kind") != "text"]:
            raise SystemExit(f"{listed(odd)} is no text. Write = only after the number of a text, such as 4=KETTLE.")
        other = " ".join(part for part in parts if "=" not in part)
        told = dict.fromkeys(texts, "yes") | (parsed(other, rows, texts) if other.strip() or not texts else {})
        if strange := [str(n) for n in told if n not in all_]:
            raise SystemExit(f"There is no doubt {listed(strange)}. `pavfmt answer PACK` shows them with their numbers.")
        sure = bool(re.search(LARGE, by, re.I))
        done = {n: word for n, word in told.items() if n in rows and (sure or word == "yes" and rows[n]["kind"] != "effect")}
        if done:
            for n in done.keys() & texts:
                rows[n]["data"] |= {"text": " ".join(texts[n].split()), "misread": rows[n]["data"]["text"]}
            settle(timeline, [(rows[n], word, by) for n, word in done.items()])
            pack.save()
    kept = [n for n, word in told.items() if n in rows and n not in done]
    lines = [f"{len(done)} settled: {listed([f'{n} {word}' for n, word in done.items()])}. The brief says so now." if done else "Nothing was settled."]
    lines += [f"{listed(list(map(str, kept)))} keep their `?`: a no, and a yes to a sound, count only from a large model, because small ones miss much. Say which you are with --by."] if kept else []
    lines += [f"{many(len(rest), 'doubt')} left: {', '.join(map(str, rest))}"] if (rest := left(timeline)) else []
    return "\n".join(lines)


def parsed(said: str, rows: dict[int, dict], given: dict[int, str] | None = None) -> dict[int, str]:
    """Numbers with a yes or a no after them, or before them: "3 7 yes, rest no", "yes: 3, 7. no: 1-6"."""
    found: dict[int, str] = {}
    waiting: list[int] = []
    rest, word = "", ""
    for token in re.findall(r"\d+\s*[-–]\s*\d+|\w+", said.lower()):
        numbers: list[int] = []
        if token in ("yes", "no"):
            found |= dict.fromkeys((n for n in waiting if token == "yes" or found.get(n) != "yes"), token)
            rest = token if rest == "?" else rest
            word, waiting = "" if waiting or rest == token else token, []
        elif token in ("rest", "others", "other", "all"):
            rest = word or "?"
        elif re.fullmatch(r"\d+\s*[-–]\s*\d+", token):
            a, b = map(int, re.split(r"\s*[-–]\s*", token))
            numbers = [n for n in range(a, b + 1) if n in rows]
        elif token.isdigit():
            numbers = [int(token)]
        elif token not in ("and", "the", "are", "is"):
            raise SystemExit(f'“{token}” is not understood. Write numbers, yes and no: "3 7 yes, rest no"')
        if word:
            found |= dict.fromkeys((n for n in numbers if word == "yes" or found.get(n) != "yes"), word)
        else:
            waiting += numbers
    if waiting or rest == "?" or not (found or rest):
        raise SystemExit('Say yes or no to each number: "3 7 yes, rest no"')
    if rest:
        if len(rows) > MOST:
            raise SystemExit(f"Not all {len(rows)} stand on one picture, so name the numbers you saw: \"3 7 yes, {min(rows)}-{list(rows)[MOST - 1]} no\"")
        found |= {n: rest for n in rows if n not in found and n not in (given or {})}
    return found


def again(timeline: dict, answers: list[dict]) -> None:
    """What was answered holds for a video that is measured once more, where the same is in doubt again."""
    open_ = list(left(timeline).values())
    same = lambda a: next((e for e in open_ if kind(e) == a["kind"] and abs(e["start"] - a["start"]) < NEAR), None)
    settle(timeline, [(e, a["said"], a["by"]) for a in answers if (e := same(a))])


def settle(timeline: dict, said: list[tuple[dict, str, str]]) -> None:
    for e, word, by in said:
        row = {"id": e["id"], "kind": kind(e), "start": e["start"], "end": e["end"], "said": word, "by": by}
        timeline.setdefault("answers", []).append(row)
        if word == "yes":
            confirm(timeline, e, by)
        else:
            row["gone"] = drop(timeline, e)
    if said:
        joined(timeline)


def confirm(timeline: dict, e: dict, by: str) -> None:
    e["conf"], e["data"]["seen_by"] = SEEN.get(e["kind"], 1.0), by
    if e["kind"] != "gap":
        return
    events, at = timeline["events"], (e["start"] + e["end"]) / 2
    e |= {"kind": "cut", "start": at, "end": at, "data": {"seen_by": by}}
    shot = max((s for s in events if s["kind"] == "shot" and s["start"] < at), key=lambda s: s["start"])
    name = next(f"{shot['id']}{letter}" for letter in "bcdefghijklmnopqrstuvwxyz" if all(s["id"] != f"{shot['id']}{letter}" for s in events))
    data = {k: v for k, v in shot["data"].items() if k not in ("setup", "insert")}
    events.insert(events.index(shot) + 1, {**shot, "id": name, "start": at, "data": data})
    shot["end"] = at


def drop(timeline: dict, e: dict) -> list[dict]:
    """Takes an event out, and the shot that began with it. Gives back what is gone: how sure the rest is hangs on all that was measured."""
    events = timeline["events"]
    events.remove(e)
    if e["kind"] not in ("cut", "transition"):
        return [e]
    after = next((s for s in events if s["kind"] == "shot" and e["start"] - 1 <= s["start"] <= e["end"] + 1 and s["start"] > 0), None)
    before = after and next((s for s in events if s["kind"] == "shot" and abs(s["end"] - after["start"]) < 1), None)
    if before and not any(x["kind"] in ("cut", "transition") and x["start"] - 1 <= after["start"] <= x["end"] + 1 for x in events):
        before["end"] = after["end"]
        before["data"]["with"] = [*before["data"].get("with", []), after["id"], *after["data"].get("with", [])]
        before["data"].pop("insert", None)
        events.remove(after)
        return [e, after]
    return [e]


def joined(timeline: dict) -> None:
    """How sound and picture go together, worked out again with the cuts as they are now."""
    import json

    from .cli import plain
    from .core import Event
    from .links import join

    known, source = {e["id"] for e in timeline["events"]}, timeline["source"]
    alone = timeline["sync"].get("unpaired_sounds", [])
    links, sync = join([Event(**e) for e in timeline["events"]], source["duration"], 1000 / source["fps"])
    paired = {link["sound"] for link in links}
    sync["unpaired_sounds"] = [s for s in alone if s in known and s not in paired]
    timeline |= json.loads(json.dumps({"links": links, "sync": sync}, default=plain))
