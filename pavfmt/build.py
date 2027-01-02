"""A starter project that plays the measured edit: a web page.

What was laid over the picture, texts and things that come and move, is taken out of the original and drawn live from the scene.
What is left is the stand-in: a film of the original without them. It still holds what cannot be taken out of pixels, such as
camera moves and joins. The scene describes those too, and the player draws them as soon as a shot gets a picture of its own.
A layer only goes live after it was drawn over the cleaned picture and came out like the original. Otherwise it stays in the film.
"""

from __future__ import annotations

import base64
import io
import json
import re
from html import escape
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image

from .brief import UNSURE, clock, listed, many, named, span, tell
from .standin import Film
from .layers import Layer, Scene, camera_move, move_of
from .notes import inside
from .pack import Pack, typed, write
from .times import when

LONGEST = 180_000  # ms. A page holds its film inside, about 10 MB a minute
PLAYER = Path(__file__).parent / "player"


class Writer:
    """The scene as the player reads it: seconds from the start of the stretch, pixels of the video."""

    def __init__(self, scene: Scene, film: Film):
        self.scene, self.film = scene, film

    def s(self, ms: float) -> float:
        return round((ms - self.scene.start) / 1000, 3)

    def move(self, m: dict) -> dict:
        names = ("x", "y", "scale", "turn")
        rest = (0, 0, 1, 0)
        ends = {side: {name: v for name, v, r in zip(names, (round(float(v), 3) for v in m[side]), rest) if abs(v - r) > 0.004} for side in ("from", "to")}
        return {"start": self.s(m["start"]), "end": self.s(m["end"]), **ends, "ease": m["ease"], **({"at": m["at"]} if "at" in m else {})}

    def shots(self) -> list[dict]:
        rows = []
        for shot in self.scene.shots:
            row = {"id": shot["id"], "start": max(0.0, self.s(shot["start"])), "end": min(self.s(self.scene.end), self.s(shot["end"])), "src": None}
            join = next((e for e in self.scene.of("transition") if abs(e["start"] - shot["start"]) < 1 and not e["data"]["type"].startswith("fade") and shot["start"] > self.scene.start), None)
            if join:
                row["join"] = {"type": join["data"]["type"], **({"way": join["data"]["direction"]} if "direction" in join["data"] else {}), "start": self.s(join["start"]), "end": self.s(join["end"])}
            moves = [camera_move(e) for e in self.scene.cameras if shot["start"] - 1 <= e["start"] < shot["end"] - 1 and made(e)]
            moves = [{"shake": round(m["shake"], 1), "start": self.s(m["start"]), "end": self.s(m["end"])} if "shake" in m else self.move(m) for m in moves if m]
            rows.append(row | ({"camera": moves} if moves else {}))
        return rows

    def veils(self) -> list[dict]:
        rows = []
        for e in self.scene.of("transition", "flash"):
            kind = e["data"].get("type", "flash")
            if kind == "flash" or kind.startswith("fade"):
                colour = e["data"].get("colour") or "black"
                rows.append({"start": self.s(e["start"]), "end": self.s(e["end"]), "colour": colour, "from": float(kind != "fade_out"), "to": float(kind == "fade_out")})
        return rows

    def timing(self, layer: Layer) -> dict:
        ways = {}
        for side, how_ in (("enter", layer.enter), ("exit", layer.exit)):
            seen = layer.start >= self.scene.start - 1 if side == "enter" else layer.end <= self.scene.end + 1
            if how_ and how_["style"] != "cut" and seen:
                ways[side] = {"style": how_["style"], "lasts": round(how_["lasts"] / 1000, 3), **{k: how_[k] for k in ("way", "ease") if k in how_}}
        begin, end = self.scene.start, self.scene.end
        moves = [m for m in layer.moves if m["end"] > begin and m["start"] < end]
        if layer.moves and not moves and any(np.abs(layer.pose(begin) - (0, 0, 1, 0)) > 0.01):  # all its moves lie outside, but they brought it where it is
            moves = [layer.moves[0] | {"start": begin, "end": begin, "from": layer.pose(begin), "to": layer.pose(begin)}]
        moves = [self.move(m) for m in moves]
        return {
            "start": max(0.0, self.s(layer.start)) if layer.start <= self.scene.start else self.s(layer.start),
            "end": self.s(min(layer.end, end)),
            **ways,
            **({"moves": moves} if moves else {}),
            **({"withCamera": True} if layer.camera else {}),
        }

    def texts(self) -> list[dict]:
        rows = []
        for x in (x for x in self.scene.layers if x.text):
            w, d = x.words, x.event["data"]
            row = {"id": x.event["id"], "text": w["text"], "x": round(w["x"], 1), "y": round(w["y"], 1), "size": round(w["size"], 1), "font": w["font"], "weight": w["weight"]}
            row |= {k: w[k] for k in ("slant", "align", "colour") if k in w}
            row |= {k: round(w[k], 2) for k in ("spacing", "leading") if k in w}
            if "outline" in w:
                row["outline"] = [round(w["outline"][0], 1), w["outline"][1]]
            row |= {"ground": w["ground"]} if "ground" in w else {}
            if (x.enter or {}).get("style") != "type" and (words := self.words(w["text"], x.spoken)):
                row["words"] = words
                row |= {"highlight": d["highlight"]} if d.get("highlight") else {}
            rows.append(row | self.timing(x))
        return rows

    def words(self, text: str, told: list[dict]) -> list[list] | None:
        """[time, words] in order, or nothing when they all come at once."""
        if len({round(w["start"]) for w in told}) < 2:
            return None
        found, at = [], 0
        for w in told:
            place = text.find(w["text"], at)
            if place < 0:
                return None
            if found:
                found[-1][1] = text[found[-1][2] : place]
            found.append([max(0.0, self.s(w["start"])), text[place:], place])
            at = place + len(w["text"])
        return [[t, piece] for t, piece, _ in found]

    def things(self, media: dict) -> list[dict]:
        rows = []
        for x in (x for x in self.scene.layers if not x.text):
            picture = io.BytesIO()
            Image.fromarray(x.image).save(picture, "WEBP", quality=92, method=4)
            media[f"{x.event['id']}.webp"] = picture.getvalue()
            rows.append({"id": x.event["id"], "picture": f"{x.event['id']}.webp", "box": [round(v, 1) for v in x.box], **self.timing(x)})
        for e in self.scene.left:
            if e["kind"] == "move" and e["data"].get("colour") and e["start"] < self.scene.end - 1 and e["end"] > self.scene.start + 1:
                layer = Layer(e, e["start"], self.scene.shot_at(e["start"])["end"], list(e["data"]["box_to"]), 0, [move_of(e, e["data"]["box_to"])])
                rows.append({"id": e["id"], "picture": e["data"]["colour"], "box": [round(v, 1) for v in layer.box], **self.timing(layer), "inFilm": True})
        return rows

    def cues(self) -> list[list]:
        """What is heard, for whoever puts another sound under it."""
        rows = [e for e in self.scene.of("effect", "section", "stop", "silence") if e["start"] >= self.scene.start - 1]
        beats = [self.s(e["start"]) for e in self.scene.of("beat") if e["data"].get("down") and e["start"] >= self.scene.start]
        return [[self.s(e["start"]), tell(e).strip(", ")] for e in rows] + ([["first beat of each bar", beats]] if beats else [])


def made(e: dict) -> bool:
    """Is this a move that the edit gives to a picture, and not one of the hand that held the camera?"""
    d = e["data"]
    return e.get("conf", 1) >= UNSURE and (d.get("made_by", "edit") == "edit" or d["made_by"] == "unknown" and d["move"].startswith("zoom"))


def script(scene: dict) -> str:
    """The scene as JavaScript, one thing a line."""

    def value(v) -> str:
        text = json.dumps(v, ensure_ascii=False).replace("</", "<\\/")  # a text on screen must not end the script
        return re.sub(r'(?<=[{,] )"(\w+)":|(?<=\{)"(\w+)":', lambda m: f"{m[1] or m[2]}:", text)

    lines = []
    for key, (says, v) in scene.items():
        lines += [f"  // {line}" for line in says.splitlines()]
        if isinstance(v, list) and v:
            lines += [f"  {key}: [", *(f"    {value(row)}," for row in v), "  ],"]
        else:
            lines.append(f"  {key}: {value(v)},")
    return "{\n" + "\n".join(lines) + "\n}"


def describe(writer: Writer, media: dict) -> dict:
    scene, source = writer.scene, writer.scene.source
    rights = f"Pictures and sound are from {source['file']}. Replace them, unless you have the right to use them."
    return {
        "from": ("Places and sizes are pixels of the original, times are seconds. 0 is this second of the original:", round(scene.start / 1000, 3)),
        "width": ("", scene.size[0]),
        "height": ("", scene.size[1]),
        "fps": ("", source["fps"]),
        "length": ("", round((scene.end - scene.start) / 1000, 3)),
        "rights": ("Shown under the picture.", rights),
        "shots": (
            "`src`: your own picture or film for this shot, such as \"my-shot.mp4\". Without one the stand-in shows it: the original without the texts and things below.\n"
            "`camera` and `join` are in the stand-in already. They are drawn as soon as the shot has a `src`.",
            writer.shots(),
        ),
        "veils": ("Fades and flashes over the whole picture, as dense as `from` and `to` say. In the stand-in already, like `camera`.", writer.veils()),
        "things": (
            "Cut out of the original. `picture`: put your own file here, or a colour for a plain box. `box`: x, y, width, height at rest.\n"
            "`moves`: how far from there, in pixels, `scale` and `turn` in degrees. `inFilm`: it could not be taken out of the stand-in, so this box is only drawn when its shot has a `src`.",
            writer.things(media),
        ),
        "texts": (
            "`x` is the middle of the line, or the side `align` names. `y` is the line the first row of letters stands on. \\n starts a new row. `outline`: width, colour. `ground`: the box behind it.\n"
            "`enter` and `exit`: fade, pop, slide, wipe or type, and how many seconds it `lasts`. `moves` as above. `ease`: linear, in, out or in-out with sine, quad, cubic, quart or expo, overshoot 10 (percent), spring 25 2 (percent, swings).",
            writer.texts(),
        ),
        "cues": ("What is heard and when, for a sound of your own. The player does not use it.", writer.cues()),
        "sound": ("Your own sound, such as \"song.mp3\". Without one the original's is heard.", {"src": None}),
    }


def stills(writer: Writer) -> dict[str, bytes]:
    """Shots that are joined by more than a cut need a picture that holds while the other one comes or goes."""
    film, scene = writer.film, writer.scene
    joins = [e for e in scene.of("transition") if not e["data"]["type"].startswith("fade")]
    wanted, made = {}, {}
    for e in joins:
        for one, two in pairwise(scene.shots):
            if abs(two["start"] - e["start"]) < 1:
                wanted[film.index(max(e["start"] - scene.tick, one["start"]))] = f"{one['id']}-last.webp"
                wanted[film.index(min(e["end"] + 1, two["end"] - 1))] = f"{two['id']}-first.webp"
    for f in film.media.frames(width=film.wide, pick=set(wanted)) if wanted else ():
        picture = io.BytesIO()
        Image.fromarray(film.clean(f.image, f.ms)).save(picture, "WEBP", quality=80)
        made[wanted[f.index]] = picture.getvalue()
    return made


KINDS = {"webp": "image/webp", "mp4": "video/mp4"}


def page(scene: str, media: dict[str, bytes], name: str, rights: str) -> str:
    """One file that holds everything. The pictures come last, so that a reader of the file can stop before them."""
    motion = re.sub(r"^export ", "", (PLAYER / "motion.js").read_text("utf-8"), flags=re.M)
    held = "".join(f'  "{file}": "data:{KINDS[file.rsplit(".", 1)[1]]};base64,{base64.b64encode(raw).decode()}",\n' for file, raw in media.items())
    intro = f"{name}, rebuilt from measurements by pavfmt. All there is to change is in `scene`, just below. {rights}"
    parts = {"title": escape(name), "intro": escape(intro), "scene": scene, "motion": motion, "media": f"{{\n{held}}}"}
    return re.sub(r"\{\{(\w+)\}\}", lambda m: parts[m[1]], (PLAYER / "page.html").read_text("utf-8"))


def free(folder: Path) -> Path:
    """A new folder: somebody may have worked in the last one."""
    for n in (0, *range(2, 1000)):
        try:
            (new := folder.with_name(folder.name + (f"-{n}" if n else ""))).mkdir(parents=True)
            return new
        except FileExistsError:
            continue
    raise SystemExit(f"There are too many projects in {folder.parent}. Delete some.")


def mended(events: list[dict], fixes: list[str]) -> list[dict]:
    """The events with texts put right, each given as read=as it is. Spaces, signs and capitals of what was read do not count."""
    plain = lambda text: re.sub(r"\W", "", text).casefold()
    texts = [e for e in events if e["kind"] == "text"]
    right = {}
    for fix in fixes:
        read, _, should = (part.strip() for part in fix.partition("="))
        hit = [e for e in texts if plain(read) and plain(e["data"]["text"]) == plain(read)]
        if not should or not hit:
            known = ", ".join(dict.fromkeys(f"“{named(e['data']['text'])}”" for e in texts[:40]))
            raise SystemExit(f"--fix {fix}: give the whole text as it was read and as it is, such as \"Sumer sale=Summer sale\". Read were: {known or 'none'}.")
        right |= {e["id"]: should for e in hit}
    return [e | {"data": {k: v for k, v in e["data"].items() if k != "words"} | {"text": right[e["id"]], "read": e["data"]["text"]}} if e["id"] in right else e for e in events]


def build(given: str, stretch: str | None = None, fixes: list[str] = ()) -> str:
    pack = Pack.open(given)
    pack.need_picture("There is nothing to draw on a page. One page for people with all that was measured: pavfmt report FILE")
    pack.timeline = pack.timeline | {"events": mended(pack.timeline["events"], fixes)}
    if "part" in pack.timeline["source"]:
        raise SystemExit(f"{pack.folder} holds only a part of its video. This command needs all of it: pavfmt VIDEO")
    source, media = pack.timeline["source"], pack.media
    start, end = when(stretch) if stretch else (0.0, source["duration"])
    if start >= source["duration"]:
        raise SystemExit(f"{source['file']} is only {clock(source['duration'])} s long. Give a stretch inside it, such as 0-{min(source['duration'] / 1000, 5):.0f}.")
    start, end = inside(pack, start, end)
    if end - start > LONGEST:
        raise SystemExit(f"{(end - start) / 1000:.0f} s are too long for one project. Give a stretch of up to {LONGEST / 1000:.0f} s, such as: pavfmt build PACK 10-40")
    if end - start < 200:
        raise SystemExit("Give a stretch of at least 0.2 s, such as 10-40.")
    start = float(media.times[max(0, int(np.searchsorted(media.times, start + 0.5, side="right")) - 1)])
    scene = Scene(pack, start, end)
    film = Film(scene)
    if odd := {e["data"]["text"] for e in baked(scene) if "read" in e["data"]}:  # its letters are others: without the fix the text may be live
        fitting = [fix for fix in fixes if fix.partition("=")[2].strip() not in odd]
        return build(given, stretch, fitting) + f"\nNot done: {listed([f'“{named(text)}”' for text in sorted(odd)])} stays part of the picture with this --fix too. If these words stand there, they cannot be taken out cleanly and so not be changed here: tell the user. If others stand there, --fix is the wrong way, it is for a text that was misread: the words you want go into `texts` of the page, where the text is live."
    folder = free(pack.folder / "build" / "html")
    film.write(folder / "film.mp4")
    writer = Writer(scene, film)
    held = {"film.mp4": (folder / "film.mp4").read_bytes()} | stills(writer)
    (folder / "film.mp4").unlink()
    told = describe(writer, held)
    text, rights = script(told), told["rights"][1]
    files = {"index.html": page(text, held, Path(source["file"]).stem, rights)}
    for name, content in files.items():
        if isinstance(content, str):
            write(folder / name, content)
        else:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(content)
    return report(folder, scene, told, files)


def baked(scene: Scene) -> list[dict]:
    """The texts that stay in the picture."""
    return [e for e in scene.left if e["kind"] == "text" and e["start"] < scene.end - 1 and e["end"] > scene.start + 1]


def report(folder: Path, scene: Scene, told: dict, files: dict) -> str:
    """What was made, what in it is live, and what the reader should do next."""
    live = [x for x in scene.layers if x.text], [x for x in scene.layers if not x.text]
    stay = baked(scene)
    main = folder / "index.html"
    size = sum(len(content) for content in files.values()) / 1e6
    lines = [f"{main} · {told['length'][1]:.2f} s from {clock(scene.start)}, {scene.size[0]}x{scene.size[1]}, {told['fps'][1]:g} frames a second, {size:.1f} MB"]
    rows = files["index.html"].split("\n")
    first, last = rows.index("const scene = {") + 1, rows.index("};") + 1
    lines.append(f"Read and change only lines {first} to {last}, the `scene`. From line {next(n for n, row in enumerate(rows, 1) if row.startswith('window.ready'))} on the file holds pictures and sound as text: never print them. Without a tool that writes files you can change, cover or redraw nothing in it: say so, and offer nothing of the kind.")
    words = ", ".join(f"“{named(x.words['text'])}”" for x in live[0][:12]) + f" and {len(live[0]) - 12} more" * (len(live[0]) > 12)
    cut = ", ".join(f"{x.event['id']} at {x.box[0]:.0f},{x.box[1]:.0f}, {x.box[2]:.0f}x{x.box[3]:.0f} px" for x in live[1][:6]) + f" and {len(live[1]) - 6} more" * (len(live[1]) > 6)
    lines.append(f"Drawn live, yours to change: {many(len(live[0]), 'text')}{f' ({words})' * bool(words)}, {many(len(live[1]), 'thing')} cut out of the picture with their moves{f' ({cut})' * bool(cut)}.")
    if stay:
        names = ", ".join(f"{named(e['data']['text'])} {span(e)}" for e in stay[:6])
        lines.append(f"Still part of the picture, because they could not be taken out cleanly: {names}{f' and {len(stay) - 6} more' if len(stay) > 6 else ''}.")
        lines.append('If one of them was misread, that may be why: compare them with the picture, and where a letter is wrong build again with --fix "read=as it is".')
    if not live[0] and not live[1]:
        lines.append("So there is hardly anything to change in it. To draw it anew from the measured numbers: pavfmt help rebuild")
    lines.append("The rest is the original as a stand-in. Give a shot a `src` of your own and it is gone. Nobody may publish a copy of what is not theirs: tell the user.")
    lines.append(f"See moments beside the original: pavfmt render {typed(folder)} 1.2 3.4 · make an mp4: pavfmt render {typed(folder)}")
    return "\n".join(lines)
