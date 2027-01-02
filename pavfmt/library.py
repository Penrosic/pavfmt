"""Many videos: their packs made one after another, and a line on each of them."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .brief import FULL, LIMIT, Brief, called, doubt, listed, many
from .pack import Pack, folder_for, typed

VIDEO = "mp4|mov|webm|mkv|gif|avi|m4v|mpg|mpeg|mpe|m2v|vob|mxf|wmv|flv|ts|mts|m2ts|3gp|ogv"
SOUND = "mp3|m4a|wav|flac|ogg|opus|aac|wma|aif|aiff"
RELATIVE = True  # not for an app: nobody knows in which folder it stands
FEW, SOON = 3, 600_000  # new videos, and ms of them, that are measured without a question
LISTED = 40  # of them by name
SHEETS = 10  # pictures an agent takes in at once


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def path(of: Path) -> str:
    """As it can be pasted into a command, from where the reader is."""
    near = of.resolve().as_posix()
    try:
        near = min(near, Path(os.path.relpath(of)).as_posix(), key=len) if RELATIVE else near
    except ValueError:  # another drive
        pass
    return typed(near)


def walk(place: Path) -> tuple[list[Path], list[Path]]:
    """The packs and the videos in a folder and in those below it. Where there is no video, the sound files: beside one they are mostly its parts."""
    packs, videos, sounds = [], [], []
    for here, below, files in os.walk(place):
        if "timeline.json" in files:
            packs.append(Path(here))
            below.clear()
            continue
        below[:] = sorted(d for d in below if not d.startswith(".") and (not d.endswith(".pavfmt") or Path(here, d, "timeline.json").is_file()))
        for found, kinds in ((videos, VIDEO), (sounds, SOUND)):
            found += [Path(here, f) for f in sorted(files) if re.search(rf"\.({kinds})$", f, re.I)]
    return packs, videos or sounds


def shelf(place: Path) -> tuple[list[Pack], list[Path]]:
    """The packs at a place, and the videos there that have none."""
    if not place.is_dir() or (place / "timeline.json").is_file():
        return [Pack.open(str(place))], []
    folders, videos = walk(place)
    packs = []
    for folder in folders:
        try:
            pack = Pack(folder)
        except SystemExit as problem:
            say(str(problem))
            continue
        if pack.replaced:
            say(f"{pack.timeline['source']['file']} has changed since it was measured and is left out. `pavfmt {path(place)}` measures it again.")
            continue
        packs.append(pack)
    good = {p.folder for p in packs}
    bare = [v for v in videos if folder_for(v) not in good]
    if not packs:
        here = place.resolve().name or str(place)
        raise SystemExit(f"Nothing in {here} is measured yet. It has {many(len(bare), 'video')}: `pavfmt {path(place)}` measures them." if bare else f"There is no video in {here}.")
    return packs, bare


def lasts(ms: float) -> str:
    """38 s, 12:40 or 1:02:03."""
    s = round(ms / 1000)
    return f"{s} s" if s < 60 else f"{s // 60}:{s % 60:02}" if s < 3600 else f"{s // 3600}:{s // 60 % 60:02}:{s % 60:02}"


def first(text: str, words: int) -> str:
    row = text.split()
    text = " ".join(row[:words])
    return f"“{text[: 8 * words]}{'…' if len(row) > words or len(text) > 8 * words else ''}”"


def line(pack: Pack, words: int) -> str:
    """What a video is, as far as it is known: what a reader wrote about it, or else what is said and shown."""
    b, noted = Brief(pack.timeline, findings := pack.findings, FULL, 0, pack.timeline["source"]["duration"]), ""
    found = [path(pack.folder), lasts(b.source["duration"])]
    if about := [f["text"] for f in findings if f["target"] == "video"]:
        noted = about[-1]
        found.append(noted)
    names = [called(e["data"]["name"]) for e in b.of("name") if e["data"].get("sure")]
    found += [f"people: {listed(list(dict.fromkeys(names))[:4])}"] if names else []
    titles = sorted((e for e in b.of("text") if e["data"].get("role", "title") == "title" and not doubt(e) and sum(map(str.isalpha, e["data"]["text"])) > 3), key=lambda e: -e["data"].get("height", 0))
    titles = list(dict.fromkeys(e["data"]["text"] for e in titles))[: 1 if noted else 2]
    found += [f"shows {' and '.join(first(t, words) for t in titles)}"] if titles else []
    speech = b.whole_sentences()
    found += [f"begins {first(speech[0]['data']['text'], words // 2 if noted else words)}"] if speech else ["nobody talks"] if "speech" in b.measured else []
    tempos = [f" {e['data']['tempo']:.0f} BPM{doubt(e)}" for e in b.of("music") if e["data"].get("tempo")]
    found += [f"music{tempos[0] if tempos else ''}"] if b.of("music") else []
    seen = len({f["target"] for f in findings} - {"video"})
    return " · ".join(found + ([many(seen, "note")] if seen else []))


def overview(packs: list[Pack], bare: list[Path], place: Path) -> str:
    whole = sum(p.timeline["source"]["duration"] for p in packs)
    new, dead = sorted_out(bare)
    head = f"{many(len(packs), 'video')}, {lasts(whole)} in all" + (f", and {len(new)} not measured yet" if new else "") + (f", and {len(dead)} that cannot be read: {named(dead)}" if dead else "")
    for words in (14, 8, 4):
        rows = [line(p, words) for p in packs]
        if sum(map(len, rows)) < LIMIT:
            break
    while sum(map(len, rows)) > LIMIT:
        rows = rows[: len(rows) * 9 // 10]
    out = [head, "", *rows, ""] + ([f"and {len(packs) - len(rows)} more. Ask for one of the folders below."] if len(rows) < len(packs) else [])
    out.append('Search all of them at once: pavfmt find FOLDER "some words". Read one: open brief.md in its folder.')
    return "\n".join(out + unseen(packs, place))


def unseen(packs: list[Pack], place: Path) -> list[str]:
    """Which videos nobody has described, and how to do it for many at once."""
    blind = [p for p in packs if not p.findings and p.timeline["source"]["width"]]
    if not blind:
        return []
    sheets = [path(p.folder / s["file"]) for p in blind for s in p.timeline.get("pictures", []) if s["kind"] == "sheets" and s.get("part") is None]
    name = blind[0].timeline["source"]["file"]
    of = f"{len(blind)} of {len(packs)} videos have" if len(packs) > 1 else "The video has"
    return [
        f"{of} no notes: what is only to be seen there is not found yet. Look once, and it is found for ever. Open these, several in one step:",
        *sheets[:SHEETS],
        *([f"and {len(sheets) - SHEETS} more, which `pavfmt note {path(place)}` lists when these are done"] if len(sheets) > SHEETS else []),
        "Then save what you saw, all in one command: " + (f'pavfmt note {path(place)} {typed(f"{name} what the video is")} {typed(f"{name} S01-S03 what is seen")} ...' if len(packs) > 1 else f'pavfmt note {path(blind[0].folder)} "what the video is" "S01-S03 what is seen" ...'),
    ]


def sorted_out(bare: list[Path]) -> tuple[list[Path], list[Path]]:
    """Of the videos without a pack those that can be measured, and those that cannot be read. Of very many only the first are opened."""
    dead = {v for v in bare[:50] if length(v) is None}
    return [v for v in bare if v not in dead], [v for v in bare if v in dead]


def named(videos: list[Path]) -> str:
    return listed([path(v) for v in videos[:3]] + [f"{len(videos) - 3} more"] * (len(videos) > 3))


def length(video: Path) -> float | None:
    """ms, 0 when the file does not say, None when it cannot be read: that is told when its turn comes."""
    import av

    try:
        with av.open(str(video)) as box:
            return (box.duration or 0) / 1000
    except (av.FFmpegError, OSError, ValueError):
        return None


def measure(video: Path, out: Path | None, again: bool, quick: bool = False) -> str:
    """Make one pack in a process of its own, so that a file that breaks it takes no other with it. What went wrong, if anything."""
    command = [sys.executable, "-m", __package__, str(video), *(["--out", str(out)] if out else []), *(["--again"] if again else []), *(["--quick"] if quick else [])]
    last = ""
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace") as run:
        for told in run.stderr:
            last = told.strip() or last
            if re.search(r"still at|failed|memory|downloading|could not", told):
                say(f"  {last}")
    return last or "it stopped without a word" if run.returncode else ""


def priced(todo: dict[Path, float | None], folder: Path, quick: bool) -> str:
    """What there is to measure and how long that takes, before anything is done: somebody may have named a folder with all he ever downloaded."""
    rows = [f"{v.relative_to(folder).as_posix()}, {'cannot be read' if ms is None else lasts(ms) if ms else 'of unknown length'}" for v, ms in todo.items()]
    whole = sum(filter(None, todo.values()))
    return "\n".join([
        f"{many(len(todo), 'video')} here {'is' if len(todo) == 1 else 'are'} not measured yet, {lasts(whole)} in all. Measuring {'them' if len(todo) > 1 else 'it'} takes about {lasts((whole * (0.3 if quick else 1.5)) + 30_000 * len(todo))}. Nothing was measured now.",
        *rows[:LISTED],
        *([f"and {len(rows) - LISTED} more"] if len(rows) > LISTED else []),
        f"Only some: name them one by one. All, once the user agrees: pavfmt {path(folder)} --all{' --quick' * quick}" + ("" if quick else ". A first look at all, with cuts and what is said, is much faster: add --quick"),
    ])  # fmt: skip


def make(folder: Path, out: Path | None = None, again: bool = False, quick: bool = False, everything: bool = False) -> str:
    """The packs of all videos in a folder. Those that are there are kept, so it may be stopped and started at any time. Many new ones are only listed, until somebody asks for `everything`."""
    packs, videos = walk(folder)
    if not packs and not videos:
        raise SystemExit(f"There is no video in {path(folder)}.")
    place = {v: out and out / v.parent.relative_to(folder) for v in videos}
    todo = [v for v in videos if again or not Pack.kept(folder_for(v, place[v]), v, quick=quick)]
    lengths = {v: length(v) for v in todo}
    ms = {v: known or 0 for v, known in lengths.items()}
    if not everything and (len(todo) > FEW or sum(ms.values()) > SOON):
        old = {folder_for(v, place[v]) for v in todo}  # packs of videos that are measured again: nothing to show of them
        there = overview(*shelf(out or folder), out or folder) + "\n\n" if len(todo) < len(videos) or any(p not in old for p in packs) else ""
        return there + priced(lengths, folder, quick)
    if todo:
        say(f"{many(len(videos), 'video')}, {len(videos) - len(todo)} done before. {lasts(sum(ms.values()))} of video to measure, which takes {'a part of that' if quick else 'about twice as long'}. Stop and start again at will.")
    wrong, spent, over = [], 0.0, 0.0
    for n, video in enumerate(todo, 1):
        name = video.relative_to(folder).as_posix()
        left = f", about {lasts(spent * sum(ms[v] for v in todo[n - 1 :]) / over)} left" if over else ""
        say(f"[{n} of {len(todo)}] {name}, {lasts(ms[video])}{left}")
        begun = time.time()
        if problem := measure(video, place[video], again, quick):
            wrong.append(f"{name} has no pack: {problem}")
            say(f"  {wrong[-1]}")
        else:
            spent, over = spent + 1000 * (time.time() - begun), over + ms[video]
    return "\n".join([overview(*shelf(out or folder), out or folder), *wrong])
