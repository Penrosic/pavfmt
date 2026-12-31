"""The pavfmt command."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

from . import brief, notes
from .pack import SCHEMA, Pack, describe_source, fingerprint, folder_for, number, tool, write

if TYPE_CHECKING:  # so that `at` and `note` answer at once
    from .core import Event, Job

CHAINS = (("shots", "motion", "text", "people"), ("speech", "music", "sound"))
NEEDS = {"shots": ("scan", "pictures"), "speech": ("mono16", "sound")}  # what a whole chain reads first

HELP = """pavfmt VIDEO [--out DIR] [--again]        make the pack and print its brief
pavfmt at PACK 6.75                       every event at a moment, or in a range such as 6-9
pavfmt at PACK "some words"               every time they are said or shown
pavfmt look PACK 6.75                     a full-size frame; 6.4-7.1 for a sheet of a stretch
            [--every | --fps N]           all frames of the stretch, or N a second
            [--box x,y,w,h]               that part only, from the original pixels
            [--diff]                      with two times, 6.70,6.77: what changed
pavfmt listen PACK 6-9 [--track 2]        the sound as a picture, as text and as a .wav
            at, look and listen take several times at once: look PACK 3.2 6.4-7.1
pavfmt note PACK FILE                     add what you saw to the brief: lines of  target | picture | text

PACK is the .pavfmt folder or the video it was made from. Times are seconds."""


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def run_chain(job: Job, names: tuple[str, ...], saved: Path, mark: str, done: list[str]) -> None:
    """Run analysers in order. One that fails leaves a warning, not a hole in the rest.

    Later analysers may add to events of earlier ones, so each saved state holds everything so far.
    """
    state = {"events": [], "absent": [], "warnings": [], "done": []}

    def restore() -> None:
        from .core import Event

        job.events[:] = [Event(**e) for e in state["events"]]
        job.absent[:], job.warnings[:] = state["absent"], state["warnings"]

    for name in reversed(names):
        file = saved / f"{name}.json"
        if file.is_file() and (kept := json.loads(file.read_text("utf-8")))["mark"] == mark:
            state = kept
            names = names[names.index(name) + 1 :]
            restore()
            say(f"  kept from the last run: {', '.join(brief.STAGES[n] for n in state['done'])}")
            break
    if names and names[0] in NEEDS:
        needed, what = NEEDS[names[0]]
        try:
            getattr(job, needed)
        except Exception as problem:  # said once, not by every stage after another long try
            job.warnings.append(f"The {what} could not be read: {type(problem).__name__}: {problem}"[:300])
            say(f"  the {what} could not be read: {problem}"[:200])
            return
    for name in names:
        begun = time.time()
        try:
            import_module(f".{name}", __package__).run(job)
        except Exception as problem:
            restore()
            job.warnings.append(f"Measuring {brief.STAGES[name]} failed: {type(problem).__name__}: {problem}"[:300])
            state["warnings"] = list(job.warnings)
            say(f"  {brief.STAGES[name]}: failed, {problem}"[:200])
            continue
        now = {"events": [keep(e) for e in job.events], "absent": job.absent, "warnings": job.warnings}
        state = json.loads(json.dumps(now | {"mark": mark, "done": [*state["done"], name]}, default=plain))
        write(saved / f"{name}.json", json.dumps(state))
        say(f"  {brief.STAGES[name]}: {time.time() - begun:.1f} s")
    done += state["done"]


def keep(e: Event) -> dict:
    return {f.name: getattr(e, f.name) for f in fields(e)}


def plain(value):
    """numpy numbers and arrays, as JSON has them."""
    return value.tolist()


def measure(job: Job, video: Path, folder: Path) -> dict:
    """Run every analyser and join the results into one timeline."""
    from .links import join

    say(f"{video.name}: {job.media.duration_ms / 1000:.1f} s, {len(job.media.times)} frames")
    mark, saved, done = f"{SCHEMA} {tool()} {fingerprint(video)}", folder / ".work", []
    tracks = job.media.audio_tracks
    seen = {}
    audio, job.extra = {}, {}
    with ThreadPoolExecutor(1) as pool:
        pictures = pool.submit(run_chain, job, CHAINS[0], saved, mark, done)
        for info in tracks:
            n = info["number"]
            side = type(job)(job.media, job.out, n)
            try:
                samples = side.audio
            except Exception as problem:
                info["measured"] = []
                info["error"] = f"{type(problem).__name__}: {problem}"[:300]
                continue
            if len(tracks) > 1:
                signature = (side.digest, info["end"], info["rate"], info["channels"])
                if signature in seen:
                    info["same_as"] = seen[signature]
                    del side, samples
                    continue
                seen[signature] = n
            info["measured"] = []
            run_chain(side, CHAINS[1], saved / f"audio{n}", mark, info["measured"])
            audio[n] = side
            if n > 1 and job.media.length <= 60_000:
                job.extra[n] = samples.mean(1)
            if n > 1:
                vars(side).pop("audio", None)
                vars(side).pop("mono16", None)
            del samples
        pictures.result()
    if 1 in audio:
        done += tracks[0]["measured"]
        vars(job).update({k: v for k, v in vars(audio[1]).items() if k in ("audio", "mono16")})
    owner = {id(e): n for n, side in audio.items() for e in side.events}
    events = number(job.events + [e for side in audio.values() for e in side.events])
    links, sync = [], {}
    for n in sorted({1, *audio}):
        selected = [e for e in events if owner.get(id(e), n) == n]
        tied, facts = join(selected, job.media.length, job.media.frame_ms)
        links.extend(tied)
        if n == 1:
            sync = facts
        else:
            tracks[n - 1]["sync"] = facts
    for t in tracks:
        n = t["number"]
        if "error" in t:
            job.warnings.append(f"Could not read sound track {n}: {t['error']}")
        if n in audio:
            prefix = f"Track {n}: " if len(tracks) > 1 else ""
            job.warnings.extend(prefix + w for w in audio[n].warnings)
            job.absent.extend(prefix + a for a in audio[n].absent)
    timeline = {
        "version": SCHEMA,
        "source": describe_source(job, folder, sorted(done, key=list(brief.STAGES).index)),
        "events": [e.to_json() | ({"audio": owner[id(e)]} if id(e) in owner else {}) for e in events],
        "links": links,
        "sync": sync,
        "absent": job.absent,
        "warnings": job.warnings,
    }
    if not job.media.has_audio:
        timeline["absent"].append("a sound track")
    timeline = json.loads(json.dumps(timeline, default=plain))
    return finish(timeline, job, folder)


def finish(timeline: dict, job: Job, folder: Path) -> dict:
    """Split a long video and draw the pictures."""
    import numpy as np

    from . import sheets

    begun = time.time()
    if parts := brief.split(timeline):
        timeline["parts"] = parts
    short = job.media.length <= sheets.SHORT
    try:
        samples, rate = (job.audio.mean(1), 48000) if short else (job.mono16, 16000)
    except Exception as problem:
        timeline["warnings"].append(f"No sound picture for track 1: {problem}")
        samples, rate = np.zeros(160, np.float32), 16000
    for kind in ("sheets", "film", "sound", "stills", "parts"):
        shutil.rmtree(folder / kind, ignore_errors=True)
    try:
        timeline["pictures"] = sheets.draw(timeline, job, folder, samples, rate)
    except Exception as problem:  # a brief without pictures is worth more than none
        timeline["pictures"] = []
        timeline["warnings"].append(f"The pictures could not be drawn: {type(problem).__name__}: {problem}"[:300])
    # damage shows only while frames and sound are decoded, so this comes last
    timeline["warnings"] = list(dict.fromkeys([*job.media.warnings, *timeline["warnings"]]))
    say(f"  pictures: {time.time() - begun:.1f} s")
    return timeline


def show(pack: Pack) -> str:
    try:
        return pack.render()
    except PermissionError:  # a pack someone shared read-only
        return (pack.folder / "brief.md").read_text("utf-8")


def make(video: Path, out: Path | None, again: bool) -> str:
    if (video / "timeline.json").is_file():
        return show(Pack(video))
    if not video.is_file():
        raise SystemExit(f"There is no file {video}.")
    folder = folder_for(video, out)
    if (folder / "timeline.json").is_file() and not again and Pack(folder).fits(video):
        return show(Pack(folder))
    if again:
        shutil.rmtree(folder / ".work", ignore_errors=True)
    from .core import Job

    try:
        job = Job(video, folder)
    except (ValueError, OSError) as problem:
        raise SystemExit(f"{video.name} cannot be read as a video: {problem}") from None
    folder.mkdir(parents=True, exist_ok=True)
    text = Pack(folder, measure(job, video, folder)).save()
    shutil.rmtree(folder / ".work", ignore_errors=True)
    say(f"pack: {folder}")
    return text


def closer(args: list[str]) -> str:
    """The commands that work on a finished pack. Each takes several times at once."""
    p = argparse.ArgumentParser(prog="pavfmt", usage=HELP, add_help=False)
    p.add_argument("command")
    p.add_argument("pack")
    p.add_argument("what", nargs="*")
    p.add_argument("--every", action="store_true")
    p.add_argument("--fps", type=float)
    p.add_argument("--box", nargs="+", default=[])
    p.add_argument("--track", type=int, default=1)
    p.add_argument("--diff", action="store_true")
    a = p.parse_args(args)
    # a box may be written with spaces, or stand before the time
    numbers = [n for n in ",".join(a.box).split(",") if n]
    what = numbers[4:] + a.what
    if not what:
        raise SystemExit(f"Say what: pavfmt {a.command} PACK {'FILE' if a.command == 'note' else '6.4-7.1'}")
    if a.command == "note":
        if not Path(what[0]).is_file():
            raise SystemExit(f"There is no file {what[0]}. Write the lines to a file first.")
        return notes.note(Pack.open(a.pack), Path(what[0]))
    pack = Pack.open(a.pack)
    if a.command == "at":
        times = [t for w in what for t in w.split(",") if t]
        return "\n\n".join(notes.at(pack, w) for w in (times if all(map(notes.is_time, times)) else [" ".join(what)]))
    from . import look

    if a.command == "listen":
        return "\n\n".join(look.listen(pack, w, a.track) for w in what)
    try:
        box = [round(float(n)) for n in numbers[:4]]
    except ValueError:
        box = [0]
    if len(box) not in (0, 4):
        raise SystemExit("--box needs four numbers: x,y,width,height.")
    moments = [w for w in what if "-" not in w]
    spans = [w for w in what if "-" in w]
    asked = ([",".join(moments)] if moments else []) + ([" ".join(spans)] if spans else [])
    return "\n".join(look.look(pack, w, box or None, a.every, a.fps, a.diff) for w in asked)


def main(args: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = sys.argv[1:] if args is None else args
    if not args or args[0] in ("-h", "--help", "help"):
        return print(HELP)
    if args[0] == "--version":
        return print(tool())
    try:
        print(closer(args) if args[0] in ("at", "listen", "look", "note") else analyse(args))
    except PermissionError as problem:
        raise SystemExit(f"Cannot write {problem.filename}. Use a folder that can be written: --out DIR for a new pack, or a copy of this one.") from None


def analyse(args: list[str]) -> str:
    p = argparse.ArgumentParser(prog="pavfmt", usage=HELP, add_help=False)
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--again", action="store_true")
    a = p.parse_args(args)
    return make(a.video, a.out, a.again)
