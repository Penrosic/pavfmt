"""The pavfmt command."""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import sys
import threading
import time
from contextlib import contextmanager, suppress
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from . import brief, notes
from .pack import SCHEMA, Pack, Planned, describe_source, folder_for, identity, number, patient, tool, write
from .times import told, when, within

if TYPE_CHECKING:  # so that `at` and `note` answer at once
    from collections.abc import Callable, Iterator

    from .core import Event, Job

NEXT = {"shots": ("motion", "text", "people", "pointer"), "speech": ("music",), "music": ("sound",)}  # analysers that build on another
AHEAD = {"text": "shots", "music": "speech", "sound": "speech"}  # analysers with a part `ahead` that needs no other, begun beside these
QUICK = {"shots": ("glimpse",)}, {"glimpse": "shots"}  # the same two for a quick look, which has "heard" for "speech"
NEEDS = {"heard": ("mono16", "sound"), "shots": ("scan", "pictures"), "speech": ("mono16", "sound")}  # what they all read first

GUIDE = Path(__file__).parent / "guide"  # a page for each job, which an AI reads before it does it
SAME = {"at": "look", "listen": "look", "answer": "note", "export": "captions", "render": "build"}  # commands that share the page of another
HELP = f"""Measures the picture and the sound of a video, so that an AI can read it and look at it.

pavfmt VIDEO [--out DIR] [--again]        make the pack and print its brief
            [--part 30:00-32:00]          only this part of a long video, in a pack of its own, with the times of the whole video
            [--words FILE]                with the user's own words from the start, as `pavfmt words`
            [--sound N]                   from the N-th sound track, where the video has several
            [--quick]                     a first look: cuts, what is said, pictures. Without it later: the rest
pavfmt at PACK 6.75                       every event at a moment, or in a range such as 6-9
pavfmt at PACK "some words"               every time they are said or shown
pavfmt look PACK 6.75                     a full-size frame, three and more on a sheet; 6.4-7.1 for a stretch;
                                          "some words" for the frame while they are said or shown
            [--every | --fps N]           all frames of the stretch, or N a second
            [--box x,y,w,h]               that part only, from the original pixels
            [--diff]                      with two times, 6.70,6.77: what changed
            [--save FOLDER]               each frame as a PNG of its own, full size, for a guide or slides
pavfmt listen PACK 6-9                    the sound as a picture, as text and as a .wav
            at, look and listen take several at once: at PACK 3.2 6.4-7.1 "some words"
pavfmt ask PACK "when is the price said?"  only the few lines of the brief that bear on a question; several questions at once
pavfmt find PACK_OR_FOLDER "some words"   the same in one video or in all of a folder, best first, also misheard or misspelt
            [--kind said|shown|sound|music|person|note|picture] [--by NAME] [--from 1:15] [--to 2:30] [--max N]
            [--image shot.png]            instead of words: when does this picture come
            [--then "bell" --within 30]   only where this comes within so many seconds after it
            without words: a line on each video
pavfmt FOLDER                             the packs of all videos in it, one after another; may be stopped and started again
            [--all]                       many new ones are first listed, with the time it takes: this measures them
pavfmt note PACK "what the video is" "S01 what is seen" "S02-S04 ..." "6.1-7.4 ..."
                                          write down what you saw: in the brief for every later reader, and found by `find`
            a FILE or - instead           the same, one line each
            FOLDER "a.mp4 S01 ..." ...    several videos at once
            nothing instead               what is still to be looked at; P3 for part 3 of a long video
pavfmt answer PACK                        all that is measured but not sure, as one picture that asks for yes or no
            "3 7 yes, rest no" --by YOUR_MODEL  what you saw there: the brief is sure of it from then on, or leaves it out
            "5=KETTLE"                    what a text reads that was misread
pavfmt words PACK FILE ...                the user's own words: a script, subtitles or a list of names give the spelling, and it
                                          says what was not said; or typed: "Kettleby" "lumen fox -> Lumenvox"
pavfmt steps VIDEO [--save FOLDER]        every slide, or state of a screen, once: a full-size PNG of each, and steps.md with what was said and done
            [--save slides.pdf]           all of them in one PDF, a page each
pavfmt compare ORIGINAL COPY              what to change in a copy, causes first, or how two edits differ
            [--show N]                    fault N as a picture: the original above, the copy below. Also 1,3 or all
pavfmt check VIDEO                        before you publish: private things and how to blur them, hangs, stray frames, holes in the sound
            [--save NEW.mp4]              a copy in which what is private is blurred and silent, and nothing else travels along;
                                          --all: also an address in a title, which may be meant to be known
pavfmt export PACK [--out FOLDER]         the cuts as files for Premiere Pro, DaVinci Resolve and Final Cut Pro, with subtitles
    --markers beats texts                 markers only for these: beats, texts, sentences, sounds, joins, speed
pavfmt build PACK [2-7]                   a web page that plays the edit as measured, to start a copy from
            [--fix "read=as it is"]       texts on screen that were misread: only what is right can be drawn
pavfmt render PAGE [1.2 3.4]              that page as an mp4, or moments of it beside the original
pavfmt report PACK                        one page for a person: the video with all that was measured, in one file
pavfmt reframe PACK [--to 9:16]           a vertical version that keeps people and words in the picture: where each shot is cropped; also 1:1, 4:5, 16:9
            [--out FILE.mp4]              and make it. Before its plan was shown: the plan and exit code 3, and the same line once more makes it
            [--now]                       with --out: make it at once, for scripts
            [--set S03=fit S05=640]       another way for a shot
            [--ground black]              what lies under a smaller picture, instead of a blurred copy of it
pavfmt tidy VIDEO                         a talk to a camera without its pauses, "um"s and broken starts: a list of cuts to agree on
            [--also 12.3 14-17.5 "words"] take out these too: a place it asks about, a stretch or words of your own choice
            [--skip 40.2 stutter]         leave these in, by time or by kind; --only filler: nothing but that kind
            [--every "you know" "like"]   and this, wherever it stands by itself
            [--keep 4-19.5 "words" 61-80] a short version: nothing but these stretches, less the slips in them
            [--pause 0.5]                 seconds of a long pause that stay
            [--save NEW.mp4 [--closer]]   make the video; --closer hides the jumps: every second piece of a face a little larger
pavfmt trim VIDEO 0:10-0:45 1:20-end --save NEW.mp4
                                          only these stretches, and nothing else changed
            --without 1:00-1:30           all but these
pavfmt captions VIDEO [--as srt|vtt|ass]  what is said as captions
            --as txt                      the transcript, to read: times, who speaks
            [--fix "Joan Doe=Joanne Dow"] as heard=as it should be, everywhere
            [--save NEW.mp4]              the video with them in the picture, word by word lit up
            [--look words|plain|box]      few large words at a time; white alone; on a dark box
            [--place middle|top]          not at the bottom
            [--track]                     not drawn: a track to switch on and off
            [--part 0:45-1:20]            only these, with times from 0 on
            [--from MINE.de.srt]          these captions, such as a translation
            [--names]                     who speaks, where somebody else begins
pavfmt talk VIDEO                         how somebody talks, in numbers: pace, pauses, fillers, melody, questions
pavfmt chapters VIDEO                     where something new may begin, to choose chapters from; the titles are yours
            "0:00 Why roots matter" ...   these chapters: checked, and written for video platforms and players
            [--save NEW.mp4]              and into a copy of the video
pavfmt style PACK PACK ...                what several videos have in common and others do not: habits, numbers, ranges; or a FOLDER
            [--check PACK]                does one more video fit in, and where does it leave that style
pavfmt mcp setup                          how to give all this to an AI app without a shell
pavfmt mcp video_read VIDEO [CALLS.json]  for programs: answers GPT's own tool `video_read` from this computer, JSON in, JSON out
            [--for=gemini|claude|chat]    the same for other models; without a video the tool to offer them

pavfmt help NAME                          how to do a whole job well, for an AI: NAME is one of
            {", ".join(sorted(page.stem for page in GUIDE.glob("*.md")))}
pavfmt describe VIDEO                     that page and then the brief; breakdown, log and rebuild the same way, quick with --quick

pavfmt --version                          which version this is

PACK is the .pavfmt folder or the video: a new video is measured first. Times are seconds, or minutes:seconds such as 1:15."""


def written(command: str) -> str:
    """How one command is written, as it stands in the help. Nothing when there is none of that name."""
    return "\n".join(re.findall(rf"^pavfmt {re.escape(command)} .*(?:\n .*)*", HELP, re.M))


class Asked(argparse.ArgumentParser):
    """Says what is wrong with a command, and then how this one is written instead of all there is."""

    def __init__(self, command: str = "VIDEO"):
        super().__init__(prog="pavfmt", add_help=False)
        self.command = command

    def error(self, message: str) -> NoReturn:
        plain = message.removeprefix("argument ").replace("the following arguments are required", "Missing").replace("unrecognized arguments", "Not understood")
        raise SystemExit(f"{plain}\n{written(self.command)}")


FIRST = 120_000  # ms: a longer video gets the brief of a quick look on the way, which costs the full run next to nothing
QUIET = 30.0  # s without a word before the first sign of life
PROBLEMS = "problems.txt"
at_work: set[str] = set()  # the stages that are running


starved: list[str] = []  # the analysers for which memory was short


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


@contextmanager
def signs_of_life() -> Iterator[None]:
    """Says what is being worked on, after half a minute and then each time after twice as long, so that nobody takes a long silence for a standstill."""
    over, begun = threading.Event(), time.time()

    def tell() -> None:
        wait = QUIET
        while not over.wait(wait):
            say(f"  {time.time() - begun:.0f} s: still at {', '.join(sorted(at_work)) or 'putting it together'}")
            wait = min(2 * wait, 300)

    threading.Thread(target=tell, daemon=True).start()
    try:
        yield
    finally:
        over.set()


def run_all(job: Job, names: tuple[str, ...], saved: Path, mark: str, done: list[str], after: dict | None = None) -> None:
    """Run all analysers, and those for which memory was short once more, one at a time, when the others have given theirs back."""
    import copy

    before = copy.deepcopy(job.events), list(job.absent), list(job.warnings)
    starved.clear()
    after = NEXT if after is None else after
    run(job, names, saved, mark, done, after)
    if starved:
        say("  memory was short: the rest once more, one at a time")
        for name in starved:
            for later in after.get(name, ()):  # they worked without what it finds
                for lost in (later, *after.get(later, ())):
                    (saved / f"{lost}.json").unlink(missing_ok=True)
        job.events, job.absent, job.warnings = before
        done.clear()
        job.alone = True
        run(job, names, saved, mark, done, after)


def run(job: Job, names: tuple[str, ...], saved: Path, mark: str, done: list[str], after: dict | None = None) -> None:
    """Run analysers side by side, each followed by those that build on it (`after`), and add all they find to `job`.

    Each works on its own copy of the events so far, which it may add to but not take from.
    """
    import copy
    from concurrent.futures import ThreadPoolExecutor

    after = NEXT if after is None else after
    sides = []
    for _ in names:
        side = copy.copy(job)
        side.events, side.absent, side.warnings = copy.deepcopy(job.events), [], []
        sides.append(side)

    def follow(side: Job, name: str) -> None:
        at_work.add(brief.WORK[name])
        try:
            went_well = run_one(side, name, saved, mark, done)
        finally:
            at_work.discard(brief.WORK[name])
        if went_well and name in after:
            run(side, after[name], saved, mark, done, after)

    with ThreadPoolExecutor(1 if job.alone else len(names)) as pool:
        list(pool.map(follow, sides, names))
    known = len(job.events)
    for side in sides:
        for e, seen in zip(job.events[:known], side.events):
            e.data |= seen.data
        job.events += side.events[known:]
        job.absent += side.absent
        job.warnings += side.warnings


def stoppable(work: Callable[[], dict]) -> dict:
    """What `work` gives. It runs aside, so that Ctrl+C ends all of it at once: a thread that waits for its stages does not hear the key, and then throws away what they made."""
    from concurrent.futures import ThreadPoolExecutor, wait

    with ThreadPoolExecutor(1) as aside:
        doing = aside.submit(work)
        try:
            while not wait([doing], 0.5).done:
                pass
        except KeyboardInterrupt:
            os.write(2, b"\nStopped. Finished steps are kept: the same command goes on from there.\n")
            os._exit(130)
        return doing.result()


def remember(work: Path) -> None:
    """Where something has just gone wrong, with file and line, for whoever mends it. A warning has no room for that."""
    import traceback

    with suppress(OSError):
        work.mkdir(parents=True, exist_ok=True)
        with (work / PROBLEMS).open("a", encoding="utf-8") as f:
            f.write(traceback.format_exc() + "\n")


def starving(problem: BaseException | None) -> bool:
    """Whether something failed because memory was short. Every library has words of its own for it."""
    said = re.search(r"bad.alloc|[Ii]nsufficient memory|[Ff]ailed to allocate|[Uu]nable to allocate|can't start new thread", str(problem))
    return bool(problem) and (isinstance(problem, MemoryError) or bool(said) or starving(problem.__cause__))


def run_one(job: Job, name: str, saved: Path, mark: str, done: list[str]) -> bool:
    """Run one analyser, or take what it found in a run that was cut off. One that fails leaves a warning, not a hole in the rest.

    False when what it reads cannot be read, so that those that build on it do not try for long again.
    """
    import copy

    from .core import Event

    file = saved / f"{name}.json"
    if file.is_file() and (kept := json.loads(file.read_text("utf-8")))["mark"] == mark:
        job.events, job.absent, job.warnings = [Event(**e) for e in kept["events"]], kept["absent"], kept["warnings"]
        done.append(name)
        say(f"  {brief.WORK[name]}: kept from the last run")
        return True
    needed, what = NEEDS.get(name, (None, None))
    try:
        needed and getattr(job, needed)
    except Exception as problem:
        job.warnings.append(f"The {what} could not be read: {type(problem).__name__}: {problem}"[:300])
        say(f"  the {what} could not be read: {problem}"[:200])
        remember(saved)
        if starving(problem):
            starved.append(name)
        return False
    begun, before = time.time(), copy.deepcopy(job.events)
    try:
        import_module(f".{name}", __package__).run(job)
    except Exception as problem:
        from .models import Missing

        if isinstance(problem, Missing):  # what needs no model stands
            job.warnings.append(f"Measuring {brief.WORK[name]} stopped: {problem}.")
        else:
            remember(saved)
            job.events, job.absent = before, []
            job.warnings = [f"Measuring {brief.WORK[name]} failed: {type(problem).__name__}: {problem}"[:300]]
        say(f"  {brief.WORK[name]}: failed, {problem}"[:200])
        if starving(problem):
            starved.append(name)
        return True
    found = {"mark": mark, "events": [keep(e) for e in job.events], "absent": job.absent, "warnings": job.warnings}
    try:
        write(file, json.dumps(found, default=plain))
    except OSError as problem:
        say(f"  this would be measured again if the run were cut off, it cannot be saved: {problem}")
    done.append(name)
    say(f"  {brief.WORK[name]}: {time.time() - begun:.1f} s")
    return True


def keep(e: Event) -> dict:
    return dict(vars(e))


def plain(value):
    """numpy numbers and arrays, as JSON has them."""
    return value.tolist()


def measure(job: Job, video: Path, folder: Path, quick: bool = False) -> dict:
    """Run every analyser, or the few of a quick look, and join the results into one timeline."""
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    from .links import join
    from .models import refused
    from .things import sift, soften, tint

    # a thread waits this long to go on after every call into cv2 or numpy while another works in Python: with the usual 5 ms small pictures take 70 times longer
    sys.setswitchinterval(0.0002)
    refused.clear()
    cv2.setNumThreads(1)  # analysers work on several pictures at once, which is faster than several threads on one
    say(f"{video.name}: {job.media.duration_ms / 1000:.1f} s, {f'{len(job.media.times)} frames' if job.media.has_picture else 'sound only'}")
    mark, saved, done = f"{SCHEMA} {tool()} {job.once(identity)['id']} {job.media.track}", folder / ".work", []
    names = tuple(name for name, there in (("shots", job.media.has_picture), ("speech", job.media.has_audio)) if there)
    after, ahead = NEXT, AHEAD
    if quick:
        names, (after, ahead) = tuple("heard" if name == "speech" else name for name in names), QUICK
    job.media.threads = 4
    with ThreadPoolExecutor(len(ahead)) as early:
        for name, beside in ahead.items():
            if beside in names and not (saved / f"{name}.json").is_file():
                early.submit(lambda name=name: job.once(import_module(f".{name}", __package__).ahead))  # what fails here fails again in its stage, which says so
        run_all(job, names, saved, mark, done, after)
    from . import captions, finish as shots_made, names as called, pointer, script, text  # not before the pictures are being read: text loads a lot

    if quick:
        import_module(".glimpse", __package__).captions(job)
    unread = any(w.startswith("The pictures could not be read") for w in job.warnings)
    for what, step in (("Taking the words that were given", script.run),) if quick else (
        ("Telling moving texts from other things", text.explain),
        ("Telling captions by what is being said", text.voiced),
        ("Taking misheard words from the captions", captions.run),
        ("Measuring how the shots were made and how it ends", shots_made.run),
        ("Telling the texts of drawn shots", text.drawn),
        ("Telling what the mouse pointer clicked", pointer.clicks),
        ("Leaving out what only the camera or the light did", sift),
        ("Telling a blur from a fade", soften),
        ("Telling who is who", called.run),
        ("Taking the words that were given", script.run),
    )[0 if job.media.has_picture and not unread else -2 :]:
        try:
            step(job)
        except Exception as problem:  # the rest stands without it
            remember(saved)
            job.warnings.append(f"{what} failed: {type(problem).__name__}: {problem}"[:300])
    only_part = job.media is not job.media.whole
    if only_part:
        job.media.keep(job)
    events = number(job.events)
    if "shots" in done:
        tint(events, job.scan, (job.media.width, job.media.height))
    if any("could not be fetched" in w for w in job.warnings):
        job.warnings.append("What is missing is measured by `pavfmt VIDEO --again`, once huggingface.co can be reached.")
    start, end = job.media.part
    links, sync = ([], {}) if quick else join(events, end - start, job.media.frame_ms, job.scan if "shots" in done else None)
    if only_part:
        job.media.settle(events)
    timeline = {
        "version": SCHEMA,
        "source": describe_source(job, folder, sorted(done, key=list(brief.WORK).index)) | ({"quick": True} if quick else {}),
        "events": [e.to_json() for e in events],
        "links": links,
        "sync": sync,
        "absent": job.absent,
        "warnings": job.warnings,
    }
    if job.words:
        timeline["words"] = job.words
    if not job.media.has_audio:
        timeline["absent"].append("a sound track")
    timeline = json.loads(json.dumps(timeline, default=plain))
    return finish(timeline, job, folder)


def finish(timeline: dict, job: Job, folder: Path) -> dict:
    """Split a long video and draw the pictures."""
    import shutil

    from . import alike, sheets
    from .flicker import flicker
    from .hangs import hangs

    begun = time.time()
    if not job.media.has_picture:
        parts = brief.split(timeline)
        return timeline | {"pictures": [], "warnings": list(dict.fromkeys([*job.media.warnings, *timeline["warnings"]]))} | ({"parts": parts} if parts else {})
    job.media.threads = 8  # nothing else runs by now
    if parts := brief.split(timeline):
        timeline["parts"] = parts
    start, end = job.media.part
    new = folder / ".new"  # somebody may be reading the pictures of an earlier look
    shutil.rmtree(new, ignore_errors=True)
    try:
        try:
            timeline["pictures"] = sheets.draw(timeline, job, new)
        except Exception as problem:
            if not starving(problem):
                raise
            say("  memory was short: the pictures once more")
            job.media.threads = 1  # every thread of the decoder holds a few frames
            timeline["pictures"] = sheets.draw(timeline, job, new)
    except Exception as problem:  # a brief without pictures is worth more than none
        remember(folder / ".work")
        timeline["pictures"] = []
        why = f"{type(problem).__name__}: {problem}"[:250]
        if not any(why in w for w in timeline["warnings"]):  # what could not be read cannot be drawn, and that has been said
            timeline["warnings"].append(f"The pictures could not be drawn: {why}")
    try:
        timeline["hangs"] = hangs(job.scan, brief.shots_of(timeline), [e for e in timeline["events"] if e["kind"] == "flash"])
        timeline["flicker"] = flicker(job.scan)
    except Exception as problem:  # `check` says that nobody looked for them
        remember(folder / ".work")
        if not any(str(problem) in w for w in timeline["warnings"]):
            timeline["warnings"].append(f"Hangs and flashing were not looked for: {type(problem).__name__}: {problem}"[:300])
    if timeline["pictures"]:
        alike.keep(new, job.scan.ms, job.scan.luma, start, end)
    if held := put_in_place(new, folder):
        timeline["pictures"] = [p for p in timeline["pictures"] if p["file"] not in held]
        timeline["warnings"].append(f"{brief.listed(held)} could not be replaced, because another program has {'it' if len(held) == 1 else 'them'} open: what stands there is from an earlier measurement. Close it and run `pavfmt VIDEO --again`.")
    # damage shows only while frames and sound are decoded, so this comes last
    timeline["warnings"] = list(dict.fromkeys([*job.media.warnings, *timeline["warnings"]]))
    say(f"  pictures: {time.time() - begun:.1f} s")
    return timeline


def put_in_place(new: Path, folder: Path) -> list[str]:
    """New pictures take the place of those of an earlier look. Names the old ones that stayed: on Windows a file that another program has open can be neither replaced nor deleted."""
    import shutil

    files = lambda place: {f.relative_to(place) for f in place.rglob("*") if f.is_file()}
    kinds = [folder / kind for kind in ("sheets", "film", "sound", "stills", "parts")]
    fresh, again = files(new), patient()
    left = [*fresh, *({f.relative_to(folder) for kind in kinds for f in kind.rglob("*") if f.is_file()} - fresh)]
    while left:
        todo, left = left, []
        for name in todo:
            try:
                if name in fresh:
                    (folder / name).parent.mkdir(parents=True, exist_ok=True)
                    os.replace(new / name, folder / name)
                else:
                    (folder / name).unlink(missing_ok=True)
            except OSError:
                left.append(name)
        if left and not next(again):
            break
    shutil.rmtree(new, ignore_errors=True)
    for kind in kinds:
        with suppress(OSError):  # not empty
            kind.rmdir()
    return sorted(name.as_posix() for name in left if name.suffix != ".md")  # those are written again with the brief


def show(pack: Pack, part: tuple[float, float] | None = None, words: list[str] | None = None) -> str:
    """Its brief, or that of one `part` of it, after putting right the `words` that were given."""
    if words:
        from . import script

        script.words(pack, words)
    source = pack.timeline["source"]
    only = within(*part, source["duration"]) if part and "part" not in source else None
    if part:
        say(f"Measured before. pack: {pack.folder}")
    if only:
        return brief.render(pack.timeline, pack.findings, only=only)
    try:
        return pack.render()
    except PermissionError:  # a pack someone shared read-only
        return (pack.folder / "brief.md").read_text("utf-8")


def make(video: Path, out: Path | None, again: bool, track: int | None = None, part: tuple[float, float] | None = None, words: list[str] | None = None, quick: bool = False) -> str:
    if (video / "timeline.json").is_file():
        pack = Pack.open(str(video))
        source = pack.timeline["source"]
        if not again and track in (None, source.get("track", 1)):
            return show(pack, part, words)
        if not pack.places:
            raise SystemExit(pack.gone)
        video, out, part = pack.places[0], pack.folder.parent, part or (tuple(source["part"]) if "part" in source else None)
    if not video.is_file():
        link = " pavfmt reads files, not links: fetch the video first." if re.match(r"https?:", str(video)) else ""
        raise SystemExit(f"There is no file {video}.{link}")
    whole, folder = folder_for(video, out), folder_for(video, out, part)
    there = lambda: Pack.kept(whole, video, track, quick) or Pack.kept(folder, video, track, quick)
    if not again and (kept := there()):
        return show(kept, part, words)
    with turn(folder) as mine:
        waited = False
        while not mine():
            if not waited:
                say(f"Another command is measuring {video.name}. Its answer will do for this one too, so this one waits.")
            waited = True
            time.sleep(0.5)
            if not again and (kept := there()):
                break
        if waited and (kept := there()):
            return show(kept, part, words)
        return fresh(video, folder, again, track, part, words, quick)


@contextmanager
def turn(folder: Path) -> Iterator[Callable[[], bool]]:
    """Asks whether it is this command's turn to measure into a folder. The system gives the turn back when a command ends, in whatever way."""
    import tempfile
    from hashlib import sha256

    with open(Path(tempfile.gettempdir(), f"pavfmt-{sha256(str(folder.resolve()).encode()).hexdigest()[:16]}"), "ab") as sign:

        def mine() -> bool:
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(sign.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(sign, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return False
            return True

        yield mine


def fresh(video: Path, folder: Path, again: bool, track: int | None, part: tuple[float, float] | None, words: list[str] | None, quick: bool) -> str:
    """Measure a video into its folder."""
    import shutil

    if again:
        shutil.rmtree(folder / ".work", ignore_errors=True)
    from . import models
    from .core import Job

    try:
        job = Job(video, folder, track, part)
    except (ValueError, OSError) as problem:
        raise SystemExit(f"{video.name} cannot be read as a video: {problem}") from None
    surely = {"picture": job.media.has_picture, "faces": job.media.has_picture and not quick, "sound": job.media.has_audio}
    models.announce(*(kind for kind, loads in surely.items() if loads))
    folder.mkdir(parents=True, exist_ok=True)
    said = put_aside(folder, job)
    if words:
        from . import script

        script.save(folder, words)
    with signs_of_life():
        if not quick and not part and job.media.duration_ms > FIRST and not Pack.kept(folder, video, track, quick=True):
            first = Pack(folder, stoppable(lambda: measure(job, video, folder, quick=True))).save()
            say("\n".join(line for line in first.splitlines() if line.startswith("Counted: ")))
            say(f"A first brief with all that is said, and sheets, are in {folder}: read brief.md there while the rest is measured.")
            job.events, job.absent, job.warnings = [], [], list(job.media.warnings)
        pack = Pack(folder, stoppable(lambda: measure(job, video, folder, quick)))
        if said:
            from . import doubts

            doubts.again(pack.timeline, said)
        text = pack.save()
    problems = folder / PROBLEMS
    problems.unlink(missing_ok=True)
    with suppress(OSError):
        (folder / ".work" / PROBLEMS).replace(problems)
        say(f"Where something went wrong stands in {problems}")
    if not quick:  # else the full run goes on from there
        shutil.rmtree(folder / ".work", ignore_errors=True)
    say(f"pack: {folder}")
    return text


def put_aside(folder: Path, job: Job) -> list[dict]:
    """What was noted about another video that stood here under this name is kept, but not told of the new one. Gives back what readers said to the doubts of this one."""
    told, aside = folder / "findings.jsonl", folder / "findings.before.jsonl"
    try:
        pack = Pack(folder)
        same, said = pack.of(job.media.whole.path), pack.timeline.get("answers", [])
    except SystemExit:
        same, said = True, []
    if told.is_file() and not same:
        with aside.open("ab") as f:
            f.write(told.read_bytes())
        told.unlink()
    if aside.is_file() and not told.is_file():
        job.media.note(f"What was noted about an earlier version of this video is not told here. It is kept in {aside.name}.")
    return said if same else []


def closer(args: list[str]) -> str:
    """The commands that work on a finished pack. Each takes several times at once."""
    p = Asked(args[0])
    p.add_argument("command")
    p.add_argument("pack")
    p.add_argument("what", nargs="*")
    p.add_argument("--every", action="store_true")
    p.add_argument("--fps", type=float)
    p.add_argument("--box", nargs="+", default=[])
    p.add_argument("--diff", action="store_true")
    p.add_argument("--save", type=Path)
    a = p.parse_intermixed_args(args)
    if a.command != "look" and (idle := [name for name, given in (("--every", a.every), ("--fps", a.fps is not None), ("--box", a.box), ("--diff", a.diff)) if given]):
        raise SystemExit(f"{idle[0]} goes with look:\n{written('look')}")
    if a.save and (a.command != "look" or a.diff):
        raise SystemExit("--save goes with look, and not with --diff: pavfmt look PACK 1.75 4.3 --save FOLDER")
    # a box may be written with spaces, or stand before the time
    numbers = [n for n in ",".join(a.box).split(",") if n]
    what = [w for w in numbers[4:] + a.what if w.strip(" ,")]
    if a.command == "note" and Path(a.pack).is_dir() and not (Path(a.pack) / "timeline.json").is_file():
        return notes.shared(Path(a.pack), what)
    if a.command == "note" and (not what or re.fullmatch(r"P\d+", what[0])):
        return notes.open_items(Pack.open(a.pack), f"{what[0]}W" if what else "")
    if not what:
        raise SystemExit(f"Say what: pavfmt {a.command} PACK 6.4-7.1")
    if a.command == "note":
        return notes.note(Pack.open(a.pack), what)
    pack = closest(Pack.open(a.pack), what)
    if a.command == "at":
        more = ["This was a quick look: movement, people, beats, sound effects and many texts are not measured yet. `pavfmt VIDEO` measures them."] * pack.quick
        return "\n\n".join([*(notes.at(pack, w) for w in notes.asked(pack, what)), *more])
    from . import look

    if a.command == "listen":
        return "\n\n".join(look.listen(pack, w) for w in notes.moments(pack, what, spans=True, around=500))
    try:
        box = [round(float(n)) for n in numbers[:4]]
    except (ValueError, OverflowError):
        box = [0]
    if len(box) not in (0, 4) or min(box[2:], default=1) < 1:
        raise SystemExit("--box needs four numbers: x,y,width,height. Width and height are at least 1.")
    if a.fps is not None and not 0 < a.fps <= 1000:
        raise SystemExit("--fps needs a number of frames a second, such as 10.")
    what = notes.moments(pack, what, spans=a.every or bool(a.fps))
    if a.save:
        return look.saved(pack, what, a.save, box or None, a.every, a.fps)
    moments = [w for w in what if "-" not in w]
    spans = [w for w in what if "-" in w]
    asked = ([",".join(moments)] if moments else []) + ([" ".join(spans)] if spans else [])
    return "\n".join(look.look(pack, w, box or None, a.every, a.fps, a.diff) for w in asked)


def settled(args: list[str]) -> str:
    """The doubts of a pack as one picture, or a reader's answers to them."""
    p = Asked(args[0])
    p.add_argument("command")
    p.add_argument("pack")
    p.add_argument("said", nargs="*")
    p.add_argument("--by", default="")
    a = p.parse_intermixed_args(args)
    from . import doubts

    pack = Pack.open(a.pack)
    return doubts.answer(pack, a.said, a.by) if a.said else doubts.ask(pack)


def closest(pack: Pack, what: list[str]) -> Pack:
    """After a quick look: the part that was measured in full, where it holds all that is asked for."""
    import glob

    from .times import read

    source = pack.timeline["source"]
    times = [read(w, source["duration"]) for w in what]
    if pack.quick and "part" not in source and all(times):
        for folder in sorted(pack.folder.parent.glob(f"{glob.escape(source['file'])}.part-*.pavfmt")):
            part = Pack(folder)
            start, end = part.timeline["source"]["part"]
            if not part.replaced and start <= min(a for a, _ in times) and max(b for _, b in times) < end:
                return part
    return pack


def given(args: list[str]) -> str:
    """The user's own words for a finished pack."""
    if len(args) < 2:
        raise SystemExit("Say which: pavfmt words PACK script.txt")
    from .script import words

    return words(Pack.open(args[1]), args[2:])


def asked(args: list[str]) -> str:
    """Questions about a video, in quotes or, when there is only one, without."""
    if len(args) < 3:
        raise SystemExit(f"Ask something.\n{written('ask')}")
    from .ask import ask

    questions = args[2:] if any(" " in a for a in args[2:]) else [" ".join(args[2:])]
    pack = Pack.open(args[1])
    told = [ask(pack, question) for question in questions]
    return told[0] if len(told) == 1 else "\n\n".join(f"{question}\n{lines}" for question, lines in zip(questions, told))


def refuse_parts(*packs: Pack) -> None:
    """A part has no length, habits or end that could be compared with those of whole videos."""
    for pack in packs:
        if part := pack.timeline["source"].get("part"):
            raise SystemExit(f"{pack.folder} holds only {' to '.join(map(told, part))} of its video. This command needs all of it: pavfmt VIDEO")


def complete(given: str) -> str:
    """This pack, or after a quick look the whole one, measured now."""
    pack = Pack.open(given)
    if not pack.quick:
        return given
    say(f"{pack.folder.name} comes from a quick look. Measuring the rest first.")
    if not pack.places:
        raise SystemExit(pack.gone)
    source, beside = pack.timeline["source"], pack.folder.parent
    video, part = pack.places[0].resolve(), tuple(source["part"]) if "part" in source else None
    make(video, beside, False, source.get("track"), part)
    return str(folder_for(video, beside, part))


def whole(args: list[str]) -> str:
    """The commands that take packs as they are."""
    p = Asked(args[0])
    p.add_argument("command")
    p.add_argument("packs", nargs="+")
    p.add_argument("--out" if args[0] == "export" else "--check", type=Path if args[0] == "export" else str)
    if args[0] == "export":
        from .export import CHOICE, export

        p.add_argument("--markers", nargs="+", action="extend", choices=tuple(CHOICE), default=[])
    a = p.parse_args(args)
    if a.command == "style":
        from .style import style, unfolded

        a.packs = unfolded(a.packs)
        refuse_parts(*(Pack.open(given) for given in [*a.packs, *([a.check] if a.check else [])]))
        return style(list(map(complete, a.packs)), a.check and complete(a.check))
    return "\n\n".join(export(complete(pack), a.out, a.markers) for pack in a.packs)


def spoken(args: list[str]) -> str:
    """The commands for people who talk in a video."""
    p = Asked(args[0])
    p.add_argument("command")
    p.add_argument("video")
    if args[0] == "captions":
        from .subtitles import LOOKS, PLACES, save

        p.add_argument("--as", dest="kind", choices=("srt", "vtt", "ass", "txt"))
        p.add_argument("--fix", nargs="+", action="extend", default=[])
        p.add_argument("--look", choices=LOOKS)
        p.add_argument("--from", type=Path, dest="own")
        p.add_argument("--track", action="store_true")
        p.add_argument("--place", choices=tuple(PLACES), default="bottom")
        p.add_argument("--names", action="store_true")
        p.add_argument("--part")
        p.add_argument("--save", type=Path)
        a = p.parse_args(args)

        at_work.add(f"writing {a.save or 'captions'}")
        with signs_of_life():
            return save(Pack.open(a.video, measure=not a.own), a.kind, a.fix, a.save, a.look, a.place, a.names, when(a.part) if a.part else None, a.own, a.track)
    if args[0] == "trim":
        from .trim import trim

        p.add_argument("stays", nargs="*")
        p.add_argument("--without", nargs="+", action="extend", default=[])
        p.add_argument("--save", type=Path, required=True)
        a = p.parse_intermixed_args(args)
        pack = Pack.open(a.video, measure=False)
        at_work.add(f"writing {a.save}")
        with signs_of_life():
            return trim(pack, a.stays, a.without, a.save)
    if args[0] == "chapters":
        from .chapters import already, chapters, titled

        p.add_argument("titles", nargs="*")
        p.add_argument("--save", type=Path)
        a = p.parse_intermixed_args(args)
        pack = Pack.open(a.video)
        refuse_parts(pack)
        if a.titles:
            return titled(pack, a.titles, a.save)
        return already(pack) + chapters(pack.timeline) or f"{pack.timeline['source']['file']} is too short: video platforms take three chapters or more, each 10 s or longer."
    if args[0] == "talk":
        from .talk import talk

        return talk(Pack.open(complete(p.parse_args(args).video)).timeline)
    for name in ("--also", "--skip", "--only", "--every", "--keep"):
        p.add_argument(name, nargs="+", action="extend", default=[])
    p.add_argument("--pause", type=float, default=0.5)
    p.add_argument("--closer", action="store_true")
    p.add_argument("--save", type=Path)
    a = p.parse_args(args)
    from .tidy import tidy

    at_work.add(f"writing {a.save}" if a.save else "looking for what can go")
    with signs_of_life():
        pack = Pack.open(complete(a.video))
        refuse_parts(pack)
        return tidy(pack, a.pause, *([part for g in given for part in re.split(",(?! )", g) if part] for given in (a.only, a.skip, a.also)), a.save, a.closer, a.every, a.keep)


def once_each(args: list[str]) -> str:
    """Slides and screens as pictures with their words."""
    p = Asked(args[0])
    p.add_argument("command")
    p.add_argument("pack")
    p.add_argument("--save", type=Path)
    a = p.parse_intermixed_args(args)
    from .steps import steps

    pack = Pack.open(a.pack)
    paper = a.save if a.save and a.save.suffix.lower() == ".pdf" else None
    return steps(pack, a.save if a.save and not paper else pack.folder / "steps", paper)


def ready(given: str) -> Pack:
    """The pack of a video, measured first if there is none or the video has changed. A pack that is there stays as it is."""
    video, folder = Path(given), folder_for(Path(given))
    if video.is_file() and not Pack.kept(folder, video):
        make(video, None, False)
    return Pack.open(complete(given))


def finished(args: list[str]) -> str:
    """The commands that judge or show finished videos."""
    command, *given = args
    p = Asked(args[0])
    p.add_argument("videos", nargs="*")
    if command == "compare":
        p.add_argument("--show", nargs="+", default=[])
    if command == "check":
        p.add_argument("--save", type=Path)
        p.add_argument("--all", action="store_true")
    a = p.parse_intermixed_args(given)
    if command == "compare":  # the numbers may stand before the videos
        numbers = [word for word in a.show if re.fullmatch(r"all|[\d,]+", word)]
        a.videos += [word for word in a.show if word not in numbers]
    if len(a.videos) != (2 if command == "compare" else 1):
        raise SystemExit("Give two videos or packs: pavfmt compare ORIGINAL COPY" if command == "compare" else f"Give one video or pack: pavfmt {command} VIDEO")
    packs = [ready(video) for video in a.videos]
    if command == "compare":
        from .compare import compare

        refuse_parts(*packs)
        return compare(*packs, *(0 if n == "all" else int(n) for n in ",".join(numbers).split(",") if n))
    if command == "report":
        from .report import report

        refuse_parts(*packs)
        return report(*packs)
    from .check import Check

    if not a.save:
        return Check(*packs).run()
    at_work.add(f"writing {a.save}")
    with signs_of_life():
        return Check(*packs).run(a.save, a.all)


def reshaped(args: list[str]) -> str:
    """The command that gives a video another shape."""
    p = Asked(args[0])
    p.add_argument("command")
    p.add_argument("pack")
    p.add_argument("--to", default="9:16")
    p.add_argument("--set", nargs="+", default=[], action="extend")
    p.add_argument("--ground")
    p.add_argument("--out", type=Path)
    p.add_argument("--now", action="store_true")
    a = p.parse_args(args)
    pack = ready(a.pack)
    refuse_parts(pack)
    from .reframe import reframe

    at_work.add("the new video" if a.out else "looking for faces and movement")
    with signs_of_life():
        return reframe(pack, a.to, a.set, a.out, a.ground, a.now)


def started(args: list[str]) -> str:
    """A project to start a copy from, and what it looks like."""
    p = Asked(args[0])
    p.add_argument("command")
    p.add_argument("given")
    p.add_argument("what", nargs="*")
    p.add_argument("--fix", nargs="+", action="extend", default=[])
    a = p.parse_intermixed_args(args)
    if a.command == "render":
        from .browser import render

        return render(a.given, a.what)
    from .build import build

    return build(a.given, a.what[0] if a.what else None, a.fix)


def main(args: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = sys.argv[1:] if args is None else args
    if not args or args[0] in ("-h", "--help", "help") or args[-1] in ("-h", "--help"):
        name = next((a for a in args if a not in ("-h", "--help", "help")), "")
        page, how = GUIDE / f"{SAME.get(name, name)}.md", written(name)
        if page.is_file():
            return print((f"{how}\n\n" if name in SAME else "") + page.read_text("utf-8"))
        return print(how or (f"There is no page {name}. All there is:\n\n" if name else "") + HELP)
    if args[:1] == ["mcp"]:
        from .mcp import serve

        return print(serve(args[1:]))
    if args[0] == "--version":
        return print(tool())
    from .find import find

    does = {"find": lambda args: find(args[1:]), "ask": asked, "words": given, "reframe": reshaped, "steps": once_each, "answer": settled} | dict.fromkeys(("at", "listen", "look", "note"), closer) | dict.fromkeys(("export", "style"), whole) | dict.fromkeys(("compare", "check", "report"), finished)
    does |= dict.fromkeys(("tidy", "trim", "captions", "chapters", "talk"), spoken)
    does |= dict.fromkeys(("build", "render"), started)
    job = GUIDE / f"{args[0]}.md"
    if args[0] not in does and re.fullmatch("[a-z]+", args[0]) and not Path(args[0]).exists():
        if not job.is_file():
            from difflib import get_close_matches

            near = get_close_matches(args[0], [*does, "help", "mcp", *(page.stem for page in GUIDE.glob("*.md"))], 1)
            raise SystemExit(f"There is no command {args[0]}, and no file of that name." + (f" Did you mean `pavfmt {near[0]}`?" if near else "") + " All there is: pavfmt help")
        if not args[1:]:
            raise SystemExit(f"Say which video: pavfmt {args[0]} VIDEO")
    if args[0] not in does and args[1:] and job.is_file():  # a job that begins with the brief
        print(job.read_text("utf-8"))
        args = args[1:] + ["--quick"] * (args[0] == "quick")
    try:
        print(brief.on_times(answer := does.get(args[0], analyse)(args)))
        if isinstance(answer, Planned):
            raise SystemExit(Planned.code)
    except KeyboardInterrupt:
        raise SystemExit("Stopped.") from None
    except OSError as problem:
        if problem.errno == errno.ENOSPC:
            raise SystemExit("The disk is full. Make room and give the same command again: finished steps are kept. A pack takes a few MB a minute, measuring up to 4 GB more for a while.") from None
        # the two in the middle: a file stands where the folder should go. The last: names the system does not allow
        if not isinstance(problem, (PermissionError, FileExistsError, NotADirectoryError)) and problem.errno not in (errno.EINVAL, errno.EROFS, errno.ENAMETOOLONG):
            raise
        raise SystemExit(f"Cannot write {problem.filename}. Use a folder that can be written: --out DIR for a new pack, or a copy of this one.") from None


def analyse(args: list[str]) -> str:
    p = Asked()
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--again", action="store_true")
    p.add_argument("--sound", type=int, metavar="N")
    p.add_argument("--part")
    p.add_argument("--words", action="append")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--all", action="store_true")
    a = p.parse_args(args)
    if a.video.is_dir() and not (a.video / "timeline.json").is_file():
        from . import library

        return library.make(a.video, a.out, a.again, a.quick, a.all)
    return make(a.video, a.out, a.again, a.sound, when(a.part) if a.part else None, a.words, a.quick)
