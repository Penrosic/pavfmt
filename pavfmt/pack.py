"""The pack: one folder beside the video with everything a reader needs."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sys
import time
from contextlib import contextmanager, suppress
from functools import cached_property
from itertools import count
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from . import brief
from .times import told

if TYPE_CHECKING:  # reading a pack must not wait for the video libraries
    from collections.abc import Iterator

    from .core import Event, Job
    from .media import Media

SCHEMA = 5  # one more whenever older packs lack something: their videos are measured again


PATIENCE, TRIES = 1.0, 5  # s. So long, and so often at least, a file that another program has open is tried again: a virus scanner or a cloud folder lets go of it soon

BREAK = re.compile(r"\\\\|\\[nrf]|\\u(?:000[a-d]|001[c-e]|0085|202[89])|[\x85\u2028\u2029]", re.I)  # as JSON writes them, and "\\\\" to pass over it


class Planned(str):
    """The answer where a file was asked for and only its plan is shown: nothing is made yet."""

    code = 3  # with which the program ends then: a script must not go on as if the file was there


def tool() -> str:
    from importlib.metadata import version

    return version("pavfmt")


def folder_for(video: Path, out: Path | None = None, part: tuple[float, float] | None = None) -> Path:
    only = f".part-{part[0] / 1000:g}-{part[1] / 1000:g}" if part else ""
    return (out or video.parent) / f"{video.name}{only}.pavfmt"


def stamp(video: Path) -> list[int]:
    """Size and time of change. While both stay, nobody needs to read the file."""
    now = video.stat()
    return [now.st_size, now.st_mtime_ns]


def fingerprint(video: Path) -> str:
    """Enough of the file to notice a new version of it, also one of the same size, without reading gigabytes."""
    size, piece = video.stat().st_size, 1 << 16
    found = hashlib.sha256(str(size).encode())
    with video.open("rb") as f:
        for at in (*range(0, size, max(piece, size // 64)), max(0, size - piece)):
            f.seek(at)
            found.update(f.read(piece))
    return found.hexdigest()[:16]


def fingerprint_before_4(video: Path) -> str:
    """The same as packs of versions 1 to 3 hold it: of the first and the last megabyte."""
    size = video.stat().st_size
    found = hashlib.sha256(str(size).encode())
    with video.open("rb") as f:
        found.update(f.read(1 << 20))
        f.seek(max(0, size - (1 << 20)))
        found.update(f.read())
    return found.hexdigest()[:16]


def identity(job: Job) -> dict:
    """What tells this video from another one of its name. Asked before it is read: it may be replaced meanwhile."""
    video = job.media.whole.path
    return {"stamp": stamp(video), "id": fingerprint(video)}


def number(events: list[Event]) -> list[Event]:
    """Events in time order, each with a short name: S01 for shots, cut3 or text12 for the rest."""
    counts: dict[str, int] = {}
    events = sorted(events, key=lambda e: (e.start, e.end))
    for e in events:
        n = counts[e.kind] = counts.get(e.kind, 0) + 1
        e.id = f"S{e.data.get('n', n):02d}" if e.kind == "shot" else f"{e.kind}{n}"
    return events


def patient() -> Iterator[bool]:
    """Whether to try once more, after a short rest. On a busy computer the time may be over before the second try, so the tries count too."""
    until = time.monotonic() + PATIENCE
    for tried in count(1):
        if more := tried < TRIES or time.monotonic() < until:
            time.sleep(0.05)
        yield more


def write(path: Path, text: str) -> None:
    """Replace a file in one step, so nobody reads half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part, again = path.with_name(f"{path.name}.{os.getpid()}"), patient()
    part.write_text(text, "utf-8", newline="\n")
    while part.exists():
        try:
            os.replace(part, path)
        except PermissionError:  # on Windows a file that another program has open cannot be replaced, but mostly it can be written
            if not next(again):
                part.unlink()
                path.write_text(text, "utf-8", newline="\n")


def typed(what: Path | str) -> str:
    """A path or name as it goes into a command. Names of videos come from strangers: bash, zsh, PowerShell and cmd must run nothing that stands in one."""
    text = what.as_posix() if isinstance(what, Path) else what
    if re.fullmatch(r"[\w./:~@%+=-]+", text):
        return text
    if not re.search(r'[$`"!\\“”„]', text):  # PowerShell ends a string at curly quotes too
        return f'"{text}"'
    ends = "'‘’‚‛&|<>^"  # what single quotes do not hold in one of the four
    return "".join(f'"{part}"' if part[0] in ends else f"'{part}'" for part in re.findall(f"[{ends}]+|[^{ends}]+", text))


def nothing(given: str | Path) -> str:
    """Why no video can be opened there."""
    if (place := Path(given)).is_dir() and place.suffix != ".pavfmt":
        return f'{place.resolve().name or given} is a folder, and this takes one video: name one of those in it. All of them are searched by: pavfmt find {typed(place)} "words"'
    return f"No pack at {given}, and no video to make one of."


class Kept:
    """Answers that took long to get, written down as they come: a run that is cut off need not work them out again. Several threads may share one."""

    def __init__(self, file: Path):
        self.file, self.known, self.out, self.lock = file, {}, None, Lock()
        for line in file.read_text("utf-8").splitlines() if file.is_file() else ():
            try:
                key, answer = json.loads(line)
            except ValueError:  # the line that was being written when the run was cut off
                continue
            self.known[key] = answer

    def add(self, key: str, answer: str) -> None:
        """`answer` is JSON already."""
        with self.lock, suppress(OSError):  # a full disk costs only the time to work it out again
            if not self.out:  # not before there is something to keep: a file that is held open cannot be deleted everywhere
                self.file.parent.mkdir(parents=True, exist_ok=True)
                self.out = self.file.open("a", encoding="utf-8", newline="\n")
                self.out.write("\n")  # the last line of an earlier run may be half written
            self.out.write(f"[{json.dumps(key)}, {answer}]\n")
            self.out.flush()

    def close(self) -> None:
        with suppress(OSError):
            if self.out:
                self.out.close()


def describe_source(job: Job, folder: Path, stages: list[str]) -> dict:
    media = job.media.whole
    video = media.path.resolve()
    try:
        path = Path(os.path.relpath(video, folder.resolve())).as_posix()
    except ValueError:  # another drive
        path = video.as_posix()
    return {
        "file": video.name,
        "path": path,
        "tool": tool(),
        "width": media.width,
        "height": media.height,
        "fps": round(media.fps, 3),
        "frames": len(media.times),
        "duration": round(media.duration_ms, 1),
        "sound": media.has_audio,
        "measured": stages,
    } | job.once(identity) | ({"track": media.track} if media.track else {}) | ({} if media.has_picture else {"picture": False}) | ({"part": list(job.media.part)} if job.media is not media else {})


def wordless(timeline: dict, asked: tuple[float, float] | None = None) -> str:
    """What to say where a command needs words and there are none: nobody talks, all through or in the part that was `asked` for or measured, or nobody listened."""
    source = timeline["source"]
    if not source["sound"]:
        return f"{source['file']} has no sound."
    if {"speech", "heard"} & set(source.get("measured", ["speech"])):
        where = f" from {' to '.join(map(told, asked or source['part']))}" if asked or "part" in source else ""
        rest = " Only that part was measured, the rest is not known: `pavfmt VIDEO` measures it." if "part" in source else ""
        return f"Nobody talks in {source['file']}{where}, as measured.{rest}"
    why = [w for w in timeline["warnings"] if re.search("^A voice is heard|^The sound could not be read|^Measuring (speech|what is said)", w)]
    return " ".join([f"What is said in {source['file']} was not measured.", *why])


def within(picture: dict) -> bool:
    """Its file lies in the pack."""
    file = Path(picture["file"])
    return not (file.drive or file.root or ".." in file.parts)


class Pack:
    def __init__(self, folder: Path, timeline: dict | None = None):
        self.folder = Path(folder)
        self.timeline = timeline or self._read()

    def _read(self) -> dict:
        try:
            # No text measured has a line break. In the pack of a stranger one could pass off a text as a part of the brief.
            found = json.loads(BREAK.sub(lambda m: m[0] if m[0] == "\\\\" else " ", (self.folder / "timeline.json").read_text("utf-8")))
            if found["version"] <= SCHEMA and {"file", "path", "duration"} <= found["source"].keys() and all("data" in e for e in found["events"]) and all(map(within, found.get("pictures", []))):
                return found
        except (OSError, ValueError, KeyError, TypeError):
            pass
        raise SystemExit(f"The pack {self.folder} is not whole, or a newer version made it. Make it again: pavfmt VIDEO --again")

    @classmethod
    def kept(cls, folder: Path, video: Path, track: int | None = None, quick: bool = False) -> Pack | None:
        """The pack in this folder, if it is whole and still true of the video. One of a quick look only if that is enough."""
        try:
            pack = cls(folder)
        except SystemExit:
            return None
        return pack if pack.fits(video, track) and (quick or not pack.quick) else None

    @classmethod
    def open(cls, given: str, measure: bool = True) -> Pack:
        """Accepts the pack or the video it was made from. A video without a pack is measured first, unless the command needs nothing measured."""
        if not measure:
            return cls.as_it_is(Path(given))
        for folder in (Path(given), folder_for(Path(given))):
            if (folder / "timeline.json").is_file():
                pack = cls(folder)
                if pack.timeline["version"] < SCHEMA:
                    print(f"{folder.name} was made by an older pavfmt and may lack something. `pavfmt VIDEO` measures the video again.", file=sys.stderr)
                return pack.renewed()
        parts = sorted(Path(given).parent.glob(f"{glob.escape(Path(given).name)}.part-*.pavfmt"))
        if len(parts) == 1:
            return cls(parts[0]).renewed()
        if parts:
            raise SystemExit(f"Only parts of {Path(given).name} were measured. Name the one you mean, or measure all of it with `pavfmt VIDEO`: {', '.join(map(str, parts))}")
        if Path(given).is_file():
            from . import cli

            cli.make(Path(given), None, False)
            return cls(folder_for(Path(given)))
        raise SystemExit(nothing(given))

    @classmethod
    def as_it_is(cls, given: Path) -> Pack:
        """The pack of the whole video where there is one. Else the video alone, with its size and length, and what was measured in parts of it."""
        parts = sorted(given.parent.glob(f"{glob.escape(given.name)}.part-*.pavfmt"))
        packs = []
        for folder in (given, folder_for(given), *parts):
            if (folder / "timeline.json").is_file():
                with suppress(SystemExit):  # a damaged one tells nothing, and nobody has to mend it for this
                    packs.append(cls(folder))
        if whole := next((p for p in packs if "part" not in p.timeline["source"] and not p.replaced), None):
            return whole
        video = given if given.is_file() else next((place for p in packs for place in p.places), None)
        if not video:
            raise SystemExit(packs[0].gone if packs else nothing(given))
        from .core import Job

        job = Job(video, folder_for(video))
        known = [e for p in packs if "part" in p.timeline["source"] and p.of(video) for e in p.timeline["events"]]
        pack = cls(job.out, {"version": SCHEMA, "source": describe_source(job, job.out, []), "events": known, "links": [], "sync": {}, "absent": [], "warnings": [], "pictures": []})
        pack.media = job.media
        return pack

    @property
    def quick(self) -> bool:
        """Made by a quick look: much was not measured yet."""
        return bool(self.timeline["source"].get("quick"))

    def need_picture(self, instead: str) -> None:
        """Ends a command that has nothing to do on a recording, and names one that has."""
        if not self.timeline["source"].get("picture", True):
            raise SystemExit(f"{self.timeline['source']['file']} has no picture, only sound. {instead}")

    def fits(self, video: Path, track: int | None = None) -> bool:
        source = self.timeline["source"]
        return (self.timeline["version"], source["tool"]) == (SCHEMA, tool()) and self.of(video) and track in (None, source.get("track", 1))

    def of(self, video: Path) -> bool:
        """Was it made from this very file? One that was only copied or touched is the same. Packs before version 4 cannot tell."""
        source = self.timeline["source"]
        return self.timeline["version"] < 4 or "id" not in source or source.get("stamp") == stamp(video) or source["id"] == fingerprint(video)

    @property
    def places(self) -> list[Path]:
        """Where its video is: beside the pack, be it the same one or not, and where the pack says, if that one is surely the same.

        Packs are sent around. What a stranger wrote into one must open no other video of whoever gets it, and knock at no other computer."""
        source = self.timeline["source"]
        beside, said = self.folder.resolve().parent / Path(source["file"]).name, Path(source["path"])
        found = [beside] if beside.is_file() else []
        if not said.drive.startswith("\\\\") and (there := self.folder / said).is_file() and there.resolve() != beside:
            if source.get("stamp") == stamp(there) or source.get("id") == fingerprint(there) or self.timeline["version"] < 4 and source.get("id") == fingerprint_before_4(there):
                found.insert(0, there)
        return found

    @property
    def replaced(self) -> bool:
        """Another video has taken the place of the one it was made from."""
        return bool(self.places) and not any(map(self.of, self.places))

    def renewed(self) -> Pack:
        """This pack, measured again if its video was replaced. One that was put aside under another name stays what it is."""
        if not self.replaced:
            return self
        video, source = self.places[0], self.timeline["source"]
        part = tuple(source["part"]) if "part" in source else None
        if folder_for(video, None, part).name != self.folder.resolve().name:
            print(f"{self.folder.name} was made from an earlier version of {video.name}, and tells of that one.", file=sys.stderr)
            return self
        print(f"{video.name} has changed since it was measured. It is measured again.", file=sys.stderr)
        from . import cli

        cli.make(video, self.folder.parent, False, source.get("track"), part, quick=self.quick)
        new = Pack(self.folder)
        return new if new.of(video) else Pack(folder_for(video, self.folder.parent))  # of which this was a part

    @cached_property
    def media(self) -> Media:
        from .media import Media

        source = self.timeline["source"]
        for path in self.places:
            if self.of(path):
                return Media(path, source.get("track"))
        if self.places:
            raise SystemExit(f"{self.folder.name} was made from an earlier version of {source['file']}, which is gone. `pavfmt VIDEO` measures the new one.")
        raise SystemExit(self.gone)

    @property
    def gone(self) -> str:
        return f"The video is gone, or what stands in its place is another one: nothing more can be drawn from it. Put {self.timeline['source']['file']} beside the folder {self.folder.name} and try again."

    @property
    def findings(self) -> list[dict]:
        """What readers saw, of each thing what was written last, each in one line: a pack may come from anybody, and a note must not pass for a part of the brief.
        A line that was cut off when a command was stopped is passed over."""
        path, rows = self.folder / "findings.jsonl", {}
        for line in path.read_text("utf-8").splitlines() if path.is_file() else ():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.keys() >= {"target", "start", "end", "text"}:
                row |= {key: " ".join(str(row[key]).split()) for key in ("target", "text")}
                rows[row["target"]] = row
        return list(rows.values())

    @contextmanager
    def lock(self):
        """Several readers may save at once."""
        path = self.folder / ".lock"
        for _ in range(200):
            try:
                os.close(os.open(path, os.O_CREAT | os.O_EXCL))
                break
            except (FileExistsError, PermissionError):
                with suppress(OSError):
                    if time.time() - path.stat().st_mtime > 60:  # saving takes a second: who held it was stopped
                        path.unlink()
                time.sleep(0.05)
        else:
            raise SystemExit(f"Cannot save in {self.folder}: it is read-only, or another command is still saving. If none is, delete {path}.")
        try:
            yield
        finally:
            path.unlink(missing_ok=True)

    def save(self) -> str:
        rows = [f'{json.dumps(k)}:{self._block(v)}' for k, v in self.timeline.items()]
        write(self.folder / "timeline.json", "{" + ",\n".join(rows) + "}\n")
        return self.render()

    @staticmethod
    def _block(value) -> str:
        """One event a line, so the file can be searched and compared."""
        if isinstance(value, list) and value:
            return "[\n" + ",\n".join(json.dumps(v, ensure_ascii=False) for v in value) + "]"
        return json.dumps(value, ensure_ascii=False)

    def render(self) -> str:
        """Write the brief again from the timeline and what readers found. Nothing is measured."""
        findings = self.findings
        for n in range(len(self.timeline.get("parts", []))):
            write(self.folder / "parts" / f"{n + 1:02d}.md", brief.render(self.timeline, findings, n))
        text = brief.render(self.timeline, findings)
        write(self.folder / "brief.md", text)
        return text

    def add(self, rows: list[dict]) -> None:
        with self.lock():
            path = self.folder / "findings.jsonl"
            whole = not path.is_file() or path.read_bytes()[-1:] in (b"", b"\n")
            with path.open("a", encoding="utf-8", newline="\n") as f:
                f.write("" if whole else "\n")
                f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            self.render()
