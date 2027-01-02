"""The words the user already has: a script, subtitles, or a list of names and terms. They give the spelling, the video keeps its times.

Works on finished events, as `captions` does, so a finished pack takes them in a second. The pack keeps what it was given and uses it again when the video is measured again.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from html import unescape
from pathlib import Path
from typing import NamedTuple
from zipfile import ZipFile, is_zipfile

import numpy as np

from .brief import clock, listed, many
from .captions import SIGN, SIGNS, STOPS, Unit, joined, letters, misheard, ordered, rebuilt, reworded, sound, units, unsure
from .core import Event, Job
from .pack import Pack, number, wordless, write

FOLDER, TYPED = "words", "typed.txt"  # where a pack keeps what it was given, and what was typed into the command
RUN, FITS = 3, 0.25  # words in a row that count as the same text, and the least share of the letters of the shorter one, script or voice, that must lie in such runs
SMALL = 3  # letters. Shorter words a recogniser drops or adds at will
ALIKE = 0.8  # of the sound of a term
LOST = "Not heard, nor anything like it"
ARROW = re.compile(r"\s*(?:->|=>|→)\s*")
CUE = re.compile(r"\d+:\d\d[.,]\d+\s*-->")
STAMP = re.compile(r"^\W*\d{1,2}:\d\d(?::\d\d)?(?:[.,]\d+)?\b\W*")
NOT_SAID = re.compile(r"<[^>]*>|\{[^}]*\}|\[[^\]]*\]|[♪♫*_>]")  # tags, and what is done instead of said
WHO = re.compile(r"([^\W\d_][\w.'’-]*(?: [^\W\d_][\w.'’-]*){0,3}):\s+")
# lines of a script that nobody says: where a scene is, what is seen, and remarks in brackets
SEEN = re.compile(r"\W*(?:(?:INT|EXT|EST|I/E)\b[. /]|(?:FADE|CUT|DISSOLVE|SMASH|MATCH)\b.*\b(?:IN|OUT|TO)\b|(?:scene|act|szene|escena|scène|akt) \w+\b|(?:visuals?|video|b-?roll|sfx|fx|music|shot|camera|on[- ]screen|text on screen|super|title card|note|vo note|broll)\s*:)|\([^()]*\)$", re.I)
ASIDE = re.compile(r"\((?:[^\s()]+ ?){1,2}\)")  # (smiles), (off screen)
CAST = re.compile(r"[^\W\d_][\w.'’-]*(?: [\w.'’#-]+){0,3}(?: ?\([^()]*\))?")  # a line of capitals that is the name of who speaks next
VOICE = re.compile(r"\s*(V\d+)\s*(?:\bis\b|=|->|=>|→)\s*(\S+(?: \S+){0,3})\s*", re.I)  # V1 is Nora
OWNS = re.compile(r"['’]s(?=\W*$)")


class Line(NamedTuple):
    text: str
    who: str = ""


class Change(NamedTuple):
    at: float
    heard: str
    now: str
    sure: bool = True


class Found(NamedTuple):
    """What a file does: new words by the heard one they stand for, what changed, what to tell, and which word of the file is which of the voice."""

    right: dict[int, list[Event]]
    changes: list[Change]
    told: list[str]
    same: list[tuple[Unit, Unit]]


def taken(files: list[str]) -> dict[str, str]:
    """What the files say that were given, and as a file of its own what was typed into the command."""
    texts, typed = {}, []
    for what in files:
        if Path(what).is_file():
            texts[Path(what).name] = plain(Path(what))
        elif re.search(r"\.(txt|srt|vtt|md|docx?|pdf|csv)$", what, re.I):
            raise SystemExit(f"There is no file {what}.")
        elif what.strip():
            typed.append(what.strip())
    if typed:
        texts[TYPED] = "\n".join(typed)
    if not texts:
        raise SystemExit('Say which words: pavfmt words PACK script.txt, or the names as they are spelled: pavfmt words PACK "Kettleby" "lumen fox -> Lumenvox"')
    return texts


def save(folder: Path, files: list[str]) -> None:
    """Lays them into the pack, for when its video is measured again. What was typed comes behind what was typed before: who changes a word again means the last."""
    for name, text in taken(files).items():
        kept = folder / FOLDER / name
        if name == TYPED and kept.is_file():
            new = {letters(heard): now for heard, now in (ARROW.split(line, maxsplit=1) for line in text.splitlines() if ARROW.search(line))}
            lines = []
            for line in kept.read_text("utf-8").splitlines():
                heard, now = ARROW.split(line, maxsplit=1) if ARROW.search(line) else ("", line)
                if heard != (now := new.get(letters(now), now)):
                    lines.append(f"{heard} -> {now}" if heard else now)
            text = "\n".join(dict.fromkeys([*lines, *text.splitlines()]))
        write(kept, text)


def words(pack: Pack, files: list[str], sure: bool = False) -> str:
    """Puts the words of a finished pack right. `sure`: what nobody says changes nothing."""
    texts, timeline = taken(files), pack.timeline
    events = [Event(**e) for e in timeline["events"]]
    if not any(e.kind == "word" for e in events):
        raise SystemExit(wordless(timeline))
    told = {t["file"]: t for t in timeline.get("words", [])}
    for name, text in texts.items():
        try:
            events, lines = put_right(events, text, name, "part" in timeline["source"])
        except ValueError as problem:
            raise SystemExit(str(problem)) from None
        if sure and lines[-1].startswith(LOST):
            raise SystemExit(lines[-1])
        typed_before = told[name]["lines"] if name == TYPED and name in told else []
        told[name] = {"file": name, "lines": list(dict.fromkeys([*typed_before, *lines]))}
    save(pack.folder, files)
    timeline |= {"events": [e.to_json() for e in numbered(events)], "words": list(told.values())}
    pack.save()
    return "\n".join([*(line for name in texts for line in told[name]["lines"]), *renewed(pack)])


def renewed(pack: Pack) -> list[str]:
    """Writes the captions that were made before again, with the words they have now."""
    from .film import spot
    from .subtitles import save as write_captions  # which uses this module too

    old = [file for kind in ("srt", "vtt", "txt") if (file := pack.folder / "export" / f"{Path(pack.timeline['source']['file']).stem}.{kind}").is_file()]
    for file in old:
        write_captions(pack, file.suffix[1:])
    named = [got.name + f" ({file.name} may hold somebody's work and stays as it is)" * (got != file) for file in old for got in [spot(file, pack.folder)]]
    return [f"Written anew with these words: {listed(named)}. Files with other names, and videos with captions in them, have the old ones."] if old else []


def run(job: Job) -> None:
    """The same while a video is measured, with all that was given for it."""
    for file in sorted((job.out / FOLDER).glob("*")):
        try:
            job.events, lines = put_right(job.events, file.read_text("utf-8"), file.name, job.media is not job.media.whole)
        except ValueError as problem:
            lines = [str(problem)]
        job.words.append({"file": file.name, "lines": lines})


def plain(file: Path) -> str:
    data = file.read_bytes()
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):  # as PowerShell writes it
        return data.decode("utf-16")
    if file.suffix.lower() == ".docx" and is_zipfile(file):
        with ZipFile(file) as parts:
            text = parts.read("word/document.xml").decode("utf-8")
        return "\n".join(unescape(re.sub("<[^>]+>", "", re.sub(r"<w:(?:br|tab)\b[^>]*>", " ", row))) for row in text.split("</w:p>"))
    if b"\0" in data[:1000] or data[:4] in (b"PK\x03\x04", b"%PDF"):
        raise SystemExit(f"{file.name} is not plain text. Save what it says as a .txt file and give that.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:  # old subtitles
        return data.decode("cp1252", "replace")


def numbered(events: list[Event]) -> list[Event]:
    """New numbers for words and names, which nothing points to. All else keeps its own."""
    known = {id(e): e.id for e in events if e.kind not in ("word", "name")}
    events = number(events)
    for e in events:
        e.id = known.get(id(e), e.id)
    return events


# ---- what it is that was given


def read(text: str) -> tuple[str, list[Line]]:
    """`subtitles`, `script` or `terms`, and the lines that are said, with the name of who says them where it stands there."""
    subtitles = bool(CUE.search(text))
    if subtitles:
        blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n"))
        rows = [(row, "") for block in blocks if CUE.search(block) for row in CUE.split(block, maxsplit=1)[1].split("\n")[1:]]
    else:
        rows = cast([STAMP.sub("", row) for row in text.splitlines() if not row.startswith("#")])
    lines: list[Line] = []
    for row, who in rows:
        voice = re.match(r"\s*<v(?:\.\S+)? ([^>]+)>", row)
        arrow = not subtitles and ARROW.search(row)
        said = re.sub(r"^[-–•]\s*", "", " ".join((row if arrow else NOT_SAID.sub(" ", row)).split()))
        if said and not (subtitles and lines and said == lines[-1].text):  # some subtitles say each line twice
            lines.append(Line(said, voice[1].strip() if voice else who))
    begins = [None if line.who else WHO.match(line.text) for line in lines]
    often = Counter(found[1] for found in begins if found)
    people = max(often.values(), default=0) > 1  # where one has lines, one in capitals with a single line is somebody too
    for i, found in enumerate(begins):
        if found and (often[found[1]] > 1 or people and found[1].isupper() or " " in found[1] and found[1].istitle()):  # "Remember:" is no name
            lines[i] = Line(lines[i].text[found.end() :], found[1].title() if found[1].isupper() else found[1])
        elif i and not subtitles and not lines[i].who:
            lines[i] = Line(lines[i].text, lines[i - 1].who)
    short = lambda term: ARROW.search(term) or len(term.split()) <= 4 and len(term) < (9 if re.search(f"[{SIGN}]", term) else 50) and not re.search(r"[.!?…。！？]$", term)
    if not subtitles and not any(line.who for line in lines) and all(short(term) for line in lines for term in terms_in(line)):
        return "terms", lines
    return "subtitles" if subtitles else "script", lines


def cast(rows: list[str]) -> list[tuple[str, str]]:
    """The lines of a script that are said. The first one under a line that is only a name has that name."""
    rows = [ASIDE.sub(" ", row) for row in rows if not SEEN.match(row.strip()) or ARROW.search(row)]
    name = lambda row: row.strip().isupper() and CAST.fullmatch(row.strip()) and not row.strip().endswith((".", "!", "?", ":"))
    called = lambda row: bare(row.split("(")[0]).title()
    over = [called(row) for row, below in zip(rows, rows[1:]) if name(row) and below.strip() and not name(below)]
    if len(over) < 2:  # one may be a title
        return [(row, "") for row in rows]
    said, who = [], ""
    for row in rows:
        if name(row) and called(row) in over:
            who = called(row)
        elif row.strip():
            said.append((row, who))
            who = ""
    return said


def terms_in(line: Line) -> list[str]:
    """One, or several with commas between."""
    return [line.text] if ARROW.search(line.text) else [term for term in re.split(r"\s*[,;，；、]\s*", line.text) if term]


def put_right(events: list[Event], text: str, name: str, part: bool = False) -> tuple[list[Event], list[str]]:
    """The events with the words as they are written in `text`, and what to tell about it. `part`: only some of the video was measured.

    ValueError when the two have nothing to do with each other."""
    called = {found[1].upper(): found[2] for row in text.splitlines() if (found := VOICE.fullmatch(row))}
    if called:
        told = [f"{voice} is {who}" for voice, who in called.items() if (events := name_voice(events, voice, who))]
        rest = "\n".join(row for row in text.splitlines() if not VOICE.fullmatch(row))
        events, more = put_right(events, rest, name, part) if rest.strip() else (events, [])
        return events, [f"Who speaks: {', '.join(told)}.", *more]
    kind, lines = read(text)
    heard = [u for e in ordered(events, "word") for u in units(e)]
    shown = [(u, line.who) for line in lines for u in units(Event("text", "text", 0, 0, data={"text": line.text}))]
    if not heard or not shown:
        raise ValueError(f"{name} holds no words." if heard else "No words were made out in this video, so there is nothing to put right.")
    found = None
    if kind != "terms" or len(shown) > len(heard) / 2 and not ARROW.search(text):  # a script may have short lines without a stop
        try:
            unread = [(e.start, e.end) for e in events if e.track == "voice" and e.kind in ("gap", "singing")]
            found = by_script([u for u, _ in shown], heard, name, "subtitles" if kind == "subtitles" else "a script", part, unread)
        except ValueError:
            if kind != "terms":
                raise
    found = found or by_terms(heard, [term for line in lines for term in terms_in(line)])
    changes, told = found.changes, found.told
    if changes:
        told.insert(1, f"Put right, {len(changes)}: " + " · ".join(f"{clock(c.at)} “{c.heard}” is “{c.now}”{'' if c.sure else '?'}" for c in changes))
        names = {letters(c.heard): bare(c.now) for c in changes}
        for e in events:
            if e.kind == "name":
                e.data["name"] = " ".join(names.get(letters(w), w) for w in e.data["name"].split())
    events, more = name_voices(events, found.same, {id(u): who for u, who in shown if who})
    return (rebuilt(events, heard, found.right) if found.right else events), told + more


def given(new: list[Event]) -> list[Event]:
    """Marks that the user gave these words, and no caption. Nobody doubts them any more."""
    for w in new:
        w.data["given"], w.conf = True, 1.0
        w.data.pop("doubt", None)
    return new


def phrase(units: list[Unit]) -> str:
    """The words, the middle of many left out. Chinese and Japanese have no spaces between them."""
    texts = [u.text for u in units]
    if len(texts) > 16:
        texts = [*texts[:8], "…", *texts[-4:], f"({len(units)} {'characters' if SIGNS.fullmatch(units[0].key) else 'words'})"]
    return bare(re.sub(rf"(?<=[{SIGN}]) (?=[{SIGN}])", "", " ".join(texts)))


def bare(text: str) -> str:
    return text.strip(" .,;:!?\"“”。，、")


# ---- a script or subtitles


def by_script(shown: list[Unit], heard: list[Unit], name: str, kind: str, part: bool, unread: list[tuple[float, float]] = []) -> Found:
    """`unread` are stretches with a voice of which no word was made out."""
    edits = lined_up(shown, heard)
    in_runs = sum(len(joined(shown[a:b])) for how, a, b, _, _ in edits if how == "equal" and b - a >= RUN)
    fits = in_runs / min(len(joined(shown)), len(joined(heard)))
    if fits < FITS:
        raise ValueError(f"{name}, read as {kind}, does not fit this video: {fits:.0%} of it is said here. Nothing was changed.")
    written = {"case": not any(c.islower() for u in shown for c in u.text), "stops": sum(bool(STOPS.search(u.text)[0]) for u in shown) < len(shown) / 20}
    agreed = {id(u.of) for how, a, b, _, _ in edits if how == "equal" for u in shown[a:b]}
    found, small = Found({}, [], [], []), Counter()
    missing, other, added, digits = [], [], [], []
    numeral = lambda units: any(c.isdigit() for u in units for c in u.text)

    def take(ours: list[Unit], theirs: list[Unit]) -> None:
        """Writes the one for the other."""
        new = reworded(ours, theirs, **written)
        for u in theirs:
            u.of.data.pop("doubt", None)
        if joined(ours) == joined(theirs):
            for w in new:  # only what a caption had put right before was heard otherwise
                w.data = {k: v for k, v in w.data.items() if k != "heard"} | {k: v for k, v in theirs[0].of.data.items() if k == "heard"}
        else:
            found.changes.append(Change(theirs[0].start, phrase(theirs), phrase(ours)))
            new = given(new)
        if [w.data["text"] for w in new] != [u.text for u in theirs]:
            found.right.update({id(u): [] for u in theirs} | {id(theirs[0]): new})
        found.same.extend((u, theirs[0]) for u in ours)

    def apart(ours: list[Unit], theirs: list[Unit], at: float, until: float) -> None:
        """Takes down what stands in only one of the two, or otherwise in each."""
        theirs = [u for u in theirs if not u.of.data.get("filler")]
        if max(len(joined(ours)), len(joined(theirs))) <= SMALL:
            small.update(u.key for u in ours or theirs)
        elif ours and theirs and len(ours) <= 4 and len(theirs) <= 4 and numeral(ours) != numeral(theirs):
            digits.append(f"{clock(theirs[0].start)} “{phrase(theirs)}” for “{phrase(ours)}”")
        elif ours and theirs and max(len(ours), len(theirs)) <= 3 * min(len(ours), len(theirs)):
            doubt = "?" if min(u.of.conf for u in theirs) < 0.9 else ""
            other.append(f"{clock(theirs[0].start)} “{phrase(theirs)}” in place of “{phrase(ours)}”{doubt}")
        else:
            missing.extend([f"{clock(at)} “{phrase(ours)}”{'?' if len(ours) == 1 or any(a < until and b > at for a, b in unread) else ''}"] if ours else [])  # one word is easily not heard
            added.extend([f"{clock(theirs[0].start)}-{clock(theirs[-1].end)} “{phrase(theirs)}”"] if theirs else [])

    for n, (how, a, b, c, d) in enumerate(edits):
        if how == "equal":
            for i, k in zip(range(a, b), range(c, d)):
                take(shown[i : i + 1], heard[k : k + 1])
        elif not (part and how == "delete" and n in (0, len(edits) - 1)):  # else it is said before or after the part
            for i, j, k, l in [*overlay(shown, heard, (a, b, c, d), agreed), (b, b, d, d)]:
                apart(shown[a:i], heard[c:k], heard[c - 1].end if c else 0, heard[k].start if k < len(heard) else float("inf"))
                if i < j:
                    take(shown[i:j], heard[k:l])
                a, c = j, l
    share = sum(len(u.key) for u, _ in found.same) / len(joined(shown))
    found.told.append(f"{name} was read as {kind}. {'All' if share > 0.995 else f'{share:.0%}'} of what stands in it is said in {'this part of ' if part else ''}the video, and its spelling is used now.")
    found.told.extend(f"{title}, {len(rows)}: {' · '.join(rows)}" for title, rows in (("In it but not said", missing), ("Something else said", other), ("Said but not in it", added), ("Numbers heard in digits, for you to compare", digits)) if rows)
    if any(row.endswith("?") for row in missing + other):
        found.told.append("“?”: it may have been said and not been heard right. Listen there before you call it left out.")
    found.told.extend([f"Small words left out, added or changed: {sum(small.values())}, such as “{next(iter(small))}”. They may be misheard."] if small else [])
    return found


def lined_up(shown: list[Unit], heard: list[Unit]) -> list[tuple[str, int, int, int, int]]:
    """How the one becomes the other, as `SequenceMatcher` tells it. Words in a row that stand once in each are laid on each other first: so an hour takes a second."""
    one, two = ([u.key for u in row] for row in (shown, heard))
    edits: list[tuple[str, int, int, int, int]] = []
    marks = [(0, 0), *anchors(one, two), (len(one), len(two))]
    for (a, c), (b, d) in zip(marks, marks[1:]):
        for how, i, j, k, l in SequenceMatcher(None, one[a:b], two[c:d], autojunk=False).get_opcodes():
            i, j, k, l = a + i, a + j, c + k, c + l
            if edits and (edits[-1][0] == "equal") == (how == "equal"):
                _, i, _, k, _ = edits.pop()
            edits.append((how if how == "equal" else "delete" if k == l else "insert" if i == j else "replace", i, j, k, l))
    found: list[tuple[str, int, int, int, int]] = []
    for n, (how, i, j, k, l) in enumerate(edits):
        if how == "equal" and 0 < n < len(edits) - 1 and tiny(shown[i:j]):  # between words that differ
            how = "replace"
        if found and how != "equal" != found[-1][0]:
            _, i, _, k, _ = found.pop()
            how = "delete" if k == l else "insert" if i == j else "replace"
        found.append((how, i, j, k, l))
    return found


def tiny(row: list[Unit]) -> bool:
    """Too little to tie two texts together by itself, such as "a" or "the"."""
    text = joined(row)
    return len(text) <= (1 if SIGNS.fullmatch(text) else SMALL)


def anchors(one: list[str], two: list[str], size: int = 4) -> list[tuple[int, int]]:
    """Where runs of `size` words begin that stand once in each, as many as keep their order."""

    def once(row: list[str]) -> dict[tuple[str, ...], int]:
        runs = [tuple(row[i : i + size]) for i in range(len(row) - size + 1)]
        count = Counter(runs)
        return {run: i for i, run in enumerate(runs) if count[run] == 1}

    there = once(two)
    pairs = [(i, there[run]) for run, i in once(one).items() if run in there]
    ends, last, before = [], [], {}
    for n, (_, k) in enumerate(pairs):  # the longest row that only goes up
        at = bisect_left(ends, k)
        ends[at : at + 1], last[at : at + 1] = [k], [n]
        before[n] = last[at - 1] if at else None
    found, n = [], last[-1] if last else None
    while n is not None:
        found.append(pairs[n])
        n = before[n]
    return found[::-1]


PIECES = [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 2), (2, 3), (3, 2)]  # words for words


def overlay(shown: list[Unit], heard: list[Unit], block: tuple[int, int, int, int], agreed: set[int]) -> list[tuple[int, int, int, int]]:
    """The pieces of a stretch that differs which are the same words, misheard: the choice that explains the most letters, and those best that are most alike."""
    a, b, c, d = block
    if a == b or c == d or (b - a) * (d - c) > 10_000:
        return []
    for u in shown[a:b]:
        u.start, u.end = heard[c].start, heard[d - 1].end
    letters_in = lambda i, j, k, l: len(joined(shown[i:j]) + joined(heard[k:l]))
    best, came = np.zeros((b - a + 1, d - c + 1)), {}
    for i in range(b - a + 1):
        for k in range(d - c + 1):
            ways = [(best[i - 1, k], (1, 0))] * (i > 0) + [(best[i, k - 1], (0, 1))] * (k > 0)
            for p, q in PIECES:
                if p <= i and q <= k and (gain := same_word(shown, heard, a + i - p, a + i, c + k - q, c + k, agreed)):
                    ways.append((best[i - p, k - q] + gain**2 / letters_in(a + i - p, a + i, c + k - q, c + k), (p, q)))
            best[i, k], came[i, k] = max(ways, default=(0, (0, 0)))
    found, i, k = [], b - a, d - c
    while i or k:
        p, q = came[i, k]
        if p and q:
            found.append((a + i - p, a + i, c + k - q, c + k))
        i, k = i - p, k - q
    chains: list[list[tuple[int, int, int, int]]] = [[(a, a, c, c)]]
    for piece in [*found[::-1], (b, b, d, d)]:
        if (piece[0], piece[2]) != (chains[-1][-1][1], chains[-1][-1][3]):
            chains.append([])
        chains[-1].append(piece)
    near = lambda *piece: same_word(shown, heard, *piece, agreed) / letters_in(*piece)
    alone = lambda chain: min((near(*piece) for piece in chain if not tiny(shown[slice(*piece[:2])])), default=0) < 0.8  # by chance a word is a little like some other
    return [(i, j, k, l) for n, chain in enumerate(chains) if n in (0, len(chains) - 1) or not alone(chain) for i, j, k, l in chain if i < j]


def same_word(shown: list[Unit], heard: list[Unit], i: int, j: int, k: int, l: int, agreed: set[int]) -> float:
    """How many letters it explains that these heard words are those, 0 when they are others. What was heard clearly gives way only to a name or another spelling."""
    ours, theirs = shown[i:j], heard[k:l]
    one, two = joined(ours), joined(theirs)
    if one == two:
        return len(one) + len(two)
    if max(len(one), len(two)) > 2 * min(len(one), len(two)):
        return 0
    if any(b.start - a.end > 500 or a.of.data.get("speaker") != b.of.data.get("speaker") for a, b in zip(theirs, theirs[1:])):  # nobody says a word like that
        return 0
    near = SequenceMatcher(None, one, two, autojunk=False).ratio()
    spelling = sound(one) == sound(two) and near > 0.8 and len(one) > 4  # colour for color, but not woman for women
    if not misheard(ours, theirs, agreed) or not (spelling or unsure(heard, k, l) or is_name(shown, i, j)):
        return 0
    return (len(one) + len(two)) * near


def is_name(row: list[Unit], first: int, last: int) -> bool:
    """A capital where no sentence begins, or one inside a word."""
    for i in range(first, last):
        text = row[i].text.lstrip("\"'“‘(¿¡")
        begins = i == 0 or row[i].of is not row[i - 1].of and STOPS.search(row[i - 1].text)[0] or re.search(r"[.!?…:][\"'”’)]*$", row[i - 1].text)
        if text[:1].isupper() and not begins and len(text) > 1 or any(c.isupper() for c in text[1:]) and not text.isupper():
            return True
    return False


# ---- names and terms


def by_terms(heard: list[Unit], terms: list[str]) -> Found:
    """Each term where it was heard, in whatever spelling, or where something that sounds like it was heard without being sure."""
    names, asked, offers, left, already = [], {}, [], [], Counter()
    for term in terms:
        wrong, now = ARROW.split(term, maxsplit=1) if ARROW.search(term) else ("", term)
        want = joined(units(Event("text", "text", 0, 0, data={"text": wrong or now})))  # numbers as they are said
        if not want or not letters(now):
            continue
        names.append(now)
        asked[now] = wrong or now
        most = len((wrong or now).split()) + 2
        like, alike = SequenceMatcher(None, "", sound(want), autojunk=False), SequenceMatcher(None, "", want, autojunk=False)
        for k in range(len(heard)):
            for l in range(k + 1, min(k + most, len(heard)) + 1):
                part = heard[k:l]
                if part[-1].start - part[0].end > 1500:
                    break
                own = OWNS.search(part[-1].text)
                own = own[0] if own and not OWNS.search(wrong or now) else ""
                two = joined(part)[: -len(letters(own)) or None]
                if wrong and two != want and bare(" ".join(u.text for u in part)) == now + own:  # it was put right before
                    already[now] += 1
                if two == want:
                    if bare(" ".join(u.text for u in part)) == now + own:
                        already[now] += 1
                    elif wrong or len(want) > SMALL or is_name(heard, k, l):  # "it" is no IT
                        offers.append((2.0, k, l, now + own, True))
                    continue
                if wrong or len(want) <= SMALL or not 0.5 * len(want) <= len(two) <= 2 * len(want):
                    continue
                like.set_seq1(sound(two))
                alike.set_seq1(two)
                if like.real_quick_ratio() >= ALIKE and like.quick_ratio() >= ALIKE and (near := like.ratio()) >= ALIKE and alike.ratio() >= 0.5:
                    plain_ones = len(part) > 1 and any(tiny([u]) and u.of.conf >= 0.9 for u in part)  # "and", "on a": surely words of their own
                    beside = plain_ones and any(tiny([u]) and u.of.conf >= 0.9 and explained(rest, want) + len(sound(u.key)) > explained(part, want) for u, rest in ((part[0], part[1:]), (part[-1], part[:-1])))
                    if not beside and (near >= 0.9 or not plain_ones):
                        (offers if min(u.of.conf for u in part) < 0.9 or is_name(heard, k, l) else left).append((near, k, l, now + own, False))
    found, taken = Found({}, [], [], []), set()
    offers.sort(key=lambda o: (-o[0], o[2] - o[1]))
    for near, k, l, now, exact in offers:
        if taken & {*range(k, l)}:
            continue
        taken |= {*range(k, l)}
        rival = any(o[3] != now and o[1] < l and k < o[2] and o[0] > near - 0.1 for o in offers)
        shown = units(Event("text", "text", heard[k].start, heard[l - 1].end, data={"text": now}))
        found.right.update({id(u): [] for u in heard[k:l]} | {id(heard[k]): given(reworded(shown, heard[k:l], case=False))})
        found.changes.append(Change(heard[k].start, phrase(heard[k:l]), now, exact or near >= 0.9 and not rival))
    found.changes.sort()
    done = {OWNS.sub("", c.now) for c in found.changes}
    found.told.append(f"{many(len(names), 'name or term', 'names and terms')}. Heard as they are spelled: {sum(already.values())}. Put right: {len(found.changes)}.")
    if doubtful := sum(not c.sure for c in found.changes):
        found.told.append(f"{doubtful} with a “?” only {'sounds' if doubtful == 1 else 'sound'} alike: look whether it is meant.")
    left = sorted((o for o in left if o[0] >= 0.9 and not taken & {*range(o[1], o[2])}), key=lambda o: o[1])
    if left:
        found.told.append("Alike, but heard clearly, so left: " + " · ".join(list(dict.fromkeys(f"{clock(heard[k].start)} “{phrase(heard[k:l])}” for “{now}”" for _, k, l, now, _ in left))[:6]))
    if lost := [n for n in names if n not in done | {OWNS.sub("", o[3]) for o in left} and not already[n]]:
        found.told.append(f"{LOST}: {listed([f'“{asked[n]}”' for n in lost])}. Look in the brief how it was misheard, and give that as it stands there: pavfmt words PACK \"as it was heard -> {lost[0]}\"")
    return found


def explained(part: list[Unit], want: str) -> int:
    """How many letters of the sound of a term these words account for."""
    return sum(m.size for m in SequenceMatcher(None, sound(joined(part)), sound(want), autojunk=False).get_matching_blocks())


# ---- who speaks


def name_voices(events: list[Event], same: list[tuple[Unit, Unit]], who: dict[int, str]) -> tuple[list[Event], list[str]]:
    """The names beside the lines for the voices that say them. One voice for two names is told, not named."""
    share: dict[str, Counter] = defaultdict(Counter)
    for ours, theirs in same:
        if id(ours) in who and theirs.of.data.get("speaker"):
            share[theirs.of.data["speaker"]][who[id(ours)]] += len(ours.key)
    told, mixed = [], []
    for voice, names in sorted(share.items()):
        (name, most), total = names.most_common(1)[0], sum(names.values())
        if total < 12:
            continue
        if most < 0.8 * total:
            mixed.append(f"{voice} says lines of {listed([n for n, _ in names.most_common(4)])}: their voices were not told apart")
            continue
        events = name_voice(events, voice, name)
        told.append(f"{voice} is {name}")
    return events, [f"Who speaks: {'. '.join([*([', '.join(told)] if told else []), *mixed])}."] if told or mixed else []


def name_voice(events: list[Event], voice: str, name: str) -> list[Event]:
    """Gives a voice the name that the user has for it, for sure."""
    at = next((e.start for e in ordered(events, "speech") if e.data.get("speaker") == voice), None)
    if at is None:
        there = sorted({e.data["speaker"] for e in events if e.kind == "speech" and e.data.get("speaker")})
        raise ValueError(f"There is no voice {voice} here. {f'There are {listed(there)}.' if there else 'Voices were not told apart.'}")
    sign = {"sign": "given", "at": round(at)}
    known = [e for e in events if e.kind == "name" and e.data.get("speaker") == voice]
    akin = next((e for e in known if {letters(w) for w in e.data["name"].split()} & {letters(w) for w in name.split()}), None)
    for e in known:
        if e is not akin:  # the face may still be his
            del e.data["speaker"]
    events = [e for e in events if e.kind != "name" or e.data.get("speaker") or e.data.get("person")]
    if akin:
        akin.data |= {"name": name, "sure": True, "signs": [*(s for s in akin.data["signs"] if s["sign"] != "given"), sign]}
    else:
        events.append(Event("picture", "name", at, at, 1.0, 0, "given", {"name": name, "sure": True, "signs": [sign], "speaker": voice}))
    return events
