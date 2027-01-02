"""Where a video goes on to something new, for its chapters. The places are measured. Which of them are chapters, and their titles, is for the reader to say, who understands the words."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import pairwise
from math import log2, sqrt
from pathlib import Path
from statistics import median
from textwrap import shorten
from typing import NamedTuple

import av

from .brief import NO_SPACES, UNSURE, shots_of
from .find import cells
from .pack import Pack
from .subtitles import clock as stamp
from .times import read, told
from .words import tokens

LEAST, FEWEST = 10_000, 3  # ms a chapter must last, and how many there must be: video platforms take no others
NEAR = 2500  # ms. A cut or music this close to a new sentence belongs to it
AROUND = 60_000  # ms of talk on each side of a place whose words are compared
MOST, EVERY, APART = 120, 30_000, 12_000  # places that are told, and ms from one to the next, mostly and at least
TOLD = 170  # letters that are told of each. With them an AI chooses as well as with every word, for a third of the tokens
# How much each sign speaks for the start of a chapter: learned from public talks whose makers set chapters themselves
PAUSE, CHANGE, LEADS, OPENS, ASKED, SHORT = 0.2, 1.6, 1.0, 1.0, 1.5, -0.9
TITLE, MUSIC, JOIN = 8.0, 1.5, 1.0
OPENER = set("so okay ok now alright all well also jetzt nun gut bueno entonces ahora bien vale alors donc bon maintenant então agora bom तो अब".split())
LEADING = re.compile(
    r"\W*(?:(?:so|and|but|okay|ok|now|alright|all right|well|right|great|um|uh|then|also|gut|und|y|bueno|et|alors|bon)\W+)*(?:"
    r"let's (?:talk|look|move|go|start|begin|turn|switch|get|jump|dive|take|see|do|try)|let me (?:talk|show|tell|start|move|turn|give|begin|ask|switch)|moving on|on to|next\b|(?:what|how) about|as for|finally|lastly"
    r"|the (?:next|first|second|third|fourth|last|final|other) (?:\w+ )?(?:thing|part|question|topic|point|step|reason|section|chapter|one|tip|lesson|example|idea|issue)|(?:number|step|part|chapter|tip|lesson|question) (?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b"
    r"|(?:i|we) (?:want|wanted|would like|wanna) to (?:talk|speak|start|move|show|turn|begin|finish|end|close|go|ask)|i'd like to|(?:i'm|we're) (?:going to|gonna) (?:talk|start|show|look|move|give|turn|tell|cover)|in (?:conclusion|summary)|to (?:wrap|sum|conclude|summarize)"
    r"|(?:can|could) you (?:tell|talk|explain)|tell (?:me|us) about|welcome|thank you|any questions|speaking of|another (?:thing|question|topic|example|one)"
    r"|kommen wir|schauen wir|reden wir|sprechen wir|als nächstes|zum schluss|(?:erstens|zweitens|drittens|schließlich)|der (?:nächste|erste|zweite|dritte|letzte) (?:punkt|teil|schritt|tipp)|willkommen"
    r"|hablemos|pasemos|vamos a|por último|finalmente|para terminar|(?:primero|segundo|tercero)\b|el (?:siguiente|primer|segundo|último) (?:punto|paso|tema)|bienvenidos"
    r"|passons|parlons|ensuite|enfin|pour (?:finir|terminer|conclure)|(?:premièrement|deuxièmement)|(?:la|le) (?:prochaine?|première?|deuxième|dernière?) (?:partie|question|étape|point)|bienvenue)",
    re.I,
)


class Item(NamedTuple):
    """A sentence, a title, or something in sound or picture with which a chapter may begin. `worth` is how much speaks for it."""

    start: float
    end: float
    text: str
    worth: float
    title: str = ""
    sign: str = ""


def items(timeline: dict) -> list[Item]:
    events = timeline["events"]
    talk = sorted((e for e in events if e["kind"] == "speech"), key=lambda e: e["start"])
    titles = [e for e in events if e["kind"] == "text" and e["data"].get("role") == "title" and e.get("conf", 1) >= UNSURE and sum(len(w) > 2 and w.isalpha() for w in tokens(e["data"]["text"])) > 1]
    shots = [s["start"] for s in shots_of(timeline)]
    signs = [(MUSIC, "music begins", [e["start"] for e in events if e["kind"] == "music"]), (JOIN, "a join", [e["start"] for e in events if e["kind"] == "transition"])]
    gaps = [max(1.0, b["start"] - a["end"]) for a, b in zip(talk, talk[1:])]
    usual = max(200.0, median(gaps)) if gaps else 200.0
    change, found = changes(talk), []
    for n, (e, gap) in enumerate(zip(talk, [1.0, *gaps])):
        text, who = e["data"]["text"], e["data"].get("speaker")
        worth = PAUSE * min(max(log2(gap / usual), 0), 4) + CHANGE * change[n]
        worth += LEADS * bool(LEADING.match(text)) + OPENS * ((tokens(text) or [""])[0] in OPENER) + SHORT * (len(cells(text)) <= 3)
        if n and who != talk[n - 1]["data"].get("speaker"):  # the next question of an interview
            worth += ASKED * any("?" in x["data"]["text"] for x in talk[n : n + 4] if x["data"].get("speaker") == who)
        near = [(w, what) for w, what, times in signs if bisect_left(times, e["start"] - gap - NEAR) < bisect_right(times, e["start"])]
        found.append(Item(e["start"], e["end"], text, worth + sum(w for w, _ in near), sign=", ".join(what for _, what in near)))
    for e in titles:
        begin = next((s for s in reversed(shots) if e["start"] - 1500 <= s <= e["start"]), e["start"])
        found.append(Item(begin, e["end"], "", TITLE, e["data"]["text"]))
    starts = [e["start"] for e in talk]
    alone = lambda at: not talk or min(abs(at - s) for s in starts[max(bisect_left(starts, at) - 1, 0) :][:2]) > EVERY  # nobody talks here
    found += [Item(at, at, "", worth, sign=what) for worth, what, times in [*signs, (0.5, "a new shot", shots)] for at in times if alone(at)]
    return sorted(found)


def changes(talk: list[dict]) -> list[float]:
    """For each sentence how little the words of the minute after it have to do with those of the minute before, from 0 to 1."""
    said = [[w[:5] if w.isascii() else w for w in cells(e["data"]["text"]) if len(w) > 2 or not w.isascii()] for e in talk]
    spread = Counter(w for words in said for w in set(words))
    said = [[w for w in words if 1 < spread[w] <= max(8, 0.05 * len(said))] for words in said]  # words that are everywhere say nothing
    starts, found = [e["start"] for e in talk], []
    for n, at in enumerate(starts):
        before, after = (Counter(w for words in said[a:b] for w in words) for a, b in ((bisect_left(starts, at - AROUND), n), (n, bisect_right(starts, at + AROUND))))
        size = sqrt(sum(c * c for c in before.values()) * sum(c * c for c in after.values()))
        found.append(1 - sum(c * after[w] for w, c in before.items()) / size if size else 0.5)
    return found


def on_clock(ms: float, length: float) -> str:
    """As video platforms read times: 2:30, and 1:02:30 all through a video of more than an hour."""
    seconds = int(ms // 1000)
    return f"{seconds // 60}:{seconds % 60:02}" if length < 3_600_000 else f"{seconds // 3600}:{seconds // 60 % 60:02}:{seconds % 60:02}"


def best(found: list[Item], count: int, apart: float) -> list[int]:
    """The items that most speaks for, none closer to another than `apart` ms."""
    taken: list[int] = []
    for n in sorted(range(len(found)), key=lambda n: -found[n].worth):
        if len(taken) == count:
            break
        if found[n].start >= LEAST and all(abs(found[n].start - found[k].start) >= apart for k in taken):
            taken.append(n)
    return sorted(taken)


def chapters(timeline: dict) -> str:
    """The places with what is said from each on, or nothing when the video is too short to have chapters."""
    source, found = timeline["source"], items(timeline)
    length = source["duration"]
    if length < FEWEST * LEAST or not found:
        return ""
    room = int(length // LEAST)
    count = min(room, max(4, round(1.8 * sqrt(length / 60_000))))  # as many as the makers of public talks set: 7 for a quarter of an hour, 14 for an hour
    places = best(found, round(length / max(EVERY, length / MOST)), APART)
    likely = {n for n in best(found, count, max(LEAST, length / 4 / count))} | {n for n in places if found[n].title}
    begins = sorted({0, *places, *likely})
    rows = []
    for n, after in zip(begins, [*begins[1:], len(found)]):
        item, ms = found[n], found[n].start if n else 0
        said = " ".join(i.text for i in found[n:after] if i.text)
        said = said[: TOLD // 2] + "…" * (2 * len(said) > TOLD) if NO_SPACES.search(said) else shorten(said, TOLD, placeholder=" …")
        shown = next((i.title for i in found[n:after] if i.title and i.start - item.start < NEAR), "")
        facts = [f"shown “{shown}”" if shown else "", item.sign, said]
        rows.append(f"{'*' if n in likely or not n else ' '} {on_clock(ms, length)}  {' · '.join(filter(None, facts))}")
    few = "" if sum(len(i.text) for i in found) * 60_000 / length > 100 else "\nLittle is said here: look on the sheets and in the brief what each part shows."
    return (
        f"{source['file']} in {len(rows)} pieces, each with its first words. `*`: pause, words, title or music speak most for something new there.\n"
        f"Choose {f'about {count}, no more than {most}' if (most := min(room, round(1.3 * count))) > count else count}, where a new subject begins that somebody would jump to, with or without a `*`, and write a title for each. "
        f"Keep the times as they stand. The first is at 0:00, and each lasts {LEAST // 1000} s or longer: video platforms take no others.{few}\n\n" + "\n".join(rows)
    )


def already(pack: Pack) -> str:
    """The chapters that whoever made the file put into it."""
    if not pack.places:
        return ""
    with av.open(str(pack.places[0])) as box:
        began = (box.start_time or 0) / av.time_base
        rows = [(max(float(c["start"] * c["time_base"]) - began, 0) * 1000, " ".join(c["metadata"].get("title", "").split())) for c in box.chapters()]
    if len(rows) < 2:
        return ""
    length = pack.timeline["source"]["duration"]
    return "In the file already, set by whoever made it. Give the user these, unless they want others:\n" + "\n".join(f"{on_clock(ms, length)} {shorten(title, 100, placeholder=' …')}" for ms, title in rows[:200]) + "\n\n"


def titled(pack: Pack, given: list[str], save: Path | None) -> str:
    """Checks chapters that have their titles, and writes them down for video platforms, for players, and into a copy of the video itself."""
    lines = [line.strip() for one in given for line in (Path(one).read_text("utf-8-sig") if Path(one).is_file() else one).splitlines() if line.strip()]
    found = [re.fullmatch(r"\W*?(\d+(?::\d\d){1,2})\W+(.*\S)", line) for line in lines]
    if wrong := [line for line, row in zip(lines, found) if not row]:
        raise SystemExit(f"A chapter is a time and a title, such as “2:30 Choosing the pot”, not “{wrong[0]}”.")
    source = pack.timeline["source"]
    length, rows = source["duration"], [(read(row[1])[0], row[2]) for row in found]
    if rows[0][0]:
        raise SystemExit(f"The first chapter has to begin at 0:00, not at {told(rows[0][0])}: video platforms take no others.")
    for (at, title), (after, _) in pairwise([*rows, (length, "")]):
        if after - at < LEAST:
            raise SystemExit(f"“{title}” at {told(at)} lasts {told(max(after - at, 0))}{', or the times do not go up' if after <= at else ''}. A chapter has to last {LEAST // 1000} s or longer.")
    if len(rows) < FEWEST:
        raise SystemExit(f"Video platforms take no fewer than {FEWEST} chapters.")
    name, folder = Path(source["file"]).stem, pack.folder / "export"
    text = "\n".join(f"{on_clock(at, length)} {title}" for at, title in rows)
    from .film import put, stays

    web = "WEBVTT\n\n" + "\n".join(f"{stamp(at, '.')} --> {stamp(after, '.')}\n{title}\n" for (at, title), (after, _) in pairwise([*rows, (length, "")]))
    asked = [folder / f"{name}.chapters.txt", folder / f"{name}.chapters.vtt"]
    got = [put(file, lines, pack.folder) for file, lines in zip(asked, (text + "\n", web))]
    said = [text, f"In {folder}: {got[0].name} (these lines, for the description on a video platform) and {got[1].name} (for a player on a web page).", *(line for pair in zip(asked, got) for line in stays(*pair))]
    if save:
        from .film import with_chapters

        with_chapters(pack, rows, save)
        said.append(f"{save} is {source['file']} with these chapters in it: picture and sound are the same. {source['file']} is as it was.")
    return "\n\n".join(said)
