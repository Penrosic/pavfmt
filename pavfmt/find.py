"""Finds anything that was measured or written down, in one pack or in hundreds.

No index is kept: 200 packs, or one of ten hours, are read in half a second.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import cache
from itertools import accumulate
from pathlib import Path

from .brief import FULL, GUESS, NO_SPACES, TRAITS, UNSURE, Brief, called, clock, colour, doubt, listed, many, span, tell
from .library import VIDEO, lasts, named, overview, path, shelf, sorted_out, unseen
from .pack import Pack
from .times import on_clock, when
from .words import tokens

FOUND = 0.85  # from here on all that was asked for is there, in this form or another
NEAR = 0.4  # what has less of it is not worth a look, unless there is nothing better
LEAST = 0.1  # one word of a long question
REACH = 12  # words. Further apart they do not belong together
SILENCE = 6000  # ms from a word to another that belongs to it
FAINT = 0.2  # what a word such as "the" or "where" counts beside one that carries the meaning
FILLING = set(
    "a an the this that these those it its is are was were be been do does did has have had of to in on at for from with by and or about as i you he she we they me my your his her "
    "where when who whom whose what which how why there then than so not no any all some every time moment part scene video clip find show shows shown see seen "
    "say says said talk talks talking talked mention mentions mentioned tell tells told happens someone somebody something".split()
)
FAMILIES = """price cost costs fee charge rate|army military troops troop soldier soldiers|hat cap fedora beanie|car vehicle automobile truck van|money cash|doctor physician|child children kid kids|begin start commence|buy purchase bought
sell sale sold|phone smartphone cellphone mobile telephone|photo picture photograph image|film movie|job work career|house home|big large huge enormous|small little tiny|fast quick rapid speedy|angry mad furious|happy glad joyful
sad unhappy|ill sick|mistake error fault|answer reply response|ask question|end finish conclude|help assist support|show display|shop store|street road|ship boat vessel|plane airplane aircraft jet|gun rifle weapon pistol|police cop cops officer
food meal dish|meat beef pork|soccer football|goal score scored|win won victory|lose lost defeat|company firm business|boss manager chief|teacher professor instructor|pupil student|lawyer attorney|letter mail post postal|package parcel
send ship deliver|delete remove erase|change modify alter|choose select pick|error bug failure|picture image|screen display monitor|laptop computer pc notebook|app application program software|website site webpage|button key|username login
increase rise rose grow grew growth|decrease fall fell drop dropped decline|transfer wire|train railway rail|taxi cab|flat apartment|holiday vacation|autumn fall|rubbish trash garbage|queue line|lift elevator|petrol gas fuel|sweet candy
wedding marriage married|baby infant newborn|woman lady female|man guy male|friend buddy pal mate|dad father|mom mum mother|brother sibling|bike bicycle|sofa couch|bag purse handbag|coat jacket|trousers pants|shirt blouse|shoes sneakers boots
smart clever intelligent|stupid dumb|beautiful pretty gorgeous|funny hilarious|scared afraid frightened|tired exhausted|rich wealthy|poor broke|old elderly|road highway|hill mountain|sea ocean|forest woods|river stream|rain storm|fire flames blaze
fight battle war|attack assault|law rule regulation|vote election ballot|president leader|country nation|city town|village hamlet|speak talk|shout yell scream|laugh giggle|cry weep|jump leap|run sprint|walk stroll|throw toss|hit strike punch|break smash shatter"""  # what people call the same thing
VALUES = {  # numbers in words: English, German, Spanish, French
    word: str(value)
    for value, row in {
        0: "zero null cero zéro", 1: "one eins", 2: "two zwei dos deux", 3: "three drei tres trois", 4: "four vier cuatro quatre", 5: "five fünf cinco cinq", 6: "six sechs seis", 7: "seven sieben siete sept", 8: "eight acht ocho huit", 9: "nine neun nueve neuf",
        10: "ten zehn diez dix", 11: "eleven elf once onze", 12: "twelve zwölf doce douze", 13: "thirteen dreizehn trece treize", 14: "fourteen vierzehn catorce quatorze", 15: "fifteen fünfzehn quince quinze", 16: "sixteen sechzehn dieciséis seize",
        17: "seventeen siebzehn diecisiete", 18: "eighteen achtzehn dieciocho", 19: "nineteen neunzehn diecinueve", 20: "twenty zwanzig veinte vingt", 30: "thirty dreißig treinta trente", 40: "forty vierzig cuarenta quarante", 50: "fifty fünfzig cincuenta cinquante",
        60: "sixty sechzig sesenta soixante", 70: "seventy siebzig setenta", 80: "eighty achtzig ochenta", 90: "ninety neunzig noventa", 100: "hundred hundert cien cent", 200: "zweihundert doscientos", 300: "dreihundert trescientos", 400: "vierhundert cuatrocientos",
        500: "fünfhundert quinientos", 1000: "thousand tausend mil mille",
    }.items()
    for word in row.split()
}  # fmt: skip
LANES = {  # where things can be found, in the order of equals, and what else these places are called. A search in the pictures themselves would be one more
    "note": "notes seen saw",
    "person": "people name names face faces",
    "said": "speech spoken voice word words talk transcript dialogue",
    "shown": "text texts screen onscreen ocr",
    "sound": "sounds audio",
    "music": "song songs",
    "picture": "pictures visual image motion",
}
ALSO = {  # what things are called besides the words they are told in
    "music": "song soundtrack track tune",
    "freeze": "freeze frame",
    "silence": "silent quiet",
    "ambience": "ambience background noise",
    "transition": "transition join",
    "name": "person",
    "stop": "music stops",
    "bass_out": "music without bass drum",
    "duck": "music ducks",
    "camera": "camera move",
    "flash": "flash of light",
    "singing": "singing song",
}
ROLES = {"label", "title", "caption"}  # what texts are called here. Asked for by itself it is a word like any other, and may be written somewhere
SKIPPED = {"word", "speech", "text", "beat", "loudness", "pause", "overlap", "gap"}  # told elsewhere, or by nobody looked for
SOUNDS = str.maketrans("bcqgjdvzxn", "pkkkktfssm", "aeiouhwy")  # letters that are heard as one another, without those that are hardly heard
CELL = re.compile(f"{NO_SPACES.pattern}|[^{NO_SPACES.pattern[1:]}+")
USAGE = """pavfmt find PACK_OR_FOLDER "words" ["other words" ...] [--kind said|shown|sound|music|person|note|picture] [--by NAME] [--from TIME] [--to TIME] [--max N]
       pavfmt find PACK_OR_FOLDER "words" --then "other words" [--within 30]
       pavfmt find PACK_OR_FOLDER --image shot.png"""


@dataclass
class Thing:
    """One thing that can be found: by these words, told in this line."""

    lane: str
    start: float
    end: float
    words: str
    how: str
    line: str
    conf: float = 1.0
    sorts: set[str] = field(default_factory=set)
    by: str = ""
    also: str = ""  # the same said in other words, as a number that is written in digits


@dataclass
class Hit:
    score: float
    thing: Thing
    start: float
    end: float
    text: str
    why: str = ""  # what is not as it was asked for
    pack: Pack | None = None
    also: str = ""
    more: list[float] = field(default_factory=list)  # when the same is there again

    @property
    def sure(self) -> bool:
        return self.score >= FOUND


# What there is to find


def unnumbered(line: str) -> str:
    """A measured line without its numbers: nobody asks for 1.27, and the 127 somebody asks for is no measurement."""
    return re.sub(r"\S*\d\S*", "", line)


def things(b: Brief, findings: list[dict]) -> Iterator[Thing]:
    """All of a pack, one thing after another, in the order of time within a lane."""
    for f in sorted(findings, key=lambda f: f["start"]):
        yield Thing("note", f["start"], f["end"], f["text"], "a reader saw", f["text"], sorts={"video"} if f["target"] == "video" else set())
    told = said_by(b)
    for e in b.of("word"):
        d, who = e["data"], str(e["data"].get("speaker") or "")
        yield Thing("said", e["start"], e["end"], d["text"], told.get(who, "said"), d["text"], 0.5 if d.get("doubt") else 1, by=who, also=d.get("said") or d.get("heard") or "")
    for e in b.of("text"):
        d = e["data"]
        role = f", {d['role']}" if d.get("role") not in (None, "caption") else ""
        shown = Thing("shown", e["start"], e["end"], d["text"], "shown", f"“{d['text']}”{doubt(e)}{role}", e.get("conf", 1), {str(d.get("role"))})
        yield shown
        yield Thing("picture", e["start"], e["end"], f"{colour(d.get('colour') or '')} {d.get('role', '')} text", "shown", shown.line, e.get("conf", 1), shown.sorts)
    for e in b.of("effect", "ambience"):
        d, shape = e["data"], e["data"].get("shape", "background").replace("other", "sound")
        names = {x[0]: x[1] for key in ("names", "labels") for x in d.get(key) or [] if not isinstance(x, str)}
        yield Thing("sound", e["start"], e["end"], f"{shape} {ALSO.get(e['kind'], 'sound effect')}", "heard", tell(b.apt(e)), e.get("conf", 1), {e["kind"], shape})
        for name, sure in names.items():
            yield Thing("sound", e["start"], e["end"], name, "heard", f"{shape}, perhaps {name}~{sure:.2f}", sure, {e["kind"], shape, "name of a sound"})
    for s in b.shots:
        d = s["data"]
        faces = many(d["faces"], "face") if d.get("faces") else ""
        look = [d.get("size") or "", faces, b.hues(s), *(b.trait(s, key) for key in TRAITS)]
        line = ", ".join(filter(None, look))
        yield Thing("picture", s["start"], s["end"], f"shot {faces.replace(' ', '')} {unnumbered(line)} {faces[-5:]}", "picture", line, sorts={"shot"})
    for e in sorted((b.sorts.weighed(e) for e in b.timeline["events"] if e["kind"] not in SKIPPED | {"shot", "effect", "ambience"}), key=lambda e: e["start"]):
        kind, d = e["kind"], e["data"]
        line = tell(b.song(e), where=b.where, way=b.way)
        words = f"{kind.replace('_', ' ')} {unnumbered(re.sub('“[^”]*”', '', line.removeprefix('music: ')))} {ALSO.get(kind, '')}"
        lane = "music" if e["track"] == "music" else "person" if kind == "name" else "sound" if e["track"] == "sound" else "picture"
        if kind == "music" and (tempo := round(d.get("tempo") or 0)):
            words += "".join(f" {n}bpm" for n in range(tempo - 2, tempo + 3))
        if kind == "name":
            words, seen = f"{d['name']} {d.get('about', '')} {words}", b.faces.get(d.get("person"), [])
            line += f", seen in {b.row(seen)}" if seen else ""
        sorts = {kind, str(d.get("type", "")), str(d.get("move", "")).replace("_", " ")}
        yield Thing(lane, e["start"], e["end"], words, {"music": "heard", "sound": "heard", "person": "named"}.get(lane, "picture"), line, e.get("conf", 1), sorts)


def said_by(b: Brief) -> dict[str, str]:
    """`said by V1 (Sara Kline)` for every voice, where there is more than one or its name is known."""
    names = {e["data"].get("speaker"): called(e["data"]["name"]) for e in b.of("name") if e["data"].get("sure")}
    return {who: f"said by {who}" + (f" ({names[who]})" if who in names else "") for who in b.speakers if who in names or len(b.speakers) > 1}


def sentences(b: Brief) -> Iterator[Thing]:
    told = said_by(b)
    for e in b.whole_sentences():
        who = str(e["data"].get("speaker") or "")
        yield Thing("said", e["start"], e["end"], e["data"]["text"], told.get(who, "said"), f"“{e['data']['text']}”{doubt(e)}", by=who)


# How words are compared


@cache
def cells(text: str) -> list[str]:
    """Its words, and every sign by itself where words are written without spaces."""
    return [part for token in tokens(text) for part in CELL.findall(token)] if NO_SPACES.search(text) else tokens(text)


@cache
def letters(word: str) -> str:
    """As somebody types it who has only a Latin keyboard: cafe for café, bukhar for बुखार, pahachan for पहचान. Other letters stay what they are."""
    if word.isascii():
        return word
    found, consonant = "", False
    for sign in word:
        script, _, name = unicodedata.name(sign, "").partition(" ")
        sound = name.rsplit(" ", 1)[-1].lower()
        if script in ("HANGUL", "HIRAGANA", "KATAKANA"):
            found += sound
        elif name.startswith("LETTER") and script in ("DEVANAGARI", "BENGALI", "GUJARATI", "GURMUKHI", "TAMIL", "TELUGU", "KANNADA", "MALAYALAM", "ORIYA"):
            found += sound.replace("c", "ch")
            consonant = len(sound) > 1 and sound[0] not in "aeiou"
            continue
        elif name.startswith("VOWEL SIGN"):  # it takes the place of the a that is part of every consonant
            found = found.removesuffix("a") + sound
        elif name.startswith("SIGN"):
            found = found.removesuffix("a") if "VIRAMA" in name else found + ("n" if "ANUSVARA" in name or "CANDRABINDU" in name else "")
        else:
            found += unicodedata.normalize("NFKD", sign)[0]
        consonant = False
    return re.sub(r"(.)\1", r"\1", found.removesuffix("a") if consonant else found)


@cache
def root(word: str) -> str:
    """One form for kettle and kettles, bake, baked and baking."""
    word = letters(word)
    if len(word) > 4 and word.endswith(("ies", "ied")):
        return f"{word[:-3]}y"
    word = re.sub(r"(?<=x|z)es$|(?<=ch|sh|ss)es$|(?<=[^sui])s$", "", word) if len(word) > 3 else word
    if (found := re.fullmatch(r"(\w*[aeiouy]\w*?)(?:ing|(?<!e)ed)", word)) and len(found[1]) > 2:
        word = found[1]
        if re.fullmatch(r"[^aeiou]*[aeiou][^aeiouwxy]", word):
            word += "e"
    return re.sub(r"([^aeiou])\1$", r"\1", word)


@cache
def bones(word: str) -> str:
    """What is left of it when it is heard badly."""
    plain = letters(word)
    return (plain[:1] if plain[:1] in "why" else "") + re.sub(r"(.)\1+", r"\1", plain.replace("ph", "f").translate(SOUNDS))


@cache
def kin() -> dict[str, set[int]]:
    """In which families a word is, by its root."""
    found: dict[str, set[int]] = defaultdict(set)
    for n, family in enumerate(re.split(r"[|\n]", FAMILIES)):
        for word in family.split():
            found[root(word)].add(n)
    return dict(found)


@cache
def valued(phrase: str) -> str:
    """A number in words as people read it on a screen: three hundred is 300, ninety one is 91."""
    out: list[str] = []
    for word in phrase.split():
        value, last = VALUES.get(word.lower()), out[-1] if out and out[-1].isdigit() else ""
        if value and last and (int(value) >= 100 > int(last) or len(last) == 2 and last[-1] == "0" and 0 < int(value) < 10):
            out[-1] = str(int(last) * int(value) if int(value) >= 100 else int(last) + int(value))
        else:
            out.append(value or word)
    return " ".join(out)


def likes(asked: list[str], there: Iterable[str]) -> dict[str, dict[int, float]]:
    """For every word there is, which of the words `asked` for it may stand for, and how surely."""
    meant: dict[str, dict[int, float]] = defaultdict(dict)
    there = [(word, root(word), letters(word), any(map(str.isdigit, word))) for word in there]
    families = kin()
    for n, want in enumerate(asked):
        family = families.get(root(want))
        base, plain, match = root(want), letters(want), SequenceMatcher(None, "", letters(want), autojunk=False)
        number = any(map(str.isdigit, want))
        for word, its_base, its_letters, its_number in there:
            if word == want:
                how = 1.0
            elif its_base == base or its_letters == plain:
                how = 0.95
            elif family and family & families.get(its_base, set()):
                how = 0.88
            elif min(len(plain), len(its_letters)) < 4:
                if len(plain) < 3 or want in FILLING or len(its_letters) < 2 * len(plain) or not its_letters.startswith(plain):
                    continue
                how = 0.6  # bee in beehives, but also car in carpet
            elif number or its_number:  # another number is another number
                continue
            elif its_letters.startswith(plain) or len(plain) == len(its_letters) and sorted(plain) == sorted(its_letters):  # the second: two letters have changed places
                how = 0.8
            else:
                match.set_seq1(its_letters)
                least = 0.75 if len(plain) > 5 or plain[0] == its_letters[0] else 0.8  # a slip is rarely in the first letter: bell is not tell
                if match.real_quick_ratio() < least or match.quick_ratio() < least or (how := 0.9 * match.ratio()) < 0.9 * least:
                    continue
            meant[word][n] = how
    return meant


def parted(words: list[str]) -> list[str]:
    """With a mark between two numbers that stand side by side: 1-1 is not 11, but 49 000 is 49000."""
    return [f"·{b}" if a[-1:].isdigit() and b[:1].isdigit() and not re.fullmatch(r"\d{3}", b) else b for a, b in zip(["", *words], words)]


def places(words: list[str], want: str) -> list[tuple[int, int]]:
    """First and last word of every place where the letters of `want` stand, from one word's start to another's end."""
    words = parted(words)
    text = "".join(words)
    at = text.find(want) if want else -1
    starts, found = [0, *accumulate(map(len, words))] if at >= 0 else [], []
    while at >= 0:
        i, j = bisect_right(starts, at) - 1, bisect_left(starts, at + len(want)) - 1
        if text[starts[i] : at] in ("", "·") and starts[j + 1] == at + len(want):
            found.append((i, j))
        at = text.find(want, at + 1)
    return found


@dataclass
class Asked:
    """A phrase, ready to be looked for in many packs."""

    phrase: str

    def __post_init__(self):
        self.words = cells(re.sub(r"(?i)\b(tempo|bpm)\W+(\d+)\b(?!\s*bpm)", r"\2 bpm", self.phrase))
        self.whole = "".join(parted(self.words))
        self.root = "".join(parted([root(w) for w in self.words]))
        self.bones = "".join(parted([bones(w) for w in self.words]))

    def weigh(self, there: Counter[str]) -> None:
        """Rare words say more than those that are everywhere."""
        self.meant, total = likes(self.words, there), there.total()
        weights = [math.log(2 + total / (1 + there[w])) * (FAINT if w in FILLING else 1) for w in self.words]
        self.weights = [w / sum(weights) for w in weights]
        self.hollow = all(w in FILLING for w in self.words)

    def stretches(self, words: list[str], apart: Callable[[int, int], bool]) -> list[tuple[float, int, int, str]]:
        """How much of the phrase is there, from which word to which, and what is not as asked: best first, none twice.

        What is `apart` does not belong together."""
        found = [(1.0, i, j, "") for i, j in places(words, self.whole)] + [(0.95, i, j, "") for i, j in places([root(w) for w in words], self.root)]
        if len(self.bones) > 3:
            for i, j in places([bones(w) for w in words], self.bones):
                like = SequenceMatcher(None, "".join(map(letters, words[i : j + 1])), "".join(map(letters, self.words)), autojunk=False).ratio()
                found += [(0.9 * like, i, j, f"as “{' '.join(words[i : j + 1])}”")] if 0.5 < like else []
        at = [(i, self.meant[w]) for i, w in enumerate(words) if w in self.meant]
        for a, (i, _) in enumerate(at):
            best: dict[int, tuple[float, int]] = {}
            for j, like in at[a:]:
                if apart(i, j):
                    break
                gained = False
                for n, how in like.items():
                    if how > best.get(n, (0,))[0] and all(spot != j or self.words[m] != self.words[n] for m, (_, spot) in best.items()):  # asked for twice, it has to be there twice
                        best[n], gained = (how, j), True
                if gained and (self.hollow or any(self.words[n] not in FILLING for n in best)):
                    spots = [best[n][1] for n in sorted(best)]
                    spread = 1 - 0.1 * (1 - len(set(spots)) / (j - i + 1)) - 0.03 * (spots != sorted(spots))
                    found.append((spread * sum(self.weights[n] * how for n, (how, _) in best.items()), i, j, self.why(best, words)))
        taken: set[int] = set()
        kept = []
        for score, i, j, why in sorted(found, key=lambda f: (-f[0], f[2] - f[1], f[1])):
            if score >= LEAST and taken.isdisjoint(range(i, j + 1)):
                taken.update(range(i, j + 1))
                kept.append((score, i, j, why))
        return kept

    def why(self, best: dict[int, tuple[float, int]], words: list[str]) -> str:
        other = [f"“{words[i]}” for “{self.words[n]}”" for n, (how, i) in sorted(best.items()) if how < 0.95]
        missing = [f"“{w}”" for n, w in enumerate(self.words) if n not in best and self.weights[n] * len(self.weights) > FAINT]
        if len(missing) > 3:
            return ", ".join([*other, f"only {listed([f'“{self.words[n]}”' for n in sorted(best) if self.words[n] not in FILLING or self.hollow])} of it"])
        return ", ".join(other + ([f"without {listed(missing)}"] if missing else []))


# One pack


class Searched:
    """A pack with its things laid out to be searched."""

    def __init__(self, timeline: dict, findings: list[dict], pack: Pack | None = None):
        self.brief, self.pack = Brief(timeline, findings, FULL, 0, timeline["source"]["duration"], every=True), pack
        self.things = list(things(self.brief, findings))
        self.rows: list[tuple[list[str], list[Thing]]] = []  # lanes in which a phrase may run over several things, then all other things by themselves
        for lane in ("said", "shown"):
            mine = [t for t in self.things if t.lane == lane]
            row = [(word, t) for t in mine for word in cells(t.words)]
            self.rows += [tuple(map(list, zip(*row)))] if row else []
            if any(t.also for t in mine):
                self.rows.append(tuple(map(list, zip(*((word, t) for t in mine for word in cells(t.also or t.words))))))
        self.single = [(cells(t.words), t) for t in self.things if t.lane not in ("said", "shown")]

    def count(self) -> Counter[str]:
        found: Counter[str] = Counter()
        for words, _ in (*self.rows, *self.single):
            found.update(words)
        return found

    def shot(self, ms: float) -> str:
        return self.brief.shots[max(0, bisect_right(self.brief.starts, ms + 1) - 1)]["id"]

    def hits(self, asked: Asked, wanted: Callable[[Thing], bool] = lambda t: True) -> list[Hit]:
        found = []
        for words, row in self.rows:
            for score, i, j, why in asked.stretches(words, lambda i, j: j - i > REACH + len(asked.words) or row[j].start - row[i].end > SILENCE):
                first, last = row[i], row[j]
                if wanted(first) and last.start - first.end <= SILENCE:
                    found.append(self.hit(score, first, last, self.around(row, i, j) if first.lane == "said" else first.line, why))
        named = {root(w) for w in asked.words} <= ROLES | {"text"}
        for words, thing in self.single:
            if named and thing.lane == "picture" and thing.how == "shown" or asked.hollow and thing.lane != "note":  # "the" stands in our own lines, not in the video
                continue
            if (not asked.meant.keys().isdisjoint(words) or asked.whole in "".join(words)) and wanted(thing):
                found += [self.hit(score, thing, thing, thing.line, why) for score, *_, why in asked.stretches(words, lambda i, j: False)[:1]]
        best: dict[tuple, Hit] = {}  # a sound has many names, and a word is there as it was written and as it was spoken
        for hit in sorted(found, key=lambda h: -h.score):
            best.setdefault((hit.thing.how.split()[0], hit.start, hit.end), hit)
        return list(best.values())

    def hit(self, score: float, first: Thing, last: Thing, text: str, why: str) -> Hit:
        sure = min(first.conf, last.conf)
        if first.lane == "sound" and "name of a sound" in first.sorts:  # every sound is a little like everything
            score *= 1 if sure >= GUESS else 0.6 + sure / 2
        elif sure < UNSURE:
            score *= 0.95
        return Hit(score, first, first.start, max(first.end, last.end), text, why, self.pack)

    def around(self, row: list[Thing], i: int, j: int) -> str:
        """What is said there, with some words before and after it."""
        a, b = i, j
        while a > 0 and i - a < 8 and row[a].start - row[a - 1].end < SILENCE:
            a -= 1
        while b + 1 < len(row) and b - j < 8 and row[b + 1].start - row[b].end < SILENCE:
            b += 1
        said = [t.line for k, t in enumerate(row[a : b + 1], a) if k == a or t is not row[k - 1]]
        return f"“{('' if NO_SPACES.search(said[0]) else ' ').join(said)}”"

    def told(self, hit: Hit) -> str:
        if "video" in hit.thing.sorts:
            return f"the whole video, as a reader saw it: {hit.text}"
        return f"{span({'start': hit.start, 'end': hit.end})}{on_clock(hit.start)} {hit.thing.how} in {self.shot(hit.start)}: {hit.text}" + ("?" if hit.thing.conf < UNSURE and hit.thing.lane == "said" else "")


def hits(timeline: dict, findings: list[dict], phrase: str, least: float = FOUND) -> tuple[bool, list[tuple[float, float, str]]]:
    """Start, end and a line for every time a phrase is said, shown, heard or noted in one pack, in the order of time.

    When it is nowhere, what comes near it, and True: names are misheard and people misquote."""
    here, asked = Searched(timeline, findings), Asked(phrase)
    asked.weigh(here.count())
    found = [h for h in here.hits(asked) if h.score >= NEAR]
    names = [h for h in found if "name of a sound" in h.thing.sorts]
    sure = [h for h in found if h.score >= least and h not in names] + sorted((h for h in names if not h.why), key=lambda h: -h.thing.conf)[:5]
    sure = [h for h in sure if h.thing.lane not in ("picture", "music")] or sure
    rows = sure or sorted((h for h in found if h not in names), key=lambda h: -h.score)[:5]
    return not sure, sorted((h.start, h.end, here.told(h)) for h in rows)


def lines(timeline: dict, findings: list[dict], phrase: str, near: bool = True) -> str:
    """The same as text, or nothing. Word for word if nothing `near` it will do."""
    like, rows = hits(timeline, findings, phrase, FOUND if near else 0.99)
    if like and not (near and rows):
        return ""
    return "\n".join([f"“{phrase}” is not said, shown or heard as measured. Near it:"] * like + [line for *_, line in rows])


# The command


def find(args: list[str]) -> str:
    p = argparse.ArgumentParser(prog="pavfmt find", usage=USAGE, add_help=False)
    p.add_argument("what", nargs="*")
    p.add_argument("--kind", "--type", "--only", "--in", default="")
    p.add_argument("--by", "--who", "--speaker", "--person")
    p.add_argument("--from", "--start", "--after", "--since", type=lambda t: when(t)[0], default=0, dest="start")
    p.add_argument("--to", "--end", "--until", "--before", type=lambda t: when(t)[1], default=math.inf, dest="end")
    p.add_argument("--then")
    p.add_argument("--within", type=lambda t: when(t)[0], default=30_000)
    p.add_argument("--image", "--picture", "--frame", "--screenshot")
    p.add_argument("--max", "--limit", "--top", "-n", type=int, default=10)
    a = p.parse_intermixed_args(args)
    here, phrases = where(a.what)
    if a.start > a.end:
        raise SystemExit("--from comes after --to: nothing lies between them.")
    if a.max < 1:
        raise SystemExit("--max needs a number of 1 or more.")
    if a.image and (phrases or a.by or a.kind):
        raise SystemExit("Look for words or a picture, not for both at once. With --image go --from, --to and --max.")
    place = here[0] if len(here) == 1 else Path(os.path.commonpath([p.resolve() for p in here])) if here else Path(".")
    packs, bare = ([x for row in rows for x in row] for rows in zip(*map(shelf, here or [place])))
    if a.image:
        from . import alike  # it needs the picture libraries, words do not

        return alike.search(packs, a.image, a.start, a.end, a.max)
    filtered = a.kind or a.by or a.start or a.end < math.inf
    if not phrases and not filtered:
        return overview(packs, bare, place)
    books = [Searched(pack.timeline, pack.findings, pack) for pack in packs]
    sorts = kinds(a.kind, books)
    wanted = [filters(book, sorts, a.by, a.start, a.end) for book in books]
    if a.by and not any(wanted):
        raise SystemExit(f"Nobody here is called {a.by}. Who talks: {', '.join(voices(books)) or 'nobody'}.")
    if len(phrases) > 1 and not any(" " in w for w in phrases):  # perhaps one phrase without quotes around it
        whole = " ".join(phrases)
        phrases = [whole] if any(h.sure for h in search(books, wanted, [whole])) else [w for w in phrases if w.lower() not in FILLING] or [whole]
    found = search(books, wanted, phrases) if phrases else everything(books, wanted)
    if a.then:
        found = followed(found, search(books, wanted, [a.then]), a.then, a.within)
    meant = [role for role in sorted(ROLES) if any(root(p.lower()) == role for p in phrases) and any(role in t.sorts for book in books for t in book.things)]
    as_kind = [f"All texts that serve as a {role}, whatever is written on them: pavfmt find {path(place)} --kind {role}" for role in meant]
    glimpsed = ["Not all is in there yet: sounds, people and many texts of a video that had only a quick look are missing. `pavfmt VIDEO` measures them."] * any(pack.quick for pack in packs)
    guessed = [f"No place was given, so {many(len(packs), 'video')} in {place.resolve().name or place.resolve()} {'was' if len(packs) == 1 else 'were'} searched. Name a video or folder first: pavfmt find PLACE \"words\"."] * (not here)
    return "\n".join([report(books, found, phrases, a.max, bare, place, f", then “{a.then}” within {a.within / 1000:g} s" if a.then else ""), *as_kind, *glimpsed, *guessed])


def where(what: list[str]) -> tuple[list[Path], list[str]]:
    """The places to search and the phrases, whichever come first. No place means here."""
    looks = lambda given: re.search(rf"^\S*[\\/]\S*$|\.(pavfmt|{VIDEO})$", given, re.I)
    rest = [w for w in what if w.strip()]
    for i in (0, -1):
        found = []
        while rest and (Path(rest[i]).exists() and (not found or looks(rest[i])) or i == 0 and not found and looks(rest[i])):
            found.append(Path(rest.pop(i)))
        if found:
            return found, rest
    return [], rest


def kinds(asked: str, books: list[Searched]) -> set[str]:
    """What `--kind` means: lanes by any of their names, or sorts of things such as title, whoosh or cut."""
    lanes = {name: lane for lane, names in LANES.items() for name in (lane, *names.split())} | dict.fromkeys(("effect", "effects", "sfx"), "effect")
    there = {sort for book in books for t in book.things for sort in t.sorts} if asked else set()
    found = set()
    for kind in filter(None, re.split(r"[\s,|]+", asked.lower())):
        if kind in lanes:
            found.add(lanes[kind])
        elif mine := {s for s in there if s.lower().replace(" ", "_").startswith(root(kind).replace("-", "_"))}:
            found |= mine
        else:
            raise SystemExit(f"There is no kind {kind!r} here. Take one of: {', '.join(LANES)}, or {', '.join(sorted(there - {'None', '', 'name of a sound'}))}.")
    return found


def voices(books: list[Searched]) -> list[str]:
    return sorted({t.how.removeprefix("said by ") if t.how != "said" else t.by for book in books for t in book.things if t.by})


def filters(book: Searched, kinds: set[str], by: str | None, start: float, end: float) -> Callable[[Thing], bool] | None:
    """Which things of a pack are asked for, or None when who is asked for is not there."""
    who = {t.by for t in book.things if t.by and by and (t.by.lower() == by.lower() or set(cells(by)) <= set(cells(t.how.partition("(")[2])))}
    if by and not who:
        return None
    return lambda t: (not kinds or t.lane in kinds or bool(t.sorts & kinds)) and (not by or t.by in who) and t.start <= end and t.end >= start


def search(books: list[Searched], wanted: list, phrases: list[str]) -> list[Hit]:
    """Everything that is like one of the phrases, best first."""
    if tempo := re.fullmatch(r"(\d+)\s*(?:-|–|to)\s*(\d+)\s*bpm", " ".join(phrases).lower()):
        phrases = [f"{n} bpm" for n in range(int(tempo[1]) + 2, max(int(tempo[1]) + 3, int(tempo[2]) + 1), 4)][:99]  # each finds what is up to 2 away
    there: Counter[str] = Counter()
    for book in books:
        there.update(book.count())

    def run(phrase: str) -> list[Hit]:
        found = []
        for form in dict.fromkeys((phrase, valued(phrase))):
            asked = Asked(form)
            asked.weigh(there)
            for hit in (hit for book, want in zip(books, wanted) if want for hit in book.hits(asked, want)):
                hit.why = hit.why or (f"“{form}” for “{phrase}”" if form != phrase else "")
                found.append(hit)
        return merged(list({(id(h.pack), h.thing.how, h.start, h.end): h for h in sorted(found, key=lambda h: h.score)}.values()))

    best: dict[tuple, Hit] = {}
    for hit in (hit for phrase in phrases for hit in run(phrase)):
        key = id(hit.pack), hit.thing.how, hit.start, hit.end
        if key not in best or hit.score > best[key].score:
            best[key] = hit
    return list(best.values())


def followed(found: list[Hit], later: list[Hit], phrase: str, within: float) -> list[Hit]:
    """Those after which the other thing comes soon, each with when."""
    at = [(id(h.pack), start) for h in later if h.sure for start in (h.start, *h.more)]
    kept = []
    for hit in (h for h in found if h.sure):
        if gaps := [start - hit.start for pack, start in at if pack == id(hit.pack) and 0 < start - hit.start <= within]:
            hit.why = ", ".join(filter(None, [hit.why, f"then “{phrase}” {min(gaps) / 1000:.1f} s later, at {clock(hit.start + min(gaps))}"]))
            kept.append(hit)
    return kept


def everything(books: list[Searched], wanted: list) -> list[Hit]:
    """All that passes the filters, in the order of time."""
    found = []
    for book, want in zip(books, wanted):
        mine = [t for t in book.things if t.lane != "said" and "name of a sound" not in t.sorts] + list(sentences(book.brief)) if want else []
        rows = {(t.how, t.start, t.end, t.line): Hit(1, t, t.start, t.end, t.line, pack=book.pack) for t in mine if want(t)}
        found += sorted(rows.values(), key=lambda h: h.start)
    return found


# What is printed


def merged(found: list[Hit]) -> list[Hit]:
    """Best first, and one where the same is said and shown at once, or shown again and again."""
    kept: list[Hit] = []
    lines: dict[tuple, Hit] = {}
    talked: dict[tuple, Hit] = {}  # by pack and second
    order = list(LANES)
    for hit in sorted(found, key=lambda h: (-round(h.score, 2), order.index(h.thing.lane), h.start)):
        where, lane = id(hit.pack), hit.thing.lane
        now = [(where, s) for s in range(int(hit.start // 1000), int(hit.end // 1000) + 1)] if lane in ("said", "shown") else []
        if (same := lines.get((where, hit.thing.how, hit.text))) and lane != "said":
            same.more.append(hit.start)
        elif other := next((o for at in now if (o := talked.get(at)) and o.thing.lane != lane and o.start < hit.end and hit.start < o.end), None):
            other.also = "also shown on screen" if lane == "shown" else "also said"
        else:
            lines[where, hit.thing.how, hit.text] = hit
            talked |= dict.fromkeys(now, hit)
            kept.append(hit)
    return kept


def report(books: list[Searched], found: list[Hit], phrases: list[str], most: int, bare: list[Path], at: Path, more: str = "") -> str:
    asked = " or ".join(f"“{p}”" for p in phrases) + more
    alone = len(books) == 1
    place = {id(book.pack): n for n, book in enumerate(books)}
    sure = [h for h in found if h.sure]
    each = Counter(id(h.pack) for h in sure)
    if phrases:
        sure.sort(key=lambda h: (-round(h.score, 2), -each[id(h.pack)], place[id(h.pack)]))  # what is found more often in a video is more likely what it is about
    near = sorted((h for h in found if not h.sure and not (sure and "without" in h.why)), key=lambda h: -h.score)[: 5 if not sure else 3] if len(sure) < 3 else []
    near = [h for h in near if h.score >= NEAR] or near[: 0 if sure else 3]
    shown, had = [], Counter()
    for h in sure:
        had[id(h.pack)] += 1
        if len(shown) < most and (alone or had[id(h.pack)] <= max(3, most // len(each))):
            shown.append(h)
    times = sum(1 + len(h.more) for h in sure)
    there = f"in {books[0].pack.timeline['source']['file']}"
    nowhere = there if alone else f"in {len(books)} videos, {lasts(sum(b.pack.timeline['source']['duration'] for b in books))} in all"
    there = there if alone else f"in {len(each)} of {len(books)} videos"
    order = ", best first" if phrases and times > 1 else ""
    out = [f"{asked + ': ' if asked else ''}{many(times, 'time')} {there}{order}" if sure else f"{asked or 'Such a thing'} was not found {nowhere}."]
    out += [f"{n}. {tell_hit(h, books, alone)}" for n, h in enumerate(shown, 1)]
    if len(shown) < len(sure):
        out.append(f"and {len(sure) - len(shown)} more: --max {len(sure)} shows them all, --from, --to, --by and --kind narrow it down.")
    if near:
        out.append("Less sure, perhaps misheard or misspelt:" if sure else "Nearest:")
        out += [f"- {tell_hit(h, books, alone)}" for h in near]
    return "\n".join(out + after(books, shown or near, bool(sure), alone, bare, at))


def tell_hit(hit: Hit, books: list[Searched], alone: bool) -> str:
    book = next(b for b in books if b.pack is hit.pack)
    extra = [hit.why] if hit.why else []
    extra += [hit.also] if hit.also else []
    extra += [f"again at {', '.join(map(clock, hit.more[:6]))}{' and later' if len(hit.more) > 6 else ''}"] if hit.more else []
    line = book.told(hit) + (f" ({'; '.join(extra)})" if extra else "")
    file = hit.pack.timeline["source"]["file"]
    twins = sum(b.pack.timeline["source"]["file"] == file for b in books) > 1  # IMG_0001.mp4 in two folders
    return line if alone else f"{path(hit.pack.folder.with_suffix('')) if twins else file} {line}\n   {closer(hit)}"


def ends(hit: Hit) -> float:
    """When the video of a hit is over."""
    return hit.pack.timeline["source"]["duration"]


def closer(hit: Hit) -> str:
    """The command that shows or plays it."""
    if "video" in hit.thing.sorts:
        return f"pavfmt {path(hit.pack.folder)}"
    if hit.thing.lane in ("sound", "music") or not hit.pack.timeline["source"]["width"]:
        return f"pavfmt listen {path(hit.pack.folder)} {clock(max(0, hit.start - 500))}-{clock(min(hit.end + 500, hit.start + 10_000, ends(hit)))}"
    return f"pavfmt look {path(hit.pack.folder)} {clock((hit.start + hit.end) / 2)}"


def after(books: list[Searched], shown: list[Hit], sure: bool, alone: bool, bare: list[Path], at: Path) -> list[str]:
    """What to do next."""
    out = []
    if shown:
        first = next((h for h in shown if "video" not in h.thing.sorts), None)
        out += [f"Look or listen closer: {closer(first or shown[0])}"] if alone else []
        out += [f"All that happens around it: pavfmt at {path(first.pack.folder)} {clock(max(0, first.start - 5000))}-{clock(min(first.end + 5000, first.start + 15_000, ends(first)))}"] if first and sure else []
    if not sure:
        spoken = Counter(e["data"].get("language") for b in books for e in b.brief.of("speech")[:1])
        foreign = sorted(filter(None, spoken.keys() - {"en", None}))
        out += [f"Spoken in {'it' if alone else 'some of them'}: {', '.join(foreign)}. Search in that language too."] if foreign else []
        out.append("Try one word of it, or several wordings at once: pavfmt find PLACE \"price\" \"cost\" \"how much\".")
        out += unseen([b.pack for b in books], at)
    if bare:
        new, dead = sorted_out(bare)
        out += [f"{many(len(new), 'video')} here without a pack {'was' if len(new) == 1 else 'were'} not searched, such as {path(new[0])}. `pavfmt FOLDER` makes all packs."] if new else []
        out += [f"Not searched, because {'it' if len(dead) == 1 else 'they'} cannot be read: {named(dead)}."] if dead else []
    return out
