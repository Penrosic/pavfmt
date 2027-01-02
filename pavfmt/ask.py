"""The few lines of a pack that bear on a question, for a reader that has no room or no need for the whole brief.

Nothing here understands the question. It takes from it the times, the kinds of things and the words that are asked for, and tells
what was measured there in the words of the brief. What is not known is said, with the command that would show it.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field

from .brief import FULL, NO_SPACES, TRAITS, Brief, clock, doubt, listed, many, measured, span
from .find import FILLING, FOUND, Asked, cells, root, said_by, valued
from .library import path
from .pack import Pack
from .times import on_clock

LITTLE, USUAL, MOST = 500, 1900, 5000  # signs of an answer where nothing is known, usually, and where everything has to be listed
EDGE = 5000  # ms that count as the beginning or the end
NEAR = 1000  # ms to what belongs to a line that was asked for by its words
AROUND = 600  # ms on either side of a moment that is asked about
TOPICS = {  # what a question is about, by the words people use for it: English, German, Spanish, French, Italian, Portuguese, Hindi, Chinese
    "cut": "cut cuts shot shots scene scenes join joins transition transitions dissolve wipe fade edit edits view schnitt schnitte einstellung szene corte cortes plano toma coupe coupes inquadratura taglio cena कट सीन 镜头 剪辑",
    "text": "text texts written write writes writing title titles caption captions subtitle subtitles label labels sign signs line lines read reads typed type types spelled spelling letters print printed heading headline "
    "banner logo card cards score scoreboard poster plaque post hashtag hashtags percent percentage price date website url search result results table chart form emblem ticker badge message messages email note number numbers counter clock button field menu screen screens page slide board stand stands schrift steht titel untertitel beschriftung zeile texto título letrero escrito rótulo texte titre écrit "
    "panneau testo titolo scritta escrita लिखा टेक्स्ट 文字 标题 字幕",
    "said": "say says said saying speak speaks spoken speech talk talks talking tell tells told mention mentions mentioned voice voices sentence sentences phrase narrator speaker commentator transcript quote conversation "
    "dialogue ask asks answer sing sings sung sang singing lyric lyrics word words verbatim explain explains claim according name called sagt sagen gesagt spricht stimme satz erzählt wort dice dicen dijo habla voz frase dit disent parle voix parla voce fala diz "
    "बोला कहा कहता कहती आवाज़ 说 讲",
    "sound": "sound sounds heard hear hears hearing noise noises effect effects whoosh click clicks bell whistle bang boom beep knock pop impact riser thud ring rings background ambience geräusch klang hört ton sonido ruido "
    "oye suena bruit entend rumore suono som ruído ध्वनि 声 听到",
    "silence": "silence silent quiet pause pauses stille silencio pausa silencioso silenzio सन्नाटा 安静 停顿",
    "music": "music song songs melody tune soundtrack tempo bpm beat beats bar bars key chorus verse drop bass drums instrument instruments minor major musik lied takt takte tonart música canción ritmo musique chanson musica "
    "canzone canção संगीत गाना 音乐 歌",
    "camera": "camera pan pans panning zoom zooms tilt tilts tracking handheld kamera schwenk cámara paneo caméra कैमरा",
    "move": "move moves moving movement motion animation animated animate slide slides appear appears appearing disappear disappears vanish vanishes enter enters leave leaves grow grows shrink rotate rotates spin spins bounce "
    "jump jumps jumping land lands fall falls fell roll rolls fly flies drop drops walk walks run runs throw throws open opened closed gone away burst bursts "
    "easing curve speed fast slow slower faster freeze frozen flash flashes blink flicker change changes changed turn turns happen happens direction opens closes bewegt bewegung erscheint verschwindet passiert mueve movimiento "
    "aparece desaparece pasa bouge mouvement apparaît disparaît muove appare हिलता 移动 出现 消失",
    "people": "who person people man woman men women face faces boy girl child children guest player wearing wears hair glasses wer frau mann gesicht quién persona mujer hombre cara qui personne femme homme visage chi donna uomo "
    "quem pessoa mulher homem कौन आदमी औरत 谁 人",
    "colour": "colour color colours colors red green blue yellow white black orange purple pink grey gray brown bright dark brightness farbe couleur colore cor रंग 颜色",
    "loud": "loud loudness louder volume lufs peak peaks level decibel laut lautstärke volumen fuerte alto 音量",
    "file": "file track tracks duration resolution size width height fps frames format portrait landscape dauer länge duración durée durata duração 多长 时长",
    "pointer": "click clicks clicked clicking mouse pointer cursor press pressed tap maus zeiger klick ratón clic souris clique 点击 鼠标",
}
KINDS = {  # the events that answer them
    "cut": ("cut", "transition"),
    "text": ("text",),
    "said": ("speech", "singing", "overlap"),
    "sound": ("effect", "ambience", "silence"),
    "silence": ("silence", "pause", "stop"),
    "music": ("music", "section", "stop", "bass_out", "duck", "fade_in", "fade_out", "silence"),
    "camera": ("camera",),
    "move": ("camera", "move", "appear", "vanish", "change", "freeze", "speed", "flash"),
    "people": ("name",),
    "pointer": ("click", "pointer"),
    "loud": ("fade_in", "fade_out", "duck"),
}
PLAIN = set(  # what says how the answer should look, or where in the picture, and is never what somebody looks for
    "down up out off above below under over behind beside between through into onto after before while during until again once twice just only also even very exactly exact precise order given give gives name named following "
    "appear shown seen visible stand stands standing come comes get gets got go goes start starts begin begins beginning end ends ending stop stops suddenly abruptly briefly clip video film movie picture frame frames second seconds "
    "one two three four five six seven eight nine ten several such other another same different both most more less least many much few own but because if so too still already next previous later earlier new "
    "large small big little long short left right top bottom middle centre center upper lower full whole rest part parts include included including according correct within tolerance about around roughly each together "
    "being been currently can could would should may might must will shall let please question answer option following word-for-word und oder der die das ein eine den dem des im ist sind wird werden wie was wann wo welche welcher welches auf mit für von zu "
    "el la los las un una y o de del en con por para que qué cuándo dónde cómo cuál es son hay le les des du et ou dans avec pour que quoi quand où comment quel quelle est sont il lo gli di che quando dove come quale sono "
    "er sie es wir ihr etwas über sagt etwas man noch schon nur auch sehr wenn dann elle ils nous vous ce cette se ne pas plus très ella ellos nosotros este esta eso algo muy más si pero cuando mientras ele ela eles isso muito mais questo quella molto più se anche os uma no na do da com quando onde como qual é são है हैं का की के को में से पर क्या कब कहाँ कैसे और".split()
)
WEAK = {root(w) for w in "shot shots scene scenes view stand stands line lines number numbers note people person change changes happen happens leave leaves turn turns button page screen board".split()}  # named in passing
COUNTED = {"cut": "shot|cut|fade", "text": "text", "said": "word|voice", "music": "music", "sound": "sound effect", "silence": "silen", "move": "flash"}  # parts of the line of counts
TRACKS = {"cut": ("picture",), "move": ("picture",), "camera": ("picture",), "text": ("text",), "said": ("voice",), "music": ("music",), "sound": ("sound",)}  # where their gaps are told
HEARD = {"said", "sound", "silence", "music", "loud"}
SEEN = {"camera", "move", "people", "colour"}  # what a look at the picture settles
ALL = {root(w) for w in "list every all each times many count total whole complete jede alle todos todas cada tous toutes chaque tutti tutte ogni सभी 所有".split()}
ORDER = {
    word: n
    for n, row in {
        0: "first erste erster primero primera premier première primo prima पहला पहली", 1: "second zweite segundo segunda deuxième", 2: "third dritte tercero tercera troisième",
        3: "fourth vierte", 4: "fifth", 5: "sixth", 6: "seventh", 7: "eighth", 8: "ninth", 9: "tenth", -1: "last final letzte letzter último última dernier dernière ultimo ultima आखिरी",
    }.items()
    for word in row.split()
}  # fmt: skip
TIME = r"(\d{1,2}:\d\d(?::\d\d)?(?:\.\d+)?|\d+(?:\.\d+)?)"
UNIT = r"\s*(?:s\b|secs?\b|seconds?\b|sekunden?\b|segundos?\b|secondes?\b|secondi\b|सेकंड|秒)"
WHOLE = r"what(?:'s| is| was)? (?:it|this|that|(?:this|that|the) (?:video|clip|film|talk)) (?:all )?about|what happens|what goes on|summar\w+|sum (?:it|this) up|gist|overview|tl;?dr|worum geht(?: es|'s)?|zusammenfass\w+|fass\w* .* zusammen|de qué (?:trata|va)|resum\w+|de quoi (?:ça |il )?(?:parle|s'agit)|résum\w+"
TINTS = set("red green blue yellow white black orange purple pink grey gray brown teal".split())
ROLES = {"caption": "caption subtitle", "title": "title heading headline", "scene": "sign board", "ui": "button field menu", "mark": "logo"}  # what people call the texts of each role
LANES = {"note": "a reader saw", "cut": "cuts and joins", "picture": "picture", "text": "text", "said": "said", "sound": "sound", "music": "music", "pointer": "pointer", "whole": "whole video"}


@dataclass
class Line:
    """One thing that can be told."""

    lane: str
    start: float
    end: float
    text: str
    words: list[str]
    event: dict
    about: set[str] = field(default_factory=set)
    score: float = 0.0
    named: float = 0.0  # how much of what is asked for by word it holds, up to 3


class Question:
    """What can be taken from a question: stretches of time, kinds of things, and the words that are left."""

    def __init__(self, text: str, length: float, shots: list[dict]):
        self.text, self.length, self.shots, self.spans = text, length, shots, []
        self.quoted = re.findall(r"[\"“„«]([^\"”“»]{2,80})[\"”“»]", text)
        words = cells(rest := self.times(re.sub(r"\(?\b(?:tolerance|to within|within|\+-|±)\s*[\d.]+\s*(?:s|ms|seconds?)?\b\)?", " ", text.lower())))
        roots = {root(w) for w in words}
        named = {name: roots & {root(w) for w in known.split()} for name, known in TOPICS.items()}
        self.topics = {name: 1.0 if found - WEAK else 0.5 for name, found in named.items() if found}
        if re.search(r"\bwords?\b|\bnames?\b", rest) and re.search(r"\b(?:shown|stands?|screen|picture|visible|written|large|top|bottom|left|right|over|appears?)\b", rest) and not re.search(r"\bword for word\b.*\b(?:says?|said|voice|speak)", rest):
            self.topics["text"] = 1.0  # a word that is to be seen
        if "text" in self.topics and "said" in self.topics and not re.search(r"\b(?:he|she|they|voice|speakers?|narrator|commentator|someone|somebody|man|woman|person|people|who|girl|boy|host|according|said|spoken|words?|sentences?|talks?)\b", rest):
            self.topics["said"] = 0.3  # what does the sign say?
        if self.spans and re.search(r"\b(?:happens?|happening|going on|passiert|pasa|se passe|succede|acontece)\b|होता|发生", rest):
            self.topics = {}  # everything at that time
        self.tints = set(words) & TINTS
        self.marks = set().union(*named.values()) - WEAK  # words that may also stand in the line: whoosh, red, title
        self.when = bool(re.search(r"\b(?:when|what time|which time|what second|wann|cuándo|a qué hora|quand|à quel moment|quando)\b|कब|什么时候|几秒", rest))
        self.all = bool(roots & ALL) or bool(re.search(r"\bin (?:the )?(?:\w+ )?order\b|one after the other|nacheinander|wie viele|cuánt|combien|quant|कितने|多少|几", rest))
        self.turn = next((ORDER[w] for w in words if w in ORDER), None)
        known = {root(w) for name in self.topics for w in TOPICS[name].split()} | ALL
        self.words = [w for w in words if w not in FILLING | PLAIN and w not in ORDER and root(w) not in known and not w.isdigit() and len(w) > 1]

    def times(self, text: str) -> str:
        """Takes the stretches that are asked about out of the question."""
        ms = lambda given: 1000 * sum(60**n * float(part) for n, part in enumerate(reversed(given.split(":"))))

        def take(shape: str, span) -> None:
            nonlocal text
            for hit in list(re.finditer(shape, text)):
                a, b = span(hit)
                if a < min(b, self.length):
                    self.spans.append((max(0, a), min(b, self.length)))
                    text = text.replace(hit[0], " ", 1)

        end = r"(?:the\s+)?(?:very\s+)?(?:end|ende|final|fin|fine)\b"
        timed = lambda hit: ":" in hit[0] or "." in hit[0] or re.search(UNIT, hit[0])
        take(rf"(?<![\w.:]){TIME}(?:{UNIT})?\s*(?:-|–|—|to|and|until|till|bis|und|a|hasta|y|à|et|e|से)\s*(?:about\s+)?{TIME}(?:{UNIT})?(?![\w:])", lambda h: (ms(h[1]), ms(h[2])) if timed(h) else (0, 0))
        take(rf"\b(?:from|after|since|ab|nach|desde|después de|à partir de|après|dopo)\s+(?:about\s+)?{TIME}(?:{UNIT})?(?:\s+(?:to|until|bis|hasta|à|al)\s+{end})?", lambda h: (ms(h[1]), self.length))
        take(rf"\b(?:before|until|up to|vor|bis|antes de|hasta|avant|prima di)\s+(?:about\s+)?{TIME}{UNIT}", lambda h: (0, ms(h[1])))
        take(rf"\b(first|last|ersten|letzten|primeros|últimos|premières|dernières)\s+{TIME}{UNIT}", lambda h: (0, ms(h[2])) if h[1][0] in "fep" else (self.length - ms(h[2]), self.length))
        take(rf"(?:\b(?:at|around|about|near|bei|um|vers)\s+|~\s?)(?:about\s+|around\s+)?(?:second\s+)?{TIME}(?:{UNIT})?|(?<![\w.:]){TIME}{UNIT}", lambda h: (ms(h[1] or h[2]) - AROUND, ms(h[1] or h[2]) + AROUND))
        take(r"\bfirst second\b", lambda h: (0, 1000 + AROUND))
        for hit in re.finditer(r"\bs(?:hot\s+)?(\d{1,3})\b", text):
            if 0 < (n := int(hit[1])) <= len(self.shots):
                self.spans.append((self.shots[n - 1]["start"], self.shots[n - 1]["end"]))
        for hit in re.finditer(r"\b(\w+) (?:shot|scene|picture|einstellung|szene|plano|toma|plan)\b", text):
            if not self.spans and (n := ORDER.get(hit[1])) is not None and n < len(self.shots):
                self.spans.append((self.shots[n]["start"], self.shots[n]["end"]))
        if re.search(r"\b(?:every|each|all|list|times)\b", text):
            return text
        if not self.spans and re.search(r"\b(?:at the (?:very )?(?:start|beginning)|opening|am anfang|al principio|au début)\b|शुरू", text):
            self.spans.append((0, EDGE))
        if not self.spans and re.search(r"\b(?:at the (?:very )?end|ending|am ende|al final|à la fin|alla fine)\b|अंत", text):
            self.spans.append((self.length - EDGE, self.length))
        return text


def lines(b: Brief) -> list[Line]:
    """All that the brief could tell, in its own words, one thing at a time."""
    found, who = [], said_by(b)

    def add(lane: str, e: dict, text: str, *about: str) -> None:
        found.append(Line(lane, e["start"], e["end"], text, cells(text.removeprefix(span(e))), e, set(about)))

    for f in b.findings.values():
        add("note", f | {"kind": "note"}, f["text"] if f["target"] == "video" else f"{span(f)} {f['text']}", "people", "colour", "move", *["file"] * (f["target"] == "video"))
    for e in b.whole_sentences():
        speaker = who.get(str(e["data"].get("speaker") or ""), "").removeprefix("said by ")
        words = b.words(e["start"] - 1, e["end"])
        plain = not any(w["data"].get("said") or w["data"].get("doubt") for w in words) or any(w["data"].get("sung") for w in words) or NO_SPACES.search(e["data"]["text"])
        text = e["data"]["text"] if plain else " ".join(b.marked(w, False).replace("*", "") for w in words)  # with what is unsure, and numbers as they were said
        add("said", e, f"{span(e)}{on_clock(e['start'])} {speaker}{' ' * bool(speaker)}“{text}”{doubt(e)}", "said", "people")
    for kind, events in list(b.kinds.items()):
        about = {name for name, kinds in KINDS.items() if kind in kinds}
        if not about or kind == "speech":
            continue
        lane = "cut" if "cut" in about else next((n for n in ("text", "pointer", "music", "sound", "said") if n in about), "sound" if kind == "pause" else "picture")
        for e in events:
            shot = b.shots[max(0, bisect_right(b.starts, e["start"] + 1) - 1)]["id"] if b.shots else ""
            if kind == "cut":
                line = f"{shot}{doubt(e)}{', a jump in the same framing' * bool(e['data'].get('jump_cut') and not doubt(e))}{b.beat_at(e['start'])}"
            else:
                line = b.told(b.apt(e)) if kind == "effect" else b.plain(e) + (b.look(e) if kind == "text" else f" to {shot}" if kind == "transition" else "")
            add(lane, e, f"{span(e)}{on_clock(e['start'])} {line}", *about, *["colour"] * (kind in ("text", "flash")))
            found[-1].words = [*found[-1].words, *ROLES.get(e["data"].get("role"), "").split()]
    for s in b.shots:
        looks = [s["data"].get("size") or "", *b.people(s["data"]), b.hues(s), *(b.trait(s, key) for key in TRAITS)]
        add("picture", s, f"{span(s)} {s['id']}{' ' * any(looks)}{', '.join(filter(None, looks))}", "people", "colour", "camera", "shot")
    whole, facts = {"kind": "whole", "start": b.start, "end": b.end}, b.facts()
    add("whole", whole, " · ".join(facts[:-1]), "file")
    for part in facts[-1].removeprefix("Counted: ").split(" · "):
        add("whole", whole, part, *(name for name, shape in COUNTED.items() if re.search(shape, part)))
    for part in (*b.whole(), *b.patterns(), *b.timeline.get("warnings", ())):
        roots = {root(w) for w in cells(part.partition(":")[0])[:8]}  # what it is about stands at its beginning
        add("whole", whole, part.removeprefix("- "), *(name for name, known in TOPICS.items() if name not in ("colour", "move") and roots & {root(w) for w in known.split()}))
    return found


def chosen(found: list[Line], q: Question) -> tuple[list[Line], list[str]]:
    """The lines that bear on the question, best first, and the words of it that are nowhere."""
    there: Counter[str] = Counter()
    for line in found:
        there.update(line.words)
    hit: set[str] = set()
    for given, phrase in dict.fromkeys((given, form) for given in (*q.quoted, " ".join(q.words)) for form in (given, valued(given))):
        if not cells(phrase):
            continue
        asked = Asked(phrase)
        asked.weigh(there)
        for line in found:
            if asked.meant.keys().isdisjoint(line.words):
                continue
            line.named = max([line.named, *(3 * score for score, *_ in asked.stretches(line.words, lambda i, j: False))])
            hit |= {asked.words[n] for w in line.words for n in asked.meant.get(w, ())} | (set(cells(given)) if phrase != given and line.named >= 3 * FOUND else set())
    if best := max((line for line in found if line.named >= 3 * FOUND and line.lane in LANES), key=lambda line: line.named, default=None):
        for name in (best.about & {"sound", "text", "music"}) - q.topics.keys():  # a word that names a sound asks about sounds
            q.topics[name] = 0.7
    for line in found:
        named, topic = line.named, max((1.5 * q.topics[name] for name in line.about & q.topics.keys()), default=0)
        topic += 0.6 * min(2, len(q.marks & {root(w) for w in line.words})) * bool(topic)
        if "shot" in line.about:
            topic /= 2
        if q.tints and q.tints.isdisjoint(line.words) and q.topics.keys() & line.about == {"colour"}:
            topic *= 0.4  # a shade may be told by another name
        if line.lane == "whole":
            line.score = named / 2 + topic * (0.9 if q.all or not q.spans else 0.3)
        elif not q.spans:
            line.score = named + topic
        elif any(line.start <= b and line.end >= a for a, b in q.spans):
            line.score = named + topic + (1 if topic or not q.topics or named > 1 else 0.3)
        else:
            line.score = named / 4
    if q.turn is not None:
        for lane in {line.lane for line in found if line.about & q.topics.keys()} - {"whole"}:
            row = sorted((line for line in found if line.lane == lane and line.about & q.topics.keys() and "shot" not in line.about and line.score > 1), key=lambda line: line.start)
            for line in row[max(0, q.turn - 1) : q.turn + 2] if q.turn >= 0 else row[-2:]:
                line.score += 1
    return sorted((line for line in found if line.score > 0.3), key=lambda line: (-line.score, line.start)), [w for w in q.words if w not in hit]


def in_short(b: Brief, found: list[Line]) -> str:
    """What a video is about, as far as it says so itself: what a reader noted, what is said first and last, and the largest titles. Nothing when it is silent and without titles."""
    said, notes = [line for line in found if line.event["kind"] == "speech"], [line for line in found if line.lane == "note"][:8]
    parts = said if sum(len(line.text) for line in said) <= USUAL else [said[0], said[-1]]
    titles = sorted((line for line in found if line.event["kind"] == "text" and line.event["data"].get("role") == "title"), key=lambda line: -line.event["data"].get("height", 0))[:6]
    rows = [(LANES["note"], notes), ("said" if parts is said else f"said first and last, of {len(said)} sentences", parts), ("largest titles", sorted(titles, key=lambda line: line.start))]
    return "\n".join(f"{name}: {' · '.join(line.text for line in row)}" for name, row in rows if row)


def ask(pack: Pack, question: str) -> str:
    b = Brief(pack.timeline, pack.findings, FULL, *measured(pack.timeline["source"]), every=True)
    q = Question(question, b.end, b.shots)
    bare, whole = re.subn(WHOLE, " ", question.lower())
    rest = Question(bare, b.end, b.shots)  # "what happens when the bell rings" asks for the bell
    if whole and not q.spans and q.turn is None and not rest.words and 1.0 not in rest.topics.values() and (short := in_short(b, lines(b))):
        return f"{b.source['file']}, {clock(b.source['duration'])} s, {many(len(b.shots), 'shot')}.\n{short}\nThis is only what it says itself. All that was measured, and the pictures to open: pavfmt {path(pack.folder)}"
    ranked, nowhere = chosen(found := lines(b), q)
    lost = bool(q.words) and len(nowhere) == len(q.words) and not q.spans and not any(sure == 1 and name not in SEEN for name, sure in q.topics.items())
    room, kept = LITTLE if lost else MOST if q.all or any(b - a > 4 * AROUND for a, b in q.spans) else USUAL, []
    exact = [line for line in ranked if line.named >= 3 * FOUND and line.lane != "whole"]
    if exact and not q.all and not q.spans and q.turn is None:
        beside = lambda line: any(line.lane == e.lane and line.about & q.topics.keys() and line.start < e.end + NEAR and line.end > e.start - NEAR for e in exact[:3])
        ranked = [line for line in ranked if line.named > 0.75 * exact[0].named or line.lane == "note" or beside(line)]  # the answer often stands right beside it
    for line in ranked:
        if line.score < min(1, 0.25 * ranked[0].score) or room < 60:
            break
        if len(line.text) <= room or not kept:
            kept.append(line)
            room -= len(line.text) + 3
    if not exact and not lost and not (q.topics and q.topics.keys() <= HEARD) and not any(line.lane not in ("whole", "note") for line in kept):  # nothing that is asked for was measured: what there is
        kept += [line for line in found if "shot" in line.about and line not in kept][:12]
    tied = "said" in q.topics and bool(q.topics.keys() & {"sound", "cut", "music", "pointer", "move"}) and not q.all  # which word is said when the bell rings?
    for line in kept:
        if line.event["kind"] != "speech":
            continue
        if tied:
            line.text = b.sentence(line.event)
        elif q.when and line.score > 2:
            line.text += spoken_at(b, line, q)
    told = [f"{b.source['file']}, {clock(b.source['duration'])} s{', ' + many(len(b.shots), 'shot') if b.shots else ''}."]
    for lane, name in LANES.items():
        if row := sorted((line for line in kept if line.lane == lane), key=lambda line: (line.start, line.end)):
            told.append(f"{name}: {' · '.join(line.text for line in row)}")
    here = {id(line) for line in kept}
    if more := [line for line in ranked if id(line) not in here and line.lane != "whole" and "shot" not in line.about and line.about & q.topics.keys() and line.score >= min(1, 0.25 * ranked[0].score)]:
        first, last = min(line.start for line in more), max(line.end for line in more)
        told.append(f"Not all is here, {len(more)} more of this kind were left out: pavfmt at {path(pack.folder)} {clock(first)}-{clock(last)}")
    return "\n".join([*told, *after(pack, b, q, [] if lost else kept, nowhere)])


def spoken_at(b: Brief, line: Line, q: Question) -> str:
    """When the words that are asked for are said, inside a sentence."""
    words = b.words(line.event["start"] - 1, line.event["end"])
    row = [(word, w) for w in words for word in cells(w["data"]["text"])]
    for phrase in (*q.quoted, " ".join(q.words)):
        asked = Asked(phrase)
        asked.weigh(Counter(word for word, _ in row))
        for _, i, j, _ in asked.stretches([word for word, _ in row], lambda i, j: j - i > 2 * len(asked.words))[:1] if asked.words else ():
            return f" (“{' '.join(dict.fromkeys(w['data']['text'] for _, w in row[i : j + 1]))}” at {clock(row[i][1]['start'])})"
    return ""


def after(pack: Pack, b: Brief, q: Question, kept: list[Line], nowhere: list[str]) -> list[str]:
    """What is not known, and the one command that would tell it."""
    empty = [name for name, sure in q.topics.items() if sure == 1 and not any(name in line.about and not re.match("(no|0) ", line.text) for line in kept)]
    known = {root(w) for name in empty for w in TOPICS[name].split()}
    absent = [line.split(":")[0] for line in b.timeline.get("absent", ()) if known & {root(w) for w in cells(line)}]
    out = [f"Looked for, not found: {' · '.join(absent[:3])}."] if absent else []
    tracks = {track for name in q.topics for track in TRACKS.get(name, ())}
    gaps = [e for e in b.of("gap") if e["track"] in tracks and (not q.spans or any(e["start"] <= z and e["end"] >= a for a, z in q.spans))]
    if gaps:
        whole = lambda e: e["end"] - e["start"] > 0.9 * b.length
        out.append(f"May be missing: {' · '.join(('' if whole(e) else span(e) + ' ') + e['data']['what'] for e in gaps[:4])}{f' · and {len(gaps) - 4} more' if len(gaps) > 4 else ''}.")
    if nowhere:
        spoken = next((e["data"].get("language") for e in b.of("speech")), None)
        out.append(f"Nowhere in what is said, shown, heard or noted: {listed([f'“{w}”' for w in nowhere[:6]])}.{f' It is spoken in {spoken}: ask with its words too.' if spoken and spoken != 'en' or spoken and not q.text.isascii() else ''}")
    timed = [line for line in kept if line.lane not in ("whole", "note")]
    if q.topics and not q.topics.keys() & SEEN and timed and not nowhere:
        return out
    if q.spans or timed:
        when = [(a + b) / 2 for a, b in q.spans[:3]] or [(line.start + line.end) / 2 for line in timed[:3]]
        return [*out, f"To see it: pavfmt look {path(pack.folder)} {' '.join(dict.fromkeys(map(clock, sorted(when))))}"] if b.source["width"] else out
    sheets = [p for p in b.timeline.get("pictures", []) if p["kind"] == "sheets"]
    if sheets:
        out.append(f"To see it, open {path(pack.folder / sheets[0]['file'])}{f' and {len(sheets) - 1} more beside it' if len(sheets) > 1 else ''}, {sum(p['tokens'] for p in sheets):,} tokens.")
    return out
