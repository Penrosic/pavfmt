"""Who is who: which voice belongs to which face, and what a person is called.

Works on finished events. A wrong name is worse than none: every name carries the signs it rests on, and is sure only when two kinds of sign agree.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np

from .core import Event, Job

MEASURED = ("pitch", "level", "stretch", "stressed", "tone")  # against the norm of a voice
EDGE = 100  # ms, how far a line may outlast the shots of its person
FEW = 4  # other lines beside a name plate; more is a page
FAR = {"long shot", "extreme long shot"}  # a face too small to be what a line is about
PARTICLES = set("al bin da de del den der di do dos du el ibn la le van von y zu".split())
NO_NAMES = set(
    """a about after again all am an and any are as at back be because before best better big but by can come coming day days did do does don't down each end even every for free from full get go going
    good great had has have he her here him his how i if in into is isn't it its it's just know last less let let's life like little live long look made make many me more most much must my need never
    new next no not nothing now of off old on once one only open or our out over own part right same say says see she should since so some soon still stop such take than thank thanks that the their
    them then there these they thing things think this those three time to today too top try two under until up us use very want was we week were what when where which while who why with without
    work world year years yes you your
    academy agency airport animation app association avenue bank beach book bridge building bureau café center centre challenge channel chapter church city class climate club college committee company
    conference council country county course court daily data department design edition energy episode event express family festival film forum foundation fund gallery game games garden general global
    government group guide history hospital hotel house institute international island journal kitchen lab lake league lesson library limited machine magazine management map market media meeting method
    ministry model money morning motion mountain movie museum music national nature network news north office official park parliament party plan police press product production program project public
    question questions radio railway recipe report research resort restaurant review river road room routine rule rules sale school science season section security series service services shop
    show social society software sound south space special sports square stadium station step stories story street strike studio studios summer summit system team tech technology television theatre
    tip tips tour tower town trade trailer training travel tree tutorial tv union university update version video village vision war water weather website west winter workshop
    account add apply buy cancel chat click close comment contact copy delete details done download edit email export file follow home insert join learn login log menu message options page paste
    photos play preview price profile save search select send settings share start submit subscribe upload window""".split()
)
ROLES = set(
    """actor actress analyst architect artist assistant astronaut attorney author captain ceo cfo chair chairman chairwoman chef chief client coach co-founder correspondent cto curator customer dancer
    dentist designer developer director doctor driver economist editor engineer entrepreneur expert farmer firefighter founder governor guest historian host interpreter journalist judge lawyer leader
    lecturer manager mayor mechanic minister musician narrator nurse officer operator owner participant partner patient photographer physician physicist pilot player president producer prof professor
    programmer psychologist reporter representative researcher resident scientist secretary senator singer specialist spokesman spokesperson spokeswoman student surgeon teacher technician therapist
    trainer translator veteran volunteer winner worker writer""".split()
)
PEOPLES = set(  # with languages and faiths: "I'm Swedish" names nobody
    """afghan african afrikaans albanian algerian american amharic andalusian anglican angolan arab arabian arabic argentine argentinian armenian asian assyrian australian austrian azerbaijani aztec
    bahamian bahraini bangladeshi baptist barbadian basque bavarian belarusian belgian belizean bengali beninese berber bhutanese bolivian bosnian brazilian breton british bruneian buddhist bulgarian
    burmese burundian calvinist cambodian cameroonian canadian cantonese caribbean catalan catholic chadian chechen cherokee chilean chinese christian colombian congolese coptic cornish corsican creole
    croatian cuban cypriot czech danish dominican dutch ecuadorian egyptian emirati english eritrean estonian ethiopian european evangelical fijian filipino finnish flemish french gabonese gaelic galician
    gambian georgian german ghanaian greek greenlandic grenadian guatemalan guinean gujarati guyanese haitian hausa hawaiian hebrew hindi hindu hispanic honduran hungarian icelandic igbo indian indonesian
    inuit iranian iraqi irish islamic israeli italian ivorian jain jamaican japanese javanese jewish jordanian kannada kazakh kenyan khmer korean kosovan kurdish kuwaiti kyrgyz lankan lao laotian latin
    latina latino latvian lebanese leonean liberian libyan lithuanian lutheran luxembourgish macedonian malagasy malawian malay malayalam malaysian maldivian malian maltese mandarin maori marathi
    mauritanian mauritian mayan mennonite methodist mexican moldovan mongolian montenegrin mormon moroccan mozambican muslim namibian native navajo nepalese nepali nicaraguan nigerian nigerien nordic
    norwegian omani orthodox pagan pakistani palestinian panamanian papuan paraguayan parsi pashto pentecostal persian peruvian polish polynesian portuguese presbyterian protestant punjabi qatari quaker
    quechua rican romani romanian russian rwandan salvadoran samoan sardinian saudi scandinavian scottish senegalese serbian shia sicilian sikh sindhi singaporean sinhala sinhalese slavic slovak slovene
    slovenian somali spanish sudanese sufi sunni surinamese swahili swedish swiss syrian taiwanese tajik tamil tanzanian taoist tatar telugu thai tibetan tongan trinidadian tunisian turkish turkmen
    ugandan ukrainian urdu uruguayan uyghur uzbek venezuelan vietnamese welsh xhosa yemeni yiddish yoruba zambian zealander zimbabwean zulu""".split()
)
LEANING = re.compile(r"\w{3,}(?:ian|ean|ican|ese|ish|ist|ic|ite)")  # how a people, a faith or a leaning ends, and now and then a name
TITLES = "Dr|Mr|Mrs|Ms|Prof"
WORD = rf"(?:St\.\s+)?(?!(?:{TITLES}|St)\b)[A-ZÀ-ÞŁŚŠŽČ][\w'’-]*"
INTRODUCED = re.compile(
    rf"(?:(?P<hello>\b(?i:hi|hello|hey|hola|hallo|bonjour|ciao)\b[^.?!]{{0,20}})?\b(?i:i'm|i am)|(?P<name>\b(?i:my name is|my name's|me llamo|mi nombre es|je m'appelle|ich heiße|mein name ist|mi chiamo|meu nome é)))"
    rf"\s+(?:(?:{TITLES})\.?\s+)*(?P<who>{WORD}(?:\s+{WORD}){{0,2}})(?=[,.!?]|\s+(?:and|from|with|here|y|et|und|e)\b|$)"
)
QUOTED = re.compile(r"\b(?i:said|says|say|goes|like|told \w+)\W*$")  # before a greeting: it is somebody else's
THANKED = re.compile(rf"\b(?i:thanks|thank you|over to you|welcome)(?: so much| very much)?,?\s+(?:(?:{TITLES})\.?\s+)*({WORD})(?=[,.!?]|$)")


@dataclass
class Span:
    """A stretch of shots with one face in view, always the same one."""

    start: float
    end: float
    person: int
    photo: bool


@dataclass
class Who:
    """A name and what speaks for it: (sign, ms)."""

    name: str
    person: int = 0
    speaker: str = ""
    about: str = ""
    signs: list[tuple[str, float]] = field(default_factory=list)


def run(job: Job) -> None:
    spans = alone(job.of("shot"))
    settle(job, spans)
    part(job, spans)
    for w in people(job, spans):
        at = next(at for sign, at in w.signs if sign != "talks")
        job.events.append(Event("picture", "name", at, at, 0.95 if sure(w) else 0.5, 0, "names", told(w)))


def told(w: Who) -> dict:
    data = {"name": w.name, "sure": sure(w), "signs": [{"sign": sign, "at": round(at)} for sign, at in w.signs]}
    return data | {k: v for k, v in (("person", w.person), ("speaker", w.speaker), ("about", w.about)) if v}


def sure(w: Who) -> bool:
    kinds = {sign for sign, _ in w.signs}
    return "says" in kinds or "plate" in kinds and bool(kinds & {"series", "role", "maybe says", "called"})


def alone(shots: list[Event]) -> list[Span]:
    found: list[Span] = []
    for shot in shots:
        d = shot.data
        if d.get("faces") != 1 or not (who := (d.get("people") or [{}])[0].get("person")) or d.get("size") in FAR:
            continue
        if found and found[-1].person == who and shot.start - found[-1].end < 1:
            found[-1].end = shot.end
            found[-1].photo &= d.get("made") == "still"
        else:
            found.append(Span(shot.start, shot.end, who, d.get("made") == "still"))
    return found


def shared(a: Event | Span, b: Event | Span) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


# ---- a voice that speaks out of several faces


@dataclass
class Piece:
    """What one person says without a break: words of one line while one face is alone in view, or while none is (person 0)."""

    words: list[Event]
    person: int

    start = property(lambda self: self.words[0].start)
    end = property(lambda self: self.words[-1].end)


def settle(job: Job, spans: list[Span]) -> None:
    """Gives a voice of few words, which may be another one, to that one, unless each of the two has faces of its own."""
    faces: dict[str, set[int]] = defaultdict(set)
    for line in job.of("speech"):
        faces[line.data["speaker"]] |= {s.person for s in spans if not s.photo and shared(line, s) > 0.6 * (line.end - line.start)}
    given: dict[str, str] = {}
    for line in job.of("speech"):
        who, other = line.data["speaker"], line.data.pop("maybe", None)
        if other and not (faces[who] and faces[other] and not faces[who] & faces[other]):
            given[who] = other
    if not given:
        return
    for who in given:
        while given[who] in given:
            given[who] = given[given[who]]
    lines: list[Event] = []
    heard, before = {id(line): line.data["speaker"] for line in job.of("speech")}, None
    for e in job.of("speech", "word", "overlap"):
        if e.data.get("speaker") in given:
            e.data = {k: v for k, v in e.data.items() if k not in MEASURED} | {"speaker": given[e.data["speaker"]]}
    for line in job.of("speech"):
        if before and heard[id(before)] != heard[id(line)] and goes_on(lines[-1], line):
            words = own_words(job, lines[-1]) + own_words(job, line)
            lines[-1] = told_by(lines[-1], words)
        else:
            lines.append(line)
        before = line
    renumber(job, lines)


def goes_on(line: Event, after: Event) -> bool:
    """One unfinished sentence that was told as two because two voices were heard in it."""
    from .speech import ends

    return line.data["speaker"] == after.data["speaker"] and line.data["language"] == after.data["language"] and not ends(line.data["text"]) and after.start - line.end < 1000


def part(job: Job, spans: list[Span]) -> None:
    """Gives every face its own voice, where in this video each face says its own sentence and yet one voice was heard for several."""
    lines, spans = job.of("speech"), [s for s in spans if not s.photo]
    pieces = [cut(own_words(job, line), spans) for line in lines]
    near = [i for i, line in enumerate(lines) if sum(shared(line, s) for s in spans) > 200]
    own = [i for i in near if pieces[i] and all(p.person for p in pieces[i])]
    if len(own) < 4 or len(own) < 0.7 * len(near) or len({p.person for i in own for p in pieces[i]}) < 3:
        return
    mine: dict[str, list[Piece]] = defaultdict(list)
    for line, parts in zip(lines, pieces):
        mine[line.data["speaker"]] += parts
    mine = {voice: parts for voice, parts in mine.items() if len({p.person for p in parts if p.person}) > 1}
    if not mine:
        return
    from .voices import Fingerprint

    prints = Fingerprint()
    for voice, parts in mine.items():
        for part, group in zip(parts, several(job.mono16, parts, prints)):
            for w in part.words:
                w.data["speaker"] = f"{voice}.{group}"
    retell(job, set(mine))


def own_words(job: Job, line: Event) -> list[Event]:
    return [w for w in job.of("word") if line.start - 1 <= w.start < line.end and w.data["speaker"] == line.data["speaker"]]


def cut(words: list[Event], spans: list[Span]) -> list[Piece]:
    """A line as one piece when one face is there for most of it, else cut where the faces change, if no word runs over that."""
    if not words:  # a caption gave them to the line before
        return []
    line = Event("voice", "speech", words[0].start, words[-1].end)
    most = max(spans, key=lambda s: shared(s, line), default=None)
    if most and shared(most, line) > 0.6 * (line.end - line.start):
        return [Piece(words, most.person)]
    pieces: list[Piece] = []
    for w in words:
        s = next((s for s in spans if s.start <= (w.start + w.end) / 2 < s.end), None)
        if not s or w.start < s.start - EDGE or w.end > s.end + EDGE:
            return [Piece(words, 0)]
        if not pieces or pieces[-1].person != s.person:
            pieces.append(Piece([], s.person))
        pieces[-1].words.append(w)
    return pieces


def several(sound: np.ndarray, pieces: list[Piece], prints) -> list[int]:
    """One number per person: other faces speak against one voice, a sure likeness of the voice for it."""
    from .voices import RATE, group, same_voice

    length = np.array([max((p.end - p.start) / 1000, 0.2) for p in pieces])
    marks = np.stack([prints(sound[int(p.start / 1000 * RATE) :][: int(min(n, 10) * RATE)]) for p, n in zip(pieces, length)])
    who = np.array([p.person for p in pieces])
    known = np.multiply.outer(who > 0, who > 0)
    face = np.where(np.equal.outer(who, who), 3, -6) * np.clip(np.minimum.outer(length, length) / 1.5 - 1 / 3, 0, 1) * known  # half a second of voice proves nothing against it
    return group(same_voice(marks @ marks.T, length, np.arange(len(who)), who, np.zeros(len(who))) + face).tolist()


def retell(job: Job, parted: set[str]) -> None:
    """Lines and names of the voices after some were parted. What was measured against the norm of a mixed voice is dropped."""
    lines = []
    for line in job.of("speech"):
        if line.data["speaker"] not in parted:
            lines.append(line)
            continue
        words = [w for w in job.of("word") if line.start - 1 <= w.start < line.end and w.data["speaker"].split(".")[0] == line.data["speaker"]]
        runs: list[list[Event]] = []
        for w in words:
            if not runs or runs[-1][-1].data["speaker"] != w.data["speaker"]:
                runs.append([])
            runs[-1].append(w)
        lines += [told_by(line, run) for run in runs]
        for w in words:
            w.data = {k: v for k, v in w.data.items() if k not in MEASURED}
    renumber(job, lines)


def told_by(line: Event, words: list[Event]) -> Event:
    """A line with these words in place of its own."""
    data = {k: v for k, v in line.data.items() if k not in ("tone", "wpm")} | {"speaker": words[0].data["speaker"]}
    data["text"] = ("" if data["language"] in ("zh", "ja") else " ").join(w.data["text"] for w in words)
    if "wpm" in line.data:
        data["wpm"] = round(60000 * len(words) / max(words[-1].end - words[0].start, 100))
    return replace(line, start=words[0].start, end=words[-1].end, data=data)


def renumber(job: Job, lines: list[Event]) -> None:
    """Puts these lines in place of the old ones and numbers the voices by who speaks first."""
    lines.sort(key=lambda e: e.start)
    names = {old: f"V{i + 1}" for i, old in enumerate(dict.fromkeys(e.data["speaker"] for e in lines))}
    job.events = [e for e in job.events if e.kind != "speech"] + lines
    for e in job.of("speech", "word", "overlap"):
        if "speaker" in e.data:
            e.data["speaker"] = names.get(e.data["speaker"], e.data["speaker"])


# ---- what they are called


def is_name(text: str) -> bool:
    """Two to four words that all begin with a capital, and none of the words that headings, menus and firms are made of."""
    words = text.split()
    real = [w for w in words if w.lower() not in PARTICLES]
    fits = lambda w: re.fullmatch(r"[^\W\d_]\.|[^\W\d_]{2,}(?:['’-][^\W\d_]+)*", w) and w[0].isupper() and w.lower() not in NO_NAMES
    return 2 <= len(real) <= 4 >= len(words) and len(max(real, key=len)) < 16 and all(map(fits, real))


def people(job: Job, spans: list[Span]) -> list[Who]:
    """Everybody with a name."""
    found = plates(job, spans)
    talk = talking(job.of("speech"), spans)
    for w in found:
        if voice := talk.get(w.person):
            w.speaker = voice
            w.signs.append(("talks", next(e.start for e in job.of("speech") if e.data["speaker"] == voice)))
    for line in job.of("speech"):
        if (match := INTRODUCED.search(line.data["text"])) and not QUOTED.search(line.data["text"][: match.start()]):
            introduced(found, match, line, spans)
        if match := THANKED.search(line.data["text"]):
            after = next((e.data["speaker"] for e in job.of("speech") if e.start > line.start and e.data["speaker"] != line.data["speaker"]), None)
            for w in found:
                if match[1].lower() in w.name.lower().split():
                    if w.speaker == line.data["speaker"]:
                        w.speaker, w.signs = "", [s for s in w.signs if s[0] != "talks"]  # nobody thanks himself
                    elif w.speaker == after:
                        w.signs.append(("called", line.start))
    return [w for w in found if sure(w) or w.signs[0][0] == "maybe says"]  # a lone line beside a face is as often a misread sign


def introduced(found: list[Who], match: re.Match, line: Event, spans: list[Span]) -> None:
    """Takes down that somebody said his own name."""
    name, speaker = match["who"], line.data["speaker"]
    if any(w.lower() in NO_NAMES | PEOPLES | ROLES for w in name.split()):
        return
    seen = next((s.person for s in spans if shared(s, line) > 0.75 * (line.end - line.start) and not s.photo), 0)
    w = next((w for w in found if name.lower().split()[0] in w.name.lower().split() and (w.speaker == speaker or seen and w.person == seen)), None)
    if not w:
        w = Who(name)
        found.append(w)
    w.person, w.speaker = w.person or seen, w.speaker or speaker
    w.signs.append(("says" if match["name"] or match["hello"] and not LEANING.fullmatch(name) else "maybe says", line.start))
    if seen and w.person == seen:
        w.signs.append(("in view", line.start))


def talking(lines: list[Event], spans: list[Span]) -> dict[int, str]:
    """The voice that talks while a face is alone in view, where it is nearly the only one and hardly talks over other lone faces."""
    time: dict[tuple[int, str], float] = defaultdict(float)
    for line in lines:
        for s in spans:
            if not s.photo and (both := shared(s, line)):
                time[s.person, line.data["speaker"]] += both
    found = {}
    for (person, voice), t in time.items():
        here = sum(v for (p, _), v in time.items() if p == person)
        there = sum(v for (_, o), v in time.items() if o == voice)
        if t > 300 and t > 0.8 * here and t > 0.6 * there:
            found[person] = voice
    return found


def plates(job: Job, spans: list[Span]) -> list[Who]:
    """Lines that look like a name and come and go with the only face in view."""
    texts = [e for e in job.of("text") if e.data.get("role") not in ("caption", "mark")]
    ties: list[tuple[Event, int]] = []
    for e in texts:
        if e.data.get("role") not in ("label", "title") or not is_name(e.data["text"]):
            continue
        near = [s for s in spans if shared(s, e) > EDGE]
        middle = (e.start + e.end) / 2
        beside = [o for o in texts if o is not e and o.start <= middle <= o.end]
        if len({s.person for s in near}) == 1 and sum(shared(s, e) for s in near) > e.end - e.start - 2 * EDGE and len(beside) <= FEW and not any(is_name(o.data["text"]) and below(o, e) for o in beside):
            ties.append((e, near[0].person))
    found: dict[tuple[str, int], Who] = {}
    for e, person in ties:
        line = next((o for o in texts if below(e, o)), None)
        role = line and ROLES & set(re.findall(r"[\w-]+", line.data["text"].lower()))
        if e.data["role"] == "title" and not role:  # a large line is as likely a heading
            continue
        w = found.setdefault((e.data["text"].lower(), person), Who(e.data["text"], person))
        w.signs.append(("plate", e.start))
        w.about = line.data["text"] if line else w.about
        if role:
            w.signs.append(("role", line.start))
        if any(other != person and o.data["text"].lower() != e.data["text"].lower() and alike(e, o) for o, other in ties):
            w.signs.append(("series", e.start))
    names = defaultdict(set)
    for name, person in found:
        names[person].add(name), names[name].add(person)
    return [w for (name, person), w in found.items() if len(names[person]) == len(names[name]) == 1]  # two names for one face, or two faces for one name: neither is told


def below(above: Event, e: Event) -> bool:
    """The second line of a plate: right under the first, from the same edge or centre, up at about the same time."""
    a, b = above.data["box"], e.data["box"]
    return abs(above.start - e.start) < 600 and 0 <= b[1] - a[1] - 0.5 * a[3] < 2.5 * a[3] and (abs(a[0] - b[0]) < a[3] or abs(a[0] + a[2] / 2 - b[0] - b[2] / 2) < a[3])


def alike(a: Event, b: Event) -> bool:
    """Two small plates of one style: letters of one height, in one row, from the same edge or centre."""
    (x, y, w, h), (p, q, r, s) = a.data["box"], b.data["box"]
    size = max(a.data["height"], b.data["height"])
    return a.data["role"] == b.data["role"] == "label" and size < 1.35 * min(a.data["height"], b.data["height"]) and abs(y + h / 2 - q - s / 2) < size and (abs(x - p) < size or abs(x + w / 2 - p - r / 2) < size)
