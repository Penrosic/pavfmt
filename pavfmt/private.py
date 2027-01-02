"""Private things in a video that a stranger could use: what was read and heard, held against what such things look like."""

from __future__ import annotations

import os
import re
from itertools import chain, pairwise
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from .pack import typed

if TYPE_CHECKING:
    from .pack import Pack

SHOTS = 60  # up to so many, a frame of each is searched for codes in full size
SIGNS = r"[\w./+=-]"
KEYS = r"sk-|pk_|rk_|sk_|gh[pousr]_|github_pat_|glpat-|xox[abpr]-|AKIA|ASIA|AIza|SG\.|hf_|npm_|shpat_|ya29\.|eyJ"  # how the keys of well known services begin
ENDS = "com|org|net|edu|gov|info|io|dev|app|ai|co|eu|de|at|ch|fr|es|it|nl|be|pt|br|in|uk|us|ca|au|jp|kr|cn|ru|pl|se|no|dk|fi|ie|mx|ar|tr"
SHAPES = {  # in this order: a card is no phone number too
    "a password or key": r"(?<=://)[^\s:/@]*:[^\s/@]+(?=@)",
    "a key": rf"(?<![\w-])(?:{KEYS}){SIGNS}{{12,}}|hooks\.slack\.com/services/[\w/]+|discord(?:app)?\.com/api/webhooks/[\w/-]+|-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "a code to sign in": r"(?<!\w)(?:[A-Z]-)?\d{4,8}(?= (?:is your|ist dein|ist ihr|es tu|est votre) [\w -]*code)",
    "an e-mail address": rf"[\w.+%-]+ ?(?:@|[(\[]at[)\]]) ?[\w-]+(?:\.[\w-]+)*(?:\.[a-zA-Z]{{2,}}|(?: \.|,)(?:{ENDS})\b)",
    "a user name": r"(?:[A-Za-z]: ?\\Users\\|/Users/|/home/)[\w.-]+|(?<![\w.@/-])[A-Za-z_][\w.-]*@[\w-]+(?:\.local)?(?=:[~/]| ?[~%$#](?:\s|$|/))",
    "a bank account number": r"(?<!\w)[A-Z]{2}\d{2}(?: ?[A-Z\d]{4}){2,7}(?: ?[A-Z\d]{1,3})?(?!\w)",
    "a card number": r"(?<![\w.,+-])(?:\d{4}(?:[ -]?\d{4}){2}[ -]?\d{1,7}|3[47]\d{2}[ -]?\d{6}[ -]?\d{5})(?![\w,-])",
    "a number of somebody's papers": r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])",
    "the address of a computer": r"(?<![\w.])(?<!ersion )(?:\d{1,3}\.){3}\d{1,3}(?![\w.])|(?<![\w:.])(?:[\da-fA-F]{1,4}:){2,7}(?::?[\da-fA-F]{1,4})(?::[\da-fA-F]{1,4})*(?![\w:])",
    "a phone number": r"(?:(?<=[^\W\d]:)|(?<![\w.,:/+-]))(?<!\d )(?:(?:\+\d{1,3}|\(0?\d{1,5}\)|0\d{2,5}|(?:1[ .-])?\d{3}(?=[ .-]\d{3}[ .-]\d{4}(?!\d)))(?:[ ./-]?\(?\d+\)?)+"
    r"|[6-9]\d{4} \d{5}|1[3-9]\d[ -]\d{4}[ -]\d{4}|0[1-9](?:[ .]\d\d){4})(?![\w,:-]| \d)",
    "a street address": r"(?<![\w.])\d{1,5}[a-zA-Z]? (?:[A-Z][\w'-]+ ){1,3}(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Terrace|Crescent)\b(?!\. [A-Z])"
    r"|\b[A-ZÄÖÜ][\w-]+(?:straße|strasse|str\.|weg|allee|gasse| Straße| Allee) \d{1,4}[a-z]?\b",
}
NUMBER = r"(?: (?i:no|nr|number|code)\b)?\W{0,3}(?:(?:is|ist|lautet|es|est|é)\b)?\W{0,3}"
WORDS = "pass ?word|passwort|passphrase|mot de passe|contraseña|senha|wachtwoord|hasło|пароль|密码|密碼|パスワード|비밀번호|पासवर्ड"  # for a password
SECRET = r"(?=\S*\d)(?=\S*[^\W\d])[^\s•*●…\"',;()\[\]{}<>]{6,}(?![(\[])"
LABELS = [  # what stands before a thing that alone could be anything
    ("a card's secret number", rf"(?i:\b(?:cvv2?|cvc2?|csc|security code|prüfziffer)){NUMBER}", r"\d{3,4}(?!\d)"),
    ("a code to sign in", rf"(?:\b(?:PIN|OTP|TAN)\b|(?i:\bpass ?code|(?:verification|confirmation|security|log-?in|sign-?in|one-?time|access|authenti\w+|bestätigungs|sicherheits|einmal)[ -]?code)){NUMBER}", r"\d{3}[ -]\d{3}(?!\d)|\d{4,8}(?!\d)"),
    ("a phone number", r"(?i:\b(?:tel|phone|mobile|cell|handy|whatsapp|telefon\w?|tél|téléphone|teléfono)\b|电话|手机|मोबाइल|फ़ोन|फोन)\W{0,3}", r"\+?\d[\d ()./-]{6,}\d"),
    ("a bank account number", rf"(?i:\b(?:(?:bank )?(?:account|acct|a/c)\.? ?(?:number|no|#)|routing number|kontonummer|konto-?nr))\.?{NUMBER}", r"\d[\d -]{4,}\d"),
    ("a number of somebody's papers", rf"(?i:\b(?:ssn|social security|passport|aadhaar|cpf|dni|pesel|driver'?s licen[cs]e|tax id|steuer-?id|reisepass\w*)|\bPAN){NUMBER}", r"(?=(?:\S*\d){4}|[\d .-]{8,}|(?=\w*\d\w*\d)[A-Z\d]{8,9}\b)[A-Z\d][A-Z\d .-]{5,16}[A-Z\d]"),
    ("a date of birth", r"(?i:\b(?:date of birth|dob|birth ?date|geburtsdatum|fecha de nacimiento|date de naissance|data de nascimento)\b|जन्म ?(?:तिथि|तारीख)|出生日期)\W{0,3}", r"\d{1,4}[./ -](?:\d{1,2}|[A-Za-z]{3,9})[./ -]\d{2,4}"),
    ("a password or key", rf"(?i:{WORDS})[\w-]*(?![\w-])[\"']? ?[:=]? ?[\"']?", SECRET),
    ("a password or key", r"(?i:secret|token|(?:api|access|private|recovery|client|signing)[ _-]?(?:key|code))[\w-]*(?![\w-])[\"']? ?[:=] ?[\"']?", SECRET),
    ("a password or key", rf"(?:^|\W)(?i:{WORDS}) ?: ?", r"(?!(?i:{})\b)[^\W\d_]{{6,}}(?=\W?$)"),
]
STATES = "required|optional|incorrect|invalid|changed|forgotten|hidden|string|missing|expired|strong|medium|protected|password|disabled|enabled|unknown|accepted|correct"
LABELS[-1] = (*LABELS[-1][:2], LABELS[-1][2].format(STATES))
LABEL = re.compile(rf"(?:\w+ ){{0,2}}(?:{'|'.join(before for _, before, _ in LABELS)})")
USABLE = "a key", "a password or key", "a code to sign in"
AT_HOME = "a phone number", "the address of a computer", "a street address", "a date of birth"  # private on a screen. In a title or a street they are there to be seen
NOBODY = {"public", "default", "shared", "runner", "user", "username", "admin", "root", "name", "you", "me", "git", "ubuntu", "pi"}
EVERYBODY = {"1.1.1.1", "1.0.0.1", "8.8.8.8", "8.8.4.4", "9.9.9.9"}  # computers that answer all
WIDE = {wide: wide - 0xFEE0 for wide in range(0xFF01, 0xFF5F)}  # ＋ and ： as Chinese and Japanese keyboards write them
SPOKEN = re.compile(r"(\w+(?: (?:dot|punkt|punto|point|ponto) \w+)*) (?:at|ät|arroba|arobase|@) (\w+(?: (?:dot|punkt|punto|point|ponto) \w+)+)(?! slash)")
SAID = re.compile(rf"(?:\b(?:pin|{WORDS}|(?:pass|security|verification) ?code))(?: number| code)? (?:is|ist|lautet|es|est|é|है) (\S*\d\S*(?: \d+)*|(?!(?:{STATES}|really|wrong|too|very|not)\b)\w{{5,}}(?=[.!?,]|$))", re.I)
DIGITS = {word: str(n) for row in ("zero one two three four five six seven eight nine", "null eins zwei drei vier fünf sechs sieben acht neun", "cero uno dos tres cuatro cinco seis siete ocho nueve", "zéro un deux trois quatre cinq six sept huit neuf", "शून्य एक दो तीन चार पांच छह सात आठ नौ") for n, word in enumerate(row.split())} | {"oh": "0"}
SAYS_MAIL, SAYS_PHONE = re.compile(r"\be-?mail|\bmail"), re.compile(r"\b(?:phone|call|telefon|teléfono|téléphone|number|nummer|número|numéro|whatsapp)\b|नंबर|फोन|电话|手机")


class Private(NamedTuple):
    """Something private. `text` is for finding it in the picture only and must never be printed: `masked` is."""

    kind: str
    text: str
    sure: bool
    start: float
    end: float
    line: dict | None = None  # the event of the text it stands in
    box: list[float] | None = None  # of a code. What has neither is heard

    @property
    def masked(self) -> str:
        return masked(self.text)


def masked(text: str) -> str:
    """Enough to find it again, too little to use it."""
    signs = re.sub(r"\s", "", text)
    keep = 2 if len(signs) > 8 else 1 if len(signs) > 5 else 0
    return f"{signs[:keep]}…{signs[len(signs) - keep:]}"


def quoted(line: str) -> str:
    """A line to be shown, with what is private in it masked."""
    for _, text, _ in in_line(line):
        line = line.replace(text, masked(text))
    return f"“{line}”"


def proven(kind: str, text: str) -> bool | None:
    """True when it can hardly be anything else, False when it may be, None when it is not."""
    digits = [int(d) for d in re.findall(r"\d", text)]
    groups = [int(n) for n in re.findall(r"\d+", text)]
    if kind in ("a card number", "a phone number") and len(groups) > 2 and len(steps := {b - a for a, b in pairwise(groups)}) == 1 and steps != {0}:
        return None  # 2004 2005 2006: somebody counts
    match kind:
        case "a card number":
            if not 13 <= len(digits) <= 19 or digits[0] not in (2, 3, 4, 5, 6):
                return None
            check = sum(d if k % 2 == 0 else sum(divmod(2 * d, 10)) for k, d in enumerate(reversed(digits))) % 10 == 0
            return True if check else False if re.fullmatch(r"\d{4}([ -])\d{4}\1\d{4}\1\d{4}", text) else None  # one digit may be misread
        case "a bank account number":
            account = text.replace(" ", "")
            check = int("".join(str(int(sign, 36)) for sign in account[4:] + account[:4])) % 97 == 1
            return True if check and len(account) > 14 else False if re.match(r"\w{4}( \w{4}){3}", text) else None
        case "the address of a computer":
            if ":" in text:
                return True if re.search(r"[\da-fA-F]{3}", text) and not re.match("(?i)fe80|f[cd]", text) else None
            if text in EVERYBODY:
                return None
            parts = [int(part) for part in text.split(".")]
            at_home = parts[0] in (0, 10, 127) or parts[:2] in ([192, 168], [169, 254]) or parts[0] == 172 and 16 <= parts[1] < 32
            return None if max(parts) > 255 or parts[0] > 223 or at_home or any(part != str(int(part)) for part in text.split(".")) else True
        case "a phone number":
            return text[0] == "+" if 9 <= len(digits) <= 15 and not text.isdigit() and sum(n > 9 for n in groups) > len(groups) / 2 else None
        case "a user name":
            return None if re.split(r"[\\/]", text.partition("@")[0])[-1].lower() in NOBODY else True
        case "an e-mail address":
            return None if re.match(r"git@|no-?reply@", text, re.I) else True
        case "a key":  # names in programs begin like some keys do, but are words
            return True if "/" in text or "-----" in text or any(len(run) > 23 or re.search(r"\d", run) for run in re.findall(r"[^\W_]{10,}", text)) else None
        case "a password or key":
            return None if re.search(r"[<>{}$*]|:pass(?:word)?$", text) else True
        case "a number of somebody's papers" | "a street address" | "a code to sign in":
            return False
    return True


def in_line(line: str) -> list[tuple[str, str, bool]]:
    """Everything private in a line: what it is, how it is written, and whether that is sure."""
    found, left = [], line.translate(WIDE)
    shapes = [(kind, shape, None) for kind, shape in SHAPES.items()] + [(kind, before + f"({value})", 1) for kind, before, value in LABELS]
    for kind, shape, group in shapes:
        for hit in re.finditer(shape, left):
            a, b = hit.span(group or 0)
            sure = proven(kind, left[a:b]) if group is None else False
            if sure is not None and "\n" not in left[a:b]:
                found.append((kind, line[a:b], sure))
                left = left[:a] + "\n" * (b - a) + left[b:]
    return found


def shown(texts: list[dict]) -> list[Private]:
    """What can be read. Signs in the street and a phone number in a title are there to be seen."""
    found = []
    for e in texts:
        role, line = e["data"].get("role"), e["data"]["text"]
        for kind, text, sure in in_line(line):
            if role == "ui" or kind not in AT_HOME or role == "label" and kind == "a phone number":
                found.append(Private(kind, text, sure and role == "ui" or kind in ("a key", "a card number", "a bank account number") and sure, e["start"], e["end"], e))
        if LABEL.fullmatch(f"{line.translate(WIDE).rstrip(' :')}:") and "box" in e["data"]:  # its value stands beside or below it
            x, y, w, h = e["data"]["box"]
            for other in texts:
                if other is e or "box" not in other["data"] or min(e["end"], other["end"]) <= max(e["start"], other["start"]):
                    continue
                ox, oy, _, oh = other["data"]["box"]
                beside, below = x + w <= ox < x + w + 25 * h and abs(oy + oh / 2 - y - h / 2) < h, abs(ox - x) < 2 * h and 0 <= oy - y - h < 2.5 * h
                value = other["data"]["text"]
                if (beside or below) and not in_line(value):
                    found += [Private(kind, text, False, other["start"], other["end"], other) for kind, text, _ in in_line(f"{line.rstrip(' :')}: {value}") if text in value]
    return found


def heard(words: list[dict]) -> list[Private]:
    """What is said aloud: long numbers and spelled out addresses."""
    found, spoken = [], [e["data"]["text"] for e in words]
    single = [DIGITS.get(word.lower().strip(".,!?")) for word in spoken]
    for k, digit in enumerate(single):  # a number that is read out sign by sign
        if digit and sum(map(bool, single[max(0, k - 3) : k + 4])) > 3:
            spoken[k] = digit
    around = lambda k: " ".join(spoken[max(0, k - 12) : k + 12]).lower()
    k = 0
    while k < len(words):
        stop = k
        while stop < len(words) and re.fullmatch(r"\+?[\d().-]*\d[\d().,-]*", spoken[stop]) and (stop == k or words[stop]["start"] - words[stop - 1]["end"] < 1500):
            stop += 1
        digits = re.sub(r"[^\d+]", "", "".join(spoken[k:stop]))
        amounts = any(re.search(r"\d,\d{3}(?!\d)", word) for word in spoken[k:stop])
        if len(digits) > 8 and not amounts:
            card = proven("a card number", digits)
            if card or SAYS_PHONE.search(around(k)) and proven("a phone number", "+" + " ".join(spoken[k:stop] if stop - k < 7 else [digits])) is not None:
                found.append(Private("a card number" if card else "a phone number", digits, bool(card), words[k]["start"], words[stop - 1]["end"]))
        k = max(stop, k + 1)
    line = " ".join(spoken).lower()
    for hit in [*SPOKEN.finditer(line), *re.finditer(SHAPES["an e-mail address"], line)]:
        first, last = line[: hit.start()].count(" "), line[: hit.end()].count(" ")
        if "@" in hit[0] or hit.lastindex and (hit[1] not in ("up", "us", "me", "out", "look", "here", "now", "more") and SAYS_MAIL.search(around(first)) or " " in hit[1]):
            found.append(Private("an e-mail address", hit[0], "@" in hit[0], words[first]["start"], words[last]["end"]))
    for hit in SAID.finditer(line):
        first, last = line[: hit.start(1)].count(" "), line[: hit.end(1)].count(" ")
        found.append(Private("a password or key", hit[1], False, words[first]["start"], words[last]["end"]))
    return found


def luggage(path: Path, track: int = 1) -> tuple[list[tuple[bool, str]], str]:
    """What travels in the file beside the picture and the sound that was measured, each with whether a stranger could use it, and the command that leaves it behind."""
    import av

    found: list[tuple[bool, str]] = []
    path = path.resolve()
    near = Path(os.path.relpath(path)) if path.drive == Path.cwd().drive else path
    try:
        with av.open(str(path)) as box:
            notes = {key.lower(): value.strip() for stream in box.streams for key, value in stream.metadata.items()} | {key.lower(): value.strip() for key, value in box.metadata.items() if value.strip()}
            places = any(re.search("location|gps|xyz", key) and re.search(r"\d", value) for key, value in notes.items())
            camera = [name for stream in box.streams if (name := stream.metadata.get("handler_name", "").strip()) and re.search("gopro met|gpmd|camm", name, re.I)]
            if places or camera:
                found.append((True, "Private: the place where it was filmed stands in the file." if places else f"Private: the file holds the camera's own data ({camera[0]}), and with it perhaps the place where it was filmed."))
            for n, stream in enumerate(box.streams.audio, 1):
                if n != track:
                    long = float((stream.duration or 0) * stream.time_base) or (box.duration or 0) / 1e6
                    found.append((False, f"The file has a second sound track of {long:.0f} s{'' if _heard(box, stream) else ', silent'}, number {n}. Most players do not play it, but everybody gets it. Measure it: pavfmt {typed(near)} --sound {n}."))
            if subtitles := [stream.metadata.get("language", "") for stream in box.streams.subtitles]:
                found.append((False, f"The file has subtitles ({', '.join(filter(None, subtitles)) or len(subtitles)}): are they right and meant to go along?"))
    except (av.FFmpegError, OSError, ValueError):
        return [], ""
    device = " ".join(dict.fromkeys(notes[key] for end in ("make", "model") for key in notes if key.split(".")[-1] == end))
    written = [f"{key} {quoted(notes[key][:80])}" for key in ("title", "artist", "author", "copyright", "comment", "description") if key in notes]
    if device or written:
        found.append((False, f"In the file's own data, for everybody who gets it: {', '.join([f'filmed with {device}'] * bool(device) + written)}."))
    return found, f"ffmpeg -i {typed(near)} -map 0:V:0? -map 0:a:{track - 1}? -map_metadata -1 -map_chapters -1 -c copy {typed(near.with_name(path.stem + '-clean' + path.suffix))}" if found else ""


def _heard(box, stream) -> bool:
    """Whether there is anything in a sound track."""
    import numpy as np

    for frame in box.decode(stream):
        sound = frame.to_ndarray()
        if np.abs(sound / (np.iinfo(sound.dtype).max if sound.dtype.kind == "i" else 1)).max() > 0.003:
            return True
    return False


def in_code(content: str) -> tuple[str, bool] | None:
    """What a QR code gives away. None when it only leads to a page, as on a poster."""
    if re.match(r"otpauth|WIFI:", content, re.I):
        return ("a QR code with the key to sign in" if content[0] in "oO" else "a QR code with the password of a network"), True
    if content[:3] == "MEC" or "VCARD" in content[:20] or in_line(content) or re.search(r"[\w+=-]{20,}", content):
        return "a QR code made for one person", False
    return None


def codes(pack: Pack) -> list[Private]:
    """QR codes that give something away, as far as the sheets and one frame of each shot show them: on a sheet a code must be about a sixth as wide as the video."""
    import cv2
    import numpy as np

    from .sheets import stands_for

    reader, found = cv2.QRCodeDetector(), {}
    files = [(p["times"], pack.folder / p["file"]) for p in pack.timeline.get("pictures", ()) if p["kind"] == "sheets"]
    sheets = [(times, cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_GRAYSCALE)) for times, file in files if file.is_file()]  # imread opens no path with an umlaut
    times = stands_for(pack.timeline) if pack.timeline["source"].get("picture", True) else []
    large = pack.media.frames(pick={int(abs(pack.media.times - ms).argmin()) for ms in times}, fmt="gray") if 0 < len(times) <= SHOTS else ()
    for when, image in chain(sheets, (([f.ms], f.image) for f in large)):
        if image is None:
            continue
        for content in {c for c in reader.detectAndDecodeMulti(image)[1] if c} - found.keys():
            if not (told := in_code(content)):
                continue
            near = {int(abs(pack.media.times - ms).argmin()) for ms in when}
            for frame in pack.media.frames(pick=near, fmt="gray"):
                _, read, corners, _ = reader.detectAndDecodeMulti(frame.image)
                if content in read:
                    x, y, w, h = cv2.boundingRect(corners[read.index(content)])
                    found[content] = Private(told[0], content, told[1], frame.ms, frame.ms, None, [x, y, w, h])
                    break
    return list(found.values())
