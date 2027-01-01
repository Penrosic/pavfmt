"""Private things in a video that a stranger could use: what was read and heard, held against what such things look like."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from .pack import Pack

SIGNS = r"[\w./+=-]"
KEYS = r"sk-|pk_|rk_|sk_|gh[pousr]_|github_pat_|glpat-|xox[abpr]-|AKIA|ASIA|AIza|SG\.|hf_|npm_|shpat_|ya29\.|eyJ"  # how the keys of well known services begin
SHAPES = {  # in this order: a card is no phone number too
    "an e-mail address": r"[\w.+%-]+ ?@ ?[\w-]+(?:\.[\w-]+)*\.[a-zA-Z]{2,}",
    "a user name": r"(?:[A-Za-z]: ?\\Users\\|/Users/|/home/)[\w.-]+",
    "a key": rf"(?<!{SIGNS})(?:{KEYS}){SIGNS}{{12,}}",
    "a bank account number": r"(?<!\w)[A-Z]{2}\d{2}(?: ?[A-Z\d]{4}){2,7}(?: ?[A-Z\d]{1,3})?(?!\w)",
    "a card number": r"(?<![\w.,+-])\d{4}(?:[ -]?\d{4}){2}[ -]?\d{1,7}(?![\w,-])",
    "the address of a computer": r"(?<![\w.])(?<!ersion )(?:\d{1,3}\.){3}\d{1,3}(?![\w.])",
    "a phone number": r"(?<![\w.,:/+-])(?<!\d )(?:\+\d{1,3}|\(0?\d{1,5}\)|0\d{2,5}|\d{3}(?=[ .-]\d{3}[ .-]\d{4}(?!\d)))(?:[ ./-]?\(?\d+\)?)+(?![\w,:-])",
}
USABLE = "a key", "a password or key"
NOBODY = {"public", "default", "shared", "runner", "user", "username", "admin", "root", "name", "you", "me"}
LABEL = re.compile(r"(?:pass(?:word|code|phrase|wort)|mot de passe|contraseña|secret|token|(?:api|access|private|recovery|secret)[ _-](?:key|code|token))[\"']? ?[:=]? ?", re.I)
SECRET = re.compile(r"(?=\S*\d)(?=\S*[^\W\d])[^\s•*●…]{6,}")
SPOKEN = re.compile(r"(\w+(?: (?:dot|punkt|punto|point|ponto) \w+)*) (?:at|ät|arroba|arobase|@) (\w+(?: (?:dot|punkt|punto|point|ponto) \w+)+)")
SAYS_MAIL, SAYS_PHONE = re.compile(r"\be-?mail|\bmail"), re.compile(r"\b(?:phone|call|telefon|teléfono|téléphone|number|nummer|número|numéro|whatsapp)\b")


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
    keep = 2 if len(signs) > 8 else 1
    return f"{signs[:keep]}…{signs[-keep:]}"


def quoted(line: str) -> str:
    """A line to be shown, with what is private in it masked."""
    for _, text, _ in in_line(line):
        line = line.replace(text, masked(text))
    return f"“{line}”"


def proven(kind: str, text: str) -> bool | None:
    """True when it can hardly be anything else, False when it may be, None when it is not."""
    digits = [int(d) for d in re.findall(r"\d", text)]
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
            parts = [int(part) for part in text.split(".")]
            at_home = parts[0] in (0, 10, 127) or parts[:2] in ([192, 168], [169, 254]) or parts[0] == 172 and 16 <= parts[1] < 32
            return None if max(parts) > 255 or parts[0] > 223 or at_home or any(part != str(int(part)) for part in text.split(".")) else True
        case "a phone number":
            return text[0] == "+" if 9 <= len(digits) <= 15 and not text.isdigit() else None
        case "a user name":
            return None if re.split(r"[\\/]", text)[-1].lower() in NOBODY else True
        case "a key":
            return True if digits or "-" in text or "_" in text else None
    return True


def in_line(line: str) -> list[tuple[str, str, bool]]:
    """Everything private in a line: what it is, how it is written, and whether that is sure."""
    found = []
    for kind, shape in SHAPES.items():
        for hit in re.finditer(shape, line):
            sure = proven(kind, hit[0])
            if sure is not None:
                found.append((kind, hit[0], sure))
                line = line.replace(hit[0], "\n" * len(hit[0]))
    if (label := LABEL.search(line)) and (hit := SECRET.match(line, label.end())):
        found.append(("a password or key", hit[0], False))
    return found


def shown(texts: list[dict]) -> list[Private]:
    """What can be read. Signs in the street and a phone number in a title are there to be seen."""
    found = []
    for e in texts:
        role, line = e["data"].get("role"), e["data"]["text"]
        for kind, text, sure in in_line(line):
            if role == "ui" or kind not in ("a phone number", "the address of a computer"):
                found.append(Private(kind, text, sure and role == "ui" or kind in ("a key", "a card number", "a bank account number") and sure, e["start"], e["end"], e))
        if LABEL.fullmatch(line):  # its value stands beside it
            x, y, w, h = e["data"]["box"]
            for other in texts:
                ox, oy, _, oh = other["data"]["box"]
                right = x + w <= ox < x + w + 25 * h and abs(oy + oh / 2 - y - h / 2) < h
                if right and min(e["end"], other["end"]) > max(e["start"], other["start"]) and SECRET.fullmatch(value := other["data"]["text"]) and not in_line(value):
                    found.append(Private("a password or key", value, False, other["start"], other["end"], other))
    return found


def heard(words: list[dict]) -> list[Private]:
    """What is said aloud: long numbers and spelled out addresses."""
    found, spoken = [], [e["data"]["text"] for e in words]
    around = lambda k: " ".join(spoken[max(0, k - 12) : k + 12]).lower()
    k = 0
    while k < len(words):
        stop = k
        while stop < len(words) and re.fullmatch(r"\+?[\d().-]*\d[\d().,-]*", spoken[stop]) and (stop == k or words[stop]["start"] - words[stop - 1]["end"] < 1500):
            stop += 1
        digits = re.sub(r"[^\d+]", "", "".join(spoken[k:stop]))
        if len(digits) > 8:
            card = proven("a card number", digits)
            if card or SAYS_PHONE.search(around(k)):
                found.append(Private("a card number" if card else "a phone number", digits, bool(card), words[k]["start"], words[stop - 1]["end"]))
        k = max(stop, k + 1)
    line = " ".join(spoken).lower()
    for hit in [*SPOKEN.finditer(line), *re.finditer(SHAPES["an e-mail address"], line)]:
        first, last = line[: hit.start()].count(" "), line[: hit.end()].count(" ")
        if "@" in hit[0] or SAYS_MAIL.search(around(first)):
            found.append(Private("an e-mail address", hit[0], "@" in hit[0], words[first]["start"], words[last]["end"]))
    return found


def in_code(content: str) -> tuple[str, bool] | None:
    """What a QR code gives away. None when it only leads to a page, as on a poster."""
    if re.match(r"otpauth|WIFI:", content, re.I):
        return ("a QR code with the key to sign in" if content[0] in "oO" else "a QR code with the password of a network"), True
    if content[:3] == "MEC" or "VCARD" in content[:20] or in_line(content) or re.search(r"[\w+=-]{20,}", content):
        return "a QR code made for one person", False
    return None


def codes(pack: Pack) -> list[Private]:
    """QR codes that give something away, as far as the pictures of the pack show them: in one a code must be about a sixth as wide as the video."""
    import cv2

    reader, found = cv2.QRCodeDetector(), {}
    for picture in pack.timeline.get("pictures", ()):
        if picture["kind"] not in ("sheets", "stills") or (image := cv2.imread(str(pack.folder / picture["file"]), cv2.IMREAD_GRAYSCALE)) is None:
            continue
        for content in {c for c in reader.detectAndDecodeMulti(image)[1] if c} - found.keys():
            if not (told := in_code(content)):
                continue
            when = [int(abs(pack.media.times - ms).argmin()) for ms in picture["times"]]
            for frame in pack.media.frames(pick=set(when), fmt="gray"):
                _, read, corners, _ = reader.detectAndDecodeMulti(frame.image)
                if content in read:
                    x, y, w, h = cv2.boundingRect(corners[read.index(content)])
                    found[content] = Private(told[0], content, told[1], frame.ms, frame.ms, None, [x, y, w, h])
                    break
    return list(found.values())
