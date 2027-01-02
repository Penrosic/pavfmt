"""How a text on a picture is set: its font, size, lines and colours, so that it can be written again.

A video does not say which font it was made with. The installed one whose letters are closest to those in the picture is as good.
"""

from __future__ import annotations

from functools import cache
from itertools import combinations, pairwise
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

if TYPE_CHECKING:
    from .layers import Layer

FOLDERS = ("C:/Windows/Fonts", "~/AppData/Local/Microsoft/Windows/Fonts", "/System/Library/Fonts", "/Library/Fonts", "~/Library/Fonts", "/usr/share/fonts", "/usr/local/share/fonts", "~/.local/share/fonts", "~/.fonts")
WEIGHTS = {"thin": 100, "hairline": 100, "extralight": 200, "ultralight": 200, "semilight": 300, "light": 300, "demilight": 350, "medium": 500, "semibold": 600, "demibold": 600, "demi": 600, "extrabold": 800, "ultrabold": 800, "bold": 700, "black": 900, "heavy": 900}
USUAL = (  # what most computers have, or get from the web
    *("Segoe UI", "Segoe UI Semibold", "Segoe UI Light", "Segoe UI Black", "Arial", "Arial Black", "Helvetica Neue", "Helvetica", "SF Pro", "Inter", "Roboto", "Open Sans", "Montserrat", "Poppins"),
    *("Noto Sans", "Impact", "Calibri", "Verdana", "Tahoma", "Trebuchet MS", "Georgia", "Times New Roman"),
)
ALIKE = 0.35  # error of a font from which a text is better left in the picture
ROUGHLY = 0.5  # the same where no text is in a font that is installed: then none can be close
TALL = 40  # pixels a line is compared at: letters have their shape by then, and more only costs time


class Font(NamedTuple):
    error: float  # 0 to 1: how far its letters are from those in the picture
    family: str
    weight: int
    slant: str
    size: float  # px
    base: float  # px from the top of the ink down to the line the letters stand on
    spacing: float  # px between letters, more than the font has
    face: tuple[str, int]

    def length(self, words: str) -> float:
        """How far the line goes on, in px."""
        return face(*self.face, 1000).getlength(words) * self.size / 1000 + self.spacing * len(words)

    def left(self, words: str) -> float:
        """How far its first ink is from where the line begins."""
        return drawn(words[:1], face(*self.face, 1000))[1] * self.size / 1000


@cache
def faces() -> list[tuple[str, int]]:
    """File and number of every face that is installed."""
    found = []
    for file in sorted({f for folder in FOLDERS for f in Path(folder).expanduser().rglob("*") if f.suffix.lower() in (".ttf", ".otf", ".ttc")}):
        for n in range(16 if file.suffix.lower() == ".ttc" else 1):
            try:
                face(str(file), n)
            except OSError:
                break
            found.append((str(file), n))
    return found


@cache
def face(file: str, n: int, size: float = 100) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(file, size, index=n)


def drawn(words: str, font: ImageFont.FreeTypeFont, spacing: float = 0) -> tuple[np.ndarray, float, float]:
    """The words as ink from 0 to 1, how far their first ink is from where they begin, and its top from the base line."""
    pad = 4
    if not spacing:
        a, b, c, d = font.getbbox(words, anchor="ls")
        page = Image.new("L", (max(1, round(c - a)) + 2 * pad, max(1, round(d - b)) + 2 * pad))
        ImageDraw.Draw(page).text((pad - a, pad - b), words, font=font, fill=255, anchor="ls")
        at = -a, -b
    else:
        places = [font.getlength(words[:i]) + i * spacing for i in range(len(words))]
        up, down = font.getmetrics()
        page = Image.new("L", (round(places[-1] + 2 * font.size) + 2 * pad, up + down + 2 * pad))
        pen = ImageDraw.Draw(page)
        for place, letter in zip(places, words):
            pen.text((pad + place, pad + up), letter, font=font, fill=255, anchor="ls")
        at = 0, up
    ink = np.asarray(page, np.float32) / 255
    rows, cols = (np.flatnonzero(ink.max(axis) > 0.3) for axis in (1, 0))
    if not len(rows):
        raise ValueError("it has no such letters")
    top, left = rows[0], cols[0]
    return ink[top : rows[-1] + 1, left : cols[-1] + 1], left - pad - at[0], top - pad - at[1]


def likeness(ink: np.ndarray, shape: np.ndarray) -> float:
    """How alike two cut-outs of a line are, 0 to 1, when both are brought to one size."""
    h = min(TALL, ink.shape[0])
    w = max(4, round(ink.shape[1] * h / ink.shape[0]))
    a, b = (cv2.GaussianBlur(cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA), (3, 3), 0) for x in (ink, shape))
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(1e-6, np.sqrt((a * a).sum() * (b * b).sum())))


def good(ink: np.ndarray) -> float:
    """From which error on it is surely this font. Small letters are never that close."""
    return 0.05 if ink.shape[0] > 30 else 0.14


def match(ink: np.ndarray, words: str, used: list[tuple[str, int]]) -> Font | None:
    """The installed font whose letters are closest to `ink` (0 to 1, cut out tightly), or None when none has these letters.
    One that was `used` before is taken where it is good enough: a video is set in few."""
    if found := [fitted for f in used if (fitted := fit(ink, words, f)) and fitted.error <= good(ink)]:
        return min(found)
    h, w = ink.shape
    near, narrow = [], []
    for f in faces():
        try:
            a, b, c, d = face(*f).getbbox(words, anchor="ls")
        except (OSError, ValueError):  # a broken font
            continue
        by = w / h / ((c - a) / (d - b)) if c > a and d > b else 0
        near += [f] * (0.93 < by < 1.08)
        narrow += [f] * (1.08 <= by < 3 and face(*f).getname()[0] in USUAL)
    found = [fitted for f in near if (fitted := fit(ink, words, f))]
    if len(words) > 3 and min((f.error for f in found), default=1) > 2 * good(ink):  # it may be set wider than the font is
        found += [fitted for f in narrow if (fitted := fit(ink, words, f, True))]
    return usual(found, min(found).error, used) if found else None


def usual(found: list[Font], best: float, used: list[tuple[str, int]]) -> Font:
    """Of the fonts that are about as good as the best, one that most computers have. Where the best is not the real one, that counts for more."""
    close = best + 0.005 if best < 0.02 else 1.5 * best + 0.03
    return min((f for f in found if f.error <= close), key=lambda f: (f.family not in USUAL, f.face not in used, f.error))


def choose(prints: list[Print]) -> None:
    """Find the font of each text. Where none is surely the one, all texts of one kind get the same, and rather one that others have too."""
    used: list[tuple[str, int]] = []
    sure = lambda p: p.font.error <= good(p.main[0]) and (len(p.main[1]) > 7 or p.font.error < 0.02)  # a short word fits many fonts
    for p in sorted(prints, key=lambda p: -len(p.main[1])):
        p.font = match(*p.main, used) or (min(filter(None, (fit(*p.main, f, len(p.main[1]) > 1) for f in faces())), default=None) if p.layer.wished else None)
        if p.font and sure(p) and p.font.face not in used:
            used.append(p.font.face)
    unsure = [p for p in prints if p.font and not sure(p)]
    for p in unsure if used else []:
        ink, words = p.main
        for i in range(1, len(words)):  # two words may have been read as one
            apart = f"{words[:i]} {words[i:]}"
            if found := [x for f in used if (x := fit(ink, apart, f)) and x.error <= good(ink)]:
                p.font, p.main, p.words[p.long] = min(found), (ink, apart), apart
                break
    unsure = [p for p in unsure if not sure(p)]
    for p in unsure:
        p.exact, p.most = False, ALIKE if used else ROUGHLY
    common = [f for f in faces() if face(*f).getname()[0] in USUAL and "Narrow" not in face(*f).getname()[1]] if unsure else []
    large = {id(p): p.main[0].shape[1] / max(1, face(*common[0]).getlength(p.main[1])) for p in unsure if common}
    while unsure:
        first = unsure[0]
        alike = [p for p in unsure if p.role == first.role and 0.8 < large.get(id(p), 1) / large.get(id(first), 1) < 1.25]
        unsure = [p for p in unsure if p not in alike]
        tried = {f: [fit(*p.main, f, len(p.main[1]) > 3) for p in alike] for f in {*common, *used, *(p.font.face for p in alike)}}
        off = {f: sum(x.error if x else 0.6 for x in row) / len(row) for f, row in tried.items() if any(row)}
        best = usual([next(filter(None, tried[f]))._replace(error=off[f]) for f in off], min(off.values()), used)
        size = median(x.size for x in tried[best.face] if x)
        for p in alike:  # of one size, and each as long as it is in the picture
            ink, words = p.main
            shape, _, top = drawn(words, face(*best.face))
            apart = (ink.shape[1] - shape.shape[1] * size / 100) / (len(words) - 1) if len(words) > 3 else 0
            p.font = best._replace(size=size, base=-top * size / 100, spacing=apart)


def fit(ink: np.ndarray, words: str, which: tuple[str, int], spaced: bool = False) -> Font | None:
    """The line in this font, as large as the one in the picture."""
    font, spacing, (h, w) = face(*which), 0.0, ink.shape
    try:
        if spaced:
            a, b, c, d = font.getbbox(words, anchor="ls")
            spacing = (w / h * (d - b) - (c - a)) / (len(words) - 1)
        shape, _, top = drawn(words, font, spacing)
    except (OSError, ValueError):
        return None
    if not 0.9 < w / h / (shape.shape[1] / shape.shape[0]) < 1.1 or spacing < -8:
        return None
    size = (w / shape.shape[1] * h / shape.shape[0]) ** 0.5
    family, style = font.getname()
    family += next((f" {word}" for word in ("Narrow", "Condensed") if word in style and word not in family), "")
    plain = style.lower().replace(" ", "").replace("-", "")
    weight = next((weight for name, weight in WEIGHTS.items() if name in plain), 400)
    slant = "italic" if "italic" in plain or "oblique" in plain else "normal"
    # one that must be set much wider or closer, or has thinner or thicker letters, is another font
    off = 1 - likeness(ink, shape) + 0.015 * abs(spacing) + 0.4 * max(0, abs(float(np.log(max(0.01, shape.mean()) / max(0.01, ink.mean())))) - 0.15)
    return Font(round(off, 3), family, weight, slant, 100 * size, -top * size, spacing * size, which)


def laid(ink: np.ndarray, line: tuple[int, int, int, int], words: str, font: Font, sizes: np.ndarray) -> tuple[Font, float, float]:
    """The size that fits best, and where the line then lies in the picture: its first ink, and the line its letters stand on."""
    left, top, right, bottom = line
    room = max(4, (bottom - top) // 6)
    there = cv2.copyMakeBorder(ink.astype(np.float32), room, room, room, room, cv2.BORDER_CONSTANT)[top : bottom + 2 * room, left : right + 2 * room]
    best = None
    for by in sizes:
        shape, _, high = drawn(words, face(*font.face, round(4 * font.size * by, 1)), 4 * font.spacing * by)  # in its own size every letter would be set on a whole pixel
        shape, high = cv2.resize(shape, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), high / 4
        if shape.shape[0] > there.shape[0] or shape.shape[1] > there.shape[1]:
            continue
        like = cv2.matchTemplate(there, shape, cv2.TM_CCOEFF_NORMED)
        _, good, _, (x, y) = cv2.minMaxLoc(like)
        if not best or good > best[0]:
            best = good, by, left - room + x, top - room + y - high
    if not best:
        return font, left, top + font.base
    _, by, x, base = best
    return font._replace(size=font.size * by, base=font.base * by, spacing=font.spacing * by), x, base


def gap(one: np.ndarray, two: np.ndarray) -> np.ndarray:
    """How far two pictures are apart at each pixel, in the colour that differs most."""
    r, g, b = cv2.split(cv2.absdiff(one, two))
    return cv2.max(cv2.max(r, g), b)


def ink_of(crop: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """How much each pixel belongs to letters of this colour, 0 to 1."""
    far = np.abs(crop.astype(np.float32) - rgb).max(2)
    return np.clip(1 - far / max(30, 0.8 * float(np.median(far))), 0, 1)


def letter_colour(crop: np.ndarray, told: str | None) -> np.ndarray:
    """The colour that much of this place has and that is closest to the one that was told: a fade or an outline pulls that one aside."""
    pixels = crop.reshape(-1, 3).astype(np.int16)
    ground = np.median(np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]]), 0)
    new = pixels[np.abs(pixels - ground).max(1) > 24]
    if len(new) < 20:
        new = pixels
    codes, count = np.unique(new // 24, axis=0, return_counts=True)
    often = count >= min(0.1 * len(new), count.max())
    middles = (codes[often] + 0.5) * 24
    main = middles[np.abs(middles - ImageColor.getrgb(told or "white")[:3]).max(1).argmin()]
    near = new[np.abs(new - main).max(1) < 24]
    clear = np.abs(near - ground).max(1)  # thin letters are mixed with what is behind them almost everywhere
    return np.median(near[clear >= np.percentile(clear, 70)], 0)


def rows_of(ink: np.ndarray) -> list[tuple[int, int]]:
    """Top and bottom of each line. The dots of an i are no line."""
    full = np.flatnonzero(np.diff(np.pad((ink > 0.5).sum(1) > 1, 1).astype(int))).reshape(-1, 2).tolist()
    tall = max((b - a for a, b in full), default=0)
    lines: list[list[int]] = []
    for a, b in full:
        if lines and (min(b - a, lines[-1][1] - lines[-1][0]) < 0.35 * tall):
            lines[-1][1] = b
        else:
            lines.append([a, b])
    return [(a, b) for a, b in lines if b - a > 0.35 * tall]


def broken(text: str, widths: list[int]) -> list[str]:
    """The text in as many lines as there are, broken where their widths say."""
    lines = text.split(" / ")
    if len(lines) == len(widths):
        return lines
    text = " ".join(lines)
    glue = " " if " " in text else ""
    words = text.split(" ") if glue else list(text)
    if len(widths) < 2 or len(widths) > len(words) or len(words) > 24 and len(widths) > 3:
        return [text]
    long = lambda s: sum(0.5 if c in "iljtfI.,!'| " else 1.5 if ord(c) > 0x2E80 or c in "mwMW" else 1 for c in s)
    best = None
    for cuts in combinations(range(1, len(words)), len(widths) - 1):
        tried = [glue.join(words[a:b]) for a, b in pairwise((0, *cuts, len(words)))]
        by = [long(s) for s in tried]
        off = sum(abs(a / sum(by) - b / sum(widths)) for a, b in zip(by, widths))
        best = min(best or (9, []), (off, tried))
    return best[1]


class Print:
    """A text as it stands on a picture.

    `image` is the part of a frame around it, `corner` its place there, and `behind` the same part without the text, where that is known.
    `k`: pixels of the frame for one of the video.
    """

    font: Font | None = None
    exact = True  # it is this font, and not only one like it
    most = ALIKE

    def __init__(self, layer: Layer, image: np.ndarray, behind: np.ndarray | None, corner: tuple[int, int], k: float):
        d = layer.event["data"]
        self.layer, self.image, self.behind, self.corner, self.k = layer, image, behind, corner, k
        self.role, self.lines, self.words = d.get("role"), [], []
        x, y, w, h = (v * k - at for v, at in zip(layer.box, (*corner, 0, 0)))
        pad = 0.35 * min(h, d["height"] * k)
        wide = pad if behind is None else 3 * pad  # where the letters can be told from what is behind them, one that was overlooked is found
        x0, y0 = self.at = max(0, int(x - wide)), max(0, int(y - pad))
        part = np.s_[y0 : int(y + h + pad) + 1, x0 : int(x + w + wide) + 1]
        crop, inner = image[part], image[max(0, int(y)) : int(y + h) + 1, max(0, int(x)) : int(x + w) + 1]
        if min(crop.shape[:2]) < 6:
            return
        self.rgb = letter_colour(inner, d.get("colour"))
        ink = ink_of(crop, self.rgb)
        if behind is not None:
            ink *= np.clip((gap(crop, behind[part]).astype(np.float32) - 10) / 20, 0, 1)
        full = cv2.morphologyEx((ink > 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if full.sum() > 0.93 * (ink > 0.5).sum():  # thick letters: a hairline is where their rim happens to have their colour
            ink *= cv2.dilate(full, np.ones((3, 3), np.uint8))
        self.ink, self.crop = ink, crop
        for top, bottom in rows_of(ink):
            across = np.flatnonzero((ink[top:bottom] > 0.5).any(0))
            self.lines.append((int(across[0]), top, int(across[-1]) + 1, bottom))
        words = broken(d["text"], [right - left for left, _, right, _ in self.lines])
        if layer.wished and self.lines and len(words) != len(self.lines):
            words = ["".join(part) or "x" for part in np.array_split(list(d["text"]), len(self.lines))]
        if self.lines and len(words) == len(self.lines):
            self.words = words
            self.long = max(range(len(words)), key=lambda i: len(words[i]))
            left, top, right, bottom = self.lines[self.long]
            self.main = ink[top:bottom, left:right], words[self.long]

    def write(self, width: int) -> bool:
        """Put down for the scene how it is set, if the font that was found is close enough. The video is `width` wide."""
        if not self.font or self.font.error > self.most and not self.layer.wished:
            return False
        k, n, lines, layer = self.k, self.long, self.lines, self.layer
        bold, edge = outline(self.crop, self.ink)
        x0, y0 = (a + b for a, b in zip(self.at, self.corner))
        font, at, base = laid(self.ink, lines[n], self.words[n], self.font, np.arange(0.97, 1.0301, 0.005) if self.exact else [1.0])
        rough = at - lines[n][0]  # the edge of the ink, about the same in every line
        starts = [(x0 + line[0] + rough - font.left(s)) / k for line, s in zip(lines, self.words)]
        ends = [a + font.length(s) / k for a, s in zip(starts, self.words)]
        places = {"center": [(a + b) / 2 for a, b in zip(starts, ends)], "left": starts, "right": ends}
        if len(lines) > 1:
            align = min(places, key=lambda side: np.ptp(places[side]) + (side != "center"))
        else:
            align = "center" if abs(places["center"][0] - width / 2) < 0.04 * width else "left"
        leading = (lines[-1][1] - lines[0][1]) / (len(lines) - 1) / k if len(lines) > 1 else 0
        first = (y0 + base) / k - n * leading
        ground, reach = self.ground((x0, y0), [v * k for v in (min(starts), max(ends), first, first + (len(lines) - 1) * leading)])
        size = font.size / k
        layer.words = {
            "text": "\n".join(self.words),
            "x": median(places[align]),
            "y": first,
            "size": size,
            "font": font.family,
            "weight": font.weight,
            **({"slant": font.slant} if font.slant != "normal" else {}),
            **({"spacing": font.spacing / k} if abs(font.spacing) > 0.004 * font.size else {}),
            **({"leading": leading} if leading else {}),
            "align": align,
            "colour": code(self.rgb),
            **({"outline": [bold / k, edge]} if edge else {}),
            **({"ground": ground} if ground else {}),
            "bold": bold / k + 2,  # px around its letters that are part of it
            "reach": max(bold / k + 0.3 * size, reach / k + 3),  # px around its box that may be
        }
        if layer.wished:
            new = layer.event["data"]["instead"].replace(" / ", "\n")
            wide, room = max(font.length(s) / k for s in new.split("\n")), {"center": 2 * min(layer.words["x"], width - layer.words["x"]), "left": width - layer.words["x"], "right": layer.words["x"]}[align]
            less = min(1, 0.96 * room / max(wide, 1))
            layer.words = {key: v for key, v in layer.words.items() if key != "spacing"} | {"text": new, "size": size * less} | ({"leading": leading * less or 1.2 * size * less} if "\n" in new else {})
        left, top, right, bottom = min(l[0] for l in lines), lines[0][1], max(l[2] for l in lines), lines[-1][3]
        layer.marks = self.ink[top:bottom, left:right] > 0.5
        layer.corner = np.array([x0 + left, y0 + top], float)
        layer.box = [(x0 + left) / k, (y0 + top) / k, (right - left) / k, (bottom - top) / k]
        return True

    def ground(self, at: tuple[int, int], line: list[float]) -> tuple[dict | None, float]:
        """A box of one colour that comes and goes with the text, and how far it reaches beyond the letters, in pixels of the frame.
        `line`: left and right end, first and last base line of the text."""
        if self.behind is None:
            return None, 0
        new = (gap(self.image, self.behind) > 4).astype(np.uint8)
        new = cv2.morphologyEx(new, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(new)
        left, top = self.lines[0][0] + self.at[0], self.lines[0][1] + self.at[1]
        right, bottom = max(l[2] for l in self.lines) + self.at[0], self.lines[-1][3] + self.at[1]
        inside = labels[top:bottom, left:right]
        which = np.bincount(inside[inside > 0]).argmax() if (inside > 0).any() else 0
        if not which:
            return None, 0
        x, y, w, h, area = stats[which].tolist()
        tall = bottom - top
        beyond = left - x, x + w - right, top - y, y + h - bottom
        edge = x == 0 or y == 0 or x + w == new.shape[1] or y + h == new.shape[0]
        if edge or min(beyond) < 0.12 * tall / len(self.lines) or area < 0.85 * w * h:
            return None, 0
        mask = labels[y : y + h, x : x + w] == which
        letters = np.zeros(new.shape, np.uint8)
        letters[self.at[1] : self.at[1] + self.ink.shape[0], self.at[0] : self.at[0] + self.ink.shape[1]] = self.ink > 0.1
        mask &= cv2.dilate(letters, np.ones((5, 5), np.uint8))[y : y + h, x : x + w] == 0
        pixels = self.image[y : y + h, x : x + w][mask]
        main = np.median(pixels, 0)
        if np.median(np.abs(pixels - main).max(1)) > 8:
            return None, 0
        outer, _ = cv2.findContours((labels == which).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        full = cv2.drawContours(np.zeros_like(new), outer, -1, 1, cv2.FILLED)[y : y + h, x : x + w]
        side = h // 2
        corners = sorted(side * side - int(c.sum()) for c in (full[:side, :side], full[:side, -side:], full[-side:, :side], full[-side:, -side:]))
        x, y = x + self.corner[0], y + self.corner[1]
        found = {
            "colour": code(main),
            "up": round((line[2] - y) / self.k, 1),
            "down": round((y + h - line[3]) / self.k, 1),
            "sides": round((line[0] - x + x + w - line[1]) / 2 / self.k, 1),
            "round": round((max(0, corners[1]) / (1 - np.pi / 4)) ** 0.5 / self.k, 1),
        }
        return found, max(beyond)


def outline(crop: np.ndarray, ink: np.ndarray) -> tuple[float, str | None]:
    """Width and colour of a rim around the letters: one colour close to them, another one further out."""
    h, here = ink.shape[0], crop.astype(np.int16)
    far = cv2.distanceTransform((ink < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    rings = []
    for d in range(2, max(4, min(h // 3, 24))):
        ring = here[(far >= d - 0.5) & (far < d + 0.5)]
        if len(ring) < 20:
            break
        main = np.median(ring, 0)
        rings.append((main, float(np.median(np.abs(ring - main).max(1)))))
    if not rings or rings[0][1] > 20:
        return 0, None
    first = rings[0][0]
    n = next((n for n, (main, rough) in enumerate(rings) if np.abs(main - first).max() > 24 or rough > 30), None)
    if n is None:  # one colour as far as we looked: that is the ground it stands on
        return 0, None
    return n + 1.5, code(first)


def code(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(round(float(v))) for v in rgb)


