"""Drawing for the test clips: photo-like backgrounds, sprites, easing curves and sub-pixel placement."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage import data as photos

MARGIN = 1.5  # canvas size over frame size, the room a camera has to move in

EASE = {
    "linear": lambda p: p,
    "in": lambda p: p**3,
    "out": lambda p: 1 - (1 - p) ** 3,
    "in-out": lambda p: 4 * p**3 if p < 0.5 else 1 - (2 - 2 * p) ** 3 / 2,
    "overshoot": lambda p: 1 + 2.70158 * (p - 1) ** 3 + 1.70158 * (p - 1) ** 2,
    "spring": lambda p: 1 - np.exp(-6 * p) * np.cos(4 * np.pi * p) * (p < 1),
}
CURVES = {name: np.array([ease(p) for p in np.linspace(0, 1, 2001)]) for name, ease in EASE.items()}
OVERSHOOT = {name: round(100 * float(max(curve.max() - 1, 0)), 1) for name, curve in CURVES.items()}


def seen_span(ease):
    """The part of a move, as fractions of its length, outside which it is within 2 % of rest."""
    curve = CURVES[ease]
    return np.argmax(np.abs(curve) > 0.02) / 2000, (2000 - np.argmax(np.abs(curve[::-1] - 1) > 0.02)) / 2000


def fastest(ease):
    """Where in the move the speed is highest, or None when the speed never changes."""
    return None if ease == "linear" else float(np.abs(np.diff(CURVES[ease])).argmax() / 2000)


def clouds(w, h, rng, cells=3, octaves=7, rough=0.55):
    """Fractal noise from 0 to 1. Drawn at quarter size when its finest grain allows."""
    size = (w, h) if cells * 2 ** (octaves - 1) > max(w, h) / 12 or h < 8 else (w // 4, h // 4)
    out = np.zeros(size[::-1], np.float32)
    for i in range(octaves):
        n = cells * 2**i
        grid = rng.random((max(2, round(n * h / max(w, h))) + 2, max(2, round(n * w / max(w, h))) + 2)).astype(np.float32)
        out += rough**i * cv2.resize(grid, size, interpolation=cv2.INTER_CUBIC)
    out = out if size == (w, h) else cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    return (out - out.min()) / np.ptp(out)


def tint(level, dark, light):
    return level[..., None] * np.float32(light) + (1 - level[..., None]) * np.float32(dark)


def ridge(w, h, rng):
    warm = rng.random()
    low, high = (
        (np.float32([235, 170, 110]), np.float32([70, 95, 160]))
        if warm > 0.5
        else (np.float32([200, 215, 225]), np.float32([60, 120, 190]))
    )
    down = np.linspace(0, 1, h, dtype=np.float32)[:, None].repeat(w, 1)
    out = tint(down, high, low) + 60 * (clouds(w, h, rng, 4)[..., None] - 0.45)
    base = np.float32(rng.choice([[40, 62, 38], [58, 48, 40], [30, 45, 60]]))
    for i in range(5):
        line = clouds(w, 2, rng, 3 + i, 8, 0.5)[0] * h * 0.28 + h * (0.32 + 0.13 * i)
        mask = np.clip(np.arange(h, dtype=np.float32)[:, None] - line[None], 0, 1)[..., None]
        rock = clouds(w, h, rng, 12 + 6 * i, 6, 0.7)[..., None]
        near = (i + 1) / 5
        out = out * (1 - mask) + mask * ((base * (0.5 + 1.2 * rock)) * near + low * (1 - near) * 0.8)
    return out


def leaves(w, h, rng):
    out = np.zeros((h, w, 3), np.uint8)
    hue = rng.choice([[60, 120, 40], [170, 95, 30], [40, 105, 80]])
    for depth in range(4):
        for _ in range(700):
            size = rng.uniform(0.02, 0.05) * w * (0.6 + 0.3 * depth)
            shade = np.clip(hue * (0.25 + 0.3 * depth) * rng.uniform(0.6, 1.4) + rng.uniform(-10, 10, 3), 0, 255)
            at = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            turn = rng.uniform(0, 180)
            cv2.ellipse(out, at, (int(size), int(size * 0.38)), turn, 0, 360, shade.tolist(), -1, cv2.LINE_AA)
            cv2.ellipse(out, at, (int(size), 1), turn, 0, 360, (shade * 1.3).clip(0, 255).tolist(), 1, cv2.LINE_AA)
        if depth < 2:
            out = cv2.GaussianBlur(out, (0, 0), 6 - 3 * depth)
    return out * (0.6 + 0.8 * clouds(w, h, rng, 3)[..., None])


def city(w, h, rng):
    out = tint(np.linspace(0, 1, h, dtype=np.float32)[:, None].repeat(w, 1), [12, 14, 40], [90, 60, 90]) + 30 * clouds(w, h, rng)[..., None]
    out = out.copy()
    for row in range(3):
        x = -20
        while x < w:
            bw, top = int(rng.uniform(0.06, 0.16) * w), int(h * rng.uniform(0.15 + 0.17 * row, 0.45 + 0.17 * row))
            out[top:, max(x, 0) : x + bw] = np.float32([28, 30, 42]) * (0.6 + 0.35 * row)
            step = int(w * 0.013) + 2
            for y in range(top + step, h - step, step * 2):
                for wx in range(max(x, 0) + step, min(x + bw, w) - step, step * 2):
                    if rng.random() < 0.4:
                        out[y : y + step, wx : wx + step] = np.float32([250, 205, 130]) * rng.uniform(0.4, 1)
            x += bw + int(rng.integers(2, 30))
    small = cv2.resize(out, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    return out + 0.5 * cv2.resize(cv2.GaussianBlur(small, (0, 0), w / 480), (w, h))


def stone(w, h, rng):
    height = clouds(w, h, rng, 5, 9, 0.62)
    light = cv2.Sobel(height, cv2.CV_32F, 1, 0) + cv2.Sobel(height, cv2.CV_32F, 0, 1)
    colour = rng.choice([[150, 125, 100], [120, 128, 135], [165, 110, 85]])
    return tint(clouds(w, h, rng, 4), colour * 0.6, colour * 1.2) + 500 * light[..., None].clip(-0.15, 0.15)


def bokeh(w, h, rng):
    light = np.zeros((h // 4, w // 4, 3), np.float32)
    for _ in range(90):
        spot = np.zeros_like(light)
        r = int(rng.uniform(0.02, 0.07) * w / 4)
        at = (int(rng.integers(0, w // 4)), int(rng.integers(0, h // 4)))
        cv2.circle(spot, at, r, (rng.uniform(20, 110, 3) * [1.3, 1, 0.8]).tolist(), -1, cv2.LINE_AA)
        light += spot
    return tint(clouds(w, h, rng, 2, 4), [20, 14, 30], [70, 45, 60]) + cv2.resize(light, (w, h))


def photo(name):
    def draw(w, h, rng):
        image = getattr(photos, name)()[..., :3]
        ih, iw = image.shape[:2]
        scale = max(w / iw, h / ih)
        image = cv2.resize(image, None, fx=scale * 1.001, fy=scale * 1.001, interpolation=cv2.INTER_CUBIC)
        y, x = (image.shape[0] - h) // 2, (image.shape[1] - w) // 2
        image = image[y : y + h, x : x + w].astype(np.float32)
        return 1.8 * image - 0.8 * cv2.GaussianBlur(image, (0, 0), 3) + 14 * (clouds(w, h, rng, 60, 4, 0.8)[..., None] - 0.5)

    return draw


SCENES = {"ridge": ridge, "leaves": leaves, "city": city, "stone": stone, "bokeh": bokeh}
SCENES |= {name: photo(name) for name in ("astronaut", "coffee", "chelsea", "rocket")}


@lru_cache(maxsize=24)
def canvas(name, w, h):
    """`ridge:3` is the third ridge picture. The same name always gives the same pixels."""
    scene, _, seed = name.partition(":")
    rng = np.random.default_rng([int(seed or 0), *scene.encode()])
    return SCENES[scene](round(w * MARGIN), round(h * MARGIN), rng).clip(0, 255).astype(np.uint8)


def frame_canvas(image, w, h, centre, zoom, turn=0.0):
    """The camera's view: `centre` is in canvas pixels."""
    grid = cv2.getRotationMatrix2D(centre, turn, zoom)
    grid[:, 2] += (w / 2 - centre[0], h / 2 - centre[1])
    return cv2.warpAffine(image, grid, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def paste(frame, sprite, centre, scale=1.0, turn=0.0, opacity=1.0, reveal=1.0):
    """Blend a premultiplied RGBA float sprite onto the frame, in place, with sub-pixel accuracy."""
    if opacity <= 0 or scale <= 0 or reveal <= 0:
        return
    h, w = sprite.shape[:2]
    if reveal < 1:
        sprite = sprite.copy()
        sprite[:, round(w * reveal) :] = 0
    rx, ry = (scale * (np.hypot(w, h) if turn else side) / 2 + 2 for side in (w, h))
    x0, y0 = max(0, int(centre[0] - rx)), max(0, int(centre[1] - ry))
    x1, y1 = min(frame.shape[1], int(centre[0] + rx) + 1), min(frame.shape[0], int(centre[1] + ry) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    grid = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), turn, scale)
    grid[:, 2] += (centre[0] - (w - 1) / 2 - x0, centre[1] - (h - 1) / 2 - y0)
    top = cv2.warpAffine(sprite * np.float32(opacity) if opacity < 1 else sprite, grid, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    through = cv2.merge([1 - top[..., 3]] * 3)
    under = cv2.multiply(frame[y0:y1, x0:x1], through, dtype=cv2.CV_32F)
    frame[y0:y1, x0:x1] = cv2.add(under, cv2.cvtColor(top, cv2.COLOR_RGBA2RGB), dtype=cv2.CV_8U)


def premultiply(image):
    rgba = np.asarray(image, np.float32)
    alpha = rgba[..., 3:] / 255
    return np.concatenate([rgba[..., :3] * alpha, alpha], 2)


def face_for(font, px):
    try:
        return ImageFont.truetype(f"{font}.ttf", px)
    except OSError:
        family = {"arialbd": "Sans-Bold", "georgiab": "Serif-Bold", "segoeui": "Sans-Regular"}[font]
        return ImageFont.truetype(f"Liberation{family}.ttf", px)


def text_sprite(text, px, colour="white", font="arialbd", outline=None):
    """Sprite trimmed to its ink, height of its capital letters, and how far the ink's middle sits below theirs."""
    face = face_for(font, px)
    stroke = max(2, px // 14) if outline else 0
    x0, y0, x1, y1 = face.getbbox(text, stroke_width=stroke)
    image = Image.new("RGBA", (x1 - x0 + 4, y1 - y0 + 4))
    ImageDraw.Draw(image).text((2 - x0, 2 - y0), text, colour, face, stroke_width=stroke, stroke_fill=outline)
    ink = image.getbbox()
    top, bottom = face.getbbox("H")[1::2]
    return premultiply(image.crop(ink)), bottom - top, (ink[1] + ink[3]) / 2 - 2 + y0 - (top + bottom) / 2


def letter_edges(text, px, font):
    """How much of the line's width is shown after each letter."""
    face = face_for(font, px)
    return [face.getlength(text[: i + 1]) / face.getlength(text) for i in range(len(text))]


def shape_sprite(what, w, h, colour):
    """A shaded object: card, ball, wheel, button or cursor."""
    big = Image.new("RGBA", (w * 2, h * 2))
    draw = ImageDraw.Draw(big)
    box = (4, 4, w * 2 - 5, h * 2 - 5)
    if what in ("ball", "wheel"):
        draw.ellipse(box, colour)
    elif what == "cursor":
        points = [(0, 0), (0, 0.8), (0.2, 0.62), (0.35, 0.97), (0.5, 0.9), (0.35, 0.57), (0.62, 0.55)]
        draw.polygon([(4 + x * w * 1.8, 4 + y * h * 1.9) for x, y in points], "white", "black", 5)
    else:
        draw.rounded_rectangle(box, min(w, h) // 4, colour)
    if what == "wheel":
        for i in range(3):
            turn = i * np.pi / 3
            dx, dy = np.cos(turn) * (w - 8), np.sin(turn) * (h - 8)
            draw.line((w - dx, h - dy, w + dx, h + dy), "white" if i else "black", w // 8)
    sprite = premultiply(big.resize((w, h), Image.LANCZOS))
    if what != "cursor":
        shade = np.linspace(1.12, 0.78, h, dtype=np.float32)[:, None, None]
        sprite[..., :3] = np.minimum(sprite[..., :3] * shade, 255 * sprite[..., 3:])
    return sprite
