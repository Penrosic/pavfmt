"""One test clip: what is declared here is drawn, played and written down as truth, so the three cannot disagree. All times are ms."""

from fractions import Fraction
from itertools import pairwise

import av
import cv2
import numpy as np

import picture
import sound

RATE = sound.RATE
BIT_RATE = 3_000_000  # bit/s, about what social apps serve


def db(level):
    return 10 ** (level / 20)


class Track:
    """A value over time: at rest, then one eased move after another."""

    def __init__(self, value):
        self.rest, self.moves = np.array(value, float), []

    def add(self, at, ms, to, ease):
        self.moves.append((at, ms, self(at), np.array(to, float), picture.EASE[ease]))

    def __call__(self, now):
        value = self.rest
        for at, ms, a, b, ease in self.moves:
            if now >= at:
                value = a + (b - a) * ease(min(1, (now - at) / ms))
        return value


class Shot:
    def __init__(self, image, start, join, ms, centre, zoom):
        self.image, self.start, self.join, self.ms = image, start, join, ms
        self.centre, self.zoom, self.turn = Track(centre), Track(zoom), Track(0)
        self.drift, self.shakes = (0, 0), []


class Layer:
    def __init__(self, sprite, at, start, end, what, shot):
        self.sprite, self.start, self.end, self.what, self.shot = sprite, start, end, what, shot
        self.pos, self.scale, self.turn, self.opacity, self.reveal = Track(at), Track(1), Track(0), Track(1), Track(1)
        self.path, self.steps = None, None


class Clip:
    def __init__(self, name, size, fps, seconds, seed, intent, vary=False, sound_from=0, has_sound=True, sway=2.0):
        self.name, (self.w, self.h), self.fps, self.intent = name, size, fps, intent
        self.rng = np.random.default_rng(seed)
        self.sound_from, self.has_sound = sound_from, has_sound
        self.sway = sway  # pixels the camera drifts even at rest, as a held or stabilised one does. A freeze stops it
        if vary:  # a phone in dim light: gaps of one, two or three ticks, never quite even
            gaps = self.rng.choice([1, 1, 1, 1, 2, 3], round(seconds * fps)) * 1000 / fps + self.rng.uniform(-3, 3, round(seconds * fps))
            times = np.concatenate([[0], np.cumsum(gaps)])
            self.times = np.round(times[times < seconds * 1000] * 90) / 90
        else:
            self.times = np.arange(round(seconds * fps)) * 1000 / fps
        self.length = float(self.times[-1] + 1000 / fps)
        self.shots, self.layers, self.flashes, self.speeds = [], [], [], [(0, 1)]
        self.stems, self.ducks, self.gates = [], [], []
        self.events, self.links, self.asked = [], [], []

    # Clock

    def frame(self, ms):
        """The first frame shown at or after `ms`."""
        return min(int(np.searchsorted(self.times, ms - 0.01)), len(self.times) - 1)

    def snap(self, ms):
        return float(self.times[self.frame(ms)])

    def clock(self, now):
        """Time inside the footage, which `speed` can slow, stop or hurry."""
        total = 0.0
        for (a, va), (b, vb) in pairwise([*self.speeds, (1e9, self.speeds[-1][1])]):
            if now <= a:
                break
            part = min(now, b) - a
            total += part * (va + (vb - va) * part / (b - a) / 2)
        return total

    def event(self, track, kind, start, end=None, **data):
        count = sum(e["kind"] == kind for e in self.events) + 1
        row = {"id": f"{kind}{count}", "track": track, "kind": kind, "start": start, "end": start if end is None else end, "data": data}
        self.events.append(row)
        return row

    # Picture

    def shot(self, start, image, join="cut", ms=0, centre=(0, 0), zoom=1.0, direction=None, **data):
        """`join` is `cut` or a transition of `ms`. `centre` is how far the camera sits from the middle, in pixels."""
        start = self.snap(start)
        if self.shots and join == "cut":
            event = self.event("picture", "cut", start, frame=self.frame(start), **data)
        elif self.shots:
            data |= {"direction": direction} if direction else {}
            event = self.event("picture", "transition", start, self.snap(start + ms), type=join, frame=self.frame(start), **data)
        else:
            event = None
        self.shots.append(Shot(image, start, join, ms, centre, zoom))
        self.shots[-1].event = event
        return event

    def camera(self, move, at, ms, amount, ease="linear", **data):
        """`amount` is pixels for pans and shakes, a ratio for zooms, degrees for rotation."""
        shot = [s for s in self.shots if s.start <= at][-1]
        if move == "shake":
            shot.shakes.append((at, ms, amount, self.rng.uniform(0, 6.28, 4)))
        elif move.startswith("zoom"):
            shot.zoom.add(at, ms, shot.zoom(at) * (amount if move == "zoom_in" else 1 / amount), ease)
        elif move == "rotate":
            shot.turn.add(at, ms, shot.turn(at) + amount, ease)
        else:
            way = {"pan_left": (-1, 0), "pan_right": (1, 0), "tilt_up": (0, -1), "tilt_down": (0, 1)}[move]
            shot.centre.add(at, ms, shot.centre(at) + np.multiply(way, amount), ease)
        extra = {} if move == "shake" else {"ease": ease} | self._seen(at, ms, ease)
        return self.event("picture", "camera", at, at + ms, move=move, amount=amount, **extra, **data)

    @staticmethod
    def _seen(at, ms, ease):
        a, b = picture.seen_span(ease)
        return {"seen": [round(at + a * ms, 1), round(at + b * ms, 1)]}

    def flash(self, at, frames=4, colour="white"):
        i = self.frame(at)
        self.flashes.append((i, frames))
        return self.event("picture", "flash", float(self.times[i]), float(self.times[i + frames]), colour=colour, frame=i)

    def speed(self, *points):
        """Playback speed as (ms, times normal) points joined by straight lines."""
        self.speeds = [(0, 1), *points]
        for (a, va), (b, vb) in pairwise(points):
            if va == vb == 0:
                self.event("picture", "freeze", self.snap(a), self.snap(b))
            elif va != vb and b - a > 1:
                self.event("picture", "speed", a, b, **{"from": va, "to": vb})

    def layer(self, sprite, at, start, end=None, what="object", enter="cut", enter_ms=0, in_scene=False, truth=True):
        shot = [s for s in self.shots if s.start <= start][-1] if in_scene else None
        layer = Layer(sprite, at, start, self.length if end is None else end, what, shot)
        self.layers.append(layer)
        if enter == "fade":
            layer.opacity = Track(0)
            layer.opacity.add(start, enter_ms, 1, "linear")
        elif enter == "wipe":
            layer.reveal = Track(0)
            layer.reveal.add(start, enter_ms, 1, "linear")
        elif enter == "pop":
            layer.scale = Track(0.3)
            layer.scale.add(start, enter_ms, 1, "overshoot")
        layer.enter = (enter, start + enter_ms) if truth else None
        return layer

    def thing(self, shape, w, h, colour, *args, **options):
        return self.layer(picture.shape_sprite(shape, w, h, colour), *args, **options)

    def box(self, layer, now):
        (x, y), scale = self._place(layer, now)
        h, w = layer.sprite.shape[:2]
        return [round(float(v), 1) for v in (x - w * scale / 2, y - h * scale / 2, w * scale, h * scale)]

    def _place(self, layer, now):
        if not layer.shot:
            return layer.pos(now), float(layer.scale(now))
        centre, zoom, _ = self._view(layer.shot, now)
        at = layer.path(self.clock(now)) if layer.path else layer.pos(now)
        middle = np.array([self.w, self.h]) / 2
        return (at - (centre - middle * picture.MARGIN) - middle) * zoom + middle, float(layer.scale(now)) * zoom

    def move(self, layer, at, ms, to=None, scale=None, turn=None, ease="linear", **data):
        before = self.box(layer, at)
        for track, goal in ((layer.pos, to), (layer.scale, scale), (layer.turn, turn)):
            if goal is not None:
                track.add(at, ms, goal, ease)
        data |= {"box_from": before, "box_to": self.box(layer, at + ms), "ease": ease, "what": layer.what}
        data |= {"scale": scale} if scale else {}
        data |= {"rotate": turn} if turn else {}
        data |= {"overshoot": picture.OVERSHOOT[ease]} if picture.OVERSHOOT[ease] else {}
        data |= {"peak": at + picture.fastest(ease) * ms} if picture.fastest(ease) is not None else {}
        return self.event("picture", "move", at, at + ms, **data, **self._seen(at, ms, ease))

    def text(
        self,
        text,
        at,
        start,
        end=None,
        px=90,
        colour="white",
        font="arialbd",
        outline="black",
        role="title",
        enter="cut",
        enter_ms=0,
        came_from=None,
        ease="out",
        what=None,
    ):
        """Words on screen. `enter="slide"` moves in from `came_from`; `enter="type"` adds one letter at a time."""
        sprite, height, _ = picture.text_sprite(text, px, colour, font, outline)
        start, end = self.snap(start), self.length if end is None else self.snap(end)
        style = {"slide": "cut", "type": "cut"}.get(enter, enter)
        layer = self.layer(sprite, came_from or at, start, end, what or f'text "{text}"', style, enter_ms, truth=False)
        if enter == "slide":
            self.move(layer, start, enter_ms, to=at, ease=ease)
        if enter == "pop":
            self.event(
                "picture",
                "move",
                start,
                start + enter_ms,
                what=layer.what,
                ease="overshoot",
                overshoot=picture.OVERSHOOT["overshoot"],
                optional=True,
            )
        if enter == "type":
            layer.steps = (start, enter_ms, picture.letter_edges(text, px, font))
        row = self.event(
            "text",
            "text",
            start,
            end,
            text=text,
            box=self.box(layer, start + enter_ms),
            height=height,
            colour=colour,
            role=role,
            enter=enter,
        )
        if enter_ms:
            row["data"]["enter_ms"] = enter_ms
        layer.row = row
        return layer

    def captions(self, words, y, px=96, group=3, lead=0, active="#ffd400"):
        """Word-by-word captions: each group builds up as it is spoken, the newest word in the active colour."""
        for g in range(0, len(words), group):
            part = words[g : g + group]
            sprites = [picture.text_sprite(w, px, "white", outline="black") for w, *_ in part]
            lit = [picture.text_sprite(w, px, active, outline="black")[0] for w, *_ in part]
            gap = px * 0.3
            width = sum(s.shape[1] for s, *_ in sprites) + gap * (len(part) - 1)
            starts = [self.snap(max(0, s - lead)) for _, s, _ in part]
            later = words[g + group][1] - lead if g + group < len(words) else 1e9
            end = self.snap(min(later, part[-1][2] + 350, self.length))
            x, boxes = (self.w - width) / 2, []
            for i, (sprite, _, drop) in enumerate(sprites):
                at = (x + sprite.shape[1] / 2, y + drop)
                swap = starts[i + 1] if i + 1 < len(part) else end
                self.layer(lit[i], at, starts[i], swap, truth=False)
                boxes.append(self.box(self.layer(sprite, at, swap, end, truth=False), swap))
                x += sprite.shape[1] + gap
            top, low = min(b[1] for b in boxes), max(b[1] + b[3] for b in boxes)
            box = [boxes[0][0], top, round(boxes[-1][0] + boxes[-1][2] - boxes[0][0], 1), round(low - top, 1)]
            rows = [{"text": w, "start": s, "end": end, "box": b} for (w, *_), s, b in zip(part, starts, boxes)]
            self.event(
                "text",
                "text",
                starts[0],
                end,
                text=" ".join(w for w, *_ in part),
                box=box,
                height=sprites[0][1],
                colour="white",
                role="caption",
                enter="cut",
                words=rows,
            )

    # Sound

    def stem(self, bus, at, samples, level, event=None):
        stereo = samples if samples.ndim == 2 else np.repeat(samples[:, None], 2, 1)
        self.stems.append((bus, round(at * 48), stereo * db(level), event))

    def fx(self, shape, at, point="onset", level=-10, ms=None, pan=0.0, to_pan=None, **data):
        """A sound effect whose onset, peak or end falls at `at`."""
        x, onset, peak, end = sound.effect(shape, ms, self.rng)
        zero = at - {"onset": onset, "peak": peak, "end": end}[point]
        side = np.linspace(pan, pan if to_pan is None else to_pan, len(x))
        stereo = x[:, None] * np.stack([np.minimum(1, 1 - side), np.minimum(1, 1 + side)], 1)
        data |= {"to_pan": to_pan} if to_pan is not None else {}
        row = self.event("sound", "effect", zero + onset, zero + end, shape=shape, onset=zero + onset, peak=zero + peak, pan=pan, **data)
        self.stem("effect", zero, stereo, level, row)
        return row

    def link(self, heard, seen, moment="start", point="onset", about=None):
        """Tie a sound to a picture. `about` is how a question may name the picture moment."""
        when = {"start": seen["start"], "stop": seen["end"], "middle": (seen["start"] + seen["end"]) / 2}[moment]
        at = {"onset": heard["start"], "end": heard["end"]}.get(point) or heard["data"][point]
        self.links.append(
            {"sound": heard["id"], "picture": seen["id"], "moment": moment, "point": point, "offset": round(at - when, 1)}
            | ({"about": about} if about else {})
        )

    def say(self, voice, at, text, level=-8, stressed=(), tone=None):
        """Speech starting at `at`. Returns the words as (text, start, end)."""
        x, words = sound.speak(voice, text, self.cache)
        shift = at - words[0][1]
        words = [(w, a + shift, b + shift) for w, a, b in words]
        self.stem("voice", shift, x, level)
        minutes = (words[-1][2] - words[0][1]) / 60000
        line = {"text": " ".join(w for w, *_ in words), "speaker": voice, "wpm": round(len(words) / minutes)}
        self.event("voice", "speech", words[0][1], words[-1][2], **line, **({"tone": tone} if tone else {}))
        for w, a, b in words:
            flags = {"filler": True} if w.lower() in sound.FILLERS else {}
            self.event("voice", "word", a, b, text=w, speaker=voice, **flags, **({"stressed": True} if w in stressed else {}))
        return words

    def play(self, plan, key, at=0, level=-12, fade_in=0, fade_out=0, until=None, character=None):
        """Music from [(section, bars, tempo)]. It is trimmed at `until` or the end of the clip."""
        x, beats, sections = sound.music(plan, key)
        until = min(until or 1e9, self.length, at + len(x) / 48)
        x = x[: round((until - at) * 48)] / np.abs(x).max()
        ramp = np.arange(len(x)) / 48
        if fade_in:
            x = x * np.minimum(1, ramp / fade_in)[:, None]
            self.event("sound", "fade_in", at, at + fade_in)
        if fade_out:
            x = x * np.minimum(1, (len(x) / 48 - ramp) / fade_out)[:, None]
            self.event("sound", "fade_out", until - fade_out, until)
        self.stem("music", at, x, level)
        runs = []
        for label, a, b, bpm in sections:
            a, b = at + a, min(at + b, until)
            if a >= until - 1:
                break
            self.event("music", "section", a, b, label=label, level=round(20 * np.log10(sound.LOUDNESS[label]), 1))
            if runs and runs[-1][0] == bpm:
                runs[-1][2] = b
            else:
                runs.append([bpm, a, b])
        for bpm, a, b in runs:
            self.event("music", "music", a, b, tempo=bpm, key=key, **({"character": character} if character else {}))
        for ms, down, bar in beats:
            if at + ms < until - 20:
                faint = {"optional": True} if next(s for s in reversed(sections) if s[1] <= ms + 1)[0] in ("intro", "break") else {}
                self.event("music", "beat", at + ms, down=down, bar=bar, **faint)

    def beats(self):
        return [e["start"] for e in self.events if e["kind"] == "beat"]

    def duck(self, start, end, depth=12, fall=80, rise=250):
        """Music pulled down by `depth` dB. It starts to fall at `start` and is fully back at `end`."""
        self.ducks.append((start, end, depth, fall, rise))
        return self.event("sound", "duck", start, end, depth=depth)

    def room(self, level=-44, label="room tone"):
        n = round(self.length * 48)
        noise = np.stack([sound.band(self.rng.standard_normal(n), 80, 2500) for _ in range(2)], 1)
        self.stem("room", 0, noise / np.abs(noise).max() * (1 + 0.2 * np.sin(np.arange(n) / RATE))[:, None], level + 12)
        self.event("sound", "ambience", 0, self.length, labels=[label])

    def mix(self):
        n = round(self.length * 48)
        buses = {b: np.zeros((n, 2)) for b in ("music", "voice", "effect", "room")}
        for bus, at, x, _ in self.stems:
            lead = max(0, -at)
            block = x[lead : lead + n - max(at, 0)]
            buses[bus][max(at, 0) : max(at, 0) + len(block)] += block
        now = np.arange(n) / 48
        for start, end, depth, fall, rise in self.ducks:
            buses["music"] *= db(np.interp(now, [start, start + fall, end - rise, end], [0, -depth, -depth, 0]))[:, None]
        out = sum(buses.values())
        for start, end in self.gates:
            out *= np.interp(now, [start, start + 4, end - 4, end], [1, 0, 0, 1])[:, None]
        for _, at, x, row in self.stems:
            if row:
                window = slice(max(0, round(row["data"]["peak"] * 48) - 960), round(row["data"]["peak"] * 48) + 960)
                own = np.zeros((n, 2))
                own[max(at, 0) : at + len(x)] = x[max(0, -at) : n - at][: n - max(at, 0)]
                rest = np.sqrt(np.mean((out[window] - own[window]) ** 2)) + 1e-5
                row["data"]["level"] = min(60, round(20 * np.log10(np.sqrt(np.mean(own[window] ** 2)) / rest), 1))
        out *= db(-1.5) / max(np.abs(out).max(), 1e-9) if self.stems else 1
        quiet = np.append(
            np.abs(out).max(1).reshape(-1, 48).max(1) < db(-60)
            if n % 48 == 0
            else [np.abs(p).max() < db(-60) for p in np.array_split(out, n // 48)],
            False,
        )
        since = None
        for ms, still in enumerate(quiet):
            if still and since is None:
                since = ms
            elif not still and since is not None:
                if ms - since >= 200:
                    self.event("sound", "silence", since, min(ms, self.length))
                since = None
        return out

    # Drawing

    def _view(self, shot, now):
        clock = self.clock(now) / 1000
        drift = np.multiply(shot.drift, clock - self.clock(shot.start) / 1000)
        sway = self.sway * np.array([np.sin(2.1 * clock) + np.sin(3.7 * clock + 1), np.sin(1.7 * clock + 2) + np.sin(4.3 * clock)]) / 2
        centre = np.array([self.w, self.h]) * picture.MARGIN / 2 + shot.centre(now) + drift + sway
        for at, ms, px, phase in shot.shakes:
            p = (now - at) / ms
            if 0 <= p < 1:
                swing = [np.sin(now / 1000 * f * 6.283 + a) for f, a in zip((7.3, 11.1, 8.7, 12.9), phase)]
                centre = centre + px * min(1, 6 * p, 6 * (1 - p)) * np.array([swing[0] + swing[1], swing[2] + swing[3]]) / 2
        return centre, float(shot.zoom(now)), float(shot.turn(now))

    def _draw_shot(self, shot, now, zoom=1.0):
        centre, scale, turn = self._view(shot, now)
        out = picture.frame_canvas(picture.canvas(shot.image, self.w, self.h), self.w, self.h, tuple(centre.tolist()), scale * zoom, turn)
        self._draw_layers(out, [x for x in self.layers if x.shot is shot], now)
        return out

    def _draw_layers(self, out, layers, now):
        for layer in layers:
            if layer.start - 0.01 <= now < layer.end - 0.01:
                at, scale = self._place(layer, now)
                reveal = float(layer.reveal(now))
                if layer.steps:
                    start, ms, edges = layer.steps
                    reveal = edges[min(len(edges) - 1, int((now - start + 0.01) / ms * len(edges)))]
                turn = float(layer.turn(now)) + (self.clock(now) * layer.spin if hasattr(layer, "spin") else 0)
                picture.paste(out, layer.sprite, at, scale, turn, float(layer.opacity(now)), reveal)

    def _join(self, shot, before, i, now):
        """A frame inside the transition into `shot`."""
        first = self.frame(shot.start)
        count = self.frame(shot.start + shot.ms) - first
        p, w = (i - first + 1) / (count + 1), self.w
        if shot.join in ("push", "whip"):
            slide = picture.EASE["in-out"](p)
            way = 1 if (shot.event["data"].get("direction") or "left") == "left" else -1
            x = round(w * slide)
            pair = [self._draw_shot(before, now), self._draw_shot(shot, now)][::way]
            out = np.concatenate(pair, 1)
            out = out[:, x : x + w] if way == 1 else out[:, w - x : 2 * w - x]
            if shot.join == "whip":
                out = cv2.blur(np.ascontiguousarray(out), (max(1, round(w * 0.25 * np.sin(np.pi * p))), 1))
            return np.ascontiguousarray(out)
        if shot.join == "zoom":
            old, new = self._draw_shot(before, now, 1 + 1.6 * p**2), self._draw_shot(shot, now, 1 + 0.5 * (1 - p) ** 2)
            blend = float(np.clip((p - 0.3) / 0.4, 0, 1))
            return cv2.addWeighted(old, 1 - blend, new, blend, 0)
        old, new = self._draw_shot(before, now), self._draw_shot(shot, now)
        if shot.join == "wipe":
            edge = np.clip((p * (w + 40) - np.arange(w, dtype=np.float32)) / 40, 0, 1)[None, :, None]
            return (old * (1 - edge) + new * edge).astype(np.uint8)
        return cv2.addWeighted(old, 1 - p, new, p, 0)

    def frames(self):
        grain = np.random.default_rng(0).normal(128, 3.2, (self.h + 64, self.w + 64, 1)).clip(0, 255).astype(np.uint8).repeat(3, 2)
        for i, now in enumerate(self.times):
            k = max(j for j, s in enumerate(self.shots) if s.start <= now + 0.01)
            shot = self.shots[k]
            joining = k and shot.join != "cut" and now < shot.start + shot.ms - 0.01
            out = self._join(shot, self.shots[k - 1], i, now) if joining else self._draw_shot(shot, now)
            self._draw_layers(out, [x for x in self.layers if not x.shot], now)
            for at, count in self.flashes:
                if at <= i < at + count:
                    out = cv2.addWeighted(out, 1, np.full_like(out, 255), 0.95 * (1 - (i - at) / count), 0)
            x, y = np.random.default_rng(round(self.clock(now) * 10)).integers(0, 64, 2)
            yield cv2.addWeighted(out, 1, grain[y : y + self.h, x : x + self.w], 1, -128)

    # Files

    def finish(self):
        """Complete the truth that follows from everything declared: what is visible, still, or paused."""
        for layer in self.layers:
            if not layer.enter:
                continue
            shown = [now for now in self.times if layer.start - 0.01 <= now < layer.end - 0.01 and self._visible(layer, now)]
            slid = not self._visible(layer, layer.start) if layer.enter[0] == "cut" else False
            landed = next(
                (e["end"] for e in self.events if e["kind"] == "move" and e["data"]["what"] == layer.what and slid), layer.enter[1]
            )
            style = "slide" if slid else layer.enter[0]
            self.event(
                "picture",
                "appear",
                shown[0],
                max(shown[0], landed),
                what=layer.what,
                style=style,
                box=self.box(layer, landed),
                **({"optional": True} if shown[0] == 0 else {}),
            )
            if shown[-1] < self.times[-1]:
                gone = self.snap(shown[-1] + 1)
                self.event(
                    "picture",
                    "vanish",
                    gone,
                    what=layer.what,
                    box=self.box(layer, shown[-1]),
                    **({"optional": True} if layer.shot or any(abs(shot.start - gone) < 1 for shot in self.shots) else {}),  # the cut tells it
                )
        joins = [s.start for s in self.shots] + [self.length]
        for n, (a, b) in enumerate(pairwise(joins), 1):
            self.event("picture", "shot", a, b, n=n)
        if self.sway:
            self.event("picture", "camera", 0, self.length, move="shake", amount=self.sway, optional=True)
        else:
            self.event("picture", "freeze", 0, self.length, optional=True)
        words = sorted((e for e in self.events if e["kind"] == "word"), key=lambda e: e["start"])
        for a, b in pairwise(words):
            if 300 <= b["start"] - a["end"] <= 3000:
                self.event("voice", "pause", a["end"], b["start"])

    def _visible(self, layer, now):
        x, y, w, h = self.box(layer, now)
        return x < self.w - 1 and y < self.h - 1 and x + w > 1 and y + h > 1 and layer.opacity(now) >= 0

    def truth(self):
        source = {"width": self.w, "height": self.h, "fps": self.fps, "frames": len(self.times), "duration": self.length}
        source |= {"variable": True, "times": self.times.tolist()} if np.ptp(np.diff(self.times)) > 1 else {}
        source |= {"sound": self.has_sound, "sound_from": self.sound_from}
        heard = {e["data"]["shape"] for e in self.events if e["kind"] == "effect"}
        kinds = {e["kind"] for e in self.events if not e["data"].get("optional")}
        absent = [
            k
            for k in ("cut", "transition", "flash", "camera", "freeze", "text", "speech", "music", "effect", "silence", "duck")
            if k not in kinds
        ]
        absent += [s for s in sound.EFFECTS if s not in heard]
        rows = sorted(self.events, key=lambda e: (e["start"], e["track"]))
        return tidy(
            {
                "version": 1,
                "clip": self.name,
                "intent": self.intent,
                "source": source,
                "events": rows,
                "links": self.links,
                "absent": absent,
            }
        )

    def write(self, path, samples):
        part = path.with_suffix(".part")
        with av.open(str(part), "w", "mp4", options={"movflags": "+faststart"}) as box:
            video = box.add_stream(
                "libx264",
                rate=Fraction(self.fps),
                options={"preset": "faster", "profile": "high", "maxrate": "4500k", "bufsize": "6000k", "threads": "4"},
            )
            video.width, video.height, video.pix_fmt, video.bit_rate = self.w, self.h, "yuv420p", BIT_RATE
            video.codec_context.time_base = video.time_base = Fraction(1, 90000)
            for tag in ("colorspace", "color_primaries", "color_trc", "color_range"):
                setattr(video.codec_context, tag, 1)
            if self.has_sound:
                audio = box.add_stream("aac", rate=RATE, layout="stereo", bit_rate=128_000)
                first = round(self.sound_from * 48)
                block = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples[first:].T.astype(np.float32)), "fltp", "stereo")
                block.sample_rate, block.time_base, block.pts = RATE, Fraction(1, RATE), first
            for now, image in zip(self.times, self.frames()):
                frame = av.VideoFrame.from_ndarray(image, "rgb24").reformat(
                    format="yuv420p", dst_colorspace="ITU709", dst_color_range="MPEG"
                )
                frame.pts, frame.time_base = round(now * 90), Fraction(1, 90000)
                box.mux(video.encode(frame))
            box.mux(video.encode())
            if self.has_sound:
                box.mux(audio.encode(block))
                box.mux(audio.encode())
        part.replace(path)

    # Questions

    def ask(self, skill, question, answer, tol=None, unit="", wrong=None, must=None, never=()):
        """A number with `tol`, a choice with `wrong` options, or text that `must` hold some words."""
        if wrong is not None:
            options = [str(o) for o in self.rng.permutation([answer, *wrong])]
            letters = dict(zip("abcdef", options))
            check = {"type": "choice", "value": "abcdef"[options.index(str(answer))], "options": letters}
        elif tol is not None:
            check = {"type": "number", "value": answer, "tol": tol, "unit": unit}
        else:
            check = {"type": "text", "must": must or [answer], "never": list(never)}
        self.asked.append({"skill": skill, "question": question, "answer": f"{answer} {unit}".strip(), "check": check})

    def ask_times(self, question, values, tol):
        """A complete list: right only if every time is there and nothing else."""
        values = sorted(round(v / 1000, 2) for v in values)
        check = {"type": "times", "values": values, "tol": tol}
        self.asked.append({"skill": "complete", "question": question, "answer": ", ".join(map(str, values)), "check": check})

    def ask_words(self, question, sentence, skill="transcript"):
        """The exact words. One slip is allowed in ten words, and one in a shorter sentence."""
        errors = max(0.1, round(1 / len(sentence.split()) + 0.005, 2))
        check = {"type": "words", "value": sentence, "errors": errors}
        self.asked.append({"skill": skill, "question": question, "answer": sentence, "check": check})


def tidy(value):
    if isinstance(value, dict):
        return {k: tidy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [tidy(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return round(value, 1 if abs(value) >= 20 else 3) if isinstance(value, float) else value
