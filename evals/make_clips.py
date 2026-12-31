# /// script
# requires-python = ">=3.12"
# dependencies = ["av", "numpy", "opencv-python-headless", "pillow", "scipy", "scikit-image"]
# ///
"""Make the test set: short edited clips whose every cut, move, word, beat and sound effect is known.

    uv run evals/make_clips.py --out DIR [--only NAME ...] [--jobs 4] [--text-only]

Writes DIR/clips/NAME.mp4, DIR/truth/NAME.json and DIR/questions/NAME.json. On Debian or Ubuntu install libflite1 and fonts-liberation. Windows uses its own voices and fonts.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

import picture
from clip import Clip

TALL, WIDE = (1080, 1920), (1920, 1080)
CLIPS = {}


def clip(size, fps, seconds, intent, **options):
    def register(build):
        CLIPS[build.__name__] = (build, size, fps, seconds, intent, options)
        return build

    return register


@clip(TALL, 30, 14, "Montage cut to a 120 BPM beat. One cut is deliberately 100 ms late, and two pictures flash by in 2 and 3 frames.")
def c01(c):
    c.shot(0, "ridge:1")
    c.camera("zoom_in", 0, 2000, 1.12)
    c.shot(2000, "leaves:1")
    whooshed = c.shot(4000, "astronaut", zoom=1.1)
    c.shot(6000, "city:1")
    c.camera("pan_right", 6000, 2000, 180, "in-out")
    c.shot(8000, "coffee")
    late = c.shot(9600, "stone:1")
    c.shot(10500, "bokeh:1")
    c.shot(10560, "stone:1")
    c.shot(11000, "chelsea")
    c.shot(11100, "stone:1")
    c.shot(12500, "ridge:2")
    flash = c.flash(8500)
    c.play([("intro", 1, 120), ("steady", 2, 120), ("drop", 4, 120)], "A minor", character="driving electronic")
    c.link(c.fx("whoosh", 3940, "peak", level=-7), whooshed, point="peak", about="the cut to the smiling person in an orange suit")
    c.link(c.fx("impact", flash["start"], level=-5), flash, about="the white flash")
    c.ask("brief event", "For a moment a cat's face fills the picture. How many frames does it last, at 30 frames a second?", 3, 0)
    c.ask("brief event", "At what time, in seconds, does the cat's face appear?", 11.0, 0.05, "s")
    c.ask(
        "beat sync",
        "One of the cuts between 7 and 10 seconds does not land on the beat. How many milliseconds after the nearest beat does it land?",
        round(late["start"] - 9500),
        40,
        "ms",
    )
    c.ask(
        "cut count",
        "The picture turns almost white for a moment. Is that a cut to another shot?",
        "No, the same shot carries on",
        wrong=["Yes, a new shot starts there", "It is the end of a dissolve", "The picture never turns white"],
    )


@clip(TALL, 30, 12, "Every shot is the same landscape reframed, so cuts are easy to miss. Fast pans are traps.")
def c02(c):
    c.shot(0, "ridge:5")
    for at, x, y, zoom in [
        (1100, 90, -60, 1.1),
        (2300, -120, 40, 1.05),
        (3100, -60, 90, 1.12),
        (5200, 140, 10, 1.0),
        (6000, 100, 60, 1.08),
        (6900, -140, -50, 1.1),
        (9100, 0, 0, 1.15),
        (10300, 60, -80, 1.02),
    ]:
        c.shot(at, "ridge:5", centre=(x, y), zoom=zoom, look_alike=True)
    c.camera("pan_right", 3700, 200, 260, "in-out", made_by="edit")
    c.camera("pan_left", 7700, 230, 280, "in-out", made_by="edit")
    c.camera("zoom_in", 9400, 700, 1.2, "in-out")
    c.room(-34, "wind-like noise")
    c.ask(
        "brief event",
        "Between 3.5 and 4.2 seconds the view shifts sideways very fast. What is it?",
        "One shot whose view moves quickly",
        wrong=["A hard cut", "A dissolve", "Two hard cuts in a row"],
    )
    c.ask("exact time", "The view also shifts very fast to the left once. At what time, in seconds, does that begin?", 7.7, 0.12, "s")
    c.ask("cut count", "How many cuts are there between 4.8 and 7.4 seconds?", 3, 0)
    c.ask("absence", "What kind of music plays?", "None, there is no music", wrong=["Slow piano", "Electronic with drums", "A string pad"])
    c.ask(
        "order",
        "Which happens first?",
        "A fast sideways move to the right",
        wrong=["A fast sideways move to the left", "A zoom in", "A fade to black"],
    )


@clip(WIDE, 24, 20, "Six different ways of joining shots, each with a whoosh placed early, centred or late.")
def c03(c):
    c.shot(0, "coffee")
    joins = [
        c.shot(2500, "ridge:7", "dissolve", 750),
        c.shot(5000, "city:2", "wipe", 500, direction="right"),
        c.shot(7500, "leaves:3", "push", 417, direction="left"),
        c.shot(10000, "stone:3", "whip", 292, direction="left"),
        c.shot(12500, "rocket", "zoom", 333),
    ]
    cut = c.shot(15000, "bokeh:3")
    c.shot(17000, "chelsea", "dissolve", 1250)
    c.play([("intro", 2, 96), ("steady", 6, 96)], "D minor", level=-14, fade_out=1500, character="calm")
    for join, shift, name in zip(
        joins[1:],
        (-150, 0, 90, -60),
        ("the wipe to the city at night", "the push to the leaves", "the fast sideways blur", "the zoom into the rocket picture"),
    ):
        middle = (join["start"] + join["end"]) / 2
        c.link(c.fx("whoosh", middle + shift, "peak", level=-7), join, "middle", "peak", about=f"the middle of {name}")
    c.ask(
        "order",
        "How does the picture get from the coffee cup to the mountains?",
        "One picture gradually blends into the other",
        wrong=["A straight cut", "The new picture slides in from the side", "A flash of white"],
    )
    c.ask("exact time", "How long does the change from the coffee cup to the mountains take, in seconds?", 0.75, 0.13, "s")
    c.ask("effect", "How many of the shot changes have no whoosh?", 3, 0)
    c.ask("cut count", "How many of the shot changes are straight cuts, with no transition effect?", 1, 0)
    c.ask("exact time", "At what time, in seconds, is the one straight cut?", round(cut["start"] / 1000, 2), 0.06, "s")


@clip(TALL, 60, 16, "Six cards slide in with six different speed curves. Each lands with a pop that is early, exact or late.")
def c04(c):
    c.shot(0, "bokeh:7")
    colours = {"linear": "#e4572e", "in": "#29a3a3", "out": "#f3a712", "in-out": "#a8c686", "overshoot": "#669bbc", "spring": "#c04cfd"}
    names = {"linear": "orange-red", "in": "teal", "out": "yellow", "in-out": "light green", "overshoot": "blue", "spring": "purple"}
    for i, (ease, ms, shift) in enumerate(
        [("in-out", 700, 0), ("linear", 500, -120), ("overshoot", 800, 40), ("in", 450, 0), ("spring", 1000, 0), ("out", 900, 80)]
    ):
        at, y = 1000 + 2400 * i, 330 + 250 * i
        card = c.thing("card", 620, 180, colours[ease], (-340, y), at, what=f"{names[ease]} card")
        move = c.move(card, at, ms, to=(540, y), ease=ease)
        if ease in ("in-out", "linear", "in"):
            c.link(c.fx("pop", move["end"] + shift, level=-6), move, "stop", about=f"the {names[ease]} card reaches its final place")
    c.room(-50)
    ways = {
        "linear": "Constant speed all the way",
        "in": "Starts slowly, fastest at the end",
        "out": "Starts fast, slows to a stop",
        "in-out": "Slow start, fast middle, slow stop",
        "overshoot": "Goes a little past its place once and comes back",
        "spring": "Swings back and forth several times before resting",
    }
    for ease in ("linear", "in", "overshoot", "spring"):
        c.ask("easing", f"How does the {names[ease]} card move into place?", ways[ease], wrong=[w for k, w in ways.items() if k != ease])
    c.ask("exact time", "How long does the teal card take to travel into place, in milliseconds?", 450, 60, "ms")
    c.ask("order", "Which card comes in third?", "Blue", wrong=["Teal", "Purple", "Yellow", "Light green"])
    c.ask("effect", "How many cards arrive without any sound?", 3, 0)


@clip(TALL, 30, 15, "A talking clip with word-by-word captions that lead the voice by 80 ms. Music ducks under the voice.")
def c05(c):
    c.shot(0, "astronaut", zoom=1.05)
    c.camera("shake", 0, 15000, 5, made_by="camera")
    c.play([("steady", 7, 112)], "C major", level=-13, character="upbeat")
    first = c.say("david", 1500, "Most people edit the picture first. That is a mistake.")
    second = c.say("david", first[-1][2] + 1700, "Um, start with the sound, <break time='600ms'/> then cut to it.", stressed=("sound",))
    c.captions(first, 1350, lead=80)
    c.captions(second, 1350, lead=80)
    c.duck(first[0][1] - 120, first[-1][2] + 350, 14)
    c.duck(second[0][1] - 120, second[-1][2] + 350, 14)
    c.shot(first[-1][2] + 500, "coffee")
    c.shot(second[0][1] + 900, "astronaut", zoom=1.3, centre=(0, -60))
    c.ask_words(
        "Write down, word for word, what the voice says after its long pause, hesitation included.", " ".join(w for w, *_ in second)
    )
    c.ask("speech", "According to the speaker, what do most people edit first?", "the picture", must=["picture"])
    c.ask(
        "ducking",
        "What happens to the music while the voice is talking?",
        "It gets much quieter, then comes back",
        wrong=["It stays the same", "It gets louder", "It stops and never returns"],
    )
    c.ask(
        "lead/lag",
        "Do the words on screen appear before, with or after the spoken words?",
        "Slightly before",
        wrong=["Clearly after", "About half a second before", "There are no words on screen"],
    )
    c.ask("delivery", "Which hesitation sound does the speaker make?", "um", wrong=["er", "hmm", "like", "The speaker never hesitates"])
    c.ask("text", "What colour is the newest word in the captions?", "Yellow", wrong=["Red", "Green", "Blue", "The same as the others"])


@clip(WIDE, 30, 18, "A screen demo: a cursor clicks small controls. One press is silent, one click is heard with nothing pressed.", sway=0)
def c06(c):
    c.shot(0, "stone:8")
    c.thing("card", 1240, 760, "#f4f4f6", (960, 540), 0, what="white window")
    for text, x, y, px in [
        ("Project settings", 560, 230, 34),
        ("Export quality: 82%", 540, 330, 24),
        ("Last saved 14:07", 1340, 845, 18),
        ("Version 3.9.1-beta", 480, 845, 16),
        ("Render queue (6)", 520, 420, 24),
    ]:
        c.text(text, (x, y), 0, px=px, colour="#30343f", font="segoeui", outline=None, role="ui", enter="cut")
    c.thing("button", 210, 62, "#3b6cf6", (1360, 560), 0, what="blue button")
    for at in (2600, 12600):
        c.thing("button", 200, 58, "#1f3fa8", (1360, 560), c.snap(at), c.snap(at + 150), truth=False)
    c.text("Export", (1360, 560), 0, px=26, font="segoeui", outline=None, role="ui")
    cursor = c.thing("cursor", 46, 62, "white", (700, 700), 0, what="cursor")
    c.move(cursor, 1500, 800, to=(1370, 585), ease="in-out")
    press = c.event("picture", "change", c.snap(2600), c.snap(2750), what="blue button pressed", style="pop", box=[1255, 529, 210, 62])
    c.link(c.fx("click", press["start"] + 10, level=-8), press, about="the blue button is pressed")
    done = c.text("Exporting 3 files...", (1330, 650), 3000, 7000, px=20, colour="#c0392b", font="segoeui", outline=None, role="ui")
    c.move(cursor, 4200, 700, to=(560, 340), ease="out")
    c.fx("click", 5600, level=-8, offscreen=True)
    c.text(
        "Export complete",
        (1330, 650),
        7000,
        11000,
        px=20,
        colour="#1e8449",
        font="segoeui",
        outline=None,
        role="ui",
        enter="fade",
        enter_ms=300,
    )
    c.link(c.fx("tone", 7050, level=-16, ms=900), done.row, "stop", about="the message about exporting files is replaced")
    c.camera("zoom_in", 9000, 1500, 1.25, "in-out", made_by="edit")
    c.move(cursor, 11500, 600, to=(1370, 585), ease="in-out")
    c.event("picture", "change", c.snap(12600), c.snap(12750), what="blue button pressed", style="pop", box=[1255, 529, 210, 62])
    c.text("Error 407", (1330, 650), 13000, px=20, colour="#c0392b", font="segoeui", outline=None, role="ui")
    c.room(-52)
    c.ask("small text", "What version number is shown?", "3.9.1-beta", must=["3.9.1"])
    c.ask("small text", "What percentage is the export quality set to?", 82, 0, "%")
    c.ask("small text", "At what time of day was the project last saved, as written on screen?", "14:07", must=["14:07"])
    c.ask(
        "effect",
        "A button is pressed twice. What is different about the second press?",
        "It makes no sound",
        wrong=["It makes a louder click", "It makes a bell sound", "It happens in another place"],
    )
    c.ask("text", "What does the last message near the button say?", "Error 407", must=["407"])
    c.ask("effect", "At what time, in seconds, is a click heard while nothing is being pressed?", 5.6, 0.1, "s")
    c.ask(
        "order",
        "Between the two presses, what happens to the background?",
        "It is slowly enlarged",
        wrong=["It fades to black", "It is replaced by another picture", "It slides left"],
    )


@clip(TALL, 30, 14, "Handheld phone footage with an uneven frame rate. A quiet bell rings under the voice.", vary=True)
def c07(c):
    c.shot(0, "leaves:9", zoom=1.15)
    c.camera("shake", 0, 14000, 14, made_by="camera")
    c.camera("pan_right", 3000, 2500, 200, "in-out", made_by="camera")
    words = c.say(
        "zira",
        900,
        "So, uh, we walked for seventeen minutes, <break time='500ms'/> and then we smelled burnt cinnamon beside the old ferry.",
    )
    c.shot(7600, "ridge:9", zoom=1.1)
    c.camera("tilt_up", 9000, 1800, 220, "out", made_by="camera")
    bell = c.fx("tone", 3300, level=-20, offscreen=True)
    last = c.say("zira", 9200, "My brother blamed the goats.")
    c.room(-38, "outdoor noise")
    c.ask(
        "effect",
        "Besides the voice and the background noise, one other sound is heard. What is it most like?",
        "A bell",
        wrong=["A door slam", "A dog bark", "A whoosh", "There is no other sound"],
    )
    c.ask("effect", "At what time, in seconds, does that other sound start?", round(bell["start"] / 1000, 2), 0.15, "s")
    c.ask("speech", "How long did they walk, according to the speaker?", "seventeen minutes", must=["seventeen|17"])
    c.ask("speech", "What did they smell?", "burnt cinnamon", must=["cinnamon"])
    c.ask_words("Write down, word for word, the last sentence that is spoken.", " ".join(w for w, *_ in last))
    c.ask("speech", 'At what time, in seconds, does the speaker start to say "ferry"?', round(words[-1][1] / 1000, 2), 0.15, "s")
    c.ask("order", "Which way does the camera move while the last sentence is spoken?", "Up", wrong=["Down", "Left", "Right"])


@clip(
    WIDE,
    30,
    10,
    "The sound stream starts 380 ms after the picture. Three shapes land with hits placed exactly, early and late.",
    sound_from=380,
)
def c08(c):
    c.shot(0, "city:4")
    for i, (at, x, colour, name, shift) in enumerate(
        [(1000, 420, "#e63946", "red", 0), (3000, 960, "#2a9d8f", "green", -120), (5000, 1500, "#e9c46a", "yellow", 100)]
    ):
        ball = c.thing("ball", 220, 220, colour, (x, -120), at, 7500, what=f"{name} ball")
        fall = c.move(ball, at, 600, to=(x, 860), ease="in")
        c.link(c.fx("impact", fall["end"] + shift, level=-4 - i), fall, "stop", about=f"the {name} ball lands")
    c.shot(7500, "stone:4")
    c.fx("tone", 8200, level=-10, offscreen=True)
    c.ask("lead/lag", "Which ball lands exactly together with its thud?", "Red", wrong=["Green", "Yellow", "All of them", "None of them"])
    c.ask("effect", "How many thuds are heard?", 3, 0)
    c.ask("effect", "After the picture changes to stone, one more sound is heard. At what time, in seconds, does it start?", 8.2, 0.08, "s")


@clip(TALL, 30, 16, "Trailer build: a riser, 400 ms of nothing, then the title slams in on the drop with the hit 120 ms before it lands.")
def c09(c):
    c.shot(0, "ridge:11")
    c.camera("zoom_in", 0, 7500, 1.3, "in")
    drop = 60000 / 128 * 16
    c.shot(drop, "city:6")
    c.camera("shake", drop, 500, 18, made_by="edit")
    c.play([("intro", 2, 128), ("build", 2, 128), ("drop", 5, 128)], "F minor", level=-11, character="epic electronic")
    c.fx("riser", drop - 400, "end", level=-9, ms=2400)
    c.gates.append((drop - 400, drop - 5))
    title = c.layer(
        picture.text_sprite("NO LIMITS", 170, outline="black")[0],
        at=(540, 900),
        start=c.snap(drop + 66),
        what='text "NO LIMITS"',
        truth=False,
    )
    title.scale.rest = np.array(3.0)
    slam = c.move(title, c.snap(drop + 66), 234, scale=1.0, ease="in")
    c.event(
        "text",
        "text",
        c.snap(drop + 66),
        c.length,
        text="NO LIMITS",
        box=c.box(title, 1e6),
        height=122,
        colour="white",
        role="title",
        enter="pop",
        enter_ms=234,
    )
    c.link(c.fx("impact", slam["end"] - 120, level=-3), slam, "stop", about="the big title finishes shrinking into place")
    c.text("COMING SOON", (540, 1120), 12000, px=64, enter="fade", enter_ms=500)
    c.ask("silence", "Shortly before the title there is a moment with no sound at all. How long is it, in milliseconds?", 395, 70, "ms")
    c.ask("music", "At what time, in seconds, does the music hit its loudest section?", round(drop / 1000, 2), 0.1, "s")
    c.ask(
        "effect",
        "What is heard in the two seconds before the silence?",
        "A sound that rises in pitch and loudness",
        wrong=["A sound that falls in pitch", "A bell", "Someone talking", "Only the wind"],
    )
    c.ask("text", "What does the big title say?", "NO LIMITS", must=["no limits"])


@clip(WIDE, 30, 24, "Music changes tempo from 90 to 140 BPM. Cuts follow the beat before the change and ignore it after.")
def c10(c):
    slow, fast = 60000 / 90, 60000 / 140
    change = slow * 16
    c.shot(0, "coffee")
    for i, image in enumerate(["ridge:13", "leaves:5", "stone:6"]):
        c.shot(slow * 4 * (i + 1), image)
    c.shot(change, "city:8")
    for at, image in [(2.45, "bokeh:5"), (7.55, "chelsea"), (12.4, "ridge:14"), (18.5, "rocket")]:
        c.shot(change + fast * at, image)
    c.play([("steady", 4, 90), ("drop", 8, 140)], "G minor", fade_out=1000)
    c.ask("music", "The music changes speed once. At what time, in seconds?", round(change / 1000, 2), 0.15, "s")
    c.ask("music", "What is the tempo at the start, in beats per minute?", 90, 2, "BPM")
    c.ask("music", "What is the tempo at the end, in beats per minute?", 140, 2, "BPM")
    c.ask(
        "beat sync",
        "How do the cuts relate to the beat?",
        "They follow it at first, then stop following it",
        wrong=["They follow it all the way", "They never follow it", "They ignore it at first, then follow it"],
    )


@clip(WIDE, 24, 18, "Two people in conversation. The second voice starts before we see its shot, and the first runs on over a cut.")
def c11(c):
    c.shot(0, "astronaut", centre=(0, -120), zoom=1.1)
    c.room(-42)
    one = c.say("david", 700, "Did you feed the lobster before we left the harbour?")
    two = c.say("hazel", one[-1][2] + 700, "I thought your cousin had the yellow bucket.")
    early = c.shot(two[0][1] + 620, "chelsea", centre=(0, -80))
    c.link(
        next(e for e in c.events if e["kind"] == "speech" and e["data"]["speaker"] == "hazel"),
        early,
        about="the first cut, which reveals the cat",
    )
    three = c.say("david", two[-1][2] + 500, "No. He traded it for eleven postcards.")
    c.shot(three[0][1] - 160, "astronaut", centre=(0, -120), zoom=1.1)
    c.shot(three[-1][2] - 900, "coffee")
    c.fx("impact", 14500, level=-12, offscreen=True)
    c.ask("speech", "What did the missing thing get traded for?", "eleven postcards", must=["eleven|11", "postcard"])
    c.ask_words("Write down, word for word, what the second speaker says.", " ".join(w for w, *_ in two))
    c.ask(
        "lead/lag",
        "When the picture first changes to the cat, what is the voice doing?",
        "The second speaker has already been talking for over half a second",
        wrong=["The second speaker starts exactly then", "The first speaker is still talking", "Nobody is talking"],
    )
    c.ask("speech", "How many different voices are heard?", 2, 0)
    c.ask(
        "order",
        "When the picture changes to the coffee cup, what is the first speaker doing?",
        "Still finishing a sentence",
        wrong=["Silent, having finished", "Starting a new sentence", "Never heard again after it"],
    )
    c.ask(
        "absence", "Which music style plays under the conversation?", "There is no music", wrong=["Soft piano", "Jazz", "A slow string pad"]
    )
    c.ask("effect", "At what time, in seconds, is a thud heard near the end?", 14.5, 0.1, "s")


@clip(WIDE, 60, 14, "Playback speed changes: fast, then a freeze with a click, then slow. A wheel turns so speed can be read.")
def c12(c):
    c.shot(0, "leaves:12", centre=(-220, 0))
    c.shots[0].drift = (45, 0)
    c.event("picture", "camera", 0, c.length, move="pan_right", amount=670, ease="linear", optional=True)
    c.speed((3000, 1), (3500, 3), (5500, 3), (6000, 1), (7999, 1), (8000, 0), (9200, 0), (9201, 0.4), (14000, 0.4))
    wheel = c.thing("wheel", 420, 420, "#d1495b", (0, 0), 0, what="red wheel", in_scene=True)
    wheel.path = lambda s: np.array([740 + 45 * s / 1000 + 420 * np.sin(s / 900), 620])
    wheel.spin = -0.12
    c.event("picture", "move", 0, c.length, what="red wheel", optional=True)
    c.link(c.fx("click", 8000, level=-6), next(e for e in c.events if e["kind"] == "freeze"), about="the picture stops")
    c.room(-46)
    c.ask_times(
        "The playback speed begins to change, stops or starts again four times. List those times, in seconds.",
        [3000, 5500, 8000, 9200],
        0.15,
    )
    c.ask("exact time", "The picture freezes completely once. At what time, in seconds?", 8.0, 0.06, "s")
    c.ask("exact time", "How long does the freeze last, in seconds?", 1.2, 0.08, "s")
    c.ask(
        "motion",
        "How does the wheel move after the freeze?",
        "Slower than at the start",
        wrong=["Faster than at the start", "The same as at the start", "Backwards", "It does not move again"],
    )
    c.ask(
        "motion",
        "Between 3 and 6 seconds, what happens to the speed of everything?",
        "It speeds up, stays fast, then returns to normal",
        wrong=["It slows down, then returns to normal", "It stays the same", "It stops"],
    )


@clip(TALL, 30, 8, "A sound stream that holds only silence. Things move that would normally make a noise.")
def c13(c):
    c.shot(0, "stone:10")
    ball = c.thing("ball", 260, 260, "#ffb703", (540, -140), 1000, 4000, what="yellow ball")
    c.move(ball, 1000, 700, to=(540, 1500), ease="in")
    c.shot(4000, "bokeh:9")
    c.text("LISTEN", (540, 900), 5000, px=150, enter="pop", enter_ms=300)
    c.ask("absence", "What is heard when the ball lands?", "Nothing", wrong=["A thud", "A click", "A bell", "A pop"])
    c.ask("absence", "What is heard when the word appears?", "Nothing", wrong=["A whoosh", "A pop", "A voice saying it", "A drum hit"])
    c.ask("absence", "How many seconds of the clip have any sound at all?", 0, 0, "s")
    c.ask(
        "easing",
        "How does the ball move on its way down?",
        "It gets faster until it stops",
        wrong=["At constant speed", "It slows down before it stops", "It bounces twice"],
    )


@clip(WIDE, 30, 12, "No sound stream. The camera pans and zooms while a badge stays fixed to the screen.", has_sound=False)
def c14(c):
    c.shot(0, "city:10")
    badge = c.thing("card", 300, 110, "#d62828", (1700, 120), 1000, 10000, what="red badge")
    c.text("LIVE", (1700, 120), 1000, 10000, px=54, outline=None, role="label")
    c.camera("pan_right", 2000, 2000, 320, "in-out", made_by="camera")
    c.camera("tilt_down", 5000, 1500, 160, "out", made_by="camera")
    c.camera("zoom_out", 7500, 1500, 1.15, "linear", made_by="camera")
    assert badge.pos.moves == []
    c.ask_times("The view of the city makes three separate moves. List the time at which each begins, in seconds.", [2000, 5000, 7500], 0.3)
    c.ask(
        "motion",
        "What does the red badge do while the background moves?",
        "It stays in the same place on screen",
        wrong=["It moves with the background", "It moves the opposite way", "It spins"],
    )
    c.ask(
        "order",
        "In which order does the view move?",
        "Sideways, down, then wider",
        wrong=["Down, sideways, then wider", "Wider, sideways, then down", "Sideways, up, then closer"],
    )
    c.ask("exact time", "At what time, in seconds, does the badge disappear?", 10.0, 0.05, "s")
    c.ask(
        "absence",
        "What sound plays when the badge appears?",
        "None, the clip has no sound",
        wrong=["A pop", "A bell", "A click", "A whoosh"],
    )


@clip(WIDE, 30, 14, "Sound moves from left to right, music fades in and out, and a bell rings with nothing on screen to match it.")
def c15(c):
    c.shot(0, "ridge:16")
    plane = c.thing("card", 260, 70, "#f1faee", (-150, 300), 3000, 4400, what="white bar")
    move = c.move(plane, 3000, 1400, to=(2070, 300))
    c.play([("steady", 5, 100)], "E major", level=-16, fade_in=2000, fade_out=2500)
    c.link(
        c.fx("whoosh", 3700, "peak", level=-4, ms=1400, pan=-1, to_pan=1), move, "middle", "peak", about="the white bar is halfway across"
    )
    c.fx("tone", 7000, level=-7, pan=1, offscreen=True)
    c.fx("tone", 9000, level=-7, pan=-1, offscreen=True)
    c.ask(
        "effect",
        "The bell rings twice. Where does it come from?",
        "First the right, then the left",
        wrong=["First the left, then the right", "Both times the middle", "Both times the right"],
    )
    c.ask(
        "effect",
        "How does the whoosh move between the speakers?",
        "From left to right",
        wrong=["From right to left", "It stays in the middle", "There is no whoosh"],
    )
    c.ask("music", "How does the music start?", "It fades in from nothing", wrong=["At full volume", "With a drum fill", "After a bell"])
    c.ask(
        "effect", "What on screen makes the bell sound?", "Nothing that can be seen", wrong=["The white bar", "A phone", "A church tower"]
    )


@clip(TALL, 30, 12, "Twelve small effects in quick succession under a steady track.")
def c16(c):
    c.shot(0, "bokeh:11")
    c.play([("steady", 6, 110)], "B minor", level=-14)
    plan = [
        ("click", 1000),
        ("click", 1400),
        ("pop", 2050),
        ("glitch", 2800),
        ("pop", 3700),
        ("click", 4500),
        ("impact", 5300),
        ("glitch", 6600),
        ("pop", 7350),
        ("click", 8000),
        ("whoosh", 8900),
        ("tone", 10100),
    ]
    for i, (shape, at) in enumerate(plan):
        if shape == "glitch":
            c.fx(shape, at, level=-9, offscreen=True)
            continue
        what = f"tile {i + 1}"
        c.thing(
            "card",
            200,
            200,
            ["#ef476f", "#ffd166", "#06d6a0", "#118ab2"][i % 4],
            (190 + 230 * (i % 4), 500 + 260 * (i // 4)),
            at,
            what=what,
        )
        seen = c.event("picture", "appear", c.snap(at), what=what, style="cut", box=[90 + 230 * (i % 4), 400 + 260 * (i // 4), 200, 200])
        c.layers[-1].enter = None
        c.link(c.fx(shape, at, "peak" if shape == "whoosh" else "onset", level=-7), seen, point="peak" if shape == "whoosh" else "onset")
    c.ask("effect", "How many times is the harsh digital stutter sound heard?", 2, 0)
    c.ask(
        "effect",
        "What is heard at about 5.3 seconds, besides the music?",
        "A deep boom",
        wrong=["A click", "A bell", "A digital stutter", "Nothing"],
    )
    c.ask("effect", "What is the last effect heard?", "A bell", wrong=["A boom", "A click", "A pop", "A digital stutter"])
    c.ask(
        "effect",
        "What appears on screen when the digital stutter is heard?",
        "Nothing new",
        wrong=["A red square", "A line of text", "A blue square"],
    )
    c.ask("exact time", "At what time, in seconds, does the second coloured square appear?", 1.4, 0.05, "s")


@clip(WIDE, 24, 12, "A quiet bell rings under a line of dialogue. The light in the scene changes 1150 ms later, as if in answer.")
def c17(c):
    c.shot(0, "coffee", zoom=1.05)
    words = c.say("hazel", 1000, "If we call now, the driver brings nine green umbrellas before the tram turns around at the old mill.")
    bell = c.fx("tone", 3000, level=-24, offscreen=True)
    glow = c.event("picture", "change", c.snap(4150), what="a warm light comes on", style="cut", box=[0, 0, 1920, 1080])
    c.layer(np.full((1080, 1920, 4), [60, 38, 8, 0.25], np.float32), (960, 540), 4150, truth=False)
    c.link(bell, glow, about="the light in the scene changes")
    c.room(-48)
    c.ask(
        "effect",
        "While the voice is speaking, another sound starts. What is it?",
        "A bell",
        wrong=["A car horn", "A door", "A second voice", "There is none"],
    )
    c.ask(
        "order",
        "Which comes first, the other sound or the change of light?",
        "The sound",
        wrong=["The change of light", "They happen together", "Neither happens"],
    )
    c.ask(
        "speech",
        "Which word is being said when the light changes?",
        next((w for w, a, b in reversed(words) if a <= 4150), ""),
        must=[next((w for w, a, b in reversed(words) if a <= 4150), "")],
    )
    c.ask(
        "speech",
        "What does the driver bring? Give the number, the colour and the thing.",
        "nine green umbrellas",
        must=["nine|9", "green", "umbrella"],
    )
    c.ask_words("Write down, word for word, everything the voice says.", " ".join(w for w, *_ in words))


@clip(TALL, 30, 16, "On-screen text in many styles, including a line shown for 3 frames and tiny text on a busy picture.")
def c18(c):
    c.shot(0, "leaves:14")
    c.text("Three things", (540, 400), 500, 5000, px=120, enter="slide", enter_ms=500, came_from=(540, 2000))
    c.text("nobody told you", (540, 560), 1200, 5000, px=80, colour="#ffe066", enter="fade", enter_ms=400)
    c.text("1. Light first", (540, 900), 2000, 5000, px=90, font="georgiab", enter="type", enter_ms=900)
    c.shot(5000, "stone:12")
    c.text("2. Move slowly", (540, 700), 5400, 9000, px=100, enter="pop", enter_ms=300)
    c.text("subscribe for part 4", (540, 1200), 7000, 7100, px=88, colour="#ff4d6d")
    c.text("@field.notes_27", (820, 1850), 0, px=26, font="segoeui", outline=None, role="mark", colour="#e8e8e8")
    c.shot(9000, "city:12")
    c.text("3. Cut late", (540, 800), 9500, 14000, px=110, enter="wipe", enter_ms=600)
    c.text("filmed at 24 mm, f/2.8", (330, 1700), 9500, 14000, px=30, font="segoeui", outline=None, colour="#dddddd", role="label")
    c.play([("steady", 4, 60)], "F major", level=-18)
    c.ask(
        "brief event",
        "A line of text is on screen for only a tenth of a second. What does it say?",
        "subscribe for part 4",
        must=["subscribe", "part 4|part four"],
    )
    c.ask("brief event", "At what time, in seconds, does that very short line appear?", 7.0, 0.05, "s")
    c.ask("small text", "What account name is shown near the bottom of the picture?", "@field.notes_27", must=["field.notes_27"])
    c.ask("small text", "What lens details are written on screen near the end?", "filmed at 24 mm, f/2.8", must=["24", "2.8"])
    c.ask(
        "text",
        'How does the line that begins with "1." come in?',
        "Letter by letter",
        wrong=["It fades in", "It slides up", "It grows from small to full size", "All at once"],
    )
    c.ask(
        "text",
        'How does the line that begins with "3." come in?',
        "It is uncovered from left to right",
        wrong=["It fades in", "Letter by letter", "It slides up", "All at once"],
    )
    c.ask("absence", "What is the fourth numbered tip?", "There are only three", wrong=["Cut early", "Add music", "Film at night"])


@clip(TALL, 60, 12, "A montage that accelerates: shots shrink from 1.7 s to 6 frames, all on a 140 BPM grid.")
def c19(c):
    beat, at = 60000 / 140, 0.0
    images = ["ridge:20", "city:20", "leaves:20", "coffee", "stone:20", "bokeh:20", "astronaut", "ridge:21", "chelsea", "city:21"]
    for i, beats in enumerate([4, 4, 2, 2, 2, 1, 1, 1, 1, 0.5, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 4]):
        c.shot(at, images[i % 10], zoom=1 + 0.03 * (i % 4))
        at += beats * beat
    c.play([("steady", 5, 140), ("drop", 2, 140)], "C# minor", level=-10)
    c.ask(
        "cut count",
        "How does the length of the shots develop up to the last shot?",
        "They get shorter and shorter",
        wrong=["They get longer", "They stay the same", "They alternate long and short"],
    )
    c.ask("exact time", "At what time, in seconds, does the last shot begin?", round(c.shots[-1].start / 1000, 2), 0.04, "s")


@clip(WIDE, 30, 18, "Almost nothing happens: one slow zoom of 4 percent, one long hold, one slow tune.", sway=0)
def c20(c):
    c.shot(0, "ridge:24")
    c.camera("zoom_in", 0, 9000, 1.04)
    c.play([("break", 5, 72)], "Eb major", level=-10, fade_out=2000, character="slow and calm")
    c.ask(
        "motion",
        "Does the picture change in any way during the first nine seconds?",
        "Yes, it is very slowly enlarged",
        wrong=["No, it is a still", "Yes, it slides left", "Yes, it gets darker"],
    )
    c.ask("cut count", "How many cuts are there?", 0, 0)
    c.ask("absence", "What does the voice say?", "There is no voice", wrong=["A place name", "A greeting", "A question"])
    c.ask("music", "Are there drums in the music?", "No", wrong=["Yes, throughout", "Yes, only at the end", "There is no music"])
    c.ask("absence", "Which word is written on screen?", "None", wrong=["Calm", "Morning", "Iceland"])


@clip(TALL, 30, 17, "One voice used four ways: quick, slow, loud and high, quiet and low, with a long pause.")
def c21(c):
    c.shot(0, "astronaut", centre=(0, -150), zoom=1.2)
    c.room(-46)
    lines = [
        ("<prosody rate='fast'>You have fourteen seconds to find the copper key.</prosody>", "fast"),
        ("<prosody rate='x-slow'>So whistle.</prosody>", "slow"),
        ("<prosody pitch='x-high' volume='x-loud'>Then knock twice on the piano!</prosody>", "loud, high"),
        ("<prosody pitch='x-low' volume='soft'>And never mention the goose.</prosody>", "quiet, low"),
    ]
    at, said = 600, []
    for (text, tone), gap in zip(lines, (500, 400, 1400, 0)):
        said.append(c.say("zira", at, text, tone=tone, level=-14 if "quiet" in tone else -8))
        at = said[-1][-1][2] + gap
    c.shot(said[2][0][1], "city:14")
    c.shot(said[3][0][1] - 700, "bokeh:15")
    c.ask(
        "delivery",
        "Which sentence is spoken slowest?",
        "So whistle",
        wrong=["You have fourteen seconds to find the copper key", "Then knock twice on the piano", "And never mention the goose"],
    )
    c.ask(
        "delivery",
        "Which sentence is spoken loudest and highest?",
        "Then knock twice on the piano",
        wrong=["You have fourteen seconds to find the copper key", "So whistle", "And never mention the goose"],
    )
    c.ask("delivery", "How long is the longest pause between two sentences, in seconds?", 1.4, 0.15, "s")
    c.ask("speech", "How many seconds do you have, according to the voice?", 14, 0, "s")
    c.ask_words("Write down, word for word, the sentence that is spoken most quietly.", " ".join(w for w, *_ in said[3]))
    c.ask(
        "order",
        "During the longest pause, what happens in the picture?",
        "It cuts to another shot",
        wrong=["Nothing changes", "Text appears", "It freezes"],
    )


@clip(TALL, 30, 13, "The same shot is shown three times. Only the second has a sound, and nothing on screen explains it.")
def c22(c):
    for i in range(3):
        c.shot(i * 4000, "chelsea", zoom=1.05)
        c.camera("zoom_in", i * 4000 + 500, 3000, 1.1)
        if i < 2:
            c.shot(i * 4000 + 3500, "coffee")
    c.fx("glitch", 5500, level=-8, offscreen=True)
    c.room(-44)
    c.ask(
        "effect",
        "The cat is shown three times. During which one is there a sudden sound?",
        "The second",
        wrong=["The first", "The third", "All three", "None"],
    )
    c.ask("exact time", "At what time, in seconds, does the sudden sound start?", 5.5, 0.06, "s")
    c.ask("cut count", "How many times is the coffee cup shown?", 2, 0)


@clip(WIDE, 60, 13, "Four cards enter 80 ms apart. Later one spins, one grows and one fades, two of them at the same time.")
def c23(c):
    c.shot(0, "stone:16")
    names, cards = ["red", "yellow", "green", "blue"], []
    for i, colour in enumerate(["#ef476f", "#ffd166", "#06d6a0", "#118ab2"]):
        at = 1000 + 80 * i
        cards.append(c.thing("card", 320, 420, colour, (330 + 420 * i, 1320), at, what=f"{names[i]} card"))
        c.move(cards[i], at, 600, to=(330 + 420 * i, 560), ease="out")
    c.link(c.fx("whoosh", 1150, "peak", level=-8), next(e for e in c.events if e["kind"] == "move"), "start", "peak")
    c.move(cards[0], 4000, 1000, turn=90, ease="in-out")
    c.move(cards[2], 4000, 700, scale=1.35, ease="overshoot")
    gone = c.move(cards[1], 7000, 500, scale=0.2, ease="in")
    cards[1].end = 7500
    c.link(c.fx("pop", 7500, level=-6), gone, "stop", about="the yellow card finishes shrinking")
    slide = c.move(cards[3], 9000, 900, to=(1400, 560), scale=0.7, ease="in-out")
    c.fx("click", slide["start"] - 700, level=-8, offscreen=True)
    c.room(-50)
    c.ask("motion", "Four cards come in one after another. How many milliseconds apart do they start?", 80, 25, "ms")
    c.ask(
        "motion", "At about 4 seconds, which card turns?", "The red one", wrong=["The yellow one", "The green one", "The blue one", "None"]
    )
    c.ask(
        "motion",
        "What does the green card do at about 4 seconds?",
        "It grows, going a little too far and coming back",
        wrong=["It turns", "It shrinks", "It fades out", "It leaves the screen"],
    )
    c.ask("order", "Which card disappears?", "The yellow one", wrong=["The red one", "The green one", "The blue one", "None"])
    c.ask("motion", "By how many degrees does the turning card turn?", 90, 8, "degrees")
    c.ask("effect", "A click is heard at about 8.3 seconds. How many cards are moving at that moment?", 0, 0)


@clip(TALL, 30, 30, "A whole reel: hook, problem, build, payoff and call to action, with voice, captions, music, effects and transitions.")
def c24(c):
    bar = 60000 / 124 * 4
    c.shot(0, "astronaut", zoom=1.1)
    c.camera("zoom_in", 0, 1500, 1.15, "out", made_by="edit")
    c.play(
        [("intro", 2, 124), ("steady", 6, 124), ("build", 2, 124), ("drop", 4, 124), ("outro", 2, 124)], "A minor", level=-14, fade_out=1500
    )
    hook = c.say("david", 300, "Your videos are too quiet.")
    c.captions(hook, 1300)
    c.duck(hook[0][1] - 100, hook[-1][2] + 300, 10)
    first = c.shot(bar * 2, "city:18", "whip", 233, direction="left")
    c.link(
        c.fx("whoosh", (first["start"] + first["end"]) / 2 - 40, "peak", level=-6),
        first,
        "middle",
        "peak",
        about="the middle of the first fast sideways blur",
    )
    body = c.say("david", bar * 2 + 700, "Listen to this street. <break time='400ms'/> Now add one bell.")
    c.captions(body, 1300)
    c.duck(body[0][1] - 100, body[-1][2] + 300, 10)
    bell = c.fx("tone", body[-1][2] + 500, level=-6)
    icon = c.thing(
        "ball", 180, 180, "#ffd166", (540, 620), c.snap(bell["start"] + 100), 11500, what="yellow dot", enter="pop", enter_ms=300
    )
    c.shot(bar * 6, "leaves:18", "dissolve", 500)
    c.camera("pan_left", bar * 6 + 600, 2500, 220, "in-out")
    more = c.say("zira", bar * 6 + 900, "It feels twice as real.")
    c.captions(more, 1300, active="#7ae582")
    c.duck(more[0][1] - 100, more[-1][2] + 300, 10)
    c.shot(bar * 8, "stone:18")
    c.fx("riser", bar * 10, "end", level=-10, ms=2000)
    c.shot(bar * 9, "ridge:18")
    c.shot(bar * 9.5, "coffee")
    drop = c.shot(bar * 10, "city:19")
    c.camera("shake", bar * 10, 400, 16, made_by="edit")
    c.link(c.fx("impact", bar * 10, level=-3), drop, about="the cut at the loudest moment of the music")
    for i in range(1, 8):
        c.shot(bar * (10 + i / 2), ["ridge:19", "bokeh:19", "chelsea", "leaves:19", "rocket", "stone:19", "city:21"][i - 1])
    c.shot(bar * 14, "bokeh:18")
    c.text("Follow for more", (540, 850), bar * 14 + 300, px=110, enter="slide", enter_ms=500, came_from=(540, 2000), ease="overshoot")
    c.text("free sound pack in bio", (540, 1010), bar * 14 + 900, px=52, colour="#ffe066", enter="fade", enter_ms=400, role="label")
    c.fx("click", bar * 14 + 2000, level=-8, offscreen=True)
    assert icon.end == 11500
    c.ask_words("Write down, word for word, what the second voice says.", " ".join(w for w, *_ in more))
    c.ask("speech", "According to the first sentence, what is wrong with your videos?", "They are too quiet", must=["quiet"])
    c.ask(
        "order",
        "What appears just after the voice mentions a bell?",
        "A yellow dot",
        wrong=["A picture of a bell", "A red card", 'The words "ding"', "Nothing"],
    )
    c.ask("speech", "How many different voices are heard?", 2, 0)
    c.ask("music", "At what time, in seconds, does the music reach its most energetic part?", round(bar * 10 / 1000, 2), 0.15, "s")
    c.ask("small text", "What does the smaller line at the end offer?", "free sound pack in bio", must=["sound pack"])
    c.ask("beat sync", "In the energetic part, how many beats does each shot last?", 2, 0)
    c.ask(
        "effect",
        "What builds up in the two seconds before the energetic part?",
        "A rising sound",
        wrong=["A bell", "Applause", "A falling whistle", "Silence"],
    )


def standard_questions(c):
    """Questions that any clip can answer, drawn from its truth. Those already asked in other words are left out by skill."""
    of = lambda kind: sorted((e for e in c.events if e["kind"] == kind), key=lambda e: e["start"])
    cuts, music, beats, effects = of("cut"), of("music"), c.beats(), of("effect")
    joins = sorted(cuts + of("transition"), key=lambda e: e["start"])
    pool = [("cut count", "How many shots does the clip have in total? Count a shot again each time it returns.", len(joins) + 1, 0, "")]
    if len(cuts) > 1:
        i = int(c.rng.integers(1, len(joins)))
        pool.append(
            (
                "exact time",
                f"At what time, in seconds, does shot number {i + 1} begin? For a gradual change, give the moment the new picture first shows.",
                round(joins[i - 1]["start"] / 1000, 2),
                0.07,
                "s",
            )
        )
        second, longest = sorted(of("shot"), key=lambda e: e["end"] - e["start"])[-2:]
        if longest["end"] - longest["start"] > second["end"] - second["start"] + 300:
            pool.append(("order", "Which shot lasts longest? Give its number, counting from 1.", longest["data"]["n"], 0, ""))
    if len(music) == 0 or len(music) == 1 and any(not e["data"].get("optional") for e in of("beat")):
        pool.append(
            (
                "music",
                "What is the tempo of the music in beats per minute? Give 0 if there is no music.",
                music[0]["data"]["tempo"] if music else 0,
                2 if music else 0,
                "BPM",
            )
        )
    if music and len(cuts) > 3:
        near = sum(min(abs(cut["start"] - b) for b in beats) <= 40 for cut in cuts)
        pool.append(
            ("beat sync", "How many of the straight cuts land within 40 milliseconds of a beat?", near, 0 if len(cuts) < 12 else 1, "")
        )
    linked = [x for x in c.links if x.get("about") and x["sound"].startswith("effect")]
    for link in linked[:3]:
        part = {"onset": "the start", "peak": "the loudest point", "end": "the end"}[link["point"]]
        pool.append(
            (
                "lead/lag",
                f"Take this moment: {link['about']}. How far from it is {part} of the sound effect that goes with it, in milliseconds? Use a minus sign if the sound comes first.",
                round(link["offset"]),
                45,
                "ms",
            )
        )
    pool.append(
        (
            "effect",
            "How many sound effects are heard, not counting music, voice or steady background noise?",
            len(effects),
            0 if len(effects) < 6 else 1,
            "",
        )
    )
    silences = of("silence")
    longest = max((s["end"] - s["start"] for s in silences), default=0)
    pool.append(
        (
            "silence",
            "How long is the longest stretch with no sound at all, not even background noise, in seconds? Give 0 if there is none.",
            round(longest / 1000, 2),
            0.12 if longest else 0.05,
            "s",
        )
    )
    words = of("word")
    if words:
        word = words[int(c.rng.integers(2, len(words)))]
        same = [w for w in words if w["data"]["text"].lower() == word["data"]["text"].lower()]
        if len(same) == 1:
            pool.append(
                (
                    "speech",
                    f'At what time, in seconds, does the voice start to say "{word["data"]["text"]}"?',
                    round(word["start"] / 1000, 2),
                    0.12,
                    "s",
                )
            )
    else:
        pool.append(("speech", "How many words are spoken?", 0, 0, ""))
    if not of("flash"):
        pool.append(("brief event", "How many times does the picture flash white?", 0, 0, ""))
    if not of("text"):
        pool.append(("text", "How many pieces of text appear on screen?", 0, 0, ""))
    if not of("freeze"):
        pool.append(("absence", "How many times does the picture freeze completely?", 0, 0, ""))
    asked = [q["skill"] for q in c.asked]
    pool.sort(key=lambda q: asked.count(q[0]))
    zeros = [q for q in pool if q[2] == 0 and q[0] != "lead/lag"]
    kept = {int(i) for i in c.rng.permutation(len(zeros))[:2]}  # more would reward always answering zero
    pool = [q for q in pool if q not in zeros or zeros.index(q) in kept]
    for q in pool[: 12 - sum(skill not in ("complete", "transcript") for skill in asked)]:
        c.ask(*q)


def complete_questions(c):
    """Full lists, which show whether anything was missed: at most two a clip."""
    of = lambda *kinds: sorted((e for e in c.events if e["kind"] in kinds), key=lambda e: e["start"])
    joins, effects = of("cut", "transition"), of("effect")
    bars = [e["start"] for e in of("beat") if e["data"]["down"] and not e["data"].get("optional")]
    lines = [e["data"]["text"] for e in of("text") if e["start"] > 0 and e["data"]["role"] != "caption"]
    lists = []
    if len(joins) > 1:
        question = "List the time of every change from one shot to the next, in seconds. For a gradual change give the moment the new picture first shows."
        lists.append((c.ask_times, question, [e["start"] for e in joins], 0.05))
    if len(effects) > 1:
        slow = any(e["data"]["shape"] in ("whoosh", "riser") for e in effects)
        what = "moment at which each sound effect is loudest" if slow else "start of every sound effect"
        question = f"List the {what}, in seconds. Leave out music, voice and steady background noise."
        lists.append((c.ask_times, question, [e["data"]["peak" if slow else "onset"] for e in effects], 0.1 if slow else 0.05))
    if len(lines) > 1:
        question = "Write down, word for word and in the order they come, all lines of text that appear after the first moment, small ones included."
        lists.append((c.ask_words, question, " ".join(lines), "complete"))
    if len(bars) > 4:
        some = bars[1:6]
        question = (
            f"List the time of the first beat of every bar between {some[0] / 1000 - 0.3:.1f} and {some[-1] / 1000 + 0.3:.1f} seconds."
        )
        lists.append((c.ask_times, question, some, 0.05))
    for ask, *rest in lists[: 2 - sum(q["skill"] == "complete" for q in c.asked)]:
        ask(*rest)


def make(name, out, draw):
    cv2.setNumThreads(3)
    build, size, fps, seconds, intent, options = CLIPS[name]
    c = Clip(name, size, fps, seconds, int(name[1:]), intent, **options)
    c.cache = out / "voices"
    build(c)
    c.finish()
    samples = c.mix()
    if draw:
        c.write(out / "clips" / f"{name}.mp4", samples)
    standard_questions(c)
    complete_questions(c)
    questions = [{"id": f"q{i}"} | q for i, q in enumerate(c.asked, 1)]
    (out / "truth" / f"{name}.json").write_text(json.dumps(c.truth(), indent=1), encoding="utf-8")
    (out / "questions" / f"{name}.json").write_text(
        json.dumps({"clip": name, "questions": questions}, indent=1, default=float), encoding="utf-8"
    )
    return f"{name}: {len(c.times)} frames, {len(c.events)} events, {len(c.links)} links, {len(questions)} questions"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", choices=CLIPS, default=list(CLIPS), metavar="NAME")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--text-only", action="store_true", help="write truth and questions again, leave the videos alone")
    args = parser.parse_args()
    for folder in ("clips", "truth", "questions"):
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        for line in pool.map(partial(make, out=args.out, draw=not args.text_only), args.only):
            print(line, flush=True)
