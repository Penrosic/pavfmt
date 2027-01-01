# Rebuilding a video from its pack

Work from numbers, then check with your eyes. A copy that looks right usually moves wrong.

**A copy that plays, as a web page or a video?** `pavfmt help build` first: `pavfmt build` writes one with every number in it already. What follows is for what it leaves open, or for another tool.

**Only the easing, the CSS or a spec is wanted?** The brief, its sheets and one `pavfmt at PACK 0-21` over the whole stretch hold every number, with each curve as CSS. Write them down and stop: for each thing what it is, box, from where to where, start, length, curve, colour. A text with no word on how it comes or leaves is there and gone at once. What they leave open, such as the font, is one more `pavfmt look`, not ten, and what stays open is named in the answer. Steps 2 and 3 are for those who build.

## 1. Read little

The brief, its sheets, and `pavfmt at PACK A-B` for each stretch you copy: every box, frame number, colour and curve. Stills and the sound picture repeat them. Open one only for a question that is still open.

Then write the plan before any code. One line per shot: start, length, how it joins the last one, what is in frame. One per thing: box, from where to where, when, how long, which curve. One per text: words, box, colour, how it enters and leaves. One per sound: what, when, how loud, and the picture it belongs to.

**Keep the gaps, not only the times.** "The hit comes 40 ms before the card stops" survives a change of length. "The hit is at 6.71" does not.

**Sort what you copy.** The pace, the rhythm, the kind of caption and the way sounds sit on moves are style. The people, the words, the logo, the song and the footage are content: replace them unless the user owns them.

## 2. Let a script measure and draw

Put a copy of `scripts/redraw.py` from the folder of the skill watch-video beside your script. You do not have to read it. Run with `uv run --no-project --with av --with numpy --with opencv-python-headless --with pillow rebuild.py`.

    from redraw import *
    shown = frames(PACK, [0, 3.2, 3.23, 7.4])        {time: RGB array}, all in one call. You open nothing, so it costs no tokens
    font(shown[7.4], box, "words", (249, 222, 103))  the installed fonts that fit best: error, file, size, x, y for ImageDraw.text
    follow(shown, box, rest=7.4)                     where that thing is in the other frames: time, x, y, difference. Over 0.2: not there
    ease("in", t, power=3)                           how far a move is at t from 0 to 1. Also linear, out, in-out, and overshoot, spring with over=10
    samples, rate = sound(PACK, 3, 8)                the sound as an array
    movie("copy.mp4", (1080, 1920), 30, 5, draw, samples)    draw(t) gives a Pillow picture
    apart(draw, shown)                               how far your frames are from these, and the worst place side by side

- **Background**: the frame from before the graphics come or after they go. A thing with fine edges, such as a pointer or a logo you may use, is cut out of a frame.
- **Fonts**: one `font` call for each style of text, ten seconds each. Under 15 px letters are too small to tell: take the font of their neighbours. Several fonts share the same letters, so an equal error is no doubt.
- **Moves**: take time and curve from the brief. `at` writes the curve as CSS, and `curve` in `timeline.json` names its power: 2 quad, 3 cubic, 4 quart. Cubic is the usual one. Then run `follow` over each move once. What slides in from outside keeps its full size and starts just outside, so its real start is a little before it is first seen.
- **Measure what a line leaves open**: how a text comes in when the brief names no way, how long a fade takes, where a slide starts, letters a second, colours of a panel, corners. For sounds: pitch, how fast it dies away, how loud the background is.
- **Footage that seems still** may sway by a few pixels. If `apart` is bad everywhere and not in one place, that is why.
- **If the brief lets a thing go and a later cell still shows it**, the picture is right.

## 3. Check

Run `apart` on a frame before, in and after every move, and look at its one picture. Repair the worst place, then again. When it is even, render and run `pavfmt compare ORIGINAL RENDER`. It names each fault once, at its cause, with the time or number to change to. Stop when it says `same`, or when the number of things that fit no longer rises. It does not judge fonts, fine detail or what a sound is like: look at those yourself.

Say in your answer what you could not match and why.
