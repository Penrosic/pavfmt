# Closer: at, look, listen

    pavfmt look PACK 6.75 1:14 "some words"       those frames: one or two full size, more on one sheet
    pavfmt look PACK 6.4-7.1                      12 frames of a stretch. --fps 4: four a second. --every: all
    pavfmt look PACK 6.75 --box 640,1000,165,80   only this part, enlarged: x,y,width,height in pixels of the video
    pavfmt look PACK 6.70,6.77 --diff             what is not the same in two frames
    pavfmt listen PACK 6-9                        the sound as a picture with its words, sudden rises, and a .wav
    pavfmt at PACK 6.75 1:14-1:16 "some words"    what was measured then, with boxes, sizes and colours

A moment is a time (6.75, 1:14), a stretch (6.4-7.1), a shot (S03, S02-S05) or words as they are said or shown. `at` also takes V2 and "person 1". Ask for all you need in one command, then open all pictures it names in one step.

**Which one?**

- What happens in these seconds, in which order: `look A-B --fps 3`.
- When exactly, how many, how fast: first find it roughly, then `look A-B --every` over half a second around it. With `--box` around the thing it costs a third.
- What it says, in small print: `at` gives the box of a text, `look --box` shows it. A text that `at` does not know can still be there: look at the frame.
- What makes this sound, when does it set in: `listen`. What is heard at the same moment as something is seen: `look` at that moment too.
- `at` only repeats what was measured, finer than the brief. Where the brief is silent, `at` is too: look.

A frame costs about 1,200 tokens at 1280x720 and up to 4,700 at most, a sheet up to 4,700, a crop 100 to 700.
