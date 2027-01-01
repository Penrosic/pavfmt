# A guide, a bug report or the slides, from a recording of a screen or a talk

    pavfmt steps VIDEO --save guide     every slide, or state of the screen, once: a full-size PNG of each, and guide/steps.md

It prints `steps.md`. For each picture: when it was up, the words on it, what was said meanwhile, and what was done, typed or clicked, with what came of it. A slide that fills line by line is there once, full. One that comes back is there once, with both times.

`2.10 click at 1290,104 on “New invoice”, “Customer” appears 0.1 s later`: measured from the picture and the sound of the click. “Nothing changes”: for 1.5 s after it the screen stood still. `?`: the picture only suggests a click. One that is neither heard nor answered by the screen is not told.

Open all the PNGs in one step before you write: the words were read by a machine and can hold misread letters, and icons have no words.

**A guide.** One numbered step for each thing the reader has to do, in the order it was done, and under it the picture on which that thing can be seen *before* it is clicked. Say what to click and what then appears. Waiting, detours and what came by itself are no steps. Take reasons and warnings from what was said. Put the pictures in by their path: `![The Save button, bottom right](03_9.40.png)`.

**A bug.** Say what was done, what should have come and what came instead, each with its time. Look first at clicks after which nothing changes, at numbers that do not fit each other, and at texts that are up only for a moment: `pavfmt VIDEO` tells every text with its times. `pavfmt look VIDEO 13.1 --save guide` adds the moment of the fault.

**The slides.** Hand over the PNGs in their order, with the title of each, or write their text out from the picture. Somebody in front of the slide, or a part never shown: say so.

What it cannot do: keys that were pressed, clicks in a video without sound that changed nothing, and what was on a page that only ran past while scrolling.

**Look through all pictures before you hand them over.** About one state in four comes twice, for instance before and after a scroll: leave out the second. About one in ten is missing: when the words speak of something no picture shows, get it with `pavfmt look VIDEO TIME --save FOLDER`.
