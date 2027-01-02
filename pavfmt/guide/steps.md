# A guide, a bug report or the slides, from a recording of a screen or a talk

    pavfmt steps VIDEO --save guide     every slide, or state of the screen, once: a full-size PNG of each, and guide/steps.md

    pavfmt steps VIDEO --save slides.pdf     all of them in one PDF, a page each

It prints `steps.md` and, last, one sheet with all the pictures small. For each picture: when it was up, the words on it, what was said meanwhile, and what was done, typed or clicked, with what came of it. A slide that fills line by line is there once, full. One that comes back is there once, with both times. A message that lay over a page for a moment is there on its own.

`2.10 click at 1290,104 on “New invoice”, “Customer” appears 0.1 s later`: measured from the picture and the sound of the click. “Nothing changes”: for 1.5 s after it the screen stood still. `?`: the picture only suggests a click. One that is neither heard nor answered by the screen is not told, and one without a sound is told when the screen answers.

Open the sheet before you write. A heading is only the largest words that came with a picture: say yourself what it shows. Open a PNG alone where its words are too small: what is quoted was read by a machine and can hold misread letters, and icons have no words.

**A guide.** One numbered step for each thing the reader has to do, in the order it was done, and under it the picture on which that thing can be seen *before* it is clicked: `03_9.40_click.png` is picture 3 as it was then, with a ring around the place. Say what to click and what then appears. Waiting, detours and what came by itself are no steps. Take reasons and warnings from what was said. Put the pictures in by their path: `![The Save button, bottom right](03_9.40_click.png)`.

**A bug.** Say what was done, what should have come and what came instead, each with its time. "Looks like a message of a fault" names the texts that read like one, also those that were up for half a second. Then look at clicks after which nothing changes, at numbers that do not fit each other, and at texts that are up only for a moment: `pavfmt VIDEO` tells every text with its times. `pavfmt look VIDEO 13.1 --save guide` adds the moment of the fault.

**The slides.** Hand over the PNGs in their order, with the title of each, or write their text out from the picture. Somebody in front of the slide, or a part never shown: say so.

What it cannot do: keys that were pressed, clicks in a video without sound that changed nothing, and what was on a page that only ran past while scrolling.

**Look through the sheet before you hand anything over.** A state may come twice: leave out the second. "Not in these pictures" names the stretches in which nothing stood still: look there. Where the words speak of something no picture shows, get it with `pavfmt look VIDEO TIME --save FOLDER/more`.
