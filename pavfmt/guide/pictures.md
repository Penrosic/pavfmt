# Pictures out of a video: for a guide, a ticket, slides

    pavfmt look VIDEO 8.2 0:12 "Print label" --save guide     one PNG for each, at the video's own size
    pavfmt look VIDEO 6-9 --fps 2 --save guide                two a second of a stretch
    pavfmt look VIDEO 8.2 --box 640,100,400,300 --save crop   only that part. `pavfmt at VIDEO 8.2` gives the boxes

It prints the path, time and shot of each. They are numbered in the order you ask in, so ask for all of them in one command, in the order they will be used. A folder that is there already keeps its other files.

1. **Choose the moments** from the brief and the sheets. Take each thing when it stands still and is complete: after the move, the typing or the loading has ended and before the next begins. For "click Export" that is the moment before the click, with the button in view. A time in the middle of a move gives a smeared picture.
2. **Open each picture before you hand it over**, unless you have seen that moment already. Is the thing on it, sharp and whole? Else ask for a moment 0.2 s later or earlier.
3. **Put it in** by its path from the document, with words for those who cannot see it: `![The Export button, top right](guide/01_8.20.png)`. Say what to do beside it, in the order it was done. What is neither said nor shown is not a step.

If a picture shows a password, an address, or the face or name of somebody who has no part in it, tell the user, and crop it with `--box`.
