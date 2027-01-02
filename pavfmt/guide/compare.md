# compare: what differs between two videos

"What changed in v2?" "My copy should be the same as the original: what do I have to fix?" "How do these two edits differ?"

    pavfmt compare ORIGINAL COPY              the older or right one first
    pavfmt compare ORIGINAL COPY --show 1     fault 1 as one picture: the original above, the copy below. Also 1,3 or all

**One command is enough.** It compares shots, cuts, moves, texts, words, sounds, music, loudness, left and right, size and speed, and looks at the frames and the sound of both where the numbers disagree. Read no brief afterwards: it adds nothing. The list does not know what a shot or place looks like. If the user should hear that, open `--show`.

**The list.** Its first line names the copy and the original: if you gave them the wrong way round, every line is the wrong way round too, so call it again. Each line is one fault at its cause, the worst first, with what to change. A shot that is gone moves everything after it: that is one line. Times of what is wrong are those of the copy. Times of where it belongs are those of the original.

- `same`: nothing differs by more than the measuring error. Say so and stop.
- `3 to fix, 64 of 67 things fit`: repair from the top, render, compare again, until it says `same`.
- `10 dB too quiet from 26.13 to the end`: about half as loud to the ear. 3 dB is just heard, 6 dB clearly.
- `but not evenly`: turning it up or down does not repair it. Something in the sound is missing there, or too much. Look with `--show`.
- `Too poorly measured to be sure`: look with `--show` before you tell it.
- `All of the sound is another one`: words, music and effects were not compared one by one. That is the whole list for the sound.
- `Not compared`: fonts, fine detail, single frames that are lost or shown twice, how loud each single effect is. Say it if the user cares for it. "Does the copy stutter?": `pavfmt check COPY` tells where the picture hangs.
- `Not a copy`: two different edits. Then a table sets them side by side.

**Telling the user.** Two versions of one video have no faults: say what the second one changed: "It leaves out the mountain shot at 0:20, and the last three seconds are 10 dB quieter." Times and things, no shot numbers, no count of what fits.
