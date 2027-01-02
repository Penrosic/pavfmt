# Trimming: the beginning off, a piece out

    pavfmt trim VIDEO 0:10-0:45 --save NEW.mp4                 only this stretch
    pavfmt trim VIDEO 0-0:30 1:20-end --save NEW.mp4           several, in the order of the video
    pavfmt trim VIDEO --without 1:00-1:30 --save NEW.mp4       all but this
    --save NEW.m4a, .mp3 or .wav                               the sound alone

Every frame between the times stays, with its sound, and nothing else is changed: no pause, no "um". Of several sound tracks the new video has the one that was measured, else the first: it says so. Nothing has to be measured for it. Writing takes about as long as the video plays. The original is never touched.

When the user names a moment and not a time ("where the dog comes in", "after she says hello"): `pavfmt VIDEO` first, and take the time from the brief or from `pavfmt find VIDEO "hello"`. Cut in a pause: after the end of one word and before the start of the next. If an edge falls within a word, the command names the word and its times: move the edge, and save again under the same name.

Pauses and slips out: `pavfmt help tidy`. The best bits of a talk, by meaning: there too, `--keep`.
