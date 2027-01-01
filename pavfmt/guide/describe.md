# For people who cannot see or cannot hear

**Audio description.** What matters in the picture, spoken in the gaps between the words.
1. The gaps: the brief gives the end of each sentence and the pause after it. No speech: everything is free.
2. Look at every shot in full size, the start and the middle of it, all in one command: `pavfmt look VIDEO 0.5 2.6 3.8`. A sheet is too small to see who rides on what, or what a hand holds. Name what you see, not what it could be: "a round golden disc on a chest" before "a light".
3. Write present tense and plain words: who, where, what they do, what changes, text on screen word for word. No camera words, no "we see", no guess at what somebody feels. Name a person only after the video did.
4. It must fit: about 2.5 words a second. Drop the least important.

        0:00-0:04  A purple bird the size of a house glides past a burning volcano. A rider with white hair holds on to its neck.

**Captions with the sounds.** Run `pavfmt export VIDEO`, take `PACK/export/NAME.srt`, and add entries for what is heard and matters: `[bell rings]`, `[blender runs]`, `[tense music]`, `[silence]`. Times are under `sound` in the brief. The names there are guesses of a model: name the sound after what the sheet shows at that time, and leave out what nothing shows and nobody would miss. An entry begins with its sound, not before, and stays for a second at least. If somebody speaks then, put both in one entry. Who speaks, when the face is not seen: `MAN:`. Text on screen does not belong in captions.
