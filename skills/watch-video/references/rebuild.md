# Rebuilding a video from its pack

Work from numbers, then check with your eyes. A copy that looks right usually moves wrong.

1. **Take it all in.** Open every file in `sheets/` and the still of every shot. Run `pavfmt at PACK A-B` for each stretch you copy: it gives every box, frame number, colour and curve that the brief leaves out. See every frame of it with `pavfmt look PACK A-B --every`.
2. **Write the plan before any code.** One line per shot: start, length, how it joins the last one, what is in frame, what moves, from where to where, how long, with which easing. One line per text: words, box, letter height, colour, how it enters and leaves. One line per sound: what, when, and the picture it belongs to.
3. **Keep the gaps, not only the times.** "The hit comes 40 ms before the card stops" survives a change of length. "The hit is at 6.71" does not. The brief gives every gap.
4. **Take curves as measured.** An easing in the brief was fitted to the frames. Do not replace it with a favourite one. If a move has no easing, look at every frame of it: `pavfmt look PACK 6.4-7.1 --every`.
5. **Look at fine things in the original.** Fonts, edges, shadows, grain: `pavfmt look PACK 6.75 --box x,y,w,h`.
6. **Sort what you copy.** The pace, the rhythm, the kind of caption and the way sounds sit on moves are style. The people, the words, the logo, the song and the footage are content: replace them unless the user owns them.
7. **Check with the same tool.** Render, then run `pavfmt compare ORIGINAL RENDER`. It names each fault once, at its cause, with the time or number to change to. Work from the top, render and compare again. Stop when it says `same`, or when the number of things that fit no longer rises. It does not judge fonts, fine detail or what a sound is like: look at those yourself.

Say in your answer what you could not match and why.
