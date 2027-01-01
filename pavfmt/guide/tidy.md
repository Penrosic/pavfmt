# Tidying a talk, or making a video shorter

pavfmt finds the places. It cuts nothing: say so, and hand over a list and a command.

In the brief: fillers ("uh", "um", "like") and words said twice stand in `said` with their time, pauses as "pause 0.81 s" after the sentence, silence under Across shots. `pavfmt at VIDEO 9-13` has the end of every word, which a cut needs.

- Cut between words: 0.05 s after the end of the last one, 0.05 s before the next. Never inside a word.
- Leave a pause of 0.2 to 0.3 s, longer before something important.
- Keep a "yeah" or "you know" that answers or means something.
- A cut in a shot is seen as a jump. Say where, and hide it with another picture or a small zoom.
- **Shorter**: keep the hook, one proof and the ending. Cut whole shots at their cuts, and whole sentences. If there is music, cut on a first beat of a bar: the brief lists them under Patterns. Add up what is left before you promise a length.

Give a table: from, to, what it is, and the seconds saved in all. Then the command, if the user has ffmpeg, with the parts that stay:

    ffmpeg -i VIDEO -vf "select='between(t,0,9.10)+between(t,9.45,11.70)',setpts=N/FRAME_RATE/TB" -af "aselect='between(t,0,9.10)+between(t,9.45,11.70)',asetpts=N/SR/TB" OUT.mp4

Run it only if the user asked for the cut and you may. Then check it: `pavfmt compare VIDEO OUT.mp4`.
