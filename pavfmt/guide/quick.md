# A first answer for a long video

`pavfmt quick VIDEO`, or `pavfmt VIDEO --quick` without this page, is for "what is this about?", "what do they say?", "sum it up" with a video of more than a few minutes. Under a minute it saves little: measure it all.

It prints a brief in the usual form and draws the sheets: cuts and joins, every word with its time, loudness, silence, roughly where music plays, and the texts in some frames. Open the sheets it names, all in one step, and answer.

**Its first lines name what was not measured yet**: camera and movement, faces, who speaks, beats, sound effects, and when each text comes and goes. Never conclude from a quick look that a video has none of these. If the question needs one:

- for a stretch of a long video, such as the two minutes you found: `pavfmt VIDEO --part 12:00-14:00`
- for everything: `pavfmt VIDEO`. It goes on from the quick look and replaces its brief.

`pavfmt FOLDER --quick` does it for every video in a folder. `at`, `look` and `listen` work on a quick look too. Commands that need more, such as `export`, `check` and `report`, measure the rest first by themselves.

A full run of more than two minutes of video writes this brief on its way and says so: read `PACK/brief.md` while you wait, and answer what it can.

Tell the user that it was a quick look only where that leaves something open they asked for.
