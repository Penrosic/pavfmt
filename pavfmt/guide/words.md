# The user's own words: names spelled right, a script checked against the video

For "our product is spelled X, fix the transcript", "did I say everything in my script?", "here are the subtitles of the meeting, who says what?". Do not mend files by hand or compare by eye: this does it, and keeps the measured times.

    pavfmt words VIDEO script.txt                            a script (.txt, .docx), or subtitles (.srt, .vtt): told apart by what is in them
    pavfmt words VIDEO "Kettleby" "lumen fox -> Lumenvox"    names as they are spelled; with an arrow, what was heard for it
    pavfmt words VIDEO "V1 is Nora"                          who a voice is

It takes some seconds. The brief, `at`, `export` and the subtitles have the right words from then on, at the times that were measured, and the pack keeps what you gave it. For a video that is not measured yet: `pavfmt VIDEO --words script.txt`.

**Names.** Give them all at once, in the spelling the user wrote. It finds them by their sound where the hearing was unsure, and prints every change with its time.

- "?" behind a change: it only sounds alike. Read the sentence, and say so if you are not sure.
- "Alike, but heard clearly, so left", or "Not heard": look in the brief for how it was misheard, then give that with an arrow. An arrow changes it everywhere. The same arrow the other way round takes it back.

**A script.** The print answers "did I say everything?":

- "In it but not said": left out, and when it would have come.
- "Something else said": what was said in place of what.
- "?" behind one: the recogniser may have missed or misheard it. Do not call it left out: give the user the time to listen at.
- "Said but not in it": added while speaking, or said twice.
- "Small words": "the", "and". Not worth telling one by one.
- "Numbers heard in digits": "60" for "sesenta" is the same. Name only those that differ.

Names over or before the lines, scene lines, and remarks in brackets count as not said, as in a film script.

A script that does not fit the video changes nothing, and says so.

**Who says what.** A meeting's .vtt with names tells who V1 and V2 are. After it, `pavfmt VIDEO` prints every sentence with its speaker, in the spelling of the file and at the measured times. Those are right, the times of the .vtt are rough.

**Subtitles or the transcript as a file**: `pavfmt captions VIDEO` afterwards, with `--as txt` for the transcript.

Tell the user what was changed, with the times as 0:42. They have the last word on what was meant.
