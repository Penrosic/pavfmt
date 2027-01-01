# Subtitles, captions and files for editing programs

`pavfmt export VIDEO` writes them in one step. Do not type them from the brief.

| File in `PACK/export` | For |
|---|---|
| `NAME.srt` | subtitles, a sentence or less at a time |
| `NAME.words.srt` | one word at a time, for captions that pop |
| `NAME.xml` | Premiere Pro, DaVinci Resolve: the video cut at every measured cut, with markers for beats, texts, sentences and effects |
| `NAME.fcpxml` | the same for Final Cut Pro |

Read the .srt once and mend names and misheard words: what stands on screen or on a name plate is right, what was heard is a guess. Keep the times. Words that stand in the last caption on screen but were not heard are missing at the end: add them. Mend the file where it is, copy nothing, and give the user its whole path.

- **Another language**: translate the text of each entry, keep number and times, save as `NAME.de.srt` beside it. One entry stays one entry.
- **With the sounds, for people who cannot hear**: `pavfmt help describe`.
- **Editing programs**: tell the user to import the file there, that it points to the video where it is now, and that you did not open it in the program.
