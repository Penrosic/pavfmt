# Subtitles, captions and files for editing programs

`pavfmt export VIDEO` writes them in one step. Do not type them from the brief.

| File in `PACK/export` | For |
|---|---|
| `NAME.srt` | subtitles, a sentence or less at a time |
| `NAME.words.srt` | one word at a time, for captions that pop |
| `NAME.xml` | Premiere Pro, DaVinci Resolve: the video cut at every measured cut, with markers for beats, texts, sentences and effects |
| `NAME.fcpxml` | the same for Final Cut Pro |

**Names, terms, another spelling, or the user has the script**: first `pavfmt words VIDEO "Kettleby" "harbor -> harbour"` or `pavfmt words VIDEO script.txt`, then export. That puts them right in every file and in the transcript at once, at their times (`pavfmt help words`).

Then read the .srt once for misheard words: what stands on screen or on a name plate is right, what was heard is a guess. Keep the times. Mend the file where it is, copy nothing, and give the user its whole path.

- **Another language**: translate the text of each entry, keep number and times, save as `NAME.de.srt` beside it. One entry stays one entry.
- **With the sounds, for people who cannot hear**: `pavfmt help describe`.
- **Editing programs**: tell the user to import the file there, that it points to the video where it is now, and that you did not open it in the program.
