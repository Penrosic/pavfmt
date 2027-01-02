# Subtitles, captions and files for editing programs

    pavfmt captions VIDEO              subtitles as .srt
    pavfmt captions VIDEO --as vtt     for web pages. --save talk.vtt or talk.srt: under that name
    pavfmt captions VIDEO --save NEW.mp4      a new video with them in the picture, the word that is being said in yellow. --as ass: the file alone
        --look words     few large words at a time, for reels and shorts; plain: white, nothing lit; box: on a dark box, the easiest to read
        --track          not drawn, but a track that players switch on and off: done in seconds, and the picture stays as it is. For films and talks to keep. Chrome shows no such track (a page takes --as vtt beside the film), the players of Windows only one in an .mkv (--save NEW.mkv), most social platforms only what is drawn
        --place middle   or top, where something stands at the bottom already
    pavfmt captions VIDEO --as txt     the transcript: paragraphs with a time and who speaks. Read it for "sum it up" of a long talk: an hour is about 13,000 tokens
    --part 0:45-1:20                   only these seconds, with times from 0 on, for a video of that part alone
    --names                            "Nora: " where somebody else begins, for people who cannot hear. First `pavfmt words VIDEO "V1 is Nora"`
    --fix "Joan Doe=Joanne Dow"        what was heard = what it should be. Kept: every later file and the brief have it too
    pavfmt export VIDEO --out FOLDER   the cuts for an editing program, with subtitles and one word at a time
        --markers beats texts          markers only for these: beats, texts, sentences, sounds, joins, speed

Never type them from the brief. They have at most two lines of 42 characters, 24 in an upright video, and end with a thought. "Um" and "uh" are left out. Two who talk at once have a line each, with a dash.

**Names, terms, another spelling, or the user has the script**: first `pavfmt words VIDEO "Kettleby" "harbor -> harbour"` or `pavfmt words VIDEO script.txt`, then make the captions. That puts them right in every file and in the transcript at once, at their times (`pavfmt help words`).

Read the .srt once before you burn or hand over anything, and mend names and misheard words with `--fix` or `pavfmt words`, first those the command names: what stands on screen or on a name plate is right, what was heard is a guess. Words it calls hardly heard are in the file too: listen there, or tell the user. Keep the times, copy nothing, and give the user the whole path. If only a part was measured, the first line says so: say it too. Burning takes about as long as the video plays.

- **Another language**: translate the text of each entry, keep number and times, save as `NAME.de.srt` beside it. One entry stays one entry. In the picture: `pavfmt captions VIDEO --from NAME.de.srt --save NEW.mp4`.
- **Another colour, size or font**: `--as ass` writes the file that is drawn. Change its `Style:` line: font, size, then the colour as &H00BBGGRR. Then `--from` that file with `--save NEW.mp4`.
- **The user has a file with captions**, or has changed yours: `--from` takes it as it is.
- **With the sounds, for people who cannot hear**: `pavfmt help describe`.
- **For a talk you have tidied**: take the captions that `pavfmt tidy` wrote, with the times of the new video: `pavfmt captions NEW.mp4 --from PACK/tidy/NAME.srt --save NEWER.mp4` puts them in the picture, and nothing is measured again.

`export` writes, in `PACK/export` without `--out`: `NAME.xml` for Premiere Pro and DaVinci Resolve, `NAME.fcpxml` for Final Cut Pro, the video cut at every measured cut, with markers for beats, texts, sentences, sounds, joins and changes of speed, or only for those you name. Only where words were heard it writes `NAME.srt` and `NAME.words.srt` as well. What was noted about a shot (`pavfmt help note`) is the name of its clip: note first when the user will look for shots by what is in them. Tell the user to import the file there, that it points to the video where it is now, and that you did not open it in the program.
