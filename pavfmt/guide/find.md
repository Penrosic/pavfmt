# Finding a moment, in one video or in hundreds

"Where do they talk about the price?" "Which of my clips has the red car?" "Find every whoosh."

    pavfmt find VIDEO "blue kettles"                 in one video
    pavfmt find FOLDER "price" "cost" "how much"     in all videos of a folder, several wordings at once
    pavfmt find VIDEO_OR_FOLDER --image shot.png     when does this picture come, and in which video
    pavfmt find A.mp4 B.mp4 "price"                  in these
    pavfmt find FOLDER                               no words: a line on what each video is
    pavfmt FOLDER                                    first, if they are new: measures them, or lists them if they are many
    pavfmt FOLDER --all                              measures them all

It searches what is said, shown as text and heard, people by name, music, cuts, camera moves and colours, and what readers wrote down. Best first, each with time, shot, the line around it and the command that shows it.

**Words.** Two or three that carry the meaning, not a sentence. People say it otherwise than the user puts it, so give several wordings, each in quotes, in the language that is spoken. Spelling, word forms, order and misheard names are forgiven, and everyday English words also find their like: “army” finds “soldiers”, “three hundred” finds 300. The word that was found stands in brackets. Also: `"whoosh"`, `"bell"`, `"96 bpm"`, `"90-110 bpm"`, `"the song again"`, `"zoom in"`. A number is looked for in what is said, shown and noted, never in measurements. A whole question works too: what is there of it stands under "Nearest".

**Filters.** `--by Sara` or `--by V2` (who says it), `--from 1:15 --to 2:30`, `--kind said` (or shown, sound, music, person, picture, note, or a sort such as title, whoosh, cut), `--max 50`. `--then "bell" --within 30`: only where that comes within so many seconds after it. Without words a filter lists all: `--by Sara` is everything she says.

**How sure.** Numbered hits have all you asked for. Under "Less sure" and "Nearest" stands what is only like it, with the difference in brackets: (“cattles” for “kettles”), (without “blue”). Look before you use those. `?` behind words: letters or words in them may be wrong. `~0.52`: how sure the name of a sound is. Tell the user video and time.

**A picture.** `--image` takes a frame or a screenshot, also smaller, packed hard, lighter, or cropped to no less than half the width. Likeness 0.90 and more is the same picture. Below stands "perhaps only made alike": look before you say so. Where the same is seen again, as in a loop or a still talk, all places are told. A screenshot of a whole player is found seven times in ten: crop it to the picture first. Photos of a screen are mostly missed.

**Nothing found** means not said, shown, heard or written down. It can still be in the picture: what things look like is known only from notes. `find` then names the pictures of all videos without notes. Open them, several in one step, answer, and save what you saw in one command, also of the videos that were not the one. The next question of this kind then takes one search:

    pavfmt note FOLDER "reel.mp4 trailer for a fantasy film" "reel.mp4 S09-S11 a dragon over a ruined city" "shop.mp4 a baker shows her shop"

A sheet shows a few cells of each shot, so "I did not see one" is the honest answer, not "there is none".

**Many videos.** More than three new ones, or ten minutes of them, are first listed with the time it takes: tell the user, and measure all with `--all` when he agrees, or only those that matter. It takes one to two times their length. Run it in the background. It says how far it is, and may be stopped and started again: finished ones stay. What is done can be searched meanwhile.

**Long videos.** Over 10 minutes, or over 3 when a lot happens, the brief is an overview by parts. Find the moment, then open its part and the picture that shows it in one step, such as `PACK/parts/03.md` and `PACK/parts/03-02.webp`. To cover all of it, give each part to a helper: "Read PACK/parts/03.md, open the pictures it names, save what you see with `pavfmt note PACK "P3 what this part is" "S21 what is seen"`, tell me the rest in 10 lines." Then read the overview again: it holds what they found.

**A question about a talk**: answer in a sentence, then the words that prove it, in quotes with the time. If it is not in the video, say so, and keep what you know from elsewhere apart.

**Chapters**: start where a title card comes, else where the subject changes at a pause. One line each, `0:00 Title`, the first at 0:00, each at least 10 seconds. Round down, so that nobody misses the first word.
