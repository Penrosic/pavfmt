# Is it ready to publish?

`pavfmt check VIDEO` lists faults with their time, the worst first: private things, hangs, stray and black frames, texts at the edge, too short or too faint to read, flashing, holes, jumps and clipping in the sound, a last word that is cut off. Some may be meant. Look at the pictures of those you cannot judge, in one command: `pavfmt look VIDEO 7.80-7.95 --every`.

**"Does it stutter?"** A hang is a moment in which the picture stands still while the same thing moves right before and after it, told with its time and length, the longest first. "Jumps ahead": pictures were lost while recording or exporting, or the program was too slow. "Goes on where it stopped": whatever drew it waited. No line about hangs and "hangs in what moves" under Checked means it runs evenly. Rests that are meant, and film or cartoons with fewer pictures a second than the file, are not told.

**"Anything I should blur before I post it?"** Lines with "Private:" name what a stranger could use: e-mail addresses, phone, card and account numbers, numbers of papers such as a passport, keys, passwords, PINs and codes, dates of birth, street addresses on a screen, addresses of computers, user names in paths and prompts, QR codes that give something away, read in the picture or said aloud, and the place where it was filmed if the file holds it. They are masked: never write them out in your answer either, not even from the brief. "Is it meant to be known?" means that it is not proven, or stands in a title. The command below the list, `pavfmt check VIDEO --save NEW.mp4`, makes a copy in which they are blurred in every frame, also while the page scrolls, and silent where they are said. Run it if the user wants the covered video, then run `check` on the new file and look at it. Not looked for: names, number plates, open tabs and searches in a browser, what stands in tiny print, and faces are only counted. Open the sheets for those, and say that you did.

**What else is in the file.** A second sound track, subtitles, the camera's name, a title or a comment go along when the file is shared. They are told, with one ffmpeg line that leaves them behind. A copy made with `--save` has none of it either.

**"Is it ready for TikTok, Reels or Shorts?"** In upright videos captions in the lowest fifth are told: the name and the description lie over them. For an ad keep more free: the three ask for about the upper 15%, the lower 35% and the right 18% without text. What lies under the buttons at the right edge, look at yourself. Size and length are in the brief: 1080x1920 is what all three want.

**"Is it accessible?"** Measured here: contrast under 3 to 1 in titles, captions and labels that were laid over the picture (the last line says for how many a number could be had), and a large part of the picture flashing more than three times in a second. From the brief: whether what is said also stands there as captions (if not, `pavfmt export VIDEO` writes subtitles), and which titles nobody reads out, so that a blind person misses them: `pavfmt describe VIDEO` is for those. Say what was measured and what to do. Never say that it meets a law or a standard: flashing in red or in a small part, and much else, is not looked for.

"Nothing looks wrong" means those faults are not there. It does not judge what is said or written. "NOT CHECKED" in the second line names what nobody looked at, because it could not be measured: say so to the user before anything else, and never call the video safe or ready then. `pavfmt VIDEO --again` tries once more. If the user asks whether it is ready, run `pavfmt VIDEO` as well, open the sheets and look for:

- a typing error in a text on screen, or a caption that differs from what is said
- captions or a logo over a face
- a first second without picture, sound or point

Answer with yes or no first. Then each fault, the worst first: time, what it is, what to do. Say "may be meant" only where that is likely.
