# Is it ready to publish?

`pavfmt check VIDEO` lists faults with their time: hangs, stray and black frames, texts at the edge or too short to read, holes, jumps and clipping in the sound, a last word that is cut off. Some may be meant. Look at the pictures of those you cannot judge, in one command: `pavfmt look VIDEO 7.80-7.95 --every`.

**"Does it stutter?"** A hang is a moment in which the picture stands still while the same thing moves right before and after it, told with its time and length, the longest first. "Jumps ahead": pictures were lost while recording or exporting, or the program was too slow. "Goes on where it stopped": whatever drew it waited. No line about hangs and "hangs in what moves" under Checked means it runs evenly. Rests that are meant, and film or cartoons with fewer pictures a second than the file, are not told.

"Nothing looks wrong" means those faults are not there. It does not judge what is said or written. If the user asks whether it is ready, run `pavfmt VIDEO` as well, open the sheets and look for:

- a typing error in a text on screen, or a caption that differs from what is said
- captions or a logo over a face, or under the buttons of the app in the lowest fifth of an upright video
- a first second without picture, sound or point
- loudness: players turn down what is louder than about -14 LUFS, and leave what is quieter quiet

Answer with yes or no first. Then each fault, the worst first: time, what it is, what to do. Say "may be meant" only where that is likely.
