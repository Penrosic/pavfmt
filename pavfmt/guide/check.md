# Is it ready to publish?

`pavfmt check VIDEO` lists faults with their time: stray, black and doubled frames, texts at the edge or too short to read, holes, jumps and clipping in the sound, a last word that is cut off. Some may be meant. Look at the pictures of those you cannot judge, in one command: `pavfmt look VIDEO 7.80-7.95 --every`.

"Nothing looks wrong" means those faults are not there. It does not judge what is said or written. If the user asks whether it is ready, run `pavfmt VIDEO` as well, open the sheets and look for:

- a typing error in a text on screen, or a caption that differs from what is said
- captions or a logo over a face, or under the buttons of the app in the lowest fifth of an upright video
- a first second without picture, sound or point
- loudness: players turn down what is louder than about -14 LUFS, and leave what is quieter quiet

Answer with yes or no first. Then each fault, the worst first: time, what it is, what to do. Say "may be meant" only where that is likely.
