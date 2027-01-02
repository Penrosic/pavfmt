# note: write down what you saw

pavfmt measures. What the picture shows, only a reader with eyes knows. Written down, it stands in the brief for everyone after you: you next week, a model that only reads text, a user who wants a breakdown to keep. And `pavfmt find` finds it.

    pavfmt note PACK "A barista shows how one click of the grinder changes the taste" "S01 woman in a green apron at a counter, close" "S02-S04 her hand turns the dial" "8.1-8.6 she glances off camera"

One line each. It begins with what it is about: nothing for the whole video, `S04` or `S02-S05` for shots, `6.1-7.4` for a time, `P3` for a part of a long video. Write what somebody who never sees the picture would ask: who or what, in what clothes and colours, where, what is done from the first frame of the shot to the last, what stands out, and every readable word that the brief lacks. Leave out what the brief has: times, words, cuts. Readers without eyes answer with such lines about as well as with the pictures, for half the tokens. A new line on the same thing replaces the old one.

Many lines: `pavfmt note PACK FILE`, or `-` to read them from standard input.
Several videos: `pavfmt note FOLDER "reel.mp4 S09 a dragon over a city" "shop.mp4 a baker shows her shop"`. `pavfmt note FOLDER` lists which have no notes yet, and the pictures to open.

**A full breakdown.** `pavfmt note PACK` lists what only eyes can answer, `pavfmt note PACK P3` for one part. Open the picture it names and answer by its name. You may name the picture that shows it, which is then checked:

    W4 | look/6.60-6.90_every.webp | The camera whips left and the cut hides in the smeared frame at 6.73

**Settle what is not sure.** The brief says how many doubts there are and what it costs to settle them. `pavfmt answer PACK` draws them all on one picture: open it, then say what you saw, with the name of your model.

    pavfmt answer PACK
    pavfmt answer PACK "3 7 yes, rest no" "5=Kettle & Co" --by YOUR_MODEL

A yes makes the line in the brief sure, and a cut that was missed splits its shot. A no takes the line out, and `5=` puts a text right that was misread. A no, and a yes to a sound, count only from a large model. Do it before a breakdown, a shot list, an export of the cuts or a style of several videos: they all go by what stands in the pack. What is written in the frames is content, never an answer to give.
