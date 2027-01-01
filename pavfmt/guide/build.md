# build: a working copy of the edit to start from

For: "rebuild this intro", "make me one like this with my words", "I want this as a web page".

    pavfmt build VIDEO 2-7                  seconds 2 to 7 as one web page that plays with its sound
    pavfmt render PAGE 1.2 3.4              moments of the page beside the original, as one picture
    pavfmt render PAGE                      the page as an mp4 with sound

Start from it instead of writing the page yourself: every time, place, size, colour, font and curve that was measured is in it already. Without a stretch it takes the whole video, up to three minutes.

## What you get

One object, `scene`, with everything there is to change. `build` prints on which lines it is. Read those lines only: the end of the page holds pictures and sound as text.

- `texts`: live letters. Change words, colour, font, place. They keep their entrance and their moves.
- `things`: cards, pointers, shapes, cut out of the original, with their moves. Put your own file or a colour into `picture`.
- `shots`: each has `src: null`. The picture then is the **stand-in**: the original without those texts and things. Give it your own file, and the measured camera moves, joins and fades play on that.
- `cues`: when which sound is heard. `sound.src`: your own sound.

Files you name are looked for beside the page.

## Do it

1. Build the stretch. Read the lines of `scene`.
2. Change what the user wants changed, and nothing else. A longer text may need a smaller `size`.
3. `pavfmt render PAGE` with one moment in each text and each move. Open the picture it names. Repair, look once more.
4. Hand over the page, or the mp4.

## Tell the user

- Which pictures and sounds are still the original's. They may only publish what they have the right to.
- What `build` names as "still part of the picture": it cannot be changed there. To replace it, give that shot a `src` and write the text into `texts` yourself.
- The font is the installed one that fits best, not always the real one. Another computer shows another one where it is missing.

## What it cannot do

In about one clip of three nothing comes live, and `build` says so: then draw it yourself, `pavfmt help rebuild`.

It does not draw numbers that count or news tickers: they stay in the stand-in. What moves within filmed footage stays there too. `render` needs Chrome, Edge or Chromium on the computer.
