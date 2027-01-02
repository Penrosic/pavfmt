# Tidying a talk, or making a video shorter

`pavfmt tidy VIDEO` takes pauses, "um"s, stutters, starts that broke off and takes that were said again out of a talk. A podcast or voice note works too.

    pavfmt tidy VIDEO                          what could go, and how long it is then. Nothing is cut
    pavfmt tidy VIDEO --also 18.6 41-44.5 70-end "so what I" --skip 7.2     the same list with your changes
    pavfmt tidy VIDEO ... --save NEW.mp4       makes it: .mp4, or .m4a, .mp3, .wav for the sound alone. --closer: see below
    --only filler     "only the ums": one kind alone, and the pauses stay: silence filler stutter start take remark
    --skip silence    "the ums, stutters and false starts": every slip, and the pauses stay as they were. Pauses go only when the user wants it tighter or shorter
    --every "you know" "okay"     habits of speech, wherever they stand by themselves: it names those it heard often. Take them out when the user asks for fillers or a tight cut
    --pause 0.3       tighter: seconds of a long pause that stay, 0.5 without this

1. Run it. The talk comes from top to bottom with the times of the original. A line that begins with a time stays. `-` goes. `?` is a question. `[12.88-14.44]` is silence that goes.
2. Read the lines that stay, as an editor would. The command sees only words that come again. You see the rest: a start that is said again in other words, "no, wait", a wrong number put right, half a word. Take each out with `--also "its words"`, or with `--also FROM-TO` when they come more than once: from the start of its first word to the start of what stays.
   Answer every `?`: `--also 18.6` takes it out, otherwise it stays. Repeating for effect is no slip, nor is a "yeah" that answers. `--skip 7.2` puts back what should not go.
3. Run it again with all your `--also` and `--skip` in one command, since it remembers nothing. Read once more: what stays must be a whole, fluent talk.
4. Tell the user what goes, how much shorter it gets and where you were unsure. `NAME.m4a` lets them hear it first. Save when they have agreed, or have told you to go ahead.
5. `--save` never touches the original, and another try may have the same name. It takes about as long as the video plays, and then prints what is said in it: you need not measure it again. Editing programs take the files that the output names, and every cut can still be moved there: they hold the cuts of your last command, with or without `--save`. In LosslessCut "smart cut" has to be on.

Silence stays by itself while the picture changes or music plays on, and an "um" there goes alone. What is listed as louder, quieter or distorted is not mended: tell the user. It does not see the picture: a hand before the lens is for you to find on the sheets. In one long shot of a face the picture jumps a little at each cut. `--closer` hides that: every second piece is shown 12% larger, as if by a second camera. Offer it, and take it when the user wants the video ready to post.

**Shorter still, "make it 60 seconds"**: choose by meaning what stays: the hook, one proof and the ending, whole sentences from the list, each understood without what is gone ("that", "he", "as I said" point to something). Then `--keep 4.1-19.5 61.2-80` with the times of their first and last words: all else goes, and the slips in them too. The first line says how long it is then: choose again until it fits, and read what stays as one text. Nothing changes its order. Where music plays, cut whole shots at their cuts, on a first beat of a bar: the brief lists them under Patterns. Add up what is left before you promise a length.
