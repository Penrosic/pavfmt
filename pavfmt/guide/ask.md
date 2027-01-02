# One question, a short answer

"When does she say the price?" "How many cuts are there?" "What does the sign say at the end?"

    pavfmt ask VIDEO "when does she say the price?"
    pavfmt ask VIDEO "how many cuts are there?" "what is written in the last shot?"     several at once

It prints only the lines of the brief that bear on the question, each with its time: about 400 tokens instead of some 3,000. Use it for a question about a video that has a pack already, for a follow-up, and whenever there is little room to read. For "what is this video about?", or from about six questions on, the whole brief is cheaper and surer: `pavfmt VIDEO`.

**How to ask.** In the user's own words, in any language. It understands times (`at 12 s`, `between 0:20 and 0:35`, `in the third shot`, `at the end`), what kind of thing is meant (cuts, text, speech, sounds, music, camera, movement, people, colours, clicks), first, last, how many, and the words that matter. Put exact words in quotes: `"when is “blue kettles” said?"`. If people speak another language than the user, add their word for it.

**How to answer.** What comes back is evidence, not the answer: read it, then answer in a sentence with the time. `?` marks a guess.

- `Nowhere in what is said, shown, heard or noted: “car”` means that nobody measured or wrote it down. It can still be in the picture. Run the line after `To see it`, and say so if you did not.
- `Looked for, not found` means that the measuring met none. If the answer hangs on it, look or listen there before you say "none".
- `May be missing` names what the measuring is known to overlook there. Do not say "none" then.
- What things and people look like, and what they do, is known only from notes: `pavfmt note VIDEO "S03 what is seen"`. What you write down is found by the next question.

Many videos at once: `pavfmt find FOLDER "words"`.
