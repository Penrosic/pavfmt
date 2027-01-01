# A page for the user

For "let me see for myself", "I want to check that", "take me to that moment", "something I can send to the team".

    pavfmt report VIDEO

writes `VIDEO.pavfmt/report.html`, one file that opens in any browser without a network: the player, a timeline with frames, movement, texts, words, loudness, sounds and music, every shot with all that happens in it, and a search. A click on anything goes there.

1. For a page to keep or to send, first write down what you saw: one line for each shot and one about the whole video. `pavfmt help note` says how. Without it the page tells only what was measured. Leave it out when the user wants one moment or wants to check numbers.
2. Run `pavfmt report VIDEO`, and again after every new note.
3. Give the user the full path of the file. To open it at a moment, add the seconds: `report.html#12.40`.

Tell the user
- The page plays the video from where it is now. Nothing has to be copied. Only to send it, put `report.html` and the video into one folder. Without the video the page shows its frames.
- What is dashed or has a `?` is unsure.

It cannot play a format the browser does not know: then it shows the frames too. You cannot see the page yourself. All it says is in the brief.
