# Only some minutes of a long video

For "what happens between 30:00 and 32:00?", also of a podcast or another recording without a picture. The whole takes one to two times its length, two minutes of it take a few, however long the video is.

    pavfmt VIDEO --part 30:00-32:00

Write the times as the user does: `30:00-32:00`, `1:02:03-1:04:00`, `1m15s-2m`, or seconds. Short of a time limit? Run it again: finished steps are kept.

It prints a brief of that part. Its pack is the folder beside the video that ends in `.part-1800-1920.pavfmt`: that is PACK here, so open `PACK/sheets/` in one step and answer, as for a whole video. If the whole video is measured already, the part is told at once out of that pack.

- **Times are seconds of the whole video**: 1812.40 is 30:12. That holds for the brief, the pictures, `at`, `look`, `listen`, `check` and `export`.
- **"from before 1800.00"**: it was there when the part begins. "to after 1920.00": it goes on. When it really began or ended was not measured.
- **Only of this part**: counts, tempo, loudness, V1 and person 1, who is who. Never tell them as facts about the whole video.
- `look` and `listen` reach every moment of the video, `at` only the part. `compare`, `style`, `report`, `chapters`, `tidy`, `reframe` and `build` need the whole.
- The user does not know the minute: `pavfmt VIDEO --quick` tells every sentence with its time. Find the moment there, then measure that part.

Say that you looked at these minutes only, and write times for people: 30:12, not 1812.4.
