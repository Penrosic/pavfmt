# timeline.json

One clock: milliseconds from the first shown frame. `end` is when the thing is gone, so `end - start` is its length.

```
{"version": 2, "source": {...}, "events": [...], "links": [...], "sync": {...}, "absent": [...], "warnings": [...], "pictures": [...]}
```

`source.duration` includes sound after the last frame. `source.picture_duration` ends at the last frame's end. The source also gives file details, `fps`, `frames` and the analysers that ran in `measured`. Check `warnings` for partial measurements.

`source.audio_tracks` lists the one-based `number`, `end` in ms, `channels` and sample `rate` for each stream. Each measured track has its own `measured` list. A duplicate points to the measured track in `same_as`. A decoding failure has an `error`. Read the top-level `sync` for track 1 and the track's own `sync` for other distinct tracks. Voice, music and sound events and sound pictures use `audio` for the track number. For version 1 packs assume track 1 and use `duration` for picture length.

`absent` lists what was looked for and not found. `pictures` lists every picture in the pack: `file`, `kind`, `start`, `end`, `tokens`, and `times` of the frames on it.
`parts` is there for long videos: `[start, end]` of each file in `parts/`. What readers saw is in `findings.jsonl`, one line each: `target`, `start`, `end`, `from`, `text`.

Every event: `id`, `track`, `kind`, `start`, `end`, `conf` (0 to 1), `err` (plus or minus, ms), `by` (what measured it), `data`.
Boxes are `[x, y, w, h]` in source pixels. Levels are dB. Pan runs from -1 (left) to 1 (right).
`ease` is one of: linear, in (starts slowly), out (ends slowly), in-out, overshoot (once past the target and back), spring (swings several times).
`style`, `enter` and `exit` are one of: cut (all at once), pop (grows from small), fade, slide, wipe, type (letter by letter, text only).

| track | kind | data |
|---|---|---|
| picture | `shot` | `n`, `size` (close, medium, wide), `faces` (how many), `people`: `[{person, box, where, conf}]`, where the number `person` means the same face in every shot, `setup` (equal numbers: the same view), `colours`, `brightness` (0 to 100), `movement` (still, some, much), `insert` (5 frames or fewer) |
| picture | `cut` | `frame`, first frame of the new shot. `start` equals `end`. `jump_cut`: the same scene goes on, frames were taken out. `punch_in`: how much larger the picture is after it |
| picture | `transition` | `type`: dissolve, wipe, push, whip, zoom, fade_in, fade_out. `direction` |
| picture | `flash` | `colour` |
| picture | `camera` | `move`: pan_left, pan_right, tilt_up, tilt_down, zoom_in, zoom_out, rotate, shake. `amount`: pixels for pans, tilts and shake, a ratio for zooms, degrees for rotate. `ease`, `made_by`: camera, edit, unknown. `evidence`: why. `fixed`: a box that stays put while the page slides |
| picture | `move` | something travels, scales or turns inside the shot: `box_from`, `box_to`, `scale`, `rotate`, `ease`, `overshoot`, `peak` (ms of top speed), `what`, `cut_off`: the shot ends before the move does |
| picture | `appear`, `vanish`, `change` | `box`, `style`, `what` |
| picture | `freeze` | nothing at all changes |
| picture | `speed` | `from`, `to` playback speed |
| text | `text` | `text`, `box`, `height` (letter height in px), `colour`, `highlight` (colour of the newest or active word, when it has its own), `role`: caption, title, ui, label, mark, scene. `scene` is print that was filmed, such as a sign or a package; level print in front of a still camera can still be called title or label. `enter`, `exit`, `words`: `[{text, start, end}]` when they arrive one by one. For running clocks, `clock` holds observed `[time_ms, reading]` pairs and `text` is the first reading |
| voice | `voice_activity` | A voice was detected but transcription was unavailable. No words or speaker identity are inferred |
| voice | `speech` | one sentence: `text`, `speaker`, `wpm`, `tone`, `language` |
| voice | `word` | `text`, `speaker`, `pitch` (semitones from that speaker's norm), `level` (dB from norm), `stretch` (times norm), `stressed`, `filler`, `sung`, `doubt` (may not have been said), `said` (a number as it was spoken) |
| voice | `pause`, `breath` | |
| music | `music` | `tempo`, `key`, `character` |
| music | `beat` | `down` (true on beat one of a bar), `bar` |
| music | `section` | `label`: intro, build, drop, steady, break, outro. `level` |
| sound | `effect` | `shape`: whoosh, riser, impact, click, pop, glitch, tone, other. `onset`, `peak`, `level` (dB above what surrounds it), `pan`, `to_pan` (when it travels), `labels` |
| sound | `ambience` | `labels` |
| sound | `duck` | music pulled down: `depth` |
| sound | `silence`, `fade_in`, `fade_out` | |
| sound | `loudness` | whole clip: `lufs`, `peak` (dBTP), `range` (LU) |

A link joins a sound to a picture. The sound is an `effect`, or a `speech` that starts before or after its own shot: `sound`, `picture`, `offset`, `point`, `conf`, `also`.
`offset` is sound time minus picture time. Negative means the sound comes first. `point` says which part of the sound was compared:
`onset`, `peak` or `end`. `also` lists other pictures it could belong to.

`sync` sums the links up: `beats` (cuts on the beat, and `luck`, the chance of that many by accident), `captions` (median offset of the spoken word
from its caption), `voice_at_cuts`, `habits` (pairings that repeat with a steady offset) and `unpaired_sounds`.
