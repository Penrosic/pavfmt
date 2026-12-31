# timeline.json

One clock: milliseconds from the first shown frame. `end` is when the thing is gone, so `end - start` is its length.

```
{"version": 1, "source": {...}, "events": [...], "links": [...], "sync": {...}, "absent": [...], "warnings": [...], "pictures": [...]}
```

`source` has the file's name, size, `fps`, `frames`, `duration`, and `measured`: the analysers that ran. What is not in that list was not looked for.
`absent` lists what was looked for and not found. `pictures` lists every picture in the pack: `file`, `kind`, `start`, `end`, `tokens`, and `times` of the frames on it.
`parts` is there for long videos: `[start, end]` of each file in `parts/`. What readers saw is in `findings.jsonl`, one line each: `target`, `start`, `end`, `from`, `text`.

Every event: `id`, `track`, `kind`, `start`, `end`, `conf` (0 to 1), `err` (plus or minus, ms), `by` (what measured it), `data`.
Boxes are `[x, y, w, h]` in source pixels. Levels are dB. Pan runs from -1 (left) to 1 (right).

| track | kind | data |
|---|---|---|
| picture | `shot` | `n`, `size` (close, medium, wide), `faces`, `colours`, `brightness`, `movement` |
| picture | `cut` | `frame`, first frame of the new shot. `start` equals `end` |
| picture | `transition` | `type`: dissolve, wipe, push, whip, zoom, fade_in, fade_out. `direction` |
| picture | `flash` | `colour` |
| picture | `camera` | `move`: pan_left, pan_right, tilt_up, tilt_down, zoom_in, zoom_out, rotate, shake. `amount`, `ease`, `made_by`: camera, edit, unknown |
| picture | `move` | something travels, scales or turns inside the shot: `box_from`, `box_to`, `scale`, `rotate`, `ease`, `overshoot`, `peak` (ms of top speed), `what` |
| picture | `appear`, `vanish`, `change` | `box`, `style`: pop, fade, slide, wipe |
| picture | `freeze` | nothing at all changes |
| picture | `speed` | `from`, `to` playback speed |
| text | `text` | `text`, `box`, `height` (letter height in px), `colour`, `role`: caption, title, ui, label, mark. `enter`, `exit`, `words`: `[{text, start, end}]` when they arrive one by one |
| voice | `speech` | one sentence: `text`, `speaker`, `wpm`, `tone` |
| voice | `word` | `text`, `speaker`, `pitch` (semitones from that speaker's norm), `level` (dB from norm), `stretch` (times norm), `stressed`, `filler` |
| voice | `pause`, `breath` | |
| music | `music` | `tempo`, `key`, `character` |
| music | `beat` | `down` (true on beat one of a bar), `bar` |
| music | `section` | `label`: intro, build, drop, steady, break, outro. `level` |
| sound | `effect` | `shape`: whoosh, riser, impact, click, pop, glitch, tone, other. `onset`, `peak`, `level` (dB above what surrounds it), `pan`, `labels` |
| sound | `ambience` | `labels` |
| sound | `duck` | music pulled down: `depth` |
| sound | `silence`, `fade_in`, `fade_out` | |
| sound | `loudness` | whole clip: `lufs`, `peak` (dBTP), `range` (LU) |

A link joins two events: `sound`, `picture`, `offset`, `point`, `conf`, `also`.
`offset` is sound time minus picture time. Negative means the sound comes first. `point` says which part of the sound was compared:
`onset`, `peak` or `end`. `also` lists other pictures it could belong to.

`sync` sums the links up: `beats` (cuts on the beat, and `luck`, the chance of that many by accident), `captions` (median offset of the spoken word
from its caption), `voice_at_cuts`, `habits` (pairings that repeat with a steady offset) and `unpaired_sounds`.
