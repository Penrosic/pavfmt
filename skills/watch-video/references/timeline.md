# timeline.json

One clock: milliseconds from the first shown frame, or from the first sound where that comes over 0.2 s before it. `end` is when the thing is gone, so `end - start` is its length.

```
{"version": 2, "source": {...}, "events": [...], "links": [...], "sync": {...}, "absent": [...], "warnings": [...], "pictures": [...]}
```

`source` has the file's name, size, `fps`, `frames`, `duration`, and `measured`: the analysers that ran. What is not in that list was not looked for.
`source.track` is the sound track that was measured, counted from 1, when the file has several. `pavfmt VIDEO --sound N` measures another.
`absent` lists what was looked for and not found. `pictures` lists every picture in the pack: `file`, `kind`, `start`, `end`, `tokens`, and `times` of the frames on it.
`doubled` lists frames shown again while the picture moves: `[ms, how many]`.
`parts` is there for long videos: `[start, end]` of each file in `parts/`. What readers saw is in `findings.jsonl`, one line each: `target`, `start`, `end`, `from`, `text`.

Every event: `id`, `track`, `kind`, `start`, `end`, `conf` (0 to 1), `err` (plus or minus, ms), `by` (what measured it), `data`.
Boxes are `[x, y, w, h]` in source pixels. Levels are dB. Pan runs from -1 (left) to 1 (right).
`ease` is one of: too short to tell, uneven, linear, in (starts slowly), out (ends slowly), in-out, overshoot (once past the target and back), spring (swings several times). `curve` lists every one that fits as well.
`style`, `enter` and `exit` are one of: cut (all at once), pop (grows from small, or shrinks away), fade, slide, wipe, type (letter by letter, text only).

| track | kind | data |
|---|---|---|
| picture | `shot` | `n`, `size` (from the largest face and where the frame cuts the body, missing when the picture is not about a person: extreme close-up, close-up, medium close-up, medium shot, medium long shot, long shot, extreme long shot), `faces` (how many), `people`: `[{person, box, where, conf}]`, where the number `person` means the same face in every shot and 0 a face that cannot be told from others, `passing`, when faces come and go: `most` at a time, and when (`largest`) and `where` the largest was, `setup` (equal numbers: the same view), `colours`, `brightness` (0 to 100), `movement` (still, some, much), `camera`, when it makes no move worth telling: still, sways (less than 1% of the width) or drifts (more), with `sway`: how many pixels `across` and `down`, and `every` how many ms, `pictures_per_second`, when each picture is held for several frames, as in cartoons and stop motion, `insert` (5 frames or fewer), `made`, not there when unsure: graphics (every shot of a film that is drawn or rendered from first to last), page (a card or page with text in another film), still (one photo or drawing, held or moved). `grey`: plain (black and white) or tinted (one tint over all, as old film). `area`: the box the picture fills when plain bars stand beside it |
| picture | `name` | who somebody is: `name` as written or said, `sure` (two kinds of sign agree, or the person says "My name is X", or "Hi, I'm X" when X does not end like a people or a leaning, as in -ian or -ist; a maybe comes only from an unusual "I'm X"), `person` (the number in `people`), `speaker` (the voice), `about` (the line under the name), `signs`: `[{sign, at}]`: plate (a line that comes and goes with the only face in view), series (small plates of one style on several people), role (a line with a role under it), says ("I'm X"), maybe says, in view (alone in the picture while saying it), called (thanked by name before he speaks), talks (his voice is the one heard while he is alone in view) |
| picture | `cut` | `frame`, first frame of the new shot. `start` equals `end`. `jump_cut`: the same scene goes on, frames were taken out. `light`: from and to, ms, when it goes through a light leak, a burn or a white-out, with its `colour`. `punch_in`: how much larger the picture is after it |
| picture | `transition` | `type`: dissolve, wipe, push, whip, zoom, fade_in, fade_out. `direction`. `colour`: white, when a fade comes out of or goes into white and not black |
| picture | `flash` | `colour` |
| picture | `camera` | `move`: pan_left, pan_right, tilt_up, tilt_down, zoom_in, zoom_out, rotate, shake, forward and back (it travels through depth, which is no zoom). `amount`: pixels for pans, tilts and shake, a ratio for zooms, degrees for rotate. `centre`: [x, y] a zoom goes towards. `part`: the only box that is enlarged while the rest stands still. `ease`, `curve`, `made_by`: camera, edit, unknown. `evidence`: why. `fixed`: a box that stays put while the page slides |
| picture | `move` | something travels, scales or turns inside the shot: `box_from`, `box_to`, `scale`, `rotate`, `ease`, `curve`, `overshoot`, `peak` (ms of top speed), `what`, `cut_off`: the shot ends before the move does, `colour`: its main colour, when it has one |
| picture | `appear`, `vanish`, `change` | `box`, `style`, `what`, `colour`. `light`: the whole picture is this many times as bright afterwards, as when a page dims behind a window that opens, or when the sun comes out. `turns`: light to dark or dark to light, when the whole picture changes sides at once. `times`: what comes and goes, pulses or flickers is told once, with how often and, when it keeps a beat, `every` how many ms. A `move` with `times` goes to and fro. With `style` wipe it stands still and is uncovered from one side, as a bar that grows: `direction`, `ease`. `series` [2, 4]: the second of four things alike that come in at a steady pace, `gap` ms apart |
| picture | `freeze` | nothing at all changes |
| picture | `ending` | how the video stops, from where its last picture stands still: `still_for` (ms), `sound_after` (ms the sound goes on after the last picture), `loops` (the last frame leads into the first), `cut_off` (speech: the last sentence breaks off) |
| picture | `speed` | `from`, `to` playback speed |
| text | `text` | `text`, `box`, `height` (letter height in px), `colour`, `highlight` (colour of the newest or active word, when it has its own), `role`: caption, title, ui, label, mark, scene. `scene` is print that was filmed, such as a sign or a package; level print in front of a still camera can still be called title or label. `enter` and `exit`, with `enter_ms` and `exit_ms`: how long each took, unless it was a cut. `words`: `[{text, start, end}]` when they arrive one by one. `counts`: a number that runs, such as a clock or a percentage, told as one text: `{from, to, per_second}`, the values as printed, a clock's speed in seconds, and `stays`: `[[value, from, to]]` for those at which it stood. `scrolls`: a line that runs through the picture, such as a news ticker, with its full wording: `{to, per_second, repeats}`, the way, px, and whether it starts over |
| voice | `speech` | one sentence: `text`, `speaker`, `wpm`, `tone`, `language`, `side` (left or right, when this voice comes out of that side alone), `sung` |
| voice | `word` | `text`, `speaker`, `pitch` (semitones from that speaker's norm), `level` (dB from norm), `stretch` (times norm), `stressed`, `filler`, `sung`, `doubt` (may not have been said), `said` (a number as it was spoken), `heard` (what the recogniser wrote, where a caption that repeats the voice gave the wording) |
| voice | `pause`, `breath` | |
| voice | `singing` | it sounds as if somebody sings, and no word was read there: always a maybe, to the second |
| voice | `overlap` | somebody else speaks at the same time: `speaker`, when this voice also has words of its own, `begins`: their turn starts here, before the first word that could be read |
| music | `music` | `tempo` (a low `conf` means the beat is hard to hear), `tempo_or`: some would count it so, at half or double. `tempo_range`: it drifts between these. `jumps`: ms where the beat starts anew at the same tempo, so the music was cut or held there. `same`: one number for a song that comes back. `beats_per_bar`, `bars_unsure`, `steady` (the tempo does not drift), `key` (a guess: it leans on the first chord, and a video often starts inside a song), `or_key` (the one with the same notes), `key_lead` (by how much the key fits better than the next one, other than `or_key`, from 0.05 up: under 0.1 it is a guess), `doubtful_effects` (how many sounds in it were too doubtful to list as an `effect`, mostly drums and voices), `character`, `labels` |
| music | `beat` | `down` (true on beat one of a bar), `bar` |
| music | `section` | the same instruments play on. Where the bars repeat, as in songs and loops, `label` is: intro (before the bass comes in, or much quieter than what follows), build (rises towards something louder, no bass yet), drop (has bass and is clearly louder than before), break (no bass for a while), outro (the last bars, much quieter or without bass), steady (has bass and is none of these), swells or fades (instead of steady, when it rises or falls by more than 6 dB on the way). Missing in music that never has bass. Where no bars repeat, as in films, only what the loudness does, at the moment it does it: quiet or loud (how it starts), louder, quieter, bass in, bass out, swells, fades. `level` against the loudest section, for swells and fades where no bars repeat the level they arrive at, `bass` |
| music | `stop` | the music is out for a moment |
| sound | `effect` | `shape`: whoosh, riser, impact, click, pop, glitch, tone, or other when nothing proves a name: then `band` gives its Hz. `onset`, `peak`, `level` (dB above what surrounds it), `pan`, `to_pan` (when it travels), `same` (one number for the same sound used again), `labels`, `names` (the ten likeliest sound names with their scores, to search in). `earlier`: ms by which a riser may begin before its `start` at the most, where music covers its beginning |
| sound | `ambience` | `labels`, `level` (dBFS) |
| sound | `duck` | music pulled down: `depth` |
| sound | `silence`, `fade_in`, `fade_out` | |
| sound | `loudness` | whole clip: `lufs`, `peak` (dBTP), `range` (LU). `loudest`: start and end of its loudest 0.4 s, `loudest_lufs`, `loudest_lead` (dB over any moment a second away) |

A link joins a sound to a picture. The sound is an `effect`, or a `speech` that starts before or after its own shot: `sound`, `picture`, `offset`, `point`, `conf`, `also`.
`offset` is sound time minus picture time. Negative means the sound comes first. `point` says which part of the sound was compared:
`onset`, `peak` or `end`. `also` lists other pictures it could belong to.

`sync` sums the links up: `beats` (cuts on the beat, and `luck`, the chance of that many by accident), `also_on_beat` (zooms, flashes and
arrivals away from cuts, only when they keep to the beat), `captions` (median offset of the spoken word
from its caption), `voice_at_cuts`, `habits` (pairings that repeat with a steady offset) and `unpaired_sounds` (effects while the picture stands still).
