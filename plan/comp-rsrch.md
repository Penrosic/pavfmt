# Personic · Reference video research

**Competitive research and engineering notes for `pavfmt` (working name) · 30–31 December 2026**  
**Scope** — 114 GitHub repositories, selected papers and model cards, six local analysis paths, and a proposed evaluation plan.

**Goal.** Give an AI a reference video and enough evidence to direct a new one. The receiving model might accept only text. It still needs to know which object moved, how the movement changed speed, when the sound rose or stopped, what crossed a cut, and which details made the moment work. Images, audio and timeline files should add detail for receivers that can use them.

**A useful test.** Two edits have identical pictures. In one, a hit starts 100 ms before the cut. In the other, it starts 100 ms after. A storyboard, transcript and unsigned distance to the cut can all look identical. Can the next model tell which version anticipates the picture and carry that choice into a different scene?

## Where to start

| Research question | Read first | What to take away |
|---|---|---|
| How much of the product already exists? | [rea-video](https://github.com/JuneYaooo/rea-video) · [VIDEO.md](https://github.com/ReaVideoLab/videomd) | Run a reference through the analyzer and inspect what a second agent actually receives. Use the existing format as the starting point for interchange. |
| Can an agent already measure sound against motion? | [Earshot](https://github.com/Leonxlnx/earshot) · [Cinetic](https://github.com/Leonxlnx/cinetic) | Yes. Earshot measures signed offsets against picture changes or supplied cues. Study how a production agent can supply motion timestamps and use the results. |
| What gets lost between keyframes? | [riffsheet](https://github.com/riffkit/riffsheet) · [video-sharingan](https://github.com/nikolasfaria/video-sharingan) | Look at short graphic changes, movement within shots, sound event sheets and the difference between a sound’s beginning and its loudest point. |
| How does the breakdown become reusable direction? | [reav](https://github.com/kunchenguid/reav) · [EditAST](https://github.com/Pranav-Conova/video-reverse-engineer) | Compare a written account of why an edit works with a program that can reconstruct its timing. |

**Priority for Personic.** Start with rea-video plus Earshot as a combined baseline. The strongest open question is whether software can pick the **right visual moment inside a shot** from finished footage, relate it to the right part of one or more sounds, and explain the pattern well enough for another model to reuse it. A signed offset by itself is already available. An event that has no convincing partner is still worth preserving.

### Contents

- [Closest implementations](#closest-implementations) · [Earshot](#earshot) · [Timing tests](#timing-tests)
- [Output contract](#output-contract) · [Prototype plan](#prototype-plan)
- [Reference video workflows](#reference-video-workflows) · [Technical foundations](#technical-foundations)
- [Supporting models and tools](#supporting-models-and-tools) · [Evaluation plan](#evaluation-plan)
- [Test methods and revisions](#test-methods-and-revisions) · [Repository directory](#repository-directory)

### Evidence and limits

The survey covered public GitHub projects in English and Chinese, linked papers, specifications, examples, model cards and source files. The timing tests below used selected local functions or commands. The other comparisons describe documented capabilities or research leads. The hosted services and large models were not benchmarked head to head. A public survey cannot guarantee completeness or establish that a feature is unique.

Star counts are rounded snapshots of repository interest, sometimes for a whole suite. They say little about accuracy. License notes apply to the named source where stated. Check code, checkpoints, datasets, media and hosted service terms separately before redistribution. Source links under `main` can change. The [test revisions](#test-methods-and-revisions) are pinned.

## Closest implementations

| Project | What another AI can receive | What is distinctive | Boundary to check |
|---|---|---|---|
| [Earshot](https://github.com/Leonxlnx/earshot) · 8.3k · MIT | Sound timeline, picture cue matches, signed offsets, energy, beat statistics and a visual sheet. | Measures a sound against an edit or a supplied frame such as a landing. Includes chance estimates for timing coincidences. | A large picture change can be a title. For a specific object stop, supply a cue or test a separate detector. [Local results](#earshot-on-the-same-clips) below. |
| [rea-video](https://github.com/JuneYaooo/rea-video) · 23k · Apache-2.0 | Layered Markdown, per-shot evidence, pictures, raw data and production directions. Optional models can add shot prompts. | Combines [timed motion regions](https://github.com/JuneYaooo/rea-video/blob/main/rea_video/motion.py), [voice, music and effect analysis](https://github.com/JuneYaooo/rea-video/blob/main/rea_video/audio.py) and [package export](https://github.com/JuneYaooo/rea-video/blob/main/rea_video/videomd.py). Distinguishes filming, generated shots and code-driven graphics. | Its local transient detector explicitly labels its effect guesses low confidence. The way a shot was made can remain ambiguous. |
| [VIDEO.md](https://github.com/ReaVideoLab/videomd) · Apache-2.0 | Text overview, shot list, sound notes, remake plan, per-shot details and optional frames or files. | [Format specification](https://github.com/ReaVideoLab/videomd/blob/main/docs/spec.md), [integration guide](https://github.com/ReaVideoLab/videomd/blob/main/docs/integrate.md), parser and validator. Allows custom topics and distinguishes observed from inferred facts. | A format defines where information goes. The producer still has to detect events, identify relationships and write useful descriptions. The reviewed specification does not mandate a signed sound-to-motion relation for every cue. |
| [reav](https://github.com/kunchenguid/reav) · 480 · MIT | A written teardown, annotated frames, a transferable recipe and comparison against a proposed or rendered edit. | Strongest design reference for explaining **why** a choice works. Measures cuts against beats and words, pace by section, picture movement and mix. Separates measured, seen, inferred and unknown. | The normal skill relies on an agent that can inspect images. Text-only consumers need the completed analysis, with observations already written out. |
| [riffsheet](https://github.com/riffkit/riffsheet) · 35 · MIT | Shot strips, annotated event sheets, sound segments, a text summary and structured JSON. | Finds changes **within** a shot. A caption can appear for two frames without creating a new shot. Exposes [its evaluation and limitations](https://github.com/riffkit/riffsheet/blob/main/EVAL.md). | It can measure a sound change while leaving the source or creative role unresolved. Separate attack, peak and release before pairing a sound to a cut. |
| [video-sharingan](https://github.com/nikolasfaria/video-sharingan) · 38 · MIT | A recreation brief, JSON and image sheets, followed by a render-comparison command. | Quantifies direction, position change, scale, easing, focus and motion at the boundary. Its [audio code](https://github.com/nikolasfaria/video-sharingan/blob/main/scripts/audio.py#L183-L214) checks sound onsets against cuts and interface events. | The nearest-onset field uses absolute distance. The source timestamps allow recovery of the sign. A global move on a flat graphic cannot reliably distinguish a physical camera from an animated layer. |
| [Video Reverse Engineer / EditAST](https://github.com/Pranav-Conova/video-reverse-engineer) · 20 · MIT | Structured edit JSON, a text editing language, HTML and a template that can be applied to other footage. | Best of the tested projects to study for a programmable reconstruction. It models transitions, zooms, ramps, flashes, musical structure and timing. | Its music model can produce a plausible tempo on isolated effects. Preserve confidence and support an explicit no-music result. |
| [Video Breakdown Machine](https://github.com/brodyautomates/video-breakdown-machine) · 65 · MIT | A reusable editing skill and a proposed shot list for another subject. | Builds on rea-video and turns the breakdown into production instructions with provenance and render checks. | The authoring workflow involves Claude Code. Count it as a layer on rea-video when comparing underlying analyzers. |
| [Claude Eyes](https://github.com/moritzkremb/claude-eyes) · 273 · MIT | Contact sheets, full-size crops, pacing statistics, timed text, loudness, silences, beat estimate and style summary. | Useful CLI model for going from a small overview to the exact frame that changes the interpretation. | Optional cloud transcription adds selected sound labels. Local loudness measurements alone cannot distinguish a click, snare or spoken consonant. |
| [video-teardown](https://github.com/RomanSlack/video-teardown) · MIT | A manifest, motion and loudness plot, frames, contact sheets and extracted audio. | Splits a long continuous shot into smaller changes such as text swaps, animated cards and typing. Offers a denser inspection pass over a specific range. | A visual change labeled a “beat” may have no musical counterpart. Keep visual accents and musical beats separate. |
| [Easy Edit / EditDNA](https://github.com/MEX-creator/easy-edit) · MIT | A versioned JSON style template and a plan for different footage in DaVinci Resolve. | Separates the reference style from what the new material actually contains. | Production workflow is editor-specific. Check individual effect timing separately. |

For sample outputs, open a published [VIDEO.md example](https://github.com/ReaVideoLab/videomd/blob/main/examples/salted-egg/VIDEO.md), its [sound breakdown](https://github.com/ReaVideoLab/videomd/blob/main/examples/salted-egg/video/sound.md) and [riffsheet’s worked example](https://github.com/riffkit/riffsheet/tree/main/examples/red-carpet). The first example is written in Chinese. An [English example for a text-only receiver](#example-brief) appears below.

## Earshot

[Leonxlnx/earshot](https://github.com/Leonxlnx/earshot) is especially relevant because a coding agent can analyze sound against a visual timeline. The project also makes effects. For studying a finished reference, start with its analysis code, test cases and sound-design notes.

| Component | Useful behavior | What Personic should check |
|---|---|---|
| [Picture changes](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/earshot/video.py#L79-L104) | The default scan uses downscaled grayscale frame differences. A scene-score alternative is available. | Preserve the distinction between a change within a shot, a transition and a hard cut. A smooth deceleration may produce no large change. |
| [Event detection](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/earshot/timeline.py#L248-L304) | Finds changes in the audio, including hits and builds. The original event list can be inspected independently. | Keep starts, peaks and tails separate. An isolated noise hit is easier to locate than a soft effect buried under music. |
| [Cue input](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/earshot/timeline.py#L550-L590) | Accepts times in seconds or frame numbers with a frame rate. Cue IDs and kinds survive into the result. | Feed it stops, collisions, text reveals and other events found by a visual pass. Use measured presentation times for variable frame rates. |
| [Matching policy](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/earshot/timeline.py#L610-L627) and [statistics](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/earshot/timeline.py#L645-L701) | Reports signed offsets, nearby accents, beat offsets and chance rates. Its ordered rules can select an onset, a buildup or a level peak. | Preserve the selected feature, every raw event and the confidence in the relationship. An unmatched cue may still have a later answer. |
| [Sheet renderer](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/earshot/sheet.py) | Puts picture and audio evidence on a common timeline for visual inspection. | Add object labels, before/after frames and a plain-text equivalent for agents without vision. |

**Sign convention.** Earshot’s `offset_ms` is sound time minus picture time. Negative means the sound leads. Its `beat_offset_ms` is picture time minus nearest beat time. Negative there means the picture leads the beat. Name both endpoints in exported relations so a client cannot silently invert the meaning.

### How to try the analysis path

The upstream project exposes a CLI, MCP integration and a Claude Code plugin. Use the [GitHub installation instructions](https://github.com/Leonxlnx/earshot#readme) to avoid an unrelated package of the same name on PyPI. Start with the CPU measurements. Optional listening models include [CLAP](https://huggingface.co/laion/larger_clap_general) and [Audio Spectrogram Transformer](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593). Treat labels in a dense mix as hypotheses and handle dialogue transcription separately.

An example `cues.json` for a constant-rate reference follows. The first entry identifies an action inside a shot. The second identifies an edit.

```json
{
  "fps": 30,
  "events": [
    {"f": 36, "id": "land-1", "kind": "disc stop"},
    {"t": 4.8, "id": "cut-2", "kind": "cut"}
  ]
}
```

The CLI examples below use a local reference and may download model weights. Use the listening and image extras for this workflow. The [reproducible timing test](#reproduce-the-earshot-timing-check) calls the lower-level Python functions directly and runs without learned weights.

```sh
earshot timeline reference.mp4 --cues cues.json --out timeline.json
earshot sheet reference.mp4 -o sheet.png
```

### Reading list from the project

- [Motion and SFX study](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/docs/motion-sfx-study.md) — 58 manually selected, exposed events from eight films, with 39 from one film. Use it to build a vocabulary and select edge cases. The sample is too concentrated for a universal rule about when sounds should land.
- [Motion SFX techniques](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/docs/motion-sfx-techniques.md) and [launch video sound](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/docs/launch-video-sound.md) — turn a measured cue into a description of texture, weight and movement.
- [Timeline evaluation](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/eval/timeline/RESULTS.md), [validation](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/docs/VALIDATION.md) and [limits](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/docs/LIMITS.md) — compare the maintainers’ own tests with the independent A/B check below.
- [Integration notes](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/docs/INTEGRATION.md) and [Cinetic Studio](https://github.com/Leonxlnx/cinetic) — study the handoff from an editable animation to sound cues. When importing a flattened reference, animation keyframes may be unavailable. Personic has to estimate those moments from pixels.

## Timing tests

### Test design

The test used two nine-second 960 × 540 clips at 30 fps. Both have the same encoded picture stream, three cuts, two disc movements, a linear digital push, a two-frame graphic and a static end card. Five short noise bursts are the only sounds. All sounds move exactly 200 ms later in B. The video bytes and the decoded audio onsets were checked independently.

At **4.800 s**, cream cuts to green. In A the hit at **4.700 s** introduces the cut. In B the hit at **4.900 s** answers it. Both are exactly 100 ms away. The difference matters for a director.

| Local analysis path tested | Measured onset near that cut, A / B | Median absolute timing error over 10 matched cues | Detail worth remembering |
|---|---|---:|---|
| riffsheet · scan | 4.701 / 4.901 s | 0 ms at reported precision | Reported graphic changes at 3.700 and 3.767 s. Its cut summary chose the end of A’s sound as the closest change, illustrating why attack and release matter. |
| video-sharingan · analyze | 4.699 / 4.898 s | 1.5 ms | Preserved raw onset times. Its nearest-onset summary reported 101.5 and 97.9 ms without direction. One extra candidate appeared in each clip. |
| reav · local measurement | 4.708 / 4.908 s | 3 ms | Found five onsets per clip, withheld a tempo and counted one cut on an onset in A versus zero in B. |
| EditAST · analyze, OCR off | 4.6962 / 4.8936 s | 6.25 ms | Preserved onsets, the zoom and shot sequence. Also proposed 131–132 BPM at low confidence for clips with no music. |
| rea-video · local shot, motion and audio functions | 4.667 / 4.865 s | 35 ms | Found all five low-confidence effect candidates per clip. The timestamps were consistently early in this fixture. |

**All five found all three hard cuts in both versions.** All five had enough information in the raw timestamps to recover which side of the 4.800 s cut the sound started on. That result is distinct from selecting the right visual event, explaining its meaning or producing a new edit.

Each known sound was matched to its nearest unused candidate. The five tools expose different definitions of a sound event. Each median describes ten isolated sounds. Performance on complex material remains untested. The test excludes music, overlapping sources, speech, complex footage, soft transitions and model-generated judgments. No GPU or hosted AI was needed for this comparison. The [fixture specification and individual timings](#test-methods-and-revisions) are included at the end of this file.

### A more difficult question than cut detection

At **1.200 s** the first disc stops. There is no cut. The corresponding sound comes **120 ms before** the stop in A and **80 ms after** in B. The picture is otherwise stationary. A whole-frame camera tracker can reasonably call the shot locked while missing the most important action inside it.

The [example brief](#example-brief) uses known landing times and intended pairings. Automating that judgment is a separate problem.

### A small experiment in connecting motion with sound

A separate OpenCV tracker was written for the bright discs in this fixture. It reads the decoded pictures without reading the expected stop times. It estimates the center of each circle, finds the first stationary frame after sustained motion and combines those stops with riffsheet’s measured cuts. For each sound onset it proposes the nearest stop or cut within 300 ms. The timestamp difference is **sound start minus visual event**. Negative means sound first.

| Visual anchor detected | Measured offset in A | Measured offset in B | Direction to keep in an adaptation of A |
|---|---:|---:|---|
| Disc stops at 1.200 s | −119 ms | +81 ms | Let the hit announce the landing. |
| Cut into the push at 2.400 s | 0 ms | +200 ms | Accent the cut precisely. |
| Cut out of the push at 4.800 s | −99 ms | +101 ms | Let the next sound arrive before the new picture. |
| Return stops at 6.100 s | +80 ms | +280 ms | Allow a small pause before the answering hit. |
| Sound on the held final image | Unpaired | Unpaired | Keep the picture still. |

The tracker recovered both stops at the expected frames, 36 and 183. All eight paired offsets were within 1 ms of the fixture timings using these saved onset values. That reflects clean synthetic cues, whole-frame stops and a known shape class. The disc-specific tracker, the 300 ms window and the choice of possible anchors are specific to this experiment. A busy sequence needs competing explanations and a way to leave an event unassigned. The creative descriptions in the last column are editorial interpretations.

### Earshot on the same clips

**Earshot found all ten noise bursts at the designed times to the reported millisecond.** Its automatic picture scan marked 2.400, 3.700, 4.800 and 7.100 s in both clips. Three marks were cuts. The 3.700 s mark was the appearance of the two-frame title. Neither object stop was a default picture marker.

For a second pass, Earshot received the stops found by the OpenCV tracker and the cuts measured by riffsheet. This isolates its sound-matching behavior. The expected column uses the authored onset times. The two result columns show the feature Earshot actually chose. All offsets are in milliseconds.

| Supplied picture cue | Expected onset offset A / B | Earshot A | Earshot B |
|---|---:|---:|---:|
| 1.200 s · first stop | −120 / +80 | −110 `peak` | +80 `near` |
| 2.400 s · hard cut | 0 / +200 | 0 `OK` | +200 `off` |
| 4.800 s · hard cut | −100 / +100 | −100 `near` | +110 `peak` |
| 6.100 s · second stop | +80 / +280 | +80 `near` | `no sound` |
| 7.100 s · final cut | No intended hit | `no sound` | `no sound` |

Three consequences matter for a reference tool.

1. **An onset and a peak can imply different directions for an editor.** In B, the sound after the 4.800 s cut starts at 4.900 s. The selected level peak occurs at 4.910 s. Keep both timestamps and say which one is meant to align.
2. **An unmatched visual cue can coexist with a detected hit.** B has an onset at 6.380 s, 280 ms after the stop. It falls outside the [250 ms strong-onset fallback](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/earshot/timeline.py#L118). The separate 300 ms pairing rule accepted it. Widening that window can create false matches in a busy mix. The raw event should remain available under either rule.
3. **A sound may stand alone.** The final hit at 8.300 s in A or 8.500 s in B occurs over a held card. The receiver should hear about it even though there is no new picture cue.

This was a CPU check of timing and picture-change functions. It did not test Earshot’s learned sound labels, full CLI, sound synthesis, speech, beat tracking or performance on finished commercial mixes.

## Output contract

The input side can use GPUs, specialized models or a hosted audiovisual model. The **consumer** should be able to receive an ordinary text prompt. This separates what is needed to analyze a reference from what is needed to use it.

### What the receiver should get

| Receiver | Smallest useful handoff |
|---|---|
| Text only, no file access | A self-contained brief pasted into the prompt. Include composition, movement, timing, overlaps, silence, contrast, sound character and the choices that should survive a subject swap. File paths alone convey nothing. |
| Text and images | The same brief with labeled frame strips around motion starts, peak speed, contact, stops, titles and transitions. Show before, during and after. Mark a sound's position relative to the frame, including sub-frame offsets. |
| Code, editing software or an agent with file access | VIDEO.md plus timed events, source timebase, keyframes, curves, tracks and stable references to evidence. Export an editorial timeline where the receiver supports it. |
| Video or audio input | The brief plus short original excerpts around uncertain moments, with enough material on either side to hear a sound bridge or see a motion continue. |

A text model can follow a description of sound design. It cannot recover omitted evidence from a picture. A video generator with poor timing control might understand the direction yet fail to execute it. For exact delivery, let an editor or composition engine place the sound and enforce the specified cuts after generation.

### Example brief

This is an excerpt from a hand-authored reference brief for clip A, using the known timings. Both original A/B example packages passed the VIDEO.md v1 reference checker. Validation checks the format. The creative interpretation still needs review.

> Let the first hit anticipate the stop, accent the first cut and let the third hit lead the next cut. Keep the same rhythm if you replace the circles with another subject. Five brief noise bursts punctuate silence. No speech or music.
>
> **0.000–2.400 s · Arrive**
>
> An orange disc crosses a navy grid, then parks on a vertical line. Hold frames 0–6. Move the disc center from (200,294) to (760,294) at a constant 560 px/s, finishing on frame 36. Keep the background locked and leave the next 1.2 s for the viewer to register the stop. Start the first hit 120 ms before the disc arrives. Let the sound introduce the landing.
>
> **2.400–4.800 s · Push in**
>
> The entire cream layout grows around its center. SIGNAL appears briefly at upper right. Hard cut on frame 72. Enlarge the whole design from 1× to 1.16× linearly around the center through frame 143. The SIGNAL panel stays fixed in screen space at (580,110) while the rest grows. Show it only on frames 111 and 112. Cut away while the push is still in motion. Put the second hit exactly on the first cut. Start a third hit 100 ms before the cut out of the zoom.
>
> **4.800–7.100 s · Return**
>
> A lime disc travels left across a dark green field and comes to rest. Hard cut on frame 144. Hold at x=760 until frame 153. Reverse the first motion at the same constant speed, arriving at x=200 on frame 183. The camera stays locked. A sound has already introduced this shot. Delay the next hit until 80 ms after the disc stops.
>
> **7.100–9.000 s · Hold**
>
> The amber ring graphic stays fixed. Cut on frame 213 to a stationary graphic. End at 9.000 s. Resist adding another movement when the sound arrives. Add one standalone sound at 8.300 s. Keep it independent of the static image.

### Preserve relationships in the data

The example packages used the [extension mechanism in VIDEO.md](https://github.com/ReaVideoLab/videomd/blob/main/docs/spec.md) to add a `video/x-sync.md` topic and an `events.json` file. Both are proposed Personic conventions. A motion estimate and a sound measurement should remain independently inspectable. A third record links them.

This suggested JSON representation uses the measured riffsheet onset of 1,081 ms and the tracked stop of 1,200 ms. The designed onset was 1,080 ms. The link is a hypothesis about those observations.

```json
{
  "time_unit": "ms",
  "clock": "source_presentation",
  "events": [
    {"id": "s1", "track": "mix", "kind": "hit", "onset": 1081, "source": "riffsheet"},
    {"id": "v1", "track": "picture", "kind": "disc_stop", "at": 1200,
     "frame": 36, "center_px": [759.9, 294.0], "source": "disc_tracker"}
  ],
  "relations": [
    {"from": "s1.onset", "to": "v1.at", "offset_ms": -119,
     "formula": "from_minus_to", "status": "proposed",
     "basis": "nearest eligible anchor within 300 ms"}
  ],
  "interpretation": "The hit may anticipate the landing.",
  "direction": "Preserve the lead when changing the subject."
}
```

For real footage, also store source track, timebase, a range of uncertainty, onset, peak, end, perceived intensity and object trajectory. A rising whoosh might **start** 300 ms before a movement, **peak** on a cut and **decay** 180 ms into the next shot. One timestamp cannot describe all three. Allow a sound to span shots and one sound to correspond to multiple layers. Keep unpaired ambience, room tone and intentional silence.

**Example direction for a different subject.** A product tile glides right at a constant speed. Start a short dry tick roughly 120 ms before it locks into place. Hold the completed layout for 1.2 s. Hard-cut into a continuous push on a second hit. Flash a fixed title for two frames during the zoom. Let the next hit precede the reverse shot by 100 ms. This time, wait 80 ms after the object stops before answering it with sound. Hold the final card still under the last isolated sound.

This example preserves the rhythm of A while changing its subject. The precise offsets are grounded in the authored fixture. Describing a hit as anticipation or a response is a creative interpretation that should remain editable.

### A denser example to test next

Consider a hypothetical 30 fps edit. A card accelerates at 2.700 s, a whoosh starts at 2.740 s, the backing track dips at 2.900 s, the card settles at 2.967 s and the scene cuts at 3.000 s. The whoosh peaks exactly on the cut and decays through 3.180 s. A dry click begins at 2.970 s. A spoken word crosses the cut.

| What the tool can measure | What the receiver needs to know | What remains uncertain |
|---|---|---|
| Click onset ≈ 3 ms after the observed stop and 30 ms before the cut | Keep the short click close to the landing. | Both anchors are plausible within a video frame. Test repeated landings before choosing one. |
| Whoosh onset 260 ms before the cut, peak on the cut, tail 180 ms after | Let the sweep carry through the picture change. | A loud musical accent could be contributing to the peak. |
| Backing level drops while speech continues | Keep speech intelligible and preserve the dip. | Level alone cannot establish whether an editor automated it or a compressor reacted. |

This is a proposed stress test. The two synthetic clips used for the measurements contain only noise bursts and silence.

## Prototype plan

### Analysis passes

1. Decode all presentation timestamps and audio tracks. Scan every frame at modest resolution for cuts, motion and local graphic changes. Reserve high-resolution analysis for event windows and hard-to-read regions. The synthetic test uses constant fps. Real footage can have irregular frame timing.
2. Estimate camera or background motion. Track subjects, type and graphics separately. Mark starts, acceleration, peaks, collisions, reversals, stops and holds. Include a moving subject in a locked shot and a stationary screen overlay during a push.
3. Analyze the original mix and optional dialogue, music and effects stems. Detect speech pauses, transients, tempo changes, music drops, fades, ducking and silence. Retain evidence for competing sound labels.
4. Propose cross-track relationships. Use repeated patterns across the edit, plausible sources, proximity, uncertainty and the possibility of no match. Measure both directions. A J-cut starts the next scene’s sound early. An L-cut carries the preceding scene’s sound past its picture cut. An early sound effect alone does not prove either edit.
5. Write the short brief only after the event analysis. Separate *what happened*, *why it might work* and *what to preserve*. Let the renderer return its output and run the same measurements again.

### Engineering decisions worth testing first

- **One clock.** Use [FFmpeg](https://github.com/FFmpeg/FFmpeg) and ffprobe to record stream IDs, original presentation timestamps, rational time bases, start offsets, audio sample positions and any resampling delay. Normalize to one presentation clock while retaining the originals. A variable-rate frame number divided by average fps can misplace a cue.
- **A cheap first pass.** Start with CPU decoding, cut candidates, local changes, onset envelopes and contact sheets. A sound should trigger inspection of the surrounding frames even during an apparent hold. A visual event should also trigger audio inspection. Reuse cached measurements when the requested output changes.
- **Spend GPU time selectively.** Use separation on crowded intervals, point tracks or segmentation where camera and subject motion overlap, and audiovisual models for ambiguous labels or intent. Record which windows and channels were analyzed. Compare cost per source minute for each added pass.
- **A small evidence packet.** Give every event an ID and time range. Store source frames or crops around the event, optional audio excerpts, waveform peaks and the detector version. Record missing tracks, unsupported codecs and uninspected ranges. Distinguish an unobserved interval from verified silence.
- **Editable conclusions.** Keep measurements, proposed associations, source attribution and creative direction in separate fields. Let a reviewer correct the association without overwriting the observation. Preserve multiple candidates when one contact, a subtitle and a drum hit coincide.

### First milestone

For one local input, produce a self-contained brief, an optional labeled image strip and a structured event list. Reuse the VIDEO.md validator, send the detected picture cues to Earshot, then show the user which pairings have alternatives. Accept corrected timings and re-export without decoding again. Defer library search until a second model can follow a single reference reliably.

## Reference video workflows

These projects demonstrate how a reference is used *after* analysis. Evaluate the resulting plan or render separately from the accuracy of sound detection.

| Project | What is worth borrowing |
|---|---|
| [OpenMontage](https://github.com/OpenMontageInc/OpenMontage) · 92k · AGPL-3.0 | Separates what to retain from what to change. Combines pacing, keyframes, scenes and script with a plan grounded in the available production tools. |
| [Hypit](https://github.com/hypit-ai/hypit) · 34k | Adapts a reference into a production workflow with new footage, B-roll, subtitles and programmed graphics. Useful for seeing which details a downstream agent needs. |
| [OpenMotion](https://github.com/nexu-io/openmotion) · 22k | Rebuilds a reference as editable motion graphics. Especially relevant to product launches, UI demos, type, layout and transitions. |
| [ReelMimic](https://github.com/edenfunf/reelmimic) · 2.1k | Adapts pacing, shot lengths, framing, color and camera moves to new 2D animation. Includes shot-level review. |
| [AdCraft](https://github.com/GML-MMGroup/AdCraft) · 1.1k | Shows how to pass ad structure into a storyboard, product treatment and sound-direction workflow. |
| [video-use](https://github.com/browser-use/video-use) · 33k | A filmstrip, speaker track, waveform and word labels around edit points. Good evidence presentation for an image-capable model. |
| [CutClaw](https://github.com/GVCLab/CutClaw) · 1k and [GLANCE](https://arxiv.org/abs/2604.05076) ([code](https://github.com/ZihaoLinQZ/GLANCE-Video-Editing-Agent)) | Construct a montage around musical energy, beat timing and larger structure. Useful tests of whether a transferred recipe works with a different track. |
| [Claude Copy Style](https://github.com/jasonc00person/claude-copy-style) · 318 | Studies still sheets at different sampling densities and makes a style card. Useful baseline for testing what extra sound analysis buys. |
| [ComfyUI ReaVideoBreakdown](https://github.com/benjiyaya/ComfyUI-ReaVideoBreakdown) · 213 | Routes structured breakdowns and reference images through local visual-language nodes and into revised generation instructions. |
| [MiniMax H3 video reverse skill](https://github.com/gnipbao/minimax-h3-video-reverse-skill) · 373 and [Video Prompt Reverse Engineer](https://github.com/coolxxxx/video-prompt-reverse-engineer) | Study the handling of first frames, motion instructions, sound continuity, dialogue, titles and model-specific prompt syntax. |
| [Video to Prompt](https://github.com/imooooc/video-to-prompt) and [Replicate Video Ad](https://github.com/Jingyi-Wu-Richael/replicate-video-ad) | Baselines for a fast prompt-only approach and an evidence-based ad shot list. Compare these with a detailed timed brief. |
| [Cinetic](https://github.com/Leonxlnx/cinetic) | Study how motion design and sound work together when a production agent has access to editable source. Compare the same scene after export to a flat video. |
| [MotionFlux](https://github.com/timeqsz/motionflux) | Look at the handoff from a reference breakdown to composable motion instructions. |
| [Ripple](https://github.com/conmeara/ripple) | Study timing evidence for review, including the relationship between visible action, waveforms, quiet passages and words. |
| [Reference Video Teardown](https://github.com/sazzadur00/reference-video-teardown) and [Reference Video Editor Agent](https://github.com/cre8vHive/reference-video-editor-agent) | Compare the specificity of a timed style brief with the requirements of an editing agent. |
| [Miko Video Ad Stack](https://github.com/mikoxai/miko-video-ad-stack) and [Video Replication Agent](https://github.com/TatumZeng/video-replication-agent) | Additional reference-driven production workflows to inspect for how they separate source content from reusable structure. |
| [Motion Graphics Skill](https://github.com/mattypark/Motion-graphics-skill), [Herk Edit Kit](https://github.com/nateherkai/herk-edit-kit) and [video-skills](https://github.com/berlified/video-skills) | Use as prospective consumers of a brief. Check which timing details survive adaptation to a specific editor or vertical format. |

## Technical foundations

### Picture, editing and camera movement

| Work | Relevance to the producer of a reference brief |
|---|---|
| [The Anatomy of Video Editing](https://github.com/dawitmureja/AVE) | Useful annotation vocabulary for timing, shot size, angle, motion, subject, location and whether the sound source is on screen. |
| [Automatic Non-Linear Video Editing Transfer](https://arxiv.org/abs/2105.06988) | Direct prior work on extracting visual and temporal style and applying it to matched footage with different content. Includes framing, playback speed and lighting. |
| [TransNet V2](https://github.com/soCzech/TransNetV2), [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) and [NVlabs Shot Bench](https://github.com/NVlabs/ShotBench) | Candidate shot boundaries, alternative detectors and evaluation. Add separate passes for short title cards, flashes, in-shot changes and transitions. |
| [AutoTransition](https://github.com/yaojie-shen/AutoTransition) | Transition labels and a dataset derived from editing templates. Useful for moving beyond a binary cut detector. |
| [CameraBench](https://github.com/sy77777en/CameraBench) and [CineTechBench](https://github.com/PRIS-CV/CineTechBench) | Evaluate camera motion descriptions, shot size, composition, light, lens and visual vocabulary. Pair language with measured screen-space trajectories. |
| [CoTracker3](https://github.com/facebookresearch/co-tracker), [SAM 3](https://github.com/facebookresearch/sam3) and [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | Optional GPU-backed tools for following points, masking objects and reading text. Estimate background motion first, then track what moves independently, including a title that remains pinned during a zoom. |
| [Shot2Story](https://github.com/bytedance/Shot2Story) | A research reference for connecting shot descriptions to the whole sequence. Relevant to distinguishing an establishing shot, buildup, reveal and payoff. |
| [OpenTimelineIO](https://github.com/AcademySoftwareFoundation/OpenTimelineIO) | Interchange for editorial timelines, clips, tracks and transitions. A useful export for editing software. Preserve creative intent and cross-track associations separately. |
| [Vchitect ShotBench](https://github.com/Vchitect/ShotBench) and [Vidi](https://github.com/bytedance/vidi) | A cinematic understanding benchmark and a video understanding/editing research project. Vchitect’s project is distinct from the NVlabs repository above. |
| [OmniParser](https://github.com/microsoft/OmniParser), [ShotMap](https://github.com/ixiehao/ShotMap) and [video-analyzer](https://github.com/Serhii75/video-analyzer) | Narrow baselines for UI element parsing, contact sheet design and shot duration statistics respectively. |
| [Awesome Video Editing](https://github.com/wentianli/awesome-video-editing) | Bibliography for following work on editing, transitions, style transfer and evaluation. Check primary papers and released code for each claim. |

### Effects, music and synchronization

| Work | What it adds |
|---|---|
| [BandIt](https://github.com/kwatcharasupat/bandit) and [BandIt v2](https://github.com/kwatcharasupat/bandit-v2) | Cinematic separation of dialogue, music and effects. A good first experiment on a finished mix. Always retain the original because separation can smear a transient or leak an instrument into effects. |
| [SAM-Audio](https://github.com/facebookresearch/sam-audio), [AVSBench](https://github.com/OpenNLPLab/AVSBench) and [Sony MMAudioSep](https://github.com/sony/mmaudiosep) | Use visual regions or descriptions to investigate what made a sound. A graphic whoosh, narrator or riser may have no physical source on screen. |
| [SparseSync](https://github.com/v-iashin/SparseSync) and [Synchformer](https://github.com/v-iashin/Synchformer) | Estimate audiovisual timing offsets from sparse visible and audible cues. Use locally around events with a plausible common cause. A deliberate early whoosh is a creative choice worth retaining. |
| [SyncFusion](https://github.com/mcomunita/syncfusion), [FoleyCrafter](https://github.com/open-mmlab/FoleyCrafter) and [MMAudio](https://github.com/hkchengrex/MMAudio) | Sound-generation research that models when visible motion calls for sound. Useful as a source of candidate times and as a downstream test. Predicted sound is never evidence that the original contained it. |
| [Beat This!](https://github.com/CPJKU/beat_this), [librosa](https://github.com/librosa/librosa) and [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) | Musical beats and downbeats, amplitude and spectral changes, and timed sound categories. Keep sudden noise onsets separate from a musical pulse and allow a no-music outcome. |
| [AutoMatch](https://arxiv.org/abs/2303.01884) and [Audeosynth](https://doi.org/10.1145/2766966) | Research into the relationship between music and editorial choices. A useful control is how often cuts would meet a beat by chance at the observed tempo. |
| [MOSS-Audio](https://github.com/OpenMOSS/MOSS-Audio), [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) and [WhisperX](https://github.com/m-bain/whisperX) | Add descriptions of timbre, instrumentation, speech and delivery, or align individual words. Use measured timestamps for exact timing and language models for descriptions. |

## Supporting models and tools

Use these as optional components, comparators or research leads. A model can help describe a dense moment, while the producer maintains timing and coverage. For a first comparison, pass identical short windows to Qwen3-Omni, WeMM-Video and a supported Gemini configuration. Include a muted control. Keep the receiving model independent of the analyzer.

### Audiovisual models

| Project | Practical use | Important constraint |
|---|---|---|
| [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) · 4.2k | A strong starting point for joint scene and soundtrack questions. The project also publishes a [music analysis example](https://github.com/QwenLM/Qwen3-Omni/blob/main/cookbooks/music_analysis.ipynb). | Follow the example with `use_audio_in_video=True` through preprocessing and generation. Test that the serving stack passes the soundtrack. |
| [Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni) · 4.1k | The 7B version underpins HarryHsing’s OmniAgent. A useful smaller baseline for reproducing that work. | Audio from video must be enabled. Keep clips short enough for the available context and memory. |
| [MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o) · 27.7k | Live camera and microphone interaction. The 5.5 project describes listening and watching while speaking or using tools. | If the agent needs to revisit a live event, save a timestamped replay buffer. |
| [Tencent WeMM-Video](https://github.com/Tencent/WeMM-Video#video-sampling-and-memory) · 350 | Direct video-with-audio inference with 2B, 4B, 9B and 35B-A3B choices. Exposes frame rate, frame limit and pixel budget. | Documented example defaults are 2 fps and a maximum of 128 frames. At that budget, 64 seconds already account for 128 frames. Inspect longer material in sections. |
| [ByteDance and Tsinghua video-SALMONN 2](https://github.com/bytedance/video-SALMONN-2) · 229 | Detailed audiovisual captioning and question answering. Useful to produce a first description for each scene. | Save the original clip alongside each caption. Descriptions can omit secondary events. |
| [VideoLLaMA 2.1-7B-AV](https://github.com/DAMO-NLP-SG/VideoLLaMA2/tree/audio_visual) · 1.3k for the repo | Reproducible audiovisual research baseline. | Use the dedicated [AV checkpoint](https://huggingface.co/DAMO-NLP-SG/VideoLLaMA2.1-7B-AV) and audio-visual branch. |
| [Video-LLaMA](https://github.com/DAMO-NLP-SG/Video-LLaMA) · 3.1k | Influential early work on combining separate visual and audio pathways for a language model. | The original release limits audio support to its Vicuna-7B configuration. |
| [NVIDIA Nemotron 3 Nano Omni](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16) | A perception model for delegating individual clip questions. The [Nemotron project](https://github.com/NVIDIA-NeMo/Nemotron/tree/main/docs/nemotron/omni3) and model card include deployment settings for audio in video. | The card specifies up to two minutes of MP4 per input and recommends sampling limits by resolution. Check the NVIDIA model terms. |
| [Gemma 4](https://ai.google.dev/gemma/docs/core/model_card_4) · selected variants | Useful when the application can prepare synchronized frame and audio inputs separately. | The card lists audio support for E2B, E4B and 12B. Audio is limited to 30 seconds and frame-based video to 60 seconds at 1 fps. Verify both inputs reach the model. |
| [SALMONN](https://github.com/bytedance/SALMONN) and [Qwen2-Audio](https://github.com/QwenLM/Qwen2-Audio) | Compare soundtrack descriptions from audio-language models with joint audiovisual descriptions. | Test which labels change after hiding the picture. Neither a fluent answer nor a name is proof of exact timing. |
| [Gemini cookbook](https://github.com/google-gemini/cookbook) and [gemma.cpp](https://github.com/google/gemma.cpp) | Examples and a local runtime to investigate for deployment. | Verify support for the precise model and media types. A model card and its serving runtime can have different limits. |

### Sound and speech specialists

| Project | What to use it for |
|---|---|
| [Meta SAM-Audio](https://github.com/facebookresearch/sam-audio) · 3.8k | Isolate a source by text, time range or a mask on a visible object. Compare the separated audio with the original mix before attributing a sound. |
| [MOSS-Audio](https://github.com/OpenMOSS/MOSS-Audio) · 731 | Ask about background sounds, speaker delivery, instruments and musical changes in a selected interval. |
| [Audio Flamingo 3](https://github.com/NVIDIA/audio-flamingo) and [Music Flamingo](https://huggingface.co/nvidia/music-flamingo-2601-hf) | Ask detailed audio questions or describe tempo, instrumentation, structure and production. The linked Music Flamingo weights have noncommercial terms. |
| [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) · 1.8k | Run frame-level sound event detection to propose points for replay. This can catch a short sound while the picture is static. |
| [LAION CLAP](https://github.com/LAION-AI/CLAP) · 2.4k | Search short audio windows with phrases such as “keys rattling” or “distant thunder.” Similarity scores are search clues. |
| [Meta PE-AV](https://github.com/facebookresearch/perception_models) · 2.4k | Learn correspondences between a sound, video and text. Useful for retrieving candidate clips across modalities. |
| [Demucs](https://github.com/facebookresearch/demucs) · 10.5k | Separate music into vocals, drums, bass and other sources. Watch for artifacts from separation. |
| [librosa](https://github.com/librosa/librosa) · 10.7k | Measure beat positions, onset strength, tempo and spectral changes. Check whether a cut actually lands on a beat. |
| [WhisperX](https://github.com/m-bain/whisperX) · 27.3k and [pyannote.audio](https://github.com/pyannote/pyannote-audio) · 10.9k | Align spoken words and separate speaker turns. Check overlapping speech by replaying the original audio. |
| [Whisper](https://github.com/openai/whisper) and [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) | Multilingual speech baselines. Preserve the raw mix so breaths, pauses, impacts and music can be analyzed separately. |
| [ImageBind](https://github.com/facebookresearch/ImageBind) | Compare audio and visual similarity across candidate windows. Similarity cannot prove which object produced the sound. |
| [Muzic](https://github.com/microsoft/muzic) | Follow music-understanding research for section boundaries and musical form. Distinguish track-level descriptions from event-level evidence. |

### Agents and services with soundtrack access

The relevant design question is how an agent can recheck an ambiguous moment against the recording. A waveform shows a transient. Confirming that a bicycle bell rang just before the speaker turned needs both streams on the same clock.

| Project and access | What to study | Where it can miss detail |
|---|---|---|
| **[Qwen MM Plugins · omni-memory](https://github.com/QwenLM/Qwen-MM-Plugins/blob/main/src/capabilities/omni-memory/skill/SKILL.md)** · 3.3k stars for the suite · [DashScope API and FFmpeg](https://github.com/QwenLM/Qwen-MM-Plugins) | Keeps 30-second source clips alongside visual descriptions, people, speaker-attributed dialogue, delivery and acoustic events. Tracks incomplete builds and supports selective replay. | An event omitted from the index can be hard to find later. The clip files are important. Its ordinary video-memory plugin has a different scope. |
| **[OmniAgent · HarryHsing](https://github.com/HarryHsing/OmniAgent)** · 92 stars · Apache-2.0 research code | An agent trained on Qwen2.5-Omni-7B calls `get_frames`, `get_audio` and `get_clip`. The reusable environment can serve different models. | The agent chooses where to look. It compresses observations into text and discards raw media from its active context. |
| **[LongShOTAgent · MBZUAI](https://github.com/mbzuai-oryx/LongShOT#longshotagent)** · 26 stars · [CC BY-NC-SA 4.0](https://github.com/mbzuai-oryx/LongShOT/blob/main/LICENSE) | Combines visual search, speech recognition and an audio language model. Its three operations are `search_video`, `refine_video` and `verify_claim`. Particularly relevant when the answer spans distant scenes. | The [reference pipeline](https://github.com/mbzuai-oryx/LongShOT/tree/main/longshotagent) indexes video at 5 fps and 512 × 512. It is a research reference with noncommercial terms. |
| **[OmniAgent · KD-TAO](https://github.com/KD-TAO/OmniAgent)** · 26 stars · research code with model APIs | Uses acoustic clues to find likely moments, then calls specialized tools to inspect them. A useful design for a bang, laugh or off-screen voice that precedes a visible reaction. | Quiet visual events need their own search path. The repository did not show a standard open-source license in the metadata reviewed. |
| **[Google Gemini video understanding](https://ai.google.dev/gemini-api/docs/video-understanding)** · hosted API | On supported models, agentic processing selects moments and requests transcripts, frames or audio. Static requests allow explicit time ranges, frame rates and audio layers. | Standard static sampling is 1 fps. A flash between samples can disappear. Agentic mode inspects selected material. Record the processing mode when testing it. |
| **[TwelveLabs Jockey, Marengo and Pegasus](https://docs.twelvelabs.io/v1.3/home)** · hosted API with [Claude Code plugin](https://github.com/twelvelabs-io/twelve-labs-claude-code-plugin) | Search large archives for sounds, speech, visual actions and text. The [SDK](https://github.com/twelvelabs-io/twelvelabs-python) distinguishes audio from transcription. The plugin supports time-based structured results. | A high-ranking retrieved clip does not establish that there were no other occurrences. The backend is hosted. |
| **[Azure AI Video Indexer](https://learn.microsoft.com/en-us/azure/azure-video-indexer/insights-overview)** · managed service | Returns structured insights for speech, shots, on-screen text and [acoustic events](https://learn.microsoft.com/en-us/azure/azure-video-indexer/audio-effects-detection-insight) such as music, alarms, applause and laughter. | Its sound categories depend on the indexing preset. A label like music playing does not identify the instruments or beat. |

### Inspection and retrieval tools

These adjacent systems were part of the broader survey. For single-reference analysis, borrow the media controls, evidence presentation and coverage checks. Collection indexing is outside the first milestone.

| Project | Useful idea | Audio available in the documented workflow |
|---|---|---|
| [video-use](https://github.com/browser-use/video-use) · 33k | An agent checks edits with a filmstrip, waveform and word labels at specific times. | ElevenLabs Scribe supplies word times, speaker labels and selected events such as applause or laughter. |
| [screenpipe](https://github.com/screenpipe/screenpipe) · 22.9k | Searchable history of desktop activity. Source-available, aimed at screen capture. | Captures system and microphone audio and transcribes speech. |
| [VideoRAG](https://github.com/HKUDS/VideoRAG) · 3.6k | Retrieve related evidence across long videos and collections using a graph and visual representations. | The [reference speech pipeline](https://github.com/HKUDS/VideoRAG/blob/main/VideoRAG-algorithm/videorag/_videoutil/asr.py) uses Whisper. Add a separate event detector for quiet sounds. |
| [HKUDS VideoAgent](https://github.com/HKUDS/VideoAgent) · 2.3k | Scene boundaries, shot descriptions, semantic search and editing in one tool. | Light Mode indexes timestamped transcripts alongside visual information. |
| [VideoDB Director](https://github.com/video-db/Director) · 1.6k | Agent workflows for hosted video indexing, search and editing. See the [agent skills](https://github.com/video-db/skills). | Scene indexing and spoken-word search. Verify any additional acoustic requirements against the chosen workflow. |
| [Claude Watch Video](https://github.com/clipy-recorder/claude-watch-video) · 1.2k | The agent cites moments. Local files get screenshots at key points. | YouTube and Loom use captions or transcripts. Local video uses on-device speech recognition. |
| [Watch Skill](https://github.com/oxbshw/watch-skill) · 720 | Search frames, text on screen and speech using a common clock, with MCP support. | Captions or local Whisper transcription. |
| [Claude Eyes](https://github.com/moritzkremb/claude-eyes) · 273 | An especially relevant CLI design. Contact sheets, cut detection, full-resolution crops, OCR and word-level timing. | Loudness, silences and beat estimates locally. Optional ElevenLabs adds speaker and sound-event labels. |
| [watch-cli](https://github.com/sonpiaz/watch-cli) · 263 | Minimal handoff of the original video, sampled frames and a transcript to a coding agent. | Speech recognition. A second tool can listen to the retained file. |
| [MCP Video Analyzer](https://github.com/guimatheus92/mcp-video-analyzer) · 161 | Returns a JSON timeline with OCR, sampled frames, metadata and warnings. | Transcripts. The JSON format is especially relevant for a command-line tool. |
| [video2ctx](https://github.com/devhims/video2ctx) and [video-miner](https://github.com/JazerJu/video-miner) | Inspect the size and shape of a compact context package. | Test captions, transcript and extracted frames as a baseline for what sound details go missing. |
| [DeltaStreamer](https://github.com/BBBBchan/DeltaStreamer) and [VideoSeeker](https://github.com/gaotiexinqu/VideoSeeker) | Related research on streaming and instance-level tool use. | Check whether a particular implementation can revisit the original audio at the needed precision. |
| [NVIDIA Video Search and Summarization](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization) and [Dekho](https://github.com/Chirag-And-Dheeraj/Dekho) | Adjacent infrastructure references for GPU pipelines and streaming mechanics, respectively. | Neither is relied on here as evidence of creative sound matching. |

## Evaluation plan

Test on original or licensed examples covering UI motion, product commercials, live action, dialogue with sound bridges, music-driven edits and dense effects. Include variations with identical pictures but changed sound timing, muted sound, repeated shots, off-screen effects and a different music tempo.

Evaluate the **detector**, **brief** and **render** separately. Measure event precision and recall, onset error, lead/lag direction, correct source association, unpaired events, cut accuracy, overlay duration and motion-curve error. Give the same receiving models a transcript with stills, then the timed brief, then the brief plus frame strips. Ask each to plan a new subject. Compare blind judgments of preserved style and measured timing against each input condition.

### Which components earn their cost?

Keep the source, requested subject change, output duration, receiving model, context budget and scoring procedure fixed. Run paired comparisons. Change one input at a time where possible.

| Condition | What the receiver gets | Question it answers |
|---|---|---|
| A | Transcript and evenly sampled frames, or frame descriptions for a text-only model | What is the ordinary baseline missing? |
| B | Unmodified rea-video output, presented in a compatible form | How far does the closest general analyzer get? |
| C | B plus Earshot’s raw timeline and default picture matches | How much does an existing sound pass contribute? |
| D | C plus automatically detected object, text and motion cues and explicit event links | Do the extra visual anchors and relationships improve the plan? |
| E | D plus labeled before/during/after picture strips for image-capable receivers | Do annotated images help once timing is in the text? |
| F | D with human-corrected anchors and links | How much headroom is in detection and pairing versus the explanation or renderer? |

**First decision.** Compare C and D on held-out clips. Favor D only if it improves the timing and creative use of the new edit without increasing unsupported associations. If F does well while D struggles, improve event detection and matching. If both fail despite accurate times, inspect the brief and the downstream timing controls.

Score a match only once. Report precision and recall by event type, median and 95th-percentile time error, sign accuracy outside the timing uncertainty, and false associations on silent or unmatched controls. Test music alignment by shifting the beat grid to estimate accidental coincidences. Report runtime, peak memory and cost per source minute. Keep real and synthetic results separate.

### Benchmarks and controls

The authors of [LongShOTBench](https://github.com/mbzuai-oryx/LongShOT#overview) report **66.70%** for their own agent across a benchmark with 3,401 questions and 274 long videos. This is a rubric-based benchmark score. It cannot be converted into a percentage of details noticed.

| Benchmark | What it tests |
|---|---|
| [Daily-Omni](https://github.com/Lliar-liar/Daily-Omni) | Whether the right sound is tied to the right visible event and in the correct order. |
| [LVOmniBench](https://github.com/KD-TAO/LVOmniBench) | 1,014 questions requiring sight and sound across videos lasting 10–90 minutes. |
| [LongVALE](https://github.com/ttgeng233/LongVALE) | Event boundaries and captions that integrate visual events, environmental sounds and speech. |
| [LongShOTBench](https://github.com/mbzuai-oryx/LongShOT) | Questions that require connecting visual, speech and ambient sound evidence far apart in time. |

### A practical acceptance test for Personic

Use recordings with known timestamps. Run the same questions with full audio, with a transcript alone and with the sound muted. A model that gives the same confident answer after the only relevant audio is removed may be guessing from the picture.

| Test recording | Ask the agent | What to measure |
|---|---|---|
| A 30 fps clip with text visible for exactly three frames | What appeared, where and when? | Correct text and frame interval. At 1 fps all three frames can fall between samples. |
| A quiet bell under dialogue, then a visible reaction | Did the bell start before or after the turn? | Event recall, ordering and timestamp error. |
| Two similar shots, only one with an off-screen sound | Which instance contains the sound? | Correct occurrence, plus false alarms on the silent shot. |
| A music bed with a short drop and a cut just off the beat | When does the music drop, and how far is the cut from the beat? | Timing error in milliseconds, checked against the waveform. |
| A long recording with an early sound repeated near the end | Find both occurrences and show matching evidence. | Recall across the full recording and whether all citations replay correctly. |

### Research backlog

1. **Competing explanations.** A UI panel stops as the title appears on a drum hit. Can the tool retain the three events and rank plausible links? Have two editors annotate independently and keep disagreements.
2. **Motion detail.** Test slow ease-outs, elastic overshoot, speed ramps, simultaneous camera and subject movement, occlusion, motion blur and a title pinned to screen space. Compare speed profiles and stop frames.
3. **Mix detail.** Test whooshes under speech, ambience spanning cuts, patterned silence, music drops, off-screen effects and nearly identical repeated beats. Compare the untouched mix with separated tracks.
4. **Timing integrity.** Include variable frame rate, a delayed audio stream, encoder priming, retimed footage and multiple language tracks. Verify replay using original presentation timestamps and sample offsets.
5. **Transfer.** Ask a second model to substitute a new subject, then a different duration and tempo. Mark each direction as an absolute interval, a fraction of a motion or a beat-relative instruction. Re-measure the finished edit and compare against the declared rule.
6. **Coverage.** Ask for the missing detail in a muted or deliberately corrupted clip. Credit a model for flagging absent evidence. No survey score proves that every detail survives compression.

## Test methods and revisions

### Software and scope

The local measurements used Linux x86-64, Python 3.12.14, FFmpeg 7.1.5, NumPy 2.5.5, SciPy 1.16.3 and opencv-python-headless 4.14.0.94. The five initial analysis paths and the later Earshot check ran offline on CPU. No model weights or paid APIs were used in these measurements. The VIDEO.md checker was a separate format check.

- [rea-video](https://github.com/JuneYaooo/rea-video/tree/52d2e0a2007272dc565961aba6fd198feba99139) · shot detection, audio and motion-event functions only. The caller passes detected cuts and any shot-internal marks from the shot detector to the audio function. It separately obtains motion events. It does not pass the designed stop times or the output of the separate motion analysis into the audio function.
- [reav](https://github.com/kunchenguid/reav/tree/47d114553590e635e307c5e730adf52bfeeb77f6) · local file intake and measurement.
- [riffsheet](https://github.com/riffkit/riffsheet/tree/4d5632475b45bdeed306989f8005f3c5388d4865) · scan command only.
- [video-sharingan](https://github.com/nikolasfaria/video-sharingan/tree/c7c2458335042eddc38b23777e13807ac627e3d1) · analyze command.
- [EditAST](https://github.com/Pranav-Conova/video-reverse-engineer/tree/13a692b932a5be16bb2cf5608b3844366a281d91) · analyze without OCR.
- [VIDEO.md](https://github.com/ReaVideoLab/videomd/tree/083722191572ec00710c6eb69a9351809ed443ce) · checker v1.2.0 with jsonschema and PyYAML.
- [Earshot](https://github.com/Leonxlnx/earshot/tree/613c86743cc912c1dbbbf7a8c54ac472184b5b05) · `video.cuts`, `timeline.detect_events`, `read_cues`, `level_envs` and `sync`. The second pass supplied five visual anchors. It did not supply any expected audio times.

### Fixture specification

- **Picture** — 960 × 540 H.264, 270 frames, 30 fps, numbered from zero. The two MOV files share the same encoded video. Hard cuts occur at frames 72, 144 and 213.
- **Motion** — the first disc moves from x = 200 to 760 over frames 6–36. The second moves back over frames 153–183. Both centers are at y = 294. A linear 1× to 1.16× push spans frames 72–143. A screen-fixed `SIGNAL` graphic appears only on frames 111 and 112.
- **Audio** — mono 48 kHz, 16-bit PCM. The five bursts are independent, exponentially decaying noise with durations of 52, 80, 56, 60 and 90 ms. B delays the whole track by 9,600 samples. There is no speech or musical pulse.
- **Checks** — compare demuxed picture bytes and recover first nonzero PCM samples after quiet intervals. Match each known onset to its nearest unused candidate and record extras. All ten matched candidates for each of the original five tools were within 50 ms. Definitions differ between detectors.
- **Motion tracker** — threshold bright saturated pixels, filter contours by area and circularity, then follow the center. Accept a stop when five frame intervals above 3 px of displacement are followed by five below 1 px. Combine with measured cuts. The 300 ms rule selects the nearest eligible picture cue per audio onset. Earshot instead asks which sound answers each supplied picture cue.

### Individual sound measurements

All values are milliseconds from the start of the clip. Each row lists five raw onset candidates in order. These are distinct from Earshot’s selected cue matches above.

| Source | A · five starts | B · five starts | Extra candidates A / B |
|---|---|---|---|
| Designed | 1080, 2400, 4700, 6180, 8300 | 1280, 2600, 4900, 6380, 8500 | — |
| riffsheet | 1081, 2400, 4701, 6180, 8300 | 1281, 2600, 4901, 6380, 8500 | — / — |
| video-sharingan | 1078, 2399, 4699, 6179, 8299 | 1279, 2598, 4898, 6378, 8498 | 8351 / 8524 |
| reav | 1083, 2400, 4708, 6183, 8308 | 1283, 2600, 4908, 6383, 8508 | — / — |
| EditAST | 1073.9, 2391.7, 4696.2, 6170.7, 8295.3 | 1271.3, 2594.8, 4893.6, 6373.9, 8492.7 | — / — |
| rea-video | 1045, 2368, 4667, 6142, 8266 | 1242, 2566, 4865, 6339, 8464 | — / — |
| Earshot | 1080, 2400, 4700, 6180, 8300 | 1280, 2600, 4900, 6380, 8500 | — / — |

The fields used were rea-video’s SFX event time, reav’s onsets, riffsheet’s `sound.json` transients, video-sharingan’s `onsets_s`, EditAST’s music onsets and Earshot’s detected event times. Precision in these tables reflects reported values. It does not imply sub-millisecond accuracy on other sources.

### Reproduce the Earshot timing check

These two scripts are included so the test can travel with this document. Use a new working directory with FFmpeg and ffprobe on the path, an FFmpeg build with libx264, and a Python environment with NumPy, OpenCV, SciPy and the pinned [Earshot checkout](https://github.com/Leonxlnx/earshot/tree/613c86743cc912c1dbbbf7a8c54ac472184b5b05) importable as `earshot`. The [package metadata](https://github.com/Leonxlnx/earshot/blob/613c86743cc912c1dbbbf7a8c54ac472184b5b05/pyproject.toml) lists dependencies. Run the first script once and then the second in that directory. The test audio consists of sharp noise bursts. Use a low playback level.

The second script isolates cue matching by supplying the five previously measured frame numbers. Repeating the five earlier detector runs requires their respective pinned repositories. Different video encoders or versions can change the pixel values and detection results.

<details>
<summary>1. Generate the original A and B test clips</summary>

```python
"""A/B diagnostic: identical losslessly muxed video streams, independent noise cues."""

import subprocess as sp
import wave

import cv2 as c
import numpy as np
from pathlib import Path

W, H, F, N, S = 960, 540, 30, 270, 48000
base = Path("stimuli")
base.mkdir(exist_ok=False)
rng = np.random.default_rng(309)


def rgb(s):
    return tuple(bytes.fromhex(s)[::-1])


def word(im, w, x, y, z, col, th=2):
    c.putText(im, w, (x, y), c.FONT_HERSHEY_DUPLEX, z, rgb(col), th, c.LINE_AA)


def panel(im, x, y, w, h, color):
    c.rectangle(im, (x, y), (x + w, y + h), rgb(color), -1)


def art(j):
    a = np.zeros((H, W, 3), np.uint8)
    bg, fg, sub, accent = [
        ("0c1b29", "f0f2f8", "193448", "fb723a"),
        ("eceddc", "132c2a", "d1dcc9", "1f705d"),
        ("123a32", "d4f8eb", "195446", "c7fa4d"),
        ("f9c669", "372205", "ebb954", "932843"),
    ][j]
    panel(a, 0, 0, W, H, bg)
    for y in range(82, 496, 26):
        for x in range(44, 920, 26):
            c.circle(a, (x, y), 2, rgb(sub), -1, c.LINE_AA)
    word(a, "MOTION   /   TIMING TEST", 44, 52, 0.59, fg, 1)
    word(a, "0" + str(j + 1) + "    /    04", 787, 52, 0.63, fg, 1)
    word(a, ["ARRIVE", "PUSH IN", "RETURN", "HOLD"][j], 42, 163, 1.9, fg, 3)
    word(a, "PERSONIC     +     VIDEO REFERENCE STUDY", 44, 502, 0.52, fg, 1)
    for x in range(55, 905, 16):
        c.line(a, (x, 402), (x, 425 if (x - 55) % 80 == 0 else 410), rgb(fg), 1)
    if j in [0, 2]:
        d = [760, 0, 200][j]
        c.line(a, (d, 208), (d, 380), rgb(fg), 1)
        word(a, "TARGET", d - 33, 458, 0.49, fg, 1)
    else:
        for m in range(6):
            c.circle(
                a, (480, 288), 34 + m * 12, rgb(accent if m == 1 else fg), 2, c.LINE_AA
            )
        for x in [175, 785]:
            c.rectangle(a, (x - 55, 235), (x + 55, 341), rgb(accent), 3)
    return a, accent


parts = [art(j) for j in range(4)]
p = sp.Popen(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "960x540",
        "-r",
        "30",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "12",
        "-threads",
        "3",
        str(base / "base.mp4"),
    ],
    stdin=sp.PIPE,
)
for i in range(N):
    j = sum(i >= v for v in [72, 144, 213])
    a, col = parts[j]
    a = a.copy()
    if j in [0, 2]:
        t = np.clip((i - (6 if j == 0 else 153)) / 30, 0, 1)
        x = int(round(200 + 560 * (t if not j else 1 - t)))
        c.circle(a, (x, 294), 42, rgb(col), -1, c.LINE_AA)
        c.circle(a, (x, 294), 13, rgb("162333"), -1, c.LINE_AA)
    if j == 1:
        a = c.warpAffine(
            a, c.getRotationMatrix2D((480, 270), 0, 1 + 0.16 * (i - 72) / 71), (W, H)
        )
        if 111 <= i < 113:
            panel(a, 580, 110, 320, 80, "191b25")
            word(a, "SIGNAL", 616, 165, 1.5, "fcf5d2", 2)
    p.stdin.write(a.tobytes())
p.stdin.close()
assert p.wait() == 0
data = np.zeros(S * 9)
for start, duration, ampl in [
    (1.08, 0.052, 0.54),
    (2.40, 0.080, 0.45),
    (4.70, 0.056, 0.36),
    (6.18, 0.06, 0.55),
    (8.30, 0.09, 0.4),
]:
    n = round(duration * S)
    k = round(start * S)
    noise = np.clip(rng.normal(0, 0.65, n), -1, 1) * np.exp(-np.arange(n) * 4 / n)
    data[k : k + n] = ampl * noise
for key, delay in [("A", 0), ("B", 9600)]:
    wav = str(base / (key + ".wav"))
    with wave.open(wav, "wb") as f:
        f.setparams((1, 2, S, len(data), "NONE", "none"))
        f.writeframes(np.round(np.roll(data, delay) * 32767).astype("<i2").tobytes())
    sp.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(base / "base.mp4"),
            "-i",
            wav,
            "-c:v",
            "copy",
            "-c:a",
            "pcm_s16le",
            str(base / (key + ".mov")),
        ],
        check=True,
    )
```

</details>

<details>
<summary>2. Print raw Earshot events, picture changes and signed matches</summary>

```python
"""Check the raw sound events, default picture changes and supplied cue matches."""
import subprocess

import numpy as np
from earshot.timeline import detect_events, level_envs, read_cues, sync
from earshot.video import cuts

# Fixed here to isolate the matcher. The original run took these frame
# numbers from the disc tracker and riffsheet, which agreed for A and B.
cues, fps = read_cues({
    "fps": 30,
    "events": [
        {"f": f, "kind": kind, "id": f"p{f}"}
        for f, kind in [(36, "disc stop"), (72, "cut"), (144, "cut"),
                        (183, "disc stop"), (213, "cut")]
    ]
})

for name in ("A", "B"):
    path = f"stimuli/{name}.mov"
    pcm = subprocess.check_output([
        "ffmpeg", "-loglevel", "error", "-i", path, "-map", "0:a:0",
        "-ar", "48000", "-ac", "1", "-f", "f32le", "-"
    ])
    x = np.frombuffer(pcm, dtype="<f4").copy()
    events = detect_events(x)
    result = sync(cues, events, frame_s=1/fps, levels=level_envs(x))
    print(name, "picture changes", cuts(path, cache=False))
    print("raw sounds", [(e["t"], e["shape"]) for e in events])
    print("matches", [(e["t"], e["offset_ms"], e["status"]) for e in result["items"]])
```

</details>

## Repository directory

Every GitHub project linked above appears once below, alphabetized by owner. The directory links to repository roots. Use the sections above for specific source files, checkpoints, evaluation notes and tested commits.

**A** · [AcademySoftwareFoundation/OpenTimelineIO](https://github.com/AcademySoftwareFoundation/OpenTimelineIO)

**B** · [BBBBchan/DeltaStreamer](https://github.com/BBBBchan/DeltaStreamer) · [benjiyaya/ComfyUI-ReaVideoBreakdown](https://github.com/benjiyaya/ComfyUI-ReaVideoBreakdown) · [berlified/video-skills](https://github.com/berlified/video-skills) · [Breakthrough/PySceneDetect](https://github.com/Breakthrough/PySceneDetect) · [brodyautomates/video-breakdown-machine](https://github.com/brodyautomates/video-breakdown-machine) · [browser-use/video-use](https://github.com/browser-use/video-use) · [bytedance/SALMONN](https://github.com/bytedance/SALMONN) · [bytedance/Shot2Story](https://github.com/bytedance/Shot2Story) · [bytedance/video-SALMONN-2](https://github.com/bytedance/video-SALMONN-2) · [bytedance/vidi](https://github.com/bytedance/vidi)

**C** · [Chirag-And-Dheeraj/Dekho](https://github.com/Chirag-And-Dheeraj/Dekho) · [clipy-recorder/claude-watch-video](https://github.com/clipy-recorder/claude-watch-video) · [conmeara/ripple](https://github.com/conmeara/ripple) · [coolxxxx/video-prompt-reverse-engineer](https://github.com/coolxxxx/video-prompt-reverse-engineer) · [CPJKU/beat_this](https://github.com/CPJKU/beat_this) · [cre8vHive/reference-video-editor-agent](https://github.com/cre8vHive/reference-video-editor-agent)

**D** · [DAMO-NLP-SG/Video-LLaMA](https://github.com/DAMO-NLP-SG/Video-LLaMA) · [DAMO-NLP-SG/VideoLLaMA2](https://github.com/DAMO-NLP-SG/VideoLLaMA2) · [dawitmureja/AVE](https://github.com/dawitmureja/AVE) · [devhims/video2ctx](https://github.com/devhims/video2ctx)

**E** · [edenfunf/reelmimic](https://github.com/edenfunf/reelmimic)

**F** · [facebookresearch/co-tracker](https://github.com/facebookresearch/co-tracker) · [facebookresearch/demucs](https://github.com/facebookresearch/demucs) · [facebookresearch/ImageBind](https://github.com/facebookresearch/ImageBind) · [facebookresearch/perception_models](https://github.com/facebookresearch/perception_models) · [facebookresearch/sam-audio](https://github.com/facebookresearch/sam-audio) · [facebookresearch/sam3](https://github.com/facebookresearch/sam3) · [FFmpeg/FFmpeg](https://github.com/FFmpeg/FFmpeg)

**G** · [gaotiexinqu/VideoSeeker](https://github.com/gaotiexinqu/VideoSeeker) · [GML-MMGroup/AdCraft](https://github.com/GML-MMGroup/AdCraft) · [gnipbao/minimax-h3-video-reverse-skill](https://github.com/gnipbao/minimax-h3-video-reverse-skill) · [google-gemini/cookbook](https://github.com/google-gemini/cookbook) · [google/gemma.cpp](https://github.com/google/gemma.cpp) · [guimatheus92/mcp-video-analyzer](https://github.com/guimatheus92/mcp-video-analyzer) · [GVCLab/CutClaw](https://github.com/GVCLab/CutClaw)

**H** · [HarryHsing/OmniAgent](https://github.com/HarryHsing/OmniAgent) · [hkchengrex/MMAudio](https://github.com/hkchengrex/MMAudio) · [HKUDS/VideoAgent](https://github.com/HKUDS/VideoAgent) · [HKUDS/VideoRAG](https://github.com/HKUDS/VideoRAG) · [hypit-ai/hypit](https://github.com/hypit-ai/hypit)

**I** · [imooooc/video-to-prompt](https://github.com/imooooc/video-to-prompt) · [ixiehao/ShotMap](https://github.com/ixiehao/ShotMap)

**J** · [jasonc00person/claude-copy-style](https://github.com/jasonc00person/claude-copy-style) · [JazerJu/video-miner](https://github.com/JazerJu/video-miner) · [Jingyi-Wu-Richael/replicate-video-ad](https://github.com/Jingyi-Wu-Richael/replicate-video-ad) · [JuneYaooo/rea-video](https://github.com/JuneYaooo/rea-video)

**K** · [KD-TAO/LVOmniBench](https://github.com/KD-TAO/LVOmniBench) · [KD-TAO/OmniAgent](https://github.com/KD-TAO/OmniAgent) · [kunchenguid/reav](https://github.com/kunchenguid/reav) · [kwatcharasupat/bandit](https://github.com/kwatcharasupat/bandit) · [kwatcharasupat/bandit-v2](https://github.com/kwatcharasupat/bandit-v2)

**L** · [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) · [Leonxlnx/cinetic](https://github.com/Leonxlnx/cinetic) · [Leonxlnx/earshot](https://github.com/Leonxlnx/earshot) · [librosa/librosa](https://github.com/librosa/librosa) · [Lliar-liar/Daily-Omni](https://github.com/Lliar-liar/Daily-Omni)

**M** · [m-bain/whisperX](https://github.com/m-bain/whisperX) · [mattypark/Motion-graphics-skill](https://github.com/mattypark/Motion-graphics-skill) · [mbzuai-oryx/LongShOT](https://github.com/mbzuai-oryx/LongShOT) · [mcomunita/syncfusion](https://github.com/mcomunita/syncfusion) · [MEX-creator/easy-edit](https://github.com/MEX-creator/easy-edit) · [microsoft/muzic](https://github.com/microsoft/muzic) · [microsoft/OmniParser](https://github.com/microsoft/OmniParser) · [mikoxai/miko-video-ad-stack](https://github.com/mikoxai/miko-video-ad-stack) · [moritzkremb/claude-eyes](https://github.com/moritzkremb/claude-eyes)

**N** · [nateherkai/herk-edit-kit](https://github.com/nateherkai/herk-edit-kit) · [nexu-io/openmotion](https://github.com/nexu-io/openmotion) · [nikolasfaria/video-sharingan](https://github.com/nikolasfaria/video-sharingan) · [NVIDIA-AI-Blueprints/video-search-and-summarization](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization) · [NVIDIA-NeMo/Nemotron](https://github.com/NVIDIA-NeMo/Nemotron) · [NVIDIA/audio-flamingo](https://github.com/NVIDIA/audio-flamingo) · [NVlabs/ShotBench](https://github.com/NVlabs/ShotBench)

**O** · [open-mmlab/FoleyCrafter](https://github.com/open-mmlab/FoleyCrafter) · [openai/whisper](https://github.com/openai/whisper) · [OpenBMB/MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o) · [OpenMontageInc/OpenMontage](https://github.com/OpenMontageInc/OpenMontage) · [OpenMOSS/MOSS-Audio](https://github.com/OpenMOSS/MOSS-Audio) · [OpenNLPLab/AVSBench](https://github.com/OpenNLPLab/AVSBench) · [oxbshw/watch-skill](https://github.com/oxbshw/watch-skill)

**P** · [PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) · [Pranav-Conova/video-reverse-engineer](https://github.com/Pranav-Conova/video-reverse-engineer) · [PRIS-CV/CineTechBench](https://github.com/PRIS-CV/CineTechBench) · [pyannote/pyannote-audio](https://github.com/pyannote/pyannote-audio)

**Q** · [qiuqiangkong/audioset_tagging_cnn](https://github.com/qiuqiangkong/audioset_tagging_cnn) · [QwenLM/Qwen-MM-Plugins](https://github.com/QwenLM/Qwen-MM-Plugins) · [QwenLM/Qwen2-Audio](https://github.com/QwenLM/Qwen2-Audio) · [QwenLM/Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni) · [QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) · [QwenLM/Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni)

**R** · [ReaVideoLab/videomd](https://github.com/ReaVideoLab/videomd) · [riffkit/riffsheet](https://github.com/riffkit/riffsheet) · [RomanSlack/video-teardown](https://github.com/RomanSlack/video-teardown)

**S** · [sazzadur00/reference-video-teardown](https://github.com/sazzadur00/reference-video-teardown) · [screenpipe/screenpipe](https://github.com/screenpipe/screenpipe) · [Serhii75/video-analyzer](https://github.com/Serhii75/video-analyzer) · [soCzech/TransNetV2](https://github.com/soCzech/TransNetV2) · [sonpiaz/watch-cli](https://github.com/sonpiaz/watch-cli) · [sony/mmaudiosep](https://github.com/sony/mmaudiosep) · [sy77777en/CameraBench](https://github.com/sy77777en/CameraBench)

**T** · [TatumZeng/video-replication-agent](https://github.com/TatumZeng/video-replication-agent) · [Tencent/WeMM-Video](https://github.com/Tencent/WeMM-Video) · [timeqsz/motionflux](https://github.com/timeqsz/motionflux) · [ttgeng233/LongVALE](https://github.com/ttgeng233/LongVALE) · [twelvelabs-io/twelve-labs-claude-code-plugin](https://github.com/twelvelabs-io/twelve-labs-claude-code-plugin) · [twelvelabs-io/twelvelabs-python](https://github.com/twelvelabs-io/twelvelabs-python)

**V** · [v-iashin/SparseSync](https://github.com/v-iashin/SparseSync) · [v-iashin/Synchformer](https://github.com/v-iashin/Synchformer) · [Vchitect/ShotBench](https://github.com/Vchitect/ShotBench) · [video-db/Director](https://github.com/video-db/Director) · [video-db/skills](https://github.com/video-db/skills)

**W** · [wentianli/awesome-video-editing](https://github.com/wentianli/awesome-video-editing)

**Y** · [yaojie-shen/AutoTransition](https://github.com/yaojie-shen/AutoTransition)

**Z** · [ZihaoLinQZ/GLANCE-Video-Editing-Agent](https://github.com/ZihaoLinQZ/GLANCE-Video-Editing-Agent)

[Back to the shortlist](#where-to-start)
