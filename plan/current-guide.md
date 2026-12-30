# How AI sees and hears video: full research

Research date: 30 December 2026. Part 1 is the guide. Parts 2 to 14 are the full research notes behind it, with every source linked. Section numbers inside a part refer to that part.

- Part 1: The guide
- Part 2: Models that take video directly: what they really receive
- Part 3: How well AI perceives video: benchmark evidence
- Part 4: Agents that investigate a video
- Part 5: Tools that measure what is in a video
- Part 6: Rebuild, render, compare, correct
- Part 7: Newer model designs and training methods
- Part 8: From pixels to understanding
- Part 9: What a video file contains, and how reading it goes wrong
- Part 10: How AI hears and understands voice
- Part 11: How AI hears music and sound effects
- Part 12: Joining sound and picture
- Part 13: How editors break a video down
- Part 14: A blind test of Claude Opus 5.6 on video

---

# Part 1: The guide

## The whole journey, step by step

Between the video file and the answer there are six steps. Each one throws something away, and what is lost early can never be recovered later.

```mermaid
flowchart TD
  F["Video file: pictures and sound, compressed"] --> A["A few chosen frames: still pictures, cut into tiles of 28 by 28 pixels. The only part Claude really looks at"]
  F --> P["Picture, measured by code: cuts, motion curves, camera, captions, colours, layout, each with an exact time"]
  F --> S["Sound, measured by code: words, pitch, pauses, beats, effects, loudness, each with an exact time"]
  P --> T["One shared timeline: every event on one clock, with the gaps already worked out"]
  S --> T
  A --> C["Claude looks at the frames, reads the timeline and reasons: what happens, in what order, which choices repeat, and why they work"]
  T --> C
  C --> R["Rebuild it, measure the copy, compare: the only proof that it understood"]
  R -->|look closer where it differs| A
```

| Step | What happens | Who does it | What can be lost |
| --- | --- | --- | --- |
| 1. Open the file | The compressed video is turned back into pictures and sound | A tool such as ffmpeg | True frame times, true colours, the first moments of sound |
| 2. Choose frames | A few frames are kept out of hundreds | The agent or a script | Everything between the chosen frames |
| 3. Measure | Code finds exact times, positions and levels | Specialist tools | Anything nobody thought to measure |
| 4. Turn into tokens | Frames become tiles, sound becomes words and numbers | The model's input stage | Small text, fine movement, tone of voice |
| 5. Reason | The model links events and explains them | Claude | Honesty, if it fills gaps with habit |
| 6. Prove | The result is rebuilt and compared | Code and model together | Nothing, but it takes time |

Models that accept a whole video, such as Gemini, do steps 1, 2 and 4 for you. You give up control over them in return.

The rest of this guide goes through these steps in order.

## What a video file really is

A video file is not a stack of pictures. It is a box holding a compressed picture track, a compressed sound track, and a table of times.

### The box and the language

- **The box** is the file type: MP4, MOV, MKV or WebM. It says where things are and when they play.
- **The codec** is how the picture is squeezed: H.264, HEVC, VP9 or AV1. The file name does not tell you which one is inside.

Raw phone video at 1080x1920 and 30 fps would need 746 megabits every second. A reel arrives at perhaps 3. More than 99% has been thrown away before any AI sees it.

### Most frames are not pictures

| Kind | What it holds | Size in one test clip |
| --- | --- | --- |
| I, a key frame | A complete picture | 1,440 bytes |
| P | "Take the earlier picture and change this" | 229 bytes |
| B | "Take the pictures before and after and change this" | 196 bytes |

A B frame needs a later frame first. So the file stores frames out of order, and the player sorts them. In a test clip the stored order began 0, 4, 2, 1, 3.

**Useful side effect:** the encoder often starts a new key frame when the picture changes completely. A key frame that breaks the regular rhythm is a free hint that there is a cut.

### Time is the part people get wrong

Every frame carries its own display time. Trust that, never "frame number divided by frame rate".

- **Phones change speed.** An iPhone can [drop to 24 fps in low light](https://support.apple.com/guide/iphone/change-video-recording-settings-iphc1827d32f/ios) on its own. On a test clip like that, the simple sum was wrong by up to 232 ms, or 7 frames.
- **30 is often not 30.** The rate 29.97 is really 30,000 divided by 1,001. Treat it as 30 and you are one frame out after 33 seconds.
- **Repeated frames hide.** A 24 fps edit saved at 30 fps repeats one frame in five. A motion curve measured on it shows a false stop six times a second.

### Sound can start at a different moment

Sound encoders add a few silent milliseconds at the start. The file is supposed to say how many to skip. When it does not, picture and sound drift apart by 20 to 45 ms, and nothing warns you.

There is a worse trap. If the sound starts half a second into the video, a plain extraction drops that silence. Every beat and word then lands half a second early.

### Colour has several recipes

Video stores brightness and colour separately, using one of several formulas. Read it with the wrong formula and the colours shift, while greys stay perfect, so nobody notices.

I checked this here. A red of 220, 40, 40 came back as 221, 39, 40 from ffmpeg. The installed Windows version of OpenCV, a very common tool, gave 206, 20, 42.

HDR phone video is a bigger case. Read as normal video it looks grey and dull, and white comes out as 189 instead of 255.

### What platforms do to an upload

- **They re-encode it.** Meta makes [many versions of every upload](https://engineering.fb.com/2023/02/21/video-engineering/av1-codec-facebook-instagram-reels/), at different sizes and qualities.
- **They may remove the music.** A Reel saved in the app with licensed music can have [no sound at all](https://www.engadget.com/instagram-makes-public-reels-downloadable-for-everyone-120638475.html). Check before reporting "no music".
- **They add marks.** Logos and account names sit on top and never move across cuts.

| What was measured | Survives normal compression? |
| --- | --- |
| Cut times | Yes |
| Position of a large object | Yes, to a fraction of a pixel |
| Speed at the slow end of a move | Not well |
| Soft gradients | About half the steps are lost |
| Film grain | No |
| Thin coloured text | Damaged even before compression, because colour is stored at half size |

## How a picture becomes something a model can read

Claude never receives "the picture". It receives a grid of small square tiles, and each tile becomes one token, the same unit it uses for pieces of words.

### The tiles

[Claude's tile is 28 x 28 pixels](https://platform.claude.com/docs/en/build-with-claude/vision). To count the tokens, divide the width and the height by 28, round each up, and multiply.

**Worked example.** A phone video frame is 1080 x 1920. That is 39 tiles across and 69 down, so 2,691 tokens, or about 1.1 cents on Opus 5.6.

| Frame sent at | Tokens | 30 frames | 900 frames (30 s, every frame) | Smallest font you can still read |
| --- | --- | --- | --- | --- |
| 1080 x 1920 | 2,691 | $0.32 | $9.69 | About 6 px |
| 720 x 1280 | 1,196 | $0.14 | $4.31 | About 9 px |
| 540 x 960 | 700 | $0.08 | $2.52 | About 12 px |
| 360 x 640 | 299 | $0.04 | $1.08 | About 18 px |
| 270 x 480, one cell of a 4 x 4 sheet | 180 | $0.02 | $0.65 | About 24 px |

The font sizes are measured in the original frame and assume clean text. Allow double for real footage. 900 full-size frames break two limits at once: 600 images per request, and 1 million tokens.

### What happens to each tile

Anthropic has not published how Claude does this inside. Models that do publish their design work like this.

1. **Cut.** The picture is split into patches. In the open model [Qwen2-VL](https://arxiv.org/abs/2409.12191) they are 14 pixels wide.
2. **Describe.** Each patch becomes a long list of numbers. Those numbers capture edges, colours and bits of letters.
3. **Place.** The patch is stamped with its row and column. Without this the model would have a pile of tiles and no layout.
4. **Compare.** Every patch looks at other patches and pulls in what matters. This is called attention. It is how separate squares become an eye, in a face, on a poster.
5. **Squeeze.** Neighbouring patches are merged, often four into one, to save cost.
6. **Translate.** A small adapter turns the result into something the language part can read as if it were words.

Each squeeze can lose detail. One study found that 40% to 60% of a picture's closest matches changed after the [adapter step](https://arxiv.org/abs/2509.11986).

### Why small things disappear

A common claim says a model cannot see anything smaller than its tile. That is wrong. One Claude tile holds 2,352 colour values, which is room for several letters.

The real cause is shrinking before the model looks. A [November 2026 study](https://arxiv.org/abs/2611.22709) found that Haiku 5.5 and Sonnet 5.5 could read capitals 4 to 5 pixels tall about half the time, when the image was not shrunk.

- **What shrinks a picture:** Claude scales down anything over 2,576 pixels on the long side or over 4,784 tokens. It does this silently.
- **What a contact sheet does:** it saves on image count and makes comparison easy. Each frame inside it gets smaller, so small text is the first thing to go.
- **The fix:** crop the part you care about and send that at full size. In [Anthropic's own example](https://platform.claude.com/cookbook/multimodal-crop-tool), two chart lines 8 pixels apart were misread in 36 of 40 tries. With a zoom tool it was right 40 out of 40.

### How several frames are kept in order

| Method | Plain meaning | Who uses it | Downside |
| --- | --- | --- | --- |
| Separate images | Each frame is read alone, then lined up in order | What Claude's public interface offers | Small changes can fade before anything compares them |
| Paired frames | Two or more frames are merged into one set of tiles | [Qwen2-VL](https://arxiv.org/abs/2409.12191), [Kimi K2.5](https://arxiv.org/abs/2602.02276) | A cut inside a pair gets blended |
| Time in the position stamp | Each tile is stamped with time, row and column | [Qwen2.5-VL](https://arxiv.org/abs/2502.13923) | Hard to train for long videos |
| Time written as text | A label such as "3.0 seconds" sits before each frame | [Qwen3-VL](https://arxiv.org/abs/2511.21631) | Slightly more tokens |

**For Claude, always write the time.** It does not receive any file data with an image, so a frame carries no time of its own. "Frame 12, t = 0.40 s" is the only way it learns when something happened.

### How it works out that something moved

A flip-book has no movement in it, only drawings. A model has to find the ball on page one, find it on page two, compare the two places, and only then say "it moved right".

Researchers can test each stage by checking whether the answer is present in the model's inner numbers. These results come from open models, not from Claude.

| Kind of movement | Present in the vision part? | Correct in the final answer? | What went wrong |
| --- | --- | --- | --- |
| [An object moves left, right, up or down](https://arxiv.org/abs/2605.22823) | 99.8% | 27.6%, close to a guess | It knows, but never connects it to the right word |
| [Camera zooms and pans](https://arxiv.org/abs/2602.11244) | 39.3%, where a guess is 25% | Weak | Barely worked out at all |
| [Playing forwards or backwards](https://arxiv.org/abs/2602.11244) | 73.1% | Usually says "forwards" | Habit wins over sight |

The third row is a good warning. Shown a melting candle in reverse, the model still described it melting.

### What is not known about Claude

Anthropic publishes the tile size, limits and prices. It has not published the parts inside: how tiles are read, whether they are merged, how order is marked, or whether Claude was trained on video. Any diagram of "Claude's vision system" is a guess.

## The main ways AI takes in video

A video reaches an AI in one of five ways. The way matters more than the model, because it decides what the model gets to see at all.

| Way | How it works | Good at | Downsides | Who does it |
| --- | --- | --- | --- | --- |
| 1. Still frames you choose | A tool cuts the video into pictures and sends some of them | Full control: any frame, any crop, any rate | Silent. You pay for each picture. Anything between two frames is lost | Claude, Grok |
| 2. Fixed sampling | You upload the file and the service takes frames at a set rate, often with the sound | Simple, cheap, covers the whole clip evenly | The usual rate is 1 or 2 frames a second, so fast edits vanish | Gemini, Qwen, Seed, MiniMax, MiMo, Nova |
| 3. The model picks where to look | The model asks for a time range, a frame rate and a crop, looks, then asks again | Zooming in on one brief moment | It can skip a moment it never thought to check. Repeat looks cost more | GPT-6.3 Astra, Gemini's agentic mode |
| 4. Measure first, then look | Ordinary code finds cuts, motion, beats and words as exact numbers. The model reads the numbers and explains them | Exact timing, repeatable, cheap | Numbers have no meaning alone. Each signal needs its own tool | Coding agents with ffmpeg and similar tools |
| 5. Rebuild and compare | The AI writes code or a timeline that recreates the video, renders it, and compares the two | Proves what was understood, because a wrong guess looks wrong | Slow, and hard to score fairly | Research systems and a few new products |

Most serious systems mix ways 3, 4 and 5.

### What each model receives

| Model | Video file? | Hears the sound? | Default rate | Highest rate | Detail per frame |
| --- | --- | --- | --- | --- | --- |
| [Claude Opus 5.6](https://platform.claude.com/docs/en/build-with-claude/vision) | No, still images only | No | You choose | You choose, up to 600 images per request | 2,691 tokens for a full 1080x1920 frame |
| [Gemini 3 and 4](https://ai.google.dev/gemini-api/docs/video-understanding.md.txt) | Yes | Yes | 1 per second | 24 per second | [70 tokens, or 280 on high](https://ai.google.dev/gemini-api/docs/media-resolution.md.txt) |
| [GPT-6.3 Astra](https://developers.openai.com/api/docs/guides/tools-video-understanding.md) | Yes, through its `video_read` tool | Yes | The model decides | Not published | About 404 tokens at 768x432 |
| [Qwen3.8-Omni-Flash](https://www.alibabacloud.com/help/en/model-studio/qwen-omni.md) | Yes | Yes | 2 per second | 10 or 15: its own pages disagree | Up to 640 tokens per pair of frames |
| [Qwen4-Max](https://www.alibabacloud.com/help/en/model-studio/vision.md) | Yes | No | 2 per second | 10 per second | Frames merged in pairs |
| [ByteDance Seed 2](https://docs.byteplus.com/en/docs/modelark/video-understanding) | Yes | Some models | 1 per second | 5 per second | 64 to 384 tokens |
| [MiniMax M4](https://platform.minimax.io/docs/api-reference/text-chat-openai.md) | Yes | Not documented | 2 per second | 5 per second | Longest side up to 1,288 px |
| [Amazon Nova 2 Lite](https://docs.aws.amazon.com/nova/latest/nova2-userguide/using-multimodal-models.md) | Yes | No | 1 per second | Fixed at 1 | Squashed to a 672x672 square |
| [Grok 4.7](https://docs.grok.com/developers/models/grok-4.7.md) | No, still images only | No | You choose | You choose | Not checked |

The makers say this themselves. OpenAI warns that its model ["can miss brief events, fast motion, or small text"](https://help.openai.com/en/articles/20001708-analyze-uploaded-videos-with-video-understanding). Google says its default rate can lose detail in fast action.

### What a 30-second vertical video costs to look at once

These are my own sums from published prices, for input only. Nothing was run against a live service.

| Model and setting | Frames seen | Tokens | Cost |
| --- | --- | --- | --- |
| Qwen3.8-Omni-Flash, 2 per second, with sound | 60 | 18,032 | $0.003 |
| Gemini 4 Carbon, default, with sound | 30 | 3,000 | $0.012 |
| Qwen3.8-Omni-Flash, 10 per second, with sound | 300 | 89,312 | $0.013 |
| GPT-6.3 Astra, 2 per second at 432x768, with sound | 60 | 24,840 | up to $0.20 |
| Claude Opus 5.6, 1 per second, full size | 30 | 80,730 | $0.32 |
| Gemini 4 Carbon, 24 per second, high detail | 720 | 205,950 | $0.82 |
| Claude Opus 5.6, 20 per second, half size (540x960) | 600 | 420,000 | $1.68 |

Claude's full-size frame costs about ten times what Gemini spends on a high-detail frame. In return it is far sharper: Claude gets 2,691 patches of that frame, Gemini gets 280 tokens for it.

### Which coding agents can open a video

- **Can:** Codex with GPT-6.3 Astra, Antigravity CLI, Kimi Code, Qwen Code and Muse Code.
- **Cannot, so they need extracted frames:** [Claude Code](https://code.claude.com/docs/en/tools-reference.md) and Grok Build (formerly Cursor).
- **Closest to turning a video into a skill:** Qwen Code's [`/learn ./tutorial.mp4`](https://github.com/QwenLM/qwen-code/blob/main/docs/design/learn-video-input.md) already turns a video into a skill. It is built for tutorials and measures nothing.

### Models you can run on your own computer

| Model | Licence | Hears sound? | Download size, compressed | Catch |
| --- | --- | --- | --- | --- |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Apache 2.0 | No | About 17 GB | Trained around 2 frames a second, so higher rates may not help |
| [WeMM-Video-9B](https://huggingface.co/tencent/WeMM-Video-9B) | Apache 2.0 | Yes, the original soundtrack | About 14 GB | The fast software for running it needs a manual fix |
| [Gemma 4 12B](https://ai.google.dev/gemma/docs/core/model_card_4) | Apache 2.0 | As a separate input | About 7 GB | 60 seconds at 1 frame a second, at most |

[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), the most common way to run models locally, now takes video at 4 frames a second by default.

## Sampling: why most of a fast video is never seen

Sampling means taking only some frames. It is the biggest single loss in the whole process, and it happens before the AI starts to think.

Worked example: one second of a 30 fps video that contains a 3-frame shot (frames 14 to 16) and a caption pop of 300 ms (frames 20 to 28). How many frames of each does the AI receive?

| Frames sent per second | 3-frame shot | Caption pop, 300 ms |
| --- | --- | --- |
| 30, the real frames | 3 | 9 |
| 24 | 2 | 8 |
| 10 | 1 | 3 |
| 5 | 0 | 1 |
| 2 | 1 | 0 |
| 1 | 0 | 0 |

At 2 frames a second the 3-frame shot is seen once, by luck. Shift the video by a tenth of a second and it disappears.

### The arithmetic

| Rate | Gap between frames | How exactly a cut can be placed |
| --- | --- | --- |
| 1 per second | 1,000 ms | Somewhere within 30 frames |
| 2 per second | 500 ms | Within 15 frames |
| 5 per second | 200 ms | Within 6 frames |
| 10 per second | 100 ms | Within 3 frames |
| 24 per second | 42 ms | Within 1 or 2 frames |
| 30 per second, every frame | 33 ms | Exact |

The right-hand column assumes a 30 fps video. An animation curve needs far more than two points. A 300 ms pop gives 9 points at full rate, and only 1 at 5 per second.

### Does sending more frames fix it?

Only partly. Three results explain why.

- **Accuracy rises, then stops.** On brief events, Gemini 3.1 Pro went from 26.9% at 1 per second to 38.3% at 5, then 36.6% at 16. People scored 84.3% ([Moment-Video, Table 3](https://arxiv.org/html/2606.02522)).
- **The frames were often enough.** In a check of 300 questions at 8 per second, reviewers judged that the frames held enough evidence for at least 278. Open models still got only 21% to 32% of those right.
- **Animation barely improves.** Raising Gemini 3 Flash from 2 to 16 per second moved its animation timing score from 0.30 to 0.32 out of 1 ([Animation2Code, Table 2](https://arxiv.org/html/2606.28593)).

So there are two separate problems. Too few frames hides the event. Too little training on motion means the model misreads it even when it is visible.

### What works better

**Look twice.** Skim the whole video at a low rate, then look again at short windows at full rate. With this method Gemini 3.6 Flash gained 18.9 points on the fastest questions ([VideoACE](https://arxiv.org/html/2611.24184)). It costs about five times as much.

**Or show every frame, small.** In our own test on clean clips, Opus 5.6 found every cut when all frames were laid out on sheets. It cost less than sending 5 half-size pictures a second. The results are in "What we tested on Claude Opus 5.6" below.

**The catch:** the AI has to know where to look. In an edited video, cheap code can supply that list: every cut, every burst of motion and every beat.

## How an agent investigates a video

The strongest method today is a loop: measure with code, look at a few frames, zoom in, check. Claude has to work this way, because nobody hands it the video itself.

### The loop, step by step

1. **Probe.** Read the length, size, frame rate and sound tracks. This is plain text and costs almost nothing.
2. **Measure.** Code finds the cuts, bursts of motion, words and beats, each with an exact time.
3. **Skim.** Look at 9 to 12 small frames on one sheet, each with its time written beside it.
4. **Zoom in on time.** Around each cut or burst, look at every frame, at full size.
5. **Zoom in on place.** Crop small text and details from the original file.
6. **Explain.** The model names what the numbers mean and why the choice works.
7. **Rebuild and compare.** Recreate it, measure the copy with the same code, and fix what differs.

### Does the loop help?

Yes, when the video is fast. On ordinary short clips it adds almost nothing, because one look already shows enough.

| Test | One look | With the loop | Extra cost |
| --- | --- | --- | --- |
| [Fast action clips](https://arxiv.org/html/2611.24184), Gemini 3.8 Flash | 75.4% | 86.4% | 4.7 times |
| [Finding many brief actions](https://arxiv.org/html/2612.23244) | 15.0 | 23.4, or 28.2 with a stronger model in charge | Not reported |
| [Ordinary short clips](https://arxiv.org/html/2603.24558) | 80.6% | 82.3% | Not checked |
| [Finding brief actions, small 9B model](https://arxiv.org/html/2612.23244) | 11.8 | 4.0, worse | It often ran out of time |

**One caution.** In the first test the single look was at only 1 frame a second. Part of the gain is simply seeing more frames. The ordinary-clips test also added a second model. I found no test that compares the loop with one dense look at the same cost.

### Which tricks are proven

| Trick | Verdict | Evidence |
| --- | --- | --- |
| Write the time as text before each frame | Best way to show time | Beat times printed on the picture in [all three tests](https://arxiv.org/html/2512.14698) |
| Put 9 to 12 frames on one sheet | Good for order and counting. Opus 5.6 handled 60 and even 220 in our test | 41 with 9 to 12 frames, but [36 with 16](https://arxiv.org/html/2603.06973) |
| Open the frames at full size too | Strong | [12% to 16% better](https://arxiv.org/html/2611.09769) on animation than using sheets alone |
| Skim first, then look closely | Strong | See the first table above |
| Crop and enlarge | Strong for small text | See the section on pictures |
| Blend nearby frames into a blur trail | Only for camera moves | Camera moves [34 to 48](https://arxiv.org/html/2506.01674v2), but slightly worse for moving objects |
| Difference pictures, or one thin strip taken from every frame | Unproven | I found no fair test |

### Where the loop fails

- **It settles too early.** The agent guesses from the first skim, then looks only for proof that it was right.
- **It trusts contact sheets.** In one test Codex never opened a single full frame, and mostly did worse than the same model without the agent.
- **It asks leading questions.** "Does the text bounce?" invites a yes. "Describe how the text arrives" does not.
- **Small models get lost in it.** The loop only helps when the model running it is strong.

### Rebuilding as proof

A description can sound right and be wrong. A rebuilt video cannot hide. This became a real research field in the second half of 2026, and the tests I read agree: the copy looks right and moves wrong.

- **How good it gets:** the best model scored [70.7 out of 100](https://arxiv.org/html/2611.36565) on rebuilding short motion-graphics clips as code. Models saw only 1 frame a second there, so part of the gap is missing frames. With six hours per task, the best agent scored 72.9 on looks and only [26.4 on combined motion](https://arxiv.org/html/2611.39988).
- **Comparing and fixing helps:** without it, Opus 5.5 fell from [76.6 to 66.4](https://arxiv.org/html/2610.16577). In a small-model test, most of the gain came in round one.
- **It finds faults, not taste:** only [5.5% of the problems](https://arxiv.org/html/2609.35143) agents reported were about pacing, story or shot choice. For human editors it was 66%.

**Comparing two videos is harder than it sounds.** Picture-matching scores can say 85 while the rebuild scores 33. They mostly notice colour and layout. Matching a style on new footage is harder still, and I found no score for it that has been checked against people.

### Open tools that already do parts of this

Star counts were read on 30 December 2026. Every accuracy figure is the maker's own.

| Tool | What it does | Gap |
| --- | --- | --- |
| [HyperFrames](https://github.com/heygen-com/hyperframes) (116,747 stars) | Free renderer. The paid app copies a reel's editing style from a link and plays both side by side | Its docs give no score for the style copy |
| [rea-video](https://github.com/JuneYaooo/rea-video) (22,983) | Measures cuts, camera, captions, tempo and effects into one written breakdown | Easing is only four rough labels |
| [OpenMotion](https://github.com/nexu-io/openmotion) (21,749) | Rebuilds a pasted social video with your own brand | No accuracy figure |
| [claude-video](https://github.com/bradautomates/claude-video) (24,703) | Gives an agent frames and a transcript | At most 2 frames a second when run locally |
| [mimic-mcp](https://github.com/pouyashahrdami/mimic-mcp) (36) | Compares measured edit features instead of pixels, across several reels by one creator | Its scoring weights are guesses |
| [Frame Lens](https://github.com/Makkov-design/framelens) (3) | Fits exact easing curves. Found 33 of 33 cuts in its own test clips | Tested only on videos it made itself |

Two lessons. Finding cuts and fitting curves is no longer special, because free tools do both. What I did not find is a rebuild of real social videos that someone independent has checked.

## Breaking the picture down

Most of an edit can be measured, not guessed. Cuts, on-screen text and simple motion are close to solved. Layered graphics, edit zooms and speed ramps are not.

I ran none of these tools on real reels. Accuracy figures come from their papers or makers.

### Cuts

**How it works.** Compare each frame with the one before it. A hard cut is a sudden jump in almost every pixel at once. Trained detectors learn to tell that jump from a flash, a fast pan or a hand crossing the lens.

**Worked example.** In a 30 fps clip, frame 191 and frame 192 share almost nothing. The cut is at frame 192, which is 6.400 seconds.

| Tool | Good at | Watch out for |
| --- | --- | --- |
| [ffmpeg scene filter](https://ffmpeg.org/ffmpeg-filters.html) | Free, instant, already installed | One fixed threshold. Flashes fool it |
| [AutoShot](https://github.com/wentaozhu/AutoShot) | Short social video. Scored 0.835 in [one independent test](https://github.com/shubhang191/automatic-shot-boundary-detection) | Not updated since 2023 |
| [TransNetV2](https://github.com/soCzech/TransNetV2) | Reliable all-rounder, free licence | Misses slow transitions |
| [OmniShotCut](https://arxiv.org/abs/2604.24762) | Also gives the transition type, start and end | Scored lower, 0.766, on that short-video test. New code licence |

**Best practice:** let AutoShot or TransNetV2 suggest cuts, then find the exact frame with a plain pixel check.

### Transitions

A dissolve, wipe or whip pan spreads the change over several frames, so there is no single jump. In short videos they are very quick. A length of [about 3 frames](https://github.com/shubhang191/automatic-shot-boundary-detection/blob/main/docs/LIMITATIONS.md) is typical, against 40 in broadcast TV.

- **Dissolve:** both pictures are visible at once, and contrast dips in the middle.
- **Wipe or push:** a hard edge travels across the frame.
- **Whip pan:** a few frames of heavy sideways blur, with the cut hidden inside.
- **Zoom transition:** scale shoots up in the last frames of one shot, and settles in the first frames of the next.

**Downside:** I found no tool tested on zoom transitions or whip pans in real social video.

### Motion and easing

Easing is how speed changes during a move. It is the difference between an animation that feels expensive and one that feels cheap.

The gaps between frames give the easing away. Position in each of 13 frames, as a percentage of the way from start to end, from the standard curve formulas:

| Curve | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Linear (even gaps, feels robotic) | 0 | 8 | 17 | 25 | 33 | 42 | 50 | 58 | 67 | 75 | 83 | 92 | 100 |
| Ease in (gaps grow, for leaving) | 0 | 0 | 0 | 2 | 4 | 7 | 12 | 20 | 30 | 42 | 58 | 77 | 100 |
| Ease out (gaps shrink, for arriving) | 0 | 23 | 42 | 58 | 70 | 80 | 88 | 93 | 96 | 98 | 100 | 100 | 100 |
| Ease in and out (small, big, small) | 0 | 0 | 2 | 6 | 15 | 29 | 50 | 71 | 85 | 94 | 98 | 100 | 100 |
| Overshoot (goes past, comes back) | 0 | 35 | 62 | 82 | 96 | 104 | 109 | 110 | 109 | 106 | 103 | 101 | 100 |

**How it is measured.** Track the object's position in every frame. Stretch both the time and the distance to run from 0 to 1. Then test which known curve fits best.

- **Best tool found:** [Frame Lens](https://github.com/Makkov-design/framelens/blob/main/docs/ACCURACY.md) named the right curve in 54 of 54 of its own clean test clips.
- **Its limits:** one sharp object, in a straight line, on a still background. No rotation and no blur.
- **Speed is the real limit.** At 30 fps a 200 ms pop is only 6 frames. That is about the point where curves stop being told apart, so "roughly ease out" is the honest answer.
- **The hard part is tracking, not the maths.** Blur, overlap and compression all move the measured edge.

### Camera moves against edit moves

A zoom can come from the camera or from the editor. They look alike and mean different things.

| Clue | Real camera move | Zoom or shake added in the edit |
| --- | --- | --- |
| Near and far things | Shift by different amounts | Everything scales together |
| Sharpness | Stays the same | Drops as the zoom goes in |
| Movement | A little uneven | A clean curve, or an exact repeat |
| Captions under the zoom | Not affected | Grow with the picture |

Tools that work out a 3D camera path are [fooled by a digital zoom](https://arxiv.org/html/2612.46169): they report the camera moving forward. For reels, measuring simple pan, zoom, rotation and shake in 2D is cheaper and closer to what the editor did. Cover people first, or a walking presenter reads as a camera move.

No ready tool separates the two. The clues above are my own reasoning, and this would be custom work.

### Text and captions

**Reading the words is solved.** [PP-OCRv6](https://arxiv.org/html/2606.13108) reads a picture in 0.2 to 0.6 seconds on an ordinary processor, for free, with its smaller models. Decorative lettering is harder: its larger model finds 86% of ordinary text but 69% of artistic text.

What the words do is harder:

| Want | How | Confidence |
| --- | --- | --- |
| Position and size | Follow the text box through every frame | High |
| When each word lights up | The exact frame where its colour or box changes | High, but needs custom code |
| How it arrives (pop, slide, fade) | Fit curves to size, position and brightness | Medium |
| Exact font name | Compare against known fonts. "Closest Google Font" is realistic | Low |

The best general models got font style right [only 34% of the time](https://arxiv.org/html/2603.08497), where guessing gives 25%.

### Colour

The editor's exact colour preset cannot be recovered, because the original footage is missing. What can be measured is the result: black and white levels, contrast, saturation and any colour tint, shot by shot.

**Downside:** platforms recompress uploads. Film grain in a downloaded reel is mostly compression noise, so record "grain: yes or no" and not an amount.

### Objects, layers and layout

- **Following a thing by name** ("the phone", "the presenter") works well with [SAM 3.1](https://github.com/facebookresearch/sam3), but it needs a graphics card and has its own licence terms.
- **Following points** works with [AllTracker](https://github.com/aharley/alltracker) or [TAPNet](https://github.com/google-deepmind/tapnet), both free to use commercially.
- **Cutting out a person** is solved with [BiRefNet](https://github.com/ZhengPeng7/BiRefNet).
- **Split screens and picture in picture** have no ready tool. A cut inside a small inset is also missed by normal cut detectors.
- **Several graphics overlapping**, each with its own animation, is unsolved. This is the hardest item on the list.

### Speed ramps and freezes

Freeze frames and repeated frames are easy to find with [ffmpeg](https://ffmpeg.org/ffmpeg-filters.html). Speed ramps are not. The best research system spots a speed change [92% of the time](https://arxiv.org/html/2604.21931), but its code has no licence, so there is no permission to use it.

### Licence traps

Free code often comes with model files that are not free. Always check both.

- **Not for commercial use:** [CoTracker3](https://github.com/facebookresearch/co-tracker), the most widely known point tracker, and several popular 3D and depth models.
- **Unclear:** [Demucs](https://github.com/adefossez/demucs), the popular tool for splitting music. Its own maintainer says the licence of the weights "is not clear".
- **Would force a product to share its own code:** Ultralytics YOLO and other tools under AGPL, a licence that can make you publish your own code.
- **ffmpeg:** most ready-made Windows copies include GPL parts, which can also force you to share code. If a product ships ffmpeg, it should be a copy made without them, known as an LGPL build.

This is not legal advice.

## How AI hears: from sound wave to tokens

Claude cannot hear. [Its current models take text and images](https://platform.claude.com/docs/en/models/overview), so sound has to reach it as words, numbers or a picture of the sound. Other models do take sound directly, and this is how.

### The steps

1. **Sample.** A microphone measures air pressure many thousand times a second. Files usually hold 44,100 or 48,000 measurements a second.
2. **Shrink.** Most speech models cut this to 16,000 a second and mix left and right into one. Everything above 8,000 Hz is thrown away.
3. **Slice.** The sound is cut into overlapping slices of 25 ms, one every 10 ms.
4. **Paint.** Each slice is split into 80 or 128 pitch bands. Side by side, the slices form a picture called a spectrogram. Time runs left to right, pitch runs bottom to top, and brightness is loudness.
5. **Encode.** A network reads that picture and writes a list of numbers for each short stretch.
6. **Squeeze.** Several stretches are merged into one token, to save cost.

So even an AI that "hears" is really looking at a picture of the sound.

### Worked example: a 20-second clip

| Stage | Amount |
| --- | --- |
| Original stereo sound at 48,000 a second | 1,920,000 numbers |
| After shrinking to 16,000 and one channel | 320,000 numbers |
| As a spectrogram with 128 bands | 256,000 numbers |
| Tokens in Gemini, at 25 a second | 500 |
| Tokens in Qwen3.8-Omni, at 6.25 a second | 125 |

### What the squeeze costs

How much sound is packed into one token. One video frame at 30 fps is 33 ms.

| Model | Sound per token |
| --- | --- |
| Whisper | 20 ms |
| Gemini 3 and 4 | 40 ms |
| Voxtral, Qwen3-Omni | 80 ms |
| GPT-6.3 Astra | 100 ms |
| Qwen3.8-Omni | 160 ms, almost five video frames |

The timing blur comes from the tokens, not from the sound itself. A short "um" of 120 ms gets 3 tokens in Gemini. It gets less than one in Qwen3.8-Omni.

Sources: [Voxtral](https://arxiv.org/html/2507.13264), [Qwen3.8-Omni](https://arxiv.org/html/2609.25611), [Gemini](https://ai.google.dev/gemini-api/docs/media-resolution.md.txt), [OpenAI](https://developers.openai.com/api/docs/guides/audio-understanding.md).

### What is lost at each step

| Step | What goes missing |
| --- | --- |
| Mixing to one channel | Left and right placement. Some effects can cancel themselves out |
| Cutting to 16,000 a second | Breathiness, cymbal shimmer, sharp "s" sounds |
| Making the spectrogram | The exact position of the wave |
| Squeezing into tokens | Fine timing, and later much of the pitch |

### The trade between time and pitch

No single picture of sound shows everything. To tell two neighbouring notes apart, a slice must be long. To place a drum hit exactly, it must be short.

A quick test on one Windows PC shows it. Separating the notes A and A sharp needed a slice of 186 ms, which is more than 5 video frames. At 23 ms they looked like one blob. Good analysis makes at least two pictures: one for timing, one for notes.

### Three ways to give sound to Claude

| Way | Good for | Downside |
| --- | --- | --- |
| Words with times | What is said and when | Loses the way it was said |
| Measured numbers and an event list | Beats, loudness, pauses, effects | Only holds what someone chose to measure |
| A labelled picture of the sound | A second check on where things happen | Not proven for naming real sounds |

Use the first two always, and the third as a check. The numbers are more exact and cost far fewer tokens.

## Voice: words, timing, speakers and tone

What was said is close to solved. Exactly when it was said is solved if you add one extra step. How it was said is still hard for every model.

### Turning speech into words

There are four designs. They fail in different ways.

| Design | How it works | Typical failure |
| --- | --- | --- |
| Listen, then write (Whisper) | Hears 30 seconds, then writes one piece at a time | Writes fluent sentences nobody said |
| Tied to the sound (Parakeet) | Emits a letter or a blank as the sound arrives | Weaker with names and context |
| Sound plus language model (Qwen3-ASR, Voxtral, Gemini) | A language model uses its knowledge to fix unclear words | May "correct" what was really said |
| One pass with timing (Cohere Transcribe 2) | Gives words and 10 ms times together | Only 14 languages, no Hindi |

**What the scoreboards hide.** The usual score counts wrong words, after deleting every "um" and "uh". A tool can score brilliantly and still remove the hesitations that make a creator sound like themselves.

| Problem | How big it is | Fix |
| --- | --- | --- |
| Fillers vanish | In [one test](https://github.com/nyrahealth/nyra_verbatim_speech_benchmark), ElevenLabs Scribe v3 scored 95 out of 100 for keeping them. Gemini Transcribe 1 scored 8 | Choose a word-for-word tool |
| Text invented when nobody speaks | Whisper large-v3 wrote words on [71% of clips with no voice](https://huggingface.co/datasets/udgamlabs/hush-bench). Parakeet did on 1% | Run a voice detector first |
| Excited crowds and babble | Top tools get [12% to 20% of words wrong](https://arxiv.org/html/2607.14846), against 3% to 4% with music behind the voice | Check by eye against the captions |
| Mixed Hindi and English | Results range from good to useless | ElevenLabs Scribe, or a tool trained for it |
| Names | Missed far more than normal words | Read names from the screen. Give them to a tool that accepts a list, or correct the transcript afterwards |

### Exactly when each word happens

A transcription tool guesses times as a side effect. A separate tool called an aligner takes the finished words and finds their exact edges in the sound.

| Method | Average error | In frames at 30 fps |
| --- | --- | --- |
| [FuseAlign v2](https://huggingface.co/Zyphra/zyphra-fusealign-v2), an aligner, free | 19 ms | 0.6 |
| [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), its own times, free | 17 ms | 0.5 |
| Gemini Transcribe 1, its own times | 87 ms | 2.6 |
| Deepgram Nova-3, its own times | 88 ms | 2.6 |
| [Whisper large-v3](https://arxiv.org/html/2609.32396), its own times | 123 ms | 3.7 |

The first four come from [one speech timing test](https://github.com/nyrahealth/nyra_speech_timing_benchmark) on casual English. The Whisper figure is from a different test. Both tests are run by companies that sell speech tools.

- **Why it matters:** at 3 or 4 frames of error, a zoom "on the word" looks like it landed on the word before.
- **Whisper is not random, it is early.** On speech read aloud, it runs about 150 ms early at both ends. Word lengths look right and hide the mistake.
- **Downsides of aligners:** they need the right words first. They get worse next to laughter, in heavy noise, and on numbers written as digits.

### Pauses, breaths and jump cuts

- **Finding speech is easy.** [Silero](https://github.com/snakers4/silero-vad) is free, tiny and runs anywhere. Its default settings ignore gaps under 100 ms, which hides tight editing, so change them.
- **Pace needs two numbers.** Say 62 words take 18 seconds, with six 300 ms pauses. That is 207 words a minute with pauses and 230 without. An editor who cuts pauses raises only the first number.
- **Spotting a jump cut in sound:** the gap at the end of a sentence is very short, there is no breath, and a picture cut sits inside the gap. This is my own rule and is untested. I found no tool that does it.

### Who is speaking

For one person talking to camera, skip this step. For several people, tools compare voice prints. They work well in meetings and much worse on edited film.

A simpler label is more useful for reels: talking on camera, voice-over by the same person, or another voice. Matching lips to sound finds the first. A voice print separates the other two.

### How it is said

This is the biggest gap between people and machines.

- **Rising or falling?** Asked whether a voice got louder or higher, people were right [94% of the time](https://arxiv.org/html/2610.23745). Gemini 3 Flash got 50%, which is a coin toss.
- **They follow the words.** When the words said one thing and the voice another, GPT-4o Audio went with the words [82% of the time](https://arxiv.org/html/2605.27772).
- **Written measurements can win.** Asked what a stressed word implies, a text model given the stress marks scored [83%](https://arxiv.org/html/2505.22765). Gemini 2.5 Pro, listening directly, scored 78%.
- **Ask for comparisons, not labels.** Picking the more emotional of two clips worked [89% of the time](https://arxiv.org/html/2607.14846). Naming the emotion worked 23% of the time.

These tests used models up to Gemini 3. I found none for the newest ones.

**Worked example.** A speaker's normal pitch is 180 Hz, and the word "literally" peaks at 240 Hz. That is 5 semitones higher. It is also 3 dB louder and 1.8 times longer than usual. "Literally: +5 semitones, +3 dB, 1.8 times length" is a fact Claude can use. "Sounds excited" is a guess.

### Voice under music

Do not clean the audio by default. One study found that noise removal raised Whisper's errors [from 9% to 26%](https://arxiv.org/html/2512.17562). Use the cleaned voice to find where speech is and to measure pitch. Take the words from the original.

### Copying a style without copying a voice

Pace, pauses and emphasis describe a style and are fine to store. A voice print is a person. An [Indian court](https://globalfreedomofexpression.columbia.edu/cases/singh-v-codible-ventures/) has already ordered tools to stop cloning a singer's voice, as an interim ruling. The [EU](https://artificialintelligenceact.eu/article/50/) has required people who publish deepfakes, voices included, to say so since August 2026. This is background, not legal advice.

## Music and sound effects

Measure music with small specialist tools, then let a language model explain the numbers. General audio models describe a mood well, but they fail at tempo and timing and often name instruments that are not there.

Results marked "our test" used sounds made by code on one Windows PC. I re-ran the tempo, timing, effects and loudness tests and got the same numbers. Real reels are messier.

### Different pictures show different things

| Picture of the sound | Shows best | Hides |
| --- | --- | --- |
| Waveform | Hits, silence, loudness | Which instrument it is |
| Spectrogram | Texture, voice, whooshes, risers | Exact notes |
| Note map (one row per note) | Melody, bass, chords | Sharp timing of low notes |
| Chord map (all octaves folded into 12 notes) | Chords and key | Octave and instrument |
| Rise curve (how much energy jumped) | Drum hits and rhythm | Slow swells |

### Beats and tempo

**How it works.** A network reads a spectrogram and says, many times a second, how likely a beat is right now. The peaks become a list of beat times. A downbeat is beat one of the bar, where drops and big cuts tend to land.

**Best choice:** [Beat This!](https://github.com/CPJKU/beat_this). It is free for commercial use and runs without a graphics card. It scored [89 out of 100 for beats and 78 for downbeats](https://arxiv.org/html/2407.21658).

**The trap in every beat score.** A beat counts as correct if it is within 70 ms, which is two frames at 30 fps. A tool can score very well and still put every cut visibly late.

| Beat times from librosa, a common tool (our test) | Within 70 ms | Within 1 frame | Within half a frame |
| --- | --- | --- | --- |
| As reported | 0.93 | 0.36 | 0.01 |
| After subtracting a fixed 36 ms | 0.93 | 0.92 | 0.92 |

The tool was always late by the same amount. Measure that delay once with a click track, subtract it, and the problem goes away.

**Other things that go wrong:**

- **Half or double speed.** 70 and 140 beats a minute share the same hits. Tools often pick the wrong one.
- **A rounded tempo drifts.** If the real tempo is 120 and you write 120.5, the grid is 62 ms off after 15 seconds. Pass the list of beat times, never only the tempo.
- **Voice hides the beat.** In our test, a voice 6 dB louder than the music did no harm. At 12 dB the score fell from 0.89 to 0.59. Voice-overs are often mixed near that level, so remove the voice first.
- **No drums, no beat.** With chords alone, the common tool found the bar instead of the beat, every time.

### Sections: intro, build, drop

Trained tools find section changes to within half a second [about 7 times in 10](https://arxiv.org/html/2510.02797) on full songs. Gemini 2.5 Pro managed about 4 in 10.

For a 15-second reel, a simpler way is more dependable. Plot loudness, bass, brightness and hits per beat for each bar. In a build, brightness and hits climb while the bass drops out. The drop is the bar where the bass comes back.

### How far to trust each musical fact

| Fact | Trust | Why |
| --- | --- | --- |
| Tempo and beats | High, if checked | See above |
| Key | Fairly high | Often confused with its close relative, such as C major and A minor |
| Simple chords | Fairly high on pop, lower on jazz | Drops as chords get richer |
| Broad genre | High | Ten-genre tests pass 90% |
| Mood | Medium | It is an opinion. Send the evidence with it |
| List of instruments | Low | Models add ones that are not there |

### Splitting the mix

Splitting means pulling one finished track apart into voice, drums, bass and the rest. Voice now comes out very clean. Sound effects come out worst.

- On one test, a [new free model](https://huggingface.co/JusperLee/DBS-TIGER-DnR) scored [15.9 dB for speech and 6.7 dB for effects](https://arxiv.org/html/2610.14993). Higher is cleaner. At 6 dB, about a quarter of the energy is error.
- Whooshes and risers sit between music and effects, so look for them in both outputs.
- Use the split parts to measure, never to publish.

### Sound effects

Three effects carry most edits. Each one lines up with the cut at a different point.

| Effect | Loudness | Brightness | What should hit the cut |
| --- | --- | --- | --- |
| Whoosh | Swells, then fades | Up, then down | Its loudest point |
| Riser | Climbs, then stops | Climbs steadily | Its end |
| Impact | Instant, with a long tail | A bright click, then dull | Its start |

**A common mistake:** putting the first frame of a whoosh on the cut. One company measured 567 of its own whooshes, and the loudest point came [about 0.9 seconds in](https://www.premierecopilot.com/en/blog/transition-sound-effects-premiere-pro).

- **Finding them:** [PE-A-Frame](https://huggingface.co/facebook/pe-a-frame-base) lets you type "whoosh" and returns the times, in steps of 40 ms. It is free for commercial use.
- **Pinning the exact moment:** find the steepest rise in loudness. In our test this put drum hits within 0.5 ms.
- **The gap:** I found no tool made for finding whooshes, risers and hits in a finished edit, and no accuracy figure for it.

### Loudness and ducking

Loudness is measured in LUFS, a scale weighted the way people hear. [ffmpeg](https://ffmpeg.org/ffmpeg-filters.html) measures it exactly, for free.

Ducking means turning the music down while someone talks. Total loudness hides it, because the voice fills the space. Look at the deep bass instead, where the voice has little energy.

| Real drop (our test) | What total loudness says | What the bass says |
| --- | --- | --- |
| 6 dB | 1.4 dB | 6.0 dB |
| 12 dB | 2.9 dB | 12.0 dB |
| 18 dB | 5.0 dB | 18.0 dB |

Real mixes are harder than this. Deep voices and heavy limiting will blur the result.

### Do audio models really listen?

Partly. The clearest test is to play them nothing. In [a December 2026 study](https://www.micro1.ai/research/sound-check):

| Model | Tempo right | Names instruments in total silence |
| --- | --- | --- |
| Qwen 3.8 Omni Flash | 64% | 6% of the time |
| Gemini 3.8 Flash | 19% | 99% |
| GPT Audio | 14% | 100% |
| Gemini 4 Argon | 13% | 21% |
| A few lines of ordinary code | 63% | Does not apply. It only finds tempo |

Ask these models about mood, energy and story. Do not take times, tempo, key or instrument lists from them without a check.

**A cheap honesty test:** send silence, or the same sound shuffled. If the answer does not change, the model was not listening.

### Can Claude read a picture of sound?

Published tests say vision models read speech from a spectrogram [no better than guessing](https://arxiv.org/html/2511.13225). A small trial here pointed the other way for simple sounds: Opus 5.6 placed 31 of 31 effects and 8 of 8 tempos.

That trial was too easy to rely on. The same model made the sounds, so it knew what to look for. A stricter blind test is in the test section below.

### What a style tool may copy

- **Usually fine:** tempo, key, energy shape, which effects are used and where they land.
- **Needs a licence:** the recording itself, parts split out of it, or a recognisable melody or lyric.
- **Careful:** "trending audio" is often licensed only inside that app, and often not for brands.

This is background, not legal advice.

## Joining picture and sound on one timeline

Seeing and hearing are worked out separately, then lined up in time. This is where most of the feeling of an edit lives, and where AI models are weakest.

An imagined second of an edit at 30 fps, with everything on one clock:

| Lane | Event | Starts | Ends |
| --- | --- | --- | --- |
| Effects | Whoosh, 320 ms before the cut | 6.080 s | 6.520 s |
| Picture | Hard cut | 6.400 s | |
| Picture | Quick zoom in | 6.400 s | 6.600 s |
| Voice | The word "stop" | 6.420 s | 6.710 s |
| Captions | STOP pops on screen | 6.433 s | 6.900 s |
| Music | Beat, 33 ms after the cut | 6.433 s | |
| Music | Next beat | 6.933 s | |

None of these five facts is interesting alone. Together they say: the cut, the word, the caption and the beat all land within about one frame, and a whoosh pulls the viewer in first.

### Way 1: one model takes in both

Models such as Gemini and Qwen Omni receive picture tokens and sound tokens in one sequence, in time order. Each token carries a time label, and the model compares across them.

- **Good at:** the general meaning, mood, humour and tone of voice.
- **Bad at:** exact timing. Asked when a sound starts, Qwen3-Omni was [off by about 3.2 seconds on average](https://arxiv.org/html/2609.19991).
- **The clock is getting coarser.** One time step in Qwen's models went from 40 ms to 80 ms to [160 ms](https://arxiv.org/html/2604.15804). At 160 ms, a cut and a beat 33 ms apart fall into the same step.

Three tests show how weak the link between the senses can be:

| Test | What happened |
| --- | --- |
| [Shift the sound by 2 seconds](https://arxiv.org/html/2609.34363) | Qwen3-Omni still said "in sync" 97% to 99% of the time |
| [Swap the sound or the picture](https://arxiv.org/html/2609.34363) | Only 13% of its answers were right in all four versions |
| [Remove the sound, then ask what it hears](https://arxiv.org/html/2511.22826) | Gemini 2.0 Flash-Lite still got 59% right, by guessing from the picture |

People are far sharper. Broadcast tests found that viewers notice sound [45 ms early or 125 ms late](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1359-1-199811-I!!PDF-E.pdf). I found no swap or shift test for the newest Gemini models.

### Way 2: separate tools, one shared clock

One tool finds cuts, another finds beats, another finds words. Code puts them all on one timeline and works out the gaps. The language model reads the finished result.

- **It fixes timing.** Asked whether an action happens before, during or after it is spoken about, Qwen3-Omni scored 29%. With the timing handled outside, [the same model scored 80%](https://arxiv.org/html/2610.25352).
- **It can even beat hearing.** A system that never hears the sound, and reads a timed transcript instead, averaged [75.0% against 72.4%](https://arxiv.org/html/2611.06083) for Gemini 3.8 Flash. It also used a stronger reasoning model, so this is not a perfectly fair race.
- **Downside:** it only knows what a tool wrote down. On sarcasm, an older Gemini that heard the clips beat a system reading the transcript, [68% to 60%](https://arxiv.org/html/2602.17598).

This is the way for Claude, because it cannot hear at all.

### Rules for a timeline an AI can use

1. Use one clock, in milliseconds from the first frame shown. Store the frame number too.
2. Give every event a start, an end, a confidence, an error margin and the tool that found it.
3. Do the arithmetic in code. Language models are poor at long lists of numbers.
4. Hand over the links, not the raw lists: "cut 7 lands 33 ms before beat 13".
5. Write "not detected" when something was looked for and not found.
6. Ask the model why a pattern works, never whether the numbers line up.

### The trap: links that are only luck

At 120 beats a minute there is a beat every 500 ms. If "on the beat" means within 70 ms either side, then 28% of completely random cuts are "on the beat".

| Cuts that hit | Odds of that happening by luck | What you may say |
| --- | --- | --- |
| 3 of 5 | 14% | Nothing |
| 5 of 5 | 0.2% | Probably on purpose |
| 6 of 10 | 3% | A hint |
| 10 of 16 | 0.4% | A real pattern |

- **Tolerance can fake the result.** One [published measure](https://arxiv.org/html/2511.09585) allows half a second. At 120 beats a minute that counts every possible cut as a hit.
- **Keep the direction.** A steady lead of one or two frames is a style. Random scatter is not.
- **Look for repeats.** One hit is an event. Four similar hits are a habit.

### Measuring a J-cut or an L-cut

These are the cuts where sound and picture change at different moments. They need no AI at all. Find when the picture cuts and when the voice changes, then subtract.

| Picture cuts at | Voice changes at | Gap | Name |
| --- | --- | --- | --- |
| 6.40 s | 5.90 s | Voice is 500 ms early | J-cut. You hear the next shot before you see it |
| 6.40 s | 6.90 s | Voice is 500 ms late | L-cut. The old voice carries on over the new picture |
| 6.40 s | 6.43 s | About one frame | A straight cut |

Check first that the speaker is on screen in one of the two shots. A voice-over running across other footage is neither.

### What real editors do

- In a study of [548 music videos](https://arxiv.org/html/2108.00970), the most common shot length was close to one beat in about two thirds of them. The cuts themselves often missed the first beat of the bar.
- Some editors cut just before the beat on purpose.
- In [one experiment](https://pubmed.ncbi.nlm.nih.gov/35398533/), people rated on-beat cuts as more pleasant, though only one person noticed the difference.

**A gap:** I found no published figure for how many cuts in Reels, TikToks or Shorts land on the beat, or by how much. The same goes for how early a whoosh should start. Both could be measured.

## From measurements to understanding

Measurements say what happened and when. Understanding means knowing which choices were deliberate, what they do to the viewer, and which would survive on different footage.

### Does the model really understand?

Partly. Inside Claude 3 Sonnet, Anthropic found one internal feature that lit up for the Golden Gate Bridge [in text and in photos](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html). So pictures and words meet in shared ideas, which is more than matching pixels.

It does not feel rhythm or see motion. It also gives confident answers without having used the picture. Treat its explanations as good suggestions that still need proof.

### What an editor looks at, from small to large

| Level | What to look at | Best way to get it |
| --- | --- | --- |
| Frame | Layout, safe areas, colour, text size | Measure |
| Shot | How close, what angle, camera move, length | Measure the length, let the model name the rest |
| Join | Cut or transition, and what triggered it | Measure the time, let the model suggest the reason |
| Motion graphics | How things enter, hold and leave | Measure at full frame rate |
| Captions | Words per group, position, emphasis, timing | Measure |
| Sound | Beats, hits, silence, music level | Measure |
| Structure | Hook, build, payoff, ask | Model, then a person |
| Pacing | The pattern of long and short shots | Measure |
| Reason | "When X happens, do Y, because Z" | Model suggests, a person confirms |

**The rule:** never ask a model for a number that code can give. Ask it for names and reasons.

The complete list, 68 items with units and how far to trust each one, is in Part 13, section 14.

### Pacing is more than an average

Average shot length is the most used number and the most misleading. Two videos can share an average and feel nothing alike. Record the spread, the order, and where the longest shot sits.

| Kind of video | Average shot | Source |
| --- | --- | --- |
| Cinematic social ads | 1.2 s | [99 ads, 2026](https://arxiv.org/html/2608.24329) |
| Short videos on one Chinese platform | 2.6 s | [853 videos, 2023](https://arxiv.org/abs/2304.06116) |
| Popular German talking-head TikToks | About 3 s | [50 videos, 2026](https://archives.marketing-trends-congress.com/2026/PDF/paper_professor_DOST_HUANG.pdf) |

Find the kind of video first, then judge its pace against that kind.

**Numbers do carry style.** Using only shot length and shot size, a program picked the right one of [six film directors about 7 times in 10](https://arxiv.org/abs/1807.09560).

### A cut is not a new chapter

People divide a video by [changes in the action](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3208769/), not by cuts. An AI that splits at every cut gets a parts list, not a structure. Group shots by what is happening, then name what each group does.

### Style or content?

Style is what stays the same when the subject changes. Copying the exact numbers fails, because those numbers were answers to that one video's material.

| Copy (style) | Refit to new footage | Never copy (content) |
| --- | --- | --- |
| The spread of shot lengths | Exact cut times | Footage, faces, voices |
| Which joins are used, and when | Where a match is possible | The specific joke or idea |
| Words per caption, position, emphasis rule | Which words get emphasis | The caption text |
| Animation times, curves, order | How far things travel | Logos and illustrations |
| Where hits and silences fall | The tempo | The song |
| Order and size of each part | The length of each part | The story and claims |

This table is reasoned, not proven. I found no study of which editing features make people recognise a style.

**Write rules, not values.** "Cuts at 1.2, 2.4 and 3.1 seconds" is content. "Cuts on each new object, holds twice as long on the result" is style.

**Three tests for each choice:**

1. Does it appear in at least three videos by the same person?
2. If the topic changed, would they still do it?
3. Can you say what it does for the viewer?

**One video is not enough.** A 30-second reel may have only 12 shots. That is too few to tell a habit from an accident. Several videos by one creator are far better.

**One thing never to copy blindly: flashing.** More than three flashes in a second over a large part of the screen [can trigger seizures](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1702-3-202311-I!!PDF-E.pdf). Very fast cuts between bright and dark shots count too. Any skill that copies strobe cuts needs an automatic check.

### Popular rules without good evidence

| Rule | What the evidence says |
| --- | --- |
| "You have exactly 3 seconds" | The opening matters. The number is a habit. The strongest data uses [5 seconds](https://arxiv.org/html/2410.00289) |
| "Cut every 1 to 2 seconds" | It depends on the format. Studies disagree |
| "Most people watch on mute" | Old Facebook data. Meta now says [over 75% of Reels views have sound on](https://developers.facebook.com/blog/post/2024/11/07/unlock-the-power-of-reel-ads/) |
| "Word-by-word captions raise watch time" | I found only claims by caption companies |
| "Follow the rule of thirds" | It had [almost no link to how people rated pictures](https://uniklinikum-jena.de/anatomie1_media/Inhalte/AmirshahiARTP2014-font-1.pdf) |

A skill should not teach these as facts.

## Where it goes wrong

Models see still things well and change badly. The newest one names camera moves about as well as people do. Words and layout also score well, though they were not compared with people. They still struggle with brief events, exact timing, counting and named animations.

### Scores against people

Each row is a different test, so compare across a row and not down a column.

| Skill | Best model found | People | Reading |
| --- | --- | --- | --- |
| [Naming camera moves](https://arxiv.org/html/2610.17242) | 82% | 80% | As good as people, in the newest model only |
| [Rebuilding a motion-graphics clip: words and layout](https://arxiv.org/html/2611.36565) | 79 to 81 of 100 | Not tested | Good |
| [Rebuilding a motion-graphics clip: motion](https://arxiv.org/html/2611.36565) | 66 of 100 | Not tested | The weakest part for all 16 models |
| [Brief events](https://arxiv.org/html/2606.02522) | 40% | 84% | Poor |
| [Clips that differ only in time](https://arxiv.org/html/2602.00288) | 48%, or 56% with more frames | 98% | Poor |
| [Playing forwards or backwards](https://arxiv.org/html/2510.26241) | 61%, where a guess is 50% | 89% | Close to guessing |
| [Exact count of repeated moves](https://arxiv.org/html/2604.23407) | 42% | Not tested | Poor |
| [Naming an entrance animation, 32 types](https://arxiv.org/html/2604.04192) | 11% | Not tested | Almost blind |
| [Naming the edit technique, 5 options](https://arxiv.org/html/2605.03276) | 35%, where a guess is 20% | Not tested | Poor |

**Mind the dates.** Only the camera and rebuilding rows used models from autumn 2026. The rebuilding test showed them just 1 frame a second. The rest tested older ones, so newer models may do better. Camera naming went from 57% to 83% in 17 months on one test.

**A more hopeful result.** On a [November 2026 test of fast action](https://arxiv.org/html/2611.24184), Gemini 4 Argon scored 81% in one look and 88% when it could look again. Treat it with care: that same model wrote the questions, and no people were tested.

### It makes things up

- **Sounds:** two of four audio models named instruments in almost every silent file.
- **Cuts:** about half of the cuts Gemini 3 Pro reported [did not match a real one](https://arxiv.org/html/2604.27975).
- **Differences:** asked to compare two clips, GPT-5 often [invented differences](https://arxiv.org/html/2512.03405) that were not there.
- **Success:** editing agents claimed full success in [93% of runs](https://arxiv.org/html/2609.35143). That includes nearly all the edits that failed a test.

### It answers from habit, not from looking

One study removed the pictures and still asked the questions. Four top models kept [70% to 80% of their scores](https://arxiv.org/html/2603.21687). They answered from general knowledge and from hints in the wording.

**Example.** Asked for the easing from two frames, a model may say "ease out", because most app animations use it. Two points fit every curve. The answer cannot have come from the picture.

### Thinking longer does not fix a bad look

Reasoning can combine what was seen. It cannot bring back what never got in. Looking again can. On hard charts, Opus 5.6 went from [77.8% to 92.0%](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card) once it could crop and measure with tools.

### It is a weak judge of one pair

- When three models judged a single edit, they [barely agreed with human editors](https://arxiv.org/html/2609.35143). Human editors barely agreed with each other either.
- Order matters. One judge picked the human edit [56% of the time when it came first and 20% when it came second](https://arxiv.org/html/2607.25300).
- A checklist helps a lot. Agreement with experts rose [from 64% to 87%](https://arxiv.org/html/2603.13391) when judges with the same code and video were also given one.

### Six checks that catch most of this

1. Ask for the frame number or time behind every claim.
2. Check each claimed cut, hit and move against a measured signal.
3. Shuffle or reverse the frames. If the answer stays the same, order was not used.
4. Remove the frames. If the answer stays the same, nothing was seen.
5. Ask open questions. "Describe how the text arrives", never "does the text bounce?"
6. When comparing two videos, show them in both orders.

## What we tested on Claude Opus 5.6

Shown every frame of a clean clip, Opus 5.6 found every cut on the exact frame. Shown one frame a second, it noticed about half and placed one in eight accurately. The frames it never receives are the problem, not its eyesight.

### How it was done

23 fresh copies of Opus 5.6 were given only pictures and asked questions about them. They did not know the answers and could use no other tool. They could see general background, so they knew the subject was video. All clips were made by code on one Windows PC, so the right answer was known exactly.

A first round came out almost perfect, so a harder second round was added. I checked the records for cheating and found none. I also re-scored the cut results with separate code, which exposed one scoring mistake. The corrected numbers are below.

### Finding cuts

Three clips of about 12 seconds, with 58 hard cuts. Some shots were only 2 to 5 frames long.

| What Opus was given | Cuts noticed | Placed within 2 frames | Very short shots found | Picture tokens per clip |
| --- | --- | --- | --- | --- |
| 1 frame a second | 31 of 58 | 7 of 58 | 0 of 18 | 8,600 |
| 2 frames a second | 43 of 58 | 16 of 58 | 0 of 18 | 17,300 |
| 5 frames a second | 48 of 58 | 40 of 58 | 4 of 18 | 42,700 |
| Every frame, 60 to a sheet | 58 of 58 | 58 of 58 | 18 of 18 | 28,600 |

In every row it noticed each cut that its pictures could show, and no more. The single frames were half size, 540 x 960.

- **Every frame on sheets was cheaper than 5 half-size pictures a second,** and it found more.
- **Harder clips made no difference.** With shots that all showed the same landscape, it found 59 of 59 cuts. That held even with 220 tiny frames on one sheet, at about 7,500 tokens a clip.
- **It never invented a cut.** It also never mistook a fast camera move for one.
- **ffmpeg's simple filter depends on its setting.** At the usual 0.3 it found 63 of 80 ordinary cuts and none of the 59 look-alike ones. At 0.05 it found nearly all of both, with some extra reports.

### Easing, order and small moves

| Test | Result |
| --- | --- |
| Naming the curve from a sheet of frames | 15 of 15, choosing from five kinds. 6 of 6 for small quick moves |
| Overshoot amount | Within 0.3 points in 3 of 3 |
| Length of the move | Half were within 17 ms. The worst was 135 ms off |
| Noticing shuffled frames | 12 of 12. It said so without being asked |
| Playing forwards or backwards | 6 of 6 |
| Seeing a shift of 1 pixel between two pictures | 6 of 6 |
| Seeing a shift of half a pixel | 0 of 3. With a difference picture, 3 of 3 |
| Saying something moved when nothing did | 0 of 28 |

### Reading text

| Letter height in the picture it received | Clean bold capitals | Thin grey letters on a busy picture |
| --- | --- | --- |
| Under 2 pixels | None | None |
| 2 to 3 pixels | About half. It guessed real words from their shape | None |
| 3 to 4 pixels | All | None |
| 4 to 6 pixels | All | 6 of 10 |
| 6 pixels and up | All | All |

### Sound shown as a picture

| Track | Tempo | Effects placed on a waveform | Effects placed on a spectrogram |
| --- | --- | --- | --- |
| Clean | 8 of 8 right | 12 of 12 | 12 of 12 |
| Busy, with loud bass and noise | 6 of 6 right | 1 of 9 | 7 of 9 |

If Claude must look at sound, give it a spectrogram. In a busy mix, a waveform hides almost everything except the drums.

### Making things up

Opus was asked about things that were not there, such as a transition or music it was never given. It accepted none of 18 false claims. In three answers it still filled in a number and put the doubt in a note. A program that reads only the number would be fooled.

### One thing looking cannot do

Opus was given four frames of pure noise with a moving letter hidden in them. It could tell that something in the middle was changing, but could not read it. A few lines of code marked every pixel that changed, and the letter M appeared clearly.

This was a single trial. It is still the clearest reason to measure as well as look.

### Why this looks better than the published scores

- The clips were clean and made by a computer. Real footage has blur, grain, faces and compression.
- Opus 5.6 is newer than most models in the published tests.
- It was given every frame as a labelled sheet. Most tests give a model a video at 1 to 5 frames a second.
- It worked at a high effort setting, and four of the 23 seemed to suspect a test.

**Anthropic's own video test** used real footage. On 60 laboratory videos, Opus 5.6 marked the start of [80% of 413 actions within 5 seconds](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card) of a person's mark. That is good for finding a step, and far too loose for editing. The report does not say how the videos were shown to it.

**What it does not show:** real reels, real music or speech, 60 fps, long videos, or how a cheaper model would do. Samples are small. Three out of three can still mean a true rate as low as 29%.

## Newer ways: what is coming and what is usable now

Two limits hold models back. Missing frames hide events, and weak training on motion makes models misread events they do receive. For Opus 5.6 on clean clips, missing frames were the limit. In most published tests, training mattered more. Speed and direction are often already inside the part of the model that looks at video, and the language part never reads them out.

Most results here come from the authors' own tests, in papers nobody has repeated yet.

| Newer way | The idea in one line | Best result found | Use it today? |
| --- | --- | --- | --- |
| Two streams | One eye for detail, a second fast eye for motion | Gymnastics moves: 82.6 against 46.9 for one stream | Not ready-made. The main parts are open |
| Motion encoders with a language model | A video model trained to predict what happens next, connected to a language model | Unseen speed changes: 93% against 34% before the fix | Yes, open weights, but it cannot read text |
| Reading the compressed file | Use the change data already stored in the video instead of full pictures | Matches a rival with 2 to 24 times fewer tokens | Yes, new and lightly tested |
| Specialist cut detectors | A small model that only finds cuts and transitions | 85 against 21 and 5 for two top general models | One demo, one open model |
| Rewarding good timing | Train the model by how many seconds off its answer is | 13 to 18 points better at finding when things happen | Yes, but built for seconds, not frames |
| Video generators that see | Turn a video-making model into one that tracks and segments | Beats a leading tracking setup on text-prompted tracking, 70.0 against 57.5 | No weights found |
| Always-on models | Watch and listen continuously, and talk at the same time | Good at live chat | Demo. Its public version watches at 1 frame a second |

### Two streams

Your own eyes work a little like this: one pathway for detail, another for movement. A [December 2026 paper](https://arxiv.org/abs/2612.21727) paired 4 detailed frames a second with a motion stream at 25 a second.

- **Result:** the gymnastics score rose from 46.9 to 82.6. Just adding more ordinary frames reached only 52.8.
- **Why more ordinary frames did not help:** on a still background, an image encoder gives nearly the same output for every frame. It barely notices movement.
- **How much time can be squeezed:** packing 80 ms into one token was fine, 160 ms slipped, and 320 ms collapsed.
- **Downside:** no code found, and it was never tested on captions or graphics.

### Motion encoders that a language model can read

[V-JEPA-LM](https://arxiv.org/abs/2611.17831) shows the "seen but not said" problem clearly. A simple probe could read the speed of a clip from the encoder 87% of the time. The full model, asked the same thing, answered at chance.

The fix was cheap. The team added clips they had sped up, slowed down, reversed or mirrored, so the right answer was known. Accuracy went from 34% to 93%.

**Downside:** this kind of encoder cannot read text, so captions are invisible to it. It needs a normal vision model beside it.

### Reading the compressed file

A video file mostly stores changes between frames. Newer models read those changes directly.

- [LLaVA-OneVision-2.5](https://arxiv.org/abs/2612.38897) (23 December 2026, Apache 2.0) takes up to 30 frames a second this way.
- **It is mostly a saving, not better sight.** On its headline timing test it scored 86 with compressed input and [84 with plain frames](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct). A rival scored 27, so training made the difference.
- **Downsides:** it follows smooth paths less well and reads text less well. The compressed mode also installs code from a site meant only for testing, which is a security risk.

### Specialist cut detectors

This is the widest gap I found. On ByteDance's own test, [Vidi3](https://arxiv.org/abs/2612.21337) scored 85.1 at finding cuts. Gemini 4 Argon scored 20.8 and GPT-6 Astra 4.9.

- **Be fair to the losers:** ByteDance made the test, and Astra was limited to 120 frames per video. GPT-6.3 Astra and Claude were not tested. In our own test Opus 5.6 found every cut, but it was handed every frame of clean clips, with labels. That is a much easier job.
- **The open choice is [OmniShotCut](https://arxiv.org/abs/2604.24762).** It also names the transition type and finds where each one starts and ends.
- **Licence warning:** since 20 December its code carries a ["MIT + NO CLAUDE" licence](https://github.com/UVA-Computer-Vision-Lab/OmniShotCut/blob/main/LICENSE). It shuts out Anthropic and must be passed on. The model weights are still plain MIT. Get it reviewed before shipping it in an app.

### What I found no trained model or benchmark for

Small measuring tools such as Frame Lens can fit an easing curve on clean clips. I found no trained model and no benchmark for any of these:

- recovering an easing curve from a video
- describing how captions animate
- speed ramps in edited clips
- how closely cuts land on the beat, in milliseconds

**The opening:** separate papers show that made-up training clips with known answers teach models direction, speed and cuts. A product that renders video from code could produce unlimited clips where the easing, delay and timing are known exactly. This is my own conclusion and is untested.

## A recommended way to build it, and why

Measure everything with code, show Claude every frame on sheets, let it explain the choices, then rebuild and compare. This is a recommendation.

### The order of work

| Stage | What happens | First choice to try | Needs a graphics card? |
| --- | --- | --- | --- |
| 1. Check the file | Run the twelve checks | ffmpeg, in our own copy without GPL parts | No |
| 2. Find cuts | A detector suggests, a pixel check places, Claude confirms on sheets | AutoShot or TransNetV2 | No |
| 3. Follow captions and graphics | Read the text, then track each box through every frame | PP-OCRv6, plus our own tracker | No |
| 4. Fit the motion | Turn positions into curves, times and overshoot | Our own version of the Frame Lens method | No |
| 5. Hear the words | Word-for-word text, then exact times | Cohere Transcribe 2, which gives its own exact times. For Hindi and English mixed, ElevenLabs Scribe with FuseAlign, untested on Hindi | No |
| 6. Hear the music | Take the voice off first, then find beats, loudness and effects | DBS-TIGER to split, Beat This!, ffmpeg, PE-A-Frame | Not for beats and loudness. Splitting and effects are untested |
| 7. Join it all | One timeline, with the gaps worked out | Our own format | No |
| 8. Look and explain | Sheets of every frame, full frames at key moments, crops of small text | Claude Opus 5.6 | No |
| 9. A second listener | Mood, humour, tone of voice, as an opinion only | Gemini | No |
| 10. Prove it | Rebuild, measure the copy with the same code, fix, repeat two or three times | Our own checker | No |

**Cost.** For a 30-second reel, 15 sheets with every frame plus 40 full-size frames is about 178,000 tokens. That is roughly $0.71 at Opus prices for one look, before its written answers. Every later turn sends the pictures again: about $0.04 with caching, or the full amount without. Sonnet 5.6 costs half as much, but was not tested. These are my own estimates.

### Why this and not something else

| Option | For | Against | Verdict |
| --- | --- | --- | --- |
| Send the video to Gemini or GPT-6.3 | Quick to build, and it hears the sound | At most 24 frames a second on Gemini. Published tests show weak cuts and timing. The numbers cannot be proved | Use it as a second opinion |
| Let Claude look, with no measuring | Superb on clean frames | It cannot hear. Untested on real footage | Part of the answer |
| Measure first, then Claude explains | Exact, repeatable, and works on a server and on a desktop | More tools to build and look after | My pick |
| Train our own motion model | Could reach further than any tool today | Months of research, needs graphics cards, and nobody has shown it works on captions | Later, once the first version produces training data |

### What I found no good tool for

1. **A full caption record:** every word's place, size, colour, timing and curve. I found no tool that offers all of it.
2. **A detector for whooshes, risers and hits in finished edits.** None was found.
3. **A "same style?" score checked against real people.** None was found.
4. **Learning a creator's style from several videos,** so habits are kept and accidents dropped. I found only one small tool that does.
5. **A test set with known answers.** Most makers report scores on their own clips.

Finding cuts, fitting curves and playing two videos side by side are no longer special. Free tools and HyperFrames already do them.

### What I would do first

Build the test set before choosing any tool.

1. Make about 50 edits by code, so every cut, caption, curve and beat is known.
2. Compress them the way social apps do.
3. Mark about 30 real reels by hand.
4. Run every tool, and Claude, on both sets. Keep the winner for each signal.

Without it, every pick in this guide is still a guess for real reels.

### Three choices this raises

| Choice | My pick | Why |
| --- | --- | --- |
| One reference video or several | Accept one, ask for three | One reel has too few shots to tell a habit from an accident |
| A graphics-card server now or later | Later | The first version can run without one. It matters for cutting out people and tracking many objects |
| What a skill should contain | Rules with reasons, the measured numbers, and a working example | Numbers alone do not fit new footage, and rules alone cannot be checked |

## Small details that quietly break things

None of these gives an error message. Each one makes a wrong answer look right. Items marked "checked" were reproduced on one Windows PC with ffmpeg 9.1.

### Getting frames

| Trap | What happens | Fix |
| --- | --- | --- |
| `fps=1` in ffmpeg (checked) | The picture labelled "second 0" is really frame 14, about half a second later | `fps=1:round=up` gives frames 0, 30, 60 |
| Rounding a time up (checked) | Asking for 3.334 s gives frame 101, not 100 | Ask for half a frame earlier: 3.316667 |
| `-vsync` (checked) | Removed in ffmpeg 9.0. Old scripts stop, and a script that hides errors reports "no frames" | `-fps_mode passthrough` |
| Saving every frame of a phone clip | ffmpeg can invent copies: 299 real frames became 1,260 pictures | `-fps_mode passthrough` |
| Jumping by frame number in OpenCV | On phone video, 32 of 43 frames were the wrong one | Read from start to end, and take each frame's own time |
| Sideways phone video | Some tools ignore the rotation note | Apply it yourself |

### Finding cuts

| Trap | What happens | Fix |
| --- | --- | --- |
| The usual ffmpeg scene setting of 0.3 or 0.4 (checked) | It compares brightness only. A cut between two pictures of similar brightness was missed at 0.4 and even at 0.08 | Use a trained detector, or compare colour too |
| A cut right after a fast pan | Missed, because the filter subtracts the earlier movement | Compare frames a few steps apart |
| A camera flash | Counted as a cut | Check whether the picture returns to the same shot |
| A slow dissolve | Never crosses the limit | Search for it separately over 5 to 30 frames |

### Colour and size

| Trap | What happens | Fix |
| --- | --- | --- |
| HD video with no colour label | Read with the old TV formula, so colours shift | Tell ffmpeg it is BT.709 |
| Shrinking with OpenCV's default | Thin text breaks up | Use area averaging, or crop instead |
| JPEG for screenshots and text | Coloured text smears, and the file can even be bigger | PNG for text and graphics |
| Shrinking the whole frame to save money | Small captions vanish | Send the whole frame small, plus a full-size crop |

### Sound

| Trap | What happens | Fix |
| --- | --- | --- |
| Plain extraction | A silent start is dropped, and everything lands early | Add `-af aresample=async=1:first_pts=0` |
| Mixing to one channel | Some stereo effects cancel to complete silence | Compare left and right first |
| Using the 16,000 Hz copy for music | Hi-hats and risers fade or vanish | Keep a full-quality copy for music |
| Trusting a beat tracker's times | A steady delay of more than a frame | Measure it once with a click track and subtract it |
| Telling a speech tool the language | One tool's invented text went [from 0% to 97%](https://arxiv.org/html/2612.19230) | Leave it on automatic, and test |

### Asking the model

| Trap | What happens | Fix |
| --- | --- | --- |
| No time on the frame | Claude receives no file details, so it cannot know when it happened | Write "Frame 12, t = 0.40 s" before each one. On a sheet, print the time on every small frame |
| More than 20 pictures in one request | A stricter size limit applies, 3,000 pixels a side | Keep frames under it |
| Silent shrinking | Positions it reports belong to the smaller picture | Ask for an error instead of a resize, or scale back |
| File names that give the answer away | The model reads "zoom\_in.png" and agrees | Use neutral names |
| Leading questions | It says yes | Ask it to describe |

### Twelve checks before trusting any number

1. Read the file's details and save them.
2. List every frame with its own time.
3. Check whether the frame rate changes.
4. Look for repeated frames.
5. Compare when picture and sound start.
6. Extract every frame once, named by its time.
7. Fix rotation and pixel shape.
8. Read the colour labels, and handle HDR on purpose.
9. Check for old interlaced footage.
10. Extract sound without losing the silent start.
11. Note the quality, and widen the error margins if it is poor.
12. Fetch three known frames in two different ways, and make sure they match exactly.

The last one is the most valuable. It catches most of the others.

## Glossary

| Word | Plain meaning |
| --- | --- |
| Aligner | A tool that takes known words and finds exactly when each one is spoken |
| Attention | How every piece of the input looks at the others and takes what it needs |
| Beat, downbeat | The pulse you tap along to. The downbeat is beat one of the bar |
| Bitrate | How much data the file spends on each second |
| Codec | The method used to squeeze picture or sound |
| Contact sheet | Many small frames on one picture |
| Diarisation | Working out who speaks when |
| Ducking | Turning music down while someone talks |
| Easing | How speed changes during a move |
| Encoder | The part of a model that turns pictures or sound into numbers |
| F1 score | One mark that punishes both misses and false alarms. Shown here out of 1 or 100 |
| Frame rate, fps | Pictures shown each second |
| Hallucination | Something the model says that is not there |
| J-cut, L-cut | The next sound starts before the picture changes, or the old sound carries on after it |
| Keyframe | In a file, a complete picture. In animation, a point where a value is set |
| LUFS | Loudness, measured the way people hear it |
| LUT | A colour recipe an editor applies to footage |
| MCP server | A standard plug that gives an AI agent extra tools |
| OCR | Reading text from a picture |
| Omni model | One model that takes text, picture and sound together |
| Onset | The exact moment a sound starts |
| Optical flow | A map of how each part of the picture moved between two frames |
| Overshoot | Going slightly past the target, then settling back |
| Patch | A small square of the picture that the model reads as one unit |
| PTS | A frame's own display time, stored in the file |
| Sampling | Keeping only some frames, or some measurements of the sound |
| Spectrogram | A picture of sound: time across, pitch up, brightness for loudness |
| Stagger | A small delay between items that animate one after another |
| Stem | One part of a mix, such as voice or drums |
| Token | One unit of input or output for a model, and what you pay for |
| Transient | A very short, sharp sound, such as a click or drum hit |
| VAD | A detector that says whether anyone is speaking |
| Variable frame rate | A video whose speed of frames changes along the way |
| Weights | The learned numbers that make up a model. They can have a different licence from the code |

## Sources

Most figures in the guide link to where they came from, or are marked as measured here. These are the sources that carry the most weight. All were read on 30 December 2026.

**How far to trust them.** Most 2026 papers here are early versions that nobody has repeated. Many scores are the makers' own. The main figures were checked in the source itself. Smaller details rest on research notes that cite the same pages.

**What the models accept**

- [Claude vision](https://platform.claude.com/docs/en/build-with-claude/vision), [Claude models](https://platform.claude.com/docs/en/models/overview) and the [Opus 5.6 system card](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card)
- [Gemini video](https://ai.google.dev/gemini-api/docs/video-understanding.md.txt) and [detail settings](https://ai.google.dev/gemini-api/docs/media-resolution.md.txt)
- [OpenAI video](https://developers.openai.com/api/docs/guides/tools-video-understanding.md) and [audio](https://developers.openai.com/api/docs/guides/audio-understanding.md)

**How well they see**

- [Moment-Video](https://arxiv.org/html/2606.02522), brief events
- [ReelCodeBench](https://arxiv.org/html/2611.36565), rebuilding motion-graphics clips
- [Animation2Code](https://arxiv.org/html/2606.28593) and [AnimWeb-Bench](https://arxiv.org/html/2611.09769), rebuilding animation
- [TransVLM](https://arxiv.org/html/2604.27975), [OmniShotCut](https://arxiv.org/abs/2604.24762) and [Vidi3](https://arxiv.org/abs/2612.21337), finding cuts
- [Timeline-Bench](https://arxiv.org/html/2609.35143), AI agents against professional editors

**Why they miss motion**

- [Which Way Did It Move?](https://arxiv.org/abs/2605.22823) and [REVEAL](https://arxiv.org/abs/2602.11244)
- [V-JEPA-LM](https://arxiv.org/abs/2611.17831) and the [two-stream model](https://arxiv.org/abs/2612.21727)

**Sound**

- [SoundCheck](https://www.micro1.ai/research/sound-check), whether audio models listen
- [Speech timing benchmark](https://github.com/nyrahealth/nyra_speech_timing_benchmark) and [Hush-Bench](https://huggingface.co/datasets/udgamlabs/hush-bench)
- [Beat This!](https://arxiv.org/html/2407.21658), beats
- [SyncRA](https://arxiv.org/html/2609.34363) and [TED](https://arxiv.org/html/2610.25352), sound and picture together

**Files and editing craft**

- [ffmpeg manual](https://ffmpeg.org/ffmpeg.html) and [filters](https://ffmpeg.org/ffmpeg-filters.html)
- [Yale Film Analysis](https://filmanalysis.yale.edu/editing/) and [Computational Film Analysis with R](https://cfa-with-r.netlify.app/)

---

# Part 2: Models that take video directly: what they really receive

All pages below were opened and read on 2026-12-30. Costs are calculated here from the vendor's own formula and price page, and nothing was run against a live API. "Test clip" means 30 s, 1080x1920, with sound. Input cost only: output and thinking tokens are extra everywhere.

## 1. Which current model families accept a video file, and is sound heard with the picture?

### Takeaway
Most families now accept a video file. Of the big Western labs only Anthropic (Claude) and xAI (Grok) are still image-only. Only some hear the soundtrack along with the frames: Gemini, GPT-6.3 Astra, Meta Muse, Qwen-Omni, MiMo, some ByteDance Seed models and TwelveLabs. Kimi, GLM, MiniMax, Nova 2 Lite and mainline Qwen (VL / Max) are silent or do not document sound.

### Cited Findings

| Family (current models) | Video file? | Sound with picture? | Source |
|---|---|---|---|
| Google Gemini 4: Carbon, Neon, Helium, Hydrogen; Gemini 3.8 / 3.6 Flash, 3.5 Flash-Lite | Yes | Yes. Default layers are `["frames","audio"]`, plus an optional `transcript` layer | [Models](https://ai.google.dev/gemini-api/docs/models.md.txt), [Video understanding](https://ai.google.dev/gemini-api/docs/video-understanding.md.txt) |
| OpenAI GPT-6.3 Astra | Yes, but only through the agentic `video_read` tool. It is the only OpenAI model that supports it | Yes. A read can return frames, audio or both | [Video understanding](https://developers.openai.com/api/docs/guides/tools-video-understanding.md) |
| Anthropic Claude: Fable 5.2, Opus 5.6, Sonnet 5.6, Haiku 5.5 | No. "All current Claude models support text and image input". In animated files only the first frame is used | No | [Models](https://platform.claude.com/docs/en/models/overview), [Vision](https://platform.claude.com/docs/en/build-with-claude/vision) |
| xAI Grok 4.7 | No. "Modalities: text, image → text" | No | [Grok 4.7](https://docs.grok.com/developers/models/grok-4.7.md) |
| Amazon Nova 2 Lite | Yes | No. "Audio tracks in videos are not processed or analyzed" | [Nova 2 guide](https://docs.aws.amazon.com/nova/latest/nova2-userguide/using-multimodal-models.md) |
| Alibaba Qwen4-Max, Qwen3.8 / 3.7, Qwen3-VL | Yes | No. "Understanding the audio of video files is not supported" | [Vision guide](https://www.alibabacloud.com/help/en/model-studio/vision.md) |
| Alibaba Qwen3.8-Omni-Flash, Qwen3.5-Omni | Yes | Yes. Picture and sound are billed separately | [Qwen-Omni](https://www.alibabacloud.com/help/en/model-studio/qwen-omni.md) |
| ByteDance Seed 2.x (international `dola-seed-2-1-turbo-260628`; the China docs use `doubao-seed-2-2-turbo-261215`) | Yes | "Some models" only | [Video](https://docs.byteplus.com/en/docs/modelark/video-understanding), [Audio](https://docs.byteplus.com/en/docs/ModelArk/audio-understanding), [China video page](https://docs.volcengine.com/docs/82379/1895586) |
| Moonshot Kimi K3.1 Pro, K3.2 Flash | Yes | Not documented. The page speaks only of "key frames" | [Kimi vision](https://platform.kimi.ai/docs/guide/use-kimi-vision-model.md) |
| Z.ai GLM-5.4, GLM-5.3-Flash (these replaced the separate "V" line) | Yes, by URL | Not documented for the API. The Flash page says the model understands "visuals, speech, subtitles" in an agent environment | [Chat API](https://docs.z.ai/api-reference/llm/chat-completion.md), [GLM-5.3-Flash](https://docs.z.ai/guides/vlm/glm-5.3-flash.md) |
| MiniMax M4, M3.1-Flash, M3 | Yes | Not documented. Audio-only files are rejected | [Chat API](https://platform.minimax.io/docs/api-reference/text-chat-openai.md), [Model matrix](https://platform.minimax.io/docs/guides/text-models-matrix.md) |
| Meta Muse Wonder 1.0, Spark 1.3, Ember 1.1 | Yes, MP4 only | Yes. But audio in Spark 1.3 is "currently not fully supported"; Meta's examples use Spark 1.2 | [Media understanding](https://dev.meta.ai/docs/media-understanding.md), [Models](https://dev.meta.ai/docs/models.md) |
| Xiaomi MiMo v2.6 Pro / Flash | Yes, by URL or Base64 | Yes. `audio_tokens` are counted alongside `video_tokens` | [MiMo video](https://mimo.mi.com/docs/en-US/quick-start/usage-guide/multimodal-understanding/video-understanding.md) |
| TwelveLabs Pegasus 1.6 | Yes | Yes: visuals, sounds, speech and on-screen text | [Pegasus 1.6](https://docs.twelvelabs.io/v1.3/docs/concepts/models/pegasus/pegasus-1-6.md), [Analyze guide](https://docs.twelvelabs.io/v1.3/docs/guides/analyze-videos-and-images.md) |
| NVIDIA Nemotron 3 Nano Omni 30B (open weights) | Yes | Yes, when `use_audio_in_video` is set | [Model card](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16) |

- OpenAI added `video_read` and native audio input on 11 December 2026. — [OpenAI changelog](https://developers.openai.com/api/docs/changelog.md)
- Gemini's agentic video mode shipped 1 September 2026, and automatic mode on 18 December 2026 with Gemini Helium. — [Gemini changelog](https://ai.google.dev/gemini-api/docs/changelog.md.txt)
- Gemini Decision 2 scores a video against 1 to 1,000 yes/no, choice or rubric questions at $0.10 per 1M input tokens with no output tokens. — [Video understanding](https://ai.google.dev/gemini-api/docs/video-understanding.md.txt), [Pricing](https://ai.google.dev/gemini-api/docs/pricing.md.txt)

### Inferences
- There are now two designs. **Fixed sampling**: you set the frame rate and every sampled frame goes into context (Gemini static, Qwen, Seed, MiniMax, MiMo). **Agentic reading**: the model picks time ranges, frame rate and crop itself (GPT-6.3 Astra, Gemini agentic). Agentic reading suits "look closer at this cut"; fixed sampling is the only one that guarantees coverage.
- Gemini Decision 2 looks like a cheap way to check a rendered result against a rubric. Not tested.

### Gaps
- Nova 2 Omni was announced in preview in December 2025 with audio and video input, but the [Bedrock model cards](https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards-amazon.md) list only Nova 2 Lite, Nova 2 Sonic and Nova 2.5 Sonic from that generation. Current status unconfirmed.
- Which exact Seed models hear audio inside a video was not found.

## 2. Frame rate, resolution, tokens, limits, offsets and timestamps

### Takeaway
Defaults are 1 or 2 frames per second, far too sparse for fast cuts. The highest documented ceiling is Gemini at 24 fps, then Qwen3.8-Omni ("up to 15 fps", with a conflicting 10 in the parameter reference), then 10 for Qwen and MiMo, and 5 for Seed and MiniMax. OpenAI documents no ceiling, but the model chooses the rate, not the caller.

### Cited Findings

| Model | Default fps | Max fps | Per-frame detail | Length and size | Time stamps / clipping |
|---|---|---|---|---|---|
| Gemini 3 and 4 (static mode) | 1 | **24**, range `(0, 24]` | 70 tokens per frame (low, medium, default) or 280 (high). Audio 25 tokens/s. Pixel size not published | File API 2 GB, inline under 100 MB, about 1 h at high or 3 h at low | `start_offset` / `end_offset` accept decimals such as `10.5s`. `MM:SS.sss` above 1 fps |
| GPT-6.3 Astra | Chosen by the model | No maximum in the schema | 32 px patches x 1.2. A 768x432 frame is 404 tokens before compression. Audio billed at 20 tokens/s | Files API 512 MB; image up to 30,000 patches | Every frame returns `timestamp_seconds`; reads take start, end, fps, size and **crop** |
| Qwen4-Max, Qwen3.8, 3.7, 3.6, 3.5 | 2 | 10, range [0.1, 10] | 32 px patches, frames merged in pairs. Up to 2,048,000 px per frame if raised | 2 s to 2 h, 2 GB by URL, Base64 under 10 MB (duration and size listed for 3.5 to 3.8) | `fps` also tells the model the spacing of an image list |
| Qwen3.8-Omni-Flash | 2 | "up to 15 fps" in the guide, but [0.1, 10] in the API reference | Up to 640 tokens per frame pair, 2,048 frames max. Audio 7 tokens/s | 2 h, 2 GB by URL, 64 files | Prompts for `mm:ss.xxx` output shown in the guide |
| ByteDance Seed 2.x | 1 | 5, range [0.2, 5] | 64 to 384 tokens per frame, 16 to 1,280 frames, 81,920 tokens per video by default (`max_video_tokens` can raise it) | URL or Base64 50 MB; Files API 512 MB; TOS bucket 2 GB | A text stamp such as `4.5 second` is placed before every frame |
| MiniMax M4, M3.1-Flash, M3 | 2 | 5, range [0.2, 5] | Longest side 504, 672 (default) or 1,288 px | 30 min, URL 50 MB, Files API 512 MB | Not documented |
| MiMo v2.6 | 2 | 10, range [0.1, 10] | About 300 tokens per frame pair by default, more on `max`; 131,072 tokens per video; 2,048 frames | URL 300 MB, Base64 50 MB | Timestamp tokens per frame pair |
| Amazon Nova 2 Lite | 1 | **Fixed at 1**; 960 frames max | Squashed "with distortion" to 672x672, 288 tokens per frame | 1 GB; under 16 min advised for high motion | Not documented |
| Meta Muse | "Backend-chosen" | `fps` field exists, no range given | Not documented | MP4 only | Not documented |
| Kimi K3 series | Not documented | Not documented | Dynamic; an estimate endpoint gives the count. Over 1920x1080 brings no gain | 500 s total per request, 100 MiB per file | Not documented |
| GLM-5.4, 5.3-Flash | Not documented | No parameter documented | Not documented | URL, 200 MB, MP4/MKV/MOV | Not documented |
| Pegasus 1.6 | Not documented | No parameter documented | 360x360 to 5184x2160 input | 2 h (4 h if only part is analysed), 10 GB | Returns timestamped segments and in-segment events |
| Claude (frames as images) | n/a | n/a | 28 px patches; a 1080x1920 frame is 2,691 tokens at full size | 600 images per request, 128 MB request, 3,000 px per side above 20 images | You must label frames yourself |

Sources: Gemini [video](https://ai.google.dev/gemini-api/docs/video-understanding.md.txt), [media resolution](https://ai.google.dev/gemini-api/docs/media-resolution.md.txt), [Google Cloud version](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/capabilities/video-understanding). OpenAI [guide](https://developers.openai.com/api/docs/guides/tools-video-understanding.md), [API reference](https://developers.openai.com/api/reference/resources/responses/methods/create.md), [image tokens](https://developers.openai.com/api/docs/guides/images-vision.md), [files](https://developers.openai.com/api/reference/resources/files/methods/create.md). Qwen [vision](https://www.alibabacloud.com/help/en/model-studio/vision.md), [Omni](https://www.alibabacloud.com/help/en/model-studio/qwen-omni.md), [Chat API reference](https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions.md). Seed [video](https://docs.byteplus.com/en/docs/modelark/video-understanding). MiniMax [Chat API](https://platform.minimax.io/docs/api-reference/text-chat-openai.md). MiMo [video](https://mimo.mi.com/docs/en-US/quick-start/usage-guide/multimodal-understanding/video-understanding.md). Nova [guide](https://docs.aws.amazon.com/nova/latest/nova2-userguide/using-multimodal-models.md). Meta [response schema](https://dev.meta.ai/docs/api-reference/responses/schemas.md). Kimi [vision](https://platform.kimi.ai/docs/guide/use-kimi-vision-model.md), [upload](https://platform.kimi.ai/docs/api/files-upload.md). GLM [Chat API](https://docs.z.ai/api-reference/llm/chat-completion.md). Pegasus [1.6](https://docs.twelvelabs.io/v1.3/docs/concepts/models/pegasus/pegasus-1-6.md). Claude [vision](https://platform.claude.com/docs/en/build-with-claude/vision).

**Details that matter**
- Gemini "never upsamples above the source video's native frame rate", and each sampled frame also costs timestamp tokens (about 5 for an `MM:SS` stamp). — [Google Cloud docs](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/capabilities/video-understanding)
- Custom `fps` works only in Gemini's `static` mode and cannot be combined with `auto`. Helium defaults to `auto`, which sends short clips to static at 1 fps. — [Video understanding](https://ai.google.dev/gemini-api/docs/video-understanding.md.txt)
- Google advises `high` resolution only for reading dense text or small details in frames. — [Media resolution](https://ai.google.dev/gemini-api/docs/media-resolution.md.txt)
- The `video_read` tool object has only `type` and `execution`, so the caller has no fps setting. In `client` mode the model asks your app for a range, fps, size and crop, and your app returns the frames and audio, so the original never has to be uploaded. — [API reference](https://developers.openai.com/api/reference/resources/responses/methods/create.md), [guide](https://developers.openai.com/api/docs/guides/tools-video-understanding.md)
- OpenAI "encodes video frames together to reduce overall token usage" (the `compression` value, for example 0.05). The size of the saving is not published. — [GPT-6.3 Astra guide](https://developers.openai.com/api/docs/guides/latest-model/gpt-6.3-astra.md)
- Qwen4 "samples 2 frames per second and groups consecutive sampled frames into pairs", then attends within each pair. — [Qwen4 launch post](https://huggingface.co/blog/qwen4)

**Conflicts between official pages**
- Gemini: the video page still quotes 66 / 258 tokens per frame and 32 audio tokens/s, and the tokens page says 263 tokens/s for video. The media-resolution page and Google Cloud docs give 70 / 280 for Gemini 3 and newer, with 66 / 258 only for older models. The newer figures are used here.
- Qwen3.8-Omni: 15 fps in the guide, 10 in the parameter reference. The reference also lists the "extract at this rate" use of `fps` for Qwen-VL and MiniMax but not for Omni, so the rate may only take effect for frames you extract yourself. Needs a live test.
- MiniMax: default 2 fps on MiniMax's own API, 1 fps when the same models are called through Alibaba.

### Inferences
- Time between samples: 1 fps = 1,000 ms, 2 = 500, 5 = 200, 10 = 100, 15 = 67, 24 = 42. Typical short-form footage is 30 fps (33 ms per frame). A 300 ms text pop gets about 7 samples at 24 fps, 3 at 10 fps and 1 or 2 at 5 fps, so **no hosted model at its documented limit can recover an easing curve or frame-exact cut from a 30 or 60 fps clip by itself**. Cut times, motion curves and beats should come from ordinary signal processing, with the model used to name and explain them.
- Possible workaround: slow the clip before upload (30 fps footage retimed to play at 24 fps or less) so every original frame is sampled, and send the sound separately. Untested.
- Pair-merging (Qwen, MiMo, and MiniMax's pixel formula divides frames by 2) means a cut landing inside a pair is blended into one token group, which should blur cut timing.
- Nova 2 Lite is a poor fit: fixed 1 fps, no sound, and it distorts 9:16 frames into squares.
- Client-side `video_read` is the best match for a tool that already runs FFmpeg locally: exact timestamps, cropping onto captions, nothing uploaded in full.

### Gaps
- OpenAI's practical fps ceiling, maximum video length and compression saving are not published.
- Seed's per-frame token table could be read only as unordered text; the 64 to 384 range is stated, but how it falls as frames increase is not confirmed.
- Kimi, GLM, Pegasus and Meta publish no sampling rate.

## 3. What the 30-second 1080x1920 clip costs

### Takeaway
At default settings the clip costs from about a tenth of a cent to about three cents on fixed-sampling models. At 24 fps the Gemini 4 models cost from $0.08 (Helium, default detail) to $0.82 (Carbon, high detail). Qwen3.8-Omni costs about $0.013 at 10 fps and $0.020 at 15 fps. GPT-6.3 Astra is far dearer if it reads densely, and Claude costs about $0.32 for only one frame per second.

### Cited Findings (prices)
- Gemini input per 1M tokens: Carbon $4.00, Neon $3.00, Helium $1.50, 3.5 Flash-Lite $0.30. — [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing.md.txt)
- GPT-6.3 Astra: $8 input; the **whole request** moves to $16 above 272,000 input tokens. — [Model page](https://developers.openai.com/api/docs/models/gpt-6.3-astra.md)
- Claude: Fable 5.2 $8, Opus 5.6 $4, Sonnet 5.6 $2, Haiku 5.5 from $0.10. — [Models](https://platform.claude.com/docs/en/models/overview)
- Qwen3.8-Omni-Flash $0.15 and Qwen4-Max $1.50 (Singapore, International). — [Alibaba pricing](https://www.alibabacloud.com/help/en/model-studio/model-pricing.md)
- MiMo v2.6 Pro $0.435, Flash $0.14. — [MiMo pricing](https://mimo.mi.com/docs/en-US/price/pay-as-you-go.md)
- Seed 2.1 Turbo $0.50. — [BytePlus pricing](https://docs.byteplus.com/en/docs/ModelArk/1544106)
- Nova 2 Lite $0.30 (N. Virginia). — [AWS price data](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/bedrock/USD/current/bedrock.json), used by the [Bedrock pricing page](https://aws.amazon.com/bedrock/pricing/)
- Pegasus 1.6: $1.75 per hour of video plus $7.50 per 1M output tokens. — [TwelveLabs pricing](https://www.twelvelabs.io/pricing)
- For models with no published token formula: MiniMax M4 $0.80 ([pricing](https://platform.minimax.io/docs/guides/pricing-paygo.md)); GLM-5.4 $1.40, GLM-5.3-Flash $0.15 ([pricing](https://docs.z.ai/guides/overview/pricing.md)); Muse Wonder $4.00, Spark $1.25, Ember 1.1 $0.07 ([pricing](https://dev.meta.ai/docs/pricing-rate-limits.md)).

### Inferences (arithmetic, not vendor-quoted)

| Model and setting | Working | Tokens | Input cost |
|---|---|---|---|
| Gemini, default (1 fps, 70 tok) | 30x70 + 30x25 | 2,850 (3,000 with stamps) | Carbon $0.012, Helium $0.0045 |
| Gemini, 1 fps, high (280 tok) | 30x280 + 750 | 9,150 (9,300) | Carbon $0.037, Helium $0.014 |
| Gemini, 24 fps, default | 720x70 + 750 | 51,150 (54,750) | Carbon $0.22, Helium $0.082 |
| **Gemini, 24 fps, high** | 720x280 + 750 | 202,350 (205,950) | **Carbon $0.82, Neon $0.62, Helium $0.31, Flash-Lite $0.06** |
| Qwen3.8-Omni-Flash, 2 fps | 30 pairs x 594 + 2 + 30x7 | 18,032 | $0.0027 |
| Qwen3.8-Omni-Flash, 10 fps | 150 x 594 + 2 + 210 | 89,312 | $0.013 |
| Qwen3.8-Omni-Flash, 15 fps | 225 x 594 + 2 + 210 | 133,862 | $0.020 |
| Qwen4-Max, 2 fps (no sound) | 30 pairs x 720 + 2 | 21,602 | $0.032 |
| Qwen4-Max, 10 fps (no sound) | 150 x 405 + 2 (frames shrink to 480x864) | 60,752 | $0.091 |
| MiMo v2.6 Pro, 2 / 10 fps | Vendor script, `default` detail | 8,622 / 42,642 | $0.0038 / $0.019 |
| Seed 2.1 Turbo, 1 / 5 fps | At most 384 tokens per frame | up to 11,520 / 57,600 | up to $0.006 / $0.029 |
| Nova 2 Lite, fixed 1 fps | Vendor table | 8,640 | $0.0026 |
| Pegasus 1.6 | 30/3600 x $1.75 | n/a | $0.015 |
| GPT-6.3 Astra, 2 fps at 432x768 | 60x404 + 30x20 | 24,840 | $0.20 |
| GPT-6.3 Astra, 10 fps at 432x768 | 300x404 + 600 | 121,800 | $0.97 |
| GPT-6.3 Astra, 24 fps at 432x768 | 720x404 + 600, long-context rate | 291,480 | $4.66 |
| Claude Opus 5.6, 1 fps full size | 30x2,691 | 80,730 | $0.32 |
| Claude Opus 5.6, 600 frames (20 fps) at 540x960 | 600x700 | 420,000 | $1.68 |

- Gemini "with stamps" adds 5 tokens per frame from Google Cloud's `MM:SS` figure. Stamps above 1 fps are longer (`MM:SS.sss`), so real counts will be slightly higher.
- Astra figures are **before compression**, so treat them as upper bounds for a single pass; repeat reads add to them. Full-size frames (2,448 tokens) at 24 fps would be 1.76M tokens, over its 922,000 input limit.
- Qwen4-Max uses the vendor's estimator with its "other models" settings, which are not confirmed for Qwen4-Max by name.
- Claude at full size fits about 370 frames in its 1M window, not 600.
- A sensible pattern is one cheap whole-clip pass, then short high-rate reads around each detected cut. For example, one second at 24 fps high on Gemini Carbon is 24x280 + 25 = 6,745 tokens, about $0.027.

### Gaps
- No clip cost is given for Kimi (its price table did not load), GLM, MiniMax or Meta, because they do not publish a video token formula. Kimi and Meta offer a counting endpoint.

## 4. Which coding agents can open a video file directly?

### Takeaway
Codex (with GPT-6.3 Astra), Antigravity CLI, Kimi Code, Qwen Code and Muse Code can take a video. Claude Code and Grok Build (formerly Cursor) see only images, so they need extracted frames.

### Cited Findings

| Agent | Opens video? | Evidence |
|---|---|---|
| Claude Code | **No** | Read handles text, images, PDFs and Jupyter notebooks — [Tools reference](https://code.claude.com/docs/en/tools-reference.md). The changelog has no video-reading entry — [Changelog](https://raw.githubusercontent.com/anthropics/claude-code/main/CHANGELOG.md) |
| OpenAI Codex and ChatGPT Work | **Yes**, with GPT-6.3 Astra: MP4 or WebM up to 512 MB, on Plus, Pro, Business and Enterprise | [OpenAI Help](https://help.openai.com/en/articles/20001708-analyze-uploaded-videos-with-video-understanding) |
| Codex CLI specifically | Unconfirmed. Its docs show only `codex -i` with images | [Image inputs](https://learn.chatgpt.com/docs/image-inputs.md) |
| Google Antigravity CLI | **Yes**: paste MP4, MOV, WebM or AVI. Since 1.5.27 (9 Dec 2026) `agy acp` also accepts audio, video and PDF prompts | [Prompting](https://antigravity.google/docs/cli/prompting/), [Changelog](https://antigravity.google/docs/changelog/) |
| Antigravity Agent hosted in the Gemini API | **No**: "Audio, video, and document inputs are not supported at the moment" | [Antigravity Agent](https://ai.google.dev/gemini-api/docs/antigravity-agent.md.txt) |
| Gemini CLI | Docs list text, images, audio and PDF, not video. Now for enterprise licences only | [File tools](https://raw.githubusercontent.com/google-gemini/gemini-cli/main/docs/tools/file-system.md), [README](https://github.com/google-gemini/gemini-cli) |
| Cursor, now Grok Build | **No**: image input only. Staff said in September 2026 that video attachments were in internal testing | [Prompting](https://docs.grok.com/build/agents-window/agent/prompting.md), [Forum](https://forum.cursor.com/t/pass-native-video-to-gemini-flash-in-agent-chat/171007) |
| Kimi Code | **Yes**: `Read` sends video to the model, up to 100 MB and 500 s | [Tools](https://github.com/MoonshotAI/kimi-code/blob/main/docs/en/reference/tools.md), [Interaction](https://github.com/MoonshotAI/kimi-code/blob/main/docs/en/guides/interaction.md) |
| Qwen Code | **Yes**, if the active model supports video | [File tools](https://github.com/QwenLM/qwen-code/blob/main/docs/developers/tools/file-system.md) |
| Meta Muse Code | **Yes**: MP4 and MOV for supported models, since 1.4.14 | [Changelog](https://dev.meta.ai/docs/muse-code/changelog.md) |

- **Qwen Code already turns a video into a skill.** `/learn ./tutorial.mp4 focus on deployment` writes a project skill. — [Commands](https://github.com/QwenLM/qwen-code/blob/main/docs/users/features/commands.md). Its design note says it sends the whole file to the model, writes one `SKILL.md` and a timestamped `references/source.md` marked "source-grounded, not execution-verified", rejects YouTube pages, limits local files to 10 MB, and does no frame extraction or transcription. — [Design note](https://github.com/QwenLM/qwen-code/blob/main/docs/design/learn-video-input.md)

### Inferences
- A finished skill cannot assume the user's agent can watch a video. Anything it must see should ship as still frames, contact sheets and written numbers.
- Qwen Code's `/learn` targets tutorials ("primary workflow", prerequisites, procedure), not visual style, and does not measure anything. It is the closest shipped equivalent found here and worth testing.

### Gaps
- Whether the Codex CLI, as opposed to the app, accepts video was not confirmed. A GitHub code search of `openai/codex` for `video_read` and `input_video` returned nothing, which is weak evidence.
- OpenCode, Copilot, Devin and other agents were not checked.

## 5. Open-weight models that run on a consumer GPU or a Mac

### Takeaway
Several strong Apache 2.0 models take video and fit in roughly 8 to 40 GB at 4-bit. Frame rate is a local setting, so there is no vendor ceiling, but defaults are 1 to 4 fps and runtime support for video and sound is patchy. No current mainstream open model found is documented as trained for high frame rates.

### Cited Findings

| Model | Released | Licence | Video / sound | Sampling | 4-bit size |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | 3 Dec 2026 | Apache 2.0 | Video, no sound | 2 fps default, `fps` adjustable (documented for vLLM) | about 35 GB |
| Qwen3.8-27B | Aug 2026 | Apache 2.0 | Video, no sound | 2 fps default, adjustable in vLLM | about 17 GB |
| Muse Glimmer 1.5 30B | 10 Dec 2026 | Apache 2.0 | Video, no sound | Not documented | about 16 GB |
| MiniCPM-o 5.5 (35B-A3B) | 28 Dec 2026 | Apache 2.0 | Video and sound, built for live use | 1 frame per 1 s unit; "high refresh rate mode" uses `stack_frames=5` | about 21 GB; 7.58 GiB in memory with its on-device scheduler (M4 iPad) |
| WeMM-Video 2B to 35B (Tencent) | 17 Nov 2026 | Apache 2.0 | Video **and original soundtrack** | 2 fps, 128 frames max by default; `fps`, `max_frames`, `total_pixels` adjustable | 9B: about 11 GB plus 2 GB sound and 1 GB vision encoders ([files](https://huggingface.co/tencent/WeMM-Video-9B-GGUF)) |
| Gemma 4 E2B, E4B, 12B | Mar to Jun 2026 | Apache 2.0 | Video as frames; sound is a separate input | 60 s max at 1 fps; audio 30 s max | 7 GB (12B) |
| Nemotron 3 Nano Omni 30B | Apr 2026 | NVIDIA Open Model Agreement | Video and sound | 1080p: 1 fps / 128 frames; 720p: 2 fps / 256 frames; 2 min max | not checked |
| Qwen3-Omni-30B-A3B | Sep 2025 | "other" on Hugging Face | Video and sound | not checked | not checked |

Sources: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [Muse Glimmer docs](https://dev.meta.ai/docs/muse-glimmer.md), [MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) and its [Transformers guide](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md), [WeMM-Video](https://github.com/Tencent/WeMM-Video), [Gemma 4 card](https://ai.google.dev/gemma/docs/core/model_card_4), [Nemotron card](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16). Sizes are from the Hugging Face file lists for [Qwen4 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [Qwen3.8 GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), [Glimmer GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), [MiniCPM-o GGUF](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf), [Gemma GGUF](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf).

**Runtimes**
- llama.cpp now accepts video. `--video-fps` defaults to 4.0 with no stated maximum, and `--video-timestamp-interval` defaults to 5,000 ms and can be lowered. Soundtrack is passed only to "models that hear their video (LFM3-Omni)". — [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- MLX-VLM on Apple Silicon has a `--fps` flag and shows video for Glimmer 1.5; its supported list also names Qwen2-VL, Qwen2.5-VL and MiniMax M3. — [MLX-VLM](https://github.com/Blaizzy/mlx-vlm)
- Muse Glimmer 1.5 video needs a **patched Transformers**; Meta lists vLLM, SGLang and llama.cpp as not supported for video. — [Engine support](https://dev.meta.ai/docs/muse-glimmer/deploy.md)
- WeMM-Video needs a runtime patch for vLLM or SGLang. — [WeMM-Video-9B](https://huggingface.co/tencent/WeMM-Video-9B)
- Open but too large for a consumer machine: Muse Spark Open (816B, Muse Model License) and Kimi K3.1 Pro (its own licence). — [Muse Spark Open](https://dev.meta.ai/docs/muse-spark-open.md), [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
- The only model found that was designed for high frame rate is F-16, a 2025 research model working at 16 fps. Its abstract says higher frame rates "considerably enhance video understanding" and that sampling at 2 fps or less loses critical visual information. Whether its weights are public was not checked. — [arXiv 2503.13956](https://arxiv.org/abs/2503.13956)

### Inferences
- Qwen3.8-27B (about 17 GB) looks like the safest first local test: Apache licence, mature tooling, adjustable frame rate. WeMM-Video-9B is the most interesting because it hears the soundtrack, but it needs a patched server.
- Raising fps locally is allowed but may not help: models trained mostly around 2 fps are off their usual input at 24 or 30. This needs a test, not an assumption.
- Local licences here are friendly to an open-source app, except NVIDIA's and Meta's Muse Model License, which need reading first.

### Gaps
- No speed or memory figure for this exact clip was found for any model on a normal GPU or Mac.
- Whether llama.cpp video works with Qwen4 or Qwen3.8 specifically was not confirmed.
- NVIDIA's `nemotron-labs-audio-visual-flamingo` exists on Hugging Face; its licence and sampling were not checked.

## 6. What the vendors themselves warn about

### Takeaway
Google, OpenAI, Amazon and Tencent all say in writing that brief events, fast motion or small text can be missed. OpenAI also says its timestamps can be wrong.

### Cited Findings
- **OpenAI:** "It can miss brief events, fast motion, or small text." It also says timestamps, transcriptions and speaker labels may be inaccurate, and that asking for more detail does not guarantee rapid motion will be recognised. — [OpenAI Help](https://help.openai.com/en/articles/20001708-analyze-uploaded-videos-with-video-understanding)
- **OpenAI (API):** the requested interval does not show which frames came back, so check each `timestamp_seconds`; if a result is missing, treat coverage as unknown. — [Changelog](https://developers.openai.com/api/docs/changelog.md), [Guide](https://developers.openai.com/api/docs/guides/tools-video-understanding.md)
- **Google:** default 1 fps sampling may miss details in videos with rapid motion or quick scene changes. It recommends a higher frame rate for fast action, and agentic mode for short high-motion clips. — [Video understanding](https://ai.google.dev/gemini-api/docs/video-understanding.md.txt), [Google Cloud docs](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/capabilities/video-understanding)
- **Google (sound):** models may make mistakes recognising sound that is not speech, and audio is processed at 1 Kbps, single channel. — [Google Cloud docs](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/capabilities/video-understanding)
- **Amazon:** keep high-motion video under 16 minutes; a 60 fps source does no better than 30 fps because sampling is 1 fps; small text and precise positions are weak. — [Nova 2 guide](https://docs.aws.amazon.com/nova/latest/nova2-userguide/using-multimodal-models.md)
- **Alibaba and ByteDance** both tell users to raise `fps` for fast scenes; ByteDance says low sampling can cause misjudgment. — [Qwen vision](https://www.alibabacloud.com/help/en/model-studio/vision.md), [Seed video](https://docs.byteplus.com/en/docs/modelark/video-understanding)
- **Tencent:** lower sampling "may miss brief actions or cuts", and adding frames alone spreads the same pixel budget thinner. — [WeMM-Video](https://github.com/Tencent/WeMM-Video)
- **Anthropic:** coordinates and localisation are approximate, and counts may be imprecise. — [Vision](https://platform.claude.com/docs/en/build-with-claude/vision)

### Inferences
- Google's mono 1 Kbps figure and its non-speech warning are reasons not to trust Gemini for beat grids or sound-effect timing. Measure those from the audio file.
- No vendor claims frame-accurate cut detection, easing recovery or beat sync. A pipeline that needs those numbers has to measure them and give them to the model as facts.

### Gaps
- No vendor publishes measured accuracy for cut timing, easing or beat alignment.

---

# Part 3: How well AI perceives video: benchmark evidence

Reading guide
- Every number below was read from the paper's own table or text (arXiv HTML) or the project page, unless marked UNCONFIRMED. Dates are the arXiv version read.
- "Human" is the paper's own human baseline. "No human baseline" means the paper reports none.
- "Newer models?" says whether later models were tested on the same benchmark, as far as I could find. Coverage of this check is limited: I checked project pages and ran searches, not every citing paper.
- Model eras matter. Rough order: Gemini 2.5 Pro / GPT-5 (2025) -> Gemini 3 Pro, GPT-5.4, Opus 4.6 (early to mid 2026) -> GPT-5.6, Opus 5, Gemini 3.5 to 3.8 Flash (mid to late 2026) -> GPT-6 Astra, GPT-6.1 Sol, Opus 5.5, Gemini 4 Argon, Claude Fable 5.1/5.2 (autumn 2026).

## Summary map: what models see reliably, poorly, and not at all

### Takeaway
Current models read still content (words, layout, colour names, scene content) well and lose accuracy as soon as the answer depends on how something changes over time. The best late-2026 models have reached human level on naming camera moves, but motion, timing, counting, tempo and named animation types remain weak, and for hard cuts a small dedicated detector still beats the VLMs tested so far.

### Cited Findings

| Skill | Best model result found | Human | Verdict | Source |
|---|---|---|---|---|
| Camera move naming (pan, tilt, zoom, dolly) | GPT-6 Astra (high) 81.6% average over 3 benchmarks; Gemini 3.5 Flash 62.5; Opus 4.8 55.8 | 80.4 | Good, but only in the newest model | [CameraVLM Table 1, 12 Oct 2026](https://arxiv.org/html/2610.17242) |
| Hard cuts and transitions, detection | Gemini 3 Pro segment F1 0.549 on public data at 5 fps; TransNetV2 0.752; AutoShot 0.751; TransVLM 0.783 | none | VLM poor, dedicated detector good | [TransVLM Table 3, v2 4 Aug 2026](https://arxiv.org/html/2604.27975) |
| Editing technique naming (J/L/jump/smash/match cut) | Gemini 2.5 Pro 34.65%, 5 options so 20% chance | not tabulated | Poor | [VEBench Table 2, 8 May 2026](https://arxiv.org/html/2605.03276) |
| Brief events | Seed-2.0-Pro 39.6%; Gemini 3.1 Pro 38.3% at 5 fps | 84.3 | Poor | [Moment-Video Tables 2, 3, 20 Nov 2026](https://arxiv.org/html/2606.02522) |
| Minimal pairs differing only in time | Gemini 3 Pro 48.2% (56.2% at 5 fps) | 98.2 | Poor | [TimeBlind Tables 2, 6, v4 8 Sep 2026](https://arxiv.org/html/2602.00288) |
| Counting repetitions | Gemini 3 Flash 42.1% exact | none | Poor | [PushupBench Table 1, 25 Apr 2026](https://arxiv.org/html/2604.23407) |
| Named entrance animation (32 types) | best 10.67% over all elements | none | Close to blind | [GraphicDesignBench Table 40, 7 Apr 2026](https://arxiv.org/html/2604.04192) |
| Rebuilding motion as code | temporal similarity max 0.32 vs appearance 0.84 | not on same scale | Poor | [Animation2Code Table 2, v3 6 Dec 2026](https://arxiv.org/html/2606.28593) |
| Rebuilding short reels as code | GPT-6 Astra: text 79.0, layout 80.5, style 79.5, motion 65.2, timing 73.4 | none | Static good, motion weaker | [ReelCodeBench Table 1, 26 Nov 2026](https://arxiv.org/html/2611.36565) |
| Reading text on screen | Gemini 2.5 Pro 83 to 92% recognition/QA | none | Good | [MME-VideoOCR Table 3, v3 17 Aug 2026](https://arxiv.org/html/2505.21333) |
| When text appears or changes | 41% temporal grounding, 57% change detection (Gemini 2.5 Pro) | none | Poor | same, Table 4 |
| Font style (bold, italic etc.) | 33.6% best, 25% chance | not checked | Near blind | [FontBench, 9 Mar 2026](https://arxiv.org/html/2603.08497) |
| Colour naming | 94 to 100% | not checked | Reliable (names, not hex) | same |
| Music tempo | Gemini 4 Argon 12.5%, Gemini 3.8 Flash 18.8%, Qwen 3.8 Omni Flash 64%, simple non-AI script 63% | experts agree 79% | Poor except one model | [SoundCheck, 17 Dec 2026](https://www.micro1.ai/research/sound-check) |
| Audio-video sync yes/no | five open omni models 41 to 50%, below 55.6% majority baseline | none | Blind (open models) | [AVTrace Table 3, 17 Sep 2026](https://arxiv.org/html/2609.19991) |
| Pacing and craft in agent-made edits | best agent wins or ties a pro edit 24.4% of the time | n/a | Poor | [Timeline-Bench Table 1, 28 Sep 2026](https://arxiv.org/html/2609.35143) |

### Inferences
- The split is static versus temporal, not easy versus hard. Three independent video-to-code benchmarks (Animation2Code, AnimWeb-Bench, ReelCodeBench) and WebVR all show motion as the lowest dimension for nearly every model.
- For a pipeline: let the model describe content, layout, on-screen words and camera moves; measure cut times, tempo, beat offsets, easing curves and exact colours with deterministic tools; give the model those measurements as text.
- Progress is fast and uneven. Camera-move naming went from 56.7% (Gemini 2.5 Pro, May 2025, CineTechBench) to 83.2% (GPT-6 Astra, Oct 2026, same benchmark), so any "models cannot see X" claim older than about six months needs re-testing.

### Gaps
- No benchmark covers the full target task: take a finished short vertical video and return cut list, transitions, caption animation, easing, colour, layout, beat sync and pacing. I searched with several phrasings and found none.
- Claude Fable 5.2 (the newest model seen on any leaderboard) appears only on BVB (3D scene rebuild), not on any editing or motion perception benchmark I found.

## Which benchmarks test each skill, and best model versus human?

### Takeaway
Shot detection, camera, brief events, counting, temporal grounding, OCR and AV sync each have a usable benchmark. Easing, caption animation and beat-to-cut alignment do not have a dedicated perception benchmark; the nearest evidence is from motion-graphics reconstruction.

### Cited Findings

**Shot boundaries and transitions**
- TransVLM benchmark: 5,215 re-annotated videos, 45,239 transitions, includes the AutoShot short-video set. General VLMs were run at 5 fps. Public data, segment F1 / mean boundary error: Gemini 2.5 Pro 0.542 / 3.62 s; Gemini 3 Pro 0.549 / 2.18 s; Qwen3-VL-32B 0.370 / 3.96 s; PySceneDetect content 0.686 / 1.08 s; TransNetV2 0.752 / 1.87 s; AutoShot 0.751 / 1.78 s; TransVLM 0.783 / 1.58 s. — [TransVLM Table 3](https://arxiv.org/html/2604.27975)
- The picture reverses on synthetic data heavy in dissolves, wipes and long effects: segment F1 AutoShot 0.299, TransNetV2 0.194, Gemini 3 Pro 0.588, Qwen3-VL-32B 0.735, TransVLM 0.895. The authors conclude that VLMs miss instant cuts but have some ability on gradual transitions. — [TransVLM Table 3 and section 6](https://arxiv.org/html/2604.27975)
- Adding optical flow raised public F1 from 0.694 to 0.783, evidence that VLMs lack low-level motion cues. — [TransVLM Table 4](https://arxiv.org/html/2604.27975)
- OmniShotCut (NeurIPS 2026; 114 modern internet videos incl. vlogs, anime, shorts; 2-frame tolerance): overall F1 PySceneDetect 0.755, TransNetV2 0.814, AutoShot 0.815, OmniShotCut 0.881. Transition start/end overlap (IoU) is only 0.183, 0.193, 0.253, 0.644, and jump-cut ("sudden jump") accuracy 0.417, 0.262, 0.455, 0.759. It names transition type with 0.827 accuracy. No VLMs tested. — [OmniShotCut Table 1, v2 21 May 2026](https://arxiv.org/html/2604.24762)
- The same paper notes humans are themselves unreliable at the exact start and end frames of fades and dissolves. — [OmniShotCut section 1](https://arxiv.org/html/2604.24762)
- Cut counting (VidComposition Cut-C, multiple choice): human 87.5%; best model 58.6% (Gemini 1.5 Pro); GPT-4o 34.5%; Qwen2-VL-72B 3.4%; random 25.2%. Models are 2024 era. — [VidComposition Table 2, v5 25 Nov 2025](https://arxiv.org/html/2411.10979)
- Newer models? No published test of GPT-6, Gemini 3.5+/4 or Claude on cut detection found.

**Camera movement**
- Average of CameraBench / CineTechBench / ShotBench: GPT-6 Astra (high) 82.50 / 83.19 / 79.09 = 81.59; human (48 participants incl. filmmakers) 76.20 / 77.61 / 87.30 = 80.37; Gemini 3.5 Flash 62.50; Claude Opus 4.8 55.80; Qwen3.5-9B 55.16; the paper's own 9B CameraVLM 82.52. — [CameraVLM Table 1](https://arxiv.org/html/2610.17242)
- Per move, GPT-6 (high) vs human: pan 85.8 vs 70.4; tilt 86.8 vs 81.0; zoom 83.1 vs 82.1; dolly 77.9 vs 71.6; truck 80.5 vs 80.0; static 82.0 vs 87.3; roll 83.6 vs 89.5; shake 91.2 vs 66.7. Weakest for other models are crane, dolly, truck. — [CameraVLM Table 8](https://arxiv.org/html/2610.17242)
- Cutting input from the default to 64 and 32 frames costs CameraVLM 4.35 and 7.01 points on CineTechBench. — [CameraVLM Table 7](https://arxiv.org/html/2610.17242)
- 2025 baseline for scale of progress: Gemini 2.5 Pro 56.69 and GPT-4o 50.00 on CineTechBench camera movement; Gemini 2.5 Pro scored 14.29 on zoom and 45.16 on rotation. — [CineTechBench Table 2, 21 May 2025](https://arxiv.org/html/2505.15145)
- Contradicting signal on use, not naming: when agents matched clips to storyboards, deleting the camera-movement field changed their score by 1 point while deleting the prose description cost 27. Human editors treat those cinematic fields as primary. — [AgenticVBench section 4, 26 May 2026](https://arxiv.org/html/2605.27705)

**Cinematography (stills-like properties)**
- ShotBench (3,572 QA): GPT-4o 59.3% average; shot framing 83.1, shot size 69.3, lens size 48.9, lighting condition 48.0, camera movement 48.3. — [ShotBench Table 2, 27 Jun 2025](https://arxiv.org/html/2506.21356)
- Validity warning: RefineShot found ambiguous answer options and revised 961 ShotBench questions. — [RefineShot section 3, 2 Oct 2025](https://arxiv.org/html/2510.02423)

**Fine and fast motion**
- Moment-Video (1,000 human-verified QAs, 34 models): human 84.33 (200-question sample); Seed-2.0-Pro 39.6; Gemini 3 Flash 37.0 at 8 fps; Gemini 3.1 Pro 36.3 at 8 fps; GPT-5.4 29.8 at 8 fps and 20.4 at 1 fps (capped at 50 frames). GUI recordings: human 82.8, best closed model at default/8 fps 37.6. — [Moment-Video Tables 2, 11, 13](https://arxiv.org/html/2606.02522)
- Missing frames are not the whole cause: at 8 fps, human reviewers judged 278 to 291 of 300 samples had enough evidence in the frames given, yet models got only 21.2 to 31.6% of those right. — [Moment-Video section 5 and Appendix 7.2](https://arxiv.org/html/2606.02522)
- FPS-Bench (CVPR 2026, 1,000 questions that need at least 4 fps, average 6.8): human 72.2; GPT-4o 31.8; Qwen3-VL-32B 30.7; Gemini 2.5 Pro 28.9; random 25.0. Slowing the video or raising fps did not close the gap. — [FPS-Bench project page](https://kartiksharma907.github.io/FPSBench). The CVF PDF returned 403, so this is from the authors' page, not the paper. Newer models? None found.
- VideoACE (18 Nov 2026, 1,000 questions, median evidence 0.90 s) reports much higher scores: Gemini 4 Argon 80.8 single pass, 88.1 with tools; Gemini 3.8 Flash 75.4 -> 86.4; Gemini 3.6 Flash 65.6 -> 79.8. Counting stays weakest: 42.9 -> 69.0 for Gemini 4 Argon. — [VideoACE Tables 2, A1](https://arxiv.org/html/2611.24184). Caution: Gemini 4 Argon wrote the questions, single pass is only 1 fps, there is no human score and no text-only control.
- FastBench (high-dynamic streams, v2 14 Dec 2026): Gemini 3.5 Flash 50.7, Kimi K3 50.7, GPT-5.6 Sol 46.7. No human baseline seen in the tables. — [FastBench](https://arxiv.org/html/2610.12427)
- MotionBench: Qwen2-VL-72B 58% best among baselines; repetition count 31%; GPT-4o with text only (no video) already 33%. — [MotionBench Table 3, v2 12 May 2026](https://arxiv.org/html/2501.02955)

**Action order and direction**
- Arrow of time (forward or backward, 3 s natural clips): human 89.2; best Gemini 2.5 Pro (low effort) 61.1; GPT-4.1 60.1; GPT-5 56.1; chance 50. Most models lean to "forward": GPT-5 backward F1 26.8. — [AoT-PsyPhyBENCH Tables 2, 4, v5 9 Apr 2026](https://arxiv.org/html/2510.26241). Newer models? None found.
- TimeBlind direction pairs: GPT-5 40.0, Gemini 3 Pro 24.3 (chance 6.3). — [TimeBlind Table 13](https://arxiv.org/html/2602.00288)
- Order in fast action is stronger in newer models: Gemini 4 Argon 84.1 single pass, 91.6 with tools. — [VideoACE Table A1](https://arxiv.org/html/2611.24184)
- Putting four shuffled keyframes of a design animation in order: GPT-5.4 16%, Opus 4.6 15%, Gemini 3.1 Pro 14% exact (chance 4.2%). — [GraphicDesignBench Table 39](https://arxiv.org/html/2604.04192)

**Counting**
- PushupBench, 5 fps: Gemini 3 Flash 42.1% exact, Gemini 3 Pro 39.8, GPT-5 10.9, Claude Opus 4.5 4.9. Always answering "10" scores 9.9. No human baseline. — [PushupBench Table 1](https://arxiv.org/html/2604.23407)
- RepProbe (open models): within-one accuracy for Qwen3-VL-8B falls from 62.9% (1 to 6 reps) to 4.9% (14 to 20 reps); a specialist counter (ESCounts) keeps 65.6%. The count can still be read out of the model's internal state, so the failure is partly in reporting. — [RepProbe Tables 1, 2, 13 Oct 2026](https://arxiv.org/html/2610.18844)

**Precise timestamps (temporal grounding)**
- RVG-Bench (23 Oct 2026): human 65.3 mIoU (two humans agree with each other at 73.7); Qwen3.8-Omni-Flash 49.6; Gemini 3 Pro 44.4 at 1 fps; GPT-5.5 38.5. — [RVG-Bench Tables 2, 7](https://arxiv.org/html/2610.32268)
- Classic grounding: Gemini 2.5 Pro 52.8 / 58.1 / 70.4 mIoU on Charades / ActivityNet / QVHighlights (TimeLens versions); GPT-5 40.5 / 42.9 / 56.8; specialised TimeLens2-8B 58.6 / 58.6 / 70.2. — [TimeLens2 Table 1, 19 Jul 2026](https://arxiv.org/html/2607.17423)
- Sub-second onset (when does a sound start): best open omni model within 0.5 s 25.3% of the time, within 1 s 42.6%, mean error 3.2 s. — [AVTrace Table 3](https://arxiv.org/html/2609.19991). Labels are partly model-made ("silver standard").
- Choosing cut points for an edit: at IoU 0.7 no model exceeds R 0.026; human editors agree with each other at only 0.033. mIoU GPT-5 0.253, Gemini 3 Pro 0.235, human 0.290. — [MEDit-Bench Table 3, 28 Jul 2026](https://arxiv.org/html/2607.25300)

**Speed and easing**
- Playback-speed estimation (log-space Pearson): human expert 0.880; purpose-built model 0.735; Gemini 2.5 at 8 fps 0.426; optical flow 0.385. Detecting that a speed change (ramp) happens in a 2 s clip: purpose-built 92.4%, simple optical-flow threshold 80.4%, Gemini 2.5 59.5%. — [Seeing Fast and Slow Table 2 and section 5.1, 23 Apr 2026](https://arxiv.org/html/2604.21931). Newer models? None found.
- TimeBlind speed pairs: Gemini 3 Pro 57.1, GPT-5 21.4, Qwen3-VL-235B 3.6 (chance 6.3, human overall 98.2). Large model-to-model spread. — [TimeBlind Table 13](https://arxiv.org/html/2602.00288)
- VEU-Bench shot speed (slow, normal, fast): Gemini 1.5 Pro 35.1, GPT-4o 33.3, at about the three-way chance level. — [VEU-Bench Table 2, 24 Apr 2025](https://arxiv.org/html/2504.17828)
- Per-element entrance duration in design animations: Claude Opus 4.6 within 0.1 s 43.3%, mean error 0.51 s; single element 0.12 s, several elements 0.58 s. Start-time error for multi-element scenes 1.6 to 2.3 s. Whole-clip duration error above 6 s for all three models. — [GraphicDesignBench Tables 41, 42](https://arxiv.org/html/2604.04192)

**On-screen text and its animation**
- MME-VideoOCR, Gemini 2.5 Pro: recognition at a location 86, text QA 93.5, subtitle understanding 86 (Qwen2.5-VL-72B 96), scrolling text 70; but temporal grounding of text 41, change detection 57, multi-hop search 27, trajectory-drawn text 0 for all models. — [MME-VideoOCR Tables 3, 4](https://arxiv.org/html/2505.21333). Newer models? Not found in the version read.
- Naming the entrance animation of an element from 32 types: Opus 4.6 10.6 to 10.7, GPT-5.4 8.7 to 9.0, Gemini 3.1 Pro on full video 3.0 to 7.1. On single-element scenes five of six settings scored 0%. The authors say full video did not help over keyframes. — [GraphicDesignBench Table 40](https://arxiv.org/html/2604.04192). (The paper is slightly inconsistent: its text says all models are under 13%, its summary table quotes a 13.3% best on single-element scenes.)
- Fonts: family 40.8 to 80.8%, size 41.2 to 52.4, style 28.0 to 33.6, colour 94.0 to 100 (GPT-5.2, Gemini 3 Flash/Pro, Sonnet 4.6). Static images. — [FontBench main table](https://arxiv.org/html/2603.08497)

**Audio-visual sync and beat**
- AVTrace sync check with offsets of at least 500 ms: Qwen3-Omni-30B 43.5%, best open model 49.7%, majority answer 55.6%. — [AVTrace Table 3, Table 6](https://arxiv.org/html/2609.19991). No closed models tested.
- AVID (offsets 0.5 to 3 s, plus wrong voices, sounds, mood): Gemini 3.1 Pro detects inconsistency in clips 69.7%, Gemini 2.5 Pro 68.2, Qwen3-Omni 52.6; locating it in full videos Gemini 3.1 Pro 26.2 mIoU. — [AVID Table 3, v2 15 Sep 2026](https://arxiv.org/html/2604.13593)
- Agreement with human sync ratings (Spearman x100, onset sounds such as impacts): Qwen3-Omni-30B 26.8 off the shelf, 68.6 after fine-tuning; Synchformer (offset detector) 47.3; purpose-built SyncReward 70.5. — [SyncReward Table 1, 12 Oct 2026](https://arxiv.org/html/2610.16338)
- Tempo of live music (within 4%, half and double accepted): Qwen 3.8 Omni Flash 64%, hand-written autocorrelation script 63%, always answering 129 BPM 30%, Gemini 3.8 Flash 18.8, GPT Audio 13.8, Gemini 4 Argon 12.5; experts agree 79%. — [SoundCheck](https://www.micro1.ai/research/sound-check). 40 clips, noisy street recordings, vendor study not peer reviewed.
- Music is the weakest audio type in OmniVideoBench: Gemini 2.5 Pro 38.5% on music vs 61.7% on speech; Gemini 3 Pro 52.8 vs 64.1. — [OmniVideoBench Table 3, v3 5 Mar 2026](https://arxiv.org/html/2510.10689)
- Contradiction, UNCONFIRMED: a search summary of a NeurIPS 2026 slide deck (AcousticBench) says Gemini 3.1 Pro scores 98.2% on a tempo cue vs human 99.5%. I did not open it. It seems to be a synthetic listening cue, not real music.

**Pacing and story**
- Agents cut 0.72 times as often as the professional reference and hold their longest static shot 1.5 times as long; editors penalise the slower pace. — [Timeline-Bench section 6](https://arxiv.org/html/2609.35143)
- VEU-Bench (2025) included "judging" of cut function; best 2.39 of 5 (GPT-4o). — [VEU-Bench Table 2](https://arxiv.org/html/2504.17828)

**Whole-video understanding (context)**
- Video-MME-v2: human 90.7, Gemini 3 Pro 49.4, Seed-2.0-Pro 43.3, GPT-5 37.0 on its consistency-weighted score; plain accuracy 66.1, 60.5, 55.6 vs human 94.9. — [Video-MME-v2 Table 1, 6 Apr 2026](https://arxiv.org/html/2604.05015)

### Inferences
- Human ceilings differ by task. For cut points and fade boundaries humans agree only loosely, so a pipeline should use tolerances there. For cut presence, direction, speed and brief events humans are near ceiling and the model gap is real.
- Small detectors handle hard cuts well (F1 about 0.75 to 0.97 depending on the test set), but not jump cuts or where a transition starts and ends. OmniShotCut-type models are the best current fit for edited social video.

### Gaps
- No benchmark measures easing curves (ease-in, overshoot, spring) as a perception question. The nearest are GraphicDesignBench timing and AnimWeb-Bench velocity.
- No benchmark asks a model whether cuts land on beats. Beat metrics exist only for generated trailers and music videos (for example [TrailerArena's BeatAlign](https://arxiv.org/html/2605.27067)), computed by signal processing.
- No tests of closed models on sync offsets below 500 ms were found, so the fine sync threshold of Gemini or GPT is unknown.

## Which benchmarks cover video editing, editing style, motion graphics or rebuilding a reference?

### Takeaway
2026 produced a cluster of "watch this video and rebuild it" benchmarks. All reach the same conclusion: the copy looks right and moves wrong. None scores editing style transfer from an edited live-action short.

### Cited Findings
- **ReelCodeBench** (26 Nov 2026; 420 short motion-graphics clips incl. 87 from YouTube and similar and 37 from X; median 20 s). Reconstruction score GPT-6 Astra 70.7, GPT-6.1 Sol 69.7, Opus 5.5 63.0, Gemini 4 Argon 52.3, Kimi K3.1 Pro 47.1, Sonnet 5.5 32.7. Motion is the lowest dimension for all 16 models (Opus 5.5: text 75.4, motion 49.5, timing 58.0). In follow-up edits, "When" changes are hardest for every code model (Astra 63.1 vs 77.0 for "How"). — [Tables 1, 2, Appendix D](https://arxiv.org/html/2611.36565). Key limit: models received frames at 1 fps and the judges also compared at 1 fps, so sub-second timing was neither shown nor scored.
- **Animation2Code** (NeurIPS 2026; 1,069 web animations). Appearance up to 0.84 (GPT-5.4), temporal at most 0.32 (Gemini 3 Flash, 16 fps). Fine-tuning made both worse; iterative self-refinement on Qwen3-VL-8B raised temporal from 0.23 to 0.28. — [Table 2](https://arxiv.org/html/2606.28593)
- **AnimWeb-Bench** (6 Nov 2026; 124 real animated pages, 2 fps frames or native video). GPT-6 Astra: text 0.78, colour 0.75, position 0.45, velocity 0.30. Velocity is the lowest metric for all 14 models. Fast continuous effects (card flip, text scramble, counters, shake) score far below simple state changes (velocity 0.13 vs 0.30). "Systems look right but move wrong." — [Tables 3, 4](https://arxiv.org/html/2611.09769)
- **MotionGraphicsBench** (v3 30 Nov 2026; animate a given SVG from text, no video input). Best pass@1 68.0% across 47 configurations; mean 30.2%. Failure rates: pose 41.5, path 38.8, coordination 32.4, duration or hold 25.3, easing or speed 23.3, repetition 21.0. — [Section 6, Table 18](https://arxiv.org/html/2611.10592)
- **CineRecon** (12 Oct 2026; rebuild film, game and real clips as Blender scenes). Opus 5.5: camera 90 to 91, static 77 to 79, dynamic 60 to 61. GPT-6 Astra: 79 to 84, 66 to 74, 38 to 45. No model beats 48.6 on specific action events. High vs low reasoning effort on Opus 5.5: overall about 77 vs 50. — [Table 8, section 4](https://arxiv.org/html/2610.16577)
- **BVB** (rebuild indoor videos in Blender; live board, read 30 Dec 2026): Claude Fable 5.2 76.4, GPT-6 Astra 76.3, GPT-6.1 Sol 75.4, Gemini 4 Argon 72.7. Facts preserved top out at 66.5 while visual similarity is 84 to 90. — [leaderboard](https://yoloytang.me/BVB)
- **WebVR** (11 Mar 2026): best interaction-and-motion 60.1 vs global look 89.8; motion is the hardest dimension on average (38.4 vs 72.6). — [Table 2](https://arxiv.org/html/2603.13391)
- **GraphicDesignBench** (7 Apr 2026): six animation tasks rated unsolved; the authors conclude AI is not yet reliable at replicating an animation style. — [section 9](https://arxiv.org/html/2604.04192)
- **VEBench** (ByteDance, CVPR Findings 2026; technique naming plus picking and trimming B-roll). Gemini 2.5 Pro 34.65% on technique, 44.44% on picking footage, 0.11 overlap on trimming; every other model about 0. Audio is needed for J and L cuts. — [Table 2](https://arxiv.org/html/2605.03276). Newer models? None found. The paper claims a large gap to humans but its results table has no human row.
- **VEU-Bench** (CVPR 2025; 19 editing-understanding tasks). GPT-4o: transition type 51.1 (4 options), cut type 42.4, shot motion 35.2, shot speed 33.3. A fine-tuned 7B model reached 55.9 on transitions. — [Table 2](https://arxiv.org/html/2504.17828)
- **Timeline-Bench** (28 Sep 2026; 56 real edits from raw footage, 16 agents). Best resolves 26.8%; human editors prefer the professional reference in 83.5% of 2,582 judgments. On vertical UGC ads agents win or tie just 6.8%. Agents saw footage as stills (83% of reads) and transcripts. Only 5.5% of what they fixed after self-checks concerned pacing, story or shots vs 66% of editors' notes. — [Table 1, section 6](https://arxiv.org/html/2609.35143)
- **AgenticVBench** (26 May 2026; 100 post-production tasks). Best agent about 31%, 43 to 65 points below human experts by family. In repair tasks 65% of failures were temporal reasoning. — [section 4, Table 1](https://arxiv.org/html/2605.27705)

### Inferences
- The rebuild benchmarks are the best proxy for the target product. They suggest the text of a style recipe will be right on look and wrong on motion unless motion is measured separately.
- Because ReelCodeBench fed 1 fps frames, GPT-6 Astra's 65 to 73 on motion and timing comes from very sparse input. Feeding measured timings or dense frames is untested there and is an obvious experiment.
- Iteration against the reference helps (Animation2Code refinement; more effort also helped a lot in CineRecon), which supports a render-compare-revise loop.

### Gaps
- No benchmark found for copying the editing style of a live-action short with captions, music and cuts. Closest prior idea is an "editing style similarity" score in [ESA, arXiv 2511.02505](https://arxiv.org/abs/2511.02505), seen only in a search summary (UNCONFIRMED).

## How much does accuracy change with frame rate?

### Takeaway
Going from 1 to about 5 fps gives a real gain (often 5 to 11 points). Beyond 5 to 8 fps results are flat or drop for most general models. Letting the model zoom in on short windows at high fps works better than sampling everything densely.

### Cited Findings

| Study | Model | 1 fps | 2 | 4-5 | 8 | 10-16 | 24-30 | Human |
|---|---|---|---|---|---|---|---|---|
| Moment-Video T3 | Gemini 3.1 Pro | 26.9 | | 38.3 | 36.3 | 36.6 | | 84.3 |
| | Gemini 3 Flash | 26.9 | | 36.2 | 37.0 | 34.9 | | |
| | Qwen3.5-397B | 22.8 | | 26.4 | 25.6 | 27.1 | | |
| TimeBlind T6 | Gemini 3 Pro | 48.2 | | 56.2 | | 49.7 (10 fps) | | 98.2 |
| | GPT-5 | 46.3 | | 51.0 | | 49.3 | | |
| | Qwen3-VL-235B | 25.8 | | 35.0 | | 26.5 | | |
| Arrow of time T7 | GPT-4.1 | | 57.3 | 60.1 | 59.7 | 58.5 | 60.6 (30) | 89.2 |
| FastBench T3 | Qwen3-VL-8B | | 35.8 | 39.0 | 40.6 | 43.5 | 44.3 (24), 41.6 (30) | |
| Animation2Code T2 (temporal) | Gemini 3 Flash | | 0.30 | 0.31 | | 0.32 | | |

Sources: [Moment-Video](https://arxiv.org/html/2606.02522), [TimeBlind](https://arxiv.org/html/2602.00288), [AoT-PsyPhyBENCH](https://arxiv.org/html/2510.26241), [FastBench](https://arxiv.org/html/2610.12427), [Animation2Code](https://arxiv.org/html/2606.28593)

- Moment-Video caps frame models at 64 frames (1 fps) and 128 (higher), so long clips get less than the nominal rate. Gemini uses its native video interface. — [Moment-Video Appendix](https://arxiv.org/html/2606.02522)
- PushupBench: explained variance rises from 0.61 at 1 fps to 0.82 at 5 fps; authors apply the sampling theorem, needing at least two frames per repetition. — [PushupBench section on fps](https://arxiv.org/html/2604.23407)
- Focused high-fps viewing: on questions needing 24 fps, Gemini 3.6 Flash gains 18.9 points when it can request short dense clips and crops after a 1 fps overview; Gemini 4 Argon goes from 77.2 to 86.0. It costs more: $12.81 to $72.39 per 1,000 questions for Argon, about 5.6 times. — [VideoACE Tables 3, A2](https://arxiv.org/html/2611.24184)
- FastBench: 30 fps only inside the human-marked key window and 2 fps elsewhere beats 30 fps throughout (Gemini 3.5 Flash 57.5 vs 55.3; Qwen3-VL-8B 43.9 vs 41.6). — [FastBench Table 2](https://arxiv.org/html/2610.12427)
- Video as a file helped coding agents more than 2 fps frames: Claude Code with Opus 5 beat the plain model on all eight metrics with video (gains 7.9 to 21.7%) and lost on all eight with frames. Codex showed little or negative change. — [AnimWeb-Bench, coding-agent section](https://arxiv.org/html/2611.09769)
- TransVLM's untrained base model improved when run on short overlapping windows instead of the whole video at 5 fps. — [TransVLM ablation](https://arxiv.org/html/2604.27975)

### Inferences
- Sampling theorem check: a hard cut has no width, so at 5 fps its time is known only to 200 ms, about 6 frames at 30 fps. A 300 ms caption pop gives 1 to 2 frames at 5 fps, not enough to fit an easing curve. For this product, timing must come from full-rate pixel measurement.
- Best pattern in evidence: coarse pass, then short high-fps windows around detected events, optionally slowed down or tiled as frame strips.

### Gaps
- No controlled study above 10 fps on GPT-6, Gemini 4 or Opus 5.5 class models. No fps ablation on edited short-form video or on caption animation.

## Do models answer from language priors or single frames rather than motion?

### Takeaway
On popular benchmarks yes, heavily: a quarter or more of questions are answerable with no video, and shuffling frames barely matters. On carefully built temporal tests shuffling destroys performance, so models do use some order information, but they score low.

### Cited Findings
- Seven popular benchmarks sorted by what they need (GPT-4o and Gemini 1.5 Pro as probes): text alone answers 31% of Video-MME, 35% of NExT-QA, 27% of EgoSchema; truly temporal questions are only 13.7%, 8.8% and 9.0%. GPT-4o and Gemini 1.5 Pro scores barely move when frames are shuffled. — [VBenchComp Table 2, section 3, 20 May 2025](https://arxiv.org/html/2505.14321)
- TimeBlind controls on GPT-5: normal 46.3; single frame 4.5; question only 1.5; shuffled 3.0 (chance 6.3). — [TimeBlind Table 4](https://arxiv.org/html/2602.00288)
- Moment-Video: shuffling costs 7.9 (Qwen3.6-27B), 2.4 (InternVL3.5), 5.2 (Gemma 4) points; removing the key event costs 15.0, 7.7, 10.7. Yes/no occurrence questions do not drop when shuffled. — [Moment-Video Table 5](https://arxiv.org/html/2606.02522)
- INFACT "temporal sensitivity" (share of answers that change once frames are shuffled or reversed; higher is better): Gemini 3 Flash 0.537 on visual questions and 0.719 on knowledge questions, GPT-5.1 0.318 and 0.402, Qwen3-VL-32B 0.269 and 0.243, eight open models exactly 0 on knowledge questions. — [INFACT Tables 2, 3, 12 Mar 2026](https://arxiv.org/html/2603.11481)
- Many open models give the same answer whatever direction the video plays; GPT-4o 52.8 to 54.0% on forward/reverse. — [Seeing the Arrow of Time Table 1, v2 23 Oct 2025](https://arxiv.org/html/2506.03340)
- Priors override pixels in text too: models silently correct visible typos ("OFF COURS" read as "OFF COURSE"). — [MME-VideoOCR section 4](https://arxiv.org/html/2505.21333)
- Better-than-expected evidence: Gemini 2.5 Pro handles counterfactual edited clips at 80.3% (92.5% on the real versions), GPT-4o 72.1. — [DualityVidQA Table 1, v2 24 Nov 2026](https://arxiv.org/html/2512.24271)

### Inferences
- When a model describes a video's "fast zoom punch-ins on the beat", part of that may be genre knowledge. A cheap guard is to rerun with frames shuffled, reversed or removed and drop claims that do not change.

### Gaps
- No shuffle or blank-frame control published for GPT-6, Gemini 4 or Claude 5-class models, nor on editing-technique questions.

## Do models hallucinate edits, sounds or motion?

### Takeaway
Yes. Direct evidence exists for invented sounds, invented timing offsets and invented differences between identical clips. No study specifically measures invented cuts or transitions, but low precision in VLM cut detection implies many false cuts.

### Cited Findings
- Silent audio: GPT Audio lists instruments every time, Gemini 3.8 Flash 99% of the time; Qwen 3.8 Omni Flash correctly reports nothing 94% of the time. On real clips Gemini 3.8 Flash names an instrument no expert heard in 17% of clips, Gemini 4 Argon in 2%. — [SoundCheck](https://www.micro1.ai/research/sound-check)
- Cut detection precision on public data: Gemini 3 Pro 0.527, Gemini 2.5 Pro 0.558, Qwen3-VL-32B 0.309. So roughly half or more of reported transitions did not match a labelled one. — [TransVLM Table 3](https://arxiv.org/html/2604.27975). Caveat: that paper also shows the public labels miss some real cuts.
- Invented stagger: Opus 4.6 reported 0.0 to 0.8 s staggered entrances when four elements entered together. One example, not a rate. — [GraphicDesignBench Figure 24](https://arxiv.org/html/2604.04192)
- Comparing two clips: GPT-5 scores 62.9 on "similarity" items, which only penalise invented differences, vs human 98.6; Gemini 3 Flash 81.9. For Gemini 2.5 Pro errors split 50.6% missed difference, 28.3% self-contradiction, and hallucination most of the rest (191 cases). — [ViDiC Table 2, error analysis, v3 24 Mar 2026](https://arxiv.org/html/2512.03405)
- Speech drives false seeing: most open omni models accept mismatched speech as matching the picture (about 50% accuracy, chance), while Gemini 2.5 Pro gets 93.1%. On its temporal-forecasting task Gemini 2.5 Pro gets 53.9% (chance 33.3). — [SVHalluc Tables 2, 3, 31 May 2026](https://arxiv.org/html/2606.02642)
- Forward bias: most VLMs call reversed clips forward. — [AoT-PsyPhyBENCH Table 2](https://arxiv.org/html/2510.26241)
- Agents claim success in 93% of editing runs, including 95.5% of edits that failed a test. — [Timeline-Bench section 6](https://arxiv.org/html/2609.35143)

### Inferences
- A pipeline should ask for evidence (frame numbers, timestamps) and check each claimed cut, sound hit and move against a measured signal before it enters a style recipe.

### Gaps
- No benchmark measures how often models report transitions, zooms or sound effects that are absent in edited video.

## Can models judge whether two videos match in style or timing?

### Takeaway
As ranking tools over many samples, with a detailed checklist, yes (correlations 0.83 to 0.99 at model level). As judges of one pair, not reliably: agreement with humans is near chance on editing quality and they are biased by order. Written check programs beat VLM judges on motion.

### Cited Findings
- **Single edit vs aggregate.** Timeline-Bench's three-model panel (Gemini 3.8 Flash, GPT-6 Astra, Opus 5.5) ranks agents like humans do (rho 0.93) but on single edits agrees at kappa 0.15. One human editor agrees with the others at 0.14, so taste itself is noisy. — [Timeline-Bench section 3.3, Appendix D](https://arxiv.org/html/2609.35143)
- **Order bias.** In MEDit-Bench the judge picked the human edit 55.6% of the time when shown first and 20.2% when shown second. Agreement with humans 59.9%, kappa 0.18. Human viewers preferred the human edit 56.7%; the order-averaged judge preferred the AI edit 62.1%. — [MEDit-Bench Appendix E](https://arxiv.org/html/2607.25300). (The paper names the judge inconsistently as Gemini 3 Pro, 3.5 Flash and 3.5 Pro.)
- **Motion correctness.** On 180 balanced animations: Opus 5.5 88.9%, GPT-6 Astra 83.3, GPT-6.1 Sol 82.8, Opus 5 80.6 agreement with humans; per-task check programs 93.3. Opus 5 approved everything good but caught only 61.1% of bad ones. Judges got up to 64 timestamped frames. Humans initially agree 88.9% with each other. — [MotionGraphicsBench Table 2](https://arxiv.org/html/2611.10592)
- **Describing differences between two videos** (ViDiC-1K, 17 models): human 94.5; Gemini 2.5 Pro 69.3, Gemini 3 Flash 65.8, GPT-5 62.3. By type for Gemini 2.5 Pro: style 79.3 (human 82.3), motion 61.7 (94.4), camera 60.4 (92.9), playback technique such as slow motion or reverse 66.2 (97.2); GPT-5 only 40.6 on playback technique. — [ViDiC Table 2](https://arxiv.org/html/2512.03405). Newer models? None found.
- **Pairwise quality comparison** (UVE-Bench, AI video, four-way choice): best Gemini 2.5 Flash 54.6 vs human 88.0; temporal quality overall 50.8 vs 88.0, motion naturalness 38.5 vs 78.7. — [UVE Table 5, v4 17 Jan 2026](https://arxiv.org/html/2503.09949)
- **Checklists help a lot.** WebVR judge agreement with experts averages 66.7% from video alone without a rubric, 86.7% with rubric, code and video; best single judge 96%. — [WebVR Table 3](https://arxiv.org/html/2603.13391)
- **Checklist judges at model level.** ReelCodeBench judge vs human Pearson 0.81 to 0.87 per dimension; its two judges rank models at Spearman 0.99 but per clip correlate 0.61 to 0.81. — [Table 6, Appendix E](https://arxiv.org/html/2611.36565). CineRecon judge (GPT-5.6 Sol) vs human win rates: camera 0.90, static 0.97, dynamic 0.83. — [Table 7](https://arxiv.org/html/2610.16577)
- **Measured metrics.** AnimWeb-Bench tracking metrics correlate with human preference at 0.67 to 0.74; velocity is the weakest at 0.667. — [Table 7](https://arxiv.org/html/2611.09769). In Animation2Code, combining appearance and trajectory metrics predicts human choices at 81.2% for timing and matched or beat a Gemini 3.1 Pro judge; humans agree less on timing (alpha 0.73) than on look (0.81). — [section 3](https://arxiv.org/html/2606.28593)
- **Sync judging.** See SyncReward above: off-the-shelf omni model 26.8 vs purpose-built 70.5 on onset sounds. — [SyncReward Table 1](https://arxiv.org/html/2610.16338)

### Inferences
- For "does the remake match the reference", use measured signals for timing (cut times, tracks, onset offsets) and a VLM with a fixed per-video checklist for look. Show both orders, use two judge families, and treat single-pair verdicts as advice.
- High published judge correlations are mostly model-level averages and say little about one user's one video.

### Gaps
- No judge study on style similarity between two different edited videos (same style, different content), which is exactly the side-by-side case. ViDiC's "Style" means art style such as anime or oil painting, not editing style.
- [V2V-Bench](https://arxiv.org/html/2606.05665) reports agreement with humans on video-to-video edits but its human study covers four videos and three annotators, too small to rely on.

## Freshness of headline scores and unconfirmed items

### Takeaway
Most damning numbers come from models one or two generations old. The newest frontier models have been tested on rebuild tasks and camera moves, and barely at all on cut detection, speed, sync, direction or editing technique.

### Cited Findings
- Tested on autumn-2026 frontier models: ReelCodeBench, MotionGraphicsBench, AnimWeb-Bench, CineRecon, Timeline-Bench, VideoACE, camera moves (CameraVLM table), SoundCheck, BVB. Links above.
- Newest models tested are early to mid 2026: Moment-Video (Gemini 3.1 Pro, GPT-5.4), TimeBlind (Gemini 3 Pro, GPT-5; paper text revised Sep 2026 with no newer models), GraphicDesignBench (Gemini 3.1 Pro, GPT-5.4, Opus 4.6), TransVLM (Gemini 3 Pro), RVG-Bench (GPT-5.5, Gemini 3 Pro, Qwen3.8), AVID (Gemini 3.1 Pro), PushupBench (Gemini 3).
- Only 2025 models tested: VEBench (Gemini 2.5 Pro, GPT-4o, Qwen3-VL), FPS-Bench (Gemini 2.5 Pro, GPT-4o), arrow of time (GPT-5, Gemini 2.5 Pro), playback speed (Gemini 2.5), MME-VideoOCR (Gemini 2.5 Pro), UVE (Gemini 2.5 Flash).
- Only 2024 to early 2025 models: VEU-Bench, VidComposition, ShotBench, MotionBench.

### Inferences
- The camera-move jump suggests other gaps may also have narrowed in GPT-6-class models. A small in-house test on cuts, speed ramps, caption timing and beat offsets, using current models, would be cheap and would replace most of the stale numbers here.
- Scores from benchmarks whose questions were written by a Gemini model (VideoACE, partly FastBench and AVID) may favour Gemini or be easier for it.

### Gaps
- UNCONFIRMED or not opened: FPS-Bench PDF (403; used project page), AcousticBench slides, ESA style-similarity paper, ORDO (arXiv 2611.28097) and "Time Blindness"/SpookyBench.
- The arXiv API rate-limited my queries, so discovery relied on web search plus one successful API pass. Recent papers (Nov and Dec 2026) could be missing.
- Not verified: how each closed model samples video inside its own API in these tests ("default" settings are not described in most papers).

---

# Part 4: Agents that investigate a video

Research date: 2026-12-30. Every source below was opened and read (arXiv HTML, vendor docs, repository READMEs and source). Labels used:
- **[measured]** = number from a paper table or a published benchmark run.
- **[vendor claim]** or **[author claim]** = stated by the seller or repo owner, not independently checked.
- **[inference]** = my reasoning, kept in the Inferences sections.

---

## Q1. What are the main designs, leading papers and products?

### Takeaway
There are six families. The newest result (Dec 2026) is that a plain coding agent with one "ask a video model about this time window" command matches or beats hand-designed video agents. Vendors have now built the zoom-in-time loop into their APIs.

### Cited Findings

| Design | How it works | Leading examples (date) |
|---|---|---|
| Coding agent + one video-query command | Agent picks video, time window, fps and question; writes its own scripts; keeps files | VideoGeneralist (14 Dec 2026) — [arXiv 2612.23244](https://arxiv.org/html/2612.23244) |
| Code-writing agent over a video toolkit | Model writes Python that calls helpers (split at shots, search, overview collage, crop, locate) | VideoPkg (3 Dec 2026) — [arXiv 2612.06392](https://arxiv.org/html/2612.06392); HPP (19 Jun 2026) — [arXiv 2606.21734](https://arxiv.org/html/2606.21734) |
| Tool-calling "reason, plan, observe" loop | A reasoner chooses time range and sampling density; a second model looks | LensWalk (25 Mar 2026) — [arXiv 2603.24558](https://arxiv.org/html/2603.24558) |
| Temporal zoom or crop trained with reinforcement learning | Low-fps overview, then the model requests high-fps clips | VideoZoomer (Dec 2025, ICLR 2026) — [arXiv 2512.22315](https://arxiv.org/html/2512.22315); LongVT (Nov 2025, CVPR 2026) — [arXiv 2511.20785](https://arxiv.org/html/2511.20785); EVA (Mar 2026) — [arXiv 2603.22918](https://arxiv.org/html/2603.22918) |
| Search over an index, memory or file workspace | Caption or index first, then search and inspect | Deep Video Discovery (2025) — [arXiv 2505.18079](https://arxiv.org/html/2505.18079); VideoFS (8 Dec 2026) — [arXiv 2612.12509](https://arxiv.org/html/2612.12509) |
| Multi-agent | Roles debate, reflect or split retrieval and motion | V-Socrate (8 Dec 2026) — [arXiv 2612.13126](https://arxiv.org/html/2612.13126); GOPAgen (Jun 2026) — [arXiv 2606.06532](https://arxiv.org/html/2606.06532) |

- A September 2026 survey maps about 100 methods and says most benchmarks still score only the final answer, not evidence quality, timing or cost — [Agentic Video Understanding: A Survey, arXiv 2609.31713](https://arxiv.org/html/2609.31713)
- VideoGeneralist's agent has only file tools, bash and one command. It gives no strategy instructions. On short dense clips it wrote its own media-processing code in 29% of questions, for example stamping timestamps on frames before asking the video model — [arXiv 2612.23244, section 4.4 and Table S4](https://arxiv.org/html/2612.23244)

### Inferences
- VideoGeneralist is the closest published design to "a coding agent studies a reference video". It supports building one good video-query command plus measuring scripts, rather than a complicated fixed agent graph.

### Gaps
- No paper found that trains or tests an agent specifically to extract an *editing style* (cuts + captions + motion + sound together) and hand it to another agent.

---

## Q2. What gain over the same base model, and at what cost?

### Takeaway
Typical gains are 5 to 15 points on question answering, for roughly 2 to 6 times the cost or 3 to 5 times the time of a single pass. The largest relative gains are in locating short actions and counting.

### Cited Findings

**Same models with and without the loop [measured]**

| Test | Plain input | With agent loop | Cost of the loop | Source |
|---|---|---|---|---|
| Fast action, clips 35-60 s, median evidence 0.90 s (VideoACE), Gemini 3.8 Flash | 75.4% | 86.4% (+11.0) | $5.76 to $26.96 for 1,000 questions (4.7x) | [arXiv 2611.24184, Tables 2-3](https://arxiv.org/html/2611.24184) |
| Same, Gemini 4 Argon | 80.8% | 88.1% (+7.3) | $12.81 to $72.39 (5.7x) | same |
| Same, Gemini 3.6 Flash | 65.6% | 79.8% (+14.2) | $3.02 to $16.19 (5.4x) | same |
| Same, Qwen3.8-Flash | 63.5% | 76.2% (+12.7) | $2.96 to $11.59 (3.9x) | same |
| Same, Qwen3.7-Flash | 56.3% | 59.3% (+3.0) | $1.68 to $3.48 (2.1x) | same |
| Locating many brief actions in short videos (PerceptionTest), Opus 4.8 agent + Gemini 3.6 Flash | 15.0 mAP | 28.2; 33.4 with learned skills | not reported for this set | [arXiv 2612.23244, Table 1](https://arxiv.org/html/2612.23244) |
| Same test, Gemini 3.6 Flash in both roles | 15.0 | 23.4; 27.0 with skills | not reported | same, Table S7 |
| Comparing several videos (CrossVid) | 54.3% | 63.3%; 65.6% with skills | 33.1 s to 108.8 s per question (3.3x) | same, Tables 1 and S11 |
| Hour-long video (LVBench), o3, LensWalk | 57.1% | 68.6% (+11.5) | 38.9 s to 190.35 s; frames 256 to 290 | [arXiv 2603.24558, Table 6](https://arxiv.org/html/2603.24558) |
| Hour-long video, Deep Video Discovery | 57.1% | 74.2% (+17.1) | 153 s online plus 2,180 s preprocessing; 8,202 frames | same, Table 6 |
| Hour-long video, agents under one shared setup | n/a | GOPAgen 73.5% vs DVD 74.2% | 9 calls and 0.061M visual tokens vs 32 calls and 4.32M (DVD 8.7x API cost) | [arXiv 2606.06532, Table 7](https://arxiv.org/html/2606.06532) |

Caveat on VideoACE: "plain input" was the whole clip at **1 fps**, while the agent could fetch up to 24 fps. There is no dense single-pass baseline, so the table cannot separate "chose well" from "saw more frames" — [arXiv 2611.24184, section on settings](https://arxiv.org/html/2611.24184)

**How much is the loop itself, not just better frames? [measured]**
- LensWalk fed the exact frames its agent had visited to a single-pass GPT-4.1: 63.1% rose only to 65.0%. The loop reached 68.3% with GLM-4.7 as reasoner — [arXiv 2603.24558, Table 8](https://arxiv.org/html/2603.24558)
- VideoFS without its loop (all notes in one call) scored 42.1% vs 45.9% with it. The loop cost 139.5 s vs 11.7 s and 65.1K vs 11.7K prompt tokens — [arXiv 2612.12509, Table 2](https://arxiv.org/html/2612.12509)

**Writing code vs calling fixed tools [measured]**
- Qwen3.8-27B with thinking, LVBench: tool calling 70.8, plain Python 72.6, Python with video helpers 74.8. On LongVideoBench: 81.4, 82.6, 82.0 — [arXiv 2612.06392, Table 2](https://arxiv.org/html/2612.06392)
- With a fixed small vision model, a better coding model lifts results a lot: LongVideoBench 59.2 (MiniMax-M2.5), 68.3 (Kimi-K2.6), 76.3 (Claude Opus 4.6) vs 57.4 for the vision model alone — [arXiv 2606.21734, Table 1b](https://arxiv.org/html/2606.21734)

**Zoom trained by reinforcement learning [measured, 7B models]**
- VideoZoomer without zoom vs with zoom: LongVideoBench 52.7 to 57.7, LVBench 38.7 to 41.5, MLVU-dev 65.0 to 68.8, LongVideo-Reason 64.8 to 80.3 — collected in [SilentZoom, arXiv 2612.24034, Table 9](https://arxiv.org/html/2612.24034)
- One or two zooms give most of the gain. LongVideo-Reason: 64.8% with none, 79.9% with one, 80.3% with up to four. LongVideoBench: 52.7, 55.3, 57.0 with none, one, two, then 57.7 with four — [VideoZoomer, arXiv 2512.22315, Table 11](https://arxiv.org/html/2512.22315)
- On short clips the trained model beat its base at captioning (TemporalBench 40.9 to 56.4, TempCompass 52.1 to 65.3) but only matched it on simple physics clips (CLEVRER 67.3 to 68.0). These compare the base model with the trained one, so training and zooming are not separated — [VideoZoomer, Tables 7-8](https://arxiv.org/html/2512.22315)
- LongVT gained only 1.7 points on average over its base model when both had dense frames (46.0 to 47.7) — [arXiv 2511.20785, Table 2](https://arxiv.org/html/2511.20785)
- Supervised training alone made VideoZoomer *worse* than its base on average (49.2 to 48.1); reinforcement learning brought it to 60.3 — [arXiv 2612.24034, Table 1](https://arxiv.org/html/2612.24034)

**Learned skills [measured]**
- VideoGeneralist improved its own instruction files from past runs, keeping only versions that passed a validation set. Gain: +2.3 on CrossVid, +5.2 mAP on short-action localisation. The same files transferred to newer models (+1.8 to +2.3 points each generation) — [arXiv 2612.23244, sections 4.3-4.4](https://arxiv.org/html/2612.23244)
- One learned rule: video models tend to agree with leading questions, so ask "Describe what the person does", not "Does the person take a picture?" — [arXiv 2612.23244, introduction](https://arxiv.org/html/2612.23244)

### Inferences
- For a reference-video study, which runs once per video, a 4 to 6 times cost increase over a cheap single pass is still small in absolute terms. VideoACE's agent runs cost about $0.004 to $0.07 per question (their logged totals divided by 1,000; several questions shared one session).
- The validation-gated skill result is direct support for a product that improves instruction files only when frozen cases still pass.

### Gaps
- No study compares an agent against a single pass at 24 or 30 fps on fast short video with equal tokens. This is the most important missing control for fast short video.
- VideoACE is silent (audio removed), so it says nothing about beat sync.

---

## Q3. When does the loop fail or make things worse? Short and fast-cut vs long video?

### Takeaway
On ordinary short clips where one pass already sees enough, the gain is near zero or slightly negative. On short clips packed with fast detail, the gain is large. Weak models and loops that commit early do worse than plain input.

### Cited Findings

**Short vs long, ordinary questions [measured]**

| Split | Plain | Agent | Source |
|---|---|---|---|
| Video-MME short (81 s) / medium (516 s) / long (2,467 s), LensWalk gain | baseline | +1.7 / +8.3 / +6.9 | [arXiv 2603.24558, Table 7](https://arxiv.org/html/2603.24558) |
| LongVideoBench 15 s group, Qwen3-VL-8B | 76.72 | V-Socrate 76.72; DVD 49.74; VideoTree 50.26; VideoSeek 43.39 | [arXiv 2612.13126, Tables 1-2](https://arxiv.org/html/2612.13126) |
| LongVideoBench 60 s group | 77.33 | V-Socrate 75.00 (-2.3) | same |
| LongVideoBench 3,600 s group | 50.35 | V-Socrate 60.11 (+9.8) | same |
| Video-MME short, Qwen3-VL-8B | 79.22 | V-Socrate 77.67 (-1.6) | same |

**Short but fast [measured]**
- VideoACE: questions needing 24 fps gained more than those needing 8 fps for four of five models (Gemini 3.6 Flash +18.9 vs +12.1). Counting gained most: Gemini 3.8 Flash 42.9% to 76.2% — [arXiv 2611.24184, Tables A1-A2](https://arxiv.org/html/2611.24184)
- The weakest model got slightly worse on brief motions (58.0% to 56.8%); it stopped after one round in 55.7% of cases — [arXiv 2611.24184](https://arxiv.org/html/2611.24184)

**Where agents did not help at all [measured]**
- VSTAT (tracking a changing state: shell games, counting punches), 39-question subset: Gemini 3.1 Pro alone 52.6; with a video-agent wrapper 43.6; Claude Code with Opus 4.7 at max effort 37.6; Codex with GPT-5 53.4; answer-frequency guessing 50.8. Coding agents took about 30 minutes per question — [arXiv 2606.03920, Table 5 and section 3.5](https://arxiv.org/html/2606.03920). Small sample and older models.
- Same paper: agents reached about 87% by finding answers in files until sandboxed. File names and folders must not leak answers in any test we run — [arXiv 2606.03920, Appendix C.5](https://arxiv.org/html/2606.03920)
- Several older agents score below simply passing 50 frames (33.9%): VideoAgent 27.1, DrVideo 30.8 — [arXiv 2612.12509, Table 1](https://arxiv.org/html/2612.12509)
- A 9B model in the loop fell from 11.8 to 4.0 mAP on short-action localisation, with 41.9% timeouts — [arXiv 2612.23244, Table S10](https://arxiv.org/html/2612.23244)

**Failure patterns reported**
- Committing early to a 1 fps first look with no verification (video agents); producing inconsistent intermediate results and confusing itself (coding agents) — [arXiv 2606.03920, section 3.5](https://arxiv.org/html/2606.03920)
- Latching onto a wrong guess and confirming it with biased follow-ups; context filling with verbose output — [arXiv 2606.21734, limitations](https://arxiv.org/html/2606.21734)
- 100 errors analysed: relevant moment never selected 24%, wrong motion description 21%, wrong reasoning despite enough evidence 17% — [arXiv 2606.06532, Table 12](https://arxiv.org/html/2606.06532)

**Recreating motion in code: the closest evidence to copying a video [measured]**
- **AnimWeb-Bench** (6 Nov 2026; 124 real animated pages, 2-15 s). Coding agents did not reliably beat their own model in one pass. Codex trailed GPT-5.6 Sol on seven of eight metrics with video. Its logs showed it tiled frames into contact sheets (about nine per image) and never opened the frames. Then:
  - Telling it to also inspect each frame at original size: **static metrics +7.3% to +22.0%, animation metrics +11.6% to +15.6%**.
  - Adding a tool to record its own page and compare with the reference: **animation metrics a further +4.0% to +7.0%**, static almost unchanged.
  - The authors call these diagnostic tests, because the instruction was written after reading traces from this benchmark — [arXiv 2611.09769, section 4.3 and Appendix F](https://arxiv.org/html/2611.09769)
  - Given 2 fps frames, Claude Code fell below plain Claude Opus 5 on all eight metrics; given the video file, so it could choose its own sampling, it beat it on all eight (+7.9% to +21.7%) — same source
  - Rapid continuous changes (shake, text scramble, counters, card flips) were hardest; swaps between two clear states were easiest — same source, Table 4
- **Animation2Code** (June 2026, v3 6 Dec 2026; 1,069 clips of 2-8 s). Appearance similarity reached 0.84 but timing similarity never passed 0.32 for any model. **More frames barely helped**: GPT-5.4 timing 0.289 at 2 fps and 0.283 at 16 fps; Claude Sonnet 4.6 0.287 at 2 fps and 0.294 at 8 fps; Gemini 3 Flash best 0.321 at 16 fps — [arXiv 2606.28593, Tables 2 and 8](https://arxiv.org/html/2606.28593)
  - Three rounds of compare-and-fix raised an 8B model's timing from 0.23 to 0.28, mostly in round one — same source, Table 2
- **CineCodeBench** (28 Dec 2026; 137 animated or motion-graphics clips, 9-60 s). Rebuilding from the video alone, GPT-6.2 Sol scored 83.0 and Gemini 4 Neon 76.8 of 100. With a written shot-by-shot script as well: 87.0 and 81.3. Under strict scoring the video-only drop was larger: 77.3 to 53.3 for GPT-6.2 Sol — [arXiv 2612.44383, Tables 2-3](https://arxiv.org/html/2612.44383)
  - For open models the script mattered far more: Kimi-K3.1-Pro 64.6 with it, 37.9 without — same source
  - Every agent looked at its renders and edited (99.5-100% of runs), but open models often could not turn a visible flaw into a fix. Audio was not tested — same source, section 5.1 and limitations
- **Code2Video-Compass** (Oct 2026): native video vs 4 fps frames made no average difference to instruction following (0.714 vs 0.715); quality was slightly higher with frames (3.040 vs 3.184) — [arXiv 2610.28416, section 5.6](https://arxiv.org/html/2610.28416)
- **FrontierAnimation** (20 Dec 2026): number of self-reviews did not predict quality. GPT-6 Astra averaged 4.4 reviews per task; the lower-scoring DeepSeek-V4.1-Flash averaged 50.3 — [arXiv 2612.33372, section 5.3.1](https://arxiv.org/html/2612.33372)
- **Timeline-Bench** (Sept 2026): editing agents see footage as stills (83% of reads are frames or contact sheets) and sound as transcripts. Only 5.5% of the problems they report concern pacing, story or shot choice, vs 66% of human editors' notes — [arXiv 2609.35143, Figure 5 discussion](https://arxiv.org/html/2609.35143)

### Inferences
- Fast-cut short video behaves like VideoACE (dense evidence), not like Video-MME short, so an agent loop is worth it for us. A slow talking-head clip may not need it.
- CineCodeBench suggests a written, timed script of the reference is worth real points to the agent that rebuilds it. That is close to a direct test of turning a reference into written instructions, though its scripts were made with human and multi-model checking, not one automatic pass.
- Since 2 fps and 16 fps give the same timing score, the bottleneck is turning frames into numbers. That points to measuring code, not more frames.

### Gaps
- No controlled agent-vs-plain test on real social videos with cuts, captions, graphics and music together.
- AnimWeb-Bench reports relative gains in text; the absolute per-setting values are only in a chart (Figure 5), which I did not read off.

---

## Q4. Do vendors ship this natively?

### Takeaway
Yes. Gemini and GPT-6.3 Astra both run the loop inside the API. Claude does not take video; it takes images and works best with a crop tool or a code container. Default "auto" routing on Gemini sends short videos to the plain path, so for short clips the agentic mode must be set explicitly.

### Cited Findings

**Google Gemini: agentic video understanding (launched 1 Sept 2026)**
- Three modes per video: `static` (fixed rate, 1 fps default), `agentic` (loads transcript, frames or audio on demand, changes frame rate and resolution), `auto` (routes by length: short to static, long to agentic) — [Gemini video docs](https://ai.google.dev/gemini-api/docs/video-understanding)
- Docs recommend agentic for long video **and** "short videos with rapid motion or fine-grained visual counting". They warn it can use *more* tokens and take longer on short clips — [Gemini video docs](https://ai.google.dev/gemini-api/docs/video-understanding)
- Static mode allows custom fps up to 24, clip start and end, and a choice of frames, audio or transcript. These settings do not work with `auto` — [Gemini video docs](https://ai.google.dev/gemini-api/docs/video-understanding)
- Token cost in static mode: 258 per frame (66 at low resolution) plus 32 per second of audio — [Gemini video docs](https://ai.google.dev/gemini-api/docs/video-understanding)
- **[vendor claim]** Up to 88% fewer tokens, up to 66% lower cost, up to 7% better quality, mainly on long video; standard token price, no extra fee; "sub-second moment retrieval" and "tight cut boundaries" named as uses — [Google blog](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-agentic-video-in-gemini/)
- **Outside test [measured, tiny]**: five matched 10-minute synthetic videos, Gemini 3.7 Flash. Agentic found 18 of 20 brief events vs 15, and labelled edit decisions better (0.68 vs 0.55). But it used 36% *more* tokens, took 81% longer, and placed boundaries less precisely (median error 1.20 s vs 1.00 s). Run by an editing-software company; too few pairs for significance — [PaperEdits](https://paperedits.com/benchmarking/gemini-agentic-video-understanding-benchmark)

**OpenAI: native video in GPT-6.3 Astra (11 Dec 2026)**
- A `video_read` tool lets the model ask for a time range, frame rate, size and crop, plus audio. It runs on OpenAI's side or in **client mode**, where our own code supplies the frames and audio it asks for — [OpenAI video guide](https://developers.openai.com/api/docs/guides/tools-video-understanding)
- Only GPT-6.3 Astra supports it. Four 768x432 frames cost about 1,616 tokens before compression of similar frames; audio about 20 tokens per second; $8 per million input tokens; no separate tool fee — [OpenAI video guide](https://developers.openai.com/api/docs/guides/tools-video-understanding)
- A read can return only audio or only frames even when both were asked for, so coverage must be checked — [OpenAI video guide](https://developers.openai.com/api/docs/guides/tools-video-understanding)
- Release date confirmed by [The Batch](https://www.deeplearning.ai/the-batch/astra-costs-less-codes-better/)

**Anthropic Claude: images only**
- Docs list still-image formats only and say animations use just the first frame. Up to 600 images per request on most models; above 20 images, a stricter size limit applies to each. Newer models see up to 2,576 px on the long edge — [Claude vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)
- Official advice for video is to split it into frames — [Claude prompting guide](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices). For Fable 5.1: run it as an agent with a container holding the raw images or videos plus PIL and OpenCV — [Fable 5.1 guide](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-fable-5-1)
- **[vendor-measured]** A crop tool on dense charts: Claude Fable 5 went from 29% to 73%, Sonnet 5 from 13% to 44%. Cost per question rose from $0.08 to $0.95 and $0.02 to $0.64 — [Anthropic crop-tool recipe](https://platform.claude.com/cookbook/multimodal-crop-tool). Charts, not video.

**Alibaba Qwen**
- Publishes agent plugins with tools for media info, frame extraction and image cropping — [Qwen plugins hub](https://qwenlm.github.io/qwen-mm-plugins-hub/plugins/core/)

### Inferences
- OpenAI's client mode is the most useful for us: we keep the file, decide what each read returns, and could attach measured numbers to the same segment.
- Gemini static mode at up to 24 fps on a short clip is cheap: 30 s at 24 fps is about 186K tokens at 258 per frame, or 48K at low resolution. Dense full coverage is affordable for short videos, which weakens the usual reason for an agent loop (saving tokens). The remaining reasons are resolution, attention and checking.
- 24 fps is below a 30 or 60 fps source, so Gemini cannot see every frame of such a clip unless it is slowed down first.

### Gaps
- OpenAI's launch post returned a 404 to my fetch. A search summary said its only video chart was LVBench (90.6% vs 89.5% for the previous model). Unconfirmed.
- I found no first-party document for a server-side agentic video tool from xAI, ByteDance, Moonshot or Alibaba. Absence not proven.
- No independent test of either native loop on fast-cut short video was found.

---

## Q5. Open-source tools, MCP servers and skills usable today

### Takeaway
There is now a crowded field, and several tools already measure cuts, easing and beats to copy a style. The popular "watch" skills sample too sparsely for fast cuts. The most capable measuring tools are small, new and self-tested.

### Cited Findings

Stars and dates from the GitHub API on 2026-12-30. "Read" = README and key source files read; nothing was installed or run.

**A. Tools aimed at copying an editing or animation style**

| Repo | Stars, last push, licence | What it measures | What it leaves to the model | Evidence |
|---|---|---|---|---|
| [JuneYaooo/rea-video](https://github.com/JuneYaooo/rea-video) (read) | 22,982; 28 Dec 2026; Apache-2.0 | Cuts, transitions, camera moves, captions (OCR at 2 fps, refined to about 0.1 s), text colour and outline, caption entrances, BPM, key, sound-effect sync; writes a layered `VIDEO.md` | Fonts, sticker content, emotion, many production-type calls | Own tests: cut recall 95%, precision 94% on 9 hand-labelled videos. On 2 unseen phone-shot product videos, tools alone were 46.4% right on production type, 97.5% after an agent looked — [RESULTS.md](https://github.com/JuneYaooo/rea-video/blob/main/eval/RESULTS.md). Easing is only four coarse labels (source: `rea_video/motion.py`) |
| [0xpratzyy/dissect](https://github.com/0xpratzyy/dissect) (read) | 72; 23 Dec 2026; MIT | Frame-exact cuts, seven transition types with length, camera pan/tilt/zoom/roll, 24 fps strips of motion bursts, text boxes, beat grid, sound-effect cues; scores a rebuild against the reference | Why it works; layout and type description | **[author claim]** rebuild score 62, then 82, then 90 of 100 across versions, on its own scorer, one 30 s film. Easing is rule-based labels, not fitted curves (source: `timeline.py`, `ease_of`) |
| [Makkov-design/framelens](https://github.com/Makkov-design/framelens) (read) | 3; 27 Dec 2026; MIT | MCP server. Cuts, dissolves, dips, wipes, palettes, loudness, beats; `track` fits exact cubic-bezier or spring curves; exports to HyperFrames, Remotion, CSS; `compare` checks a render | Choosing what matters; semantics | Own synthetic tests: 33 of 33 cuts exact; 60 of 60 transitions; 54 of 54 curves with at most 0.4% shape error. Known miss: cuts inside only part of the frame; pushes read as moves — [ACCURACY.md](https://github.com/Makkov-design/framelens/blob/main/docs/ACCURACY.md) |
| [sidart10/rem](https://github.com/sidart10/rem) (read) | 0; 22 Oct 2026; MIT | Tracks elements with SAM 3 (cloud, about $0.005 per frame per prompt), removes camera motion, fits named eases with a statistical test, and says "unknown" when no ease clearly wins | Which element to track, prompts | One worked example: rebuild passed 26 of 29 claims. No 3D flips |
| [moritzkremb/claude-eyes](https://github.com/moritzkremb/claude-eyes) (read) | 273; 16 Oct 2026; MIT | "Editing DNA": cuts per minute, shot lengths, caption size and position, loudness, tempo, share of cuts on the beat *against chance*, palette; compares an edit with a reference | Typography, transitions, motion, layout, sound design (agent writes notes) | **[author claim]** 88 of 92 cuts found. Admits it found 0 of 8 soft dissolves in its own video. No easing or motion measurement |
| [zakir5954b-ui/re-edit](https://github.com/zakir5954b-ui/re-edit) (README read) | 3; 22 Dec 2026; MIT | Joins rea-video (whole edit) with reanimate (one animation) and adds curve fitting on any video | Same as those two | No accuracy numbers found |
| [NiazMorshed2007/reanimate](https://github.com/NiazMorshed2007/reanimate) (README read) | 4,512; 31 Oct 2026; MIT | Best on live websites: reads real animation data, rebuilds, films both, compares, repeats 2 to 5 rounds | Spec from frames when only a video exists | Demo only |
| [pouyashahrdami/mimic-mcp](https://github.com/pouyashahrdami/mimic-mcp) (README read) | 36; 25 Dec 2026; MIT | Cuts, transition fingerprints, punch-in with fitted easing, OCR captions (macOS), beats; averages several reels by one creator and reports how consistent they are; renders with Remotion | Recipe details | No accuracy numbers found |
| [heygen-com/hyperframes](https://github.com/heygen-com/hyperframes) (docs read) | 116,745; 30 Dec 2026; Apache-2.0 | Renderer and CLI are open. The "Reference" feature that watches a TikTok, Instagram or X link and copies its editing is in the paid Studio app | Closed | Its guide says a frame-by-frame written transcription gets about 75% of a target in one shot and about 90% after absolute-value corrections; the last 10% does not close from text **[author claim]** — [guide](https://github.com/heygen-com/hyperframes/blob/main/docs/prompting/recreating-references.mdx), [Reference docs](https://github.com/heygen-com/hyperframes/blob/main/docs/studio-app/reference-video.mdx) |

**B. General "let my agent watch a video" tools**

| Repo | Stars, last push, licence | How it samples | Fit for fast cuts |
|---|---|---|---|
| [bradautomates/claude-video](https://github.com/bradautomates/claude-video) (read) | 24,703; 25 Sept 2026; MIT | Local mode: scene-aware frames, 50 or 100 cap, hard limit 2 fps, 512 px. Now recommends sending the video to Gemini's agentic mode instead | Poor locally (2 fps cap in `frames.py`) |
| [HUANGCHIHHUNGLeo/claude-real-video](https://github.com/HUANGCHIHHUNGLeo/claude-real-video) (README read) | 2,498; 30 Dec 2026; MIT | Scene-aware, near-duplicates dropped; agent can re-read any window at chosen fps with a crop, and hear audio | Fair, through re-reads |
| [jordanrendric/claude-video-vision](https://github.com/jordanrendric/claude-video-vision) (partly read) | 1,730; 14 Oct 2026; MIT | Automatic fps and width | Not assessed in detail |
| [oxbshw/watch-skill](https://github.com/oxbshw/watch-skill) (README intro only) | 720; 28 Dec 2026; MIT | Indexes frames, transcript, on-screen text; MCP | Not assessed |
| [tylergibbs1/kymo](https://github.com/tylergibbs1/kymo) (read) | 0; 29 Oct 2026; MIT | Labelled sheets of up to 12 frames sized to the model, onion-skin and difference views, box tracking, bezier and spring fits | Good for one animation |
| [xRias123/agent-glasses](https://github.com/xRias123/agent-glasses) (README read) | 1; 10 Dec 2026; MIT | 30 or 60 fps labelled sheet for a 1 s window, plus full-size frames on disk | Good for one second at a time |

- kymo's own test is the only tool evaluation I found with exact ground truth: 87 questions about interface animations recorded in a browser (start frame, settle frame, easing, dropped frames). Claude Opus 5.5 using kymo got 86 of 87. A fixed script using only kymo's numbers also got 86 of 87 — [kymo reports](https://github.com/tylergibbs1/kymo/tree/main/eval/reports). There is no "model without the tool" arm.

### Inferences
- The kymo result says the measuring code did the work; the model added little on questions with a numeric answer.
- Differentiation is unlikely to come from cut detection or curve fitting alone; open MIT and Apache code already does both. What no tool shows is an *independently verified* rebuild across many real social videos, or element-level tracking of many overlapping captions and graphics at once.
- Star counts here do not track quality: the most careful accuracy work found is in repos with 0 to 3 stars.

### Gaps
- All accuracy figures are self-reported by repo owners on synthetic or tiny sets. None was reproduced here.
- rea-video's public benchmark (17 videos, three model families) states its answers were AI-written and not human-reviewed — [reavideobench.org](https://reavideobench.org), so it should not be used as evidence.
- How HyperFrames Studio actually reads a reference is not public.

---

## Q6. Which techniques are proven for frame-only agents?

### Takeaway
Proven: text timestamps beside each frame, small grids for order and counting, native-size crops, a coarse pass then a dense pass, and motion-blur composites for camera moves only. Not proven: difference images and slit-scan images; no controlled test was found.

### Cited Findings

| Technique | Verdict | Controlled evidence |
|---|---|---|
| **Timestamp as text before each frame** | Best | Beat burned-in timestamps on all three grounding sets (mIoU 48.3 vs 46.3, 43.1 vs 39.8, 56.7 vs 53.6) — [TimeLens, arXiv 2512.14698, Table 2](https://arxiv.org/html/2512.14698). Trained 7B model |
| **Burned-in timestamp or frame number** | Good fallback | GPT-4o with frame numbers: ActivityNet mIoU 23.7 to 33.6, Charades 35.4 to 37.6. Bottom corners beat the centre (39.3 vs 34.1); size 40 beat 20 and 80 — [NumPro, arXiv 2411.10332, Tables 1 and 3](https://arxiv.org/html/2411.10332) (2024) |
| **Grids / contact sheets, for order and counting** | Helps, within limits | Same token count, one model: 1x1 32.9, 3x3 41.1, 4x3 41.2, 4x4 35.9 mIoU, so about 9 to 12 tiles, not 16 — [T2SGrid, arXiv 2603.06973, Table 6](https://arxiv.org/html/2603.06973). Panels raised counting 23.3 to 39.8 — [Video Panels, arXiv 2509.23724, Table 5](https://arxiv.org/html/2509.23724) |
| **Grids, for detail** | Hurts | Video Panels found no gain on the shortest videos (70.1 to 69.2 when always tiled) — [Table 3](https://arxiv.org/html/2509.23724). AnimWeb-Bench: a coding agent that relied on sheets gained 7-22% once it also opened the full-size frames — [arXiv 2611.09769](https://arxiv.org/html/2611.09769) |
| **Opening frames at full size as well as the sheet** | Strong | +11.6% to +15.6% on animation metrics — [arXiv 2611.09769, section 4.3](https://arxiv.org/html/2611.09769) |
| **Crop and enlarge from the original** | Strong for small text and dense images | 29% to 73% on charts, at about 12x cost — [Anthropic recipe](https://platform.claude.com/cookbook/multimodal-crop-tool). For object motion the gain was small (51.7 to 52.5) — [MotionSight, arXiv 2506.01674, Table 6](https://arxiv.org/html/2506.01674v2) |
| **Coarse pass, then dense pass** | Strong | 1 fps overview then up to 24 fps windows: +3 to +14 points on fast action — [arXiv 2611.24184](https://arxiv.org/html/2611.24184). See the 1 fps baseline caveat in Q2 |
| **Blending neighbouring frames into a blur trail** | Good for camera motion, bad for objects | Camera-motion accuracy 34.0 to 48.3 with a 7-frame window; object motion fell 51.7 to 50.8 — [MotionSight, Tables 6 and 13](https://arxiv.org/html/2506.01674v2) (one 7B model) |
| **Computed motion maps or motion vectors added to frames** | Helps modestly | Codec motion vectors: 60.8 to 65.3 on MotionBench — [GOPAgen, Table 6](https://arxiv.org/html/2606.06532). Track-and-map images: most models gained, e.g. Gemini 3.1 Flash Lite +17.0 on one benchmark but +1.9 on another; a few fell slightly — [MEANDER, arXiv 2612.02737, Table 2](https://arxiv.org/html/2612.02737) |
| **Difference images, onion skins** | Unproven | Tools ship them (kymo) but no published with/without result was found |
| **Slit-scan / space-time slices** | Unproven | No test with a language model found |

**Measuring cuts: code vs model [measured]**
- Transition detection F1 on real video: TransNetV2 0.752, AutoShot 0.751, PySceneDetect 0.686, Gemini 3 Pro 0.549, Gemini 2.5 Pro 0.542, Qwen3-VL-32B 0.370. A trained model, TransVLM, reached 0.783 — [arXiv 2604.27975, Table 3](https://arxiv.org/html/2604.27975)
- On long synthetic transitions the order flips: PySceneDetect 0.07 to 0.46 depending on mode, TransNetV2 0.194, Gemini 3 Pro 0.588, TransVLM 0.895 — same table. Classic detectors are for cuts; they miss slow transitions
- OmniShotCut on modern edits: shot F1 0.881 vs TransNetV2 0.814; transition overlap 0.644 vs 0.193; sudden-jump accuracy 0.759 vs 0.262 — [arXiv 2604.24762, Table 1](https://arxiv.org/html/2604.24762). Both papers report their own models

### Inferences
Suggested recipe, assembled from the evidence above (not tested as a whole):
1. Measure first, with code: cuts and transitions, per-element tracks and fitted curves, OCR text timing, loudness, beats, palette.
2. Show the model a labelled overview of about 9 to 12 tiles per image, with text timestamps before each image.
3. Around each cut or motion burst, supply dense consecutive frames, and make opening full-size frames mandatory.
4. Crop small text and captions from the original file.
5. Have the model name and explain what the numbers mean, ask open questions, and mark anything unmeasured as unknown.
6. Prove it: render from the instructions, measure the render with the same code, and compare. This is the only step shown to improve motion after frames are inspected.

### Gaps
- Grid, timestamp and blur results come mostly from older or 7B-class models. Whether they still matter for late-2026 frontier models is unknown; a small in-house test is needed.
- Nothing found measures how well any agent recovers easing, caption animation and beat sync *together* from a real social video.
- Audio is excluded from VideoACE and CineCodeBench, so beat-sync ability of agents is essentially unmeasured in this literature.

---

# Part 5: Tools that measure what is in a video

Checked 2026-12-30. Licences were read from the repo LICENSE/README or the Hugging Face model card. "Last commit" dates come from the GitHub API on that day. Nothing was installed or run, so every speed and accuracy number is the source's own unless it says otherwise. "NC" = non-commercial.

## Summary: what can be measured, and with what

### Takeaway
Cuts, on-screen text, word timing, beats, loudness and global 2D frame motion can be measured well today, on CPU and Windows, with permissive licences. Simple easing curves can too, but only proven on synthetic clips. True 3D camera path, matting and object masks need a GPU or have licence limits. Seven signals have no good ready-made tool: digital zoom/shake vs real camera move, per-word caption styling over time, layered motion graphics, split-screen and inset layout, edit sound effects (whoosh/riser), speed ramps, and recovery of the original grade. Music sections have good models but none with a clean commercial licence.

### Cited Findings
Pick per signal (evidence and links are in the sections below):

| Signal | Best pick now | Licence (code / weights) | CPU + Windows | Confidence |
|---|---|---|---|---|
| Hard cuts, short vertical video | AutoShot or TransNetV2, plus a frame-exact pixel check | MIT / MIT | Yes | Medium (F1 about 0.84 on short video) |
| Gradual transitions with type | OmniShotCut v1.5 | Code: unusual "MITNC-1.0" since 2026-12-20; weights MIT | Runs on Windows CPU in a third-party app | Medium |
| Global 2D pan/zoom/rotate/shake | OpenCV flow + 4-parameter fit (custom code) | Apache-2.0 | Yes | Medium (no benchmark) |
| 3D camera path | MegaSaM; VGGT-1B-Commercial for a permissive-ish feed-forward model | See section | GPU | Medium |
| Point tracks | TAPNext++; AllTracker (MIT) for dense tracks | Apache-2.0; MIT | GPU in all published speeds | High |
| Object masks | SAM 3.1 (best); SAM 2.1 / EdgeTAM (cleaner licence) | SAM License; Apache-2.0 | SAM 3.1 asks for CUDA | High |
| Text detection + reading | PP-OCRv6 via ONNX (RapidOCR wrapper) | Apache-2.0 / Apache-2.0 | Yes | High |
| Font name | storia font-classify (closest Google Font) | Weights MIT; repo has no licence | Probably (ONNX) | Low |
| Easing / spring curves | Frame Lens `track`, or our own version of the same method | MIT | Yes | Medium (synthetic tests) |
| Grade / LUT | None recovers the original LUT. Measure statistics; VideoColorGrading for a transferable LUT | Apache-2.0 code | GPU for the model | Medium |
| Background removal | BiRefNet-V2 / BiRefNet | MIT (V2 also carries the DINOv3 licence) | ONNX files exist | High |
| Depth | DA3-Small/Base, DA3Mono-Large, Video-Depth-Anything-Small | Apache-2.0 | CPU speed not published | Medium |
| Word timing | Montreal Forced Aligner 3.4 | MIT / CC BY 4.0 | Yes (conda) | High |
| Speakers | pyannote community-1 | MIT / CC BY 4.0, gated | CPU speed not published | High |
| Beats, downbeats | Beat This! | MIT / MIT | Yes | High |
| Music sections | None that is clean for commercial use (SongFormer is best but needs an NC model) | See section | GPU in published speeds | High that it is a gap |
| Voice / music / effects stems | BandIt v2 | Apache-2.0 / CC BY-SA 4.0 | Slower than real time on CPU | Medium |
| Loudness | FFmpeg `ebur128` | LGPL build is enough | Yes | High |
| Freeze / duplicate frames | FFmpeg `freezedetect`, own frame differencing | LGPL (but `mpdecimate` is GPL) | Yes | High |
| Speed ramps | None usable | - | - | High that it is a gap |

### Inferences
- A no-GPU host plus desktop CPU covers the first-pass measurements: cuts, text, word timing, beats, loudness, 2D motion, easing of simple elements, freeze frames. The GPU is needed for masks, dense tracks, 3D camera, stems at speed and matting.
- Edited vertical video is unusual input for most of these models. They were trained on camera footage, driving scenes or film, not on composited graphics.

### Gaps
- No public benchmark measures "recover the edit" as a whole (cuts, transitions, zoom keyframes, caption animation, sound design) from a finished short video. I searched arXiv and GitHub several ways and found none.

---

## Shot cuts and gradual transitions

### Takeaway
Cut detection scores about F1 0.95 or more on broadcast but only about 0.84 on short vertical video, where human labellers also disagree. Gradual transitions improved sharply in 2026 with OmniShotCut and TransVLM, which output the start, end and type. On short vertical video, though, an independent test found the 2023 AutoShot beats OmniShotCut on raw cut detection, so use both kinds rather than replacing one with the other.

### Cited Findings
**OmniShotCut (NeurIPS 2026)**
- On its own benchmark: transition overlap (IoU) 0.644 vs 0.193 TransNetV2, 0.253 AutoShot, 0.183 PySceneDetect. Range F1 0.881 vs 0.814 / 0.815 / 0.755. Sudden-jump accuracy 0.759 vs 0.262 / 0.455 / 0.417. BBC F1 0.971 vs 0.967 / 0.952 / 0.889 — [OmniShotCut paper, Table 1](https://arxiv.org/html/2604.24762v2)
- It labels each transition (dissolve, fade, wipe, push, slide, whip pan and others). It was trained on 300K synthetic clips, a quarter of them very short dense cuts of 0.15 to 1.0 s; 4.1% of the synthetic data is whip pans — [paper appendix](https://arxiv.org/html/2604.24762v2)
- v1.5 is recommended: 52.8M parameters, fewer false cuts on camera motion and lighting changes, better on dense fast cuts. The benchmark and training code are not released. Last commit 2026-12-20 — [repo](https://github.com/UVA-Computer-Vision-Lab/OmniShotCut)
- **Licence change:** on 2026-12-20 the code moved from MIT to "MITNC-1.0" (MIT + "No Claude"). It gives no rights to Anthropic or systems Anthropic runs for its own benefit, must be passed on with every copy or derivative, and says it does not stop independent users from working with their own chosen tools. The same file says the model weights, documentation and previously published MIT copies stay MIT — [LICENSE](https://github.com/UVA-Computer-Vision-Lab/OmniShotCut/blob/main/LICENSE), [weights card, MIT](https://huggingface.co/uva-cv-lab/OmniShotCut_v1.5)

**TransVLM (HeyGen, ECCV 2026)**
- A 4B vision-language model with optical flow added. Public data: segment F1 0.783 vs AutoShot 0.751, TransNetV2 0.752, Gemini 3 Pro 0.549. Synthetic data with many effects: 0.895 vs AutoShot 0.299, TransNetV2 0.194, Gemini 3 Pro 0.588. Runs at 0.50x real time on GPU; AutoShot at 0.03 and TransNetV2 at 0.07 — [paper, Table 3](https://arxiv.org/html/2604.27975v1)
- Apache-2.0, needs a CUDA GPU. Benchmark data not released — [repo](https://github.com/heygen-com/TransVLM)

**Independent check on short vertical video**
- SHOT test set (short social videos), out of fold, F1: AutoShot 0.835, a tiny 18K-parameter model 0.830, OmniShotCut v1.5 0.766. On broadcast (BBC) OmniShotCut leads, 0.970 vs 0.954 — [independent Windows CPU comparison](https://github.com/shubhang191/automatic-shot-boundary-detection)
- On the RAI set's gradual transitions, OmniShotCut's median start/end error is 0 / 1 frame (overlap 0.585); AutoShot's is 9 / 10 frames (overlap 0.019) — [cross-dataset report](https://github.com/shubhang191/automatic-shot-boundary-detection/blob/main/research/cross_dataset_eval/REPORT.md)
- Human labels on SHOT agree with a second labelling at only about F1 0.79, so differences of 0.01 mean little. Gradual transitions in short videos are short: median 3 frames, against 40 on BBC — [limitations](https://github.com/shubhang191/automatic-shot-boundary-detection/blob/main/docs/LIMITATIONS.md)
- The author is one person with 0 stars, and the set was reused during development. Treat it as a useful warning, not a verdict.

**Older favourites**
- TransNetV2: MIT, no code change since 2021. ClipShots 77.9, BBC 96.2, RAI 93.9 F1 — [repo](https://github.com/soCzech/TransNetV2)
- AutoShot: MIT, no change since 2023, built on short video; beats TransNetV2 by 4.2% F1 on SHOT. Official weights are only on Baidu — [repo](https://github.com/wentaozhu/AutoShot), [abstract](https://arxiv.org/abs/2304.06116)
- PySceneDetect 0.7.4 (2026-12-05), BSD-3, very active, ships Windows builds. Frame-exact F1 on the short-video set is only 73.9 (its best detector) and 41.1 for its content detector on fades; about 3.5 s per short clip — [its own benchmark](https://github.com/Breakthrough/PySceneDetect/blob/main/benchmark/README.md)
- PERSIST (Aug 2026) reaches parity with TransNetV2 while firing less on flashes and shake; it is weaker on jump cuts and wipes. No code found — [paper](https://arxiv.org/html/2608.29287v1)

### Inferences
- Best design: AutoShot or TransNetV2 proposes cuts, a per-pixel difference check fixes the exact frame, OmniShotCut supplies gradual ranges and types. Test on our own labelled Reels before trusting any of them.
- To use OmniShotCut safely, pin a commit from before 2026-12-20 with the MIT weights, or ask a lawyer about the new clause. It matters because the new clause would have to travel with any open-source app.
- Flash effects and strobing captions are the likely false positives in Reels.

### Gaps
- No tool reports accuracy for zoom transitions or whip pans on real (not synthetic) social videos.
- OmniShotCut CPU speed was not published. The Windows app proves it runs on CPU, but I found no timing.

---

## Camera motion, and separating it from object motion and edit moves

### Takeaway
3D camera tools are good on real camera footage and need a GPU. None separates a real camera move from a zoom or shake added in the edit, and a digital zoom actively fools them: they report the camera moving forward. For Reels, fitting a 2D pan/zoom/rotate per frame is cheaper and closer to what an editor did.

### Cited Findings
**How good is camera reading?**
- CameraBench (3,381 clips): the best geometry method, MegaSaM, reaches about 50% average precision on camera-move classes and beats COLMAP by 1 to 2x. All methods are "far from solving this task". For zoom in/out MegaSaM scores only 11.1 / 10.2, most likely because it does not track a changing focal length (my reading) — [CameraBench, Tables 2 and 9](https://arxiv.org/html/2504.15376)
- It can confuse camera motion with object motion: in a lead-tracking shot with a plain background MegaSaM reports no camera translation and COLMAP crashes; on low-parallax roll shots both invent movement — [Figure 7](https://arxiv.org/html/2504.15376)

**Digital zoom**
- Four feed-forward 3D models shown a 1.95x digital zoom on a tripod all report forward movement, from 4% (VGGT) to 24% (MapAnything) of scene depth. The false motion follows from a wrong focal length — [The Camera That Never Moved](https://arxiv.org/html/2612.46169)

**Current 3D camera models**
- VGGT-Omega is most accurate on moving scenes: Sintel AUC@3 40.0 vs MegaSaM 22.5, DA3 16.2. It is 50x faster than MegaSaM — [paper](https://arxiv.org/html/2605.15195). **Weights are non-commercial research only and gated** — [card](https://huggingface.co/facebook/VGGT-Omega)
- MegaSaM: code Apache-2.0, other materials CC BY; last commit 2026-01-05 — [repo](https://github.com/mega-sam/mega-sam). It pulls in UniDepth and Depth Anything weights with their own licences, which I did not check.
- VGGT: only the separate gated checkpoint allows commercial use (no military use); the original is CC BY-NC — [README](https://github.com/facebookresearch/vggt), [commercial card](https://huggingface.co/facebook/VGGT-1B-Commercial)
- Depth Anything 3 also outputs camera pose. Small and Base are Apache-2.0; Giant is CC BY-NC. For Large 1.1 the GitHub table says CC BY-NC but the model card says Apache-2.0, so ask before using it — [GitHub](https://github.com/ByteDance-Seed/Depth-Anything-3), [card](https://huggingface.co/depth-anything/DA3-LARGE-1.1)
- NVIDIA ViPE is active (last commit 2026-12-11) and Apache-2.0 for NVIDIA's own code, but includes Unik3D code under BY-NC-SA and downloads third-party models. Its newest pose option uses Pi4, which is NC for code and weights — [ViPE README](https://github.com/nv-tlabs/vipe), [Pi4 README](https://github.com/yyfz/Pi4)
- COLMAP is BSD and very active — [repo](https://github.com/colmap/colmap)

**2D building blocks (CPU)**
- OpenCV has `estimateAffinePartial2D`, which fits translation, rotation and uniform scale between two frames with outlier rejection — [source](https://github.com/opencv/opencv/blob/4.x/modules/calib3d/include/opencv2/calib3d.hpp). OpenCV 5.1.0 was released 2026-11-06, Apache-2.0 — [releases](https://github.com/opencv/opencv/releases)
- FFmpeg `vidstabdetect` writes per-frame translation and rotation — [docs](https://ffmpeg.org/ffmpeg-filters.html). vid.stab was GPL through v1.1.2 and has since moved to LGPL-2.1+ — [LICENSE](https://github.com/georgmartius/vid.stab/blob/master/LICENSE)

### Inferences
- Digital zoom and shake leave tells a real camera cannot: every pixel (including burned-in overlays, if they are under the zoom) scales by the same factor, there is no parallax, sharpness drops as scale rises, and movement follows a clean easing curve or repeats. A classifier built on these is custom work but looks feasible.
- Mask people and graphics out before fitting background motion, otherwise a moving presenter reads as camera motion.

### Gaps
- No dataset or tool for "edit zoom/shake vs real camera". Search found only old forensic papers and zoom-as-depth-error papers.
- No published accuracy for the OpenCV method on edited video.

---

## Objects, people, graphics: segmentation, points, flow

### Takeaway
This is the strongest area. SAM 3.1 finds and tracks things by name; TAPNext++ and AllTracker follow points with permissive licences. CoTracker3, the old favourite, is non-commercial. Everything published runs on GPU; for CPU the realistic choices are classic OpenCV trackers.

### Cited Findings
**Segmentation**
- SAM 3.1 (2026-03-27): SA-V test 85.1 vs SAM 3 84.4; DAVIS17 92.7; hard MOSEv2 62.3 vs 60.3. About 7x faster at 128 objects on an H100 — [release notes](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md)
- SAM License: commercial use allowed. You must pass the agreement on with the model, no military/weapons/espionage use, you indemnify Meta, and rights end if you sue over its IP — [LICENSE](https://github.com/facebookresearch/sam3/blob/main/LICENSE). Weights need approval to download — [card](https://huggingface.co/facebook/sam3.1). Asks for Python 3.12+ and a CUDA 12.6+ GPU — [README](https://github.com/facebookresearch/sam3)
- SAM 2 is Apache-2.0 — [repo](https://github.com/facebookresearch/sam2). EdgeTAM is also Apache-2.0: SA-V test 71.7 vs 77.0 for SAM 2.1-B+, 150.9 FPS on an A100, 15.7 FPS on an iPhone 15 Pro Max; exports to CoreML — [repo](https://github.com/facebookresearch/EdgeTAM)

**Detection**
- RF-DETR Nano to Large are Apache-2.0: COCO AP 48.4 to 56.5. Atto, Femto, Pico, XL and 2XL use a different paid licence (PML) — [README](https://github.com/roboflow/rf-detr)
- **Ultralytics YOLO is AGPL-3.0** — [repo](https://github.com/ultralytics/ultralytics)
- MediaPipe is Apache-2.0 and active (v1.5.0, 2026-12-18) — [repo](https://github.com/google-ai-edge/mediapipe)

**Point tracking** (average position accuracy on TAP-Vid / on harder sets, one independent harness)

| Model | TAP-Vid | Harder sets | Parameters | Licence |
|---|---|---|---|---|
| VimoTracker-Cosmos | 82.9 | 65.1 | 2,371M | code Apache, **weights CC BY-NC** |
| AllTracker | 79.3 | 53.8 | 17M | MIT |
| Track-On-R | 79.1 | 57.5 | 53M | repo MIT; needs gated DINOv3 weights |
| TAPNext++ | 77.1 | 54.0 | 195M | Apache-2.0 |
| CoTracker3 | 77.1 | 53.4 | 26M | **mostly CC BY-NC** |

- Scores: [VimoTracker paper, Table 1](https://arxiv.org/html/2612.13468). Licences: [vimo](https://github.com/CompVis/vimo-tracker), [AllTracker](https://github.com/aharley/alltracker), [Track-On](https://github.com/gorkaydemir/track_on), [TAPNet](https://github.com/google-deepmind/tapnet), [CoTracker](https://github.com/facebookresearch/co-tracker)
- TAPNext++ tracks 256 points at 193 FPS on an H100 with about 5 ms delay — [paper, Table 2](https://arxiv.org/html/2604.10582v1). CoTracker's last code commit is January 2025.

**Optical flow** (Spring 1px error, lower is better; time per 1080p pair on an RTX 3090)
- WAFT-DINOv3 3.182 (408 ms, BSD-3), FreeFlow 3.192 (**CC BY-NC-SA**, see [README](https://github.com/msu-video-group/freeflow)), MEMFOF 3.289 (262 ms, 1.9 GB, BSD-3), SEA-RAFT 3.686 (198 ms, BSD-3), RAFT 6.790 — [FreeFlow paper, Table 3](https://arxiv.org/html/2609.11486), [WAFT](https://github.com/princeton-vl/WAFT), [MEMFOF](https://github.com/msu-video-group/memfof), [SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT)
- DIS flow runs at 300 to 600 Hz on one CPU core — [paper](https://arxiv.org/abs/1603.03590) — and is built into OpenCV with Lucas-Kanade point tracking — [source](https://github.com/opencv/opencv/blob/4.x/modules/video/include/opencv2/video/tracking.hpp)

### Inferences
- Graphic elements (stickers, cards, arrows) have flat colour and sharp edges and no benchmark covers them. SAM 3.1 with a text prompt is worth testing; template matching may be more exact for rigid ones.

### Gaps
- No CPU speed for SAM 3.1, SAM 2.1, EdgeTAM or any neural tracker from a primary source.
- Track-On-R's own checkpoint licence was not checked separately from the repo.

---

## On-screen text: reading, position, timing, font

### Takeaway
Plain captions can be read well on CPU with PP-OCRv6 (June 2026), which replaces PP-OCRv5; decorated text is weaker. Tracking size and opacity per frame and word-by-word highlight timing have no ready tool, though they can be built from OCR boxes plus pixel measurement. Naming the exact font is not reliable; "closest Google Font" is.

### Cited Findings
**OCR**
- PP-OCRv6 (1.5M, 7.7M or 34.5M parameters): text detection 86.2% (medium), 84.1% (small), 80.6% (tiny) vs 81.6% for PP-OCRv5 server, on Baidu's own in-house benchmark — [paper, Table 4](https://arxiv.org/html/2606.13108)
- **Weak spot for us:** on artistic text, detection falls to 69.0% (medium), 65.3% (small) and 60.1% (tiny) — [Table 4](https://arxiv.org/html/2606.13108). Reading artistic text: 71.2% (medium), 68.4%, 54.7%, against 94.1% for printed English on medium — [Table 6](https://arxiv.org/html/2606.13108).
- CPU speed per image, end to end, Intel Xeon with ONNX Runtime: medium 3.31 s, small 0.61 s, tiny 0.22 s. With OpenVINO: 1.40 / 0.59 / 0.20 s. Apple M4 with ONNX: 5.55 / 1.29 / 0.35 s — [Table 9](https://arxiv.org/html/2606.13108)
- Weights Apache-2.0 with official ONNX files — [example card](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx). One model covers 50 languages; C++ deployment supports Windows — [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- RapidOCR wraps these in ONNX with no Paddle install: Apache-2.0, last release 2026-12-08 — [repo](https://github.com/RapidAI/RapidOCR)

**Video text tracking**
- GoMatching has **no licence file**, so no rights are granted — [repo](https://github.com/Hxyz-123/GoMatching)

**Font**
- Vision-language models read the words but not the type: across 15 models, colour 89 to 100% correct, font family and size 22 to 81%, font style at best 33.6% where guessing gives 25% — [FontBench](https://arxiv.org/html/2603.08497)
- storia font-classify covers about 3,000 Google Fonts in ONNX. The weights card says MIT; the GitHub repo has no licence file; no change since March 2024; no accuracy published — [repo](https://github.com/Storia-AI/font-classify), [card](https://huggingface.co/storia/font-classify-onnx)
- Mixfont Font Finder: the open version covers 500 Google Fonts; GitHub detects no licence and it points commercial users to a paid product — [repo](https://github.com/mixfont/lens)
- The ReDesign system (ECCV 2026) rebuilds editable layers from a still image and used the paid WhatFontIs API for font names — [paper, Table 5](https://arxiv.org/html/2607.25565)

**Text pixels and removal**
- Hi-SAM segments text strokes; repo Apache-2.0 — [repo](https://github.com/ymy-k/Hi-SAM)

### Inferences
- Cheap recipe: run the small OCR model on a few frames per second and on every cut, then track each found box at full frame rate by image matching. That avoids OCR on every frame.
- Word-by-word timing has two sources that check each other: the audio alignment, and the frame where a word's colour or box changes. The visual one is the true editing decision.
- Size and position come from the tracked box. Opacity needs the text colour against its background and is less exact.
- Match fonts by rendering the read text in candidate fonts and comparing shapes. This is custom, but gives a score we can show.

### Gaps
- No accuracy figure for PP-OCRv6 on animated captions in video. Its artistic-text score is the closest proxy.
- FontVLM (mentioned in search as CVPR 2026 Findings) could not be found or read.

---

## Animation curves: position, scale, rotation, opacity, easing, springs

### Takeaway
Better than expected. A small MIT tool, Frame Lens (Dec 2026), already recovers easing and spring curves from pixels almost perfectly on clean synthetic clips. It has not been shown on real motion graphics, has no rotation, and follows one element at a time. Layered graphics remain unsolved.

### Cited Findings
- **Frame Lens `track`:** 54 synthetic clips of one moving square; right curve type 54 of 54; worst shape error 0.4% of the travel; duration within 0.46 frames; spring stiffness and damping within 0.2% — [ACCURACY.md](https://github.com/Makkov-design/framelens/blob/main/docs/ACCURACY.md)
- Scale and opacity are weaker: duration off by up to about 1.3 frames. Moves of 5 frames or fewer are marked unreliable. The author lists the limits: sharp square, no motion blur, straight line, still background; it reads position, size and brightness only — [same file](https://github.com/Makkov-design/framelens/blob/main/docs/ACCURACY.md)
- Its `style` step also found 60 of 60 synthetic dissolves, dips and wipes, and 7 of 7 cuts between 2 and 3 frame shots at each frame rate. It misses pushes and cuts inside a picture-in-picture — [same file](https://github.com/Makkov-design/framelens/blob/main/docs/ACCURACY.md)
- MIT, Node 20+, npm install with a Windows command, no API key for local tools, v2.4.1 of 2026-12-15, 3 stars, one author — [repo](https://github.com/Makkov-design/framelens)
- **reanimate** (MIT, 4.5K stars) fits a tracked property to named easings and springs, but is built to film live web pages — [repo](https://github.com/NiazMorshed2007/reanimate). **re-edit** (MIT, 3 stars) feeds it with OpenCV tracks from any video; no accuracy published — [repo](https://github.com/zakir5954b-ui/re-edit)
- **Layers:** Fast Sprite Decomposition (ECCV 2024) recovers textures plus per-frame affine and opacity from animated graphics, but needs hand-drawn boxes and 20,000 optimisation steps. MIT, archived — [paper](https://arxiv.org/html/2408.03923), [repo](https://github.com/CyberAgentAILab/sprite-decompose)
- LiveSVG fits a known SVG to a video; you must already have the SVG. About 9 minutes and 7.1 GB GPU per clip — [paper](https://arxiv.org/html/2605.30174)
- LottieGPT and MotionGraphicsBench cover generating or editing Lottie, not recovering it from video — [LottieGPT](https://arxiv.org/html/2604.11792), [MotionGraphicsBench](https://arxiv.org/html/2611.10592)

### Inferences
- The maths of curve fitting is not the hard part. The hard part is tracking the right element through motion blur, overlap and scaling in compressed video. That is where custom work and test data pay off.
- At 30 fps a 200 ms pop is 6 frames, which is right at the limit where curve shape can be told apart. Many Reels caption pops will be "approximately ease-out", and the notes should say so.
- We can build ground truth cheaply: render our own animated captions with known curves, compress them like Instagram does, and score any tool on them.

### Gaps
- No accuracy on real footage for any tool. No tool reports rotation, 3D tilt, blur or mask reveals.
- Frame Lens numbers are the author's own; nobody has repeated them.

---

## Colour grade, LUT, contrast, grain, overlays

### Takeaway
The exact LUT cannot be recovered from the finished video alone, because the ungraded original is missing. What works is measuring the result (black and white points, contrast, saturation, colour casts) and, if wanted, generating a similar LUT. All open grading models are look transfer, not measurement.

### Cited Findings
- **VideoColorGrading** (ICCV 2025) makes a LUT from a reference with a diffusion model: 24.55 dB PSNR on film clips against 21.41 for the next best, about 12 s per clip on GPU. Code Apache-2.0 — [paper](https://arxiv.org/html/2508.00548), [repo](https://github.com/seunghyuns98/VideoColorGrading)
- **Deep Analog** (Aug 2026) reads a `.cube` LUT plus grain and halation settings from one reference: 22.05 dB; 5.2 ms at 1080p on an RTX 4060. Its author reports that the look also bakes in the lighting of the reference shot and can fail on other scenes. I found no code link — [paper](https://arxiv.org/html/2608.14702)
- **CanonCGT** (June 2026) claims the best fidelity, colour error 5.46 vs 15.21 for the next best, all measured by its authors. I found no code link — [paper, Table 1](https://arxiv.org/html/2606.01638)
- FFmpeg `signalstats` logs per-frame luma and chroma minimum, average, maximum and percentiles — [docs](https://ffmpeg.org/ffmpeg-filters.html)
- Grain: `grav1synth` (MIT, last commit 2026-11-30) makes AV1 grain tables by comparing a source with a denoised copy — [repo](https://github.com/rust-av/grav1synth)

### Inferences
- Instagram and TikTok re-encoding removes most real grain, so grain read from a downloaded Reel is mostly compression noise. Treat it as "grain: yes/no", not a setting.
- Grade per shot, not per video: one Reel often mixes sources.
- Overlay textures (light leaks, dust, scan lines) can be found as a pattern repeating across shots. No tool found.

### Gaps
- No tool for recovering vignette, glow, chromatic aberration or overlay blend modes.
- VideoColorGrading weights licence not stated beyond the code licence.

---

## Layout, depth, picture-in-picture, background removal

### Takeaway
Background removal is solved with MIT weights. Depth is available with Apache weights if you choose the right size. Picture-in-picture and split-screen detection has no dataset or model.

### Cited Findings
- **BiRefNet** scored best on every measure in an independent human-matting test (mean error 2.30; SAM 3 scored 3.92; MatAnyone 2 came second) — [HUG-VIS](https://arxiv.org/html/2608.26517)
- **BiRefNet-V2** (Nov/Dec 2026): 0.936 vs 0.896 on DIS5K, 18.4 FPS on an RTX 5090, ONNX files including 8-bit — [BiRefNet README](https://github.com/ZhengPeng7/BiRefNet), [V2 README](https://github.com/ZhengPeng7/BiRefNet-V2). MIT, and V2 must also follow Meta's DINOv3 licence. The author says some training sets are research-only and argues this does not bind users of the weights; he calls that his own view, not legal advice.
- **Traps:** RMBG-2.0 has its own Bria licence and is gated — [card](https://huggingface.co/briaai/RMBG-2.0). MatAnyone 2 uses the S-Lab License, which allows non-commercial use only — [LICENSE](https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE.txt). SAM2Matting is CC BY-NC-SA — [README](https://github.com/FudanCVL/SAM2Matting). RobustVideoMatting is GPL-3.0 — [LICENSE](https://github.com/PeterL1n/RobustVideoMatting/blob/master/LICENSE)
- **Depth:** Video-Depth-Anything Small is Apache-2.0; Base and Large are CC BY-NC — [README](https://github.com/DepthAnything/Video-Depth-Anything). DA3Mono-Large and DA3Metric-Large are Apache-2.0 — [README](https://github.com/ByteDance-Seed/Depth-Anything-3)
- **Still-image layers:** LayerD (Apache-2.0, archived Jan 2026) splits a flat design into layers — [repo](https://github.com/CyberAgentAILab/LayerD)
- Split screens: search found only edge-line heuristics inside other papers and products, no dataset or model.

### Inferences
- Picture-in-picture and split screen can be found by long straight edges that stay still while the content on each side moves independently, plus face boxes. This is custom but simple.
- Per-region analysis matters: Frame Lens documents that it misses a cut that happens only inside an inset.

### Gaps
- No CPU timing for BiRefNet-V2 ONNX.
- RMBG-2.0's full licence text was not opened; I only confirmed it is a custom, gated licence.

---

## Speech, speakers, music, effects, loudness, cut-to-beat

### Takeaway
Mostly measurable on CPU. The surprise: for word timing the classic Montreal Forced Aligner beats every newer open model, and Whisper's own timestamps are several frames off. Edit sound effects have no ready detector, and the good music-section model is not cleared for commercial use.

### Cited Findings
**Word timing** (FA-Bench: mean error in ms, clean conversational speech / with noise, reverb and music; one frame at 30 fps is 33 ms)

| System | Clean | Degraded | Licence |
|---|---|---|---|
| Montreal Forced Aligner 3.4 | 21.3 | 35.6 | MIT, model CC BY 4.0 |
| Charsiu | 28.1 | 60.3 | MIT repo, no change since 2022 |
| Qwen3-ForcedAligner 0.6B | 33.8 | 50.8 | Apache-2.0 |
| MMS-FA | 37.1 | 41.2 | base model CC BY-NC |
| WhisperX | 41.7 | 52.0 | BSD-2 |
| CrisperWhisper | 43.1 | 52.5 | **weights CC BY-NC** |
| Parakeet TDT (times its own words) | 80.7 | 80.5 | CC BY 4.0 |
| Whisper large-v3 (times its own words) | 122.7 | 123.0 | not checked for this size; large-v3-turbo is [MIT](https://huggingface.co/openai/whisper-large-v3-turbo) |

- Scores: [FA-Bench, Table 1](https://arxiv.org/html/2609.32396). Qwen3-ASR then MFA gives 22.7 ms and 10.4% word error with no transcript supplied — same table. The benchmark's owner sells one of the ranked services (Olign).
- Licences: [MFA](https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner), [MFA English model](https://mfa-models.readthedocs.io/en/latest/acoustic/English/English%20MFA%20acoustic%20model%20v3_1_0.html), [Qwen3 aligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B), [CrisperWhisper](https://huggingface.co/nyralabs/CrisperWhisper), [Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), [WhisperX](https://github.com/m-bain/whisperX)
- **Trap:** the popular `ctc-forced-aligner` package is BSD, but its default MMS model is CC BY-NC — [model card](https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner)
- MFA installs through conda — [docs](https://montreal-forced-aligner.readthedocs.io/en/latest/installation.html) — with a Windows package — [conda-forge](https://anaconda.org/conda-forge/montreal-forced-aligner). Its English model was trained on read speech in low noise. sherpa-onnx (Apache-2.0, active) is the simplest way to run speech models on a desktop CPU — [repo](https://github.com/k2-fsa/sherpa-onnx)

**Speakers**
- pyannote community-1: error 11.2% VoxConverse, 17.0% AMI, 44.6% AVA-AVD (film clips) — [README](https://github.com/pyannote/pyannote-audio). CC BY 4.0, gated behind a form — [card](https://huggingface.co/pyannote/speaker-diarization-community-1). NVIDIA's offline Sortformer v1 is CC BY-NC; the streaming v2.1 uses NVIDIA's open licence — [v1](https://huggingface.co/nvidia/diar_sortformer_4spk-v1), [v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1)

**Beats and sections**
- Beat This!: GTZAN F1 89.1 beats, 78.3 downbeats, counted within ±70 ms — [paper](https://arxiv.org/html/2407.21658). Code and weights MIT, with a warning that some training files are copyrighted; runs on CPU; the small model is 8.1 MB and scores 88.8 / 77.2; last commit 2026-05-28 — [repo](https://github.com/CPJKU/beat_this). Not replaced: the new Beat This! Live is a real-time version that scores lower (86.7 / 74.1) — [abstract](https://arxiv.org/abs/2611.34277)
- **Trap:** madmom's model files are CC BY-NC-SA — [README](https://github.com/CPJKU/madmom). Essentia is AGPL-3.0 — [repo](https://github.com/MTG/essentia). librosa is ISC — [repo](https://github.com/librosa/librosa)
- Sections: SongFormer finds boundaries within 0.5 s at 0.70 vs 0.60 for All-In-One; a song takes 2 to 4 s on an L40 GPU. Code CC BY 4.0 — [repo](https://github.com/ASLP-lab/SongFormer). **Trap:** it downloads MuQ, whose weights are CC BY-NC — [MuQ card](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter). The alternatives are no cleaner: All-In-One is MIT but installs madmom (NC models), needs a manual source build on Windows and has had no code since 2023 — [repo](https://github.com/mir-aidj/all-in-one); LinkSeg has no licence file and also uses madmom — [repo](https://github.com/morgan76/LinkSeg)

**Voice / music / effects**
- BandIt: 13.9 / 7.3 / 7.1 dB SI-SDR for speech, music, effects on DnR v3-stereo, but 1.34x real time on one CPU core. LiteCASS matches it with 1.06M parameters at 0.012x real time on CPU; I found no released code — [LiteCASS, Tables 1 and 3](https://arxiv.org/html/2609.23453)
- BandIt v2 code Apache-2.0 — [repo](https://github.com/kwatcharasupat/bandit-v2); weights **CC BY-SA 4.0** (share-alike) — [Zenodo](https://zenodo.org/records/12701995). A widely used video-teardown tool already ships it in ONNX form (about 149 MB) — [rea-video](https://github.com/JuneYaooo/rea-video/blob/main/pyproject.toml)
- **Trap:** Demucs code is MIT, but its maintainer says the weights licence "is not clear" and part of the training data was research-only — [README](https://github.com/adefossez/demucs)
- Vocals only: MelBand RoFormer (Kim) 10.98 dB vs HTDemucs 8.38 — [score list](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/docs/pretrained_models.md); card says MIT — [card](https://huggingface.co/KimberleyJSN/melbandroformer)
- SAM Audio isolates any described sound and can return its time spans. SAM License, gated — [README](https://github.com/facebookresearch/sam-audio)

**Sound effects**
- No detector for whooshes, risers or hits was found. AudioSet does have "Whoosh, swoosh, swish", "Thump, thud", "Boom" and "Ding" classes — [ontology](https://github.com/audioset/ontology/blob/master/ontology.json)
- PretrainedSED offers five models trained on AudioSet's time-stamped labels, MIT, last commit May 2025 — [repo](https://github.com/fschmid56/PretrainedSED). AudioSet audio comes from YouTube, so training-data rights are unsettled.

**Loudness**
- FFmpeg `ebur128` logs momentary, short-term and integrated loudness 10 times a second — [docs](https://ffmpeg.org/ffmpeg-filters.html). pyloudnorm is MIT — [repo](https://github.com/csteinmetz1/pyloudnorm)

### Inferences
- Cut-to-beat alignment is plain arithmetic once cuts and beats are exact: distance from each cut to the nearest beat. But the standard ±70 ms beat window is about 2 frames at 30 fps, so "on the beat" should be claimed to within 2 frames, not 1. Refine beats to the nearest audio onset.
- Ducking = music-stem loudness while speech is present minus while absent. Accuracy is limited by how cleanly the stems separate.
- A sound effect near a cut can be found as an onset in the effects stem that matches no beat. Naming it needs a small classifier trained on our own licensed effects.
- For a commercial product, prefer BandIt v2 or SAM Audio over Demucs until the weights question is answered.

### Gaps
- No beat tracker is tested on 7 to 30 second clips, which start mid-song and are cut to fit.
- FA-Bench is English only.
- No published measure of ducking accuracy.

---

## Speed ramps, freeze frames, duplicated frames, true frame rate

### Takeaway
Freeze and duplicate frames are simple to measure. The speed of a ramp has no usable tool: the best paper's code has no licence, and speed can only be estimated, since normal speed is unknown.

### Cited Findings
- FFmpeg `freezedetect` reports start, end and length of still stretches; `vfrdet` reports variable frame timing — [docs](https://ffmpeg.org/ffmpeg-filters.html)
- `mpdecimate` drops near-duplicate frames, which exposes the true frame rate, but it is one of FFmpeg's **GPL** filters, as is `cropdetect` — [FFmpeg LICENSE.md](https://github.com/FFmpeg/FFmpeg/blob/master/LICENSE.md)
- **Seeing Fast and Slow** (ECCV 2026): finds speed changes with 92.4% accuracy vs Gemini 2.5 59.5% and a flow-based method 80.4%. It fails when there is little motion or people move slowly on purpose — [paper](https://arxiv.org/html/2604.21931). Its repo has **no licence** — [repo](https://github.com/Seeing-Fast-and-Slow/Seeing-Fast-and-Slow)
- **Visual Chronometer** estimates real-world capture speed with a 3.46 fps mean error (average true value 38.8) — [paper](https://arxiv.org/html/2603.14375). No licence file — [repo](https://github.com/taco-group/Pulse-of-Motion)

### Inferences
- In an edit, a ramp shows as a smooth change in background-motion speed within one shot, often with repeated or blended frames. Duplicate-frame patterns (for example every second frame repeated) give the exact slow-down for footage that was not interpolated. This is custom work.

### Gaps
- No tool returns a speed curve with keyframes.

---

## Licence and packaging traps in one list

### Takeaway
The most common mistake would be trusting the code licence. Many of the best-known weights are non-commercial while their code is not.

### Cited Findings
- **Non-commercial weights:** CoTracker3, FreeFlow, MuQ (inside SongFormer), MatAnyone 2, VGGT (original), VGGT-Omega, Pi3X and Pi4, DA3 Giant, Video-Depth-Anything Base/Large, VimoTracker, SAM2Matting, CrisperWhisper, MMS aligners, madmom models, Sortformer v1. Sources are in the sections above; Pi3X — [card](https://huggingface.co/yyfz233/Pi3X)
- **GPL / AGPL:** Ultralytics YOLO, Essentia (AGPL-3.0); RobustVideoMatting, Parselmouth (GPL-3.0) — [Parselmouth](https://github.com/YannickJadoul/Parselmouth); FFmpeg if built with `--enable-gpl`; vid.stab up to v1.1.2
- FFmpeg stays LGPL if built without `--enable-gpl` and non-free parts — [FFmpeg legal page](https://www.ffmpeg.org/legal.html)
- **No licence at all (no rights granted):** GoMatching, LinkSeg, Mixfont Font Finder (none detected by GitHub), Seeing Fast and Slow, Visual Chronometer; the storia font repo (weights card says MIT)
- **Conflicting or unclear:** DA3-LARGE-1.1, Demucs weights, OmniShotCut code after 2026-12-20
- **Gated downloads** (each user must accept terms, which breaks silent install in a desktop app): SAM 3.1, SAM Audio, VGGT-1B-Commercial, pyannote community-1, RMBG-2.0

### Inferences
- The open-source desktop app is the harder case. Custom terms (SAM License, DINOv3 licence, OmniShotCut's new clause, CC BY-SA weights) must travel with the files, so download them on first use rather than bundling them.
- Many ready-made Windows FFmpeg builds switch GPL parts on (from general knowledge, check the build you pick). Ship an LGPL build and avoid `mpdecimate` and `cropdetect`.

### Gaps
- Not legal advice; none of this was checked by a lawyer. Training-data terms are rarely stated, so absence of a warning is not clearance.

---

## What needs custom work

### Takeaway
Custom work is mostly joining good measurements together, not training large models.

### Cited Findings
- Agents edit video today with a gap in craft, not in following instructions; Timeline-Bench calibrated its quality test on 2,582 blind judgments by 43 editors — [abstract](https://arxiv.org/abs/2609.35143)
- Existing open teardown tools already combine many of these parts: rea-video (Apache-2.0, 23K stars, last commit 2026-12-28) — [repo](https://github.com/JuneYaooo/rea-video) — and Frame Lens (MIT) — [repo](https://github.com/Makkov-design/framelens)

### Inferences
Ordered by value for copying an editing style:
1. **Caption track:** text, box, size, colour, opacity and highlighted word, per frame, with a fitted curve per word. Built from PP-OCRv6 + image tracking + curve fitting.
2. **Edit zoom and shake vs camera move:** 2D fit on the masked background, plus parallax and sharpness checks.
3. **Several overlapping graphic layers**, each with its own curve. The hardest item; research-level.
4. **Sound-effect onsets and types**, tied to cuts and text entries.
5. **Layout map:** split screens, insets and cuts inside them.
6. **Speed curve** per shot.
7. **Music sections** with a clean licence. For 7 to 30 second clips, energy changes and downbeats may be enough.
8. **Colour description per shot**, not a claimed LUT.
9. **A test set.** We render edits with known answers, compress them like the platforms do, and score every tool above on them. Without it none of these picks is proven for Reels.

### Gaps
- I did not test any tool. Accuracy on real Reels is unknown for nearly every pick here.

---

# Part 6: Rebuild, render, compare, correct

Read on 2026-12-30. Every source linked below was opened and read (PDF text, repository source, or page). Tags: **[M]** measured result in a paper, **[V]** vendor or author claim, not independently checked, **[C]** read in source code, **[U]** unconfirmed. arXiv papers are preprints unless stated. Model names are as printed in the papers.

## 1. Which papers and tools recover an edit list, timeline, layers or effects from a finished video?

### Takeaway
Video-to-code (HTML, Canvas, SVG, Three.js, Remotion, Blender) is the active route. Nobody found recovers a true multi-track edit project from an arbitrary finished social video with reported accuracy. Tools that claim it combine classical measurement (cuts, OCR, beats) with an agent that writes the project.

### Cited Findings

**Research: video in, program out**

| System | Date | What it rebuilds | Test set | Source |
|---|---|---|---|---|
| Animation2Code | v3 6 Dec 2026 (NeurIPS 2026 listing seen in search only) | Web animation as HTML/CSS/JS; calls the task "animation de-rendering" | 1,069 CodePen animations, 2-8 s | [arXiv 2606.28593](https://arxiv.org/abs/2606.28593) |
| ReelCodeBench | 26 Nov 2026 | Motion-graphics video to HTML program, then edits its own program | 420 videos, 2.9-179 s, median 20 s; 87 from YouTube and other video sites, 37 from X, rest rendered from code | [arXiv 2611.36565](https://arxiv.org/abs/2611.36565) |
| FrontierVideo | 29 Nov 2026 | Remotion project or Blender camera from a reference video | 100 tasks, 80 of them reconstruction; median 17.5 s | [arXiv 2611.39988](https://arxiv.org/abs/2611.39988) |
| AnimWeb-Bench | 6 Nov 2026 | Whole animated webpage from video plus its assets | 124 real pages, 33 animation types | [arXiv 2611.09769](https://arxiv.org/abs/2611.09769) |
| WebVR | 11 Mar 2026 | Webpage from demo video | 175 synthetic pages | [arXiv 2603.13391](https://arxiv.org/abs/2603.13391) |
| Code2Video-Compass (V2V track) | v2 30 Nov 2026 | A 2-10 s reference clip rebuilt inside a longer video | 693 V2V tasks, 347 scored | [arXiv 2610.28416](https://arxiv.org/abs/2610.28416) |
| FrontierCutBench P04 "Motion Replication" | 17 Dec 2026 | Editable motion-graphics project from reference plus its separated assets | 30 tasks, 20-84 s | [arXiv 2612.29424](https://arxiv.org/abs/2612.29424) |
| CineRecon | 12 Oct 2026 | Film, game and real footage as an animated Blender scene, multi-shot | 50 videos, 360 clips | [arXiv 2610.16577](https://arxiv.org/abs/2610.16577) |
| 4DCodeBench | 2 Oct 2026 | Real and synthetic physical scenes as graphics code | 200 scenes | [arXiv 2610.03715](https://arxiv.org/abs/2610.03715) |
| CodingDINO | v2 1 Dec 2026 | Images and video to SVG, HTML, Three.js, Blender; trained by reinforcement learning on render similarity | 6 benchmarks | [arXiv 2611.40817](https://arxiv.org/abs/2611.40817) |
| OmniLottie | 2 Mar 2026 | Video (also text, image) to Lottie | own MMLottie benchmark | [arXiv 2603.02138](https://arxiv.org/abs/2603.02138) |
| Code-as-VAE | 14 Dec 2026 | Real footage as a short readable program of block copies and warps in YUV | 64 unseen clips | [arXiv 2612.22347](https://arxiv.org/abs/2612.22347) |

- CraftTrace (Adobe Research and HKUST, 24 Sep 2026) "unflattens" a finished multi-shot video into story, scenes, characters, shots and dependencies for generative editing. Recovery took 5.59 min on average against 29.88 min for Codex. The runtime comparison is efficiency only; no structural accuracy figure was found in the text **[M]** — [arXiv 2609.30623](https://arxiv.org/abs/2609.30623)
- WeVisCut (Tencent WeChat, 28 Oct 2026) names "editing inversion": it recovers narration timing and shot intent from 3,750 finished videos, then replays that intent with real tools to make 130K training examples. The authors state that finished videos do not expose the tool calls, failures or repairs **[M]** — [arXiv 2610.38352](https://arxiv.org/abs/2610.38352)
- CutAgent (JD.com, 17 Nov 2026) reverse-extracts "creative genes" (narrative units, transition, music and caption rules) from about 70K real ads with click-through data, then plans new ads from them — [arXiv 2611.22418](https://arxiv.org/abs/2611.22418)

**Tools: source code or docs read**
- **HyperFrames `/reverse-any-video`** (HeyGen). First commit 30 Oct 2026, reverted the same day, re-landed 31 Oct. It rebuilds any video as an editable HTML project: text, captions, stickers, cards and UI in HTML; photos and logos cut out of the original; people re-shot with HeyGen; painted or 3D films regenerated shot by shot because "the layers do not come apart". Needs the Pro plan. Vendor says about 20-50 minutes **[C][V]** — [SKILL.md](https://github.com/heygen-com/hyperframes/blob/main/skills/reverse-any-video/SKILL.md), [animated.md](https://github.com/heygen-com/hyperframes/blob/main/skills/reverse-any-video/references/animated.md), [start.md](https://github.com/heygen-com/hyperframes/blob/main/skills/reverse-any-video/references/start.md)
- **OpenMotion** (`nexu-io/openmotion`, created 11 May 2026, about 21.7K stars). New entrant. It takes an uploaded reference or a pasted social link and recreates it with the user's own brand kit. Writes HTML plus a `Motion.md` file for shot order, timing and transitions. No accuracy figure in the README **[V]** — [README](https://github.com/nexu-io/openmotion)
- **rea-video** (`JuneYaooo/rea-video`, created 29 Oct 2026, about 23K stars). Shot-by-shot breakdown into `VIDEO.md`: how each shot was made, camera, lighting, captions timeline, stickers, BPM, key, sound effects. It does not generate the project: "The tool doesn't generate this project itself; the agent writes it" **[C]** — [replicate.md](https://github.com/JuneYaooo/rea-video/blob/main/docs/en/replicate.md), [what-it-detects.md](https://github.com/JuneYaooo/rea-video/blob/main/docs/en/what-it-detects.md)
- **mimic-mcp** (`pouyashahrdami/mimic-mcp`, created 4 Aug 2026, 36 stars). Measures cuts, transition type, in-shot zoom with easing, OCR captions and beats into a "style spec", drafts a recipe, renders in Remotion, re-measures its own render and diffs the two specs **[C]** — [README](https://github.com/pouyashahrdami/mimic-mcp), [spec-diff.ts](https://github.com/pouyashahrdami/mimic-mcp/blob/main/src/spec-diff.ts)

### Inferences
- Two problems get mixed up: exact rebuild (same content, same frames) and style transfer (same choices, new content). Research measures almost only the first.
- Code-as-VAE shows pixel fidelity is not understanding. It reaches 38.38 dB mean PSNR on real clips, but its programs are block copies and warps, not captions, cuts or layers. A high pixel score alone does not prove the edit was recovered.

### Gaps
- No paper found that scores recovery of a full NLE timeline (tracks, trims, speed ramps, effect names, caption styles) from finished short social videos.
- arXiv's search API was rate-limited, so coverage leans on web and arXiv page search. A paper with unusual wording could be missed.
- 21.7K, 23K and 116K star counts are GitHub's own; they say nothing about quality.

## 2. What accuracy do they report, and what fails?

### Takeaway
Best models score about 60-70 out of 100 on rebuilding motion graphics from pixels alone, and about 95 when given the separated assets. Motion is the weakest dimension everywhere, and errors in the rebuild carry into later edits.

### Cited Findings
- **ReelCodeBench** **[M]** — [Tables 1, 2, 4](https://arxiv.org/abs/2611.36565)
  - Best reconstruction 70.7 (GPT-6 Astra), then 69.7 (GPT-6.1 Sol) and 63.0 (Claude Opus 5.5). Only 1 of 16 models passes 70. One-shot, no feedback loop.
  - Motion is the lowest rubric dimension across the 16 models. For Opus 5.5: text 75.4, layout 75.4, style 74.5, timing 58.0, motion 49.5.
  - Scores drop up to about 20 points on hand-drawn, 3D and particle visuals. Charts and UI are easiest.
  - The best editor keeps only about 60% of what should stay unchanged. Timing edits are the hardest edit type for all models.
- **FrontierVideo**, agents with six hours per task and a render loop **[M]** — [Table 4, Section 4.3](https://arxiv.org/abs/2611.39988)
  - Claude Opus 5.5 (in Claude Code) leads: visual recreation 72.9, footage editing 69.0, camera 60.7, **motion fusion 26.4**. No system passes 26.4 on coupled motion.
  - In footage editing, 80% of lost points come from targets missed completely, not from imprecise ones.
  - "Footage editing" here means placing stills, vectors and fonts. Cutting real clips is "not yet covered", and audio is not scored.
- **FrontierCutBench P04**: up to 94.61 (GPT-6.3-astra), Opus 5.5 84.77, 13-system mean 69.82. The agent is given the separated graphic assets. Motion fidelity still trails: median 0.688 against 0.866 for visual fidelity **[M]** — [Section 3](https://arxiv.org/abs/2612.29424)
- **Animation2Code**: appearance similarity up to 0.84, temporal similarity never above 0.32. More frames barely help: at most +0.04 temporal going from 0.5 to 16 FPS for Gemini **[M]** — [Table 2](https://arxiv.org/abs/2606.28593)
- **AnimWeb-Bench**: best model has static CLIP 0.88 but velocity match 0.30. Fast continuous motion (flip, shake, text scramble, counters) is hardest; discrete state changes are easiest **[M]** — [Tables 3, 4](https://arxiv.org/abs/2611.09769)
- **CineRecon**: best score on action events is only 42.7-48.6 out of 100 depending on setting **[M]** — [Section 4.2](https://arxiv.org/abs/2610.16577)
- **OmniLottie**: video-to-Lottie success 90.7% on the authors' own set. Main failures are blank renders from missing fills, wrong in/out points and wrong units **[M]** — [Appendix A.2](https://arxiv.org/abs/2603.02138)
- **rea-video** own evaluation: cut detection 95% recall and 94% precision on 9 hand-labelled clips; sticker recall "about half"; without a vision model, sound-effect detection is near chance (precision about 0.2). On first-seen shopping clips, production-method labelling was 46.4% with tools alone and 97.5% after an agent looked. The labels are by the author and most sets are tuned on **[V]** — [eval/RESULTS.md](https://github.com/JuneYaooo/rea-video/blob/main/eval/RESULTS.md)
- **HyperFrames** publishes no accuracy number for Reverse or Remake. The page says "checked frame by frame" **[V]** — [recreate-video](https://hyperframes.studio/tools/recreate-video)

### Inferences
- The gap between about 70 (pixels only) and about 95 (assets given) suggests that separating assets and identifying objects is a large share of the difficulty. The test sets and scoring differ, and ReelCodeBench is one-shot while FrontierCutBench lets agents check their render, so this is a hint, not a proof.
- Missed elements matter more than imprecise ones for edited footage. An inventory step ("list everything on screen, per shot") before any rebuild targets the largest loss.

### Gaps
- None of these test sets is made of short vertical social videos with talking heads, captions and music. The closest is ReelCodeBench's 124 YouTube and X motion-graphics clips.

## 3. Which systems transfer an editing style from a reference to new footage? What do they capture and miss?

### Takeaway
At least ten commercial tools claim it. They capture cut rhythm, captions, transitions and zooms. They miss, or leave to taste, why a cut happens, shot choice, story and unusual effects. None found publishes a measured match.

### Cited Findings

**Research**
- *Automatic Non-Linear Video Editing Transfer* (Google, May 2021) is still the most direct paper. Per shot it takes framing, content type, playback speed, lighting and camera motion, then finds matching footage. Tested on 60 videos, 3,872 shots. Only 15 in-house raters on 7 clips; median 4 of 5 for editing-style match, 3 for visual quality. Raters looked closely at subjects, resolution and quality, not only the edit **[M]** — [arXiv 2105.06988, Section 4.2](https://arxiv.org/abs/2105.06988)
- *ESA* (Nov 2025) learns shot-size and camera-motion transition matrices from a reference and orders new shots to match. Overall style similarity 2.6 and 3.1 on the expert panel, against 2.4 and 2.6 for CapCut Smart Templates. Only two reference videos **[M]** — [arXiv 2511.02505, Tables 3-4](https://arxiv.org/abs/2511.02505)
- *SEGUE* (27 Nov 2026) transfers one transition effect from a reference clip to new endpoints. On unseen effects with no text description it scores 97.0 against 49.8-56.6 for adapted baselines (real videos score 100). Its reason for reading the video directly: text "cannot convey the exact motion and timing of an effect" **[M]** — [arXiv 2611.37712, Table 3](https://arxiv.org/abs/2611.37712)

**HyperFrames Studio "Reference"** **[V]** — [docs](https://github.com/heygen-com/hyperframes/blob/main/docs/studio-app/reference-video.mdx), [product page](https://hyperframes.studio/tools/recreate-video)
- Input: public TikTok, Instagram or X link up to 30 minutes, or a file. No YouTube links. Pro plan, $25 a month.
- Sorts the video into two routes: a person on camera goes to "Copy editing style"; graphics only goes to a "Video brief".
- Lists the parts to swap with timestamps, asks the user to fill each, then builds.
- "Show original" overlays the reference while building, then plays both side by side on one clock.
- Copies "cuts, captions and effects". States it does not copy footage.
- No portable skill export was seen in these pages.

**CapCut**
- "Remake" follows an existing CapCut template: timing, effects, filters, text animation, transitions, soundtrack. The source is a CapCut template or a public video with a Remake button. The help page does not say arbitrary outside videos work. Each template fixes the number of clips (page dated 27 Jan 2026) **[V]** — [CapCut help](https://www.capcut.com/help/what-is-a-remake)

**mimic-mcp** **[C]** — [README](https://github.com/pouyashahrdami/mimic-mcp)
- Copies cut times and transition types verbatim, plus zoom with fitted easing, caption band, size and case, and beats.
- `analyze_creator` looks across several reels by one creator: what recurs is treated as style, what varies as range. It returns a consistency score that warns when the reels do not share one style.
- Limits: OCR captions work on macOS only. Pans it cannot express are left as notes.

**OpenMotion talking-head recreation**: maps each reference beat to the creator's line that "does the same job": "match function, not timestamp". Keeps average shot length within ±20%. Marked "recipe / draft. No executable template or rendered comparison yet" **[C]** — [SKILL.md](https://github.com/nexu-io/openmotion/blob/main/library/skills/openmotion-talking-head-recreation/SKILL.md)

**Other commercial tools.** A competitor-written comparison by OpusClip (17 Dec 2026) summarises each vendor's own page **[V]** — [opus.pro](https://www.opus.pro/blog/best-ai-tools-that-copy-a-videos-editing-style)

| Tool | Claims to copy | Stated limits |
|---|---|---|
| OpusClip | Captions, motion graphics, transitions | One person talking to camera only |
| invideo | Shot order, pacing, transitions, type, sound | "Creative direction", not identical |
| Selects | Structure, pacing, captions | Effects, transitions and caption styling do not reach the exported project file |
| Vyra | Cut rhythm, captions, music, colour | User must name what to copy |
| Clypmint | Cuts, captions, fonts, zooms, sound | Limited style copies per month |
| Sparki | Cuts, transitions, camera moves, captions | None listed |
| VIDIO | Length, pacing, cuts on beat, transitions | No compositing or freeze frames |

- OpusClip's own getting-started docs do not mention reference videos, so that claim is not confirmed in its documentation **[U]** — [docs](https://producer.opus.pro/docs/getting-started)
- invideo says a reference with many locations and camera moves cannot be reproduced from one static recording. It describes no way of measuring the match (21 Oct 2026) — [invideo FAQ](https://invideo.io/faq/can-an-ai-editing-agent-match-the-pacing-and-style-of-a-reference-video/)
- ChatCut (4 Nov 2026) also claims reference copying and tells users to compare frames by hand — [ChatCut blog](https://chatcut.io/blog/how-to-recreate-a-viral-video-style)

### Inferences
- The field copies what is easy to measure. The reason behind a choice (why this word gets a punch-in) is the open space. OpenMotion's "same job" mapping is the nearest attempt, and it is only a draft.
- Learning from several references by one creator is a better definition of style than one clip. Only mimic-mcp was found doing it.

### Gaps
- No independent test of any commercial style-copy tool was found.
- Topview, CopyViral and NemoVideo appeared in search but their pages were not opened.

## 4. Does the render-and-compare loop beat one-shot? How many rounds?

### Takeaway
Yes. The cleanest reconstruction ablation gives +10.2 points out of 100, a webpage one +4 to +7% on motion only, and an editing one +14.6 points. Where rounds were counted, most of the gain arrives in round one. It helps motion more than static look. A loop finds defects, not taste.

### Cited Findings

| Study | One-shot or no loop | With loop | Source |
|---|---|---|---|
| CineRecon, Opus 5.5, same effort, revision after render removed | 66.4 | 76.6 (+10.2; dynamic part +11.6) | [Section 4.4](https://arxiv.org/abs/2610.16577) |
| AnimWeb-Bench, Codex | Video input with close frame inspection | Adding render feedback: animation metrics +4.0 to +7.0% (relative); static metrics -0.3 to +2.5% | [Section 4.3](https://arxiv.org/abs/2611.09769) |
| AnimWeb-Bench, Codex | Contact sheets | Looking at frames at full size: +7.3 to +22.0% static, +11.6 to +15.6% animation | [Section 4.3](https://arxiv.org/abs/2611.09769) |
| Animation2Code, Qwen3-VL-8B, 3 rounds | 0.70 look, 0.24 timing | 0.73 look, 0.28 timing | [Table 2, Appendix E](https://arxiv.org/abs/2606.28593) |
| VibeVideoAgent, 36-task ablation, Opus 5.5 (creation, not rebuild) | 3.84 of 5 | 4.40 of 5; 4.30 without its compare tool | [Table 3](https://arxiv.org/abs/2611.34237) |
| VibeVideoAgent, all 239 tasks | 4.03 | 4.43 Opus 5.5; +0.24 GPT-6 Astra; +0.13 Sonnet 5.5 | [Table 1](https://arxiv.org/abs/2611.34237). Its perception model is also one of the two judges; the independent judge alone gives Opus 5.5 +0.33 |
| VIVID, editing real footage | 44.0 without output review | 58.6 (+14.6) | [Table 2](https://arxiv.org/abs/2611.20688) |

All **[M]**.

**How many rounds**
- Animation2Code: round one gave +4.4% look and +9.0% timing. Round three added +0.9% and +3.0%. Each example keeps its best score so far, so regressions are hidden. A small 8B model did all roles **[M]** — [Section 4.2, Figure 7](https://arxiv.org/abs/2606.28593)
- Two critics (one looks at the render, one reads the code) beat a single critic. Comparing text captions of the two videos, instead of the videos, also scored below the two-critic version **[M]** — [Appendix E](https://arxiv.org/abs/2606.28593)
- EcoVid: reading layout positions from the browser, instead of asking a vision model about stills, cut layout defects from 31.2% to 5.8% in one round, then flat. Vision stills found 34.2% of defects; geometry checks at 8 Hz found 94.1%. Creation task, not rebuild **[M]** — [Table 4, Figure 5b](https://arxiv.org/abs/2611.40472)
- CodingDINO: a model trained in the loop keeps 85.4% of its final quality in a single pass. Revision still matters for motion: velocity match 0.241 to 0.371 **[M]** — [Section 4.2](https://arxiv.org/abs/2611.40817)
- HyperFrames' reverse skill says: render, diff, fix what it names, "Render and diff once more, then stop" **[C]** — [SKILL.md](https://github.com/heygen-com/hyperframes/blob/main/skills/reverse-any-video/SKILL.md)
- HyperFrames' guide, from its own builds: a detailed transcription prompt gets about 75% in one shot, iteration reaches about 90%, and the last 10% "oscillates". Absolute corrections ("dot radius = 25% of row spacing") converge; relative ones ("2x finer") swing back and forth. Feeding the converged numbers back into the prompt gives 80-90% on a fresh one-shot. The authors call these observations, not a guarantee **[V]** — [recreating-references](https://github.com/heygen-com/hyperframes/blob/main/docs/prompting/recreating-references.mdx)
- 4DCodeBench says when gains saturate across render-and-compare rounds has not been measured — [Section 6](https://arxiv.org/abs/2610.03715). FrontierVideo also does not isolate feedback — [Section 5](https://arxiv.org/abs/2611.39988)

**What limits the loop**
- Finding a defect is not fixing it. VibeVideoAgent rechecks were resolved 58.3% of the time (Opus 5.5), 65.6% (GPT-6 Astra), 42.5% (Sonnet 5.5). Small local patches worked; whole-file rewrites lost detail and lowered rubric scores by 1.75 points for Sonnet 5.5 **[M]** — [Table 2, Section 4.2](https://arxiv.org/abs/2611.34237)
- Agents check their render in 86-100% of runs, but only 5.5% of the problems they report concern pacing, story or shot choice, against 66% of human editors' notes. Agents cut 0.72 times as often as the professional edit **[M]** — [Timeline-Bench, Section 6](https://arxiv.org/abs/2609.35143)
- More attempts also help without any feedback: pass@1 of 5-68% rises to 38-95% at 32 tries. A loop should be compared with plain resampling at equal cost. None of the loop studies above does this **[M]** — [MotionGraphicsBench](https://arxiv.org/abs/2611.10592)

### Inferences
- Plan for two or three rounds, spend them on motion and timing, and gate each with numbers. More rounds are unproven.
- Better looking may be worth as much as the loop. Full-size frames around each change gave larger gains than render feedback in AnimWeb-Bench.
- The distilled-constants finding is the closest thing found to the "rebuild, then package as a skill" idea. It is a vendor observation on a few builds and needs our own test.

### Gaps
- No round-by-round curve for a frontier model on real social videos.
- No ablation of the loop for style transfer (new content), only for exact rebuild or creation.

## 5. How is similarity measured? What agrees with people, and what misleads?

### Takeaway
For an exact rebuild, combine an aligned perceptual score, a motion score and a checklist answered by a vision model. For style with new content, frame and raw motion scores mislead. Compare measured edit features instead, and expect to validate them ourselves.

### Cited Findings

| Measure | Agreement with people | Source |
|---|---|---|
| Rubric plus overall rating by two vision-model judges | Pearson 0.86 (rubric), 0.84 (overall), 500 items, 3 annotators | [ReelCodeBench, Table 6](https://arxiv.org/abs/2611.36565) |
| DreamSim after time alignment (DTW), plus CoTracker3 track match, combined by regression | 83.9% overall, 82.2% look, 81.2% timing | [Animation2Code, Section 3.1](https://arxiv.org/abs/2606.28593) |
| Matched UI parts: position, size, velocity, look | Spearman 0.67-0.74, 400 pairs | [AnimWeb-Bench](https://arxiv.org/abs/2611.09769) |
| Judge with a per-video checklist against none | 86.7% against 64.0% (average of 3 judges, code plus video) | [WebVR, Table 3](https://arxiv.org/abs/2603.13391) |
| Checks written as code per task | 93.3%, against 80.6-88.9% for vision-model judges | [MotionGraphicsBench](https://arxiv.org/abs/2611.10592) |
| HeyGen judge trained on human preferences | 82%, against 75% for general vision models (vendor, 18 Sep 2026) | [HeyGen](https://www.heygen.com/research/introducing-code2video-benchmark) |
| Three-judge panel, ranking systems | Spearman 0.98 | [VibeVideoBench, Table 3](https://arxiv.org/abs/2610.35864) |
| Same panel, choosing between two videos | 73.3% | [VibeVideoBench, Table 3](https://arxiv.org/abs/2610.35864) |

**Misleading measures**
- **SSIM, DINO, CLIP on matched frames** squeeze all models into a narrow band and misorder some. Sonnet 5.5 has CLIP 85.0 but a reconstruction score of 32.7. They "mainly reflect palette and layout" **[M]** — [ReelCodeBench, Table 1, Section 4.3](https://arxiv.org/abs/2611.36565)
- **FVD** rises only slightly under large temporal corruption and favours per-frame quality (CVPR 2024) **[M]** — [arXiv 2404.12391](https://arxiv.org/abs/2404.12391)
- **Learned video judges** miss time order: the best reward model gets 60.8% on reordered frames, humans 100% **[M]** — [IsoVRBench](https://arxiv.org/abs/2610.17234)
- **Vision-model judges on close pairs**: agreement is near chance within 50 Elo points **[M]** — [4DCodeBench, Section 4.1](https://arxiv.org/abs/2610.03715)
- **One total score hides failures.** Doubling the tangent of the camera's half field of view cut the total only from 100 to 95.46, while the framing part fell to 21.94. In an earlier protocol, a version with all objects frozen scored 99.37 **[M]** — [FrontierVideo, Section 4.5, Appendix D.3](https://arxiv.org/abs/2611.39988)

**When content differs but style should match.** The best evidence found is SEGUE, which compares the same transition effect over different scenes **[M]** — [Tables 5-6](https://arxiv.org/abs/2611.37712)

| Measure | Agrees with raters | Finds the same effect in another video |
|---|---|---|
| Transition fidelity (change over time + motion + look, normalised by real examples of that effect) | 86.7% | 73% |
| Whole-clip embedding (VideoPrism) | 81.9% | 64% |
| Action-class distance (Video Swin) | 59.3% | 32% |
| Raw point-track match (CoTracker3) | 70.4% | **8%** |

- ESA compares shot-size and camera-motion transition matrices (mean squared error) with the reference. It is content-independent, but tested on two references only — [Table 4](https://arxiv.org/abs/2511.02505)

**What the tools compute** **[C]**
- HyperFrames `diff`: per-frame SSIM for the whole frame and each cell of a 4x4 grid; pass at mean 0.92, 5th percentile 0.85, worst cell 0.75; cuts within one frame; duration, sound offset, missing content. The code comments call the thresholds uncalibrated and provisional. For re-shot people it switches to framing, carried text and lip sync. Its own notes say film grain lowers SSIM whatever you do — [diff.ts](https://github.com/heygen-com/hyperframes/blob/main/packages/cli/src/measure/diff.ts), [match.md](https://github.com/heygen-com/hyperframes/blob/main/skills/reverse-any-video/references/match.md)
- HyperFrames `compare` is a contact sheet, "not a quality gate" — [compare-and-batch.md](https://github.com/heygen-com/hyperframes/blob/main/skills/hyperframes-cli/references/compare-and-batch.md)
- mimic-mcp `review_render`: re-measures both videos with one analyser, stretches the reference to the render's length, then subtracts fixed penalties for missed cuts (0.35 s tolerance), wrong transition type, missing zoom, caption timing, band and size. Caption words are ignored on purpose. Weights are hand-set; no check against people was found — [spec-diff.ts](https://github.com/pouyashahrdami/mimic-mcp/blob/main/src/spec-diff.ts)

### Inferences
- mimic-mcp has the right shape for style transfer: compare measured edit features, not pixels. Its weights are guesses. A version calibrated on human "same style?" votes was not found anywhere, and would be hard to copy.
- SEGUE's idea carries over: score against several real examples of the same style, so normal variation is not punished.
- Report parts separately (cuts, captions, motion, sound, colour), never one number. Test the checker with deliberate faults: frozen, blank, wrong order.
- Use vision-model judges to rank versions across many videos, not to decide one close pair.

### Gaps
- No metric for "same editing style, different content" validated against people at the level of a whole edit. Searched directly; only ESA and the 2021 Google study come near, both with tiny samples.
- No published measure of caption-style or sound-effect-timing similarity checked against people.
- VMAF and LPIPS were not found in use as headline rebuild metrics; not investigated further.

## 6. Which formats can hold an edit well enough to replay it?

### Takeaway
Code formats (HTML timeline, Remotion) replay motion graphics exactly. Interchange formats (OTIO, EDL, FCPXML) carry cuts but lose effects. No single format holds both the edit and its reasons, so use a rich private spec plus a code project, with OTIO only as export.

### Cited Findings

| Format | Good for | Cannot express, or loses |
|---|---|---|
| **OpenTimelineIO** | Clips, tracks, gaps, transitions, markers, metadata | Media is external. It "does not say anything about the impact of the effect"; how an effect looks is up to each app — [timeline structure](https://opentimelineio.readthedocs.io/en/latest/tutorials/otio-timeline-structure.html) |
| **EDL, FCP7 XML, FCP X, AAF through OTIO** | Cuts, audio clips, markers | Audio/video effects: marked unsupported in OTIO itself and in the EDL, FCP7, FCP X and AAF adapters. Transitions: lost by FCP7 and FCP X. Variable speed ramps: supported by none, OTIO included — [feature matrix](https://opentimelineio.readthedocs.io/en/latest/tutorials/feature-matrix.html) |
| **HyperFrames HTML** | Timed clips, nested scenes, media trims, playback rate, any CSS/GSAP motion; seekable, so frames repeat exactly | Wall-clock time, live physics and network content must come in as flat video. After Effects, Blender and Manim work also comes in flat — [schema](https://github.com/heygen-com/hyperframes/blob/main/docs/reference/html-schema.mdx), [import levels](https://github.com/heygen-com/hyperframes/blob/main/skills/remotion-to-hyperframes/SKILL.md) |
| **Remotion** | A React function of the frame number: anything a browser draws | Meaning lives in arbitrary code. Stateful or effect-driven components cannot be translated to HyperFrames — [basics](https://www.remotion.dev/docs/the-fundamentals), [limits](https://github.com/heygen-com/hyperframes/blob/main/skills/remotion-to-hyperframes/references/limitations.md) |
| **Lottie** | Layered vector shapes, keyframes, easing | The standard is "still a work in progress". Its layer page lists shape, image, null, solid and precomposition only, so no standard text or audio layer (release 1.0.1, June 2025) — [spec](https://lottie.github.io/lottie-spec/latest/specs/layers/) |
| **CapCut / JianYing draft JSON** | CapCut's own effects, stickers, text | Undocumented by the vendor. JianYing 6+ encrypts it; mobile and web store projects differently (third-party notes, 11 May 2026) — [compatibility notes](https://cdn.jsdelivr.net/npm/capcut-cli-david@2.5.0/COMPATIBILITY.md) |
| **mimic-mcp recipe JSON** | Segments, caption style and animation, zoom, transitions, music ducking | A short fixed list of options; some pans cannot be expressed — [README](https://github.com/pouyashahrdami/mimic-mcp) |
| **VIDEO.md, Motion.md** | Readable breakdown for an agent: shots, timing, how it was made | Description, not a renderable project — [rea-video](https://github.com/JuneYaooo/rea-video), [OpenMotion](https://github.com/nexu-io/openmotion) |

- Models default to low-level drawing: Canvas 2D in 56-87% of rebuilds, plain HTML/CSS in 0-4%. That renders fine but is harder to edit element by element **[M]** — [ReelCodeBench, Table 5](https://arxiv.org/abs/2611.36565)
- FrontierVideo solves "same look, different code" by giving each object a public ID and reading its position, opacity and timing from the running project — [Section 3.2](https://arxiv.org/abs/2611.39988)
- HyperFrames warns that comparing across renderers can measure the encoders instead: about 0.05 SSIM unless image format and colour space are matched — [remotion-to-hyperframes](https://github.com/heygen-com/hyperframes/blob/main/skills/remotion-to-hyperframes/SKILL.md)

### Inferences
- Require named elements with IDs in every rebuild. It makes the project editable, lets a checker read values directly, and avoids the Canvas habit.
- Store three things: the measured spec (numbers), the runnable project (proof), and the rule with its reason (what transfers to new footage). Existing formats cover the first two.

### Gaps
- FCPXML and After Effects formats were judged only through OTIO's adapter table and Remotion's docs. Apple's and Adobe's own specifications were not read.
- The OTIO matrix describes adapters, not what FCPXML itself could hold.
- Loss when moving captions and effects from any of these tools into Premiere, Resolve or CapCut was not measured by any source found.

---

# Part 7: Newer model designs and training methods

Research date: 2026-12-30. Every source cited was opened and read (paper HTML, model card, repo file or lab post), except where a line says "secondary". Numbers are the authors' own measurements unless a line says otherwise. Most papers here are preprints from the last eight months with no independent replication. Benchmarks marked "own benchmark" were made by the same team that made the winning model.

## Overall: which approaches will most change what agents see in 1–2 years, and what is usable now?

### Takeaway
The biggest gap is not frame rate, it is training. Several independent 2026 papers show that speed, direction and event timing are already inside the video encoder but the language model never reads them out, and that synthetic, code-rendered training clips fix this cheaply. The three bets with real evidence are: (1) a second, high-frame-rate motion stream beside the normal image stream, (2) synthetic "ground truth by construction" training, (3) codec-native input, which is mainly an efficiency win. For editing specifically, small dedicated detectors already beat frontier models at finding cuts by a very wide margin.

### Cited Findings

**Maturity table** ("now" = weights downloadable and licence allows commercial use, as far as checked)

| Approach | Best example, date | Measured result | Code / weights / licence | Hardware | Maturity |
|---|---|---|---|---|---|
| Codec-native video LLM | LLaVA-OneVision-2.5 (4B, 9B), 23 Dec 2026 | JumpScore 86.1 mAP vs Qwen3.5-9B 27.1; streams up to 30 fps | Both open; weights Apache-2.0, repo MIT | 18.8 GB weights (9B); streaming tests on one A800-80GB | Usable now, one week old |
| Codec-native, lighter | Mage-VL-4B (Microsoft), Jul 2026 | JumpScore 45.6 vs Qwen3-VL-4B 3.8; >75% fewer visual tokens | Open; Mage-VL Apache-2.0, Mage-ViT MIT | 4B | Usable now |
| Predictive encoder + language model | V-JEPA-LM (1B–8B), Nov 2026 | Unseen speed ratios ~97–100% (4B) vs 36–37% for Qwen3-VL | Open; Apache-2.0; training code "will follow" | First token 70–182 ms on one H100; trained in 229–650 H100-hours | Usable now as a motion specialist; cannot read text |
| Dual stream (4 fps look + 25 fps motion) | Tsinghua/Cambridge, 14 Dec 2026 | FineGym 82.6 vs 46.9 single stream | No code or weights link found in the paper | Trained on 8 GPUs, encoders frozen | Research, but rebuildable from open parts |
| Edit-aware shot detector | OmniShotCut v1.5, Apr–Dec 2026 | Transition IoU 0.644 vs TransNetV2 0.193 | Open; weights MIT, code licence changed 20 Dec 2026 (see below) | 34.5–52.8M parameters | Usable now |
| Video parsing model for editing | Vidi3 (ByteDance), 14 Dec 2026 | Shot-boundary F1 85.1 vs Gemini 4 Argon 20.8, GPT-6 Astra 4.9 | Demo only; older Vidi weights CC BY-NC 4.0 | Not stated | Demo |
| Temporal-grounding RL | TimeLens2 (2B/4B/8B), Jul 2026 | +13 to +18 mIoU over its Qwen3-VL bases | Open; model tagged Apache-2.0, repo licence non-standard | 2B–8B | Usable now, tuned for seconds not frames |
| Video generator turned into a perceiver | GenCeption (Google DeepMind), Jul 2026 | Beats SAM 3 + Gemini 3.5 Flash on text-prompted video segmentation (MeViS 70.0 vs 57.5) | No code or weights link found | 14B: 42.8 GB VRAM, 8 fps on a TPU | Research |
| Full-duplex audio-video | Inkling Interaction, 17 Dec 2026 | Best on 3 of 4 live-video tests in its own table | Playground (US, 18+), API waitlist; no weights mentioned | Hosted, ~410B total / 11.6B active | Demo; playground video is 1 fps |

- LLaVA-OneVision-2.5 dates, scores and streaming hardware — [arXiv 2612.38897, Table 1, Table 2, Fig. 8](https://arxiv.org/abs/2612.38897). Weight size and licence — [model card](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct).
- Mage-VL — [arXiv 2607.24904, Table 4](https://arxiv.org/abs/2607.24904); licences — [microsoft/Mage README](https://github.com/microsoft/Mage).
- V-JEPA-LM — [arXiv 2611.17831, Tables 7, 12, 21 and §5.2](https://arxiv.org/abs/2611.17831); licence — [repo](https://github.com/kkt94/Llama-V-JEPA-LM).
- Dual stream — [arXiv 2612.21727, Table 1](https://arxiv.org/abs/2612.21727).
- OmniShotCut — [arXiv 2604.24762, Table 1](https://arxiv.org/abs/2604.24762); model sizes — [README](https://github.com/UVA-Computer-Vision-Lab/OmniShotCut).
- Vidi3 — [arXiv 2612.21337, Table 2](https://arxiv.org/abs/2612.21337); release state — [bytedance/vidi README](https://github.com/bytedance/vidi).
- TimeLens2 — [arXiv 2607.17423, abstract](https://arxiv.org/abs/2607.17423).
- GenCeption — [arXiv 2607.09024, Table 1 and implementation section](https://arxiv.org/abs/2607.09024).
- Inkling Interaction — [Thinking Machines, 17 Dec 2026](https://thinkingmachines.ai/news/inkling-interaction/).

**Evidence that raising frame rate alone does not solve motion graphics**
- Animation2Code (1,069 web animations; model must rebuild the animation as code): best temporal similarity is 0.32, while appearance reaches 0.84. Sweeping Gemini 3 Flash from 0.5 to 16 fps lifted temporal similarity only from 0.278 to 0.321, and 24 fps was worse (0.309). Qwen3-VL-8B showed no trend at all (0.230–0.246). GPT-5.4 and Claude Sonnet 4.6 barely moved between 2 and 8–16 fps — [arXiv 2606.28593, Tables 2 and 8, Jun 2026](https://arxiv.org/abs/2606.28593).
- In the same paper, plain fine-tuning on code made timing slightly worse (0.23 to 0.21–0.22), but render-compare-fix loops raised it (0.23 to 0.28) — [same, Table 2](https://arxiv.org/abs/2606.28593).
- ReelCodeBench (420 motion-graphics videos, 16 models): motion is the weakest dimension for all 16 models and timing the second weakest for 14. Best motion score 65.5 (GPT-6.1 Sol); Claude Opus 5.5 49.5; Gemini 4 Argon 41.3. Caveat: models received only 1 fps frames, so this does not isolate perception — [arXiv 2611.36565, Table 1 and appendix, Nov 2026](https://arxiv.org/abs/2611.36565).

### Inferences
- For the first Reel use case, the strongest near-term design is a measuring layer (dedicated cut, text, motion and audio detectors) feeding a reasoning model, with learned motion models added as a second opinion. Nothing found shows a single general model reading cuts, easing and beats at frame accuracy today.
- The most promising custom build is training on rendered motion graphics with known parameters (easing type, duration, delay, stagger, speed). Three separate papers show this kind of data transfers, and a product that renders video from code can generate it at will. None of them tested easing curves, so this is untested.
- Likely order of impact over 1–2 years: synthetic motion supervision, then dual-stream encoders, then codec-native input at scale, then generator-based perceivers. Full-duplex matters for live assistants, not for studying a saved Reel.

### Gaps
- No model or benchmark found that measures easing-curve recovery (curve type or bezier error) directly.
- No independent replication found for any of the late-2026 models in the table.

## High frame rate understanding: which models handle 10–60+ fps, how do they afford it, and what improves?

### Takeaway
Open models at 16–30 fps exist, but they pay for it by squeezing each frame to very few tokens or by using a separate motion encoder. The separate motion encoder wins clearly: squeezing more frames through an image encoder gains little. No model found was evaluated at 60 fps.

### Cited Findings
- **Dual stream, 14 Dec 2026.** Qwen3-VL-8B at 4 fps for appearance, plus frozen V-JEPA 2 (motion) and a lip encoder at 25 fps. Scores (FineGym / Diving / lip-reading word error, lower is better): normal single stream 46.9 / 82.0 / 110.9; F-16 style dense frames 52.8 / 87.1 / 111.0; SlowFast 52.8 / 88.1 / 113.2; dual stream 82.6 / 91.5 / 38.5. It used 6,272 + 2,048 tokens, fewer than F-16's 9,408 — [arXiv 2612.21727, Table 1](https://arxiv.org/abs/2612.21727).
- Why more frames did not help: on near-static backgrounds, the image encoder's output barely changes over the clip (cosine distance under 0.1), while the video encoders track the motion — [same, Fig. 2](https://arxiv.org/abs/2612.21727).
- Mixing the two streams into one set of tokens destroyed performance (FineGym 33.7). Keeping them separate and interleaved in time worked (82.6) — [same, Table 2](https://arxiv.org/abs/2612.21727).
- With only 4 still images plus the motion stream, it still beat the 64-frame normal model on Diving (90.1 vs 82.0) and FineGym (53.5 vs 46.9) — [same, Table 6](https://arxiv.org/abs/2612.21727).
- **LLaVA-OneVision-2.5, 23 Dec 2026.** Accepts streams up to 30 fps with a fixed two canvases per second of tokens. On high-fps tests the 9B beats Qwen3.5-9B by modest margins: TOMATO 42.7 vs 36.5, FPS-Bench 33.2 vs 29.6, FastBench 39.7 vs 36.3, MotionBench 66.4 vs 64.5; it loses slightly on Moment-Video (25.7 vs 26.0) — [arXiv 2612.38897, Table 1](https://arxiv.org/abs/2612.38897).
- "Up to 30 fps" is an input rate. In the latency test, no frames were late up to 15 fps on one A800-80GB — [same, Fig. 8](https://arxiv.org/abs/2612.38897).
- **Omni-Encoder (Alibaba Tongyi), May 2026.** One encoder for picture, sound and motion at 25 fps with the same token budget to the language model. Diving48 90.8 vs 25.7 for the fine-tuned Qwen2.5-Omni-3B. Gemini 2.5 Pro scored 4.94 and Qwen3.5-Omni 6.86 (not fine-tuned on it). No code link found — [arXiv 2605.01506, Table 1](https://arxiv.org/abs/2605.01506).
- **F-16, 2025.** The earlier baseline: 16 fps, up to 110 s, tokens merged within each second — [arXiv 2503.13956](https://arxiv.org/abs/2503.13956).
- **Frame-rate sweep, FastBench, Oct 2026.** Qwen3-VL-8B: 35.8% at 2 fps, 40.6 at 8, 43.5 at 16, 44.3 at 24, 41.6 at 30 under a fixed memory budget. Showing 30 fps only in the moments that matter beat 30 fps everywhere (Gemini 3.5 Flash 57.5 vs 55.3) — [arXiv 2610.12427, Tables 2 and 3](https://arxiv.org/abs/2610.12427).
- **FPS-Bench, CVPR 2026.** On questions needing 4 fps or more (average about 6.8), state-of-the-art models score around 30% against 25% chance; people score 72.2%. The page lists code and data as "coming soon" — [project page](https://kartiksharma907.github.io/FPSBench).
- **Agentic re-watching works now.** VideoACE (Nov 2026, 1,000 questions, 24 fps source): letting a model re-watch chosen moments at up to 24 fps raised Gemini 4 Argon from 80.8 to 88.1, Gemini 3.8 Flash from 75.4 to 86.4 and Gemini 3.6 Flash from 65.6 to 79.8, at about 5 times the cost. Gemini 4 Argon also wrote the questions, so its scores may be flattered — [arXiv 2611.24184, Tables 2, 3, A2](https://arxiv.org/abs/2611.24184).
- **GPT-6.3 Astra, 11 Dec 2026 (secondary).** Encodes consecutive frames together to save tokens and can revisit a few seconds at a higher frame rate — [The Batch](https://www.deeplearning.ai/the-batch/astra-costs-less-codes-better/). A third-party guide quoting OpenAI's docs shows a `video_read` tool with a 2 fps example, about 404 tokens per 768×432 frame before compression, and no stated upper fps — [Apidog](https://apidog.com/blog/gpt-6-3-astra-video-understanding/).

### Inferences
- "Coarse pass, then re-watch the moment at high fps" is the best current use of closed models, supported by both VideoACE and FastBench. The open problem both papers name is knowing where to look; for edited video, cheap cut and motion detectors can supply those timestamps.
- The dual-stream recipe is a realistic custom build: every part (Qwen3-VL-8B, V-JEPA 2, LoRA) is open and the encoders stay frozen. It would need its own training data for graphics and captions, since the paper only trained on sports, general video and speech.

### Gaps
- OpenAI's own video guide returned 404 when fetched, so Astra's maximum frame rate, timestamp accuracy and limits on brief events are unconfirmed.
- No paper found tests above 30 fps input with a language model.

## Codec-native or motion-native input: what works, and what are the savings and accuracy?

### Takeaway
This became a crowded, real research line in 2026, with at least ten papers and two open model families. Savings are solid (roughly 60–93% fewer visual tokens). Accuracy gains are large only when the token budget is tight; with a generous budget the same model does almost as well on plain frames. It can weaken fine motion tracking, which matters for easing.

### Cited Findings
- **Codec vs training, the key comparison.** On the LLaVA-OneVision-2.5-9B model card, JumpScore is 86.1 with codec input and 84.3 with plain frames, against 27.1 for Qwen3.5-9B. Codec beats frames by 1–4 points on most tests (MotionBench 66.2 vs 63.3, TOMATO 42.7 vs 39.3) and loses on LVBench (63.5 vs 64.9) and VideoEval-Pro (66.6 vs 68.3) — [model card](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct). Some card values differ slightly from the paper's Table 1.
- **At tight budgets codec wins big.** LLaVA-OneVision-2 (May 2026, revised Dec 2026), same model and same budget, JumpScore frames vs codec: 37.6 vs 58.3 at 32 frames, 39.9 vs 71.3 at 64, 45.4 vs 74.9 at 128 — [arXiv 2605.25979, Table 4](https://arxiv.org/abs/2605.25979).
- What JumpScore is: 189 jump-rope videos; list every jump's start time, scored at 0.1, 0.2 and 0.3 s tolerance. It is the closest thing found to a beat- or cut-timing test, and it is the authors' own benchmark — [same, §6](https://arxiv.org/abs/2605.25979).
- **Known weakness.** The authors report frame sampling is still stronger for "motion properties" and "motion trajectory estimation", because codec selection keeps patches, not continuous paths — [same, §8, Fig. 10](https://arxiv.org/abs/2605.25979).
- The abstract says codec improves JumpScore by 9.7 points; the body and Table 4 say 17.3 on JumpScore and 9.7 on temporal grounding. The table supports the body — [same](https://arxiv.org/abs/2605.25979).
- **LLaVA-OneVision-2.5** matched or beat Qwen3.5-9B's best score on ten benchmarks with 2.3–24.1 times fewer visual tokens. It trails Qwen3.5 on text reading (OCRBench 83.1 vs 88.3), which the authors suggest may come from merging 48×48-pixel areas into one token — [arXiv 2612.38897, §4.4, §5.1](https://arxiv.org/abs/2612.38897).
- **Mage-VL-4B** (Jul 2026): over 75% fewer visual tokens, up to 3.5 times faster, encoder trained from scratch. TempCompass fell well below Qwen3-VL-4B (62.3 vs 72.7) — [arXiv 2607.24904, Table 5](https://arxiv.org/abs/2607.24904).
- **AdaCodec** (Jun 2026): 8,550 vs 55,893 tokens per video, first token in 1.62 s vs 9.26 s, average score 75.7 vs 74.0. At equal tokens per frame, motion-and-residual tokens beat small RGB thumbnails (temporal 58.2 vs 54.4), so motion data carries something thumbnails do not. No code link found — [arXiv 2606.02569, Tables 4 and 5](https://arxiv.org/abs/2606.02569).
- **CoPE-VideoLM** (Feb 2026): up to 93% fewer tokens and 86% faster first token — [arXiv 2602.13191](https://arxiv.org/abs/2602.13191). Code and checkpoints were not released as of Sep 2026, according to [RESUME, arXiv 2609.39563](https://arxiv.org/abs/2609.39563).
- **RESUME** (Sep 2026): carries a running state instead of treating each motion packet alone; TOMATO +5.1 over the RGB baseline and +1.7 over CoPE — [arXiv 2609.39563](https://arxiv.org/abs/2609.39563).
- **HIMMEL** (May 2026): 3.6 times fewer context tokens, Video-MME 63.5 vs 61.2, on one H20 GPU. Heavier H.264 compression cost little overall (63.57 at CRF 18, 63.20 at CRF 28) but more on clips with many scene changes (63.85 to 62.72). Warns that brief on-screen text may be missed. Code Apache-2.0, not checkpoint-exact — [arXiv 2605.08158, Table 16 and Limitations](https://arxiv.org/abs/2605.08158).
- **TileStream** (15 Dec 2026): codec-guided tiles plus audio in one-second windows; 2.5–3.5 times fewer tokens. Repo exists, licence not standard — [arXiv 2612.24502](https://arxiv.org/abs/2612.24502).
- **CoVisco** (Sep 2026): codec-native encoder using as few as 400 tokens for 64 frames; repo MIT — [arXiv 2609.39924](https://arxiv.org/abs/2609.39924).
- **Event-camera style.** EventSTU (Nov 2025) uses real or simulated change events to pick frames and prune tokens: 3.01 times less compute, 3.10 times faster prefill. It targets efficiency, not timing — [arXiv 2511.18920](https://arxiv.org/abs/2511.18920).
- **Install risk.** LLaVA-OneVision-2.5's codec mode needs `codec-video-prep==0.3.0` from test.pypi.org with a second index. That is a test registry with weak guarantees. Frame mode does not need it — [model card, Quickstart](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-9B-Instruct).

### Inferences
- The headline "86 vs 27" is mostly about training, not codec input, because the same model scores 84.3 on plain frames. Anyone quoting it as proof of codec input would be misreading it.
- Cuts create sharp spikes in codec bit cost (LLaVA-OneVision-2's Fig. 4 says peaks usually mark fast motion, viewpoint changes or abrupt transitions). A pipeline can read those spikes with ordinary video tools today, with no model at all, as a cheap hint of where to look.
- Reels are re-encoded by the platform, so motion vectors describe the platform's encoder choices, not the editor's animation. They suit pointing at moments, not measuring easing.

### Gaps
- No paper found tests codec-native input on edited short-form video, animated captions or motion graphics.

## Predictive or world-model encoders (V-JEPA line): do they capture motion better, and can a language model use them?

### Takeaway
Yes to both, with a condition. V-JEPA features hold speed and direction far better than image-style encoders, but a language model ignores them unless trained on examples that force it to look. That training is cheap and open weights exist. The big weakness is text: these encoders cannot read captions.

### Cited Findings
- **V-JEPA-LM, Nov 2026.** On unseen speed ratios, a simple probe read the answer from V-JEPA features at 87%, but the full model with normal caption training answered at chance (33.7%). After adding "counterfactual" clips (public videos sped up, slowed, reversed or mirrored so the answer is known), it answered 92.8% — [arXiv 2611.17831, §3.2, Table 3](https://arxiv.org/abs/2611.17831).
- Those clips were about 6% of the training mix and needed no human labels — [same, §4](https://arxiv.org/abs/2611.17831).
- SigLIP, the image-style encoder most video LLMs use, reached only 55.7 on unseen speed ratios with the same training, against 98.7 for V-JEPA — [same, §5.2](https://arxiv.org/abs/2611.17831).
- When a clip speeds up or slows down halfway through (never seen in training), V-JEPA-LM scored 92.5–99.2; open models 19.4–51.9 — [same, §5.2](https://arxiv.org/abs/2611.17831). This is the closest test to easing found anywhere.
- The 4B model averaged 72.1 across eleven video benchmarks vs 64.8 for the best open 8B, using 4.53M samples and 32 tokens per frame. The authors re-ran all rivals under one 32-frame protocol, which differs from the rivals' own settings — [same, Table 4](https://arxiv.org/abs/2611.17831).
- Stated limits: 32 frames per clip, seconds to a few minutes, and text recognition "lies outside what the encoder was built for" — [same, Appendix I](https://arxiv.org/abs/2611.17831).
- **V-JEPA 2.1, Mar 2026** is the newest release in Meta's repo (last news entry 16 Mar 2026; repo MIT). It improves dense features, yet Meta reports it is worse than V-JEPA 2 on TemporalBench and TOMATO, the short-clip motion tests — [arXiv 2603.14482, VidQA section](https://arxiv.org/abs/2603.14482); [repo](https://github.com/facebookresearch/vjepa2).
- **The same "seen but not said" failure elsewhere.** A May 2026 study found most video LLMs near chance on whether a single dot moves left, right, up or down (25% chance; Gemini 2.5 Flash 53.5, Qwen2.5-VL-72B 57.3), although direction could be read from their internals. Training on simple synthetic clips plus a motion-vector loss raised one model from 25.9 to 85.9 — [arXiv 2605.22823, Table 1](https://arxiv.org/abs/2605.22823).
- **SynRL, Mar 2026.** 7.7K code-generated clips of simple shapes beat 165K real-video samples for motion reasoning; Qwen3-VL-8B gained 4.9 on TOMATO, but only 1–2 points on general tests. Code Apache-2.0 — [arXiv 2603.17693, Tables 1 and 8](https://arxiv.org/abs/2603.17693).

### Inferences
- One-second windows of 32 frames would give V-JEPA-LM about 32 fps on a short clip. That is a plausible way to classify "speeds up, slows down, constant" for a moving element today, but nobody has tested it on motion graphics.
- Because these encoders do not read text, they need a normal vision model beside them. That is exactly the dual-stream design above.

### Gaps
- No V-JEPA 3 or a Meta-released language-aligned V-JEPA was found.

## Video generation models as perceivers, and unified understand-and-generate models: do they understand motion better?

### Takeaway
As trained backbones for depth, segmentation and pose, video generators are now top-class, with strong evidence from Google DeepMind. As zero-shot "just prompt it" perceivers they are still behind specialist tools. No good evidence was found that adding generation makes a language model better at motion questions.

### Cited Findings
- **GenCeption, 10 Jul 2026 (Google DeepMind).** The open Wan 2.1 generator, turned into a one-pass perceiver and trained mostly on synthetic data. Text-prompted segmentation: MeViS 70.0 and Ref-DAVIS 76.4 (specialist 14B), against 57.5 and 64.5 for SAM 3 + Gemini 3.5 Flash — [arXiv 2607.09024, Table 1](https://arxiv.org/abs/2607.09024).
- In a like-for-like depth test, the generator backbone beat V-JEPA and VideoMAE v2 — [same, Table 2](https://arxiv.org/abs/2607.09024).
- Runs 81 frames at 480×832: 1.3B model 5.92 s and 15.3 GB; 14B model 10.03 s and 42.8 GB on a TPU v6e — [same, implementation section](https://arxiv.org/abs/2607.09024). No code or weights link found on the paper or [project page](https://genception.github.io).
- **Veo 3 zero-shot, Sep 2025.** Edge detection 0.77 (best of 10 tries) vs 0.90 for a specialist; segmentation 0.74 mIoU on 50 easy images, below SAM 2 — [arXiv 2509.20328, §4](https://arxiv.org/abs/2509.20328).
- **Reasoning by generating, Jul 2026.** Asked to answer video questions by generating video, Sora 2 scored 51.2% and Veo 3.1 49.9%, against 74.1% for Gemini 3 Flash given the same flattened input. Open Wan 2.2 scored 0.7% — [arXiv 2607.17523, Table 2 and §3.2](https://arxiv.org/abs/2607.17523).
- **Unified models.** Uni-ViGU (Apr 2026) builds understanding on top of a generator and claims "competitive" results; labelled a preview — [arXiv 2604.08121](https://arxiv.org/abs/2604.08121). VTok (ByteDance, Feb 2026) stores one key frame plus one token per later frame and reports +3.4% on its own understanding benchmark — [arXiv 2602.04202](https://arxiv.org/abs/2602.04202).

### Inferences
- For a pipeline, a GenCeption-style tool would be useful for "track the caption block" or "separate subject from background", not for editing meaning. Until weights exist, SAM-type and point-tracking tools are the practical choice.

### Gaps
- No controlled study was found that isolates whether generation training improves motion question-answering.

## Streaming, always-on and joint audio-visual models: how fine is the time alignment?

### Takeaway
Always-on models shipped in 2026 and are improving fast, but they are built for conversation. They typically watch at 1–4 fps, so they see less of a fast Reel than an offline high-fps pass. Joint audio-visual timing at beat level remains unproven.

### Cited Findings
- **Interaction models (Thinking Machines).** May 2026 preview: 200 ms slices of input and output, no separate encoders — [post](https://thinkingmachines.ai/blog/interaction-models/). The Dec 17 product version uses ~410B total / 11.6B active parameters and went back to a vision encoder; audio runs at 10 tokens per second — [post](https://thinkingmachines.ai/news/inkling-interaction/).
- Its own limitations section says the playground runs at 1 fps, so the model "can miss anything that happens in between"; the API supports higher rates that are not specified — [same](https://thinkingmachines.ai/news/inkling-interaction/).
- Live-video scores it reports (its own runs for many rivals): QIVD 80.9 vs 70.1 for GPT-Realtime-2.1 and 68.4 for Gemini 4 Live — [same](https://thinkingmachines.ai/news/inkling-interaction/).
- **LLaVA-OneVision-2.5** keeps watching while it answers: worst delay for a long answer fell from 25.2 s to 187 ms. It is the only open model found that streams codec input at up to 30 fps; rivals sample 1–4 fps — [arXiv 2612.38897, §5.3, Table 2](https://arxiv.org/abs/2612.38897).
- **Independent tests are sobering.** OmniInteract (May 2026): best quality-and-timing score 0.368 — [arXiv 2605.26485](https://arxiv.org/abs/2605.26485). DIVE (Oct 2026): models respond inside the right window at most 53.77% of the time — [arXiv 2610.28405](https://arxiv.org/abs/2610.28405).
- **Audio-visual timing.** FAVE (CVPR 2026) tested twelve multimodal models and found clear limits in timestamp localisation and joint audio-visual tasks; only the abstract page was readable — [CVPR page](https://cvpr.thecvf.com/virtual/2026/poster/39067).
- Omni-Encoder (25 fps picture and sound in one encoder) cut speech word error from 10.2% with audio alone to 7.2% with lips added, evidence that dense joint timing carries real signal — [arXiv 2605.01506, Observation 4](https://arxiv.org/abs/2605.01506).
- AV-Flamingo (NVIDIA, Jul 2026) is described as fully open and grounds reasoning steps to timestamps, for long videos rather than sub-second sync — [arXiv 2607.16107](https://arxiv.org/abs/2607.16107).

### Inferences
- At 200 ms per slice, even a perfect full-duplex model is coarser than a cut landing 2–3 frames off a beat (67–100 ms at 30 fps). Beat-to-cut alignment is better computed from separate audio-onset and cut detectors.

### Gaps
- No model or benchmark found that measures music-beat to cut alignment in milliseconds.

## Reasoning inside video: marking up frames, latent reasoning, and rewards for timing

### Takeaway
Hidden ("latent") visual reasoning gives small, consistent gains of 2–4 points and saves time. Reinforcement learning with timing rewards gives much larger gains on finding when things happen, but the rewards and labels are built for multi-second events.

### Cited Findings
- **TimeLens2 (Jul 2026).** Reward measures how far a predicted interval is from the right one, not just overlap. Gains of 14.2, 13.0 and 18.1 mIoU for 2B, 4B and 8B over their Qwen3-VL bases, beating open models up to 397B. Labels merge spans up to one second apart, so it is not a frame-accurate tool — [arXiv 2607.17423, abstract and data section](https://arxiv.org/abs/2607.17423).
- **TaRO (Jun 2026)** rewards reasoning that breaks when event times are shuffled; code public, no licence file detected — [arXiv 2606.09248](https://arxiv.org/abs/2606.09248).
- **VLoop (30 Nov 2026).** Re-reads the video in hidden space instead of writing longer thoughts: +3.9 average, +7.2 on MVBench, 5 times faster than written reasoning, 1.2% extra compute per loop — [arXiv 2611.40542, Table 1](https://arxiv.org/abs/2611.40542).
- **VideoLVR (Oct 2026)** rebuilds the relevant image patches as it reasons: +2.64 average over Qwen3-VL-8B, sampled at 2 fps — [arXiv 2610.37613](https://arxiv.org/abs/2610.37613).
- **DyLaR (Aug 2026)**: 58.2 vs 54.0 for Qwen3-VL-4B-Thinking with 18.5 instead of 1,221 tokens per answer — [arXiv 2608.04124](https://arxiv.org/abs/2608.04124).
- **Future-L1 (Jun 2026)**: imagining future frames in hidden space raised event prediction from 61.0 to 85.4 on FutureBench, a narrow task — [arXiv 2606.05769](https://arxiv.org/abs/2606.05769).

### Inferences
- The distance-style reward is directly reusable with a frame-level target: render clips with known cut and animation times, then reward by milliseconds off. No paper found has done this.

### Gaps
- None of the latent-reasoning papers read tests sub-second events, and most sample at 2 fps or 16–32 frames.

## Token compression and long-context memory: what survives and what is lost for fine timing?

### Takeaway
Compressing space is mostly safe; compressing time is not. One study puts the breaking point between 80 ms and 320 ms per token. Small text also suffers from heavy spatial merging.

### Cited Findings
- **The clearest measurement.** In the dual-stream model, merging motion tokens to 80 ms each kept FineGym at 82.6; 160 ms dropped it to 78.8; 320 ms collapsed it to 61.2. Lip-reading error went 38.5, 40.3, 44.9 — [arXiv 2612.21727, Table 4](https://arxiv.org/abs/2612.21727).
- Compressing dense image-encoder frames with a learned query module to the same 2,048 tokens was worse than not using them (FineGym 39.7 vs 46.9) — [same, Table 1](https://arxiv.org/abs/2612.21727).
- Tokens per motion packet: accuracy rose from 63.3 to 67.3 going from 2 to 8 tokens, then flattened at 16 (67.7) — [CoPE-VideoLM, arXiv 2602.13191, Table H.1](https://arxiv.org/abs/2602.13191).
- Long history and dense timing compete: with a fixed budget, 30 fps leaves only 4 seconds of memory, and questions about the past fell from 46.2 at 24 fps to 37.5 at 30 fps — [FastBench, arXiv 2610.12427, Table 3](https://arxiv.org/abs/2610.12427).
- Text loss: LLaVA-OneVision-2.5's 48×48-pixel tokens coincide with a 5-point OCRBench deficit — [arXiv 2612.38897, §4.4](https://arxiv.org/abs/2612.38897).
- JoyInside-Perception-VL (Dec 2026) kept accuracy within one point of its uncompressed teacher on seven of nine tests with 84% fewer tokens; swapping in motion tokens from another video hurt motion questions most, showing they are really used — [arXiv 2612.10616](https://arxiv.org/abs/2612.10616).

### Inferences
- Short Reels (15–60 s) do not need long-video memory tricks. Spend the budget on time resolution and keep one full-resolution frame per text state.
- An 80 ms token is about 2.4 frames at 30 fps, still too coarse to separate cuts two frames apart. Exact cut times should come from frame-level tools, not from any token-based model.

### Gaps
- The 80/160/320 ms result is from sports and lip reading with one model. It has not been shown for captions or graphics.

## Models trained on editing, cinematography or motion graphics data

### Takeaway
This is a small field, and the wins come from narrow specialists. Shot and transition detection improved sharply in 2026 using fully synthetic training data. General models are very poor at reporting cut times. No released model was found that extracts easing, caption animation or a full edit recipe from a Reel.

### Cited Findings
- **Vidi3 (ByteDance, 14 Dec 2026).** Shot-boundary F1 85.13 vs 20.80 for Gemini 4 Argon and 4.87 for GPT-6 Astra, with a match needing to be within 0.125 s for hard cuts and 0.2 s for soft ones. Vidi3 reads at 16 fps. Caveats: own benchmark; GPT-6 Astra was capped at 120 frames per video; GPT-6.3 Astra was not tested — [arXiv 2612.21337, Table 2, §3.3, §4](https://arxiv.org/abs/2612.21337).
- It also has an editing planner trained on 7.8 million in-house editing examples that drives tools such as ffmpeg and Remotion. This makes edits; it does not extract a style — [same, video editing section](https://arxiv.org/abs/2612.21337).
- **OmniShotCut (Apr 2026, NeurIPS 2026).** Outputs shot ranges plus transition type (dissolve, wipe, push, slide, zoom, fade and others) and "sudden jumps". Transition overlap 0.644 vs 0.193 for TransNetV2 and 0.183 for PySceneDetect; sudden-jump accuracy 0.759 vs 0.262 and 0.417; overall F1 0.881 vs 0.814. Trained entirely on synthetic transitions — [arXiv 2604.24762, Table 1](https://arxiv.org/abs/2604.24762).
- Its stated limit: complex artistic transitions need template collections that are not public. It works at 96×128 pixels — [same, Limitations and ablations](https://arxiv.org/abs/2604.24762).
- v1.5 claims better recall on dense fast cuts and fewer false cuts on camera motion; no table is given for this — [README](https://github.com/UVA-Computer-Vision-Lab/OmniShotCut).
- **Licence change to check.** On 20 Dec 2026 the code moved to a custom "MIT + NO CLAUDE" licence. It grants nothing to Anthropic and requires that clause to be passed on in any redistribution. It says independent users may still use their own chosen tools. Model weights and earlier MIT copies stay MIT — [LICENSE](https://github.com/UVA-Computer-Vision-Lab/OmniShotCut/blob/main/LICENSE); [weights](https://huggingface.co/uva-cv-lab/OmniShotCut_v1.5).
- **VEBench (May 2026).** Recognising seven editing techniques (match cut, jump cut, L-cut and others): best score 34.65% (Gemini 2.5 Pro). Audio was essential for J-cuts, L-cuts and smash cuts. The models tested are now old — [arXiv 2605.03276, Table 2](https://arxiv.org/abs/2605.03276).
- **HeyGen motion-design judge (2026).** A custom (non-LLM) model trained on human preferences for five aspects including timing and easing; agrees with people 82% of the time vs 75% for general vision models, on 1,464 samples. It compares two videos; it does not describe one. Vendor-run; no weights link found — [HeyGen report](https://www.heygen.com/research/introducing-code2video-benchmark).
- The same report says models tend to use linear transitions or abrupt delays instead of eased curves — [same](https://www.heygen.com/research/introducing-code2video-benchmark).
- **LottieGPT (Apr 2026).** Trained on 660K real vector animations with keyframes and easing stored as parameters. It generates animations from text or images, not from video, but it is the best evidence found that a language model can learn editable motion parameters — [arXiv 2604.11792](https://arxiv.org/abs/2604.11792).

### Inferences
- A detector such as OmniShotCut plus a frame-level check is the best open option for cuts and transitions today. Its tiny input size means it cannot see small caption pops, so those need a separate text or change detector.
- Synthetic transitions with exact labels worked for cuts, synthetic shapes worked for direction and speed, and parametric animation data exists at scale. Combining these into a "video to motion parameters" model is an open opportunity and looks hard to copy, but it is unproven.
- If any OmniShotCut code were bundled into an open-source app, the new clause would travel with it. Using the MIT weights with an earlier MIT code version avoids this; have the licence reviewed before shipping.

### Gaps
- No released model found for easing recovery, caption-animation style, speed ramps or beat-matched editing.
- arXiv's search API rate-limited the editing and cinematography queries, so this section relies on web search and may miss little-known papers.
- FAVE's full paper could not be read, and OmniShotCut's v1.5 claims have no published numbers.

---

# Part 8: From pixels to understanding

Research date: 2026-12-30.

**How to read the labels**
- **[DOC]** = stated by Anthropic in its docs, model cards or published research. Safe to present as fact about Claude.
- **[OTHER MODELS]** = measured in open models, or in Claude by outsiders. Safe to present as evidence, not as "this is how Claude works inside".
- **[OUR TEST]** = small tests run for these notes on Claude Opus 5.6, through Claude Code's Read tool. One run each, artificial images. Good as demonstrations, not as benchmarks.
- **[INFERENCE]** = my reasoning or arithmetic.

Wording: findings are paraphrased. There is one short verbatim quote, in question 1. Check the linked page before quoting anything else.

---

## 1. What can Claude Opus 5.6 and the other current models take in?

### Takeaway
Text and images go in, only text comes out. PDFs work because each page is turned into an image plus its extracted text. There is no video or audio input. Anthropic's own advice for video is to cut it into frames.

### Cited Findings
- **[DOC]** The Opus 5.6 spec table lists input as text and images, and output as text. Released 21 December 2026, 1M-token context, $4 per million input tokens, $20 per million output tokens. — [Opus 5.6 overview](https://platform.claude.com/docs/en/models/opus-5-6/overview)
- **[DOC]** The same holds for the whole current line-up (Fable 5.2, Opus 5.6, Sonnet 5.6, Haiku 5.5): text and image input, text output. — [Models overview](https://platform.claude.com/docs/en/models/overview)
- **[DOC]** Video: the general prompting guide says you can use Claude (it names Opus 4.5 and 4.6) to "analyze videos by breaking them up into frames". — [Prompting best practices, vision section](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices)
- **[DOC]** The oldest statement of this is in the Claude 3 model card (2024), which describes the input as images and video frames. — [Claude 3 model card, section 5.3](https://www-cdn.anthropic.com/de8ba9b01c9ab7cbabf5c33b80b7bbc618857627/Model_Card_Claude_3.pdf)
- **[DOC]** Audio: the only explicit refusal I found is on the OpenAI-compatibility page. Audio input is unsupported there, and a request with an `input_audio` part returns a 400 error. — [OpenAI SDK compatibility](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk)
- **[DOC]** The Files API table maps only JPEG, PNG, GIF and WebP to image blocks. It has no video or audio row. — [Files API](https://platform.claude.com/docs/en/build-with-claude/files)
- **[DOC]** The Transparency Hub describes recent models (for example Opus 5.5) as understanding text, including voice dictation, and images. Dictation is speech turned into text first, so the model does not hear the voice. Opus 5.6 is not on that page yet (page dated 2 October 2026). — [Transparency Hub](https://www.anthropic.com/transparency)
- **[DOC]** The Claude apps' upload help page lists document types and the same four image types. It lists no video or audio type. — [Upload files to Claude](https://support.claude.com/en/articles/8241126-upload-files-to-claude)
- **[DOC]** PDFs: each page is converted to an image, and its text is extracted and supplied beside it. Up to 600 pages per request (100 when the context is under 1M). Each page image is capped at 1,568 visual tokens on every model, plus roughly 1,500 to 3,000 text tokens per page. — [PDF support](https://platform.claude.com/docs/en/build-with-claude/pdf-support)
- **[DOC]** Opus 5.6 makes images and video only by writing code that draws them. It was not trained to output them directly. — [Opus 5.6 announcement](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6)
- **[DOC]** Anthropic does test Opus 5.6 on video content. On 60 lab videos (EgoExoLearn) it marked the start of 80% of 413 actions within 5 seconds of the human label, against 73% for Sonnet 5.6 and 67% for Mythos 5.2. Given one unpublished lab video and an odd result, it found the cause in 8 of 8 tries (Opus 5.5: 2 of 8). No model found the cause without the video. — [System card, section 2.2.5.3](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card)

### Inferences
- So when someone says "Claude watched the video", what happened is: a tool pulled still frames, and Claude looked at those stills. Sound only arrives if a tool turned it into text (a transcript, beat times) or a picture (a waveform or spectrogram).

### Gaps
- The system card does not say how the lab videos were given to the model: frame rate, resolution, timestamps or tools.
- I found no single Anthropic sentence saying "video input is not supported". The conclusion rests on the spec tables, the file-type lists and the advice to use frames.

---

## 2. What happens to an image before Claude sees it, and what does a frame cost?

### Takeaway
Claude cuts an image into 28x28-pixel squares and pays one token per square. A 1080x1920 frame is 39 x 69 = 2,691 tokens and is not shrunk on current models. That is about 1.1 cents a frame on Opus 5.6. 900 such frames cost about $9.69 and do not fit in one request.

### Plain explanation
Think of a mosaic. The picture is covered by a grid of square tiles, each 28 pixels wide. Claude never receives "the picture". It receives a list of tiles, and each tile becomes one token, the same unit it uses for pieces of words. More tiles means more detail and more cost.

### Cited Findings
**The rules (all [DOC])**
- Token formula: round up width/28, round up height/28, multiply. — [Vision](https://platform.claude.com/docs/en/build-with-claude/vision)
- Two size tiers — [Vision](https://platform.claude.com/docs/en/build-with-claude/vision):

| Tier | Models | Longest side | Max tokens per image |
|---|---|---|---|
| High resolution | Claude 4.7 and later (so Opus 5.6, Fable 5.2, Sonnet 5.6, Haiku 5.5) | 2,576 px | 4,784 |
| Standard | All other models | 1,568 px | 1,568 |

- An image over either limit is shrunk, keeping its shape, to the largest size that satisfies both. For most photos and screenshots the token limit decides the final size. — [Coordinates and bounding boxes](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates)
- Every image is then padded on the right and bottom to a multiple of 28. The padding is empty. — [Coordinates](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates)
- High resolution is automatic. No setting is needed. — [Vision](https://platform.claude.com/docs/en/build-with-claude/vision)
- You can ask for an error instead of silent shrinking: set `"transformations": {"oversized_image": "error"}` on the image block. — [Coordinates](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates)
- Count and size limits per request — [Vision](https://platform.claude.com/docs/en/build-with-claude/vision) and [API overview](https://platform.claude.com/docs/en/api/overview):
  - Up to 600 images (100 on models with a 200k context). 20 per message in claude.ai.
  - Up to 8,000 x 8,000 px per image. With more than 20 images in the request, keep both sides at or under 3,000 px or it is rejected. Images from earlier turns and tool results count.
  - 10 MB per image (base64) on the Claude API, 5 MB on Bedrock.
  - 128 MB per request on the first-party API. Other clouds are lower (20 to 32 MB).
- Formats: JPEG, PNG, GIF, WebP. Animations are not supported; only the first frame is used. — [Vision](https://platform.claude.com/docs/en/build-with-claude/vision)
- Claude does not receive image metadata. So a frame's timestamp in the file is invisible unless you write it as text. — [Vision FAQ](https://platform.claude.com/docs/en/build-with-claude/vision)
- Prices per million input tokens: Fable 5.2 $8, Opus 5.6 $4, Sonnet 5.6 $2. Haiku 5.5 is $0.10 when the whole prompt is at most 100,000 tokens, and $0.50 when it is longer. Batch is half price. Opus 5.6 cache reads cost $0.20 and 5-minute cache writes $5. — [Models overview](https://platform.claude.com/docs/en/models/overview), [Opus 5.6](https://platform.claude.com/docs/en/models/opus-5-6/overview), [Pricing](https://platform.claude.com/docs/en/about-claude/pricing)

### Inferences
**Worked cost table for a vertical phone video [INFERENCE: arithmetic from the documented formula, input tokens only]**

| Frame sent at | Grid | Tokens per frame | 1 frame, Opus 5.6 | 30 frames | 900 frames | Frames that fit in 1M tokens |
|---|---|---|---|---|---|---|
| 1080x1920 | 39 x 69 | 2,691 | $0.0108 | 80,730 tokens, $0.32 | 2,421,900 tokens, $9.69 | 371 |
| 720x1280 | 26 x 46 | 1,196 | $0.0048 | 35,880, $0.14 | 1,076,400, $4.31 | 836 (cap is 600) |
| 540x960 | 20 x 35 | 700 | $0.0028 | 21,000, $0.084 | 630,000, $2.52 | 600 cap applies |
| 360x640 | 13 x 23 | 299 | $0.0012 | 8,970, $0.036 | 269,100, $1.08 | 600 cap applies |
| 270x480 | 10 x 18 | 180 | $0.0007 | 5,400, $0.022 | 162,000, $0.65 | 600 cap applies |

The same 1080x1920 frames on other models:

| | 1 frame | 30 frames | 900 frames |
|---|---|---|---|
| Fable 5.2 | $0.0215 | $0.65 | $19.38 |
| Opus 5.6 | $0.0108 | $0.32 | $9.69 |
| Opus 5.6, batch | $0.0054 | $0.16 | $4.84 |
| Sonnet 5.6 | $0.0054 | $0.16 | $4.84 |
| Haiku 5.5 | $0.0003 | $0.008 | $1.21 in requests over 100k tokens; about $0.24 if split into calls of 36 frames or fewer |

- 900 frames is 30 seconds at 30 fps. It breaks two limits at once: more than 600 images, and more than 1M tokens at full size. At 1080x1920 it needs at least three calls.
- On an older standard-tier model the same frame is shrunk to 819x1456 and costs 1,560 tokens.
- In an agent, every later turn re-sends the frames. With caching, re-reading 30 full frames on Opus 5.6 costs about 1.6 cents a turn instead of 32.
- A contact sheet does not save detail. A 4x4 sheet at 1080x1920 costs 2,691 tokens for 16 frames (168 each), but each frame is only 270x480. It saves on image count and gives side-by-side comparison, not resolution.

**Downsides**
- Cost grows with the square of resolution: halving both sides cuts tokens to about a quarter.
- Shrinking is silent by default, and returned coordinates refer to the shrunk image. — [Coordinates](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates)

### Gaps
- Sources disagree on request size. The API overview says 128 MB first-party, while [Claude Code's error page](https://code.claude.com/docs/en/errors) and the [zoom cookbook](https://platform.claude.com/cookbook/multimodal-crop-tool) still say 32 MB. The API overview looks newest.

---

## 3. What does Anthropic say Claude is bad at, and what does it advise?

### Takeaway
Documented weak spots are very small, rotated or poor images, exact positions, and exact counts. The best-supported advice is: image first, text second; label every image; ask for pixel coordinates; and give Claude a crop or zoom tool.

### Cited Findings
**Documented limits (all [DOC], [Vision](https://platform.claude.com/docs/en/build-with-claude/vision))**
- May invent or misread details in low-quality, rotated or very small images (under 200 pixels).
- Coordinates and locations are approximate.
- Counts are approximate, worst with many small objects.
- Cannot tell whether an image is AI-made. Will not name people. Not for diagnosing medical scans.
- Heavy or repeated JPEG or WebP compression can harm results. Video frames have already been compressed, often more than once.

**Documented tips [DOC]**
- Put images before the text. Images after or between text still work well. — [Vision](https://platform.claude.com/docs/en/build-with-claude/vision)
- With several images, put a short text label before each one ("Image 1:"). Claude analyses them jointly. — [Vision](https://platform.claude.com/docs/en/build-with-claude/vision)
- Ask for absolute pixel coordinates. Claude does poorly with 0-to-1000 scaled ones. — [Coordinates](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates)
- For fine targets, crop the region and send the crop. — [Coordinates](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates)
- Don't crop away needed context just to enlarge text. — [Vision](https://platform.claude.com/docs/en/build-with-claude/vision)
- For hard visual work, run the model as an agent in a container that holds the raw images or videos, with PIL and OpenCV, so it can crop, measure and check. — [Prompting Fable 5.1](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-fable-5-1), [Prompting Opus 5.5](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-opus-5-5)
- In computer use, `zoom` returns one region of the screen at full resolution for small text. — [Computer use tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool)

**Why zoom works, in Anthropic's own explanation [DOC]**
- The cookbook says Claude sees an image once at a fixed effective resolution, and no prompt recovers a detail that is too small at that resolution. A crop scaled up to the full budget gives each element more patches. — [Zoom tool cookbook](https://platform.claude.com/cookbook/multimodal-crop-tool)
- Its example: two chart lines about 8 pixels apart, near a crossing. Without zoom the model was wrong in 36 of 40 tries, and confident. With zoom it was right in 40 of 40. — [Zoom tool cookbook](https://platform.claude.com/cookbook/multimodal-crop-tool)
- Opus 5.6 on Chartography (100 hard chart questions, max effort): 77.8% without tools, 92.0% with. — [System card 8.13.1](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card)

### Inferences
- Labels matter more for video than for photo sets. A frame carries no time of its own, so "Frame 12, t = 0.40 s" is the only way Claude learns when it happened.

### Gaps
- No Anthropic page gives a tested recipe for frame rate, frame size or timestamp format for video.
- The Opus 5.6 prompting guide has no vision section, so the vision tips come from the general, Opus 5.5, Sonnet 5.5 and Fable 5.1 guides.

---

## 4. How does Claude Code handle an image, a video or an audio file?

### Takeaway
Its Read tool shows Claude PNG, JPEG, GIF and WebP files. It refuses mp4, mp3 and wav files. The way round is tools: ffmpeg makes frames that Claude can Read, and speech or beat tools turn sound into text.

### Cited Findings
- **[DOC]** Read returns PNG, JPEG, GIF and WebP as something Claude can see. Large screenshots may be downscaled. If detail is lost, ask Claude to crop (for example with ImageMagick) and read the crop. Image files over 128 MB are refused. — [Tools reference](https://code.claude.com/docs/en/tools-reference)
- **[DOC]** Read refuses files whose extension it treats as binary. The error points Claude to a matching skill if there is one, or else to a shell command or script. If you @-mention such a file, Claude gets the path but not the contents. — [Tools reference](https://code.claude.com/docs/en/tools-reference)
- **[DOC]** PDFs over 10 pages are read in ranges, up to 20 pages at a time. — [Tools reference](https://code.claude.com/docs/en/tools-reference)
- **[DOC]** Long sessions with many images can hit the many-image limit (3,000 px) or the request size. Claude Code then drops older images or asks you to run `/compact`. — [Errors](https://code.claude.com/docs/en/errors)
- **[DOC]** Anthropic's cloud sandbox for Managed Agents ships with ffmpeg and ImageMagick. — [Cloud sandbox reference](https://platform.claude.com/docs/en/managed-agents/cloud-sandboxes-reference)

**[OUR TEST] What happened on this PC (Windows, Opus 5.6)**

| File given to Read | Result |
|---|---|
| 2-second mp4 | Refused as a binary file, with a hint to use a skill or a script |
| mp3 tone, wav tone | Refused the same way |
| 3-frame animated GIF saying FIRST, SECOND, THIRD | Claude saw only FIRST |
| 1080x1920 PNG | Shown at full size |
| 2160x3840 PNG | Shown at 1449x2576, with a note giving the scale factor 1.49 to map coordinates back |

### Inferences
The working loop for video in Claude Code:
1. `ffprobe` reads duration, frame rate and size as text.
2. `ffmpeg` pulls chosen frames as PNG, with the time in each file name.
3. Claude Reads a few frames, decides where to look closer, and pulls more frames or crops.
4. Numbers (positions, cut times, beats) come from code, not from looking.

**Downsides:** Claude chooses which moments to look at, so anything between the chosen frames is never seen. Each look costs tokens and stays in the conversation.

### Gaps
- The docs do not name mp4 or mp3 in the refusal list. That part is from our test.
- An older [changelog](https://code.claude.com/docs/en/changelog) entry says the correct maximum was 2,000 px per side. Our test today showed 2,576. It may depend on version or on the number of images.

---

## 5. What has Anthropic NOT published about Claude's vision?

### Takeaway
Anthropic documents the outside (28-pixel tokens, size limits, prices). It has not published the inside: the network that reads the patches, how it connects to the language part, how position is marked, or anything specific to time. Any diagram of "Claude's vision encoder" is a guess.

### Cited Findings
- **[DOC]** The Opus 5.6 system card describes training data in general terms (web data, private datasets, permitted user data, synthetic data) and says pretraining was followed by post-training. — [System card 1.1](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card)
- A text search of that whole card found no use of "encoder" and nothing on image patches, position embeddings or video frame rates. A search of the platform docs for "vision encoder" returned no pages. — [System card](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card)
- **[OTHER MODELS: outsiders testing Claude]** An ICML 2026 paper inferred patch size from outside. It asked models to count cells in a grid and changed the cell size. Accuracy dropped whenever cells lined up with a hidden grid. For Claude 3.7 and 4.5 the drops came at multiples of 14 pixels, with images processed at variable size. The authors infer 14-pixel patches. — [Steal the Patch Size](https://arxiv.org/abs/2607.00174)

### Inferences
- 14-pixel patches merged 2x2 would give exactly one 28-pixel token, which is what Qwen2-VL does openly (question 6). This fits the evidence but is **unconfirmed**, and nobody has published the test for the 5.x models.

**Do not state any of these as fact about Claude:**
- Whether it has a separate vision encoder, or feeds patches straight into one network.
- Patch size inside the 28-pixel token, or whether tokens are merged.
- How row, column and image order are marked.
- Whether frames sent as separate images interact before the language layers.
- Whether it was trained on video or on ordered frame sequences.
- Where in the network motion or time is represented.
- How many images or tokens it saw in training.

### Gaps
- Absence of a published detail is not proof about the design. Anthropic may publish later.

---

## 6. How does a picture become tokens in models that do publish their design?

### Takeaway
Cut into patches, turn each patch into a list of numbers, add its position, let all patches exchange information, squeeze, then hand the result to a language model as if it were words. Each squeeze saves cost and can lose detail.

### Plain explanation, step by step, with real numbers

**Step 1: patches and embeddings.** [OTHER MODELS]
- The Vision Transformer (ViT) cuts an image into P x P squares, giving (height x width) / P² patches. Each is flattened and multiplied by a learned table into a vector. — [ViT](https://arxiv.org/abs/2010.11929)
- Example: 224x224 pixels with 16-pixel patches gives 14 x 14 = 196 patches. Each holds 16 x 16 x 3 = 768 colour numbers and becomes a vector of 768 numbers in ViT-Base. [INFERENCE: arithmetic from the paper's formula and table]
- So this step does not have to lose anything. The limit is not "one patch equals one dot". It is that one vector must describe everything in the square. [INFERENCE]

**Step 2: position.** [OTHER MODELS]
- A bag of patches has no layout, so position must be added. ViT adds a learned position vector per slot and stretches the table for bigger images. — [ViT](https://arxiv.org/abs/2010.11929)
- Newer models use rotary position (RoPE): each vector is rotated by an angle that depends on its row and column, so two patches can compare how far apart they are. Qwen2-VL replaced fixed position tables with a 2D version. — [Qwen2-VL](https://arxiv.org/abs/2409.12191)

**Step 3: attention.**
- Every patch looks at other patches and pulls in what is relevant. This is how separate squares become "an eye, in a face, on a poster".
- Cost example: 2,691 tokens means about 7.2 million pairs for one 1080x1920 frame. For 30 frames in one sequence it is about 6.5 billion pairs per attention head per layer. [INFERENCE]
- To save cost, Qwen2.5-VL lets most layers look only inside 112x112-pixel windows (8 x 8 patches). Only four layers see the whole image. — [Qwen2.5-VL](https://arxiv.org/abs/2502.13923)
- Downside: large ViTs reuse some dull background patches as scratch space. About 2% of tokens become outliers holding whole-image information and lose their own local detail. — [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588)

**Step 4: resizing or native resolution.**
- Early models squashed every image to one small square. NaViT showed that patches from images of any size and shape can be packed together. — [NaViT](https://arxiv.org/abs/2307.06304)
- Downside: token count, and so cost, now depends on the picture.

**Step 5: merging tokens.**
- Qwen2-VL uses 14-pixel patches, then merges each 2x2 group into one token. A 224x224 image becomes 66 tokens, including start and end markers. — [Qwen2-VL](https://arxiv.org/abs/2409.12191)
- A 1080x1920 frame would be about 10,764 small patches merged into 2,691 tokens, the same count as Claude's formula. [INFERENCE]
- Harsher squeezes exist. BLIP-2 reduces any image to 32 vectors ([BLIP-2](https://arxiv.org/abs/2301.12597)) and Flamingo to 64 ([Flamingo](https://arxiv.org/abs/2204.14198)). Cheap, but a poor fit for small text or layout.

**Step 6: joining vision to language.** Three designs:

| Design | How it works | Example | Downside |
|---|---|---|---|
| Projector ("late fusion") | A trained vision network, then a small adapter that turns its output into word-like vectors | [LLaVA](https://arxiv.org/abs/2304.08485) uses one linear layer; [Qwen3-VL](https://arxiv.org/abs/2511.21631) a two-layer adapter | The adapter can distort. In one study 40-60% of an image's nearest neighbours changed after it: [Lost in Embeddings](https://arxiv.org/abs/2509.11986) |
| Discrete tokens ("early fusion") | The image becomes "words" from a fixed picture dictionary, and one network learns both | [Chameleon](https://arxiv.org/abs/2405.09818): 512x512 becomes 1,024 tokens from 8,192 entries | A fixed dictionary discards fine detail [INFERENCE] |
| No encoder ("native") | Patches go straight into the language network through one linear layer | [Fuyu-8B](https://huggingface.co/adept/fuyu-8b), [NEO](https://arxiv.org/abs/2510.14979) | It must learn to see from scratch, and training can disturb language skill |

- Extra fix: Qwen3-VL sends features from three depths of its vision network into the first three language layers (DeepStack), so fine detail is not lost at the top. Average score in their test rose from 74.7 to 76.0. — [Qwen3-VL](https://arxiv.org/abs/2511.21631)
- "Early fusion" has a second meaning: mixing images in from early in training. Kimi K2.5 reports that this, with a lower share of vision data, worked better at equal token budget. — [Kimi K2.5](https://arxiv.org/abs/2602.02276)

**What the language half then does with the tokens** [OTHER MODELS]
- In LLaVA models, lower layers first spread general image information into the question's words, middle layers then move in details of the relevant objects, and upper layers carry the result to the answer. — [Cross-modal information flow](https://arxiv.org/abs/2411.18620)
- Object detail stays roughly where the object was. Removing an object's own tokens cut identification accuracy by over 70%. — [Interpreting visual processing in VLMs](https://arxiv.org/abs/2410.07149)
- Most image-to-text transfer happens in about a quarter of the layers, in the middle. — [What's in the Image?](https://arxiv.org/abs/2411.17491)

### Inferences
- In one line: *the model reads a picture as a page of very dense, unordered words, each stamped with a seat number.*

### Gaps
- None of this section is confirmed for Claude, except that it uses 28-pixel tokens.

---

## 7. How are several frames represented, and how is time marked?

### Takeaway
There are five common ways, and they differ in whether time exists for the model at all. Claude's public interface gives only the simplest: separate images in order, plus whatever text you put between them.

### Cited Findings

| Method | Plain meaning | Example | Downside |
|---|---|---|---|
| 1. Independent images | Each frame is read alone, then all are placed in a row | Common in open multi-image models, where comparison happens only in the language part: [Stateful Visual Encoders](https://arxiv.org/abs/2606.04433) | Small changes can fade before anything compares them |
| 2. Temporal patches | A 3D patch covers the same square in 2 or more frames | Qwen2-VL merges 2 frames, sampled at 2 per second: [Qwen2-VL](https://arxiv.org/abs/2409.12191). Kimi K2.5 lets 4 frames attend to each other, then averages them: [Kimi K2.5](https://arxiv.org/abs/2602.02276) | Averages away order inside the group |
| 3. Time in the position code | Each token gets (time, row, column) instead of one index | M-RoPE: [Qwen2-VL](https://arxiv.org/abs/2409.12191). Qwen2.5-VL ties the time index to real seconds: [Qwen2.5-VL](https://arxiv.org/abs/2502.13923) | Large, sparse numbers on long videos; needs training at many frame rates |
| 4. Time written as text | A label such as "<3.0 seconds>" before each frame group | [Qwen3-VL](https://arxiv.org/abs/2511.21631), which dropped method 3's real-time index for this | Slightly longer input |
| 5. Cross-frame attention in the vision part | Frames look at each other before reaching the language model | V-JEPA and InternVideo2 encoders: [Tracing the Arrow of Time](https://arxiv.org/abs/2605.07568) | Costly, and lost again if the adapter is poor |

**Worked example, 10 seconds of 1080x1920 video [INFERENCE: arithmetic]**
- Claude at 2 fps: 20 separate images x 2,691 = 53,820 tokens, $0.22 on Opus 5.6. Time exists only if you label it.
- Qwen2-VL style at 2 fps: 20 frames become 10 pairs x 2,691 = 26,910 tokens. That exceeds the 16,384-token limit per video used in its training, so frames must shrink to about 78% of their width and height.

**Why the frequency layout of M-RoPE mattered**
- RoPE uses many rotation speeds. Fast ones separate neighbours, slow ones track long distances. The first M-RoPE gave time only the fast ones, so attention over time faded quickly in long videos. — [Revisiting Multimodal Positional Encoding, ICLR 2026](https://arxiv.org/abs/2510.23095)
- The fix is to interleave, so time, height and width each get fast and slow speeds. — [same paper](https://arxiv.org/abs/2510.23095); adopted in [Qwen3-VL](https://arxiv.org/abs/2511.21631)
- Clock analogy: a second hand alone tells near moments apart but cannot tell 10:00 from 11:00. You need the hour hand too. [INFERENCE]

**Text can be enough to carry time**
- LLaVA-Video and VideoLLaMA3 give frame timing only as text, yet researchers still found internal "time IDs" in them. — [Linear Mechanisms for Spatiotemporal Reasoning, ICLR 2026](https://arxiv.org/abs/2601.12626)

### Inferences
- For Claude, writing the time before every frame is method 4 done by hand. Evidence from open models supports it, but no published test covers Claude.

### Gaps
- Unknown whether Claude has any special handling for ordered frames.

---

## 8. Nothing in the input says "this moved". How does a model infer motion, and where does it fail?

### Takeaway
The model compares where things are in each frame and concludes "it moved". In open models that comparison happens mainly in the early-to-middle language layers. Simple movement usually survives into the network, but the model often fails to turn it into the right words. Camera motion and "is it playing backwards" are often never computed at all.

### Plain explanation
A flip-book has no movement in it, only drawings. You see a ball on the left on page 1 and on the right on page 2, and your brain supplies "it moved right". A frame-reading model must do the same thing on purpose: find the ball in both frames, read both positions, subtract, and find the word.

### Cited Findings (all [OTHER MODELS])
**Where the comparison happens**
- *Map the Flow* (ICLR 2026) blocked frames from looking at earlier frames in the first half of the language layers. Among questions the model had got right, accuracy fell 44.8% on moving direction, 60.8% on object count and at least 18% on every task. One answer flipped from "right" to "left". — [Map the Flow](https://arxiv.org/abs/2510.13251)
- An image-only version of the model mostly did not react to the same block. Cross-frame comparison was learned from video training. — [Map the Flow](https://arxiv.org/abs/2510.13251)
- Object words show up inside the network very early; time and action words appear later, from the middle layers. — [Map the Flow](https://arxiv.org/abs/2510.13251)
- A second knockout study disagrees in emphasis: it finds that question-guided lookup matters more than frame-to-frame attention. — [How Video-LLMs Answer Video Questions](https://arxiv.org/abs/2508.15360)
- Changing internal "time IDs" pushes a model's belief towards "before" or "after", so they do cause answers. — [Linear Mechanisms](https://arxiv.org/abs/2601.12626)

**Where it gets lost: it depends on the signal**

A *probe* is a tiny classifier trained on a model's inner numbers. If it can read the answer, the information is in there, even when the model answers wrongly.

| Signal | Vision part | Adapter | Language part | Final answer | Verdict | Source |
|---|---|---|---|---|---|---|
| Object moves left, right, up or down (chance 25%) | 99.8% | 96.5% | 98.1%, then 95.3% at readout | **27.6%** | Known inside, not connected to the right words | [Which Way Did It Move?, NeurIPS 2026](https://arxiv.org/abs/2605.22823) (LLaVA-Video-7B) |
| Forward or reversed (chance 50%) | 73.1% | 71.3% | 66-68% early, 51-53% late | Often described as playing forward | Seen, then overridden by habit | [REVEAL](https://arxiv.org/abs/2602.11244) (Qwen2.5-VL-7B) |
| Camera zoom or pan (chance 25%) | 39.3% | 32-37% | 32-37% | weak | Never properly computed | [REVEAL](https://arxiv.org/abs/2602.11244) |
| Forward or reversed, frame-by-frame encoders | 49.5-50.7% | | | 50% | Not computed | [Tracing the Arrow of Time](https://arxiv.org/abs/2605.07568) (Qwen vision parts) |
| Forward or reversed, true video encoders | 81.1-88.8% | A query-based adapter drops it to near chance; one that keeps every time step keeps it | | up to 95.1% after training (humans 89.2%) | The adapter is the bottleneck | [Tracing the Arrow of Time](https://arxiv.org/abs/2605.07568) |

- Motion direction by product, on a plain moving shape (chance 25%): Gemini 2.5 Flash 53.5%, GPT-4o 31.4%. These are old models, and **the paper does not mention Claude**. — [Which Way Did It Move?](https://arxiv.org/abs/2605.22823)
- Habit beats sight: shown a melting candle played in reverse, a model still described it melting. Gemini 2.5 Pro caught 91.3% of odd things placed in a scene but only 30.6% of tampering with time. — [REVEAL](https://arxiv.org/abs/2602.11244)
- Busy scenes weaken the inner motion signal. Artificially boosting it recovered up to 15.5 points. — [Which Way Did It Move?](https://arxiv.org/abs/2605.22823)
- Camera-motion cues peak at a shallow layer of the vision part and fade deeper, as features are shaped to match language. — [Geometry-Guided Camera Motion](https://arxiv.org/abs/2603.13119)
- In Qwen2.5-VL's vision part, measured attention between frame groups was 0%. The 2-frame patch filters are nearly identical (similarity 0.996), so they average rather than subtract. — [REVEAL](https://arxiv.org/abs/2602.11244)
- The same four picture quarters shown one after another in time versus together in one grid: Gemini 2.5 Pro scored 40 versus 76, Qwen2.5-VL-7B 4 versus 48. — [REVEAL](https://arxiv.org/abs/2602.11244)
- In Qwen3.5-9B, similarity between the language layers' view of frame-to-frame structure and the vision part's view falls from 0.97 to 0.75 in the middle layers. For still images it stays at 0.86 to 0.88. — [Seen, Forgotten, Regained](https://arxiv.org/abs/2612.03034)
- An earlier study also blamed the language part: probes on visual features beat 90%, while the language models struggled with order even in plain text. Training on text-only time puzzles improved video scores. — [Temporal Reasoning Transfer](https://arxiv.org/abs/2410.06166)

**Motion with no visible shape**
- SpookyBench hides words in moving noise: every single frame is pure static. Humans exceed 98%. Every tested model scored 0%. — [Time Blindness](https://arxiv.org/abs/2505.24867)
- Humans also need speed: about 95% at 20-30 fps, 59.4% at 10 fps, 0% at 1 fps. — [Time Blindness](https://arxiv.org/abs/2505.24867)

**[OUR TEST] The same trick on Opus 5.6**
- Four noise frames hid one moving letter. By looking, the model could tell the middle was changing but could not read the letter, and its forced guess ("R") was wrong.
- A few lines of code marked every pixel that changed. In that single image the letter "M" was obvious.

**[OUR TEST] Small shifts between two clean frames**

| Test | Result |
|---|---|
| 200-px square on a plain 1080x1920 frame, moved by a hidden amount (0 to 32 px), 6 pairs | All 6 exact to the pixel: 16, 4, 32, 4, 0, 2 |
| 14 numbered dots on a busy background, one moved slightly | Correct dot, correct direction, correct 3 px |

### Inferences
- The studies look contradictory but mostly measure different things. A single object's position can be read from each frame alone, so it survives. Camera motion and reversal exist only *between* frames, so an encoder that never compares frames cannot produce them.
- One real conflict: for the Qwen2.5-VL vision part on forward/reversed, REVEAL reports 73.1% and the Arrow of Time paper 50.7%. Different clips and probes. Present both.
- Our tests show Opus 5.6 can compare two sharp frames very precisely. They do **not** show it can follow 30 frames, busy footage or blur.
- Turning time into space (difference image, motion trail, contact sheet) moves the problem from the model's weak side to its strong side.

**Sampling limits [INFERENCE: arithmetic]**
- A 300 ms transition at 1 fps has only a 30% chance of having any frame inside it. At 2 fps, 60%.
- You need at least 3.4 fps to be sure of one frame inside it, and roughly 17 to 27 fps to get the 5 to 8 points needed to judge its easing curve.
- No model can recover motion that fell between the frames it was given.

### Gaps
- No published probing of Claude, Gemini or GPT for motion. Closed models cannot be probed from outside.
- Most probing used 7B-class models. Larger, newer models may differ.

---

## 9. Why do tiny text, thin lines and small shifts vanish?

### Takeaway
The main cause is shrinking before the model sees the image, not the 28-pixel tile by itself. On current Claude models, clean text is readable down to capitals about 4 to 5 pixels tall *in the image as received*. After that, compression, clutter and low contrast do the damage.

### Cited Findings
**Direct measurements on current Claude models [OTHER MODELS: outsiders testing Claude]**
- A November 2026 study printed random codes at ten sizes and found the capital-letter height each model reads half the time. — [Know When to Zoom](https://arxiv.org/abs/2611.22709)

| Image's long side | Haiku 5.5 | Sonnet 5.5 |
|---|---|---|
| 1,024 px | 4.7 px | 4.2 px |
| 2,048 px | 4.8 px | 4.4 px |
| 4,096 px | 8.1 px | 6.5 px |
| 8,000 px | 14.4 px | 12.0 px |

- Shrinking explains most of this. Capping Claude at the older standard size raised the limit on the 8,000 px image by 1.73x (Haiku) and 1.78x (Sonnet). The shrink alone predicts 1.74x. — [Know When to Zoom](https://arxiv.org/abs/2611.22709)
- Splitting real photos into tiles added 14.5 points for Haiku and 11.1 for Sonnet. It helped even for photos Claude had not shrunk (12.2 and 5.3 points). Size on the page matters, not only pixels. — [Know When to Zoom](https://arxiv.org/abs/2611.22709)
- When a detail was lost, Claude gave a confident wrong answer in 5-9% of cases, against 43-48% for the Gemini models tested. Claude's "I can't tell" is a useful signal to zoom. — [Know When to Zoom](https://arxiv.org/abs/2611.22709)

**General evidence [OTHER MODELS]**
- For small objects, the limit is the finest signal inside a patch, in principle about one pixel. In tests, recognition levels off at around 12 px, while counting and ordering small things stay poor even at larger sizes. — [The Last Visible Pixel](https://arxiv.org/abs/2606.07861)
- Smallness is a cause, not a coincidence. Adding a crop of the right area raised LLaVA-1.5 from 39.4% to 70.0% and Qwen-VL from 56.4% to 70.4% on small text. — [MLLMs Know Where to Look, ICLR 2025](https://arxiv.org/abs/2502.17422)
- Those models already attended to the right place when they failed. They looked at it and could not resolve it. — [MLLMs Know Where to Look](https://arxiv.org/abs/2502.17422)
- Object quality, location and distractors each hurt separately. — [Perceptual Limitation of MLLMs](https://arxiv.org/abs/2402.07384)
- Compressing video tokens to 1.5-5% keeps appearance but destroys order and change, because it removes the small per-frame differences that carry time. — [Time Flies](https://arxiv.org/abs/2612.12221)

**[OUR TEST] Reading charts of random 10-letter codes, Opus 5.6, no tools**

| Font size as received | Clean, 1080x1920 | 4K image shrunk to 1449x2576 | 720p frame, heavy H.264, busy background |
|---|---|---|---|
| 6 px and up | 10/10 letters | 10/10 | 10/10 |
| about 5 px | 10/10 | 8 to 10/10 | 9 to 10/10 |
| about 4 px | not tested | 6/10 | unreadable |
| about 3 px | not tested | not tested | unreadable |

- Groups of 1-pixel lines, 4 pixels apart in the 4K original (about 0.7 px wide and 2.7 px apart after shrinking), were still counted correctly: 6, 6 and 5.

### Inferences
**Arithmetic for a 1080x1920 frame**

| Sent at | Tokens | A 40-px caption becomes | Smallest readable font in the original | A 4-px shift becomes |
|---|---|---|---|---|
| 1080x1920 | 2,691 | 40 px | about 6 px | 4 px |
| 720x1280 | 1,196 | 27 px | about 9 px | 2.7 px |
| 540x960 | 700 | 20 px | about 12 px | 2 px |
| 360x640 | 299 | 13 px | about 18 px | 1.3 px |
| 270x480 (a 4x4 contact sheet cell) | 180 | 10 px | about 24 px | 1 px |

(Capitals are about 72% of the font size in Arial. "Readable" assumes clean, high-contrast text. Allow double for real footage.)

- **Correct the common myth.** "A 28-pixel patch cannot show anything smaller than 28 pixels" is wrong. One tile holds 28 x 28 x 3 = 2,352 colour values, and a single tile can carry several readable letters. The patch is a limit on how much can be described, not on how small it can be.
- Three separate losses, in order: (1) the video file's own compression, (2) shrinking to fit limits, (3) packing each tile into one vector and later merging. Only the first two can be measured from outside, and only the second is fully in your control.

### Gaps
- Our tests are single runs on artificial images. There is no published eye exam for Opus 5.6 itself; the study covers Haiku 5.5 and Sonnet 5.5.
- The study has no thin-line or small-shift test.

---

## 10. What does "thinking" add, and when is it really prior knowledge?

### Takeaway
Thinking helps to combine and check what was already seen. It cannot bring back detail that never got in. Looking again, by cropping or measuring with a tool, can. And a fluent answer can come from general knowledge, with no real look at all.

### Cited Findings
**Thinking versus looking again, for Claude [DOC]**
- Opus 5.5: without tools, more effort improved reading of technical drawings but did little for charts. — [Prompting Opus 5.5](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-opus-5-5)
- Sonnet 5.5: on charts, tools at `high` effort beat no tools at `max`, for a fraction of the cost. — [Prompting Sonnet 5.5](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-sonnet-5-5)
- Tools added 14.2 points for Opus 5.6 on Chartography (77.8% to 92.0%) but only 1.9 on BenchCAD (89.5% to 91.4%), where the no-tools version could already see its own renders and revise. — [System card 8.13](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card)

**Long thinking can hurt seeing [OTHER MODELS]**
- As the chain of thought grows, attention to image tokens falls and invented detail rises. — [More Thinking, Less Seeing?](https://arxiv.org/abs/2505.21523)
- Attention also spreads away from the relevant region. — [Deeper Thought, Weaker Aim](https://arxiv.org/abs/2603.14184)
- Early reasoning helps, then gains level off and can reverse ("visual forgetting"). — [More Thought, Less Accuracy?, ICLR 2026](https://arxiv.org/abs/2509.25848)

**Prior knowledge dressed up as seeing**
- *Mirage* (2026) removed the images and still asked visual questions. Models including Claude Sonnet 4.5 and Opus 4.5 described visual details with confidence more than 60% of the time on average. — [Mirage](https://arxiv.org/abs/2603.21687)
- Across six benchmarks, including Video-MME, four frontier models (Opus 4.5 among them) kept 70-80% of their score with no image at all. — [Mirage](https://arxiv.org/abs/2603.21687)
- Five models, including Claude Sonnet 3.7, scored 100% on familiar images but averaged 17% on altered ones, such as a three-stripe logo with a fourth stripe added. More thinking helped up to about 40%, then hurt. — [VLMs are Biased](https://arxiv.org/abs/2505.23941)
- Fakery has two forms: answering from the text alone, and building a false picture internally. — [Mirage Probes](https://arxiv.org/abs/2606.13870)
- Models often do worse than their own vision part. On some tasks accuracy falls to chance although the information is present, and the language part's habits are the main cause. — [Hidden in Plain Sight](https://arxiv.org/abs/2506.08008)
- **[DOC]** Anthropic checked this for Opus 5.6 by redrawing all 100 Chartography charts with new data. The score rose (79.5% to 87.3%) rather than fell. It says this neither proves nor rules out memory. — [System card 8.13.1](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card)

### Inferences
**A worked example.** Asked "what easing does this animation use?" from two frames, a model may answer "ease-out" because most app animations use it. Two points fit every curve, so that answer cannot have come from the frames.

**Three checks for real seeing**
1. Remove the frames. If the answer stays the same, it was not seen.
2. Shuffle or reverse the frames. If the description does not change, order was not used.
3. Ask for a position or number that code can verify.

**Downsides of looking again:** more turns, more tokens, and the model must first notice that it is unsure.

### Gaps
- The "thinking reduces looking" studies are on open models. No equivalent has been published for Claude.
- The Mirage and bias results are for older Claude models.

---

## 11. What does interpretability show about how it "understands"?

### Takeaway
Inside, pictures and words meet in shared concepts. In Claude 3 Sonnet the same internal feature responded to the Golden Gate Bridge in text and in photos. Other models tag each object with internal "where" and "when" markers. This is the best evidence that there is something more than word-matching, and it also shows how the process breaks.

### Cited Findings
**In Claude [DOC]**
- Anthropic extracted millions of features from Claude 3 Sonnet (2024). Many are multilingual and multimodal. The Golden Gate Bridge feature fires on the name in several languages and on a picture of the bridge. — [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html), [Mapping the Mind](https://www.anthropic.com/research/mapping-mind-language-model)
- The tool that found these features was trained only on text, yet they also worked on images. That suggests both use the same internal space. — [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)
- Abstract matches too: a "backdoor in code" feature also fires on photos of hidden cameras. — [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)
- Turning the bridge feature up made Claude talk about, and even as, the bridge. So the feature causes behaviour. — [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)
- October 2025: in Haiku 3.5 and Sonnet 4.5, one "eyes" feature fires on ASCII faces, on SVG drawing code and on written descriptions. It needs context: a circle counts as an eye only once a face has been set up. — [Visual Features Across Modalities](https://transformer-circuits.pub/2025/october-update/index.html)

**In other models [OTHER MODELS]**
- CLIP, the ancestor of many vision parts, was trained to match images with captions, using 400 million pairs. — [CLIP](https://arxiv.org/abs/2103.00020)
- Vision-language models attach a "where" marker to the *word* for an object, then reason mostly in words. Swapping markers changed the left/right belief 64.4% of the time (median), against 29.5% for random changes. — [Linear Mechanisms, ICLR 2026](https://arxiv.org/abs/2601.12626)
- They also use position as a slot number to keep "red" with "square" and "blue" with "circle". Mix-ups trace back to failures of this slot system. — [Visual Symbolic Mechanisms](https://arxiv.org/abs/2506.15871)
- Circuit tracing in Gemma3-4B-class models found visual and word concepts merging step by step, and edits to those circuits changed the answers. — [Circuit Tracing in VLMs](https://arxiv.org/abs/2602.20330)

### Inferences
**The whole path, as a story for one frame of a phone video**
1. A 1080x1920 frame becomes 2,691 tiles. (Documented for Claude.)
2. Each tile becomes numbers: edges, colours, bits of letters. (Known in open models.)
3. Tiles share information until some stand for "thumb", "button", "caption". (Open models; matching features seen in Claude.)
4. "Button" picks up a location marker, and with labelled frames, a time marker. (Open models.)
5. The next frame does the same. Comparing the two "button" markers gives "moved right 40 pixels". (Open models; our test shows Opus 5.6 can do the end result.)
6. World knowledge fills the rest: "this is a slide-in menu". This is the strongest step, and also where a guess can pass for sight.

**A fair short answer to "does it understand?"** It builds shared concepts for things seen and things read, places them in space and order, and reasons over them. It does not experience motion, and it can produce a confident description without having used the picture.

### Gaps
- I found no Anthropic paper that traces how a current Claude model processes photos or video frames. The image evidence is from Claude 3 Sonnet (2024), and the 2025 work is on drawings written as text, not on pixels.

---

## 12. Test method

All tests marked [OUR TEST] were run once, on 2026-12-30, on Claude Opus 5.6 inside Claude Code, with random content generated on one PC. Readings were written down before the answer key was opened. Treat them as demonstrations.

- One run per test, one model, no human baseline, and the model knew that one object had moved in the dots test.
- The text sizes in the tables are font sizes. Capital height is about 72% of that.

---

# Part 9: What a video file contains, and how reading it goes wrong

How to read these notes
- Date of research: 2026-12-30. Current ffmpeg: 9.1, released 2026-11-20 ([ffmpeg.org/download](https://ffmpeg.org/download.html)).
- **[measured here]** = run on one Windows 11 PC with ffmpeg 9.1 (gyan.dev full build), Python 3.14, OpenCV 4.13.0, PyAV 19.0.1. All clips were generated locally. Every test frame carried its own number as a bar code, so "which frame did I get" is a fact, not a guess.
- **[calculated]** = plain arithmetic. **[unconfirmed]** = could not be checked against a primary source.
- Local results come from small synthetic clips. They prove that a trap exists and show its rough size. They are not averages for real social videos.

## 1. What is inside the file: containers, streams, codecs, frame types

### Takeaway
A video file is a box (container) holding separate compressed streams plus a table of times. Most frames are not pictures: they are instructions for changing earlier or later pictures. That is why "give me frame 100" is a real problem, and also why some information (cut hints, timing, motion) can be read almost for free.

### Cited Findings

**Container against codec**
- Plain explanation: MP4, MOV, MKV and WebM are envelopes. H.264, HEVC, VP9, AV1 and ProRes are the languages the picture is written in. The file extension tells you nothing certain about the codec, so always probe.
- MP4/MOV store an *edit list*: a table that maps movie time to media time, so a player can skip the start of a stream or delay it — [Apple, Edit list atom](https://developer.apple.com/documentation/quicktime-file-format/edit_list_atom.md)
- Matroska/WebM store times as whole ticks whose size is set by `TimestampScale`; the default of 1,000,000 ns makes every tick 1 ms — [RFC 9559](https://www.rfc-editor.org/rfc/rfc9559.txt)
- GIF stores one delay per picture, in hundredths of a second — [GIF89a spec](https://www.w3.org/Graphics/GIF/spec-gif89a.txt)
- Example [measured here]: a 30 fps source saved as GIF got delays of 0.03 s (20 frames) and 0.04 s (10 frames), because 1/30 s cannot be written in hundredths. 60 fps became 0.02/0.01 s. 25 and 50 fps are exact (0.04 s, 0.02 s). **Fix:** never fit a motion curve to a GIF using "frame number / 30"; use each frame's own time.

**I, P and B frames, and the group of pictures (GOP)**
- Key frames (I-frames) are complete pictures placed at intervals; the frames between them store changes only — [MDN video codec guide](https://developer.mozilla.org/en-US/docs/Web/Media/Guides/Formats/Video_codecs)
- P-frames predict from earlier frames. B-frames predict from both sides, so the decoder must receive a *later* frame first. That is why there are two clocks: DTS (when to decode) and PTS (when to show); PTS is never earlier than DTS — [FFmpeg packet.h](https://github.com/FFmpeg/FFmpeg/blob/release/9.1/libavcodec/packet.h)
- Example [measured here], first packets of a 30 fps H.264 file in file order, by the frame they show: **0, 4, 2, 1, 3, 8, 6, 5, 7**. Average sizes in that synthetic clip: I 1,440 bytes, P 229, B 196.
- **Trap:** packets read in file order are not in display order. **Fix:** sort by PTS before you treat packets as a timeline.
- A *closed* GOP can be decoded on its own. Instagram, Facebook and YouTube all ask for closed GOPs in uploads — [Instagram media reference](https://developers.facebook.com/documentation/instagram-platform/instagram-graph-api/reference/ig-user/media.md), [Facebook Reels](https://developers.facebook.com/documentation/video-api/guides/reels-publishing.md), [YouTube](https://support.google.com/youtube/answer/1722171?hl=en)
- ProRes, by contrast, is all-intra: every frame stands alone. `ffmpeg -codecs` flags it with "I" (intra-only) and does not flag H.264, HEVC, VP9 or AV1 [measured here]. Seeking in ProRes is therefore simple; files are far larger.

**Motion vectors and residuals**
- Plain explanation: a P or B frame says "copy this block from 5 pixels to the left in that other frame" (motion vector), then adds a correction (residual). The vector was chosen because it compresses well, not because it is the true motion.
- Read them with `-flags2 +export_mvs`; the docs say this works for codecs that support it — [ffmpeg codecs manual](https://ffmpeg.org/ffmpeg-codecs.html)
- Example [measured here], texture sliding exactly 5 px per frame: B-frames gave a median of **5.00 px**, P-frames gave **10.00 px**. The P-frames pointed at a frame two steps back.
- Cause: the exported `source` field gives only a direction (past or future), not how many frames away. The header itself marks this as a to-do — [motion_vector.h](https://github.com/FFmpeg/FFmpeg/blob/release/9.1/libavutil/motion_vector.h)
- Exported vectors existed for H.264 only. HEVC, VP9, AV1 and ProRes gave **0 of 30 frames** [measured here, PyAV 19.0.1]. So this shortcut fails on most TikTok HEVC and Instagram VP9/AV1 streams.
- **Fix:** use motion vectors only as a cheap hint for "is anything moving, and roughly which way". Measure real motion on decoded pixels with frame times.

**What you can read cheaply without full decoding** [measured here: 6 s, 1080x1920, 180 frames, busy PC]

| Read | Time | What it gives |
|---|---|---|
| Stream header (`ffprobe -show_streams`) | 0.09 s | codec, size, colour tags, start times |
| Every packet (`-show_entries packet=pts_time,size,flags`) | 0.09 s | exact timeline, frame sizes, key frames |
| Key frames only (`-skip_frame nokey`) | 0.22 s | a few full pictures |
| Full decode, all cores | 0.36 s | all pictures |
| Full decode, one thread | 2.92 s | all pictures |
| Full decode, every frame to PNG | 3.58 s | all pictures on disk |

- Key frames off the regular timer are a free cut hint, because encoders may insert one when the picture changes completely. Example [measured here, x264 defaults, clip with cuts at 30, 60 and 158]: key frames sat at 0, 60 and **158**. The cut at 158 is one the `scene` filter missed (section 3); the similar-looking cut at 30 was missed by both. A hint, not a detector.

**AV1 film grain is added by the decoder**
- AV1 can remove grain, send a description of it, and let the decoder draw new grain. ffmpeg can export the parameters instead of drawing it — [ffmpeg codecs manual, film_grain](https://ffmpeg.org/ffmpeg-codecs.html)
- Example [measured here]: same file, noise spread 1.34 levels with grain drawn, **0.14** without. Any "grain" measured from such a file is a computer-made look-alike.
- **Fix:** decode with `-export_side_data film_grain -c:v libdav1d` when you measure edges or motion; report grain as "synthetic" when the parameters are present.

### Inferences
- The best order of work is: header, then packets, then decode only what you need. For clips under about 90 s, simply decoding every frame once is cheap enough that seeking tricks are not worth their risk.
- A key frame that sits off the regular rhythm is a good free candidate for a cut, to be confirmed on pixels.

### Gaps
- No open primary text was read for the H.264, HEVC or AV1 bitstream standards. Frame-type statements rest on FFmpeg headers, MDN and local tests.
- Residual data was not extracted; ffmpeg has no simple option for it.

## 2. Time: rates, clocks, variable frame rate, edit lists and sound that starts at a different moment

### Takeaway
The only trustworthy time of a frame is its own presentation timestamp. "Frame number divided by fps" fails on phone footage (0.23 s wrong in our test), and picture and sound can start at different moments in ways that no error message reports.

### Cited Findings

**29.97 and 23.976**
- The true rates are fractions: 30000/1001 and 24000/1001. ffmpeg names them `ntsc` and `ntsc_film` — [fps filter manual](https://ffmpeg.org/ffmpeg-filters.html#fps-1)
- Example [calculated]: treat 29.97 as 30 and you are one whole frame out after 33.4 s, and 1.8 frames out after 60 s.
- **Fix:** store rates as two whole numbers, never as 29.97.

**Time base**
- Times are stored as whole ticks of a small unit. The same frame 1 is tick 512 of 1/15360 in one MP4, tick 1001 of 1/30000 at 29.97, and tick 33 of 1/1000 in MKV [measured here].
- Example [measured here]: 30 fps copied into MKV gives 0.000, 0.033, 0.067, 0.100. The gaps are 33, 34, 33 ms. That is rounding, not real variable rate, and it makes an exact "are all gaps equal" test fail.
- **Fix:** compare gaps with a tolerance of about one tick, and keep the raw tick number plus the time base.

**The two frame rates ffprobe prints, and why neither may be true**
- `r_frame_rate` is the lowest rate that can represent every timestamp exactly, and the source comment says it is only a guess. `avg_frame_rate` is an average — [avformat.h](https://github.com/FFmpeg/FFmpeg/blob/release/9.1/libavformat/avformat.h)
- Example [measured here]: a phone-like clip (30 fps, a 2.5 s stretch at 24 fps, one missing frame) reported `r_frame_rate=120/1` and `avg_frame_rate=598/21` (28.476). No part of it ran at either rate.

**Variable frame rate (VFR)**
- Where it comes from: iPhones can drop to 24 fps in low light by themselves (Auto FPS), for 30 fps or for both 30 and 60 fps recording — [Apple iPhone guide](https://support.apple.com/guide/iphone/change-video-recording-settings-iphc1827d32f/ios)
- Facebook asks Reels uploads for a fixed frame rate — [Facebook Reels specs](https://developers.facebook.com/documentation/video-api/guides/reels-publishing.md)
- Example [measured here], same clip, frame 100: true time 3.4167 s; "100 / fps" says 3.5117 s, which is 95 ms or about 3 frames late. Worst error over the clip: **232 ms (7 frames)**.
- `ffmpeg -vf vfrdet` reported `VFR:0.013` for that clip although 61 of 299 frames had an unusual length. It counts *changes* of length, not unusual frames [measured here; filter in the [manual](https://ffmpeg.org/ffmpeg-filters.html#vfrdet)]. **Fix:** make a histogram of the gaps between sorted PTS values.

**B-frames and edit lists: the picture can start late**
- Example [measured here]: one white frame and one click, both made at exactly 1.000 s.

| File | White frame at | Click at (normal decode) | Picture minus sound |
|---|---|---|---|
| MP4, AAC, with edit list | 1000.0 ms | 1000.0 ms | 0 |
| **MP4, AAC, no edit list** | **1066.7 ms** | **1021.3 ms** | **+45 ms** |
| MKV, AAC | 1000.0 | 1000.0 | 0 |
| WebM, Opus | 1000.0 | 1000.0 | 0 |
| MPEG-TS, AAC | 2466.7 (stream starts at 1.467 s) | 1021.3 after audio start at 1.445 s | 0 once both starts are added |

- Why it matters: YouTube asks for no edit lists and warns of wrong processing otherwise ([YouTube](https://support.google.com/youtube/answer/1722171?hl=en)); Instagram also asks for none ([Instagram](https://developers.facebook.com/documentation/instagram-platform/instagram-graph-api/reference/ig-user/media.md)). Files prepared for upload may therefore carry this small shift.
- `-ignore_editlist 1` moves the click from 1000.0 to 1021.3 ms [measured here]. By default ffmpeg follows the edit list; `advanced_editlist` is deprecated and does nothing — [ffmpeg formats manual](https://ffmpeg.org/ffmpeg-formats.html)
- Cutting with `ffmpeg -ss ... -c copy` can leave an empty edit at the start of the picture track. A Firefox report says such files play the picture about 1.24 s ahead of the sound there, while Chrome is right. The same report shows browsers disagreeing between normal playback and streamed (MSE) playback — [Mozilla bug 2056945](https://bugzilla.mozilla.org/show_bug.cgi?id=2056945) (status: unconfirmed)
- **Fix:** never prepare a reference clip with stream copy. Re-encode the cut, or keep the original and store the time range.

**Encoder delay (audio priming)**
- Plain explanation: AAC, MP3 and Opus need a run-up. The encoder adds some silent samples at the start that must be thrown away on playback.
- Amounts found by ffprobe `initial_padding` [measured here]: ffmpeg AAC 1024 samples (21.3 ms at 48 kHz), Opus 312 (6.5 ms), LAME MP3 1105 (23.0 ms).
- Apple's old convention assumed 2112 samples, which is 44 ms at 48 kHz [calculated] — [Apple](https://developer.apple.com/documentation/quicktime-file-format/historical_solution_implicit_encoder_delay.md)
- Matroska stores it as `CodecDelay`, to be subtracted from each timestamp — [RFC 9559](https://www.rfc-editor.org/rfc/rfc9559.txt). Ogg Opus calls it *pre-skip* — [RFC 7845](https://www.rfc-editor.org/rfc/rfc7845.txt)
- Firefox once ignored it and played AAC files 1024 samples too long; fixed — [Mozilla bug 1703812](https://bugzilla.mozilla.org/show_bug.cgi?id=1703812)

**The silent gap that disappears**
- WAV files have no timestamps. If the sound starts late in the video, a plain extraction drops the gap.
- Example [measured here]: sound delayed by 0.5 s, click truly at 1500 ms. Plain extraction put it at **1021 ms**. With `-af aresample=async=1:first_pts=0` it was at **1500 ms**.
- **Fix:** `ffmpeg -i in.mp4 -map 0:a:0 -af aresample=async=1:first_pts=0 -c:a pcm_f32le out.wav`. Time zero is then the start of the *file*, so subtract `format.start_time` from the picture times too.

**Hidden repeated frames**
- A 24 fps edit exported at 30 fps repeats one frame in five. In our test the frame-to-frame change fell close to zero every fifth frame, and `mpdecimate` reduced 375 frames to exactly 300 [measured here; [mpdecimate](https://ffmpeg.org/ffmpeg-filters.html#mpdecimate)].
- Why it matters: a motion curve measured on that clip shows a false stop six times a second.
- **Fix:** find near-zero steps, look for a regular rhythm, and recover the true 24 fps timeline before fitting easing.

### Inferences
- Report a cut as three values: display index, PTS tick with time base, and seconds. Any later tool can then rebuild the exact moment.
- Sync findings finer than about one video frame (33 ms) should be stated only when the file has an edit list or a declared codec delay; otherwise 20 to 45 ms may come from the file itself.

### Gaps
- Apple's appendix on explicit AAC delay refused our connection, so it was not read.
- How often real Instagram, TikTok or YouTube downloads lack edit lists is unknown. No platform media was downloaded.

## 3. Seeking and extraction: getting the frame you asked for

### Takeaway
Three habits cause most errors: rounding a time upwards to three decimals, sampling with `fps=1`, and letting ffmpeg invent frames when it writes images. For exact work, decode everything once, name each image by its timestamp, and look frames up in that table. Many commands found online stopped working in ffmpeg 9.0.

### Cited Findings

**How seeking works**
- `-ss` before `-i` jumps to the key frame before the time, then decodes and throws away frames up to it. This accurate mode is on by default when re-encoding. With `-c copy` or `-noaccurate_seek` the extra part is kept — [ffmpeg manual, -ss](https://ffmpeg.org/ffmpeg.html#Main-options)
- So for re-encoding or image output, `-ss` before `-i` is both fast and accurate today. In our tests it matched `-ss` after `-i` at every time tried [measured here].

**The rounding trap (off by one)**
- Rule seen in the tests: you get the first frame whose time is *at or after* the requested time. Round up by a hair and you get the next frame.
- Example [measured here]: frame 100 at 30 fps is at 3.33333 s. `-ss 3.333` gives frame 100. `-ss 3.334` gives frame **101**.

| Time written as | 30 fps, wrong frame | 29.97 fps, wrong frame |
|---|---|---|
| 2 decimals | 14 of 43 | 21 of 43 |
| 3 decimals | 14 of 43 | 22 of 43 |
| 6 decimals | 0 of 43 | 0 of 43 |
| any of these, minus half a frame | 0 of 43 | 0 of 43 |

- **Fix:** ask for `(time of the frame) - (half a frame)`. Example: `ffmpeg -ss 3.316667 -i in.mp4 -frames:v 1 out.png` for frame 100.

**Exact choice by number**
- `ffmpeg -i in.mp4 -vf "select=eq(n\,100)" -frames:v 1 out.png` returned the right frame on constant and variable clips [measured here]. It decodes from the start. `n` counts from 0.
- On the variable clip, frame 160 found through `160 / average fps` was really frame **154**; through `160 / 30` it was frame **146** [measured here].

**How the `fps` filter picks frames, and why `fps=1` is half a second late**
- The filter converts each time to the output clock with *round to nearest*, then outputs the last frame that lands on each tick — [fps manual](https://ffmpeg.org/ffmpeg-filters.html#fps-1), [vf_fps.c](https://github.com/FFmpeg/FFmpeg/blob/release/9.1/libavfilter/vf_fps.c)
- Result on a 30 fps clip [measured here]:

| Filter | Source frames chosen | Meaning |
|---|---|---|
| `fps=1` | 14, 44, 74, 104 | image "0 s" really shows 0.47 s |
| `fps=1:round=down` | 29, 59, 89 | nearly a second late |
| **`fps=1:round=up`** | **0, 30, 60, 90** | the exact second |
| `fps=2` | 7, 22, 37, 52 | 0.23 s late |
| `fps=10` | 1, 4, 7, 10 | one frame late |
| `select='not(mod(n,30))'` | 0, 30, 60, 90 | exact, constant rate only |

- `fps=1:start_time=0` did not help: it still chose 14, 44, 74 [measured here].
- Why it matters: if an agent tells a model "this is second 5" from `fps=1` images, the picture is from about 5.47 s. Speech and picture then look out of step.
- **Fix:** use `fps=N:round=up`, or `select='isnan(prev_selected_t)+gte(t-prev_selected_t,1)'`, and pass each image's true time to the model.

**Frames that ffmpeg invents**
- When the output format does not declare variable rate, ffmpeg's automatic mode chooses constant rate, which repeats and drops frames — [ffmpeg manual, -fps_mode](https://ffmpeg.org/ffmpeg.html#Advanced-Video-options), [ffmpeg_mux_init.c](https://github.com/FFmpeg/FFmpeg/blob/release/9.1/fftools/ffmpeg_mux_init.c)
- Example [measured here], variable clip with 299 real frames, plain `ffmpeg -i in.mp4 %04d.png`: **1,260 images, 961 of them duplicates**, because it used 120 fps.
- With `-fps_mode passthrough`: 299 images. With `fps=30`: 315, of which 16 were duplicates.
- **Fix, the recommended master command** (checked here; file names are the PTS ticks):
  `ffmpeg -i in.mp4 -map 0:v:0 -fps_mode passthrough -enc_time_base demux -frame_pts 1 frames/%d.png`
- Without `-enc_time_base demux`, the names came out in a different unit (360 instead of 1800 for the same frame) [measured here].

**Scene detection: exactly what `scene` measures**
- `select='gt(scene,0.4)'` compares average brightness change between two neighbouring frames. For normal video it uses brightness only, not colour. The score is the smaller of "change now" and "change now minus the previous change" — [f_select.c](https://github.com/FFmpeg/FFmpeg/blob/release/9.1/libavfilter/f_select.c)
- The manual suggests 0.3 to 0.5 for `select` and 8 to 14 (default 10) for `scdet` — [select](https://ffmpeg.org/ffmpeg-filters.html#select_002c-aselect), [scdet](https://ffmpeg.org/ffmpeg-filters.html#scdet-1)
- The two scales differ: `select` divides by 100 on a 0 to 255 scale, `scdet` gives percent of full range. So `scdet` 10 equals about `scene` **0.256** [calculated from both source files, confirmed here: 9.88 against 0.253].
- What it missed on a clip with known edits [measured here]:

| Event | `scene` | `scdet` | Found at 0.4 / 10? |
|---|---|---|---|
| Cut, very different brightness | 0.945 | 36.9 | yes |
| **Cut, similar brightness** | **0.253** | **9.88** | **no** |
| **15-frame dissolve** | 0.078 at most | 3.05 | **no** |
| **Cut straight after a fast pan** | **0.069** | 2.71 | **no** |
| One-frame white flash | 1.000 | 61.5 | false cut |

- The pan case fails because the previous change is subtracted. The time it reports is the first frame of the new shot.
- **Fix:** collect candidates at a low threshold (about 0.08), then confirm each by comparing frames a few steps apart on both sides, in colour. Treat dissolves as a separate search over 5 to 30 frames.

**Options removed or changed (check any script written before mid-2026)**

| Old | Status | Use now |
|---|---|---|
| `-vsync 0`, `-vsync vfr` | **Gone in 9.0.** Stops with "Unrecognized option" [measured here]. Deprecated since 2022 — [commit](https://github.com/FFmpeg/FFmpeg/commit/927ffd0930fa3f7a948d4ed30c67bd518f9549ce) | `-fps_mode passthrough` or `vfr` |
| `-filter_complex_script`, `-filter_script` | Gone in 9.0; still in [8.1](https://github.com/FFmpeg/FFmpeg/blob/release/8.1/fftools/ffmpeg_opt.c), absent from [9.0](https://github.com/FFmpeg/FFmpeg/blob/release/9.0/fftools/ffmpeg_opt.c) | `-/filter_complex file.txt` [runs in 9.1, measured here] |
| `-fps_mode drop`, `-top`, `-qphist` | Gone in 9.0 (same two files) | none needed |
| `scale2ref` | Deprecated since 7.1 — [Changelog](https://github.com/FFmpeg/FFmpeg/blob/release/9.1/Changelog) | `scale` with a second input |
| `flags=lanczos` in the scaler | Works, now marked deprecated — [scaler manual](https://ffmpeg.org/ffmpeg-scaler.html) | `scaler=lanczos` |
| ffprobe `pkt_pts_time`, `pkt_duration_time`, `coded_picture_number` | **Silently print nothing** [measured here] | `pts_time`, `duration_time` |

### Inferences
- An agent should build one table per video: display index, PTS tick, seconds, duration, picture type, image path. Every later claim should point to a row in it.
- A script that hides ffmpeg's error text will turn a removed option into "no frames found". Always check the exit code and count the frames.

### Gaps
- Only ffmpeg 9.1 was run. Behaviour under 8.x was read from source, not tested.

## 4. Picture correctness: colour, brightness, HDR, shape and image files

### Takeaway
Frames can be the right frames and still have wrong colours. The biggest silent errors found: OpenCV on Windows used the wrong colour formula on correctly labelled HD video, untagged HD video decodes with the old SD formula by default, and HDR phone video read as ordinary video turns grey and dull.

### Cited Findings

**Colour matrix: BT.601, BT.709, BT.2020**
- Plain explanation: video stores brightness plus two colour-difference channels. To get RGB back you need the same recipe that was used to make them. SD, HD and HDR use different recipes.
- Brightness weights for red, green, blue: BT.601 0.299 / 0.587 / 0.114 ([BT.601](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.601-7-201103-I!!PDF-E.pdf)); BT.709 0.2126 / 0.7152 / 0.0722 ([BT.709](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf)); BT.2020 0.2627 / 0.6780 / 0.0593 ([BT.2020](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I!!PDF-E.pdf))
- Example [measured here], original patches encoded as BT.709:

| Reader | Red (220,40,40) | Green (40,200,60) | Skin (224,172,140) |
|---|---|---|---|
| ffmpeg 9.1, tagged | 219,38,39 | 39,199,60 | 223,171,139 |
| PyAV 19, tagged | 219,38,39 | 39,199,60 | 223,171,139 |
| **OpenCV 4.13 Windows, tagged** | **204,20,41** | **52,225,65** | **218,167,141** |
| **ffmpeg and PyAV, untagged** | **204,20,41** | **52,225,65** | **218,167,141** |

- Greys and white stay right, so a quick look does not reveal it. Brand colours come out up to 25 levels wrong.
- Cause for untagged files: ffmpeg's scaler defaults to BT.601 whatever the picture size — [swscale.h](https://github.com/FFmpeg/FFmpeg/blob/release/9.1/libswscale/swscale.h). Confirmed at 1080x1920 [measured here]. YouTube makes the opposite assumption and treats untagged uploads as BT.709 — [YouTube](https://support.google.com/youtube/answer/1722171?hl=en)
- Cause for OpenCV: the Windows wheel tested reports an FFmpeg 4.4-era library (avcodec 58.134, swscale 5.9) and goes through an older conversion path. Newer OpenCV source uses a different path when built against newer FFmpeg — [cap_ffmpeg_impl.hpp](https://github.com/opencv/opencv/blob/4.x/modules/videoio/src/cap_ffmpeg_impl.hpp)
- **Fix:** read `color_space` and `color_range` first. If unknown and the short side is 720 or more, force it: `-vf scale=in_color_matrix=bt709:in_range=tv`. Do not read colours through OpenCV's `VideoCapture`.

**Limited against full range**
- In 8-bit BT.709 video black is 16 and white is 235 — [BT.709](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf). Full range uses 0 to 255.
- Example [calculated]: full-range video read as limited turns 200 into 214, and everything under 16 or over 235 is lost. The opposite mistake turns black into 16 and white into 235, so the picture looks washed out.
- YouTube converts full range to limited — [YouTube](https://support.google.com/youtube/answer/1722171?hl=en)

**Chroma subsampling (4:2:0)**
- Plain explanation: brightness is kept for every pixel, colour only once per 2x2 block. Platforms require it ([Instagram](https://developers.facebook.com/documentation/instagram-platform/instagram-graph-api/reference/ig-user/media.md)).
- Example [measured here], 28 px text on blue with **no compression at all**, only 4:2:0: red text dropped to **24.9 dB** and white text to 33.2 dB, against about 53 dB for 4:4:4. Higher is better.
- **Fix:** read the shape of thin coloured text from brightness. Take its colour from the middle of a thick stroke, never from an edge.

**HDR (HLG, PQ, Dolby Vision)**
- iPhone HDR is Dolby Vision profile 8.4, which means HEVC with a base picture that ordinary HLG players can show — [Meta engineering](https://engineering.fb.com/2025/11/17/ios/enhancing-hdr-on-instagram-for-ios-with-dolby-vision/)
- In HDR, normal white is meant to sit at 203 nits, which is 75% of the HLG signal or 58% of PQ; the rest is for highlights — [BT.2408](https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2408-7-2023-PDF-E.pdf)
- Example [measured here], an HLG clip built from the standard's formula:

| Method | White (255) | Green (40,200,60) | Highlight detail |
|---|---|---|---|
| **Read as normal video** | **189** | **100,154,61** | kept |
| `scale` to BT.709 (clips) | 254 | 38,183,56 | lost |
| `scale` with `intent=perceptual` | 173 | 57,147,51 | kept |
| `zscale` + `tonemap=hable`, npl 100 | 193 | 1,156,21 | kept |
| `zscale` + `tonemap=mobius`, npl 203 | 215 | 0,181,24 | kept |
| `libplacebo`, bt.2390 | 231 | 63,178,60 | kept |

- There is no single correct answer: tone mapping is a choice. Meta calls its quality metrics an open problem and tuned the Hable curve for its own SDR versions — [Meta engineering 2023](https://engineering.fb.com/2023/07/17/video-engineering/hdr-video-reels-meta/)
- Known bug: OpenCV from 4.13 with newer FFmpeg clipped HDR highlights (64 of 256 grey steps became 255). Fixed for 4.15 — [issue 30955](https://github.com/opencv/opencv/issues/30955), [fix](https://github.com/opencv/opencv/pull/31069)
- TorchCodec squeezes 10-bit into 8-bit by default and its page does not mention tone mapping — [TorchCodec HDR](https://meta-pytorch.org/torchcodec/stable/generated_examples/decoding/hdr_decoding.html)
- **Fix for viewing** (runs in 9.1): `-vf "scale=out_primaries=bt709:out_transfer=bt709:out_color_matrix=bt709,format=yuv420p"` for colours below white; add `:intent=perceptual` when highlights matter. **Fix for reporting colours:** say which method was used, and prefer the platform's own SDR version as the reference.

**10-bit and gradients**
- 8 bits give 256 steps per channel. Slow gradients then show visible bands — [MDN](https://developer.mozilla.org/en-US/docs/Web/Media/Guides/Formats/Video_codecs)
- **Fix:** keep 10-bit sources in 16-bit PNG or float while measuring.

**Gamma**
- Pixel values are not amounts of light. BT.709 defines the curve between them ([BT.709](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I!!PDF-E.pdf)). Example [calculated, simple 2.2 curve]: a 50% dissolve from black to white measured in light reads about 186, not 128. **Fix:** test opacity curves both on pixel values and on linear light, and keep whichever is smooth. Most editors blend pixel values [unconfirmed].

**Rotation**
- Phones often store a sideways picture plus a rotation tag. ffmpeg turns it by default; `-noautorotate` stops that — [ffmpeg manual](https://ffmpeg.org/ffmpeg.html#Video-Options)
- Example [measured here], stored 960x540 with a 90 degree tag: ffmpeg gave 540x960, OpenCV gave 540x960, **PyAV gave 960x540** with `frame.rotation = -90`. ffprobe's `width,height` are the stored ones.
- **Fix:** in PyAV, apply `frame.rotation` yourself.

**Sample aspect ratio (SAR)**
- Pixels can be non-square. Example [measured here]: 720x1920 with SAR 3:2 should show as 1080x1920. ffmpeg's PNG and OpenCV both returned a squeezed **720x1920**.
- **Fix:** `-vf "scale=iw*sar:ih,setsar=1"`.

**Interlacing**
- Old broadcast footage weaves two moments into one frame, which shows as comb teeth on moving edges. `idet` found it in all 60 test frames [measured here; [idet](https://ffmpeg.org/ffmpeg-filters.html#idet)].
- YouTube says to deinterlace before uploading — [YouTube](https://support.google.com/youtube/answer/1722171?hl=en). **Fix:** `-vf bwdif=mode=send_field` gives one picture per field, so both moments are kept (60 per second) [runs in 9.1; result not inspected].

**Shrinking pictures for a model**
- Example [measured here], thin text shrunk 3 times, compared with an exact average (higher is better): OpenCV default linear 25.1 dB, OpenCV nearest 17.5, Pillow bicubic 35.2, ffmpeg bicubic 34.5, ffmpeg area **43.0**. The reference is itself an area average, so area is favoured; the useful result is that OpenCV's default is about 10 dB worse than ordinary bicubic elsewhere, because it skips pixels.
- **Fix:** `cv2.INTER_AREA`, Pillow `LANCZOS`/`BICUBIC`, or ffmpeg `scale`. Crop to the text at full size instead of shrinking the whole frame.

**JPEG against PNG** [measured here, 1080x1920 graphic with thin text]

| File | Size | Red text quality |
|---|---|---|
| PNG | 162 KB | exact |
| JPEG `-q:v 2` | 295 KB | 41.0 dB |
| JPEG `-q:v 5` | 195 KB | 34.8 dB |
| JPEG `-q:v 10` | 134 KB | 30.6 dB |

- For flat graphics PNG was both exact and smaller. For camera footage PNG is normally much larger.
- **Fix:** measure from PNG or raw arrays only. For images sent to a model, use PNG for text and graphics, and JPEG `-q:v 2` for footage.

### Inferences
- Colour values taken from a platform download are the platform's colours after conversion, not the creator's. Report a small range, not a single exact code.

### Gaps
- Whether OpenCV 5.1 on Windows fixes the BT.709 error was not tested (nothing was installed).
- The HDR table rests on one synthetic clip and a simplified light model. The ranking may differ on real iPhone footage.
- Dolby Vision's own metadata was not tested.

## 5. What platforms do to uploads, and what compression damages

### Takeaway
A downloaded Reel, TikTok or Short is a re-encoded copy, one of many made at different qualities, sometimes with a watermark or with the music removed. Position and cut timing survive well. Grain, soft gradients and exact slow motion do not.

### Cited Findings

**Documented upload limits**

| | Instagram Reels (API) | Facebook Reels (API) | YouTube | TikTok |
|---|---|---|---|---|
| Container | MP4/MOV, no edit lists | MP4 | MP4, no edit lists | MP4, MOV, WebM * |
| Video | H.264/HEVC, 4:2:0, closed GOP | H.264, H.265, also VP9, AV1 | H.264, 4:2:0, closed GOP | * |
| Rate | 23–60 fps | 24–60, fixed | same as recorded | 23–60 * |
| Size | max 1920 px wide, 9:16 advised | 1080x1920 advised, min 540x960 | any | min 360 px side * |
| Video bitrate | max 25 Mb/s | – | 1080p SDR: 8 Mb/s, 12 at high rates | – |
| Audio | AAC, max 48 kHz, 128 kb/s | AAC-LC 48 kHz, 128 kb/s+ | AAC-LC/Opus, 48 kHz, 384 kb/s stereo | – |
| Length | 3 s to 15 min | 3 to 90 s | Shorts up to 3 min | 3 to 600 s * |

- Sources: [Instagram](https://developers.facebook.com/documentation/instagram-platform/instagram-graph-api/reference/ig-user/media.md), [Facebook](https://developers.facebook.com/documentation/video-api/guides/reels-publishing.md), [YouTube encoding](https://support.google.com/youtube/answer/1722171?hl=en), [YouTube Shorts length](https://support.google.com/youtube/answer/15424877?hl=en). \* TikTok values come from a third-party tool's guide, because TikTok's own site could not be reached: [Ayrshare](https://www.ayrshare.com/docs/media-guidelines/tiktok.md) [unconfirmed]
- These are limits for uploads. They do not describe what viewers receive.

**What viewers receive**
- *Instagram/Facebook:* each upload becomes many versions. Meta gave an example of seven sizes times five quality settings, 35 test encodes, for one 1080p video, and picks from them. Better codecs are used once a video is expected to be watched a lot — [Meta AV1 post, 2023](https://engineering.fb.com/2023/02/21/video-engineering/av1-codec-facebook-instagram-reels/)
- For HDR uploads Meta makes an SDR version, a VP9 version for most players, and an AV1 version for the most popular videos — [Meta, Nov 2025](https://engineering.fb.com/2025/11/17/ios/enhancing-hdr-on-instagram-for-ios-with-dolby-vision/)
- Instagram's head said in 2024 that videos left unwatched for a long time move to a lower quality version — [TechCrunch](https://techcrunch.com/2024/10/27/instagram-is-lowering-video-quality-for-unpopular-videos/)
- *TikTok:* an open-source client's code shows H.264, HEVC (called `bytevc1`) and a private codec it treats as H.266 (`bytevc2`) that normal tools cannot play. Each version has its own size, bitrate and fps, and the "download" version may carry a watermark while the "play" version is listed separately — [yt-dlp tiktok.py](https://github.com/yt-dlp/yt-dlp/blob/master/yt_dlp/extractor/tiktok.py) (evidence from code, not a TikTok statement)
- *YouTube:* standardises colour labels, converts unsupported colour to 8-bit BT.709, converts full range to limited — [YouTube](https://support.google.com/youtube/answer/1722171?hl=en)

**Watermarks and missing music**
- Reels downloaded in the app carry an Instagram mark and the account name. If the Reel uses licensed music, the download has **no sound** — [TechCrunch](https://techcrunch.com/?p=2633266), [Engadget](https://www.engadget.com/instagram-makes-public-reels-downloadable-for-everyone-120638475.html)
- YouTube has added a logo to downloaded Shorts since August 2022 — same TechCrunch article
- **Fix:** check for a silent or missing audio stream before reporting "no music". Mask areas that never change across cuts before measuring motion or colour.

**Loudness**
- *Meta* leaves the audio untouched and sends loudness data for the app to apply while playing (xHE-AAC on targeted Instagram surfaces such as Reels) — [Meta audio post, 2023](https://engineering.fb.com/2023/04/11/video-engineering/high-quality-audio-xhe-aac-codec-meta/)
- *YouTube* turns loud videos down on playback and does not turn quiet ones up, according to a mastering engineer reading its stats panel — [Production Advice](https://productionadvice.co.uk/stats-for-nerds/) (older, third party). Its official page documents *Stable volume*, on by default, not for all videos, and off for official music videos — [YouTube Help](https://support.google.com/youtube/answer/14106294?hl=en)
- *TikTok:* no official target found. The often repeated "-14 LUFS for all platforms" is [unconfirmed].
- **Fix:** measure the file with `ffmpeg -i in.mp4 -af ebur128=peak=true -f null -` and report that as the *file's* loudness, not what people hear. Judge the mix by differences inside the clip.

**What compression does** [measured here: 1080x1920, 2 s, x264 veryfast, disc on an ease-out slide, thin 44 px text, grain, gradient]

| Quality | Position error, worst | Speed error, worst (px/frame) | Grain left (source 3.01) | Grey steps in a soft gradient (source 22) |
|---|---|---|---|---|
| Source | 0.02 px | 0.04 | 3.01 | 22 |
| CRF 18 | 0.07 | 0.09 | 1.96 | 16 |
| CRF 23 | 0.10 | 0.09 | 0.72 | 11 |
| CRF 28 | 0.14 | 0.16 | 0.38 | 8 |
| CRF 34 | 0.30 | 0.27 | 0.40 | 8 |
| CRF 40 | 0.73 | 0.83 | 1.82 (block noise) | 8 |

- CRF is x264's quality dial: higher means more compression. The background was still, so its bitrates are not typical.
- Reading it: the path of a large object is good to a fraction of a pixel at normal quality. Speed near the slow end of an ease is not: when the true speed is under 0.5 px per frame, a 0.3 px error changes the curve's shape.
- **Fix:** fit one smooth curve through all positions instead of differencing neighbours, and give the curve's end the largest uncertainty.
- Names for the damage: ringing and mosquito noise around sharp edges and text, blocking, banding in gradients — [MDN](https://developer.mozilla.org/en-US/docs/Web/Media/Guides/Formats/Video_codecs)
- Scale of the squeeze [calculated]: raw 1080x1920 4:2:0 at 30 fps is 746 Mb/s. At 3 Mb/s, 99.6% is thrown away.

### Inferences
- If grain matters, a platform copy cannot tell you how much the creator used. Ask for the original.
- Fetch the highest-bitrate version, and record its codec, size and bitrate with every result.

### Gaps
- TikTok's and Instagram's consumer help pages did not load, so app-side limits and rules are not confirmed first-hand.
- No measured bitrates for real downloads: nothing was downloaded.

## 6. Audio in the file

### Takeaway
Keep the original rate and both channels for music and timing. Make a separate 16 kHz mono copy only for speech recognition. That copy removes most of the sound of cymbals and can remove a whole stereo effect.

### Cited Findings
- **Sample rate:** 48 kHz means 48,000 values a second. At 30 fps that is 1,600 samples per frame; one AAC packet is 1,024 samples, or 21.3 ms [calculated]. Platforms ask for 48 kHz ([Facebook](https://developers.facebook.com/documentation/video-api/guides/reels-publishing.md), [YouTube](https://support.google.com/youtube/answer/1722171?hl=en)).
- Opus always works at 48 kHz inside; the "input sample rate" in its header is information only, not the rate to play at — [RFC 7845](https://www.rfc-editor.org/rfc/rfc7845.txt)
- **What 16 kHz loses:** a 16 kHz file can hold sound only up to 8 kHz. Through 48 → 16 → 48 kHz [measured here]: 6 kHz unchanged, 7.5 kHz −4.2 dB, 7.9 kHz −11.3 dB, 9 kHz −61.6 dB. Hi-hat-like noise from 5 kHz up lost 8.9 dB. A click kept its position exactly (500.0 ms).
- So onset times survive 16 kHz, but hats, shakers, "air" and risers fade or vanish, and drum labels suffer.
- **Phase cancellation in mono** [measured here, 440 Hz tone at −9.0 dB per channel]:

| Stereo content | `-ac 1` | Left channel only |
|---|---|---|
| Same in both | −6.0 dB | −9.0 dB |
| **Opposite polarity** | **silence** | −9.0 dB |
| Left only | −12.0 dB | −9.0 dB |
| **Right late by 1.14 ms** | **−92 dB (silence)** | −9.0 dB |

- Plain explanation: when one channel pushes while the other pulls, adding them gives nothing. Wide synths and stereo effects can disappear.
- With float output `-ac 1` also raised identical channels by 3 dB, so loud music can pass full scale [measured here].
- **Fix:** compare left, right, mid and side levels first. If mono is more than about 6 dB below the louder channel, analyse one channel: `-af "pan=mono|c0=c0"`.
- **AAC loses the top end:** white noise in, highest strong band out: 14.3 kHz at 32 kb/s, 16.6 kHz at 64 kb/s, 21.1 kHz at 128 kb/s, mono [measured here, ffmpeg 9.1's encoder, which was reworked in 9.1 per the [Changelog](https://github.com/FFmpeg/FFmpeg/blob/release/9.1/Changelog)].
- **Reader trap:** librosa 1.0.0 could not open the MP4 directly here (libsndfile: format not recognised) [measured here]. Extract WAV with ffmpeg first.

### Inferences
- Make two files per video: `music.wav` (original rate, stereo, float) and `speech.wav` (16 kHz mono), both from the gap-safe command in section 2.

### Gaps
- Echo before sharp hits in low-bitrate AAC, which can move a detected onset, was not measured.

## 7. Libraries for reading frames

### Takeaway
ffmpeg's command line is the reference. PyAV is the best Python choice for exact timestamps; TorchCodec is the best for model training; OpenCV is unsafe for variable rate and colour; decord is stale. In JavaScript, WebCodecs with Mediabunny is frame-accurate, and an HTML `<video>` element is not. Several "MIT/BSD" packages ship GPL code inside.

### Cited Findings

| Library | Finds the right frame? | Upkeep (latest) | Licence | Windows |
|---|---|---|---|---|
| ffmpeg CLI | yes, with the fixes above | 9.1, Nov 2026 | LGPL or GPL by build | yes |
| [PyAV](https://github.com/PyAV-Org/PyAV) | yes, by PTS, if you decode forward | 19.1.0, 12 Dec 2026 | BSD code; wheels include x264/x265 | yes |
| [TorchCodec](https://github.com/meta-pytorch/torchcodec) | yes, `exact` mode is the default | 1.0.0, 2 Dec 2026 | BSD-3, brings no FFmpeg | yes |
| [OpenCV](https://github.com/opencv/opencv-python) | constant rate only | 5.1.0.95, 17 Nov 2026 | Apache-2.0, LGPL FFmpeg inside | yes |
| [decord](https://github.com/dmlc/decord) | not tested | last code Jul 2024, PyPI Jun 2021 | Apache-2.0 | old wheel |
| [Mediabunny](https://github.com/Vanilagy/mediabunny) | yes, by time | 1.66.8, 15 Dec 2026 | MPL-2.0 | browser |
| [node-av](https://github.com/seydx/node-av) | FFmpeg API | 7.1.0, 14 Nov 2026 | MIT code, **GPL FFmpeg**; LGPL variant exists | x64, ARM64 |
| [fluent-ffmpeg](https://github.com/fluent-ffmpeg/node-fluent-ffmpeg) | wrapper | **archived** 2025 | MIT | – |
| [ffmpeg-static](https://github.com/eugeneware/ffmpeg-static) | binary only | Mar 2026 | **GPL-3.0** | yes |
| HTML `<video>` | **no** | – | – | – |

**OpenCV**
- Seeking by frame number is computed as time × average fps, so it breaks when the rate varies — [source](https://github.com/opencv/opencv/blob/4.x/modules/videoio/src/cap_ffmpeg_impl.hpp)
- Example [measured here]: constant clips, 0 of 43 wrong. Variable clip, `CAP_PROP_POS_FRAMES`: **32 of 43 wrong** (asked 77, got 80). `CAP_PROP_POS_MSEC`, even with the true time: **38 of 43 wrong**.
- `CAP_PROP_POS_MSEC` read *after* `read()` gave the true time of that frame on every clip. Read *before* `read()` it gives the previous frame's time [measured here]. It counts from the stream start, so it hides a start offset (source above).
- A bug with negative DTS values that made seeks land one frame off or fail was fixed in 4.13 — [issue 27819](https://github.com/opencv/opencv/issues/27819)
- **Fix:** read from start to end only, and take the time after each `read()`.

**PyAV**
- `seek()` goes to a key frame near the time, not to your frame — [PyAV docs](https://pyav.org/docs/stable/api/container.html). Example [measured here]: asking for frame 259 landed on 250; decoding forward until `frame.pts >= target` gave 259 every time, on variable clips too.
- PTS is not shifted to zero: a file can start at 0.067 s or 1.467 s (section 2). Rotation is not applied (section 4).

**TorchCodec**
- `exact` scans the file first so frame *i* is really frame *i*; `approximate` skips the scan and may be off. In their test, opening a 20-minute video took 77 ms against 8 ms — [TorchCodec docs](https://meta-pytorch.org/torchcodec/stable/generated_examples/decoding/approximate_mode.html). **Fix:** leave it on `exact`.
- Works with FFmpeg 4 to 9, which you install yourself — [README](https://github.com/meta-pytorch/torchcodec)

**decord**
- Open issues and pull requests ask for FFmpeg 5 to 8 support — [issues](https://github.com/dmlc/decord/issues). A separate package, [decord2](https://pypi.org/project/decord2/), is newer (3.4.0, May 2026); not tested.

**Browser**
- The `<video>` element does not promise frame-accurate seeking; `mediaTime` from `requestVideoFrameCallback` is the value to use for identifying a frame, and the callback can be one screen refresh late — [web.dev](https://web.dev/articles/requestvideoframecallback-rvfc)
- WebCodecs gives frames in display order with timestamps in whole microseconds, and colour detection is "best effort" that you can override — [WebCodecs](https://www.w3.org/TR/webcodecs/). It decodes only: you need a separate reader for the file.
- Mediabunny's `getSample(t)` returns the last frame at or before `t`, the opposite rule from ffmpeg's `-ss` — [Mediabunny docs](https://mediabunny.dev/guide/media-sinks). **Fix:** ask for the middle of the frame (time plus half a frame) and check the returned timestamp.
- It uses only the first entry of a multi-part edit list, with a warning — [source](https://github.com/Vanilagy/mediabunny/blob/main/src/isobmff/isobmff-demuxer.ts), [issue 494](https://github.com/Vanilagy/mediabunny/issues/494)
- Codec support depends on the browser — [Mediabunny formats](https://mediabunny.dev/guide/supported-formats-and-codecs)

**Licences for a commercial product (not legal advice)**
- FFmpeg can be used under LGPL if built without GPL parts, linked properly and credited. Its checklist names libx264 as the part to avoid — [FFmpeg legal](https://ffmpeg.org/legal.html)
- The gyan.dev full Windows build on this PC was made with `--enable-gpl` and libx264 [measured here], so shipping that binary brings GPL duties.
- **PyAV wheels:** they bundle x264 and x265. The build moves both off FFmpeg's GPL list, so the library calls itself LGPL — [patch](https://github.com/PyAV-Org/pyav-ffmpeg/blob/main/patches/ffmpeg.patch), confirmed locally. In a public thread the maintainers point to a "commercial exception" and tell redistributors to ask the x265 owners — [issue 2270](https://github.com/PyAV-Org/PyAV/issues/2270). **Fix:** fine on your own server; to ship it inside a closed app, build PyAV against an LGPL FFmpeg.
- **`node-av` and `@mediabunny/server`:** node-av links a GPL FFmpeg by default and offers `node-av-lgpl` — [node-av README](https://github.com/seydx/node-av). `@mediabunny/server` depends on plain `node-av` — [npm registry entry](https://registry.npmjs.org/@mediabunny/server/latest). **Fix:** use the LGPL variant in anything you distribute.
- **Patents are separate from copyright licences.** H.264: Via LA lists the first 100,000 encoder/decoder units a year free, then $0.20, then $0.10 above 5 million — [Via LA](https://www.via-la.com/licensing-2/avc-h-264/). From 2026, new streaming licensees face tiers of $100,000 to $4.5 million a year; existing licensees keep old terms — [Streaming Media](https://www.streamingmedia.com/Articles/News/Online-Video-News/H.264-Streaming-Fees-What-Changed-Whos-Affected-and-What-It-Means-173935.aspx)
- H.264 patents have not all expired. A community list gives 2031-05-22 for the last US one and 2025 for Europe — [Meta-Wiki](https://meta.wikimedia.org/wiki/Have_the_patents_for_H.264_MPEG-4_AVC_expired_yet%3F) (not a legal source)
- HEVC has its own pool ([Access Advance](https://accessadvance.com/licensing-programs/hevc-advance/)). AV1 was designed to be royalty-free ([Meta](https://engineering.fb.com/2023/02/21/video-engineering/av1-codec-facebook-instagram-reels/)), but a pool now asks content royalties on AVC, HEVC, VP9, VVC and AV1 (Streaming Media, above).

### Inferences
- Using the decoder already in the browser or operating system usually avoids shipping one yourself. A lawyer should confirm for each platform.
- Pick one reader for all measurements. Mixing them mixes two frame rules ("at or after" and "at or before") and two colour results.

### Gaps
- TorchCodec, decord, Mediabunny and node-av were judged from their documents and code. They were not run.
- x264.org blocked our request, so its commercial licence terms were not read.

## 8. Checklist: run this on any video before trusting a measurement

### Takeaway
Twelve checks that cost little more than decoding the clip once. If one fails, fix it or lower the stated confidence.

### Cited Findings
Commands use options documented in the [ffprobe](https://ffmpeg.org/ffprobe.html), [ffmpeg](https://ffmpeg.org/ffmpeg.html) and [filter](https://ffmpeg.org/ffmpeg-filters.html) manuals. Reasons and numbers are in the sections above. The commands in steps 1 to 4, 6 and 12 were run on the variable-rate test clip and gave the expected answers: 299 frames, 299 images, and identical pixels by both routes for frames 0, 137 and 298 [measured here].

1. **Probe:** `ffprobe -v error -show_format -show_streams -of json in.mp4`. Save codec, stored size, bitrate, time base, start times, colour tags, rotation, SAR, field order. Record which copy it is (original, platform version, watermarked).
2. **Timeline:** `ffprobe -v error -select_streams v:0 -show_entries frame=pts,pts_time,duration_time,pict_type -of json in.mp4`. This is the master table.
3. **Constant or variable?** Histogram the gaps between sorted PTS. More than one tick apart means variable: never use number / fps.
4. **Repeated frames?** `-vf mpdecimate -fps_mode passthrough -f null -` and compare counts. A regular pattern means a lower true rate.
5. **Start offsets:** picture start − sound start. If not zero, or if AAC has no `initial_padding`, state the sync uncertainty (up to about 45 ms).
6. **Extract once:** the master command in section 3. Assert: number of images = number of frames in step 2.
7. **Shape:** apply rotation and SAR. Expect 9:16 for a vertical video; if not, find out why.
8. **Colour tags:** unknown matrix on HD → force BT.709. `color_transfer` of `arib-std-b67` or `smpte2084` → HDR: convert on purpose and note the method.
9. **Interlaced?** If `field_order` is not `progressive`, or `idet` disagrees, deinterlace.
10. **Sound:** extract with `aresample=async=1:first_pts=0`; check for silence, left/right cancellation and the true top frequency.
11. **Quality:** bitrate per pixel, blocking, codec, film-grain data. Low quality → widen the error on speed, grain, gradients and thin text.
12. **Prove it:** take three known frames (first, a cut, last), fetch each two ways (by number and by time minus half a frame), and require identical pixels.

### Inferences
- Step 12 is the most valuable. It would have caught the rounding, VFR and OpenCV seek errors shown in these notes.
- Suggested precision to claim on a clean platform copy: cuts exact to the frame; position within about 0.3 px for large shapes; speed with a fitted curve only; flat colours within about ±5 levels when tags are right. These limits are judgement from the small tests above, not a published standard.

### Gaps
- The checklist has not been run on a real Instagram, TikTok or YouTube file, only on generated clips.

---

# Part 10: How AI hears and understands voice

Research date: 2026-12-30. Every source was opened and its relevant sections and tables read; nothing rests on a web-search snippet. For a few repositories cited only for their licence, the licence was checked through GitHub's or Hugging Face's own API. Labels used below: **[independent]** = scored by someone who does not sell the system; **[vendor]** = the seller's own number; **[author-run]** = a paper's authors testing rivals next to their own model; **[calc]** = my arithmetic from cited inputs.

Three conflicts of interest to carry into the guide:
- **FA-Bench** is run by Olewave, which sells the Olign aligner. It leaves Olign unranked on its own board.
- **Nyra's two benchmarks** are run by nyra labs, whose own models top two of the tables.
- **RW-Voice-EQ** is run by Hume AI, a voice-AI company.

---

## 1. Can Claude hear audio, and how does sound reach an agent that cannot?

### Takeaway
No current Claude model accepts audio. Sound has to arrive as text and numbers (or as a picture of the sound). The best evidence says this is less of a handicap than it looks: models that do take audio often fail to use the tone they receive, and writing the tone down as text helps them more than the raw audio does.

### Cited Findings
- "All current models support text and image input, text output": audio is not listed. Lineup covered: Fable 5.2, Opus 5.6, Sonnet 5.6, Haiku 5.5. — [Claude models overview, read 2026-12-30](https://platform.claude.com/docs/en/models/overview)
- In Anthropic's OpenAI-compatible endpoint, "Audio and file inputs are not supported"; a request with an `input_audio` part returns a 400 error. — [OpenAI SDK compatibility](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk)
- In Managed Agents, MCP tool results containing audio blocks surface as an error, so a tool cannot hand Claude sound either. — [Custom tools in self-hosted sandboxes](https://platform.claude.com/docs/en/managed-agents/self-hosted-sandboxes-custom-tools) (read as a docs-search excerpt from the official docs tool)
- Claude can still *process* audio with code. The Managed Agents cloud sandbox ships `ffmpeg`, Python, NumPy, up to 8 GB RAM. — [Cloud sandbox reference](https://platform.claude.com/docs/en/managed-agents/cloud-sandboxes-reference)
- The plain API code-execution container has NumPy and SciPy, no internet, and does not list ffmpeg or any speech library, so it can measure a WAV but cannot transcribe. — [Code execution tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/code-execution-tool)
- For Claude app attachments, Anthropic's security hook receives "an audio transcript" as the attachment's text when available, never raw bytes. — [Inference hooks](https://platform.claude.com/docs/en/manage-claude/inference-hooks-endpoint)
- **Text can beat raw audio.** Hear2Act (480 scenarios, July 2026): adding raw audio to the transcript moved task success only from 14.3% to 15.1%. When the same models first wrote down what they heard and then used that text, success rose to 39.6%, against 40.5% with the true answer supplied. Across five text-only LLMs including Claude Opus 4.6, giving the correct tone label raised success by 36.8 points when the words hid the need, and 6.3 when the words stated it. Caveats: speech was synthetic; the audio models were Qwen2.5-Omni-7B and Qwen2-Audio-7B, both old. — [Hear2Act, arXiv 2608.19515, abstract and Tables 3–5](https://arxiv.org/abs/2608.19515)
- **But the gain is not automatic.** Describing pitch and loudness in words added only +0.24 points for Claude 3.5 Sonnet on IEMOCAP emotion (58.99 → 59.23), versus +9 to +10 for a small Llama-3-8B. On MELD (noisy TV audio) it did not help. — [SpeechCueLLM, arXiv 2407.21315](https://arxiv.org/abs/2407.21315)

### Inferences
- What Claude should receive for a 60-second clip is a small timed table, not prose. A shape that carries what an editor needs:

```json
{"w":"literally","s":2.140,"e":2.610,"conf":0.98,"src":"aligner",
 "f0_st":+4.1,"loud_db":+3.2,"rate_vs_clip":0.82,"gap_after_ms":40,"spk":"A","on_camera":true}
```
  `f0_st` = pitch in semitones above this speaker's own median; `loud_db` = loudness above their own average. Relative values matter because absolute ones differ by speaker and recording.
- Claude can read a spectrogram or waveform image because it reads images, but I found no test of how accurately it does so. Treat a picture as a sanity check, never as the measurement.

### Gaps
- No Anthropic page states a plan or date for audio input.
- No independent test found of any current Claude model on transcript-plus-measurements for emotion or emphasis; the closest tests used Claude 3.5 Sonnet and Opus 4.6.

---

## 2. From sound wave to model input: what happens, and what each step throws away

### Takeaway
Sound becomes about 100 snapshots a second, then gets squeezed to between 6 and 50 "tokens" a second. Every squeeze costs detail. At 12.5 tokens a second one token covers 80 ms, more than two video frames, which is why chat-style audio models cannot give frame-accurate word times on their own.

### Cited Findings

**The steps, with real settings**
1. **Sampling.** The microphone's pressure wave is measured many times a second. Whisper resamples everything to 16,000 Hz. — [Whisper paper, §2.2](https://arxiv.org/abs/2212.04356)
2. **Windows.** The wave is cut into overlapping 25 ms slices, one every 10 ms. — same source
3. **Mel spectrogram.** Each slice becomes 80 loudness values, one per pitch band, spaced the way hearing works. — same source. Newer models use 128 bands with the same 25 ms / 10 ms timing: [Qwen3-Omni, §2](https://arxiv.org/abs/2509.17765), [Voxtral](https://arxiv.org/abs/2507.13264)
4. **Encoder.** A neural network turns the picture into learned vectors. Whisper's halves the rate to 50 per second. — [Voxtral §2](https://arxiv.org/abs/2507.13264)
5. **Tokens for the language model.** The vectors are squeezed again before the LLM reads them.

**How many audio tokens per second**

| Model | Tokens/s | Time per token | Source |
|---|---|---|---|
| Whisper encoder | 50 | 20 ms | [Voxtral paper](https://arxiv.org/abs/2507.13264) |
| Gemini 3 and 4 | 25 | 40 ms | [Media resolution](https://ai.google.dev/gemini-api/docs/media-resolution) |
| Gemini, per the general token page | 32 | 31 ms | [Tokens](https://ai.google.dev/gemini-api/docs/tokens) |
| dots.scribe (Dec 2026) | 13 | 77 ms | [arXiv 2612.37240](https://arxiv.org/abs/2612.37240) |
| Voxtral, Qwen3-Omni, Qwen3-ASR | 12.5 | 80 ms | [Voxtral](https://arxiv.org/abs/2507.13264), [Qwen3-Omni](https://arxiv.org/abs/2509.17765) |
| OpenAI GPT-6.3 Astra | about 10 in context (billed as 20) | 100 ms | [Audio understanding](https://developers.openai.com/api/docs/guides/audio-understanding) |
| Qwen3.5-Omni, Qwen3.8-Omni | 6.25 | 160 ms | [Qwen3.5-Omni](https://arxiv.org/abs/2604.15804), [Qwen3.8-Omni](https://arxiv.org/abs/2609.25611) |

- Google's own pages disagree (25 versus 32). The media-resolution page is specific to Gemini 3 and 4, and the pricing page also uses 25, so 25 is the better figure for current models.
- Inside a video, Gemini's page says audio is "processed at 1Kbps (single channel)", so stereo placement is gone. — [Video understanding](https://ai.google.dev/gemini-api/docs/video-understanding)
- Why squeeze: 30 minutes at 50 tokens a second is 90,000 tokens. Mistral tested 50, 25, 12.5 and 6.25 per second and chose 12.5 as the best trade. — [Voxtral §2 and §5.2](https://arxiv.org/abs/2507.13264)

**Neural codecs: tokens you can turn back into sound**
- A codec is a learned compressor. EnCodec makes 75 steps a second at 24 kHz; each step is described by several codebooks of 1,024 entries (10 bits each), where each codebook corrects the error left by the one before. — [EnCodec](https://arxiv.org/abs/2210.13438)
- Mimi, used in Moshi, runs at 12.5 steps a second, one per 80 ms, and mixes one "meaning" token stream with several "sound detail" streams. — [Moshi](https://arxiv.org/abs/2410.00037)
- Listening models mostly use encoder vectors; codecs matter for models that also *speak*.

**What survives inside the models**
- Energy stays readable through a speech LLM's layers (0.92 → 0.86 in Qwen2-Audio) while pitch fades (0.63 → 0.48). In Ultravox pitch starts at only 0.37. — [Cascade Equivalence Hypothesis, probe table](https://arxiv.org/abs/2602.17598)

**Worked example [calc]: a 20-second clip**
- 48 kHz stereo → 16 kHz mono: 1,920,000 numbers become 320,000. Everything above 8 kHz is gone: some breathiness, "s" sparkle and cymbal shimmer.
- Slices: 2,000. With 128 bands that is 256,000 numbers. Phase (the exact wave position) is discarded here.
- Tokens: 1,000 (Whisper encoder), 500 (Gemini), 250 (12.5/s), 200 (OpenAI), 125 (6.25/s).
- An "um" of 120 ms is 12 slices, 3 Gemini tokens, 1.5 tokens at 12.5/s, and less than one token at 6.25/s.
- Why mel spacing: on the standard mel formula, 100 → 200 Hz spans 133 mel, while 4,000 → 4,100 Hz spans 24. The scale spends its detail on low pitches, where voices differ most.

### Inferences
- A person's pitch, breath and timing are all present in the wave and mostly present in the spectrogram. They are lost or ignored later. That argues for measuring them from the wave before any model touches it.

### Gaps
- Google and OpenAI do not publish their audio encoder designs, so what they discard beyond the token rate is unknown.

---

## 3. Speech recognition: how it works, how accurate, and how it fails

### Takeaway
On clean English the leading systems are within a point or two of each other and all beat Whisper. What separates them now is whether they keep the "um"s, stay silent when nobody speaks, handle mixed languages, and get names right. Ordinary word error rate hides most of this.

### Cited Findings

**Four ways to build a recogniser**
- **Encoder–decoder (Whisper).** Encodes 30 seconds, then writes text one token at a time. Trained on 680,000 hours of web audio. Because the writer is a small language model, it can write fluent text the sound does not support. — [Whisper](https://arxiv.org/abs/2212.04356)
- **CTC and transducers (Parakeet).** Emit letters or a "blank" as sound arrives, tied to the audio frame by frame, so they invent less. Parakeet TDT 0.6B v3 invented words on 1.2% of no-voice clips against 71% for Whisper large-v3. **[independent]** — [Hush-Bench](https://huggingface.co/datasets/udgamlabs/hush-bench)
- **Audio encoder + LLM (Qwen3-ASR, Voxtral, Canary-Qwen, Gemini).** The LLM adds world knowledge. In RW-Voice-EQ, systems with an integrated language model did disproportionately well on spontaneous conversation. — [arXiv 2607.14846, §7.2](https://arxiv.org/abs/2607.14846)
- **Conformer encoder + light decoder + timing heads (Cohere Transcribe 2).** One pass gives text and 10 ms word times. — [arXiv 2612.19230](https://arxiv.org/abs/2612.19230)

**Accuracy now, one table, one method** — [Artificial Analysis AA-WER v2.2, read 2026-12-30](https://artificialanalysis.ai/speech-to-text/non-streaming) **[independent]**. About 8 hours of audio: voice-agent talk 50%, parliament 25%, earnings calls 25%. $/hour is **[calc]** from their price per 1,000 minutes.

| Model | WER % | Speed × real time | $/hour |
|---|---|---|---|
| Seed ASR 2.5 (BytePlus) | 1.59 | 28 | 0.12 |
| ElevenLabs Scribe v3 | 1.87 | 107 | 0.20 |
| MAI-Transcribe-2.5 (Microsoft) | 1.88 | 287 | 0.10 |
| Voxtral Small Transcribe 3.1 | 1.96 | 45 | 0.24 |
| Gemini Transcribe 1 | 2.14 | 154 | 0.19 |
| Cohere Transcribe 2 (open) | 2.29 | 304 | 0.09 |
| AssemblyAI-STT-3.7 | 2.44 | 119 | 0.21 |
| Cohere Transcribe 2 Nano (open) | 2.80 | 339 | 0.03 |
| OpenAI gpt-transcribe | 3.25 | 65 | 0.27 |
| Deepgram Nova-3 | 3.31 | 672 | 0.26 |
| Whisper large-v3 (same weights, five hosts) | 3.93 to 9.92 | 3 to 264 | 0.03 to 0.41 |
| Parakeet TDT 0.6B v3 (open) | 4.48 | 443 | 0.09 |
| Qwen3.5 Omni Flash (chat model) | 13.44 | 86 | 0.09 |

- **None of these clips is a social video.** Scores also depend on the test: MAI-Transcribe-1.5 scored 2.29% here but 52.3% on Hinglish.
- **Same model, different host, different result:** Whisper large-v3 runs from 3.93% to 9.92% above.

**Best open models** — Cohere's comparison, Table 1 ([arXiv 2612.19230](https://arxiv.org/abs/2612.19230), Dec 2026) **[vendor-compiled; the Open ASR column is the public leaderboard]**

| Model | Open ASR avg (9 sets) | Mixed-language WER | Licence |
|---|---|---|---|
| Cohere Transcribe 2.0 (2B) | 4.97 | 7.05 | Apache-2.0 |
| Cohere Transcribe 2.0 Nano (0.45B) | 5.77 | 14.91 | Apache-2.0 |
| Qwen3-ASR-1.7B | 6.15 | 20.26 | Apache-2.0 |
| Parakeet TDT 0.6B v3 | 6.95 | n/a | CC-BY-4.0 |
| Whisper large-v3 | 8.24 | 36.63 | Apache-2.0 |

**What the leaderboards cannot see**
- Before scoring, the Open ASR normaliser lowercases text, strips punctuation and *removes "um" and "uh"*. A model that deletes every filler loses nothing. — [Cohere paper, Appendix D](https://arxiv.org/abs/2612.19230)
- The highest-scoring open models reproduce a test's reference text "even when the relevant audio is contradictory, masked, or ambiguous", which suggests tuning to public tests. — [Benchmark Optimization in ASR, arXiv 2608.19936](https://arxiv.org/abs/2608.19936)

**Fillers, stutters and laughs that vanish** — [Nyra Verbatim Speech Benchmark, updated 14 Dec 2026](https://github.com/nyrahealth/nyra_verbatim_speech_benchmark), 4,957 English clips. Their headline: systems sit 7 points apart on word error rate and 85 points apart on keeping what was said.

| System | Filler F1 | Laughs, breaths etc. F1 | Repetition F1 |
|---|---|---|---|
| CrisperWhisper 2.0 pro (nyra's own) | 95.7 | 94.8 | 88.3 |
| ElevenLabs Scribe v2 | 95.5 | 83.4 | 87.9 |
| ElevenLabs Scribe v3 | 95.0 | 85.9 | 87.3 |
| Gemini 3.8 Flash, prompted | 94.5 | 81.8 | 86.7 |
| Cohere Transcribe 2.0 | 96.3 | 0.0 | 86.9 |
| Deepgram Nova-3 | 45.7 | 0.0 | 83.2 |
| MAI-Transcribe-2.5 | 41.8 | 0.0 | 57.7 |
| Gemini Transcribe 1 | 7.7 | 0.0 | 79.4 |
| Whisper large-v3 | 9.4 | 0.0 | 6.4 |

- Gemini Transcribe 1's documentation says verbatim mode is the default and shows an example keeping "um" and "uh" ([docs](https://ai.google.dev/gemini-api/docs/transcribe)), yet it scored 7.7 on fillers above. Trust the test.
- Defaults that silently delete fillers: Deepgram strips "uh" and "um" unless `filler_words=true` ([docs](https://developers.deepgram.com/docs/filler-words)). AssemblyAI Universal-2 and 3.x removed them by default; the new STT-3.7 keeps them ([docs](https://www.assemblyai.com/docs/pre-recorded-audio/include-filler-words)). ElevenLabs keeps them unless `no_verbatim` is set, and returns laughter and applause as `audio_event` items ([docs](https://elevenlabs.io/docs/overview/capabilities/speech-to-text)). Cohere has `verbatim` and `clean` switches ([model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)).

**Made-up text when nobody speaks** — [Hush-Bench, runs of Oct 2026, scored 8 Nov 2026](https://huggingface.co/datasets/udgamlabs/hush-bench) **[independent; its authors' own model, Shruti, scored poorly]**. Share of 659 no-voice clips where the model wrote words:

| System | All | Music clips only |
|---|---|---|
| Qwen3-ASR 1.7B, Voxtral Mini Realtime, Kyutai STT 1B | 0.0% | 0% |
| Parakeet TDT 0.6B v3 | 1.2% | 1.4% |
| Whisper turbo in faster-whisper with its voice detector on | 7.1% | 18% |
| Whisper large-v3 | 71% | 56% |
| Whisper turbo in openai-whisper | 87% | 94% |

- The commonest invention is "Thank you." An earlier study of 301,317 non-speech files found Whisper large-v3 invented text on 40.3%; "thank you" and "thanks for watching" were 35% of all inventions, a trace of training on video subtitles. — [arXiv 2501.11378, Table III](https://arxiv.org/abs/2501.11378)
- **Cheap fix:** putting Silero VAD in front cut every system to 1.8% or below. — Hush-Bench
- **A setting that bites:** telling Qwen3-ASR-1.7B the language is English raised its invention rate from 0% to 97%; the 0.6B went from 1.4% to 86%. Leave language on auto. — [Cohere paper, Table 18](https://arxiv.org/abs/2612.19230)
- Invention also happens in real speech that is otherwise transcribed almost correctly, and the best detectors catch it with an F1 of only 53.1%. — [HALAS, arXiv 2606.23048](https://arxiv.org/abs/2606.23048)

**Real online video conditions** — [RW-Voice-EQ, arXiv 2607.14846, §7](https://arxiv.org/abs/2607.14846), July 2026. Clips came from public online video, English only, at least 3 human reviewers per clip. This is the closest match to social video I found.
- **Music under speech is nearly solved:** the top ten systems scored 2.63% (Scribe v2) to 3.96%; the median of all systems was 4.84%.
- **Crowd and babble noise is not:** 12.46% to 19.51% for the same ten; median 20.45%.
- **Excited, happy delivery is harder than angry, high-energy delivery:** Scribe 7.81% versus 4.15%.
- **Accent:** the top ten scored 6.58% to 12.96% on Indian, Nigerian, Filipino and similar English, against 4.38% to 6.96% on native English.

**Hindi and Hindi–English**

| Test | Result |
|---|---|
| Real Hinglish family call, June 2026 ([Specific Labs](https://realswe.withspecific.com/benchmarks/speech-to-text), 15 models) | Scribe v2 8.1%, Nova-3 19.3%, Gemini 3.5 Flash 35.0%, MAI-1.5 52.3%, Saarika v2.5 63.6%, Whisper large-v3 75.7%, gpt-4o-transcribe 91.3%, Voxtral Small 182.3% |
| Conversational CoSHE-500 ([Tara card](https://huggingface.co/Trelis/tara)) [vendor-run] | Sarvam Saaras v3 11.25, Scribe v2 12.40, Tara 14.41 |
| Read CS-FLEURS hi-en (same card) [vendor-run] | Scribe v2 7.57, Tara 8.37, Saaras v3 16.47 |
| Hindi phone calls, 46.9 h ([Voice of India, arXiv 2604.19151, Table 2a](https://arxiv.org/abs/2604.19151)) | Sarvam Audio 5.0, Gemini 3 Pro 6.0, Saarika 2.5 6.2, Amazon 6.8, Scribe v2 7.7, Nova-3 13.0, GPT-4o Transcribe 33.9 |

- Part of the spread is spelling, not hearing: Whisper-family and Sarvam models wrote English words in Devanagari and were marked wrong. — Specific Labs, Findings
- A score above 100% means the model wrote more wrong words than were spoken.
- Tara is Apache-2.0, a fine-tuned Whisper with a mixed-script mode, hosted at $0.02/hour. — [Tara card](https://huggingface.co/Trelis/tara)
- Cohere Transcribe 2 does **not** support Hindi. Qwen3-ASR does. — [Cohere card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), [Qwen card](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)

**Names**
- Names fail far more than ordinary words. On ContextASR-Bench English, Whisper large-v3 had 9.4% word error but 29.6% on names, and missed 39.9% of them outright. — [arXiv 2507.05727, main results table](https://arxiv.org/abs/2507.05727)
- Giving the model the expected names helps a lot: Qwen2.5-Omni-7B's name error fell from 16.07% to 7.38% with a fine-grained list. — same table
- Limits on name lists: Gemini Transcribe 1 takes 1,000 terms ([docs](https://ai.google.dev/gemini-api/docs/transcribe)); Scribe v3 takes 1,000 at extra cost ([docs](https://elevenlabs.io/docs/overview/capabilities/speech-to-text)). OpenAI warns to check that listed words do not appear when unspoken ([docs](https://developers.openai.com/api/docs/guides/speech-to-text)).

**OpenAI's deadline**
- `whisper-1` and the `gpt-4o-transcribe` family shut down on **26 February 2027**. `timestamp_granularities[]` works only with `whisper-1`, and speaker labels only with the deprecated diarize model. The replacement, `gpt-transcribe`, has neither documented. — [File transcription](https://developers.openai.com/api/docs/guides/speech-to-text)

**Worked example [calc]: one sentence, two scores**
- Said: "Um so I literally just saved fifty hours this week" (10 words). Written: "I literally just saved 50 hours this week."
- Judged against what was said: two deletions plus one spelling change = 3/10 = **30%**.
- After leaderboard-style clean-up ("um" removed, "fifty" → "50"): one deletion in nine = **11%**.
- The editor copying the creator's style needed exactly the two words the leaderboard forgave or under-weighted.

### Inferences
- For a style tool, choose on verbatim and hallucination scores first and word error second. The systems that do well on both in these tests: Scribe v3 through an API, Cohere Transcribe 2 locally for its 14 languages.
- The screen already shows many names (captions, logos). Read them from the frames first, then pass them to the recogniser as its name list.

### Gaps
- No benchmark found built from TikTok or Reels audio. RW-Voice-EQ's 145 music clips are the nearest.
- No Hinglish result found for Scribe v3, Saaras v4 or Gemini Transcribe 1.
- Punctuation accuracy: no current comparison found; leaderboards delete it.

---

## 4. Word timing: how it is produced, why it is wrong, how to fix it

### Takeaway
A recogniser's own word times are often 50 to 150 ms off, and the error usually leans one way. Running a dedicated aligner afterwards brings the average to roughly 10 to 25 ms on clean speech, under one video frame. Two late-2026 releases, Cohere Transcribe 2 and FuseAlign v2, do this with free commercial licences.

### Cited Findings

**How models get times**
- **Attention (Whisper).** Watch which sound the model "looks at" while writing each word. It was never trained for timing. — [Whisper has an internal word aligner, arXiv 2509.09987](https://arxiv.org/abs/2509.09987)
- **CTC forced alignment (WhisperX, MMS, NeMo).** Find the best path of known letters through the sound. Most frames inside a word go to "blank", so words look too short: on clean TIMIT the first letter lands a median 33 ms after the word starts and the last 26 ms before it ends. — [Where Words Begin and End, arXiv 2610.17782](https://arxiv.org/abs/2610.17782)
- **Phone models (Montreal Forced Aligner, MFA).** Turn words into speech sounds with a dictionary, then place each on a 10 ms grid. Every frame belongs to a sound, so edges are sharp, but it needs a matching transcript.
- **Timestamp tokens (Qwen3-ForcedAligner).** An LLM fills in time slots on an 80 ms grid. — [Qwen3-ASR report](https://arxiv.org/abs/2601.21337)
- **Boundary heads (Cohere 2, FuseAlign).** A small network trained only to spot word edges, at 10 ms and 1 ms. — [Cohere](https://arxiv.org/abs/2612.19230), [FuseAlign v2 card](https://huggingface.co/Zyphra/zyphra-fusealign-v2)

**Why times are wrong**
- **Coarse grids.** With an 80 ms grid, only half of true edges fall within 20 ms of a grid step. Nova-3, Parakeet and Qwen3-FA use 80 ms. — [FA-Bench, arXiv 2609.32396, Table 3](https://arxiv.org/abs/2609.32396)
- **Steady bias.** Whisper is about 150 ms early at both ends, so its word *lengths* look right and hide the shift. Seven of eight commercial APIs start words late, three by more than 50 ms. — same, §3
- **Ends are harder than starts.** The last word of a sentence scores about 0.18 F1 lower than the first. — same
- **Silence.** Across long non-speech gaps, generated timestamps drift by seconds: 2.75 s on average for the smallest Whisper. — [REDDIT, arXiv 2607.05364](https://arxiv.org/abs/2607.05364)
- **File handling.** Encoding to MP3 at 8 kHz shifted all audio by 138.125 ms in one test. — [arXiv 2610.17782, Table 3](https://arxiv.org/abs/2610.17782)
- **Human limit.** Buckeye's transcribers placed word edges 26 ms apart on average, so claims far below that on casual speech mean little. — same paper

**Measured: recognisers timing their own words** — [Nyra Speech Timing Benchmark, 18 Dec 2026](https://github.com/nyrahealth/nyra_speech_timing_benchmark), 80,507 words of casual English

| System | Average error | Words with both edges within 50 ms |
|---|---|---|
| Cohere Transcribe 2.0 | 17.1 ms | 89.5% |
| MAI-Transcribe-2.5 | 22.7 ms | 82.4% |
| CrisperWhisper 2.0 large | 38.8 ms | 66.1% |
| Grok STT | 48.8 ms | 50.5% |
| AssemblyAI U3.5 Pro | 68.1 ms | 30.9% |
| Gemini Transcribe 1 | 87.3 ms | 30.6% |
| Deepgram Nova-3 | 87.6 ms | 14.8% |
| WhisperX | 89.8 ms | 8.7% |
| Cartesia Ink-Whisper | 144.8 ms | 35.3% |
| Granite Speech 4.1 Plus | 283.5 ms | 27.7% |

- FA-Bench gives the same picture on a stricter test: Whisper large-v3 136 ms, Nova-3 82 ms, Parakeet 79 ms, Scribe v2 34 ms, MAI-2.5 24 ms, Cohere 2 about 19 ms. — [Leaderboard, updated 26 Dec 2026](https://olewave.com/en/leaderboard/fa-bench)

**Measured: aligners given the right words** — Nyra, same page

| Aligner | Average error | Within 50 ms | Speed (GPU) | Licence |
|---|---|---|---|---|
| nyra forced aligner | 18.4 ms | 90.7% | 600× | Non-commercial, **including its outputs** ([card](https://huggingface.co/nyralabs/nyra_forced_aligner_en)) |
| FuseAlign v2 (Zyphra) | 18.8 ms | 89.2% | 752× | Apache-2.0 |
| Cohere 2 as aligner | 20.2 ms | 88.0% | 140× | Apache-2.0 |
| MFA, wide search | 25.3 ms | 86.8% | 0.4× (CPU) | MIT |
| MFA, default settings | 49.2 ms | 84.9% | 0.3× (CPU) | MIT |
| Qwen3-ForcedAligner | 39.4 ms | 75.0% | 359× | Apache-2.0 |
| MMS-FA | 52.7 ms | 49.9% | 362× | see gap |
| ElevenLabs Cue (API) | 50.8 ms | 32.4% | 106× | paid |

- A fine-tuned Whisper aligner reports better still: 10.6 ms on TIMIT, 11.2 ms on Buckeye, 16.0 ms on phone calls. Weights are CC-BY-NC-4.0, so no commercial use. — [arXiv 2610.17782, Table 11](https://arxiv.org/abs/2610.17782) [author-run]
- **MFA's default search is a trap:** widening the beam from 10 to 400 cut casual-speech error from 48.0 to 25.3 ms. — [arXiv 2610.22583, §4](https://arxiv.org/abs/2610.22583)
- **The editing view.** Descript's test on varied real recordings counts a word as failed if either edge would clip speech by more than 50 ms: FuseAlign 7.3%, Gentle 12.6%, MFA 34.2%, WhisperX 53.3%. With Whisper's error-filled transcript MFA's mean error jumped from 73 to 374 ms, while FuseAlign rose from 17 to 33. — [arXiv 2609.33650, Table 3](https://arxiv.org/abs/2609.33650) [author-run]
- **Next to a laugh**, errors explode: MFA 173.8 ms, Qwen3-FA 180.4 ms, CrisperWhisper 2.0 82.3 ms. — [arXiv 2610.22583, Table 4](https://arxiv.org/abs/2610.22583)
- **WhisperX cannot time "2014" or "£13.60"** because digits are not in its alphabet. — [WhisperX README](https://github.com/m-bain/whisperX)

**Speech sounds (phonemes)**
- MFA places phone edges at 11.6 ms average error on TIMIT and 15.3 ms on casual speech; the paid Olign API 8.4 and 12.7 ms. In casual speech the dictionary pronunciation differs from the real one for 58.7% of words. — [FA-Bench, Table 2 and §2.2](https://arxiv.org/abs/2609.32396)

**Under noise and music**
- Average word error on casual speech with added noise, at 20 / 10 / 5 / 0 dB: MFA 33 / 65 / 127 / 281 ms; WhisperX 82 / 90 / 138 / 468; Qwen3-FA 41 / 54 / 79 / 154; MMS-FA 53 / 55 / 58 / 67; nyra 21 / 22 / 26 / 50. (0 dB means noise as loud as the voice.) — [arXiv 2610.22583, Table 5](https://arxiv.org/abs/2610.22583)
- FuseAlign barely moves: on read speech with white noise, F1 within 50 ms goes from 87.2 clean to 85.2 at 0 dB, while MFA falls from 84.5 to 19.9. — [Nyra noise table](https://github.com/nyrahealth/nyra_speech_timing_benchmark)
- FA-Bench's "noisy" score averages four conditions, one of them recorded music mixed at 5 to 15 dB below the voice. MFA goes from 21.3 to 35.6 ms, Chirp 2 from 26.9 to 28.1, Scribe v2 from 34.8 to 35.9. — [FA-Bench, Table 1](https://arxiv.org/abs/2609.32396); music levels from [Kaldi's recipe](https://github.com/kaldi-asr/kaldi/blob/master/egs/voxceleb/v2/run.sh)

**Worked example [calc]: what an error means at 30 frames a second** (one frame = 33.3 ms)
- 19 ms = 0.6 frame: invisible.
- 80 ms = 2.4 frames: a caption visibly early or late.
- 148 ms (Whisper) = 4.4 frames: a zoom "on the word" now appears to land on the previous word.

### Inferences
- Re-time every transcript with one aligner, whoever wrote it. That makes timing comparable across providers and removes each provider's lean.
- Keep word starts and ends as "end of last sound" and "start of next", and use the end-of-sentence time cautiously, because every system is weakest there.
- To test whether an edit reacts to a word, compare against a window of about ±1 frame plus the aligner's error, not an exact match.

### Gaps
- FA-Bench does not publish the music condition on its own, so there is no clean "word timing under music" figure. FuseAlign's paper and card also give none.
- No aligner accuracy found for Hindi or Hinglish against human labels. FuseAlign v2 trained on 73 languages; whether Hindi is among them was not stated in what I read. A community Hindi fine-tune of the Whisper aligner exists on Hugging Face with no published test I could verify.
- MMS-FA licence: shown as non-commercial in the Cohere paper; not checked at Meta's page.

---

## 5. Voice activity, breaths, pauses, jump cuts and speaking rate

### Takeaway
Finding speech is easy and free. Finding what is *missing* (silence cut out by the editor) needs two facts together: gaps that are unnaturally short, and picture cuts that fall inside them. I found no tool or study that does this directly.

### Cited Findings
- **Silero VAD v6** judges 31.25 ms chunks. Scores (1.0 = perfect): 0.97 on its mixed validation set, 0.94 on VoxConverse, only 0.79 on MSDWild, a set of everyday noisy video. It correctly rejects 87% of environmental sounds. [vendor] — [Quality metrics](https://github.com/snakers4/silero-vad/wiki/Quality-Metrics)
- MIT licence, about 2 MB, under 1 ms per chunk on one CPU thread. — [Silero README](https://github.com/snakers4/silero-vad)
- **Defaults that hide tight edits:** Silero ignores silences shorter than 100 ms, drops speech shorter than 250 ms, and pads each side by 30 ms. — [Source code](https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py)
- **Music leaks through a little:** of 659 no-voice clips it passed 12, of which 11 were music. — [Hush-Bench](https://huggingface.co/datasets/udgamlabs/hush-bench)
- **What counts as a pause:** researchers have used anything from 100 to 1,000 ms; testing against fluency ratings, De Jong and Bosker found 250–300 ms best. — [DiSS 2013 paper](https://pure.mpg.de/rest/items/item_1900232/component/file_1900231/content)
- **Breaths:** a small model trained on read speech finds them with 0.93 precision and 0.88 recall. Its rules of thumb: a breath lasts over 300 ms and has steady, noisy energy. — [arXiv 2402.00288](https://arxiv.org/abs/2402.00288). Recognisers that also tag breaths and laughs: Scribe v3 and CrisperWhisper 2.0 (section 3).
- **Speaking pace on short video:** a commercial memo on 8,758 AI-themed TikTok and Instagram videos (Feb–May 2026) puts ordinary conversation near 130 words a minute and its best performers at 200–235. Not peer-reviewed, one topic, and correlation only. — [Oriane memo](https://oriane-reports.s3.us-east-1.amazonaws.com/oriane/ai-founders-video-playbook.html)

**Worked example [calc]: pace two ways**
- 62 words in 18.0 s with six pauses of 300 ms.
- Including pauses: 62 / 18.0 × 60 = **207 words a minute**.
- Excluding pauses: 62 / 16.2 × 60 = **230 words a minute**.
- Report both. An editor who removes pauses raises the first number and leaves the second alone, so the gap between them separates "talks fast" from "cut tight".

### Inferences
- **A jump-cut rule to test:** mark a cut when (a) the gap between two words is under about 100 ms where a sentence ends, (b) no breath is heard, and (c) a picture cut falls within one or two frames of the gap. Sound-only signs that add confidence: a sudden step in background noise or a pitch reset with no pause.
- If music plays under the voice, the noise-step clue disappears because the music covers it. Rely on (a) and (c).
- For edit analysis, lower Silero's minimum silence to about 30 ms and its padding to 0, or compute gaps from aligned words instead.

### Gaps
- No published detector or accuracy figure found for silence removed by jump cuts. The nearest field, finding spliced fake speech, looks for synthetic inserts, a different problem.
- No peer-reviewed speaking-rate figure found for short social video.

---

## 6. Who is speaking

### Takeaway
For one person talking to camera, skip diarisation. For two or more, sound-only tools now get roughly 90% of talk time right in meetings, but only about 55 to 65% on films, where matching lips to sound helps most. Late-2026 chat models have become good at lip matching, but at $9 to $14 per minute of video.

### Cited Findings

**From sound alone.** Diarisation splits audio into turns, turns each voice into a fingerprint, and groups the fingerprints. DER is the share of time wrong: missed, false, or given to the wrong person.
- **Nemotron 3 Diarization** (Sept 2026, up to 8 speakers): 9.25% DER on AMI headset meetings, 12.73% on the hard DIHARD 3 mix, 9.10% on phone calls. [vendor] — [arXiv 2611.12246, main results table](https://arxiv.org/abs/2611.12246). Cleared for commercial use under OpenMDW-1.1. — [Model card](https://huggingface.co/nvidia/Nemotron-3-Diarization)
- **pyannote** (Sept 2025 figures): community-1 / paid precision-2 scored 17.0 / 12.9 on AMI, 11.2 / 8.5 on VoxConverse, 22.8 / 17.3 on MSDWild everyday video, but **44.6 / 37.1 on AVA-AVD films**. [vendor] — [README](https://github.com/pyannote/pyannote-audio)
- **APIs, words given to the wrong speaker** (English, 2 to 8 people): Nemotron 3.5 Transcribe 3.6%, Qwen-Audio-3.1-ASR 4.7%, AssemblyAI-STT-3.7 8.0%, MAI-Transcribe-2.5 10.1%, Scribe v3 10.4%, Gemini 3.5 Transcribe 14.6%, Nova-3 16.7%. **[independent]** — [Artificial Analysis Diarization Index, chart data read 2026-12-30](https://artificialanalysis.ai/speech-to-text/non-streaming)
- **Indian languages:** Sarvam 16.0% DER, AWS 23.5, Nova-3 32.0, Scribe 35.0, Gemini 3 Pro 74.0. Two of the authors' organisations are Sarvam and AI4Bharat. — [Indic DiarBench, arXiv 2607.23808](https://arxiv.org/abs/2607.23808)
- **Matching a voice across clips:** voice-fingerprint models reached 89.5% (TitaNet) and 88.0% (ECAPA) against 69.0% for the best chat model. — [RW-Voice-EQ §6.2](https://arxiv.org/abs/2607.14846)

**Overlap.** Joint speech-and-speaker models learn to skip overlapped talk because errors there cost little. dots.scribe (Dec 2026) targets this and reports 5.43% DER on NOTSOFAR-1; its smaller version is Apache-2.0; English and Chinese only. — [arXiv 2612.37240](https://arxiv.org/abs/2612.37240), [licence tag](https://huggingface.co/dots-studio/dots.scribe-mini)

**From lips and sound (active speaker detection).** The model tracks each face and checks whether mouth movement fits the sound.
- Old scores mislead. Models near 95% on AVA films fall to 77.5% when tested on the varied UniTalk videos; TalkNet gets 75.7 even when trained there. — [UniTalk, arXiv 2505.21954](https://arxiv.org/abs/2505.21954)
- **OmniSpeak** (21 Dec 2026): 90.0 on UniTalk, 94.1 on MovieTalk, and 19.0% DER on AVA-AVD films, against 34.3% for sound-only pyannote on the same scoring. [author-run] — [arXiv 2612.35372](https://arxiv.org/abs/2612.35372)
- **Chat models, helped by true face boxes drawn on every frame** (MovieTalk subset, mAP): GPT-6.3 Astra 91.5, Gemini 4 Carbon 81.1, Gemini 4 Argon 78.7; OmniSpeak got 86.6 with no boxes. The catch is price: **$14.3, $12.8 and $8.6 per minute of video**. — same paper, Table 5
- MIT-licensed code for local use: [LR-ASD](https://github.com/Junhua-Liao/LR-ASD), [Light-ASD](https://github.com/Junhua-Liao/Light-ASD), [TalkNet](https://github.com/TaoRuijie/TalkNet-ASD).

### Inferences
- For social video the useful label is simpler than "who": *talking on camera*, *voice-over by the same person*, or *another voice*. Lip matching gives the first; a voice fingerprint against the on-camera segments separates the second from the third.
- A dubbed or lip-synced trending sound will pass the lip test, so on-camera does not prove the voice is theirs.

### Gaps
- OmniSpeak's code and weight licence was not checked.
- No benchmark found for voice-over versus on-camera speech in short vertical video.

---

## 7. How it is said: pitch, energy, stress, emotion, sarcasm

### Takeaway
Pitch, loudness and timing can be measured well with small free tools. Emotion labels are shaky because people themselves disagree. Audio chat models lean heavily on the words: when tone and words conflict, most follow the words. Ask them to *compare* two moments, never to *name* a feeling.

### Cited Findings

**Do audio models use tone?**
- **Rising or falling?** VocalGrad (Oct 2026) asked whether pitch, volume, speed and six other traits go up or down within a clip. Humans 94.4%. Gemini 3 Flash 50.2%, Kimi-Audio 51.8%, Audio Flamingo 3 49.6%: coin-flips. On volume, humans scored 100% and Gemini 49.9%. — [arXiv 2610.23745, Table 2](https://arxiv.org/abs/2610.23745)
- **Words versus voice.** VoxParadox uses speech whose words claim one thing and voice shows another. GPT-4o Audio gave the true answer 8.6% of the time and the words' answer 81.6%. Gemini 2.5 Flash 24.7%. Human answers 80.9%. — [arXiv 2605.27772, Table 1 and Figure 2](https://arxiv.org/abs/2605.27772)
- **Neutral words, emotional voice.** Gemini 2.5 Pro reached 34.9% from audio over eight choices (blind guess 12.5%), Qwen3-Omni 29.3%. On sounds with no words Gemini 2.5 Pro got 15.7%. — [LISTEN, arXiv 2510.10444, Table 2](https://arxiv.org/abs/2510.10444)
- **The signal is there but unused.** In four open models tone is usually preserved and readable inside the network, yet only partly shows in the answer. — [Represented but Ignored, arXiv 2608.19211](https://arxiv.org/abs/2608.19211)
- **Comparing works.** Asked which of two clips shows more of an emotion, Gemini 3.1 Pro was right 88.5% of the time. Asked to name one of 48 emotions, the best model got 22.7%. — [RW-Voice-EQ §6.2](https://arxiv.org/abs/2607.14846)

**Emotion labels**
- Human agreement on 8 emotions in natural podcast speech is only 0.411 (kappa: 0 = chance, 1 = perfect), which the authors call high for this material. — [MSP-Podcast, arXiv 2509.09791, Table III](https://arxiv.org/abs/2509.09791)
- One entry to the 2025 Interspeech challenge, combining sound, text and pitch, reached a macro-F1 of 0.422; sound alone gave 0.366. — [arXiv 2506.02088](https://arxiv.org/abs/2506.02088)

**Stress (which word is punched)**
- **WhiStress** marks stressed words from Whisper's internals: F1 0.909 on its own synthetic-voice test, 0.689 on the human Expresso set it had not seen. — [arXiv 2505.19103](https://arxiv.org/abs/2505.19103)
- **A pipeline beats direct hearing here.** Choosing the meaning implied by stress on StressTest: humans 92.6%; GPT-4o reading text with *true* stress marks 86.2%; WhiStress marks passed to GPT-4o **83.4%**; Gemini 2.5 Pro hearing the audio **77.5%**; GPT-4o-audio **68.8%**. — [StressTest, arXiv 2505.22765, Table 2](https://arxiv.org/abs/2505.22765)

**Sarcasm**
- Qwen3-Omni-30B Thinking scored 63.1 macro-F1 on MUStARD++ with sound, picture and text; a specially trained model 72.1; a classic SVM 70.1. — [arXiv 2603.05275](https://arxiv.org/abs/2603.05275)
- One case where hearing helped: on 690 TV clips Gemini 2.0 Flash got 68.1% against 60.0% for transcript plus LLM. — [arXiv 2602.17598, Table 2](https://arxiv.org/abs/2602.17598)

**Measuring pitch and energy yourself**
- **SwiftF0:** 91.8 on a combined score across synthetic music, solo singing and synthetic speech with household noise 10 dB below the voice, against 79.0 for CREPE, 80.0 for pYIN, 76.1 for Praat. MIT licence. [author-run] — [arXiv 2508.18440](https://arxiv.org/abs/2508.18440), [repo](https://github.com/lars76/swift-f0)
- **RMVPE** is built to read a voice's pitch straight from a mix with music: 95.4% of frames right on MIR-1K straight from the mix, against 91.1% for CREPE and 77.3% for pYIN *after* the voice had been separated for them. Tested on singing, not talking. [author-run] — [arXiv 2306.15412](https://arxiv.org/abs/2306.15412)
- **Chat models are not pitch meters.** On naming a note, Gemini 3.1 Pro got 14.9%, Qwen3.5 Omni Plus 91.6%, a simple signal-processing method 95.8%. — [PitchBench, arXiv 2605.26176, Table 1](https://arxiv.org/abs/2605.26176)

**Worked example [calc]: one word's emphasis**
- Speaker's median pitch 180 Hz; the word "literally" peaks at 240 Hz. Rise = 12 × log2(240/180) = **5.0 semitones**.
- It is 3 dB louder than their average and lasts 470 ms against about 260 ms for their typical word.
- Written down: "'literally' +5 semitones, +3 dB, 1.8× length" is a measured claim. "Sounds excited" is a guess.

### Inferences
- Record delivery as numbers relative to the speaker, then let Claude interpret. If a feeling label is needed, get it by comparison ("more energetic than the clip's average line?").
- Stressed word = high on at least two of pitch, loudness and length, compared with neighbours. This rule is mine and needs testing on real clips.

### Gaps
- No tone-use test found for Gemini 4, GPT-6.3 Astra or Qwen3.8-Omni. The failures above are from models up to Gemini 3.x; newer ones may be better.
- WhiStress licence and emotion2vec's custom licence terms were not verified.
- Praat's Python wrapper, Parselmouth, is GPL-3.0 ([repo](https://github.com/YannickJadoul/Parselmouth)), which matters if you ship it inside a closed product.

---

## 8. Voice under music: separate first, or not?

### Takeaway
Do not separate by default. Modern recognisers handle quiet backing music well, and cleaning audio can make recognition worse. Separate when the music is loud or has singing, use the cleaned voice mainly to *find* where speech is, and keep the original for the words unless a check shows the cleaned version is better.

### Cited Findings
- Music under foreground speech costs top systems little: 2.63% to 3.96% WER on real online clips. — [RW-Voice-EQ §7.2](https://arxiv.org/abs/2607.14846)
- **Cleaning can hurt badly.** A speech denoiser made all four tested recognisers worse in every noise condition. With background noise at 10 dB: Whisper 8.82% → 25.83%, Parakeet 10.86% → 16.79%, Gemini 2.0 Flash 7.34% → 12.32%. (500 medical clips, one denoiser, not a music separator.) — [When De-noising Hurts, arXiv 2512.17562, §4](https://arxiv.org/abs/2512.17562)
- Better-sounding is not better for the machine: enhancement also changed downstream LLM decisions, and standard audio-quality scores did not predict it. — [arXiv 2608.30348](https://arxiv.org/abs/2608.30348)
- **Songs, the hard case, show mixed results.** Demucs before Whisper made whole-song lyrics *worse*: v2 37.8% → 44.5%, v3 35.5% → 48.0%. — [Jam-ALT, arXiv 2408.06370, Table 1](https://arxiv.org/abs/2408.06370)
- On a second lyrics set a better separator helped short clips (23.6% → 20.0%), though the authors warn it had been trained on those very songs, so the gain is overstated. On unseen songs it did nothing (21.0% → 21.1%). Clean studio vocals gave 14.2%, so separator artefacts cost words, and they can trigger invented text. — [arXiv 2506.15514, Table III](https://arxiv.org/abs/2506.15514)
- **The trick that worked on both sets:** use the separated voice only to decide *where* the singing is, then transcribe the **original** mix. Error fell from 23.0% to 20.4% and from 25.8% to 22.7%. — same paper, Table IV

**Tools**
- **Demucs:** MIT, about 1.5× the clip's length on CPU, no longer maintained. — [README](https://github.com/facebookresearch/demucs)
- **SAM Audio** (Meta, Dec 2025) separates a sound you describe. It uses Meta's own SAM License rather than a standard open one. — [Licence](https://github.com/facebookresearch/sam-audio/blob/main/LICENSE)

### Inferences
- Cheap test to choose: transcribe the original and the separated voice, and compare. If they agree, keep the original. If they differ, trust the one whose words align with higher confidence and re-check only those seconds.
- Older aligners (MFA, WhisperX) and one-voice pitch trackers are more fragile than recognisers, so separation is likelier to help them. Tools built for mixtures (RMVPE for pitch, FuseAlign for words) may avoid the need. Untested on talking under music.

### Gaps
- No study found that measures speech recognition with and without separation at controlled *music* levels. RW-Voice-EQ gives no loudness levels.
- No figures found for how separation affects breaths, pauses or word edges.

---

## 9. Models that hear directly versus transcript plus measurements

### Takeaway
For what was said and when, the pipeline wins on accuracy, timing and price. For open-ended questions ("does this joke land?", "what kind of laugh?") a model that hears adds something, with uneven reliability. Use both: measure first, and send short clips to a hearing model only for questions the numbers cannot answer.

### Cited Findings

| | Models that hear | Transcript + measurements |
|---|---|---|
| Words | Chat models trail: Gemini 3.1 Pro (high) 2.74%, Qwen3.5 Omni Flash 13.44% | Dedicated models 1.6 to 2.8% ([AA](https://artificialanalysis.ai/speech-to-text/non-streaming)) |
| Fillers and laughs | Good if prompted: Gemini 3.8 Flash 89.2 overall ([Nyra](https://github.com/nyrahealth/nyra_verbatim_speech_benchmark)) | Scribe v3 88.8; CrisperWhisper 2.0 90.7 |
| Word times | Google's own prompt example asks for MM:SS, whole seconds ([docs](https://ai.google.dev/gemini-api/docs/audio)) | 17 to 25 ms |
| Reasoning over the words | Open models lose to the same LLM reading a transcript; at 0 dB noise by up to 7.6% ([arXiv 2602.17598](https://arxiv.org/abs/2602.17598)) | Equal or better |
| Tone | Mostly follows the words (section 7) | Measurable, but the LLM must interpret |
| Surprises (odd laugh, accent, room) | Can notice what nobody measured | Only sees what you measured |

- Most speech LLMs behave as "expensive cascades": they form a transcript inside and reason from it. — [Cascade Equivalence, arXiv 2602.17598](https://arxiv.org/abs/2602.17598)
- **Long audio drifts.** Gemini 2.5 Pro's time-finding score fell from 62.6 to 16.1 past 15 minutes, and it once placed events at 27:48 in a clip 23:27 long. — [arXiv 2604.22245](https://arxiv.org/abs/2604.22245). A one-minute clip avoids this.
- Basic timing questions ("which sound starts first?") left four open models at 21 to 33% on audio alone, where guessing gives 25%. — [arXiv 2606.17417](https://arxiv.org/abs/2606.17417)
- **Limits:** GPT-6.3 Astra is the only OpenAI model that takes audio in the Responses API, up to 20 minutes per recording. — [OpenAI](https://developers.openai.com/api/docs/guides/audio-understanding)

**Cost of listening [calc]**, input only

| Model | $/hour | 60-second clip |
|---|---|---|
| Gemini Helium, 25 tokens/s at $1.50 per million | 0.14 | $0.002 |
| Gemini 4 Carbon at $4 per million | 0.36 | $0.006 |
| GPT-6.3 Astra, billed 1,200 tokens/min at $8 per million | 0.58 | $0.010 |
| Scribe v3 transcript | 0.20 | $0.003 |
| Cohere 2 Nano on your own laptop | electricity | about 3 to 4 seconds of CPU |

Prices: [Gemini](https://ai.google.dev/gemini-api/docs/pricing), [OpenAI](https://developers.openai.com/api/docs/pricing), both read 2026-12-30. Gemini's page lists one input price for these two models, so I assumed audio is billed the same as text. For short clips cost is not the deciding factor; output and thinking tokens will usually cost more than the audio.

### Inferences
- A sensible order: (1) voice detector, (2) verbatim transcript, (3) re-time with an aligner, (4) measure pitch, loudness, pace and gaps, (5) give Claude the table plus frames, (6) only for named open questions, send 5–10 second clips to a hearing model and ask for comparisons.
- If a hearing model contradicts a measurement about loudness, pitch direction or time, believe the measurement.

### Gaps
- No head-to-head found of GPT-6.3 Astra or Gemini 4 against a measured pipeline on how speech is delivered.
- Qwen3.8-Omni API price was not collected.

---

## 10. Best options: licence, Windows, CPU speed, price

### Takeaway
A fully local, commercially usable stack now exists and is fast enough for an ordinary laptop without a graphics card: Silero for speech, Cohere Transcribe 2 for words and times, FuseAlign v2 to re-time anything, Nemotron 3 for speakers. Its hole is Hindi, where a paid API or Tara is needed.

### Cited Findings

| Job | Pick | Licence | CPU and Windows | Watch out for |
|---|---|---|---|---|
| Find speech | [Silero VAD v6](https://github.com/snakers4/silero-vad) | MIT | Tiny, any CPU | Defaults hide gaps under 100 ms |
| Words + times, local | [Cohere Transcribe 2 / Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | Apache-2.0 | Via [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (MIT, has a Windows build guide) or llama.cpp | 14 languages, no Hindi, no custom name list, no speaker labels, word timing tested only in English, French and Dutch |
| Words, local, more languages | [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | Apache-2.0 | transcribe.cpp | Forcing the language causes inventions |
| Re-time any transcript | [FuseAlign v2](https://huggingface.co/Zyphra/zyphra-fusealign-v2) | Apache-2.0 | C++ version runs on CPU without Python; 0.55 s per short TIMIT clip on 16 threads ([repo](https://github.com/Zyphra/fusealign-multilingual)). Its README does not mention Windows | Clips over 30 s need rough times first |
| Speech sounds | [MFA](https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner) | MIT | CPU, slower than real time | Widen the beam; weak in noise |
| Who speaks | [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) | OpenMDW-1.1 | transcribe.cpp, 109 MB | 8 speakers maximum |
| Pitch | [SwiftF0](https://github.com/lars76/swift-f0) | MIT | small | One voice at a time |
| Words, API | [ElevenLabs Scribe v3](https://elevenlabs.io/docs/overview/capabilities/speech-to-text) | paid, [$0.20/h](https://elevenlabs.io/pricing/api), name list +$0.05/h | n/a | Re-time its output |
| Hinglish | Scribe v2/v3, [Tara](https://huggingface.co/Trelis/tara), Sarvam Saaras | paid / Apache-2.0 / paid | Tara is a Whisper model | Decide which script English words use |

**Measured laptop speed**, AMD Ryzen 7 PRO 4750U (a 2020 laptop chip), CPU only, [transcribe.cpp per-model pages](https://github.com/handy-computer/transcribe.cpp/tree/main/docs/models), Sept–Dec 2026, open-source project's own runs of compressed (GGUF) builds

| Model | × real time | 60-second clip [calc] |
|---|---|---|
| Nemotron 3 Diarization | 42 to 86 | about 1 s |
| Cohere 2 Nano | 17 to 23 | about 3 to 4 s |
| Parakeet TDT 0.6B v3 | 12 to 15 | about 4 to 5 s |
| Cohere 2 (2B) | 4.6 to 6.4 | about 9 to 13 s |
| Qwen3-ASR-1.7B | 2.3 to 3.1 | about 19 to 27 s |
| Whisper large-v3-turbo | 1.1 to 1.8 | about 34 to 54 s |

- Use the Q8_0 build or better when timing matters. — [Cohere v2 page](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/cohere-v2.md)
- **Not usable in a commercial product as published:** nyra's aligner and CrisperWhisper 2.0 (non-commercial research licence), the "Where Words Begin and End" aligner (CC-BY-NC-4.0).

### Inferences
- For a talking-head clip in English: Cohere 2 in verbatim mode with language on auto gives words, fillers and 10 ms times in one free pass. Add Scribe v3 only if laughs and breaths matter, since Cohere marks none.
- For any other provider's transcript, run FuseAlign v2 on it and discard the provider's times.

### Gaps
- Nothing here was installed or run by me. Windows support is stated by the projects for transcribe.cpp and WhisperX; for FuseAlign it is likely (PyTorch, CMake) but unconfirmed.
- FuseAlign needs the words spelled as spoken for best results; behaviour on Hinglish is untested.

---

## 11. Synthetic voices, and the law on copying a voice

### Takeaway
A style-copying tool should copy pace, pauses and emphasis, and never the voice itself without written consent. Detecting whether a reference used an AI voice is possible but unreliable on social clips, so treat it as a hint.

### Cited Findings
- **Detection:** released detectors make 10 to 44% errors (equal error rate) on nine public tests they were not trained on. A new model, AASIST4 (Dec 2026), reports 4.05% across fifteen. [author-run] — [arXiv 2612.23279](https://arxiv.org/abs/2612.23279)
- Chat models are poor at it: most rate both real and AI speech as very human. — [RW-Voice-EQ §6.2](https://arxiv.org/abs/2607.14846)
- **EU:** since 2 August 2026, whoever publishes a deepfake, voice included, must disclose it. — [AI Act Article 50](https://artificialintelligenceact.eu/article/50/); [Commission page](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content). Makers must mark synthetic audio in machine-readable form; the grace period for older systems ended 2 December 2026. — [Usercentrics summary of Regulation (EU) 2026/1744](https://usercentrics.com/knowledge-hub/eu-ai-act-high-risk-delay-article-50-transparency-consent/) (secondary source)
- **US:** no federal voice right yet. The NO FAKES Act cleared a Senate committee in June 2026 and was blocked on the floor on 30 September; not law as of 10 December. — [Tracker](https://www.afterlife.ai/no-fakes-act-explained) (secondary source)
- **Tennessee:** the ELVIS Act has protected voice since 1 July 2024. — [The Music Tech](https://themusic.tech/news/ai-singing-voices-law-consent-2026) (secondary source)
- **India:** the Bombay High Court found in 2024 that tools converting any voice into singer Arijit Singh's without permission violate his personality rights. — [Columbia case summary](https://globalfreedomofexpression.columbia.edu/cases/singh-v-codible-ventures/). A similar interim order for Shreya Ghoshal was reported on 18 December 2026. — [Bar and Bench](https://www.barandbench.com/news/voice-personal-to-singers-bombay-high-court-restrains-ai-use-of-shreya-ghoshals-voice-image). Both are interim orders, not final rulings.

### Inferences
- Storing "207 words a minute, pauses cut to 60 ms, last word of each line +4 semitones" describes a style. Storing a voice fingerprint or reference audio for cloning creates the legal exposure. Keep fingerprints only for the length of the analysis.

### Gaps
- This is background, not legal advice. Official texts for Tennessee and the US bill could not be opened (blocked), so those rest on secondary pages.
- Whether voice fingerprints count as biometric data under each law was not researched.

---

# Part 11: How AI hears music and sound effects

Research date: 2026-12-30. Use case: an agent studies a 10 to 60 second social video and must recover tempo, beats, sections, mood, instruments, each sound effect, loudness and how sound supports the cuts.

**Labels used**
- **[Independent]** tested by someone who did not build the model. **[Author claim]** the builder's own numbers. **[Vendor claim]** a company selling something. **[Measured here]** our own small synthetic test.
- Every measured-here number comes from audio we synthesised: clean kick, snare, hat, bass, chords and a voice-like signal. Real reels are messier. Treat them as "how the method behaves", not "how well it will do on a reel".

---

## 1. The basics: what do loudness, frequency and spectrograms tell you?

### Takeaway
Sound is one line of numbers over time. Every tool here re-draws that line so one property (rhythm, harmony, texture, loudness) becomes easy to see. The key limit is a trade: fine pitch detail costs timing detail, and the reverse.

### Cited Findings

**Sample, frequency, decibel**
- Audio is a list of air-pressure readings, usually 44,100 or 48,000 per second. Frequency is how many times per second the wave repeats (A above middle C = 440 Hz). Each octave doubles it. (Textbook background; the course notes linked below cover it.)
- Decibels are ratios on a log scale. Twice the amplitude is +6.02 dB; a music bed "ducked by 12 dB" is at one quarter of its amplitude (10^(-12/20) = 0.25). (Arithmetic.)

**Spectrogram (short-time Fourier transform, STFT)**
- Cut the sound into short overlapping windows, and ask each window how much energy sits at each frequency. Stack the answers side by side: time runs left to right, frequency bottom to top, brightness is energy. Window length sets the time/frequency trade — [FMP Notebooks, STFT](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C2/C2_STFT-Basic.html)
- **Worked example [Measured here]**, 44.1 kHz, two notes a semitone apart (A4 440 Hz, A#4 466 Hz):

| Window (samples) | Window length | Frequency step | Can it see two notes? |
|---|---|---|---|
| 1,024 | 23 ms | 43.1 Hz | No, one blob |
| 2,048 | 46 ms | 21.5 Hz | No |
| 4,096 | 93 ms | 10.8 Hz | Not cleanly |
| 8,192 | 186 ms | 5.4 Hz | Yes |

  So a picture sharp enough to name notes smears a drum hit across almost 6 video frames. Good analysis uses at least two spectrograms.

**What each view reveals**

| View | Plain idea | Shows | Hides |
|---|---|---|---|
| Waveform | Raw loudness over time | Hits, silence, clipping | Which instrument |
| Mel spectrogram | Frequency squeezed the way ears hear | Texture, voice, whooshes, risers | Exact notes |
| Constant-Q (CQT) | One row per note, long windows low, short windows high | Melody, bass, chords | Sharp bass timing |
| Chroma | All octaves folded into 12 note names | Chords, key | Octave, instrument |
| Onset strength | How much energy *rose* since the last step | Drum hits, note starts, rhythm | Slow swells |
| Self-similarity matrix | Every moment compared with every other | Repeats and section changes | What the section is |

- Constant-Q: the band around each note narrows for lower notes and halves per octave (about 21.4 Hz wide at MIDI note 66, under 10.7 Hz an octave lower), which is why low notes need long windows — [FMP, log-frequency spectrogram and chromagram](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C3/C3S1_SpecLogFreq-Chromagram.html). Our arithmetic: separating semitones needs about 408 ms of sound at low E (41 Hz) and about 13 ms at high E (1,319 Hz).
- Chroma folds pitches that differ by octaves into 12 classes, because listeners hear octaves as "the same note" — [same page](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C3/C3S1_SpecLogFreq-Chromagram.html). **Example [Measured here]**: a C major chord gave C 0.28, E 0.26, G 0.24, everything else at most 0.06. A minor gave A 0.28, C 0.25, E 0.24. They share two of three notes, which is exactly why software confuses a key with its relative minor.
- Onset strength ("spectral flux"): subtract each spectrogram column from the next, keep only increases, add them up. Peaks are hits — [FMP, spectral novelty](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C6/C6S1_NoveltySpectral.html)
- Self-similarity: steady sections show as blocks, repeated passages as diagonal stripes — [FMP, self-similarity](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C4/C4S2_SSM.html). Sliding a small checkerboard pattern down the diagonal gives a peak where one section turns into another — [FMP, novelty segmentation](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C4/C4S4_NoveltySegmentation.html)

### Inferences
- For a 15 second reel, compute: a mel spectrogram at 10 ms steps for effects, a CQT/chroma for harmony, a 1 ms energy envelope for exact hit times, and loudness curves. All of this runs in seconds on a laptop with free libraries.

### Gaps
- None material.

---

## 2. Beats, downbeats and tempo

### Takeaway
**Beat This!** (2024, MIT licence, runs on a normal CPU) is still the best practical choice and the reference point in late 2026. **SheetSage2** (September 2026) beats it on downbeats but its weights are non-commercial. Whatever tool you use, its published score says little about frame accuracy, so correct and refine the times yourself.

### Cited Findings

**How it works**
- Step 1, a neural network looks at a spectrogram and outputs, many times a second, "chance this is a beat". Step 2 turns that curve into beat times. Older systems add a rule-based tracker (a dynamic Bayesian network, DBN) that insists on steady tempo — [SMC Blind Spot, arXiv 2605.12287, 12 May 2026](https://arxiv.org/html/2605.12287)
- Beat This! drops the DBN. It takes 30 s of mono audio at 22.05 kHz, makes 50 columns per second (one every **20 ms**), uses about 20 million parameters, and keeps any local peak above 0.5 — [Beat This!, arXiv 2407.21658, section 3](https://arxiv.org/html/2407.21658v1)
- A *downbeat* is beat 1 of the bar. It matters more to editors than plain beats because chord changes, drops and big cuts tend to land there. (General music knowledge.)

**Scores**

| System | GTZAN beat F1 | GTZAN downbeat F1 | Source |
|---|---|---|---|
| Beat This! | 89.1 | 78.3 | [Table 2, author claim](https://arxiv.org/html/2407.21658v1) |
| Beat This!, small (8 MB file) | 88.8 | 77.2 | [same](https://arxiv.org/html/2407.21658v1) |
| Hung et al. (previous best) | 88.7 | 75.6 | [same](https://arxiv.org/html/2407.21658v1) |
| Beat This! retested by the SheetSage2 team | 89.01 | 78.28 | [YuE2 report, Table 8, independent retest](https://arxiv.org/pdf/2609.33757) |
| SheetSage2-AR (Sept 2026) | 86.27 | **80.45** | [Table 8, author claim](https://arxiv.org/pdf/2609.33757) |
| madmom | 86.07 | 64.65 | [Table 8, independent of madmom](https://arxiv.org/pdf/2609.33757) |
| Beat This! Live (real time, Nov 2026) | 86.7 | 74.1 | [abstract, author claim](https://arxiv.org/abs/2611.34277) |
| BeatNet+ (real time) | 80.6 | 56.5 | [same abstract](https://arxiv.org/abs/2611.34277) |

- Music style matters more than model choice. Beat This! beats/downbeats F1: Ballroom 97.5/95.3, pop (Harmonix) 95.8/90.7, piano classical (ASAP) 76.3/61.2, deliberately hard SMC set 62.7 — [Table 1](https://arxiv.org/html/2407.21658v1)
- All-In-One (2023) on pop: beat F1 .958, downbeat .915 on the Harmonix set — [All-In-One paper, Table 1, author claim](https://arxiv.org/pdf/2307.16425)
- On SMC the same tracker's DBN step *hurt* beat placement (0.627 to 0.576) while improving consistency; madmom's default lowest tempo of 55 BPM made 21% of those songs impossible to get right — [2605.12287, sections 5.4.1 and 5.4.2, independent](https://arxiv.org/html/2605.12287)
- Failures are confident. On total failures the network still produced strong peaks (0.931 against 0.998 on good tracks), at the wrong places: guitar attacks, piano keys, **vocal entries** — [same, section 5.3](https://arxiv.org/html/2605.12287)

**What "±70 ms" means for editing**
- The usual F score counts a beat as correct if it lies within ±70 ms of the human label — [mir_eval source, default threshold 0.07](https://raw.githubusercontent.com/mir-evaluation/mir_eval/main/mir_eval/beat.py). The authors note labels themselves are imprecise — [Beat This!, section 3.3](https://arxiv.org/html/2407.21658v1)
- Arithmetic: one frame is 41.7 ms at 24 fps, 33.3 ms at 30 fps, 16.7 ms at 60 fps. So ±70 ms is ±1.7, ±2.1 and ±4.2 frames. A 0.95 score can still mean every cut is visibly early or late.
- **[Measured here]** librosa 1.0's classic tracker placed beats a steady **36 ms late** (more than one frame at 30 fps) on perfectly regular synthetic music. For six tempos where it found the right pulse:

| Beat times used | F at ±70 ms | F at ±33 ms (1 frame) | F at ±17 ms (half a frame) |
|---|---|---|---|
| As reported | 0.93 | 0.36 | **0.01** |
| Minus a fixed 36 ms | 0.93 | 0.92 | **0.92** |
| Each beat snapped to the steepest nearby loudness rise | 0.86 | 0.81 | 0.77 |

  Lesson: measure a tool's fixed offset once on a click track and subtract it. Snapping each beat to the nearest hit helps on clean audio but gets pulled off target when other hits sit nearby.

**Half and double tempo**
- 70 and 140 BPM share the same hits, so software often picks the wrong one. Two scores exist for this reason: CMLt needs the right level, AMLt also accepts half or double. High AMLt with low CMLt means "right pulse, wrong speed" — [2605.12287, section 2.2](https://arxiv.org/html/2605.12287)
- Using madmom to check 764 generated songs against their target tempo, 95.68% matched if half, double, a third or triple were allowed, only 75.92% at the exact level — [YuE2 report, Appendix D](https://arxiv.org/pdf/2609.33757)
- **[Measured here]** librosa on 15 s clips: with a plain four-beat drum pattern, 6 of 8 tempos right and 2 halved (140 read as 69.8, 174 as 86.1). With a syncopated pattern, 3 right and 5 halved. With chords only and no drums, 0 of 8: it reported the *bar* rate (120 read as 30).

**Tempo changes**
- A single tempo number assumes the song never changes. Beat This! deliberately predicts no global tempo for this reason — [section 2](https://arxiv.org/html/2407.21658v1)
- **[Measured here]** a clip going from 100 to 130 BPM halfway: librosa reported 129.2 BPM and scored 0.27 on the first half, 1.00 on the second. Reading back only the headline number would hide that half the clip is wrong.

**Do not rebuild a beat grid from a rounded tempo**
- **[Measured here]**, arithmetic: true 120 BPM, grid at 120.5 drifts 62 ms in 15 s and 124 ms in 30 s. Pass the list of beat times, not just the BPM.

**Short clips (10 to 30 s)**
- Beat This! was trained on 30 s windows. An independent port found that shrinking the window to about 10 s raised spurious beats from 316 to 405 across 26 instrumentals, because the longer window carries the beat through passages with no drums — [musetric model card, Oct 2026](https://huggingface.co/musetric/beat-this-onnx)
- **[Measured here]** librosa with drums: F70 was 0.84 at 10 s, 0.89 at 15 s, 0.87 at 30 s. Length mattered less than whether there were drums.

**Music hidden under a voice**
- **[Measured here]**, 15 s clips, drum pattern, voice louder than the music by:

| Voice over music | F at ±70 ms | Tempo right (of 8) |
|---|---|---|
| No voice | 0.89 | 6 |
| +6 dB | 0.88 | 7 |
| +12 dB | 0.59 | 3 |
| +18 dB | 0.51 | 3 |

  The cliff sits between +6 and +12 dB. TV research recommends voice at least 10 LU above music (section 7), so a well-mixed voice-over sits roughly on that cliff. Separate the voice out first.

**Speed, licence, platform**

| Tool | Licence, code / weights | CPU and Windows | Speed |
|---|---|---|---|
| Beat This! | [MIT for code and weights](https://github.com/CPJKU/beat_this); README warns some training files were copyrighted and leaves that risk to the user | Yes, `pip install beat-this`, needs PyTorch | 4:32 song in 5.1 s, 9 s clip in 1.8 s, Apple M4 CPU — [Rust port's docs, independent](https://docs.rs/crate/beat-this/1.0.0) |
| Beat This! ONNX / Rust / C++ ports | MIT | Yes, no PyTorch | Same song 4.6 s — [same](https://docs.rs/crate/beat-this/1.0.0) |
| BeatNet | [CC BY 4.0](https://github.com/mjhydri/BeatNet) | Depends on madmom, which needs patching on Python 3.10+ — [README](https://raw.githubusercontent.com/mjhydri/BeatNet/main/README.md) | Real time |
| madmom | Code BSD-style, **models CC BY-NC-SA** — [LICENSE](https://raw.githubusercontent.com/CPJKU/madmom/main/LICENSE) | PyPI version is old | Fast |
| All-In-One | [MIT code](https://github.com/mir-aidj/all-in-one); last updated May 2024 | Windows needs one dependency built from source — [README](https://raw.githubusercontent.com/mir-aidj/all-in-one/main/README.md) | 33 min of music in 73 s on an RTX 4090 |
| SheetSage2 | **CC BY-NC 4.0** weights — [model card data, updated 2026-12-08](https://huggingface.co/m-a-p/SheetSage2) | A tuned version needs 2.9 GB, GPU recommended — [repo](https://github.com/anime-song/SheetSage2-Refined) | Not found |

### Inferences
- Best path for a commercial tool: Beat This! ONNX, on audio with the voice removed, times corrected by a measured offset, half/double checked against drum spacing, output as a list of times with "beat number in bar".
- For frame-exact edits, the target is usually the *hit you hear*, not the theoretical beat. Keep both.

### Gaps
- No published score for beat tracking at ±17 or ±33 ms on real music, and none for music under speech. Our numbers are synthetic and only cover librosa. We did not run Beat This! (no weights downloaded), so its own fixed offset is unknown.
- CPU time on Windows not found.

---

## 3. Sections: intro, build, drop, chorus, phrases

### Takeaway
Software can find where sections change to within half a second about 7 times in 10 on full pop songs, and names them right about 8 in 10. Dance-music "build" and "drop" need a model trained for them. On a 15 second reel, a simple loudness and bass curve on the beat grid is more dependable than any of these.

### Cited Findings
- **How it works:** a pretrained music network turns each moment into a fingerprint; a second network marks boundaries and labels. SongFormer mixes 30 s and 420 s views so it sees both detail and the whole song — [SongFormer README](https://raw.githubusercontent.com/ASLP-lab/SongFormer/main/README.md)

| System | Boundary within 0.5 s | Within 3 s | Label right | Source |
|---|---|---|---|---|
| SongFormer | 0.703 | 0.784 | 0.795 to 0.807 | [Table II, HarmonixSet, author claim, v3 April 2026](https://arxiv.org/html/2510.02797) |
| SheetSage2-AR | 0.680 | 0.829 | 0.805 | [YuE2 Table 8, author claim](https://arxiv.org/pdf/2609.33757) |
| All-In-One | 0.596 | 0.730 | 0.740 | [SongFormer Table II, independent of All-In-One](https://arxiv.org/html/2510.02797) |
| Gemini 2.5 Pro (general model) | **0.423** | **0.813** | 0.748 | [same](https://arxiv.org/html/2510.02797) |

- The Gemini row is the whole story of general audio models in one line: roughly right within 3 seconds, poor within half a second. The authors call its time resolution "too coarse for precise boundary detection" — [section I](https://arxiv.org/html/2510.02797)
- **Dance music:** SongFormer's pop labels scored 0.148 for labels on dance tracks; EDMFormer, trained on 98 labelled tracks with build / drop / breakdown labels, scored 0.883 for labels and 0.616 for boundaries at 0.5 s — [EDMFormer, March 2026, author claim, small dataset](https://arxiv.org/html/2603.08759v1). Dance structure is driven by brightness, hit density and bass energy rather than chords or lyrics — [same](https://arxiv.org/html/2603.08759v1)
- A drop is a build of tension followed by the bassline coming back in — [Yadati et al., ISMIR 2014](https://archives.ismir.net/ismir2014/paper/000297.pdf). Their method finds section changes first, then checks each for drop-like rhythm and sound, and its average F1 was 0.61 with a 3 s window and 0.71 with 15 s, far too loose for editing.
- Cost: SongFormer 2 to 4 s per song, All-In-One 9 to 12 s, Gemini 2.5 Pro 30 to 90 s, on one L40 GPU — [Table III](https://arxiv.org/html/2510.02797). SongFormer is CC BY 4.0 — [LICENSE](https://raw.githubusercontent.com/ASLP-lab/SongFormer/main/LICENSE) — but it downloads MuQ weights, which are **CC BY-NC 4.0** — [MuQ README](https://raw.githubusercontent.com/tencent-ailab/MuQ/main/README.md)

### Inferences
- **Worked recipe for a short clip:** put loudness, bass energy (below 120 Hz), brightness and hits-per-beat on the beat grid, one row per bar. At 120 BPM a bar is 2 s, a 4-bar phrase 8 s, so a 15 s reel holds about 7 bars and two phrases. A build shows brightness and hit density rising while bass drops out; the drop is the bar where bass jumps back. Section changes on multiples of 4 bars are more believable than ones that are not.
- Label sections by function ("bass out, riser in, 2 bars") rather than "chorus", since a reel usually uses an excerpt.

### Gaps
- All published tests use whole songs. Nothing found on 10 to 30 s excerpts, or with speech on top.

---

## 4. Key, chords, melody, instruments, genre, mood

### Takeaway
Key is right about 7 to 8 times in 10, simple chords about 8 in 10 on pop, genre is good for broad labels, mood is a soft opinion, and *listing instruments* is the least trustworthy.

### Cited Findings

**Key**
- Classic method: average the chroma, compare it with 24 stored profiles, pick the closest. **[Measured here]** on a C-Am-F-G loop it answered C major (0.886) with A minor second (0.732), and still did with a voice 6 dB louder on top (0.867).
- The common "MIREX" score gives part marks: full for correct, 0.5 for a fifth away, 0.3 for the relative key, 0.2 for the parallel key. So 72% is not "72% exactly right". — [Korzeniowski and Widmer 2017, evaluation section](https://arxiv.org/pdf/1706.02921)

| Method | GiantSteps (dance) score | Source |
|---|---|---|
| Krumhansl template | 53.4 on a different set (FMAKv2) | [S-KEY paper, independent](https://arxiv.org/html/2501.12907) |
| madmom | 71.0 | [same](https://arxiv.org/html/2501.12907) |
| S-KEY (1M songs), [MIT](https://github.com/deezer/skey) | 72.1 | [same, author claim](https://arxiv.org/html/2501.12907) |
| SheetSage2-AR | 77.7 | [YuE2 Table 8, author claim](https://arxiv.org/pdf/2609.33757) |
| keysh (Dec 2026) | 76.0, exactly right 71.8% | [model card, self-reported; weights CC BY-NC-SA](https://huggingface.co/dmckean44/keysh) |

**Chords**
- Major/minor only: 83.8 to 90.1% on pop-style sets, 64.5% on jazz for SheetSage2-AR — [YuE2 Table 8](https://arxiv.org/pdf/2609.33757). Accuracy falls as the vocabulary grows: one April 2026 transformer gets 86.7% on major/minor, 78.6% on sevenths, 73.2% on four-note chords — [arXiv 2604.24386, author claim](https://arxiv.org/html/2604.24386)

**Melody**
- SheetSage2-AR vocal melody F1 82.5 on pop, 67.1 on rock, with a 50 ms start tolerance and octave ignored — [YuE2 Table 8](https://arxiv.org/pdf/2609.33757). Free light option: [Basic Pitch, Apache 2.0](https://github.com/spotify/basic-pitch); it scored 98.7% on single notes and 61.0% on naming all notes in a chord — [PitchBench, Nov 2026 version, independent](https://arxiv.org/html/2605.26176)

**Instruments, genre, mood**
- Best music encoder now is MERT2 (Sept 2026, weights [CC BY-NC](https://huggingface.co/m-a-p/MERT-v2-30s)). On the MTG-Jamendo tags: instrument AP 22.9 (ROC 80.3), mood AP 16.7 (ROC 79.4), genre AP 21.2 (ROC 88.0). On ten broad genres (GTZAN) accuracy 90.7 to 91.7% — [YuE2 Table 6, author claim](https://arxiv.org/pdf/2609.33757)
- Plain reading of those numbers: ROC says it ranks right tags above wrong ones most of the time; AP near 20 says that if you *trust the list it returns*, much of it is wrong. Good for ranking candidates, bad for asserting "there is a cello".
- Essentia's ready-made mood, genre and instrument models are convenient but the library is [AGPL](https://github.com/MTG/essentia) and the models are **CC BY-NC-SA** — [Essentia licensing](https://essentia.upf.edu/licensing_information.html)

### Inferences
- For choosing replacement music, tempo, energy shape, brightness, bass weight, drum density and broad genre carry most of the value. Exact chords matter only when *composing* a match or layering tonal effects in key.
- Report mood with a few adjectives plus the measured evidence ("118 BPM, minor, dark: little energy above 5 kHz"), so the next agent can disagree.

### Gaps
- No human-agreement figure for mood labels on short clips was found.
- No test of these taggers with voice on top.

---

## 5. Separating the mix into parts

### Takeaway
Splitting music into voice, drums, bass and other is now very good, especially voice. Splitting a video's sound into speech, music and *effects* is much weaker, and effects are the weakest part. Licences for weights are the main trap.

### Cited Findings

**How it works and what the score means**
- Networks such as BS-RoFormer look at the spectrogram in frequency bands and predict, for each point, how much belongs to the voice; the result is turned back into sound. SAM Audio works differently: it *generates* the requested sound — [SAM Audio, section 3](https://arxiv.org/html/2512.18099v1)
- SDR (dB) compares wanted signal with everything wrong. 10 dB means errors carry one tenth of the power of the sound; 6 dB about a quarter; 20 dB one hundredth. (Arithmetic.)
- SDR does not match listening well; listening studies confirm poor agreement — [SAM Audio, section 2](https://arxiv.org/html/2512.18099v1)

**Voice / drums / bass / other**

| Model | Vocals | Drums | Bass | Other | Test set | Source |
|---|---|---|---|---|---|---|
| BS-RoFormer, 124 bands (July 2026) | 12.33 | | | | MVSep Multisong, 100 songs | [MVSep, vendor-run test](https://mvsep.com/en/algorithms) |
| SC-Former, one model, 4 parts | 11.54 | 14.74 | 15.50 | 9.12 | same | [same](https://mvsep.com/en/algorithms) |
| Best MVSep ensemble (20 Nov 2026) | 12.48 | 14.33 | 14.85 | 9.16 | same | [same](https://mvsep.com/en/algorithms) |
| HT-Demucs fine-tuned (2022) | 8.33 | 11.24 | 12.05 | 5.74 | same | [same](https://mvsep.com/en/algorithms) |
| Mel-RoFormer, MUSDB + extra data | 13.29 | | | | MUSDB18-HQ | [Mel-RoFormer paper, author claim, weights not public](https://arxiv.org/html/2409.04702) |

- Artefacts: MVSep reports "fullness" (nothing missing) against "bleedless" (nothing leaking) and models trade one for the other; several entries are labelled "but noisy" — [same page](https://mvsep.com/en/algorithms). Typical faults to expect: watery cymbals, voice echoes left in the music, softened drum attacks. (The list of faults is practitioner knowledge, not sourced.)

**Speech / music / effects** (called cinematic separation)

| Model | Music | Speech | Effects | Size | Source |
|---|---|---|---|---|---|
| DBS-TIGER (Oct 2026) | 7.78 | 15.90 | **6.70** | 1.0M parameters | [arXiv 2610.14993, SI-SDR on DnR v2, author claim](https://arxiv.org/html/2610.14993) |
| TIGER (2025) | 5.14 | 13.51 | 3.66 | 1.4M | [same table](https://arxiv.org/html/2610.14993) |
| MRX (2022) | 4.20 | 12.30 | 5.70 | 30.5M | [same table](https://arxiv.org/html/2610.14993) |
| BandIt Plus | 9.18 | 15.64 | 9.69 | | [toolkit list; different metric, do not compare](https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/docs/pretrained_models.md) |

- Speech comes out about 9 dB cleaner than effects.
- The training data mixes random speech, music and effects. SAM Audio's authors warn that random mixing makes unrealistic scenes — [section 3](https://arxiv.org/html/2512.18099v1). Designed whooshes and risers sit between "music" and "effect", so expect them to land in either output.

**Licences**

| Model | Code | Weights | Commercial use? |
|---|---|---|---|
| Demucs | [MIT](https://github.com/adefossez/demucs) | "The license of the weights is not clear"; the 6-part version "likely" non-commercial — [README, repo updated Oct 2026](https://raw.githubusercontent.com/adefossez/demucs/main/README.md) | **Unclear** |
| Mel-RoFormer vocals (Kimberley Jensen) | MIT toolkit | [MIT per model card](https://huggingface.co/KimberleyJSN/melbandroformer) | Looks fine; training data not documented |
| DBS-TIGER, TIGER | Apache 2.0 / MIT | [Apache 2.0](https://huggingface.co/JusperLee/DBS-TIGER-DnR/raw/main/README.md) | Yes |
| Bandit v2 | [Apache 2.0](https://github.com/kwatcharasupat/bandit-v2) | [CC BY-SA 4.0](https://zenodo.org/records/12701995) | Yes, share-alike |
| SAM Audio | [SAM License](https://raw.githubusercontent.com/facebookresearch/sam-audio/main/LICENSE) | same, access by request | Allowed by the text we read; bans military, weapons and similar uses, requires passing the licence on |

**Running it**
- `python-audio-separator` (MIT) wraps most RoFormer models, installs on Windows, runs on CPU; its DirectML mode for AMD/Intel cards is experimental and RoFormers fall back to CPU there — [README](https://raw.githubusercontent.com/nomadkaraoke/python-audio-separator/main/README.md)
- Demucs on CPU takes about 1.5 times the length of the track, so a 30 s reel is about 45 s — [Demucs README](https://raw.githubusercontent.com/adefossez/demucs/main/README.md)

### Inferences
- Order that makes sense: (1) speech / music / effects split, (2) beats, key and chords on the music part, (3) effects search on *both* the effects part and the music part.
- Use separated parts to *measure*, not to redistribute (section 11).

### Gaps
- RoFormer time on a Windows CPU not found.
- No separation score on real short-form social audio, and none for designed transition sounds.

---

## 6. Sound effects: finding them, timing them, telling them apart

### Takeaway
Text-prompted detectors can find "a whoosh" and mark when, at 40 ms steps, and are free to use. Nothing found is built for editing sound design. Simple shape rules separate whoosh, riser and impact well, and those three need three different timing rules.

### Cited Findings

**Text-prompted detection**
- **PE-A-Frame** (Meta, Dec 2025, **Apache 2.0**): type any description, get start and end times. It produces one fingerprint every **40 ms** and compares it with the text; sizes 450M, 560M, 1.4B — [model card](https://huggingface.co/facebook/pe-a-frame-base/raw/main/README.md)
- It scored best on "target-present" timing across the authors' tests: 0.61 on AudioSet-Strong (407 sound types), 0.58 on DESED (10 household sounds), 0.22 on UrbanSED — [PE-AV paper, Table 13, PSDS1-T, author claim](https://arxiv.org/pdf/2512.19687v1)
- What the score forgives: the PSDS1 setting needs only 70% overlap between predicted and true spans — [same paper, section 5](https://arxiv.org/pdf/2512.19687v1). The other common measure accepts starts within ±200 ms, which is 6 frames at 30 fps — [DCASE 2023 Task 4 rules](https://dcase.community/challenge2023/task-sound-event-detection-with-weak-labels-and-synthetic-soundscapes)
- Bolting a frame-level locator onto an audio language model lifted start/end questions from 53.5% to 82.6% right — [arXiv 2609.15215, Sept 2026, author claim](https://arxiv.org/html/2609.15215). Detection by a specialist plus reasoning by a language model beats either alone.

**Text-prompted separation: SAM Audio** (Meta, Dec 2025)
- Prompt by text, by clicking an object in the video, or by marking a time span; returns the sound and everything else — [README](https://github.com/facebookresearch/sam-audio)
- Human ratings out of 5: effects 3.28 to 3.62, music 3.87 to 4.22, studio instruments 4.24 to 4.49. Rating 3 means "target maybe half present" — [README table](https://github.com/facebookresearch/sam-audio) and [rating scale, paper appendix](https://arxiv.org/html/2512.18099v1). **The small model scored highest on effects (3.62)**, so bigger is not better here.
- No successor found as of 30 December 2026. A bug that ignored predicted time spans was fixed in May 2026 — [commit log](https://github.com/facebookresearch/sam-audio/commits/main)
- Cost: a 15 s clip takes 0.67 to 0.70 s on an RTX 5090 with the small model and 6.8 to 8.5 GB of video memory; the large model 1.05 to 1.57 s and 9.4 to 17.8 GB — [independent C++ port](https://huggingface.co/audio-cpp/SAM-Audio-GGUF/raw/main/README.md). GPU recommended; no CPU timing found.

**Whoosh, riser, impact: how to tell them apart**

| | Whoosh | Riser | Impact |
|---|---|---|---|
| Loudness shape | Swells then fades | Climbs, then stops | Instant start, long tail |
| Brightness | Up then down | Steady climb | Bright click, then dull |
| Bass share | Low | Low | High |
| What should hit the cut | The **peak** | The **end** | The **start** |

- **[Measured here]** on synthetic sounds: whoosh peaked 62% of the way through after a 309 ms swell; riser peaked at 98%; impact peaked 5 ms after starting with 95% of its energy below 120 Hz. Three if-statements on those numbers sorted 60 of 60 varied synthetic sounds. That is an easy test (same generator), but it shows the shapes really are distinct.
- **[Vendor claim, 27 Dec 2026]** one editing company measured 1,265 of its own sounds (AI-generated, so not typical packs). Median time from file start to loudest point: 567 whooshes **0.9 s** (half between 0.6 and 1.4 s), 485 impacts **0.1 s**, 213 risers **1.8 s** — [PremiereCopilot blog](https://www.premierecopilot.com/en/blog/transition-sound-effects-premiere-pro). Dropping a whoosh with its first frame on the cut lands the hit about 23 frames late at 25 fps — [same](https://www.premierecopilot.com/en/blog/transition-sound-effects-premiere-pro). The same page notes guides disagree on "peak on the cut" against "one or two frames after".

**Finding effects under music**
- Method: line up all bars, take the middle value for each moment of the bar, subtract it. What repeats (the loop) vanishes; what happens once (the effects) stays.
- **[Measured here]** 16 s loop at 120 BPM with four effects, voice 6 dB louder on top: whoosh peaks found within 10 to 20 ms, riser end within 20 ms, impact 60 ms late because it landed on a kick drum. Low sounds are slow to pin down: one cycle of 50 Hz lasts 20 ms.
- **[Measured here]** librosa's onset times ran 6 to 27 ms late on plain snare hits; snapping to the steepest rise of a 1 ms envelope brought all of them within 0.5 ms.

**Is there anything made for editing sound design?**
- Closest dataset: **SFX-Moment**, 16,942 e-commerce videos, 39,670 moments, 356 effects, with tags such as "transition" (49 effects, average 2.2 s) and "surprise". It is for *adding* effects, not detecting existing ones, and the best model reached only 12.8 mAP at 0.5 overlap — [D&M, arXiv 2408.13226](https://arxiv.org/html/2408.13226)
- The industry label system is UCS. A 2026 academic set maps 58,057 clips to it; its catch-all "DESIGNED" group has 1,840 — [arXiv 2606.05571](https://arxiv.org/html/2606.05571). We found no per-class score for whooshes.
- An open-source agent skill, **reav** (MIT, Dec 2026), already reverse-engineers videos including sound. Its own notes list risers, whooshes and impacts as things for the agent to look for, compare cuts-on-beat with chance, and say tempo "reads poorly under speech" — [sound guide](https://github.com/kunchenguid/reav/blob/main/skills/reav/references/lenses/sound.md). From what we read it measures loudness, brightness, tempo and onsets, and does not run an effects detector.

### Inferences
- **Layered sounds** (whoosh + sub hit + click) should be reported as one event with parts, each with its own anchor time, since that is how an editor rebuilds them.
- A workable detector: (1) candidates from loop-subtraction and onset peaks, (2) PE-A-Frame scores for a fixed prompt list ("whoosh", "riser", "deep impact", "pop", "click", "glitch", "camera shutter"), (3) shape rules to confirm the type, (4) exact anchor from the 1 ms envelope, (5) check against cut times.

### Gaps
- No accuracy figure anywhere for whoosh / riser / impact detection on real edits. This is the largest hole in the field for this use case, and an opening.
- Not tested: PE-A-Frame or SAM Audio on designed sounds.

---

## 7. Loudness, dynamics, ducking and fades

### Takeaway
Overall loudness and peaks are exact measurements. Ducking can be recovered from a finished mix if you look at a frequency band the voice does not use. Looking at total loudness misleads you.

### Cited Findings
- **LUFS** is loudness weighted like human hearing. Three windows: momentary 0.4 s, short-term 3 s, integrated over the whole piece, ignoring blocks below -70 LUFS and blocks more than 10 LU below the average — [EBU Tech 3341](https://tech.ebu.ch/docs/tech/tech3341.pdf)
- **Worked example [Measured here]**: a 997 Hz tone peaking at -20 dBFS read **-23.0 LUFS** in one channel and **-20.0** in both. ffmpeg and pyloudnorm agreed within 0.1.
- **True peak:** the smooth wave can rise above its samples. **[Measured here]** a tone at a quarter of the sample rate had a sample peak of -3.01 dBFS but a true peak of 0.02 dBTP: 3 dB hidden. European broadcast limits true peak to -1 dBTP and targets -23 LUFS — [EBU R 128, Nov 2023](https://tech.ebu.ch/docs/r/r128.pdf)
- **Loudness range (LRA)** is the spread between a low and a high percentile of loudness. A single loud hit or a final fade barely changes it — [EBU Tech 3342](https://tech.ebu.ch/docs/tech/tech3342.pdf). So on a 15 s reel LRA says little; send the short-term curve instead.
- **Platforms:** TikTok, Instagram and Facebook publish **no** loudness target; numbers online are estimates (rechecked 5 Nov 2026) — [Fora Soft](https://www.forasoft.com/learn/audio-for-video/articles-audio/lufs-targets-per-platform-2026). -14 LUFS with -1 dBTP is a common convention, not a rule.
- **How far below the voice should music sit?** In a listening test with 22 people, at least **10 LU** below commentary for music and 15 LU for ambience; non-experts wanted about 4 LU more than experts — [Torcoli et al., JAES 2019](https://cris.fau.de/publications/234640600)

**Recovering ducking from the finished mix**
- **[Measured here]** music pulled down under a voice between 5 and 11 s:

| True duck | Change in *total* level | Estimate from the bass band (below 90 Hz) |
|---|---|---|
| -6 dB | -1.4 dB | -6.0 dB |
| -12 dB | -2.9 dB | -12.0 dB |
| -18 dB | -5.0 dB | -18.0 dB |

  How: compare each beat's bass level with the same beat of the bar in the unducked part. Start time found to the nearest beat.
- Why it is easier here than in real life: our voice had no energy below 90 Hz, the loop repeated exactly, and there was no limiter on the final mix. Deep voices, sparse bass or heavy limiting will blur it. The fallback is to separate the music first and measure that.
- Research on undoing a mix warns that many different settings give the same result, so the exact recipe cannot be uniquely recovered — [mixing-graph study, arXiv 2509.15948](https://arxiv.org/html/2509.15948v1) ("ill-posed and underdetermined").

**Fades**
- Fit a straight line to the short-term level in dB: a steady slope is an exponential fade; a curve that dives at the end is a linear one. Report start, end and shape. (Our method; not separately tested.)

### Inferences
- Useful output for an editor agent: "voice 11 dB above bed while speaking; bed drops 12 dB within 150 ms of speech, returns over 400 ms; full level for the 1.2 s logo hit; hard stop at 14.6 s".

### Gaps
- No published accuracy for recovering ducking from social videos.

---

## 8. Audio language models: do they really listen?

### Takeaway
Partly. They are good at "is someone singing", broad genre and overall description. They are poor at tempo, exact timing, chords and notes, they change their answers between runs, and most name instruments even when played silence. Benchmarks flatter them because many questions can be guessed from the words.

### Cited Findings

**The freshest independent test: SoundCheck, 17 December 2026** (live street recordings, 45 s clips, 10 experts) — [micro1](https://www.micro1.ai/research/sound-check)

| Model | Instruments (0 to 100) | Tempo right | Invents an instrument on real clips | Names an instrument in **silence** | Same instrument list twice |
|---|---|---|---|---|---|
| Gemini 4 Argon | **80.4** | 12.5% | 2% | 21% | 86% |
| Qwen 3.8 Omni Flash | 64.8 | **63.8%** | 11% | 6% | 71% |
| Gemini 3.8 Flash | 59.8 | 18.8% | 17% | 99% | 67% |
| GPT Audio | 59.0 | 13.8% | 7% | **100%** | 38% |
| Always the same answer | 59.2 | 30.0% | | | |
| Simple hand-written tempo code, no AI | | 62.5% | | | |
| Two experts agreeing | 92% | 79% | | | |

- Tempo counted as right within 4%, *including* half and double. Three of four frontier models still did worse than always answering 129 BPM.
- For tempo, only Qwen lost score when the audio was shuffled; the others scored about the same on silence, so they were not using the sound.
- Caveat: small test (40 tempo clips), run by a company that sells evaluation data; noisy live recordings, not studio music.

**Timing**
- PitchBench (May 2026, revised Nov 2026): give the start and end of one tone. Gemini 3.1 Pro **0%**, Audio Flamingo Next 0%, Gemini 3 Flash 2.5%, Qwen 3.5 Omni Plus 13.1%, plain signal code **78.8%**. Average over 28 tasks: best model 53.9%, simple code 73.2% — [Table, independent](https://arxiv.org/html/2605.26176)
- MusTBench (May 2026, revised Nov 2026): when does an instrument enter, within ±3 **seconds**? Gemini 3 Pro 60.0%, Qwen 3 Omni 62.5%, Music Flamingo 53.0%, GPT Audio 21.5%, GPT Audio 1.5 14.0%. When does it leave: Qwen 3 Omni 9.5%, GPT Audio 1.5%. Models drift to round guesses such as 60 s or 120 s — [Table and section 1](https://arxiv.org/html/2605.29300)
- Google says Gemini audio is cut to 16 Kbps, mixed to one channel, at **32 tokens per second**; a 30 s reel is 960 tokens — [Gemini API docs](https://ai.google.dev/gemini-api/docs/audio). Stereo width is gone before the model hears it. Timestamps are requested as minutes and seconds (MM:SS), so whole seconds are the natural unit — [same](https://ai.google.dev/gemini-api/docs/audio)

**Tempo, key, chords when they must answer freely**
- Ten music experts marked open answers as usable or not. BPM: Gemini 2.5 Pro 23.6%, Gemini 3.0 Pro **0.0%**. Chord progression: **0.0%** for both. Mood 98.2% and 91.0% — [GaMMA, May 2026, Table 5; run by a competing model's authors, who report 95.8% BPM for their own](https://arxiv.org/html/2605.00371)
- With four options to choose from, Gemini 3.0 Pro got 52.5% on BPM and 58.0% on key — [GaMMA Table 2](https://arxiv.org/html/2605.00371). Multiple choice hides the weakness: on naming a pitch Gemini 3.1 Pro went from 7.1% open to 58.7% with options — [PitchBench](https://arxiv.org/html/2605.26176)

**Guessing from the words**
- Text-only models with no audio scored up to 56.4% on the MuChoMusic benchmark — [RUListening](https://arxiv.org/html/2504.00369v2)
- HumMusQA (March 2026, expert-written, chance is 25%): real music against noise: Qwen2.5-Omni 64.3 vs 46.2, Music Flamingo 58.5 vs 42.9, Gemini 2.5 Flash 55.9 vs 37.8. So well over half the score survives with no music at all — [Tables 1 and 2](https://arxiv.org/html/2603.27877)
- On MMAU-Pro, Audio Flamingo 3 kept 47.2% of questions right with noise, against 51.7% with real audio; Qwen2.5-Omni-7B fell from 52.2% to 30.6% — [Table 4](https://arxiv.org/html/2508.13992v1)

**Against people**
- MMAU-Pro music questions: humans 70.5%, best models in the paper about 63 to 65%, chance 26.1% — [Table](https://arxiv.org/html/2508.13992v1); Music Flamingo later claimed 65.6% — [author claim](https://arxiv.org/html/2511.10289v1). Close to humans on quizzes, far behind simple code on measurement.

**Made-up content**
- Free descriptions of music, share of checkable claims contradicted by the audio: tempo 41 to 65%, key 35 to 91%, vocals 46 to 61%, instruments 21 to 59%, mood 7 to 17%, across nine models — [MuseDiag, Sept 2026](https://arxiv.org/html/2609.20195). Note the checking tools are imperfect: librosa agreed with experts on coarse tempo 72.6% of the time, Essentia on key 79.1%.
- MISHAP-Bench (Sept 2026): Gemini 3.7 Flash hallucinated on 73.6% of audio-grounded *music* questions against 9.5% for speech — [Table](https://arxiv.org/html/2609.33893)

**Open music models**
- Music Flamingo (Nov 2025): MuChoMusic 74.6% — [author claim](https://arxiv.org/html/2511.10289v1). Successor **Audio Flamingo Next** (April 2026): 75.6%, up to 30 minutes, but "research-only license" — [author claim](https://arxiv.org/html/2604.10905). GaMMA-14B claims 79.0%, against Gemini 3.0 Pro 79.8% on the same test — [GaMMA Table 1](https://arxiv.org/html/2605.00371). (Different papers use different versions of MuChoMusic; do not line these up.)

**Tools beat ears**
- One blogger's single-song test (17 Dec 2026): ChatGPT (GPT-6.3 Astra) got 19 of 20 facts right, Gemini 4 Neon 7 of 20. But Astra also ran waveform and frequency analysis on the file — [tetsu7017](https://www.tetsu7017.com/blog/ai-music-analysis-test/). One song, one person; a hint, not a benchmark.

### Inferences
- Ask an audio model for *character* (mood, genre, what the voice does, overall story). Never take tempo, times, key, chords or instrument lists from it without a check.
- Cheap honesty test: also send silence and shuffled audio. If the answer does not change, it was not listening.
- Ask twice. Differences between runs mark what is a guess.

### Gaps
- No test of any of these on short social videos with voice, music and effects mixed.
- SoundCheck and PitchBench did not test specialist music models together with the newest Gemini and Qwen. GPT Audio's exact version was not stated.

---

## 9. Giving sound to a model that only takes text and pictures

### Takeaway
Send measured numbers and an event list first; add a labelled spectrogram as a second opinion. The published evidence on spectrogram reading is mostly negative, but our own blind test suggests current models can locate clear events when the time axis is labelled.

### Cited Findings

**Published evidence**
- **Speech, negative:** models picking a spoken word from four options using a spectrogram scored about chance (25%); extra training did not help. A trained phonetician got 75%, so the information was there — [Seeing isn't Hearing, Nov 2025](https://arxiv.org/pdf/2511.13225)
- **Everyday sounds, mixed:** GPT-4o reached 35% with no examples and 59% with one example picture per class on ten sound types, matching experts on one subset (73.75% vs 72.5%). With 50 types it fell to 14% — [arXiv 2411.12058, 2024 models](https://arxiv.org/html/2411.12058v1). Drawing choices mattered: a linear frequency axis gave 35.0%, low resolution 20.0%, against 27.5% by default.
- **Medical sounds, revealing:** GPT-5.1 got 84.6% on "inferred" questions (reasoning, marked loosely) and only **13.0%** on "explicit" ones (a stated fact such as murmur grade, marked strictly) — [CaReCoS, July 2026, Table 2](https://arxiv.org/pdf/2607.03356). Our reading: fluent interpretation, weak fact-finding. Some of those facts may not be visible in the picture at all.

**Our blind test [Measured here]**
- Eight 15 s synthetic clips with random tempo and random whooshes, risers and impacts, drawn as mel spectrograms 1,500 pixels wide (100 pixels per second) with a labelled time axis. Claude Opus 5.6 wrote down its readings before the answer file was opened.

| Set | Conditions | Effects right (type, and within 150 ms) | Mean time error | Tempo |
|---|---|---|---|---|
| Easy | Two of four clips with voice | 15 of 15, no extras | 11 ms (worst 70) | 4 of 4 exact |
| Hard | Effects 10 to 20 dB quieter, noise bed, busy hats, voice, AAC 96k | 16 of 16, no extras | 17 ms (worst 50) | 4 of 4 exact |

- **Read the caveats before quoting this.** The same model wrote the sound generator, so it knew only three effect types existed and what they looked like. Sounds were synthetic and clean. Quiet impacts needed a zoomed crop of the bass region, and one impact was partly inferred from how events were spaced. Eight clips is tiny. What it does show: *reading positions off a labelled time axis* works now, and tempo can be computed from the spacing of drum lines. It does not show that a model can name real-world sounds from a picture.

**What to send: a worked example** (about 300 tokens; numbers invented for illustration)

```json
{"clip_s": 15.0, "fps": 30,
 "loudness": {"integrated_lufs": -14.2, "true_peak_dbtp": -0.9},
 "music": {"bpm": 120.0, "meter": "4/4", "confidence": 0.9, "alt_bpm": 60,
           "downbeats_s": [0.24, 2.24, 4.24, 6.24, 8.24, 10.24, 12.24],
           "key": "A minor (relative C major also likely)",
           "sections": [{"t": [0.24, 4.24], "bars": 2, "what": "filtered intro, no bass"},
                        {"t": [4.24, 8.24], "bars": 2, "what": "build, hats double"},
                        {"t": [8.24, 14.6], "bars": 3, "what": "drop, full bass"}]},
 "ducking": {"depth_db": -12, "attack_ms": 150, "release_ms": 400},
 "effects": [{"type": "riser", "start": 6.10, "anchor": "end", "t": 8.24, "cut_offset_ms": 0},
             {"type": "impact+sub", "anchor": "start", "t": 8.25, "cut_offset_ms": 10},
             {"type": "whoosh", "start": 9.40, "anchor": "peak", "t": 9.97, "cut_offset_ms": -17}],
 "unsure": ["impact at 8.25 overlaps kick, time ±60 ms"]}
```

### Inferences
- Rules for the picture: label seconds, keep at least 100 pixels per second, split long clips into 15 s strips, add a separate zoomed bass strip, mark cuts as vertical lines, and give one labelled example of each effect type (examples raised accuracy sharply in the 2024 study).
- Always state uncertainty in the data. A model treats a clean number as fact.
- Best order: numbers decide, picture checks, audio model describes.

### Gaps
- No published benchmark on music or sound-design spectrograms, and none on waveform or loudness plots for music. Our test needs repeating on real, labelled clips by a model that did not write the generator.

---

## 10. How the music supports the edit

### Takeaway
Compare each cut with the beat grid, but always against chance. At 120 BPM more than a quarter of random cuts look "on beat" under the usual tolerance.

### Cited Findings
- **Chance level [Measured here, arithmetic]**: share of random cuts that land near a beat.

| Tempo | ±70 ms | ±33 ms (1 frame at 30 fps) | ±17 ms | ±70 ms if half-beats count too |
|---|---|---|---|---|
| 90 BPM | 21% | 10% | 5% | 42% |
| 120 BPM | 28% | 13% | 7% | 56% |
| 150 BPM | 35% | 16% | 8% | 70% |

  **Example:** 10 cuts at 120 BPM with 4 within ±70 ms is 40% against 28% by luck: weak evidence. 9 of 10 within ±33 ms against 13% by luck is clearly deliberate.
- In a 2021 study of music videos, the dominant shot length was close to one beat in two thirds of the clips (329 videos) and close to one bar in one fifth (95 videos); almost never four bars (2 videos) — [arXiv 2108.00970](https://arxiv.org/pdf/2108.00970). This compares shot *length* with beat length, not whether cuts land on beats, and is about music videos, not reels.
- The reav skill applies the same chance comparison and warns that even an excess is "not proof of intent" — [sound guide](https://github.com/kunchenguid/reav/blob/main/skills/reav/references/lenses/sound.md)
- CutClaw (March 2026) edits footage to music using pitch, energy and beat cues; viewers preferred its sound-picture match 53% of the time among four systems — [author claim](https://arxiv.org/html/2603.29664)

### Inferences
- Report: share of cuts on beats, on downbeats, chance for each, the *median offset* (many editors cut slightly before the beat), what lands on the drop, and which visible actions get an effect.

### Gaps
- No measured figure for how often real Reels or TikToks cut on the beat.

---

## 11. Naming the song, trending audio and what is allowed

### Takeaway
Finding the exact song is cheap and works by fingerprint, not by asking a language model. A style tool may copy *measurements* (tempo, energy shape, instrumentation, where effects land). It should not ship the recording, stems cut from it, or a melody lifted from it. This is background, not legal advice.

### Cited Findings
- **Fingerprinting:** match a few seconds against a database. AudD: 160 million songs, first 300 requests free, $5 per 1,000 falling to about $2 at volume — [audd.io, vendor](https://audd.io/). ShazamKit: Apple platforms plus an Android kit, returns the song and *where in it* the match falls; no price stated, no Windows kit listed — [Apple](https://developer.apple.com/shazamkit/). AcoustID: free but non-commercial only — [web service terms](https://acoustid.org/webservice)
- **US law on sound-alikes:** rights in a recording "do not extend to" another recording that is "an independent fixation of other sounds," even if they imitate it. The same section reserves remixing or altering the *actual* sounds to the owner — [17 U.S.C. 114(b)](https://www.law.cornell.edu/uscode/text/17/114)
- Ideas, methods and systems are not protected — [17 U.S.C. 102(b)](https://www.law.cornell.edu/uscode/text/17/102)
- The *song* (melody, lyrics) is a separate right from the recording. In Structured Asset Sales v. Sheeran (2nd Circuit, 1 Nov 2024) a common chord progression with a syncopated rhythm was not original enough to protect — [Stanford Fair Use](https://fairuse.stanford.edu/case/structured-asset-sales-llc-v-sheeran)
- **Platforms:** Meta's Music Guidelines restrict commercial or non-personal use of music without a licence (effective 26 March 2024) — [Meta](https://www.facebook.com/legal/music_guidelines). TikTok reportedly requires businesses to use its Commercial Music Library; the official page would not load from here, so **unconfirmed** — [TikTok help](https://ads.tiktok.com/resources/help/article/commercial-music-library?lang=en)

### Inferences

| Usually fine | Needs a licence or avoid |
|---|---|
| Storing BPM, key, section map, loudness curve, effect types and times | Shipping the audio, or stems separated from it |
| Naming the track so the user can license it | Reusing a recognisable melody, hook or lyric |
| New music with similar tempo, energy and instruments | A sound-alike marketed as the original artist |
| Your own or licensed whooshes placed at the same moments | Effects cut out of the reference |

- "Trending audio" is a licence to use a sound *inside that app*, often not for brands and not for export. Keep a "needs licence" flag on anything identified.

### Gaps
- Other countries' rules (EU, India) not researched. No independent accuracy test of fingerprinting for quiet music under speech.

---

## 12. Recommended stack and what it costs

### Takeaway
The core measurements are free and run on an ordinary Windows PC. Open-ended sound separation wants a GPU, and several picks below are untested on Windows CPU. Non-commercial weights are the main thing to screen out.

### Cited Findings

| Job | Pick | Licence (code / weights) | Runs on Windows CPU? | Avoid for commercial use |
|---|---|---|---|---|
| Loudness, peaks | ffmpeg `ebur128`, [pyloudnorm](https://github.com/csteinmetz1/pyloudnorm) | LGPL or GPL build / MIT | Yes, used here | |
| Speech / music / effects | [DBS-TIGER](https://huggingface.co/JusperLee/DBS-TIGER-DnR/raw/main/README.md) | Apache 2.0 | Should, 1M parameters; untested | |
| Remove voice for beat tracking | Mel-RoFormer via [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) | MIT / MIT per card | Yes, speed not found | Demucs weights (unclear) |
| Beats, downbeats | [Beat This!](https://github.com/CPJKU/beat_this) | MIT | Yes | madmom models, SheetSage2 |
| Key | [S-KEY](https://github.com/deezer/skey) | MIT repo, weights not separately checked | Likely | keysh, Essentia models |
| Notes | [Basic Pitch](https://github.com/spotify/basic-pitch) | Apache 2.0 | Yes | |
| Effect search by text | [PE-A-Frame](https://huggingface.co/facebook/pe-a-frame-base) | Apache 2.0 | Possible, 450M; untested | |
| Pull out one named sound | [SAM Audio](https://github.com/facebookresearch/sam-audio) | SAM License | GPU recommended | Read the licence |
| Mood and genre words | A general audio model, treated as opinion | API terms | n/a | Audio Flamingo Next (research only), MERT2, MuQ |

### Inferences
- Order of work for a 15 s reel: extract audio, measure loudness, split speech / music / effects, beats on the music, offset correction, section curve per bar, key, effect candidates, effect types, anchors, compare with cuts, then hand one JSON file plus one labelled spectrogram to the reasoning model.
- For a second agent that makes music, the most useful fields are BPM, length in bars, bar number of the drop, energy per bar, key, density of drums and which instruments *play when*. For sound design: type, anchor time, length, brightness, loudness against the bed.
- Check the result the same way: run the new video through the same pipeline and compare the two JSON files.

### Gaps
- End-to-end accuracy on real reels is unknown. The missing piece is a small hand-labelled set (say 30 reels with beats, cuts and effects marked) to test this stack honestly.

### Our own checks (files)

Run with Python 3.14, librosa 1.0.0, scipy 1.18.1, numpy 2.4.4 and ffmpeg. The checks covered beat error by style, length and voice level; tempo change, grid drift and fixed-offset correction; window size, chroma, key, the chance table, loudness and true peak; effect shapes, effect timing in a mix, onset offset and ducking; and the blind spectrogram reading test.

Limits: synthetic audio only; no neural beat tracker, separator or detector was run; the voice is a rough imitation; the 36 ms offset belongs to librosa 1.0 at its default settings and should be re-measured for any other tool or setting.

---

# Part 12: Joining sound and picture

Researched 2026-12-30. Every number was read in the source itself, not a search snippet. arXiv dates are the version I read.

**Labels:** *Measured* = a result in the cited paper. *Claim* = the authors or vendor say so. *My arithmetic / my simulation* = worked out here, not published anywhere. Most 2026 papers are preprints, not peer reviewed.

**Words used below**
- **Offset:** time of the sound event minus time of the picture event. Papers disagree on the sign, so always write "sound leads" or "sound lags".
- **Token:** one small chunk of input the model reads. Video becomes picture tokens, sound becomes audio tokens.
- **Omni model:** one model that takes picture, sound and text together.
- **Pipeline:** separate tools measure cuts, words, beats and so on, then a language model reads the merged list.
- **Chance level:** the score you would get with no real link at all.

---

## 1. Inside one model: how are picture and sound tokens lined up in time, and what precision is really reached?

### Takeaway
Models put picture and sound tokens in time order and give each a clock label. The label is fine (40 to 160 ms) but the picture is usually sampled only 1 to 2 times a second, and measured timing errors are in the order of seconds. The nominal clock is not the real precision.

### Cited Findings

**The basic recipe (plain explanation)**
1. Sound is cut into short slices. Each slice becomes one audio token.
2. The video is sampled into still frames. Each frame becomes many picture tokens.
3. Both are placed in one sequence, in time order ("interleaving").
4. Each token gets a position label that says when it happened.
5. The language model's attention can then look across both. That is where fusion happens.

**The Qwen Omni line shows how the clock design changed**

| Model | One time ID equals | How the streams are ordered | Text timestamps? |
|---|---|---|---|
| Qwen2.5-Omni (Mar 2025) | 40 ms | 2-second chunks: picture tokens first, then audio tokens | No |
| Qwen3-Omni (Sep 2025) | 80 ms | Ordered directly by time ID, no fixed 2 s chunks | No |
| Qwen3.5-Omni (Apr 2026) | 160 ms | Ordered by time ID | Yes, before each video patch, and at random gaps in audio |
| Qwen3.8-Omni (Sep 2026) | not stated | Temporal order | Yes, "explicit textual timestamps" kept |

- Qwen2.5-Omni introduced TMRoPE (time-aligned multimodal rotary position embedding). Each token's position is split into three parts: time, height and width. One time ID is 40 ms. Video frame IDs are spaced by real elapsed time because frame rate varies. — [Qwen2.5-Omni report](https://arxiv.org/html/2503.20215), Section 2.2
- Qwen3-Omni uses 80 ms per ID and an audio encoder at 12.5 tokens a second. — [Qwen3-Omni report](https://arxiv.org/html/2509.17765), Section 2.3
- Qwen3.5-Omni uses 160 ms per ID. The team says position IDs alone became too sparse on long video and needed too much training data at many frame rates. So they now write the time as plain text (for example a number of seconds) before each video patch. — [Qwen3.5-Omni report, v2](https://arxiv.org/html/2604.15804), Section 2.3
- Qwen3.8-Omni keeps text timestamps and arranges picture, sound and spatial-sound tokens in temporal order. — [Qwen3.8-Omni report, 22 Sep 2026](https://arxiv.org/html/2609.25611)
- **So the nominal audio clock got four times coarser over three generations (40, 80, 160 ms), while written timestamps were added.** (Reading of the three reports above.)

**Gemini**
- Default static mode takes 1 frame per second. Audio is 32 tokens per second. Timestamps are added every second. A frame costs 258 tokens, or 66 at low resolution. — [Gemini API video docs, read 2026-12-30](https://ai.google.dev/gemini-api/docs/generate-content/video-understanding)
- In static mode you can set the frame rate anywhere above 0 up to 24 per second. The docs warn that fast action may lose detail at 1 frame per second. Prompts refer to moments as `MM:SS`, which is whole seconds. — [same page](https://ai.google.dev/gemini-api/docs/generate-content/video-understanding)
- Newer Gemini models also have an "agentic" mode that moves around the timeline and loads transcript, frames or audio on demand. The docs claim up to 88% fewer tokens and about 7% higher quality on long video. *Claim, not independently checked.* — [same page](https://ai.google.dev/gemini-api/docs/generate-content/video-understanding)

**Does better time alignment help? (Measured)**
- OmniVinci tested parts one at a time. Average over three benchmarks: plain token concatenation 45.51; add grouping of picture and sound tokens by time 47.72; add a rotary time signal 50.25; add an alignment loss that pulls matching sound and picture together 52.59. A learned time embedding made it slightly worse than grouping alone (47.30). — [OmniVinci, v2, Table 1](https://arxiv.org/html/2510.15870)
- Frame-level timestamps improved the average score in all five model-and-track setups tested in OmniCompass. On the audio-visual track, Gemini 3.8 Flash gained 3.6 points and Qwen3.8-Omni-Flash 6.2. — [OmniCompass, 13 Oct 2026, Section 4.3](https://arxiv.org/html/2610.18829)
- ChronusOmni interleaves written timestamps with picture and sound at each time unit and trains with rewards for correct order. *Claim:* more than 30% better than other audio-visual models on its own benchmark. — [ChronusOmni](https://arxiv.org/html/2512.09841)

**What timing is really reached? (Measured)**
- AVTrace asks "when does this sound start?" Best off-the-shelf open model, Qwen3-Omni-30B: within 0.5 s only 25.3% of the time, within 1 s 42.6%, average error 3.185 s. Gemma4-E4B: 15.0%, 27.3%, 6.265 s. Qwen2.5-Omni-3B: 8.6%, 15.6%, 4.822 s. — [AVTrace, 17 Sep 2026, Table 3](https://arxiv.org/html/2609.19991)
- More frames did not reliably help. For one model, sync accuracy was best at the *lowest* frame rate tried (0.125 per second) and onset timing best at the highest (2 per second). — [AVTrace, Table 5](https://arxiv.org/html/2609.19991)
- On OmniCompass's audio-visual track, Gemini 3.8 Flash found the right time span (at least half overlapping) about 47 to 48% of the time. All ten open models scored 3.5 or less on the stricter consistent-grounding score. — [OmniCompass, Table 3](https://arxiv.org/html/2610.18829)
- Looking inside Qwen3-Omni, elapsed time can be read out of its hidden states with an average error of 5.7 s (video) and 9.0 s (audio), against about 31 s when labels are shuffled. So the model does carry a rough sense of time. What was missing was matching *across* the two streams at the same moment. — [SyncRA, v2, 27 Nov 2026, Section 6](https://arxiv.org/html/2609.34363)

**Ways to fuse (plain explanation, with evidence)**
- **Late fusion:** two separate networks each reach a verdict, then the verdicts are combined. Simple and robust. It cannot notice that one drum hit matches one cut.
- **Early fusion:** all tokens mix from the first layer. Can learn fine links. Costly, and one sense can drown the other.
- **Middle fusion with a bottleneck:** each stream is processed alone, then they exchange information through a few shared "note" tokens.
- **Cross-attention:** tokens of one stream query tokens of the other directly.
- *Measured:* bottleneck fusion beat late fusion on all five datasets: mini-AudioSet 43.92 vs 41.80, Epic-Kitchens 43.40 vs 37.90, VGGSound 64.1 vs 63.3, Moments in Time 37.26 vs 36.48, Kinetics 80.8 vs 77.0. The gap depends heavily on the dataset. — [Attention Bottlenecks (MBT), Table 9](https://arxiv.org/html/2107.00135). These are "what is happening" labels, not timing tests.
- Today's omni models mostly use the interleaved-sequence approach: separate encoders, then shared attention in the language model. — [Selvakumar et al., 3 Apr 2026](https://arxiv.org/html/2604.02605)

**Contrastive embeddings: one shared map for picture and sound**
- *How it works:* two encoders turn a picture clip and a sound clip into lists of numbers. Training pulls true pairs together and pushes false pairs apart. A dog video and a bark end up close.
- ImageBind takes 2 frames sampled from 2 seconds of video and 2 seconds of audio. One vector per clip. — [ImageBind](https://arxiv.org/html/2305.05665)
- CLAP does this for sound and text, trained with 633,526 audio-text pairs. — [LAION CLAP](https://arxiv.org/html/2211.06687)
- PE-AV (Meta, 22 Dec 2025) covers audio, video and text, with video at 30 frames per second and audio at 25 features per second. Its PE-A-Frame variant links text to individual audio frames. — [PE-AV](https://arxiv.org/html/2512.19687)
- **These models know *what* matches, not *when*.** Test: pick the matching 2-second sound from about 17 candidates in the *same* video. Chance is 5.9%. ImageBind scored 4.89%, PE-AV 5.33%, CAV-MAE Sync 5.56% (AVSync-15, video to audio). Synchformer, a sync tool, scored 15.56%. FATE, which keeps frame-by-frame features, scored 22.33%. — [FATE, v3, 22 Dec 2026, Table 1](https://arxiv.org/html/2608.01310)
- The cause is pooling: squeezing a clip into one vector throws the timing away. Removing frame-level features cut FATE from 22.33% to 9.78%. — [FATE, Table 1](https://arxiv.org/html/2608.01310)

**Worked example (my arithmetic)**
A 20-second reel, 120 beats per minute, one hard cut at 6.400 s, a snare at 6.433 s.
- Gap is 33 ms, one frame at 30 frames per second.
- Qwen2.5-Omni clock: 6.400/0.040 = ID 160, 6.433/0.040 = ID 160.8. Distinguishable at best by one ID.
- Qwen3.5-Omni clock: 6.400/0.160 = ID 40.0, 6.433/0.160 = ID 40.2. Same ID. The gap is invisible.
- Gemini at 1 frame per second sees frames at 6.0 and 7.0 s. The cut could be anywhere in that second, which holds two beats.
- Raising Gemini to 24 frames per second spaces frames 41.7 ms apart. Cost: 480 frames x 258 = 123,840 tokens, or 31,680 at low resolution, plus 640 for audio. At 1 frame per second it is 5,160 plus 640.

### Inferences
- Three limits stack up: sampling (often the worst), the time label, and whether training taught the model to use the label. Fixing one does not fix the others.
- No omni model reviewed can be trusted to say that a cut is one frame before a beat. That has to be measured outside the model.
- Embeddings suit "does this whoosh fit this movement?". They do not suit "is it on time?".

### Gaps
- Qwen3.8-Omni's time-ID length is not stated in the parts I read.
- I found no vendor that publishes a millisecond precision figure, and no public description of how Gemini aligns the two streams internally.
- I found no test of any omni model on cut-to-beat timing.

---

## 2. Which benchmarks test real joint understanding, how do models compare with people, and do they lean on one sense?

### Takeaway
On general audio-visual questions the best 2026 systems are now close to or in the human range. On tests that swap, shift or mute the sound, models mostly fail, and usually favour the picture or the text over the sound.

### Cited Findings

**General joint-understanding scores**

| Benchmark | People | Best model scores found | Source |
|---|---|---|---|
| OmniVideoBench (1,000 questions) | 82.69% | Gemini 3.0 Pro 61.8% in the paper; Gemini 3.8 Flash 65.2%; best agent 70.6% | [paper v3](https://arxiv.org/html/2510.10689), [SleuthVLM](https://arxiv.org/html/2611.06083) |
| AV-SpeakerBench (who speaks, what, when) | 93.74% | Gemini 2.5 Pro 73.04%; Qwen3-Omni-30B 54.14%; Gemini 3.1 Pro 75.1% (reported by Qwen) | [paper](https://arxiv.org/html/2512.02231), [Qwen3.5-Omni Table 7](https://arxiv.org/html/2604.15804) |
| XModBench (same question across senses) | 91.5% | Gemini 2.5 Pro 70.6% overall and 60.8% on time questions (people 88.9%) | [XModBench](https://arxiv.org/html/2510.15148) |
| DAVE (which action happens when this sound plays) | 84.74% (5 people) | Gemini 2.5 Flash 58.73%; random 22.41% | [DAVE v2, Table 1](https://arxiv.org/html/2503.09321) |
| Daily-Omni (30 to 60 s clips) | not reported | Qwen3.8-Omni-Flash 85.1%; Gemini 3.8 Flash 84.0% | [SleuthVLM Table 1](https://arxiv.org/html/2611.06083) |
| WorldSense | not reported | Gemini 3.8 Flash 69.6% | [SleuthVLM Table 1](https://arxiv.org/html/2611.06083) |
| JointAVBench | not found | Best omni model 65.3% | [JointAVBench](https://arxiv.org/html/2512.12772) |

- **Music is the weak spot.** Gemini 3.0 Pro on OmniVideoBench: music 52.81%, sound 55.17%, speech 64.13%. Gemini 2.5 Pro: music only 38.46% against speech 61.66%. — [OmniVideoBench, Table 3](https://arxiv.org/html/2510.10689)
- FAVE (CVPR 2026) tests cross-modal timing on twelve models and reports key weaknesses in timestamp localisation. I could read only the abstract; the paper was blocked. — [CVPR page](https://cvpr.thecvf.com/virtual/2026/poster/39067)

**Tests that swap, mute or shift the audio (these matter most)**

1. **Swap test (SyncRA).** 100 videos, 4 spoken phrases each. "While this phrase is spoken, which scene is visible?" The authors swap only the sound windows, only the picture windows, or both. A model passes a phrase only if it is right in all four versions.
   - All four right: Qwen3-Omni 13.25%, Qwen2.5-Omni 2.25%, MiniCPM-o 4.5 35.5%, Nemotron 0.5%.
   - Qwen3-Omni scores 76.5% on the original but 47.25% when the sound is swapped and 30.75% when the picture is swapped. It often answers as if nothing had moved.
   - Training on same-moment matching raised Qwen3-Omni to 62.5%. Ordinary fine-tuning reached 34%.
   - [SyncRA, Tables 1 and 17](https://arxiv.org/html/2609.34363)
2. **Shift test (MSCD).** Sound is moved by 4, 8 or 16 seconds so that a cue lands on a different action. OmniVinci still picked the *old* answer 34.3 to 38.0% of the time and the *new* correct answer only 22.7 to 29.4%. — [MSCD, 25 Nov 2026, Section 3.2](https://arxiv.org/html/2611.34162)
3. **Mute test (MMA-Bench).** With the sound removed, models were still asked what they *hear*. Gemini 2.0 Flash-Lite still scored 59.2% and Qwen2.5-Omni-7B 46.6%, by guessing from the picture. When sound and picture disagreed, Gemini 2.0 Flash-Lite's sound accuracy fell to 1 to 4%. — [MMA-Bench](https://arxiv.org/html/2511.22826)
4. **Absent-sound test (DAVE).** Asked about a sound that is not there, Gemini 2.0 Flash was right 8.5% of the time and Gemini 1.5 Pro 1.03%. Gemini 2.5 Flash reached 70.69%; people 79.47%. The authors say models are biased toward finding a link. — [DAVE, Table 1](https://arxiv.org/html/2503.09321)
5. **False-premise test (IMAVB).** Models rejected false claims about sound far less often than false claims about the picture, across eight open models and Gemini 3.1 Pro. Their hidden states often did register the mismatch. — [IMAVB, v3, 16 Dec 2026](https://arxiv.org/html/2605.13737)
6. **Replace-one-sense test (OMD-Bench).** With all three senses equally informative (people recognise each about 93 to 95% of the time), most of ten models relied too much on text. — [OMD-Bench](https://arxiv.org/html/2603.27187)

**Why it happens**
- One study found the sound is understood in the middle layers but later layers favour the picture and suppress it. Audio understanding fell by up to 56% when the senses disagreed. Blocking the picture in those layers restored it. — [Selvakumar et al.](https://arxiv.org/html/2604.02605)
- Across nine models, picture positions contribute most to each generated word. Sound contributes relatively more to words that describe a sound. — [MALT, 27 Nov 2026](https://arxiv.org/html/2611.37569)
- This is not true of every task. On Daily-Omni, sound alone beat picture alone: Gemini 2.5 Flash 54.05% against 44.61%, both 73.06%. — [Daily-Omni, Table 2](https://arxiv.org/html/2505.17862)

### Inferences
- A high general score does not show joint timing. Most questions can be answered from *what* was said or shown.
- The strongest risk for editing analysis is invented links: the model says "the cut hits the beat" because that is what such videos usually do.
- A cheap check: give the model the same clip with the music shifted by half a beat. If its description of the sync does not change, it was not measuring sync.

### Gaps
- Swap and shift tests cover mostly open models. I found no published swap test for Gemini 3.8, Gemini's newest named models or Qwen3.8-Omni.
- No benchmark found covers captions popping with words, zooms on stressed words, or music dropping out for a punchline.

---

## 3. How well is out-of-sync sound detected, by people, by standards and by models?

### Takeaway
People notice lip-sync errors at roughly 45 ms (sound early) or 125 ms (sound late). Open omni models tested in 2026 could not reliably detect shifts of 500 ms, or even 2 seconds. Purpose-built tools can.

### Cited Findings

**Standards**

| Source | Sound leads | Sound lags | What it means |
|---|---|---|---|
| ITU-R BT.1359-1 (1998), just detectable | 45 ms | 125 ms | Tests in Japan, Switzerland, Australia |
| ITU-R BT.1359-1, acceptable limit | 90 ms | 185 ms | Overall tolerance |
| ITU-R BT.1359-1, producer's zone | 25 ms | 100 ms | Correct timing cannot be identified inside it |
| ITU-R BT.1359-1, to the transmitter | 22.5 ms | 30 ms | Chain budget |
| EBU R37 (2007), at final output | 40 ms | 60 ms | Based on 50% of observers noticing |
| EBU R37, each stage | 5 ms | 15 ms | Per step in the chain |
| Film, cited in BT.1359 | about 22 ms | about 22 ms | Half a frame at 24 per second |

Sources: [ITU-R BT.1359-1 PDF](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1359-1-199811-I!!PDF-E.pdf), [EBU R37-2007 PDF](https://tech.ebu.ch/docs/r/r037.pdf)

- BT.1359 itself notes that a producer may choose a non-zero offset for artistic effect. — [BT.1359-1, recommends 3](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1359-1-199811-I!!PDF-E.pdf)

**In frames (my arithmetic)**

| Limit | 24 fps (41.7 ms) | 25 fps (40 ms) | 30 fps (33.3 ms) |
|---|---|---|---|
| 45 ms lead | 1.1 | 1.1 | 1.4 |
| 125 ms lag | 3.0 | 3.1 | 3.8 |
| 90 ms lead | 2.2 | 2.3 | 2.7 |
| 185 ms lag | 4.4 | 4.6 | 5.6 |
| 40 / 60 ms (EBU) | 1.0 / 1.4 | 1.0 / 1.5 | 1.2 / 1.8 |

**Limits depend on the content**
- Lab width of the "feels simultaneous" window: speech 461 ms, flash and beep 322 ms, tool action 317 ms (total width, both sides). — [Stevenson and Wallace 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3711231/)
- **Faster rhythm narrows it.** Watching drumming, novices accepted roughly 25 ms sound lead to 170 ms lag at 60 beats per minute, and 25 to 126 ms at 120. Drummers: 25 to 99 ms at 60, and 21 to 82 ms at 120. (The minus signs are damaged in the PDF text; I read the first number as sound leading.) — [Petrini et al. 2009](https://vbn.aau.dk/ws/files/65338241/PetriniDahlRocchessoWaadelandAvanziniPucePollick09_ExpBrRes.pdf)
- Sport is forgiving. With 20 viewers and sound leading, the halfway "acceptability" point was 200 ms for a newsreader, 500 ms cricket, 1 s soccer and tennis, 1.3 s American football. — [Ebenezer et al. 2022](https://arxiv.org/html/2212.01686)

**Models (Measured)**
- **2-second shift:** Qwen3-Omni was asked "Is the audio in sync with the video?" on 176 talking-face clips, with the sound shifted by 2 s in half of them. It answered "in sync" 97 to 99% of the time. Balanced accuracy 49.4 to 50.1%, which is a coin flip. — [SyncRA, Table 37](https://arxiv.org/html/2609.34363)
- **At least 500 ms, or replaced sound:** all five open models scored below the 55.6% you would get by always giving the commoner answer. Range 41.4 to 49.7%. Task-specific training reached only 57.6%. — [AVTrace, Table 3 and Table 6](https://arxiv.org/html/2609.19991)
- **0.5 to 2 s shifts mixed with seven other kinds of mismatch (AVID):** telling consistent from inconsistent segments, Gemini 3.1 Pro 69.7%, Gemini 2.5 Pro 68.2%, Qwen3-Omni 52.6%. On finding where in a full video, Gemini 3.1 Pro's overlap score was 26.2%. The figure is not separated for time shifts. — [AVID, v2, 15 Sep 2026, Table 3](https://arxiv.org/html/2604.13593)
- **Judging AI-generated sound against human opinion:** choosing the better-synced of two, where 50% is chance: Gemini 3 Flash 63.2%, Gemini 2.5 Flash 61.43%, Qwen3-30B 61.39%, Qwen2.5-3B 51.02%. The same small model after training on human rankings reached 72.38%. — [Beyond Time Shifts, Table 2](https://arxiv.org/html/2607.09091)

### Inferences
- The gap is large: people notice about 45 to 125 ms; the open models tested miss 2,000 ms.
- Part of the reason is sampling. At 2 frames a second, a 100 ms lip error falls between frames.
- For beats at 120 per minute, a tolerance of about one to three frames matches what trained listeners can perceive. This extends drumming results to cuts, which nobody has tested directly.

### Gaps
- No published test found of omni models below 500 ms, so no true detection threshold exists for them.
- No sync-detection result found for Gemini 3.8 or later, or for Qwen3.8-Omni.
- No human threshold found for cut-to-beat, caption-to-word or whoosh-to-cut offsets.

---

## 4. Which dedicated tools measure sync or joint events?

### Takeaway
Lip-sync and active-speaker tools are mature and usable. General "does this sound match this movement" tools work only to about 0.2 s. None of them was built for edited video, where the picture and sound often come from different places.

### Cited Findings

**How the main types work**
- **SyncNet:** compares a 0.2 s mouth clip (5 frames at 25 per second) with sound slices within 1 second either side. The offset with the smallest distance wins. Averaging over the clip makes it reliable.
- **Synchformer:** cuts the clip into 0.64 s pieces, extracts features, then predicts one of 21 offsets from -2 to +2 s in 0.2 s steps.
- **Active speaker detection:** for each face in each frame, scores whether that face is making the sound.
- **Audio-visual event localisation:** marks spans where something is both seen and heard.
- **AV-Align:** matches sound onsets to peaks in motion. No training. Easily fooled by unrelated motion.

| Tool | Accuracy (measured) | Code licence | Practical notes |
|---|---|---|---|
| SyncNet (2016) | 81% on one 0.2 s sample, over 99% averaged over a clip, "within human-detectable range", judged by hand | MIT | Runs on CPU or GPU. Needs a visible face. |
| Same family on LRS2, within 1 frame | 0.2 s clip: SyncNet 75.8%, VocaLiST 92.8%. 0.6 s: 96.1%, 99.8% | SyncNet MIT; VocaLiST not checked | Singing is far harder: VocaLiST 58.8% at 0.2 s and 85.2% at 1 s, allowing 5 frames |
| Synchformer (2024) | Speech: 86.5% exact, 99.6% within 0.2 s. General sounds: 46.8% exact, 67.1% within 0.2 s | MIT | Needs about 5 s input. Answers in 0.2 s steps |
| TalkNCE / LoCoNet speaker detection | 95.5 mAP on films (AVA) but 77.5 on real-world UniTalk with the same training; 83.2 when trained on UniTalk | LoCoNet: no licence file; TalkNet, Light-ASD, LR-ASD: MIT | UniTalk code: no licence file |
| UnAV event spans | mAP 50.6 at half overlap, 21.1 at 90% overlap | not checked | Boundaries are loose |
| PE-AV embedding | See section 1 | repo Apache-2.0 | Good for "what", not "when" |
| ImageBind | See section 1 | CC BY-NC-SA 4.0, non-commercial | Avoid in a commercial product |
| CLAP | Sound to text | CC0-1.0 | |

Sources: [SyncNet paper](https://ora.ox.ac.uk/objects/uuid:6bdd4768-6fbd-40ac-8efc-edca8a0325b3/files/mc977a17606c4bd25141f52bf97dc06ff), [VocaLiST Tables 1 and 2](https://arxiv.org/html/2204.02090), [Synchformer Table 1](https://arxiv.org/html/2401.16423), [UniTalk Tables 3 and 5](https://arxiv.org/html/2505.21954), [LoCo Table for UnAV-100](https://arxiv.org/html/2409.07967). Licences from the GitHub API on 2026-12-30: [SyncNet](https://github.com/joonson/syncnet_python), [Synchformer](https://github.com/v-iashin/Synchformer), [LoCoNet](https://github.com/SJTUwxz/LoCoNet_ASD), [LR-ASD](https://github.com/Junhua-Liao/LR-ASD), [TalkNet](https://github.com/TaoRuijie/TalkNet-ASD), [PE](https://github.com/facebookresearch/perception_models), [ImageBind](https://github.com/facebookresearch/ImageBind), [CLAP](https://github.com/LAION-AI/CLAP). Model-weight terms can differ from code terms and were not checked.

**Agreement with human sync ratings (1,000 generated clips, rank correlation x100)**

| Method | Speech | Sudden sounds | Instruments | Ambient |
|---|---|---|---|---|
| AV-Align | 4.4 | 7.0 | 14.9 | 15.3 |
| PEAVS | 16.5 | 1.6 | 5.0 | 12.7 |
| Synchformer | 32.9 | 47.3 | 32.0 | 56.5 |
| Qwen3-Omni-30B as is | 36.3 | 26.8 | 23.6 | 52.4 |
| Qwen3-Omni-30B, trained on ratings | 69.5 | 68.6 | 64.7 | 77.2 |
| SyncReward (1.6B) | 79.7 | 70.5 | 68.1 | 82.1 |

— [SyncReward, 12 Oct 2026, Table 1](https://arxiv.org/html/2610.16338). Background music and off-screen narration were excluded from this test.

**Tools can help omni models directly**
- Drawing a box around the active speaker before giving the video to the model improved results on four conversation benchmarks with no training. The usual failure was linking voice to face. — [Who Says What](https://arxiv.org/html/2609.31193)

### Inferences
- For a talking-head reel: run speaker detection, then SyncNet on on-screen speech only. Large, steady offsets mean a dub or export error.
- Do not run Synchformer over music-driven montage. The footage never made that sound, so the offset is meaningless.
- For cuts, beats, captions and effects, plain event detection plus subtraction is more precise than any learned sync model.

### Gaps
- No tool or licensed model found that detects "whoosh leading a transition" or "zoom on a stressed word" as a joint event.
- I did not run any tool.

---

## 5. What is known about cut-to-beat alignment and rhythm in real edited video?

### Takeaway
Professionals follow the rhythm of the music but do not always cut on the beat, and some deliberately cut just before it. Aligned cuts are rated slightly more pleasant even though viewers do not notice. **I found no published millisecond distribution of cut offsets for reels or shorts.** That number has to be measured.

### Cited Findings

**What real edits do**
- 548 official music videos. Average shot 4.76 s. The commonest shot length was near one beat in about two thirds (329) and near one bar in about one fifth (95). The bands were wide: 0.5 to 1.5 times the beat or bar. — [Prétet et al., Aug 2021](https://arxiv.org/html/2108.00970)
- Similar length does not mean same moment. Dance and electronic tracks had bar-length shots but low overlap between cuts and downbeats. — [same, Section 4.3.2](https://arxiv.org/html/2108.00970)
- Overlap of cuts with downbeats, on a 0 to 1 scale using a window of about half a second: R&B 0.31, reggaeton 0.28, hip-hop 0.25, pop 0.21, rock 0.19. By video type: dance 0.24, performance 0.16. — [same, Table 3](https://arxiv.org/html/2108.00970)
- **Before the beat:** in one Adele video, from 02:20 to 02:30, cuts fall systematically just before the downbeat. An interviewed editor said cuts must follow the rhythm even when they do not land on beats, and that off-beat cuts create surprise. — [same, Section 3](https://arxiv.org/html/2108.00970)
- Editing often speeds up near a musical climax and slows in the bridge. — [same](https://arxiv.org/html/2108.00970)
- AutoMatch: over 87,000 background tracks with the cut times creators chose. Most tracks have fewer than 8 cuts. — [AutoMatch, 2023](https://arxiv.org/html/2303.01884)
- TB-Match: about 18,000 ads and shared videos. Real pairs scored 0.559 on overlap of transitions with beats, but with a 0.5 s tolerance, and some pairs were snapped to beats by software. — [VeM, v4, Table and appendix](https://arxiv.org/html/2511.09585)

**Do viewers care?**
- Lin, Yeh and Shams (2022). Experiment 1: 143 people, six 30 to 40 s clips. Cuts on the first beat of a bar were rated more pleasant than cuts a little under half a bar away (effect size d = 0.33, p < .05). Experiment 2: 30 people, 30 varied clips, shifted by 2 to 2.5 beats (d = 0.395, p = .019). Only one person, an experienced editor, noticed. — [PubMed abstract](https://pubmed.ncbi.nlm.nih.gov/35398533/), [full text](https://escholarship.org/uc/item/1rq255xj)
- Rogers and Gibson (2012), 48 people, three film clips. Better-synced music was preferred in all three, significant in two. More sync points did not steadily mean more liking. They counted sync as precise within one frame and loose within one to three frames. — [paper](https://eprints.hud.ac.uk/14946/1/ICMPC2012_AndrewRogers.pdf)

**How the field scores it**

| Method | Measure | Problem |
|---|---|---|
| BEAT / TrailerArena (2026) | F1 of cuts to beats at ±70 ms, checked at ±200 ms | At 120 bpm, ±200 ms covers 80% of all time |
| VeM (2025) | Transition-beat overlap at 0.5 s | At 120 bpm this covers *everything* |
| Dance-style BeatAlign | Average closeness of motion peaks to beats | Hides whether events lead or lag |
| CutCraft (2026) | Correlation of motion energy with music energy, plus loudness around each cut | Measures energy, not hits |

Sources: [BEAT, v2, Table 9](https://arxiv.org/html/2605.27067), [VeM](https://arxiv.org/html/2511.09585), [MVAA](https://arxiv.org/html/2506.18881), [CutCraft](https://arxiv.org/html/2609.08275)

- A warning from BEAT: scored on the bar grid the software itself used, four systems all got a perfect 1.0. Scored with independently detected cuts and beats, beat F1 at ±70 ms was only 0.065 to 0.128. — [BEAT, Appendix B.3](https://arxiv.org/html/2605.27067)

**J-cuts and L-cuts**
- **J-cut:** you hear the next shot before you see it. **L-cut:** you still hear the last shot after the picture has changed. — [MovieCuts](https://arxiv.org/html/2109.05569)
- Recognising them is hard and needs both senses. Average precision for L-cuts: sound 18.5, picture 33.7, both 43.3. J-cuts: 21.3, 42.0, 50.0. — [MovieCuts, Table 1](https://arxiv.org/html/2109.05569)
- Naming editing techniques including J and L cuts (VEBench): Gemini 2.5 Pro 34.65%, GPT-4o 24.68%. — [VEBench, Table 2](https://arxiv.org/html/2605.03276)
- Six professional editors: they place *sound* cuts in silences, set the rhythm first, then slide the *picture* cut to steer attention. They work one to four frames at a time. In one scene two editors chose J-cut offsets of 0.9 s and 1.1 s. — [Micro-Edits, UIST 2026](https://arxiv.org/html/2610.40653)
- CutCraft detects J and L cuts by separating the voice, transcribing it, and checking speech and background sound on each side of the cut. Unclear overlaps are counted as straight cuts, to avoid false finds. — [CutCraft, metric D3](https://arxiv.org/html/2609.08275)

**Sound effects**
- D&M places effects at key moments of shopping videos using a purpose-built dataset. Its moments are product events, not cuts. — [D&M](https://arxiv.org/html/2408.13226)

### Inferences
- "Cuts are on the beat" is a claim to test per video, not an assumption.
- Report the *signed* offset. A steady 1 to 2 frame lead is a style. Random scatter is not.
- Offsets under one frame cannot be interpreted. At 30 fps the picture clock itself is only good to 33 ms.

### Gaps
- No measured share of cuts on beat for TikTok, Reels or Shorts. Only vendor blogs claim it.
- No study found on how far a whoosh should lead a transition, on zooms at stressed words, or on music dropping out before a punchline. These are craft conventions with no numbers behind them that I could find.
- Wenberg and Carlgren (2021) compared on-beat and off-beat cuts in music videos. I could not open it, so its result is unconfirmed.

---

## 6. Outside the model: what should the shared timeline look like, and how do you test for real links?

### Takeaway
Measure each event with its own tool, put everything on one clock, compute the offsets in code, and give the language model the *results*, not the raw lists. Then compare every pattern with what chance would produce.

### Cited Findings
- Cassette-Editor (v4, 16 Nov 2026) is a close real example. It measures cuts, voice activity, sound tags, beats and loudness once, stores times in the *source* clock, and maps them to the edit in *frames*. The agent reads only what it needs. — [Cassette-Editor](https://arxiv.org/html/2610.37690)
- Letting code work out the consequences of an edit mattered: 230 of 232 trials passed with it, 199 of 232 without. — [same](https://arxiv.org/html/2610.37690)
- TAC gives a readable format for sound: type, description, start and end, for overlapping lanes of music, effects and speech. — [TAC, v2, Figure 1](https://arxiv.org/html/2602.15766)
- Aligning only the events relevant to the question worked better than aligning everything in Daily-Omni's own agent. — [Daily-Omni, Section 4.4.2](https://arxiv.org/html/2505.17862)
- Word-level times add a little overall and a lot for sound. Removing them cost 1.3 points overall, but 6.6 and 6.1 points on the music and sound questions of LVOmniBench. — [SleuthVLM, v2, 23 Nov 2026, Section 4.3](https://arxiv.org/html/2611.06083)

**What language models do badly with long lists of numbers**
- **Counting and totals decay with length.** On Oolong, GPT-5 fell from 85.56 at 8,000 tokens to 46.36 at 128,000. Gemini 3 Pro: 90.94 to 62.42. The bottleneck was gathering and adding up, not labelling. — [Oolong](https://arxiv.org/html/2511.02817)
- **Interval logic and arithmetic are unreliable without steps.** GPT-4o: 0.87 on interval relations and 0.55 on simple duration sums; 0.99 on sums when it wrote out its steps. Older models, years not milliseconds. — [ChronoSense, Table 1](https://arxiv.org/html/2501.03040)
- **Raw number series are read poorly.** 2024 models scored just above random on time-series questions, up to 30 points below people. — [Merrill et al.](https://arxiv.org/html/2404.11757)
- **Code helps, but is not magic.** In 2026, agents that could run code beat raw-number reading by up to 10%, yet the best still got 22 to 34% wrong. One model did best with both the raw data and code (78.0% against 70.4% code only and 65.3% raw only). — [Can LLM Coding Agents Reason About Time Series?](https://arxiv.org/html/2606.16545)

### Inferences

**A suggested timeline (my proposal, built from the evidence above)**

Rules:
1. One clock, in milliseconds from the first *displayed* frame. Also store the frame number.
2. Every event has: `id`, `type`, `start`, `end`, `peak` where useful, `confidence`, `error` (plus or minus ms) and `source` tool.
3. Keep raw events in a file. Give the model a short table of links and summary statistics.
4. Links are separate from events. Each link has an offset, a direction and a chance level.
5. Write "not detected" explicitly. Silence is information.

```json
{
  "clock": {"unit": "ms", "zero": "first displayed frame", "fps": 30},
  "events": [
    {"id":"cut07","type":"cut","t":6400,"frame":192,"err":17,"conf":0.98,"src":"shot detector"},
    {"id":"bt13","type":"beat","t":6433,"bar_pos":1,"err":20,"conf":0.91,"src":"beat tracker"},
    {"id":"sx04","type":"sfx","label":"whoosh","start":6080,"peak":6390,"end":6520,"conf":0.77},
    {"id":"w21","type":"word","text":"stop","start":6420,"end":6710,"stress":0.9},
    {"id":"cp21","type":"caption","text":"STOP","t":6433,"frame":193,"err":17},
    {"id":"zm03","type":"zoom","start":6400,"end":6600,"scale":[1.0,1.15]}
  ],
  "links": [
    {"a":"cut07","b":"bt13","offset":-33,"reads":"cut 1 frame before beat","verdict":"measured"},
    {"a":"sx04","b":"cut07","lead_start":320,"peak_offset":-10,"reads":"whoosh starts 320 ms early, peaks on the cut"},
    {"a":"cp21","b":"w21","offset":13,"reads":"caption with word"}
  ],
  "tests": [
    {"pattern":"cuts on beats","hits":12,"of":16,"tol":70,"chance":0.28,"p":0.0001,"median_offset":-33}
  ]
}
```

**Computing cut-to-beat alignment, step by step (120 bpm, 20 s, 16 cuts; my simulation)**
1. Beat gap = 60/120 = 500 ms.
2. For each cut: offset = cut time minus nearest beat. Negative means the cut leads.
3. Pick the tolerance *before* looking. ±70 ms is a common choice in music research and is what BEAT used. ±40 ms is stricter.
4. Chance level = 2 x tolerance / beat gap. Here 2 x 70 / 500 = **28%**.

| Tempo | Chance at ±40 ms | ±70 ms | ±100 ms | ±200 ms |
|---|---|---|---|---|
| 90 bpm | 12% | 21% | 30% | 60% |
| 120 bpm | 16% | 28% | 40% | 80% |
| 140 bpm | 19% | 33% | 47% | 93% |
| 174 bpm | 23% | 41% | 58% | 100% |

   Allowing half-beats as well doubles these.
5. Count hits and compare. With 16 cuts at 28% chance: 8 hits, p = 0.05 (weak). 10 hits, p = 0.004. 12 hits, p = 0.0001.
6. Report the median signed offset and the spread. In a simulated edit with 12 of 16 cuts placed one frame early, 13 of 16 hit and the median came out at -33 ms.

**How many cuts are needed? (my simulation: 60% of cuts truly aimed at beats, 25 ms scatter, ±70 ms, p < 0.01)**

| Cuts in clip | Hits needed | Chance of detecting the pattern |
|---|---|---|
| 5 | 5 | 18% |
| 8 | 6 | 60% |
| 12 | 8 | 74% |
| 16 | 10 | 83% |
| 24 | 13 | 98% |

With five cuts, say "too few to tell".

**How to avoid false links**
- **Many event types make coincidence normal.** With beats at 120 bpm, 2.8 words a second and 0.8 effects a second, a *random* cut lands within ±70 ms of at least one of them 57% of the time, 71% at ±100 ms, 95% at ±200 ms. (My arithmetic, assuming independent streams.) "The cut hits something" means nothing by itself.
- **Do not slide the whole track to find the best fit.** Trying shifts up to ±150 ms raised the average random hit rate from 28% to 46% in my simulation.
- **Choose the right null test.** They answer different questions:
  - *Move each cut independently at random:* are the cuts closer to beats than random cuts? Good default. Gave p = 0.0002 on the simulated edit.
  - *Slide all cuts together:* fails when the beat is perfectly regular. An 81% hit rate still gave p = 0.22, because one slide moves every cut in step.
  - *Shuffle the shot lengths:* useless if all shots are the same length (p = 1.0 for perfectly timed one-second shots).
- **One to one:** each beat can explain only one cut.
- **Check the parent cause.** A cut, caption and whoosh may all follow a word. The beat may be along for the ride.
- **Ask for repeats.** One hit is an event. Four similar hits are a style.
- **Use three verdicts:** measured, likely, unknown. For J and L cuts, treat unclear overlaps as straight, as CutCraft does.

**Measuring a J or L cut (worked example, my numbers)**
- Picture cut at 6.40 s. Old speaker's last word ends 6.85 s. New speaker's first word 6.95 s. The picture changed about 450 to 550 ms before the voice: **L-cut**.
- Picture cut at 6.40 s. New speaker's voice starts 5.90 s. The voice came 500 ms early: **J-cut**.
- If the voice changes within about 2 frames of the picture: straight cut.
- A voice-over over b-roll is neither. Check first that the speaker is seen in one of the two shots.

**What to hand the language model**
- Offsets already computed, in both ms and frames.
- At most a few dozen link rows at a time, grouped by shot, rather than the raw lists.
- Counts, medians, chance levels and p-values from code.
- Key frames around the few moments it must judge.
- Ask it *why* a pattern works, not *whether* the numbers line up.

### Gaps
- I found no study that tests a language model on exactly this task: a multi-track timeline of a short edited video in milliseconds. The evidence above comes from neighbouring tasks.
- The ±70 ms figure is a music-research convention, not a tested viewer threshold for cuts.
- My simulations use ideal beats and independent cuts. Real beat trackers make errors, including half and double tempo, which changes the chance level.

---

## 7. Pipeline or end-to-end: what does the evidence say for joint understanding?

### Takeaway
A strong reasoning model with good tools now matches or slightly beats the best end-to-end omni models on question answering. A weak pipeline loses badly. For exact timing, the outside route wins clearly. For mood, tone and music, direct hearing still adds something.

### Cited Findings

**For the outside route**
- **SleuthVLM (23 Nov 2026).** A vision model that never hears the audio reads a word-timed transcript and searches the video over many turns. Average over four omni benchmarks 75.0%, against 72.4% for Gemini 3.8 Flash and 70.1% for Qwen3.8-Omni-Flash. On short clips (Daily-Omni) it is roughly level: 84.4% against 84.0% and 85.1%. — [SleuthVLM, Table 1](https://arxiv.org/html/2611.06083)
- **TED (18 Oct 2026) is the cleanest comparison, because the model is the same.** Question: does the narrated action happen before, during or after it is spoken? Asked directly with full audio and video, Qwen3-Omni scored 29.35%. When speech times came from a speech recogniser, five silent video windows were checked separately, and simple code combined them, the *same model* scored 80.43%. Three other models went from 31 to 34% up to 79 to 82%. — [TED, Table 1](https://arxiv.org/html/2610.25352)
- **Daily-Omni's agent** of small separate models scored 61.82%, matching Qwen2.5-Omni-7B (62.07%) and beating several unified models. — [Daily-Omni, Table 2](https://arxiv.org/html/2505.17862)

**Against it**
- **DAVE:** a two-stage pipeline with Gemini 1.5 Flash scored 35.34%, while the same model given everything at once scored 49.53%. That pipeline passed only frames at the detected sound times. — [DAVE, Table 1](https://arxiv.org/html/2503.09321)
- **SleuthVLM with a weak driver:** using Qwen3-Omni as the reasoning model in the same harness dropped it 12.2 points below its own single pass. — [SleuthVLM, appendix](https://arxiv.org/html/2611.06083)

**Best of both**
- The same harness lifted omni models too: Gemini 3.8 Flash from 70.7% to 74.4% and Qwen3.8-Omni-Flash from 63.3% to 70.6% on LVOmniBench. — [SleuthVLM, Table 3](https://arxiv.org/html/2611.06083)
- Asking an omni model first to list events in order, then to answer, raised onset timing by 6.8 points but lowered three other tasks. — [AVTrace, Section 5](https://arxiv.org/html/2609.19991)

**In real editing work**
- On Timeline-Bench (56 full editing jobs), the best of 16 agents completed 15. Agents look at stills and "hear" through transcripts and level meters. They cut at 0.72 times the pace of the human edit. — [Timeline-Bench, 28 Sep 2026](https://arxiv.org/html/2609.35143)

**Side by side**

| | Inside one model | Outside, with tools |
|---|---|---|
| Timing | Seconds | Milliseconds, limited by the tool and the frame rate |
| Hears tone, mood, irony | Yes, imperfectly | Only what a tool writes down |
| Invented links | Common | Fewer, but false coincidences unless tested |
| Repeatable | Varies by run | Same input, same numbers |
| Effort | One call | Many tools, one shared clock to maintain |
| Main failure | Confident wrong timing | Something important was never measured |

### Inferences
- The conflict between DAVE and TED is mostly about design. TED kept evidence from the whole video and let code combine it. DAVE's pipeline threw most of the video away.
- For studying a short edited video: measure timing outside, then let an omni model listen for what tools miss (energy, humour, why a drop works), and check its timing claims against the measurements.

### Gaps
- No head-to-head test on edited short video, or on cut, beat, caption and effect timing.
- SleuthVLM compares different base models (its best result uses Opus 5.5), so its lead mixes "tools" with "stronger reasoner". Its closed-model scores are copied from Qwen's report.

---

## 8. Can a language model that takes no audio still reason well about sound from a timeline?

### Takeaway
Yes for speech, and largely for events that a tool has named and timed. Weaker for music and for how something sounds. The limit is what the timeline contains.

### Cited Findings
- **Captions alone can be enough.** TAC-V turns a video into timestamped text about picture and sound. A text-only reasoner that saw and heard nothing scored 77.9% on Daily-Omni, against 76.2% for Qwen3-Omni in that paper. On WorldSense it reached only 58.6%, against 65.1% for Gemini 2.5 Pro. — [TAC, Table 4](https://arxiv.org/html/2602.15766)
- **Caption quality decides it.** With the same reasoner, weaker captioners scored 41.4% and 68.4% on Daily-Omni. — [TAC, Table 4](https://arxiv.org/html/2602.15766)
- **Speech carries most of the value.** Removing the transcript cost SleuthVLM 17.4 points on short videos and 16.6 on long ones. — [SleuthVLM, Table 5](https://arxiv.org/html/2611.06083)
- **Music is where text falls short.** By sound type on LVOmniBench, SleuthVLM with a small model: speech 63%, music 53%, other sound 52%. — [SleuthVLM, Table 4](https://arxiv.org/html/2611.06083)
- **Better tools close part of the gap.** Adding measured signal data raised music accuracy by 3.2 points on WorldSense and 2.2 on OmniVideoBench with Opus 5.5. Adding a sound captioner to a smaller model gave 10.9 and 2.2. — [SleuthVLM, Section 4.3](https://arxiv.org/html/2611.06083)
- Even so, on OmniVideoBench's *music* questions the no-audio system (59.34% with signal data) beat Gemini 3.0 Pro listening directly (52.81%). — [SleuthVLM, Table 8](https://arxiv.org/html/2611.06083)
- **Older evidence pointed the other way.** Gemini 1.5 Pro on WorldSense: silent video 34.4%, with subtitles 39.3%, with real audio 48.0%. For music questions: 35.4%, 39.2%, 49.8%. — [WorldSense, Table 3](https://arxiv.org/html/2502.04326)
- OmniVideoBench's authors concluded transcripts help but cannot replace hearing for non-speech sound. — [OmniVideoBench, Section on ASR](https://arxiv.org/html/2510.10689)

### Inferences
- What to add so a deaf model can reason about sound: beats and bars with confidence, loudness curve summarised per shot, music sections and drop-outs, silences, effect type with start, peak and end, word times, word stress, and a one-line plain description of each sound.
- For "the music drops out for the punchline", a timeline handles it well: "music level falls 24 dB at 11.20 s, voice alone 11.20 to 12.05 s, music returns 12.10 s on the laugh". (Illustrative numbers.)
- What it cannot recover: whether a voice sounds sarcastic, whether a sample is a known meme, whether the mix feels cheap. Ask an audio model and store its answer as an *opinion*, not a measurement.

### Gaps
- These benchmarks are mostly speech questions (75.2% on LVOmniBench), so they flatter text pipelines.
- No test found that isolates timing questions about music or effects for a text-only reader.

---

## Handle with care

- Do not say models cannot detect small offsets "below X ms". Nobody has published that curve. Say the tests used 500 ms or more, and the open models failed those.
- Do not quote a share of reels that are cut on the beat. No source exists that I could find.
- Lip-sync limits are about speech. Applying them to cuts and beats is an assumption.
- Lin et al. used shifts of about half a bar, not a few frames. It shows alignment matters, not how exact it must be. Its text gives 143 participants in one place and 145 in another.
- All simulation numbers here are my own.

**Could not open:** FAVE full paper, Wenberg and Carlgren (2021), Eg and Behne (2015).

---

# Part 13: How editors break a video down

Research date: 2026-12-30. Every source below was opened. For long papers and guidelines the relevant sections were read, not every page. Lines marked "abstract only" rest on the abstract. TikTok pages were read through the Internet Archive because TikTok could not be reached from this network; Meta pages were read through a fetch tool, one of them in Hindi. Film-scholar terms are paraphrased, not quoted.

**Evidence tags used on each line**

| Tag | Meaning |
|---|---|
| [PR] | Peer-reviewed paper |
| [PP] | Preprint or conference workshop paper, not confirmed as peer-reviewed |
| [STD] | Technical standard, regulator or broadcaster rule |
| [PLAT] | Statement by the platform itself (self-interested, usually no method given) |
| [TXT] | Film-school glossary, book, or named practitioner |
| [VENDOR] | Company study used as marketing |
| [CALC] | My own arithmetic from a cited number |

**Three ways to get an attribute** (used throughout)

- **Measure**: a program can compute it from pixels, audio or timestamps. Example: seconds between cuts.
- **Model**: a vision-language model has to look and label it. Example: "medium close-up".
- **Human**: people themselves disagree, or the answer is a matter of taste. Example: "does this cut feel right?"

---

## 1. Frame: composition, layout, safe areas, colour, type

### Takeaway
A frame splits into things with exact numbers (text size, contrast, position, colour) and things that need a label (composition, lighting mood). The most repeated composition rule, the rule of thirds, has weak evidence behind it; the platform safe areas and text-size rules are far more solid and directly usable.

### Cited Findings

**Composition and layout**
- The rule of thirds says the focus point should sit on a third line or a crossing. A test with 30 raters found aesthetic scores had only a weak link with how strongly people felt an image followed the rule, and no link with the computed value. Highly rated photos and a large set of paintings scored about as low as photos that ignore the rule. The authors conclude it plays a minor role, if any. [PR] — [Amirshahi et al. 2014, Art & Perception](https://uniklinikum-jena.de/anatomie1_media/Inhalte/AmirshahiARTP2014-font-1.pdf)
- Viewers' eyes jump back toward the middle of the screen after a cut: gaze sits closest to centre about 333 ms after the cut, and different viewers' gaze is most tightly clustered in the first 533 ms. So where the subject sits at the moment of the cut matters. [PR] — [Mital, Smith, Hill & Henderson 2011, Cognitive Computation](https://link.springer.com/article/10.1007/s12559-010-9074-z)
- Motion is the strongest single predictor of where people look in a moving scene. [PR] — [Mital et al. 2011](https://link.springer.com/article/10.1007/s12559-010-9074-z)
- Definitions for camera height, angle, canted (tilted) frame, aspect ratio, shallow and deep focus: [TXT] — [Yale Film Analysis, Cinematography](https://filmanalysis.yale.edu/cinematography/)

**Safe areas (parts of a vertical frame that app buttons and captions cover)**
- Instagram Reels ads: keep text, logos and key elements out of at least the top 14%, bottom 35% and 6% on each side. Recommended size 1440 × 2560. [PLAT] — [Meta Ads Guide, Instagram Reels video](https://www.facebook.com/business/ads-guide/update/video/instagram-reels)
- On a 1080 × 1920 frame that leaves a box about 950 × 979 px, starting 269 px from the top. [CALC] from the Meta figures.
- Google publishes a "universal safe zone" for vertical YouTube and Shorts ads, but as an image and downloadable template, with no numbers in the text. [PLAT] — [Google Ads Help](https://support.google.com/google-ads/answer/13547298?hl=en)
- TikTok's advice page only tells advertisers to stay inside the safe zone given in its ad specifications. [PLAT] — [TikTok creative best practices, archived Dec 2025](https://web.archive.org/web/20251204142451/https://ads.tiktok.com/help/article/creative-best-practices)

**Colour and contrast**
- Text contrast: 4.5:1 is the accessibility minimum for normal text, 3:1 for large text (18 pt, or 14 pt bold). [STD] — [WCAG understanding page, contrast minimum (W3C source)](https://raw.githubusercontent.com/w3c/wcag/main/understanding/20/contrast-minimum.html)
- Colourfulness can be computed from the mean and spread of pixels in colour space. The proposed metric matches human ratings at about 94–95% correlation. [PR] — [Hasler & Süsstrunk 2003](https://infoscience.epfl.ch/record/33994/files/HaslerS03.pdf)
- Colour palettes of films and trailers have been compared with "movie barcodes" (one colour strip per frame). [TXT] — [Redfern, Computational Film Analysis with R](https://cfa-with-r.netlify.app/)

**Type**
- BBC rule for vertical (9:16) video: line height 3.9%–4.5% of video height (4.2% is typical), up to about 25 characters per line in a region 90% wide, and at most three lines. Landscape uses 7%–8% line height and two lines. [STD] — [BBC Subtitle Guidelines](https://www.bbc.co.uk/accessibility/forproducts/guides/subtitles/)
- 4.2% of 1920 px is about 81 px line height. [CALC]
- UK TV adverts: preferred minimum text height is 30 lines on a 1080-line picture, or 26 when the text sits on a solid single-colour block. [STD] — [BCAP guidance on superimposed text](https://www.asa.org.uk/static/uploaded/c658b5c6-d6a3-47f0-a2b878416e141216.pdf)

**How well models label the frame**
- GPT-4o scored 63.3% on shot size, 60.2% on angle, 49.1% on shot colour and 79.8% on main subject in a benchmark of edited video. These are older models; treat them as a floor. [PR] — [VEU-Bench, CVPR 2025](https://arxiv.org/abs/2504.17828)
- Across eight cinematography skills (size, framing, angle, lens, lighting type, lighting condition, composition, movement), the best of 24 models tested averaged under 60%. [PR] — [ShotBench, NeurIPS 2025](https://arxiv.org/abs/2506.21356)

**Why editors make these choices**: a close view shows detail and emotion, a wide view shows place and relation; low or high angle and frame tilt change how powerful or stable a subject feels. [TXT] — [Yale Cinematography](https://filmanalysis.yale.edu/cinematography/). One scholar notes Bordwell rejects a fixed dictionary of the "low angle always means power" kind: meaning depends on context. [TXT] — [Højbjerg, P.O.V.](https://pov.imv.au.dk/Issue_04/section_1/artc2A.html)

### Inferences
- Record subject position as a normalised box (0–1), not as "follows the rule of thirds". The number transfers; the label adds little.
- Record text position relative to the safe box, not only the full frame. A caption at 60% height may be there because of the app's buttons, not taste.
- Colour should be stored as numbers (average, spread, contrast, dominant hues) plus one human-readable phrase. Named palettes alone are too vague to reproduce.

### Gaps
- No public measurement found of real caption sizes on TikTok, Reels or Shorts. BBC values are a readability rule, not a description of what creators do (they usually look larger).
- TikTok's exact safe-zone pixels could not be confirmed: TikTok's site timed out from this network and the archived specification page failed to load.

---

## 2. Shot: size, angle, lens, camera move, duration

### Takeaway
A shot is the run of frames between two joins. Duration is measured almost perfectly; size and angle are model labels with moderate reliability; camera move is the weak point, for models and for untrained people.

### Cited Findings

**Shot size (how much of the subject fills the frame)**

| Name | Definition | Source |
|---|---|---|
| Extreme wide / long | Subject barely shown; the place is the point | [AVE](https://arxiv.org/abs/2207.09812) |
| Wide / long | Whole subject; a standing person nearly fills the height | [AVE](https://arxiv.org/abs/2207.09812), [Yale](https://filmanalysis.yale.edu/cinematography/) |
| Medium long | An object four or five feet high fills most of the frame height | [Yale](https://filmanalysis.yale.edu/cinematography/) |
| Medium | About waist up (AVE); knees or waist up (MovieShots) | [AVE](https://arxiv.org/abs/2207.09812), [MovieShots](https://arxiv.org/abs/2008.03548) |
| Medium close-up | Chest up | [Yale](https://filmanalysis.yale.edu/cinematography/) |
| Close-up | Head, face or hand fills the frame | [Yale](https://filmanalysis.yale.edu/cinematography/), [MovieShots](https://arxiv.org/abs/2008.03548) |
| Extreme close-up | So tight that the subject's edges are cut off | [AVE](https://arxiv.org/abs/2207.09812) |

- The two big datasets disagree on where "medium" ends, so any label needs its definition stored with it. Yale also warns that size names are relative: they depend on the other shots in the same film. [TXT] — [Yale](https://filmanalysis.yale.edu/cinematography/)

**Other shot attributes**
- Angle (AVE): aerial, overhead, eye level, high, low. Type: single, two-shot, three-shot, group, over-the-shoulder, insert. Motion: locked, pan/truck, tilt/pedestal, zoom/dolly, handheld. [PR] — [AVE, ECCV 2022](https://arxiv.org/abs/2207.09812)
- Lens: a wide lens bends straight lines near the edges and exaggerates depth; a tracking shot moves through space; a whip pan is so fast the image smears. [TXT] — [Yale](https://filmanalysis.yale.edu/cinematography/)
- CameraBench built a list of over 50 camera-motion primitives with working cinematographers and says AVE confuses rotation with movement through space (pan versus truck). [PR] — [CameraBench 2025](https://arxiv.org/abs/2504.15376)

**Reliability**
- People: film-trained annotators beat untrained ones by more than 15% on camera motion; practice with feedback added another 10–15%. [PR] — [CameraBench](https://arxiv.org/abs/2504.15376)
- Machines: the best method in CameraBench reached 50% average precision, and no method solves the task. [PR] — [CameraBench](https://arxiv.org/abs/2504.15376)
- GPT-4o scored 35.2% on shot motion and 33.3% on playback speed. [PR] — [VEU-Bench](https://arxiv.org/abs/2504.17828)
- Over half of 24 models failed to pass 40% on camera movement. [PR] — [ShotBench](https://arxiv.org/abs/2506.21356)
- Expert annotators reached 95% consistency on five sizes and four moves after three rounds. [PR] — [MovieShots](https://arxiv.org/abs/2008.03548)
- Medium is the most common size in film scenes and extreme close-up is rare, which pushes trained models to guess "medium". [PR] — [AVE](https://arxiv.org/abs/2207.09812)

**Typical durations** are in sections 8 and 10.

**Size and framing in short video**
- In 400 hand-labelled TikToks, 64% of viral and 54% of non-viral videos used close-ups; long shots appeared in 17% of non-viral but only 1% of viral ones. 70% of viral videos had the speaker facing the viewer ("second person"), against 60% of non-viral. Raters agreed strongly on scale (kappa 0.89), text (0.89) and point of view (0.81). [PR, small and from early 2021] — [Ling et al. 2022](https://arxiv.org/abs/2111.02452)

### Inferences
- For a real shot, camera motion is best measured geometrically (track points, fit how the frame moves) and only then named by a model. A 2021 system did this: it matched key points between frames, excluded faces and bodies, and stored the move as a transformation over time, which could then be applied to other footage ([Frey et al. 2021](https://arxiv.org/abs/2105.06988)).
- In short video much "camera movement" is added in the edit (a slow push-in on a still or a punch-in crop). Record the source separately: real camera, digital move, or generated. The reproduction method differs.

### Gaps
- No measured distribution of shot sizes or camera moves for a large, random short-video sample was found.

---

## 3. Join: cuts and transitions

### Takeaway
Finding the join is easy; naming its kind is hard. Models name cut types correctly only about a third of the time, and the kind usually depends on both picture and sound. Most joins are plain cuts, and viewers miss roughly one in six.

### Cited Findings

**Accepted definitions**

| Join | Definition | Source |
|---|---|---|
| Cut | Two shots joined directly, no effect | [VEU-Bench](https://arxiv.org/abs/2504.17828) |
| Transition | A move to the next shot using a visible effect | [VEU-Bench](https://arxiv.org/abs/2504.17828) |
| Cutting on action / match on action | Cut while the subject is still moving, carrying the movement across | [MovieCuts](https://arxiv.org/abs/2109.05569), [Yale](https://filmanalysis.yale.edu/editing/) |
| Match cut / graphic match | Shots matched by a concept, action, shape or colour | [MovieCuts](https://arxiv.org/abs/2109.05569), [Yale](https://filmanalysis.yale.edu/editing/) |
| Jump cut | A visible skip that breaks smooth continuity; Yale calls it a sign of rupture with mainstream storytelling. In short talking-head video it is used to compress speech | [Yale](https://filmanalysis.yale.edu/editing/), [Dost & Huang 2026](https://archives.marketing-trends-congress.com/2026/PDF/paper_professor_DOST_HUANG.pdf) |
| J-cut | You hear the next shot before you see it | [MovieCuts](https://arxiv.org/abs/2109.05569) |
| L-cut | The current shot's sound carries on over the next picture | [MovieCuts](https://arxiv.org/abs/2109.05569) |
| Cutaway | Cut to an insert and back | [MovieCuts](https://arxiv.org/abs/2109.05569) |
| Reaction cut | Cut to a person's response | [MovieCuts](https://arxiv.org/abs/2109.05569) |
| Cross cut | Back and forth between places | [MovieCuts](https://arxiv.org/abs/2109.05569) |
| Emphasis cut | Wide to close, or the reverse, on the same thing | [MovieCuts](https://arxiv.org/abs/2109.05569) |
| Smash cut | Abrupt cut for effect | [MovieCuts](https://arxiv.org/abs/2109.05569) |
| Dissolve | First image fades while second appears | [Yale](https://filmanalysis.yale.edu/editing/) |
| Wipe | A line crosses the screen replacing the shot | [Yale](https://filmanalysis.yale.edu/editing/) |
| Whip-pan join | A hidden cut inside two fast camera swings | [Yale](https://filmanalysis.yale.edu/cinematography/) |

- One cut can carry several labels at once; reaction cut plus L-cut is a common pair. Reaction cuts are the most frequent type in film, then speaker change and cutting on action; match and smash cuts are rare. [PR] — [MovieCuts, 173,967 clips](https://arxiv.org/abs/2109.05569)
- In 99 social "cinematic" ads: cut on action appeared in 52.2%, montage 37.4%, cut to the beat 22.2%, movement match cut 18.2%. These are shares of ads containing the technique, not shares of cuts. [PP] — [Law et al. 2026](https://arxiv.org/abs/2608.24329)

**Do viewers notice cuts?**
- Asked to press a button at every cut in film clips, viewers missed 15.8% overall. Cuts to a new scene: 9.4% missed. Within the same scene: 25.1%. On matching action: 32.4%. Following someone's gaze: 10.9%. [PR] — [Smith & Henderson 2008](https://bop.unibe.ch/JEMR/article/view/2264)
- Average time to press the button after a noticed cut was 489 ms (this includes the hand response). [PR] — [Smith & Henderson 2008](https://bop.unibe.ch/JEMR/article/view/2264)

**Machine reliability**
- Shot boundaries: a detector used to build MovieCuts had 97.3% precision and 98.5% recall on film. [PR] — [MovieCuts](https://arxiv.org/abs/2109.05569)
- Short video is harder: stacked gradual effects, three-part split screens and fast changes inside a shot confuse detectors, which is why a short-video dataset was built. [PR] — [AutoShot / SHOT, CVPR 2023 workshop](https://arxiv.org/abs/2304.06116)
- Cut type: best trained model 47.7% mean average precision. Audio alone 27.2%, picture alone 44.0%, both 46.6%, with L-cut, J-cut and speaker change gaining most from sound. [PR] — [MovieCuts](https://arxiv.org/abs/2109.05569)
- General models on a seven-way technique quiz with five options (chance is 20%): Gemini 2.5 Pro 34.7%, GPT-4o 24.7%. For Gemini 2.5 Pro by type: J-cut 38.5, L-cut 31.2, cutaway 39.0, match 35.3, jump 36.4, invisible 13.6, smash 29.7. [PR] — [VEBench, CVPR 2026 Findings](https://arxiv.org/abs/2605.03276)

**Why this join and not another**
- Walter Murch's order of priority for a good cut: emotion 51%, story 23%, rhythm 10%, eye-trace 7%, flat-screen direction 5%, 3D space 4%. He says to give up items from the bottom of the list first. [TXT, an editor's opinion, not a measurement] — [UT Austin course page on *In the Blink of an Eye*](https://cloud.wikis.utexas.edu/wiki/spaces/rtf318/pages/80022510/Murch+s+Rule+of+Six)
- Continuity editing works by leading attention: if the thing viewers want to look at next is where they are already looking just after the cut, the join feels smooth. [PR] — [Smith 2012, Attentional Theory of Cinematic Continuity](https://eprints.bbk.ac.uk/id/eprint/6679/1/6679.pdf)
- When inexperienced adult viewers saw film for the first time, what made a cut understandable was a familiar line of action, not similarity to natural sight. [PR, abstract only] — [Schwan & Ildirar 2010](https://pubmed.ncbi.nlm.nih.gov/20530390/)

### Inferences
- J and L cuts can be **measured** without a model: find the time of the picture cut, find the time the voice or room sound changes, subtract. The offset in milliseconds is the attribute; the name follows from its sign.
- A jump cut is also measurable: same background and same person either side of the cut, with a skip in pose and removed silence in the audio.
- Match cuts, smash cuts and "invisible" cuts need a model or person, and confidence should be low.

### Gaps
- Typical J- and L-cut offsets: only glossary numbers exist, for example 6–12 frames for a quick hand-off and 0.5–2 seconds for a normal dialogue split, and that page itself says these are conventions, not rules ([Valmera glossary](https://valmera.io/glossary/j-cut-and-l-cut)). No measured corpus found.
- No measured lengths for transitions (whip, zoom, glitch) in short video were found.

---

## 4. Motion graphics: entrance, hold, exit, stagger, easing, overshoot, anticipation, blur

### Takeaway
Everything here has a number, and good reference values exist, but they come from app and web interface guides, not from social video. Motion and timing are also what today's models get wrong most when rebuilding a clip, so this layer should be measured frame by frame, never described from sampled stills.

### Cited Findings

**Definitions**
- **Easing**: the curve that maps time passed to progress made, so movement speeds up and slows down. [STD] — [W3C CSS Easing draft](https://drafts.csswg.org/css-easing-2/). IBM's guide says strictly linear movement looks unnatural. [TXT] — [Carbon Design System, motion](https://carbondesignsystem.com/elements/motion/overview/)
- **Slow in and out, anticipation, follow-through, staging, timing**: from Disney's 1930s animation principles, set out for computer animation by Lasseter in 1987. Anticipation is a small preparing move before the main one; follow-through is how an action ends and leads into the next. [TXT] — [ACM SIGGRAPH education summary of Lasseter 1987](https://education.siggraph.org/static/HyperGraph/animation/character_animation/principles/prin_trad_anim.htm)
- **Stagger**: an incremental delay in start times across moving elements. [PR, abstract only] — [Chevalier, Dragicevic & Franconeri 2014](https://pubmed.ncbi.nlm.nih.gov/26356938/)
- **Overshoot**: the element goes past its end point and settles back. The common web version is `cubic-bezier(0.34, 1.56, 0.64, 1)`. [TXT] — [easings.net source](https://raw.githubusercontent.com/ai/easings.net/master/src/easings.yml). Its peak is 10% past the target at 58% of the duration. [CALC]
- **Motion blur**: set by shutter angle. Around 180° is by far the most common in cinema, which is about 1/48 s at 24 fps. Lower looks crisp and jittery, higher looks smeared. [TXT] — [RED, shutter angle](https://www.reddigitalcinema.com/red-101/shutter-angle-tutorial)

**Reference durations (interface design, not social video)**

| System | Values | Source |
|---|---|---|
| Material Design | 16 steps: short 50–200 ms, medium 250–400, long 450–600, extra long 700–1000. Bigger area or travel means longer | [Material Components docs](https://raw.githubusercontent.com/material-components/material-components-android/master/docs/theming/Motion.md) |
| IBM Carbon | 70, 110, 150, 240, 400, 700 ms | [Carbon](https://carbondesignsystem.com/elements/motion/overview/) |
| Nielsen Norman Group | Most animations 100–500 ms; about 100 ms feels instant; 200–300 ms for large changes; 500 ms starts to feel slow and annoying | [NN/g](https://www.nngroup.com/articles/animation-duration/) |

**Reference curves**
- Material: enter `cubic-bezier(0.05, 0.7, 0.1, 1)` (fast start, long soft stop); exit `cubic-bezier(0.3, 0, 0.8, 0.15)`. Springs use a damping of 0.9 for movement and 1.0 for colour and fade. [TXT] — [Material Components docs](https://raw.githubusercontent.com/material-components/material-components-android/master/docs/theming/Motion.md)
- Carbon: enter `cubic-bezier(0, 0, 0.38, 0.9)`, exit `cubic-bezier(0.2, 0, 1, 0.9)`. [TXT] — [Carbon](https://carbondesignsystem.com/elements/motion/overview/)
- A spring with damping 0.9 overshoots by only 0.15%, effectively none. 0.7 gives 4.6%, 0.5 gives 16%, 0.4 gives 25%. [CALC, standard spring formula]

**What has actually been tested**
- Slow-in/slow-out beat constant speed for following moving objects, though results varied by the kind of transition. Before that study there was no data behind the rule. [PR, abstract only] — [Dragicevic et al. 2011, CHI](https://doi.org/10.1145/1978942.1979233)
- Staggering made no useful difference to following objects, and sometimes made it worse, probably because it hides which items move together. [PR, abstract only] — [Chevalier et al. 2014](https://pubmed.ncbi.nlm.nih.gov/26356938/)

**Types of edit element**
- Edit3K groups editing elements into six kinds: video effect, animation, transition, filter, sticker, text; 3,094 elements across 618,800 rendered clips. [PP] — [Edit3K](https://arxiv.org/abs/2403.16048)

**How well models recover motion**
- Asked to rebuild 420 motion-graphics videos as code from pixels alone, all 16 models scored lowest on motion. Timing edits were the hardest edits to make correctly. The best model fully passed text, layout and style on roughly 79–81% of videos, timing on 73%, motion on 65%. [PP] — [ReelCodeBench, Nov 2026](https://arxiv.org/abs/2611.36565)
- On animated web pages, movement through space was hardest and simple appear/disappear was easiest. Fast continuous effects such as shake, text scramble and number counters were worst. Inspecting single frames improved animation scores by 11.6–15.6%, and comparing its own render with the original added 4–7% more. [PP] — [AnimWeb-Bench, Nov 2026](https://arxiv.org/abs/2611.09769)

### Inferences
- At 30 fps a 200 ms entrance is only 6 frames. That is enough to tell "fast then soft" from "linear", but several curves will fit equally well. Report the fitted curve **and** its error, and prefer 60 fps sources. [CALC]
- Model any animated element with eight numbers: start time, enter duration, enter curve, overshoot %, hold duration, exit duration, stagger gap, blur. Plus the property that changes (position, scale, opacity, rotation, mask).
- Staggering is an aesthetic choice, not a clarity aid. Copy it for look, do not justify it as "helps the viewer follow".

### Gaps
- No study was found that measured entrance times, overshoot, stagger gaps or easing in TikTok, Reels or Shorts. The interface numbers are a starting guess. This would have to be measured first-hand.

---

## 5. Captions and on-screen text

### Takeaway
Readable text needs about a third of a second per word for running captions, or 0.2 seconds per word plus two to three seconds for a standalone title. Popular word-by-word captions break these rules, and the claim that they raise watch time rests on company blogs only.

### Cited Findings

**How long text must stay**

| Rule | Value | Source |
|---|---|---|
| BBC running captions | 160–180 words per minute, about 0.33–0.375 s per word; aim for at least 0.3 s per word | [BBC](https://www.bbc.co.uk/accessibility/forproducts/guides/subtitles/) [STD] |
| Netflix English | Up to 20 characters per second for adults, 17 for children; 42 characters per line; two lines | [Netflix English guide](https://partnerhelp.netflixstudios.com/hc/en-us/articles/217350977-English-USA-Timed-Text-Style-Guide), [general](https://partnerhelp.netflixstudios.com/hc/en-us/articles/215758617-Timed-Text-Style-Guide-General-Requirements) [STD] |
| Netflix shortest and longest | At least 5/6 s (20 frames at 24 fps), at most 7 s | [Netflix general](https://partnerhelp.netflixstudios.com/hc/en-us/articles/215758617-Timed-Text-Style-Guide-General-Requirements) [STD] |
| UK TV advert titles | 0.2 s per word **plus** 2 s to notice it (9 words or fewer) or 3 s (10 or more). Count all text on screen, including text also spoken | [BCAP guidance](https://www.asa.org.uk/static/uploaded/c658b5c6-d6a3-47f0-a2b878416e141216.pdf) [STD] |
| TikTok advice for ads | 5–10 words per second | [TikTok best practices, archived](https://web.archive.org/web/20251204142451/https://ads.tiktok.com/help/article/creative-best-practices) [PLAT] |

- TikTok's figure equals 300–600 words per minute, about two to three-and-a-half times the BBC rate. TikTok gives no source. [CALC]
- Viewers coped well with subtitles at 12, 16 and 20 characters per second. The slow ones caused more re-reading and more frustration in English clips. 74 participants. [PR] — [Szarkowska & Gerber-Morón 2018, PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0199331)

**Timing against speech and cuts**
- Netflix: text starts within 1–2 frames of the first sound of the words, and should stay about half a second after speech ends. If speech starts within half a second after a cut, start the text on the first frame of the new shot. Gaps between captions are either 2 frames or at least half a second. [STD] — [Netflix timing guide](https://partnerhelp.netflixstudios.com/hc/en-us/articles/360051554394-Timed-Text-Style-Guide-Subtitle-Timing-Guidelines)
- BBC: it is less tiring when captions and shots change together; captions should not run ahead of or behind speech by more than 1.5 s; do not reveal a dramatic moment early. [STD] — [BBC](https://www.bbc.co.uk/accessibility/forproducts/guides/subtitles/)

**Words per caption**
- No accepted standard exists for short video. A study of TikTok subtitle styles says the platform has never published subtitle guidelines; its examples range from up to four lines to a line break every two or three words. [PR] — [Journal of Audiovisual Translation 2025](https://doi.org/10.47476/jat.v8i1.2025.339)
- A widely used caption library groups words by **time**, not count. Its documented example uses 1,200 ms per group, and says low values give word-by-word animation. [TXT] — [Remotion docs](https://www.remotion.dev/docs/captions/create-tiktok-style-captions)

**Does style matter?**
- One-line versus two-line captions in vertical video, 211 people, webcam eye tracking: two lines drew more looking time and more re-visits, even after allowing for text length. [PR, abstract only] — [Applied Cognitive Psychology 2026](https://doi.org/10.1002/acp.70262)
- Captions without punctuation or capitals were enjoyed slightly more (2.34 versus 2.19 out of 5; 171 people). Emojis made no significant difference. A follow-up with two pairs of real posts leaned the same way but had only 246–953 viewers per post. [PR, small] — [JAT 2025](https://doi.org/10.47476/jat.v8i1.2025.339)
- More than 100 studies find captions help comprehension, attention and memory of a video in general. [PR review] — [Gernsbacher 2015](https://pubmed.ncbi.nlm.nih.gov/28066803/)
- Showing each word once with no way to look back harms comprehension. The study was about speed-reading apps, not captions, but the display is similar. [PR, abstract only] — [Schotter, Tran & Rayner 2014](https://pubmed.ncbi.nlm.nih.gov/24747167/)
- 67% of viral and 30% of non-viral TikToks in a 400-video sample had on-screen text. [PR, small] — [Ling et al. 2022](https://arxiv.org/abs/2111.02452)
- 44.4% of 99 cinematic social ads had overlaid text. [PP] — [Law et al. 2026](https://arxiv.org/abs/2608.24329)

### Inferences
- At 180 words per minute a single-word caption lasts about 0.33 s and a three-word group about 1 s. One-word captions sit well below Netflix's 0.83 s minimum; three-word groups just clear it. Single-word captions work because the voice carries the meaning; they should not be used for text that is not spoken. [CALC]
- Measure four numbers per caption style: words per group, group duration, lead or lag against the spoken word, and what fraction of words are emphasised. Then label the emphasis type (colour, size, box, bounce).

### Gaps
- No peer-reviewed test of animated or word-by-word captions on short video was found.
- No corpus measurement of words per caption or caption position on social video was found.

---

## 6. Sound: music, hits, risers, silence, ducking

### Takeaway
Sound events are easy to time and hard to name. Two facts are well supported: cuts on the beat please viewers even when they do not notice, and speech needs the music at least 10 loudness units lower. Advice on risers and hits is craft knowledge without tests on video.

### Cited Findings
- **Cuts on the beat**: music videos with cuts aligned to beats were rated more pleasurable than misaligned ones, although viewers were not aware of the change. [PR, abstract only] — [Lin, Yeh & Shams 2022](https://pubmed.ncbi.nlm.nih.gov/35398533/)
- Yet only 22.2% of cinematic social ads used cutting to the beat. [PP] — [Law et al. 2026](https://arxiv.org/abs/2608.24329)
- **Ducking** means lowering the background while someone speaks. A listening test with 22 people led to a recommendation of at least 10 LU difference for speech over music and 15 LU for speech over background noise. Non-experts wanted 4 LU more than experts, and tastes varied widely. [PR, abstract only] — [Torcoli et al. 2019](https://cris.fau.de/publications/234640600/)
- **Riser (uplifter)**: a sound gradually pitched upward, signalling that the section is heading somewhere. In dance music, builds also use a drum pattern that keeps halving its note length, removal of the bass and kick, then their return at the drop. The example track used builds of 32 s and 16 s. This is music analysis, not a listener test. [PR] — [Solberg 2014, Dancecult](https://dj.dancecult.net/index.php/dancecult/article/view/451)
- **Sound bridge**: sound from one scene carrying into another, or arriving early. **Diegetic** sound belongs to the scene; **non-diegetic** sound, such as background music, is laid on top. [TXT] — [Yale, Sound](https://filmanalysis.yale.edu/sound/)
- **Voice energy should match the picture**: in 12,842 Douyin product videos, engagement rose when vocal excitement and visual change matched. Medium vocal excitement did best; very high and very low did worse. [PR, correlation] — [JTAER 2025](https://www.mdpi.com/0718-1876/20/2/69)
- In about 10,000 Estonian brand TikToks, original spoken audio had the largest modelled link with likes of any design choice. [PP, correlation] — [Paekivi & Karjus 2026](https://arxiv.org/abs/2606.16053)
- Professional editors reviewing AI-made ads complained about missing sound at key actions, music that cut off suddenly, and edits that missed the musical drop. [PP, six editors] — [Law et al. 2026](https://arxiv.org/abs/2608.24329)

**Is sound on or off?**
- Meta says more than 75% of Reels views on Instagram have the sound on. No method given. [PLAT] — [Meta for Developers, Nov 2024](https://developers.facebook.com/blog/post/2024/11/07/unlock-the-power-of-reel-ads/)
- 88% of TikTok users called sound essential to the experience, in research TikTok paid for. This is opinion, not measured listening. [PLAT] — [TikTok/Kantar, archived](https://web.archive.org/web/20231214024609/http://www.tiktok.com/business/en-US/blog/kantar-report-how-brands-are-making-noise-and-driving-impact-with-sound-on-tiktok)

### Inferences
- Store sound as a list of timed events (beat, downbeat, hit, riser start and end, silence start and end) with the distance from each to the nearest cut and nearest graphic entrance. The pattern of distances is the style; the song is content.
- Ducking is measurable as a loudness difference during speech and a fade time in and out.

### Gaps
- No experiment on risers, impact hits, whooshes or pre-drop silence in short video was found.
- No measured typical offset between cuts and beats in real social edits was found.

---

## 7. Structure: hook, promise, build, payoff, loop, call to action

### Takeaway
Structure is the part most teachers talk about and the least standardised. People agree moderately on concrete parts (is there a hook, is there a call to action) and barely at all on deeper story theory. The opening seconds do matter a lot, but the evidence supports about five seconds as clearly as three.

### Cited Findings

**What the parts are**
- TikTok's own recipe: a hook, then selling points, then a clear call to action. Put the proposition in the first 3 seconds and the hook in the first 6. [PLAT] — [TikTok best practices, archived](https://web.archive.org/web/20251204142451/https://ads.tiktok.com/help/article/creative-best-practices)
- Openings in about 10,000 brand TikToks: provocative question or statement 29.3%, starting in the middle of the action 25.7%, surprising image 22.3%. [PP] — [Paekivi & Karjus 2026](https://arxiv.org/abs/2606.16053)
- A 2026 short-video schema labels each segment as exposition, rising action, climax, falling action or resolution, and allows other templates such as three-act or tutorial. [PP] — [SV6D / Leum-VL](https://arxiv.org/abs/2603.20354)
- Feature films tend to fall into four roughly equal parts, and shot length, motion and brightness shift with them. [PR] — [Cutting 2016](https://cognitiveresearchjournal.springeropen.com/articles/10.1186/s41235-016-0029-0)

**How much the opening matters**
- Across 90,000 Snapchat videos, the share of viewers staying past 5 seconds correlated 0.926 with overall watch depth. Both measures have two humps: videos are mostly skipped at once or mostly watched. [PR] — [Li et al., ECCV 2024](https://arxiv.org/abs/2410.00289)
- On 10,000 TikToks run by one agency, median viewers left were 84% at 1 s, 56% at 3 s, 44% at 5 s, 28% at 10 s. [VENDOR] — [MuseOn, July 2026](https://www.museon.ai/blog/hooked-or-skipped)
- People watched 45% of TikTok videos to the end, stable over time; data donated by 347 users. [PR] — [Zannettou et al., CHI 2024](https://arxiv.org/abs/2301.04945)
- A Meta and University of Maryland study defines the "hooking period" as the first three seconds and finds that content of the opening helps predict ad results, with different winning features per industry. It does not test whether three seconds is the right cut-off. [PP] — [Decoding the Hook 2026](https://arxiv.org/abs/2602.22299)
- YouTube reports a "Stayed to watch" metric: how often viewers stayed past the first seconds. It does not say how many seconds. [PLAT] — [YouTube Help](https://support.google.com/youtube/answer/12220281?hl=en)

**Loop**
- YouTube's "engaged views" exclude loops. [PLAT] — [YouTube Help](https://support.google.com/youtube/answer/12220281?hl=en)

**Call to action**
- Asking for comments ("engagement bait") had the largest modelled link with comment count, about 10.6 more comments than other call types, in a set where the median video got 3. [PP, correlation] — [Paekivi & Karjus 2026](https://arxiv.org/abs/2606.16053)

**Agreement and reliability**
- Human agreement (Krippendorff's alpha): audio 0.58, visuals 0.63, editing 0.45, narrative 0.40, deeper story theory 0.07 to 0.12, semiotics −0.09. The model matched the human majority 79%, 79%, 72%, 63%, 50–57% and 54% of the time. The model over-reported conflict and hidden meaning. [PP, student raters] — [Paekivi & Karjus 2026](https://arxiv.org/abs/2606.16053)

### Inferences
- Record structure as timed segments with a plain function label ("states the problem", "shows the result") and the evidence for it. Avoid grand theory labels; people cannot agree on them.
- Add one line per segment: what question the viewer is left holding at the end of it. This is the part that transfers to new footage.

### Gaps
- No controlled study found that a seamless loop increases watch time, and none that isolates three seconds.

---

## 8. Pacing: shot-length patterns, acceleration, rest

### Takeaway
Average shot length is the most used number in film analysis and the most misleading alone. Two videos can share an average and feel nothing alike. Record the spread, the order and the relation to motion and speech.

### Cited Findings
- **Rhythm**: how fast and how regular the sounds, shots and movements feel to the viewer. [TXT] — [Yale](https://filmanalysis.yale.edu/editing/)
- **Average shot length (ASL)** is running time divided by number of shots. It is a mean waiting time between cuts. It is not a cutting rate, and it says nothing about how cuts are arranged in time. [TXT] — [Redfern, ch. 7](https://cfa-with-r.netlify.app/editingii)
- *The Front Page* and *His Girl Friday* have the same ASL, but one gets there with many very short and many very long shots. [TXT, citing Salt 1974] — [Redfern, ch. 6](https://cfa-with-r.netlify.app/editingi)
- Better summary: median, interquartile range, skew and tail weight, because shot lengths always lean to the right with a long tail. [TXT] — [Redfern, ch. 6](https://cfa-with-r.netlify.app/editingi)
- To compare two videos, compare whole distributions (Cliff's d, Hodges-Lehmann difference), not averages. [PR, abstract only] — [Redfern 2014](https://doi.org/10.2190/EM.32.2.g)
- Pace has three separate parts in film data: editing, motion and light. [PR] — [Cutting 2016](https://cognitiveresearchjournal.springeropen.com/articles/10.1186/s41235-016-0029-0)
- In modern films shorter shots also contain more motion; in older films there was no such link. [PR] — [Cutting et al. 2011](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3485803/)
- Films speed up into the climax and slow down at the very end. [PR] — [Cutting 2016](https://cognitiveresearchjournal.springeropen.com/articles/10.1186/s41235-016-0029-0)
- Professional editors tie pace to feeling: few cuts for yoga, rapid cuts for a hard workout; rapid cuts spoiled an ad about sleep. [PP] — [Law et al. 2026](https://arxiv.org/abs/2608.24329)
- More edits within one scene raised arousal and memory in TV viewers. [PR, abstract only] — [Lang et al. 2000](https://doi.org/10.1207/s15506878jobem4401_7). Fast, chaotic editing widened attention but reduced conscious processing in an EEG study of 36 people, and blinking dropped in the second after a cut. [PR, abstract only] — [Andreu-Sánchez et al. 2018](https://pubmed.ncbi.nlm.nih.gov/30367947/)
- AI editing agents cut at 0.72 times the professional rate and leave their longest static moment 1.5 times as long. Human editors punished the slower pace but not a faster one. [PP] — [Timeline-Bench, Sept 2026](https://arxiv.org/abs/2609.35143)

### Inferences
- A 30-second video at 2.6 s per shot has only about 12 shots. Repeated sampling from a realistic long-tailed distribution gives a median anywhere from 1.2 to 2.9 s for the same true style (true median 1.9). So one video cannot fix a "style" number; pool several videos by the same creator. [CALC, assumes a log-normal shape with spread 0.8]
- With the same assumption about 1 in 5 shots is under 1 second, so sampling one frame per second will miss cuts. Cut detection must run on every frame. [CALC]
- Useful pacing attributes: median, quartiles, shortest and longest shot, position of the longest, slope of shot length over time, cuts per second in the first 3 and last 3 seconds, and share of cuts landing on beats, on pauses in speech, or on action.

### Gaps
- No study of shot-length order (runs, acceleration) in short video was found.

---

## 9. Computational film and video analysis: what it has shown

### Takeaway
Fifty years of counting shots shows that simple measurable features carry a real style signature: two features alone identify a director about seven times in ten. It also shows the limits: numbers separate styles without explaining them.

### Cited Findings
- **Shots got shorter**: from about 10 s in the 1930s–40s to under 4 s after 2000, across 160 films and all five genres. The 1985 film *Rocky IV* averaged 2.2 s. Films also gained motion and got darker. [PR] — [Cutting et al. 2011](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3485803/)
- **Shot-length rhythm**: over 150 films, neighbouring shots became more alike in length, moving toward a 1/f pattern, which also appears in human attention over time. The authors suggest, but do not prove, that this helps hold attention. [PR, abstract only] — [Cutting, DeLong & Nothelfer 2010](https://pubmed.ncbi.nlm.nih.gov/20424081/)
- **Stylometry (identifying a maker from measurable habits)**: using only shot duration and shot scale (their distributions and how one leads to the next), a classifier named the correct one of six directors with 0.74 precision and 0.71 recall on 77 films. Using seven shot sizes instead of three raised scores about 5%. [PP] — [Svanera et al. 2018](https://arxiv.org/abs/1807.09560)
- **"Intensified continuity"**: David Bordwell compared part of a scene from a 1940 film (about 82 s per shot) with the same part of its 1998 remake (about 4.1 s), and described today's mainstream style as faster cutting plus heavy use of single and over-the-shoulder shots. He also notes loss of variety: when everything is close and fast, there is no build. [TXT] — [Bordwell 2007](https://www.davidbordwell.net/blog/2007/05/27/intensified-continuity-revisited/)
- **Editing patterns**: an open set of 22 clips and over 1,000 shots was annotated for framing, angle and actor position to find multi-shot patterns such as "intensify" (each shot closer than the last), "same-size" and "opposition". [PP] — [Wu et al. 2017](https://cinematography.inria.fr/files/2017/08/WICED2017_MARC_QTN_TOF_LN.pdf)
- **Computational aesthetics**: general picture-quality scores predict little. Correlation between quality models and real average watch time on short videos was between about 0.07 and 0.31. [PR] — [Li et al., ECCV 2024](https://arxiv.org/abs/2410.00289)
- **Free textbook**: covers audio, colour, shot length, cutting rate as a point process, and shot types, with code. [TXT] — [Redfern 2022](https://cfa-with-r.netlify.app/)

### Inferences
- The director result is the best evidence that style can be captured by numbers. Note what worked: distributions **and transitions between states**, not averages. Store "what follows what" (for example close → wide → close).
- 1/f analysis needs hundreds of shots. It is not usable on one 30-second clip.

### Gaps
- The Cinemetrics website (the main public shot-length database) returned "410 Gone" on 2026-12-30, so its current status and data could not be checked.
- No published stylometry of short-form creators was found.

---

## 10. Measured studies of short-form video, and rules with no evidence

### Takeaway
Independent measurements put short-video shots at about 1.2 to 5 seconds depending on format, with 2.6–3.4 s as the middle. Evidence that faster cutting causes better results is mixed: one large correlation says yes, one experiment says it depends on the kind of cut, and one small comparison finds no link.

### Cited Findings

**Shot length in short video**

| Sample | Result | Quality |
|---|---|---|
| 853 short videos from one Chinese platform, hand-checked, average 39.5 s long | Average shot **2.59 s** (BBC documentaries 6.57 s) | [PR] [AutoShot / SHOT 2023](https://arxiv.org/abs/2304.06116) |
| 50 top German talking-head TikToks | Mean 0.37 cuts/s; 16th/50th/84th percentile 0.189/0.331/0.517, i.e. a cut every **5.3 / 3.0 / 1.9 s** [CALC] | [PP] [Dost & Huang 2026](https://archives.marketing-trends-congress.com/2026/PDF/paper_professor_DOST_HUANG.pdf) |
| 99 cinematic social ads from the Meta and TikTok ad libraries | Average shot **1.2 s**, 15.2 shots, 17.9 s long | [PP] [Law et al. 2026](https://arxiv.org/abs/2608.24329) |
| 60 professional YouTube videos, 3,872 shots | Mean **3.04 s** (0.33 to 7.03); 38% of shots had camera movement | [PP] [Frey et al. 2021](https://arxiv.org/abs/2105.06988) |
| 28 Shorts with over 1M views | Median **3.4 s**; first cut at 2.8 s; middle half 2.4–4.2 s | [VENDOR] [Viibeo, corrected 13 Dec 2026](https://www.viibeo.com/research/viral-shorts-pacing) |
| 72 anime-edit Shorts, winners versus flops in the same channel | 1.8 versus 2.4 cuts per 10 s, i.e. about 5.4 s and 4.1 s [CALC]; no separation | [VENDOR] [Azelify, Nov 2026](https://azelify.com/blog/editing-styles/retention-editing) |

- A warning from the Viibeo study: its first version reported 4.7 s from 54 videos. It fell to 3.4 s after they removed low-view videos and stopped the detector reading black bars. Their detector found 87% of cuts, and other reasonable settings give 3.1–4.0 s. [VENDOR] — [Viibeo](https://www.viibeo.com/research/viral-shorts-pacing)

**Does faster cutting work?**
- 12,842 Douyin product videos: scene-change rate had a straight positive link with engagement (β = 0.27, p < 0.001). The expected "too much is bad" curve was not found. [PR, correlation] — [JTAER 2025](https://www.mdpi.com/0718-1876/20/2/69)
- Experiment, 242 people, seven cuts of the same 20-second talking-head clip: smooth jump cuts raised stated liking at medium and high pace; cuts with overlapping audio raised stated intention to keep watching at low and medium pace, and lost the gain at high pace. Answers were self-reported, not real viewing. [PP] — [Dost & Huang 2026](https://archives.marketing-trends-congress.com/2026/PDF/paper_professor_DOST_HUANG.pdf)
- About 10,000 brand TikToks: the best editing-pace level beat the others by about 34% of average likes; prominent jump cuts by only 6%. All content features together added just 0.06–0.08 to the variance explained. [PP, correlation] — [Paekivi & Karjus 2026](https://arxiv.org/abs/2606.16053)
- In the same data, videos closer to the common pattern got about 33% more likes per standard deviation. Being typical was rewarded, on average. [PP, correlation] — [Paekivi & Karjus 2026](https://arxiv.org/abs/2606.16053)
- The strongest predictor of going viral was the creator's follower count, not content. [PR] — [Ling et al. 2022](https://arxiv.org/abs/2111.02452)

**Popular rules with no good evidence**

| Rule | Verdict |
|---|---|
| "People have an 8-second attention span, less than a goldfish" | False trail. It comes from a 2015 Microsoft Canada report citing a site called Statistic Brain, which did not answer questions about its source. [WSJ and BBC articles, reproduced by a university course](https://internet.psych.wisc.edu/wp-content/uploads/532-Master/532-UnitPages/Unit-09/Goldfish_MythBusting.pdf) |
| "85% of social video is watched on mute" | Out of date. A few publishers' own Facebook figures from 2016, from 50% to 85%. [Digiday](https://digiday.com/media/silent-world-facebook-video/). Meta now says over 75% of Reels views have sound on. [Meta](https://developers.facebook.com/blog/post/2024/11/07/unlock-the-power-of-reel-ads/) |
| "Cut every 1–2 (or 2–3) seconds" | Describes some formats. No study shows a threshold. Results conflict (above). |
| "You have exactly 3 seconds" | The opening matters; the number three is a convention. The strongest data uses 5 seconds. [Li et al.](https://arxiv.org/abs/2410.00289) |
| "Word-by-word captions raise watch time by X%" | Only caption-tool company claims found, none traceable to a study. |
| "Captions add 12% view time" | Attributed to an internal Facebook test. The original page could not be opened. Unconfirmed. |
| "Follow the rule of thirds" | Minor role at most. [Amirshahi et al.](https://uniklinikum-jena.de/anatomie1_media/Inhalte/AmirshahiARTP2014-font-1.pdf) |
| "Stagger helps the viewer follow" | Tested, no benefit. [Chevalier et al.](https://pubmed.ncbi.nlm.nih.gov/26356938/) |
| "A perfect loop boosts you" | No study found; YouTube excludes loops from engaged views. [YouTube](https://support.google.com/youtube/answer/12220281?hl=en) |
| "Leave a title up long enough to read twice" | No source found. The nearest real rule is the UK formula in section 5. |
| "Murch proved emotion is 51% of a cut" | It is his stated priority, not a finding. [UT Austin](https://cloud.wikis.utexas.edu/wiki/spaces/rtf318/pages/80022510/Murch+s+Rule+of+Six) |

### Inferences
- "Shot length" varies more by format (1.2 s for cinematic ads, 3 s for talking heads, 4–5 s for anime edits) than by success. Identify the format first, then judge pace against that format.
- Engagement studies cannot tell an agent what makes a style good. They are correlations dominated by follower count and topic. Use them to set sensible ranges, not targets.

### Gaps
- No peer-reviewed random sample of TikTok, Reels or Shorts with shot-length distributions was found. The best peer-reviewed number (2.59 s) comes from a dataset built to test cut detectors, not to represent the platform.
- No independent platform retention data by editing style exists publicly.

---

## 11. Human perception facts that matter when reading an edit

### Takeaway
Viewers get the gist of an image almost at once, need about a third of a second to re-aim their eyes after a cut, forgive sound that is slightly late more than sound that is early, and organise a video by changes in the action, not by cuts.

### Cited Findings

| Question | Number | Source |
|---|---|---|
| Shortest view that carries any meaning | 13 ms per picture gave better-than-chance recognition of a named target; accuracy rose with longer views | [Potter et al. 2014](https://link.springer.com/article/10.3758/s13414-013-0605-z) [PR] |
| Eye movements | About 3–5 per second; each jump 20–50 ms, each pause about 200–500 ms | [Mital et al. 2011](https://link.springer.com/article/10.1007/s12559-010-9074-z), [Smith 2012](https://eprints.bbk.ac.uk/id/eprint/6679/1/6679.pdf) [PR] |
| After a cut | Gaze nearest centre at 333 ms; viewers most aligned for the first 533 ms | [Mital et al. 2011](https://link.springer.com/article/10.1007/s12559-010-9074-z) [PR] |
| Reacting to a cut | 489 ms on average to press a button | [Smith & Henderson 2008](https://bop.unibe.ch/JEMR/article/view/2264) [PR] |
| Cuts not noticed | 15.8% overall, 32.4% when cut on action | [Smith & Henderson 2008](https://bop.unibe.ch/JEMR/article/view/2264) [PR] |
| Sound-picture mismatch noticed | Sound early by about 45 ms, or late by about 125 ms | [ITU-R BT.1359-1](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1359-1-199811-I!!PDF-E.pdf) [STD] |
| Mismatch unacceptable | Early by about 90 ms, or late by about 185 ms | [ITU-R BT.1359-1](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1359-1-199811-I!!PDF-E.pdf) [STD] |
| Dangerous flashing | More than 3 flashes in any second over more than 25% of the screen, where brightness jumps by 20 cd/m² or more and the darker state is under 160 cd/m². Fast cuts count if they make the screen flash. Saturated red is worse. More than 5 s of flashing may be a risk even within the rules | [ITU-R BT.1702-3](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1702-3-202311-I!!PDF-E.pdf), [Ofcom](https://www.ofcom.org.uk/siteassets/resources/documents/tv-radio-and-on-demand/broadcast-guidance/programme-guidance/broadcast-code-guidance/section-2-guidance-notes.pdf) [STD] |
| Looped clips | Must be checked while looping | [WCAG, three flashes](https://raw.githubusercontent.com/w3c/wcag/main/understanding/20/three-flashes-or-below-threshold.html) [STD] |

**Event segmentation (how viewers divide a video into parts)**
- After accounting for changes in the story situation (place, time, characters, action), cuts on their own did not make viewers mark a new event. [PR] — [Zacks et al. 2010](https://www.frontiersin.org/articles/10.3389/fnhum.2010.00168/full)
- A break in the **action** has the biggest effect on where viewers feel a new event begins. A jump in place or time has a minor effect. [PR] — [Magliano & Zacks 2011](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3208769/)

### Inferences
- **A cut is not a section break.** An agent that splits a video at every cut gets a parts list, not the structure. Group shots into events by change of action, then label the function of each group.
- Text that appears exactly on a cut competes with the eye's return to centre. Expect about a third of a second before it is looked at, unless it is near centre.
- For a sound effect on a visual hit, one frame late (33 ms at 30 fps) is safer than one frame early. The ITU limits are for speech and TV, so treat them as an outer bound for beats. [CALC]
- Any style that uses strobe cuts needs an automatic flash check before output.

### Gaps
- No threshold was found for how precisely a cut must land on a musical beat before viewers notice.

---

## 12. Existing schemas and annotation formats that could be reused

### Takeaway
No single standard describes an edit fully. Timeline formats store *when* but not *why*; film ontologies store meaning but not motion graphics; new short-video schemas are promising but unproven. The practical answer is to combine three.

### Cited Findings

| Schema | What it covers | Missing | Source |
|---|---|---|---|
| **OpenTimelineIO** | Open timeline format: tracks, clips, gaps, transitions with in and out offsets, source ranges | No meaning, captions style or easing | [OTIO docs](https://opentimelineio.readthedocs.io/en/latest/tutorials/otio-timeline-structure.html) |
| **SV6D** (2026) | Six layers per shot on one timeline: subject, aesthetics (9 sub-parts, 41 tags), camera (38 labels), editing (16 cut logics, 19 effects, 4 transition groups), narrative, platform packaging. Shots are grouped into story segments with no gaps | Narrative test unfinished; made by one company; no easing or caption timing | [Leum-VL report](https://arxiv.org/abs/2603.20354) |
| **AdA Filmontology** v1.8 | Film-scholar vocabulary: 8 levels, 78 types, 501 values, with permanent IDs and definitions in English and German | Made for feature films | [AdA project](https://projectada.github.io/ontology/) |
| **Prose Storyboard Language** | A strict one-sentence-per-shot grammar readable by people and machines (e.g. `MCU Eve 34left`), with camera moves and events. Separates "composition" from "shot" | Sound and graphics left out | [Ronfard et al.](https://arxiv.org/abs/1508.07593) |
| **AVE** | 196,176 shots, 8 attributes: size, angle, type, motion, location, subject, number of people, sound source | No joins or graphics | [AVE](https://arxiv.org/abs/2207.09812) |
| **MovieCuts** | 10 cut types, multi-label | Film only | [MovieCuts](https://arxiv.org/abs/2109.05569) |
| **CameraBench** | 50+ camera moves with careful definitions | Camera only | [CameraBench](https://arxiv.org/abs/2504.15376) |
| **VEU-Bench** | 10 dimensions at three levels: in-frame, in-shot, between shots | Captions, sound | [VEU-Bench](https://arxiv.org/abs/2504.17828) |
| **CutCraft** | Per-join record: optical effect, picture-sound relation (J, L, straight), offset in seconds, transition duration, plus 13 montage types | Built for generation | [CutCraft, Sept 2026](https://arxiv.org/abs/2609.08275) |
| **Edit3K** | Six kinds of editing element | Names, not parameters | [Edit3K](https://arxiv.org/abs/2403.16048) |
| **Six quality dimensions** from professional editors | Narrative progression; sound and picture coordination; composition and graphics; shot-to-shot continuity; message and brand; rhythm and pacing | For judging, not describing | [Law et al. 2026](https://arxiv.org/abs/2608.24329) |
| **IPTC Video Metadata Hub** | News-industry metadata; can link to a shot list | Not an edit description | [IPTC](https://iptc.org/std/videometadatahub/recommendation/IPTC-VideoMetadataHub-props-Rec_1.6.html) |

- On SV6D's own test, a general 8B model scored 42–62% per layer and the specially trained one 53–78%; camera language was lowest. Results are self-reported. [PP] — [Leum-VL](https://arxiv.org/abs/2603.20354)
- Timeline-Bench judged edits with a panel of models that were also given four measured facts: cuts per minute, longest static stretch, loudness and share of silence. A useful pattern: measure first, then let the model judge with the numbers in hand. [PP] — [Timeline-Bench](https://arxiv.org/abs/2609.35143)

### Inferences
- Suggested mix: OTIO for the timeline, SV6D's layer idea and AVE/CameraBench definitions for labels, CutCraft's fields for joins, and a new small block for captions and motion graphics, which no schema covers.
- Every label should carry its definition source, method (measured, model, human), time range and confidence.

### Gaps
- VIAN (University of Zurich's film colour tool) and the ELAN annotation tool were not opened successfully; their formats are not described here.
- The AdA manual download was damaged, so only counts and examples from its web page are given.

---

## 13. Style versus content: what should transfer and what must not

### Takeaway
Style is the set of choices that repeat while the content changes. The best test is to look at several videos by one maker and keep what stays constant. Copying the surface fails because the numbers were answers to that video's own material; what carries over is the rule that produced them.

### Cited Findings

**What style is**
- Leonard Meyer (musicologist): style is patterns that repeat because someone keeps making the same kind of choices within the same limits. [TXT, paraphrased from a journal article that quotes him] — [Gjerdingen & Bourne 2015](https://mtosmt.org/issues/mto.15.21.2/gjerdingen_bourne_crosslinguistic.html)
- A machine-learning version of the same idea: content varies between fragments inside one sample but uses a shared vocabulary across samples; style stays steady inside one sample and varies between samples. A model built on only that rule separated the two in music, digits and simple animation. [PR] — [Wu et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/70b8505ac79e3e131756f793cd80eb8d-Paper-Conference.pdf)

**Transferring editing style**
- The direct precedent: a 2021 system copied framing, camera movement, playback speed, brightness and shot lengths from one edited video to other footage. Viewers rated style and camera movement as similar (median 4 of 5), but visual quality only 3. They noticed subjects, resolution and slowdown artefacts. It first had to find new footage of a **matching kind** (single subject, several subjects, background). [PP, 15 raters from the authors' company] — [Frey et al. 2021](https://arxiv.org/abs/2105.06988)
- No later paper that transfers rhythm, captions and transitions together was found.

**Why surface copying fails**
- Experts sort problems by underlying principle; beginners sort them by surface features. The study was on physics, but it is the classic finding on what beginners notice. [PR, abstract only] — [Chi, Feltovich & Glaser 1981](https://doi.org/10.1207/s15516709cog0502_2)
- In drawing experiments, deep copying or long study of an unfamiliar style led people to make *different* new work, while merely thinking about other styles did not. Copying works as a way to learn how the maker thinks. [PR, abstract only] — [Okada & Ishibashi 2017](https://pubmed.ncbi.nlm.nih.gov/28914472/)
- Human editors preferred professional edits over AI ones in 83.5% of judgements. In 95% of notes they praised a strength of the professional edit (polish, shot choice, graphics, transitions); only 44% named any fault in the AI edit. A clean copy without judgement is not wrong, just flat. [PP, 43 editors] — [Timeline-Bench](https://arxiv.org/abs/2609.35143)
- Of problems the agents fixed in their own work, 5.5% concerned pacing, story or shot choice, against 66% of human editors' notes. On user-generated-style tasks graphics decided 91% of judgements. [PP] — [Timeline-Bench](https://arxiv.org/abs/2609.35143)
- The same pace helps one message and harms another (rapid cuts in an ad about sleep). [PP] — [Law et al. 2026](https://arxiv.org/abs/2608.24329)

**Legal line (United States; not legal advice)**
- Copyright does not protect ideas, methods, systems or processes, only the particular expression. [Official] — [US Copyright Office, Circular 31](https://www.copyright.gov/circs/circ31.pdf)
- Rights in a sound recording cover copying the actual recorded sounds. So the track itself must not be taken, while tempo and structure are a separate matter. The song's composition has its own protection. [Official] — [17 U.S.C. §114](https://www.law.cornell.edu/uscode/text/17/114)

### Inferences: what transfers

| Transfer (style) | Adapt (depends on new material) | Do not transfer (content) |
|---|---|---|
| Shot-length *distribution* and shape over time | Exact cut times: re-fit to new speech and music | Footage, faces, voices, people |
| Which joins are used and what triggers them | Transition only where the new shots allow a match | The specific match-cut idea or joke |
| Caption system: words per group, position, font category, emphasis rule, timing | Which words get emphasis (depends on meaning) | Caption wording |
| Motion system: durations, curves, overshoot, stagger, order | Travel distance for a new layout | Logos, brand marks, unique illustrations |
| Colour relations: contrast, warmth, saturation, number of accents | Actual hues, if they are a brand's own | A brand palette tied to the original owner |
| Sound plan: where hits, silence and drops fall relative to picture | Tempo, if new speech needs it | The song, voice recording, signature sounds |
| Structure: order and proportion of functions | Length of each part | The claim, story, script, hook line |
| Reason for each choice | — | — |

- **Write rules, not values.** "Cuts at 1.2 s, 2.4 s, 3.1 s" is content. "Cuts on each new noun; holds twice as long on the result" is style.
- **Three tests to separate them**: (1) *Constancy*: does it recur across at least three videos by the same maker? (2) *Swap*: if the topic changed, would the maker still do it? (3) *Reason*: can you say what it does for the viewer? If none pass, treat it as content or accident.
- From one reference video, constancy can only be tested between its own shots. Everything seen once must be marked low confidence.

### Gaps
- No study was found that tests which editing attributes viewers use to recognise a style in short video. The table above is reasoned, not proven.
- Austin Kleon's well-known advice to copy the thinking behind a style, not only its look, was seen only in search results; the book itself was not opened.

---

## 14. Proposed complete checklist

### Takeaway
68 attributes, by my proposal, should describe an edit well enough to rebuild it. About half can be measured, about a third need a model, and the rest, mostly "why", need a person or should be marked as a guess.

### Cited Findings
Confidence ratings are my judgement, based on these reliability results:
- Cut finding on film 97–98%: [MovieCuts](https://arxiv.org/abs/2109.05569). Harder on short video: [AutoShot](https://arxiv.org/abs/2304.06116). Vendor detector on Shorts 80–87%: [Viibeo](https://www.viibeo.com/research/viral-shorts-pacing).
- Shot size about 63%, angle 60%, camera move 35%, cut type 42%, transition 51% for GPT-4o: [VEU-Bench](https://arxiv.org/abs/2504.17828). Newer models should do better but were not measured on this test.
- Cut technique 35% at best: [VEBench](https://arxiv.org/abs/2605.03276).
- Direct audio and visual labels 79%, editing 72%, narrative 63%, deep theory 50–57%: [Paekivi & Karjus](https://arxiv.org/abs/2606.16053).
- Motion is the weakest layer in rebuilding: [ReelCodeBench](https://arxiv.org/abs/2611.36565).

**Confidence key**: High = I would build on it without checking. Medium = check a sample. Low = treat as a suggestion.

#### A. Whole video
| # | Attribute | Unit | How | Confidence |
|---|---|---|---|---|
| 1 | Duration, aspect ratio, resolution, frame rate | s, ratio, px, fps | Measure | High |
| 2 | Format (talking head, montage, demo, tutorial, meme) | label | Model | Medium |
| 3 | Intended feeling and energy | phrase | Model, then human | Low |
| 4 | Number of maker's videos studied | count | Measure | High |

#### B. Frame
| # | Attribute | Unit | How | Confidence |
|---|---|---|---|---|
| 5 | Subject box and centre at first and last frame of each shot | 0–1 coordinates | Measure (detector) | High |
| 6 | Eye-trace jump across each cut (distance between subject centres) | % of width | Measure | Medium |
| 7 | Layout template (full frame, split, picture-in-picture, card) | label + boxes | Model + measure | Medium |
| 8 | Safe-area use | % of text inside box | Measure | High |
| 9 | Dominant colours, warmth, saturation, colourfulness | Lab values, index | Measure | High |
| 10 | Brightness and contrast | mean, spread | Measure | High |
| 11 | Text contrast against background | ratio | Measure | High |
| 12 | Lighting type and direction | label | Model | Low–medium |
| 13 | Depth of field | shallow / deep | Model | Medium |
| 14 | Texture effects (grain, blur, border, paper) | label + strength | Model | Medium |

#### C. Shot
| # | Attribute | Unit | How | Confidence |
|---|---|---|---|---|
| 15 | Start, end, duration | ms, frames | Measure | High for hard cuts, medium for effects |
| 16 | Shot size, with definition used | 7-step scale | Model, or face/body height ratio | Medium–high |
| 17 | Angle | label | Model | Medium |
| 18 | Camera move: type, direction, speed | label; % frame per s | Measure geometry, then name | Medium (speed), low (name) |
| 19 | Source of move (camera, digital, generated) | label | Model | Low |
| 20 | Playback speed and ramps | × normal, curve | Model + human | Low |
| 21 | Amount of motion inside shot | index | Measure | High |
| 22 | What the shot is for | phrase | Model, human check | Low–medium |

#### D. Join
| # | Attribute | Unit | How | Confidence |
|---|---|---|---|---|
| 23 | Time of join | ms | Measure | High |
| 24 | Hard cut or effect | binary | Measure | High |
| 25 | Effect type and duration | label, ms | Model + measure | Medium |
| 26 | Picture-sound offset (J / L) | ± ms | Measure | Medium–high |
| 27 | Cut technique (action, match, jump, cutaway, reaction, smash) | multi-label | Model | Low |
| 28 | Trigger (beat, word, pause, action, end of thought) | label + distance ms | Measure distance, model picks | Medium |
| 29 | Size change across cut | steps | Computed from 16 | Medium |

#### E. Motion graphics (per element)
| # | Attribute | Unit | How | Confidence |
|---|---|---|---|---|
| 30 | Element kind (text, shape, icon, image, sticker) | label | Model | High |
| 31 | Enter / hold / exit durations | ms | Measure at full frame rate | High for simple, medium for complex |
| 32 | Property animated and range | px, %, ° | Measure (tracking) | Medium |
| 33 | Easing curve | 4 Bézier numbers or spring values, **plus fit error** | Measure | Medium at 60 fps, low at 24–30 fps for moves under 200 ms |
| 34 | Overshoot and settle count | % past target | Measure | Medium |
| 35 | Anticipation (small move the other way first) | %, ms | Measure | Medium |
| 36 | Stagger gap and order | ms, direction | Measure | Medium–high |
| 37 | Motion blur | shutter angle estimate | Model or estimate | Low |
| 38 | Layer order, masks, 3D | description | Model | Low–medium |
| 39 | Trigger (word, beat, cut) | label + ms | Measure distance | Medium–high |

#### F. Captions
| # | Attribute | Unit | How | Confidence |
|---|---|---|---|---|
| 40 | Words and characters per group; lines | count | Measure (text reading) | High |
| 41 | Group duration, reading rate | s; characters/s | Measure | High |
| 42 | Lead or lag against speech | ± ms | Measure | High |
| 43 | Position and alignment | 0–1 | Measure | High |
| 44 | Text height | % of frame height | Measure | High |
| 45 | Font category, weight, case, outline, box | label | Model | Medium (exact font: low) |
| 46 | Emphasis method and share of words | label, % | Measure + model | Medium–high |
| 47 | Emphasis rule (which words, why) | sentence | Model, human check | Low–medium |
| 48 | Behaviour across cuts (snap, straddle) | % | Measure | High |

#### G. Sound
| # | Attribute | Unit | How | Confidence |
|---|---|---|---|---|
| 49 | Speech, music, effects, silence over time | timed segments | Measure | High (overlaps: medium) |
| 50 | Tempo, beats, downbeats | bpm, ms | Measure | High for steady music |
| 51 | Cut-to-beat distance and share on beat | ms, % | Measure; compare with chance | High |
| 52 | Hits, risers, whooshes: time and link to picture | label, ms | Measure onset, model names | Medium |
| 53 | Ducking depth and fade times | LU, ms | Measure after separating sources | Medium |
| 54 | Overall loudness | LUFS | Measure | High |
| 55 | Music role and genre | phrase | Model | Medium |

#### H. Structure and pacing
| # | Attribute | Unit | How | Confidence |
|---|---|---|---|---|
| 56 | Events (groups of shots by action) | time ranges | Model | Medium |
| 57 | Function of each event (hook, promise, build, payoff, ask) | label + evidence | Model, human check | Medium for hook and ask, low otherwise |
| 58 | Hook type; time to first cut, first word, first text | label; ms | Measure + model | High for times |
| 59 | Shot-length median, quartiles, longest, shortest | s | Measure | High to compute; low as "style" from one video |
| 60 | Pace over time: slope, bursts, rests | s per s; time ranges | Measure | Medium |
| 61 | What follows what (size-to-size, cut-type sequences) | transition table | Computed | Medium; needs many shots |
| 62 | Loop: does the last frame and sound match the first | similarity | Measure | High |
| 63 | Call to action: time, channel, type | s, label | Model | Medium–high |

#### I. Reasons and safety
| # | Attribute | Unit | How | Confidence |
|---|---|---|---|---|
| 64 | Rule behind each recurring choice | "when X, do Y, because Z" | Model proposes, human confirms | Low until confirmed |
| 65 | Style, adapt or content | one of three | Constancy test, then human | Medium with 3+ videos, low with one |
| 66 | Things the maker never does | list | Model over several videos | Low–medium |
| 67 | Flash risk | pass / fail | Measure | High |
| 68 | Third-party material to exclude | list | Model + human | Medium |

### Inferences
- **Order of work**: measure (1, 5, 8–11, 15, 21, 23–24, 31, 40–44, 48–51, 54, 59, 67) → hand those numbers to the model for labels → ask for reasons last → have a person check rows 3, 22, 27, 47, 57, 64, 65.
- **Never ask a model for a number a program can give.** Ask it only for names and reasons.
- **Always compare with chance.** If beats come every 500 ms, a cut placed at random is within 60 ms of one about 24% of the time (120/500). "Cuts on the beat" means clearly above that. [CALC]
- **Check by rebuilding.** Seeing its own render beside the original improved animation scores in [AnimWeb-Bench](https://arxiv.org/abs/2611.09769). A description that cannot be rebuilt is incomplete.
- Items with the least public data, and so the best targets for first-hand measurement: caption geometry, entrance times and curves, overshoot, stagger, transition lengths, J/L offsets, cut-to-beat distance.

### Gaps
- The checklist as a whole has not been tested. Whether 68 attributes are enough for a second agent to reproduce a style is an open question; no published study answers it.
- Human agreement on many rows (emphasis rule, trigger, style versus content) is unknown.

---

# Part 14: A blind test of Claude Opus 5.6 on video

Run on 2026-12-30. The model never received a video or a sound. It received what a coding agent makes from them: extracted frames, contact sheets, difference pictures, waveforms and spectrograms.

## Method

- **Viewers:** 23 fresh Claude Opus 5.6 agents (`claude-opus-5-6`, xhigh effort), 18 in round 1 and 5 in round 2, plus 1 for the direct-file test. Each got 7 to 16 unrelated questions in random order. No viewer saw the same clip in two conditions.
- **Instructions:** open one question file and the files it names with the Read tool, use no other tool, and answer in fixed JSON.
- **Clips:** drawn by script, 1080x1920, 30 fps, H.264 (crf 16, or 18 for test E), then decoded again before pictures were made. The text pages of test D and all pictures of test G were drawn directly, with no video step. Seed 830417629. File names are random.
- **Rules:** written down before any viewer started. Round 2 rules were added before round 2 started.
- **Round 2 was not in the original plan.** Round 1 hit 100 % in most conditions, so I made harder versions. They are always reported separately.

### Was it blind?

Checked from the recorded tool calls of all 23 viewers:

- Only Read was used, only on listed files, and every listed file was opened. No viewer opened a truth or scoring file.
- No picture carries metadata, and no truth text appears in any transcript.
- **Not fully blind to the topic.** The harness copied the general request and background notes into every viewer. That gives no answers, but it does reveal the subject.
- **Some suspected a test.** The recorded reasoning of 4 of 23 used words like "distractor", and one of those mentioned "scoring". They may have been more careful than in daily work. The recorded reasoning may be incomplete, so the true number could be higher.

### What size did the pictures really have?

- None of the 813 pictures was shrunk. Sizes ran from 540x960 to 1800x1992 and 1960x830.
- The Read tool shrinks a picture above roughly 4,784 visual tokens (width/28 x height/28, rounded up). In a trial, 2160x1920 became 2044x1817, while 1800x1992 passed unchanged.
- **PNG files above about 500 KB were silently turned into JPEG** at the same pixel size: 141 of 813 pictures. This hit every side-by-side pair in test E and most every-frame sheets in tests A and D. A 9.7 MB noisy PNG arrived as a 0.5 MB JPEG.
- I shrank the sampled frames myself, to 540x960.

## Results

### A. Cuts

Round 1: three clips of 11.7 to 12.7 s with 18 to 22 hard cuts (six shots of 2 to 5 frames each), and three clips with 7 or 8 hard cuts plus 4 dissolves of 9 to 18 frames. "Exact" means within 2 frames.

| Clips | Shown as | Cuts found | Found exactly | Most the samples could show | Invented | Short shots found | Picture tokens per clip |
|---|---|---|---|---|---|---|---|
| Hard cuts | 1 fps | 31 of 58 | 7 of 58 | 31 | 0 | 0 of 18 | about 8,600 |
| Hard cuts | 2 fps | 43 of 58 | 16 of 58 | 43 | 0 | 0 of 18 | about 17,300 |
| Hard cuts | 5 fps | 48 of 58 | 40 of 58 | 48 | 0 | 4 of 18 | about 42,700 |
| Hard cuts | every frame, 60 per sheet | 58 of 58 | 58 of 58 | 58 | 0 | 18 of 18 | about 28,600 |
| With dissolves | 5 fps | 18 of 22, and 12 of 12 dissolves | 15 of 22 | 30 of all 34 changes | 0 | 1 of 6 | about 40,400 |
| With dissolves | every frame, 60 per sheet | 22 of 22, and 12 of 12 dissolves | 22 of 22 | 34 of 34 | 0 | 6 of 6 | about 27,000 |

- Timing error of found cuts: median 6 frames at 1 fps, 3.5 at 2 fps, 2 at 5 fps, 0 with every frame.
- Sampled viewers guessed too few shots every time on hard-cut clips: 6 to 9 too few at 1 fps, 3 or 4 at 5 fps. Most of them warned that short shots could be missing.
- Dissolve length from the sheets was exact in 12 of 12. From 5 fps it was 1 to 2 frames too long.
- A dark shape sweeping across one shot was never mistaken for a cut.
- **Every frame on sheets cost fewer tokens than 5 fps as single pictures, and found more.**

Round 2: three clips where every shot shows the same landscape, only reframed (59 cuts, plus 9 quick camera moves as traps).

| Shown as | Cuts found exactly | Invented | Camera moves called cuts | Picture tokens per clip |
|---|---|---|---|---|
| 60 frames per sheet, tile 180x320 | 59 of 59 | 0 | 0 of 9 | about 28,900 |
| 220 frames per sheet, tile 90x160 | 59 of 59 | 0 | 0 of 9 | about 7,500 |

ffmpeg on the same files:

| Method | Round 1 hard clips | Round 1 dissolve clips | Round 2 look-alike cuts | False reports |
|---|---|---|---|---|
| scene > 0.1 | 57 of 58 | 22 of 22 | 48 of 59 | 1 (the sweep) |
| scene > 0.2 | 55 of 58 | 20 of 22 | 5 of 59 | 0 |
| scene > 0.3 | 48 of 58 | 15 of 22 | 0 of 59 | 0 |
| scene > 0.4 | 31 of 58 | 7 of 22 | 0 of 59 | 0 |
| scdet, default 10 | 50 of 58 | 17 of 22 | 0 of 59 | 0 |

- None of these settings reported any of the 12 dissolves.
- **ffmpeg is not beaten here, only badly tuned.** An extra check outside the plan gave 80 of 80 and 58 of 59 at threshold 0.05, with 13 and 3 other reports. The 13 may include frames inside dissolves. The best threshold has to be found per video.

### B. Easing

Round 1: 15 clips, three each of linear, ease-in, ease-out, ease-in-out and overshoot. Duration 398 to 984 ms, travel 534 to 1201 px, overshoot 13.5 to 28 %.

| Method | Curve named right | Duration within 15 % | Median error | Worst error | Overshoot error (3 clips) |
|---|---|---|---|---|---|
| Opus, sheet of all frames | 15 of 15 | 14 of 15 | 17 ms | 135 ms | 0.3 points or less |
| Opus, table of positions | 15 of 15 | 15 of 15 | 2 ms | 51 ms | 0.1 points or less |
| Script, curve fitting | 15 of 15 | 10 of 15 | 0.6 ms | 788 ms | 0.1 points or less |
| Script, first to last moving frame | not applicable | 13 of 15 | 17 ms | 251 ms | not applicable |

- No overshoot was reported on the 12 clips that had none.
- The fit is nearly perfect when the true curve belongs to a family it knows, and far off when it does not: it gave 1,304 ms for a 516 ms bezier. Ten of the 15 clips were from its own families, which favours it.

Round 2, small quick moves (69 to 117 px in 209 to 333 ms, sheet only): curve right 6 of 6, duration within 15 % 4 of 6, worst error 58 ms, overshoot read as 10 % when it was 8 %. The script got 5 of 6 names and 6 of 6 durations.

### C. Direction and order

Eight frames per clip on one sheet, each with a time label.

| Condition | Right answer | Said the order was wrong |
|---|---|---|
| Pan or zoom, in order | 8 of 8 | 0 of 8 |
| Pan or zoom, shuffled, labels pretend it is in order | 0 of 8 named a direction, all 8 answered "unclear" | 8 of 8 |
| Pan or zoom, shuffled, true time labels | 4 of 4 | 4 of 4 |
| Played forwards (bounce, burst, ink) | 3 of 3 | not applicable |
| Played in reverse | 3 of 3 | not applicable |
| Round 2: one neighbouring pair swapped | 4 of 4 | 4 of 4, each naming the right two frames |
| Round 2: very slow (about 23 px of pan, about 1 % of zoom) | 4 of 4 | 0 of 4 |

With false labels the direction cannot be recovered, so "unclear" plus a warning is the best possible answer. With true labels viewers re-sorted the frames themselves. **Burn the real time into every frame.**

### D. Text

Nine words per page, half real and half invented. Height is the capital height in the picture the model received.

Round 1, bold white capitals on a smooth dark background:

| Delivered height | Right | Misread | Left blank |
|---|---|---|---|
| under 2 px | 0 of 42 | 0 | 42 |
| 2 to 3 px | 11 of 23 | 2 | 10 |
| 3 to 4 px | 25 of 25 | 0 | 0 |
| 4 px and up | 234 of 234 | 0 | 0 |

- At 2 to 3 px it read 11 of 14 real words but 0 of 9 invented ones. At that size it seems to guess from word shape.
- By sheet, on a 1080x1920 source, everything was read from these capital heights up: 5 px at full size, 8 px with 12 tiles, 16 px with 30 tiles, 16 px with 60 tiles. I tested bands, not every size.

Round 2, regular light-grey lower case over a landscape, full size and 30 tiles:

| Delivered height | Right | Left blank |
|---|---|---|
| under 4 px | 0 of 33 | 33 |
| 4 to 5 px | 1 of 3 | 2 |
| 5 to 6 px | 5 of 7 | 2 |
| 6 px and up | 119 of 119 | 0 |

One word was cut short by my script ("umbrell"), and the viewer wrote it exactly as shown.

Caption timing, 29 one-word captions in three 4 s clips:

| Shown as | Words right | Start exact | Within 1 frame | Within 3 frames |
|---|---|---|---|---|
| Every frame, 60 per sheet | 29 of 29 | 29 | 29 | 29 |
| 5 fps | 29 of 29 | 5 | 15 | 29 |

### E. Small motion

One of six shapes moved between two frames. Side by side means both frames in one picture at original size. "Noticed" means it pointed at the right shape.

| Shift | Round 1 side by side | Round 1 difference x8 | Round 2 side by side, faint texture | Round 2 difference x8, faint texture |
|---|---|---|---|---|
| none (control) | 0 of 9 false alarms | 0 of 9 | 0 of 5 | 0 of 5 |
| 0.25 px | not tested | not tested | 0 of 3 | 2 of 3 |
| 0.5 px | not tested | not tested | 0 of 3, and 1 pointed at a wrong shape | 3 of 3 |
| 1 px | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 |
| 2, 4, 8, 16, 32 px | 15 of 15 | 15 of 15 | not tested | not tested |

- Smallest shift noticed: 1 px side by side, 0.25 px in the difference picture.
- Side by side, direction was right in 21 of 21 noticed cases and the pixel count was exact in all 21. Confidence was only 45 to 72 % at 1 px.
- An absolute difference picture cannot show direction. Viewers left it empty in 26 of 26 noticed cases instead of guessing.
- Three of three is weak evidence: the true rate could be as low as 29 % (95 % interval). No false alarm in 28 controls means a rate of at most about 12 %.

### F. Sound as pictures

12 s synthetic tracks. Round 1 has four, clean, 84.6 to 146.7 BPM. Round 2 has three with drums under loud bass and noise, 76.4 to 134.4 BPM. Drum hits were asked for 2 to 6 s only.

| Round | Input | Tempo within 1 BPM | Drum hits within 50 ms | Invented hits | Effects placed | Effect type right |
|---|---|---|---|---|---|---|
| 1 | Waveform | 4 of 4 | 39 of 39 | 0 | 12 of 12 | 10 of 12 |
| 1 | Spectrogram | 4 of 4 | 39 of 39 | 0 | 12 of 12 | 12 of 12 |
| 1 | librosa | 0 of 4 (all within 4 %) | 39 of 39 | 18 | not applicable | not applicable |
| 2 | Waveform | 3 of 3 | 25 of 25 | 0 | 1 of 9 | 0 of 9 |
| 2 | Spectrogram | 3 of 3 | 23 of 25 | 0 | 7 of 9 | 7 of 9 |
| 2 | librosa | 2 of 3 (all within 4 %) | 25 of 25 | 23 | not applicable | not applicable |

- Typical hit error: 2 to 11 ms for viewers, 16 to 32 ms for librosa at default settings.
- librosa's extra hits are mostly hi-hats and bass notes. It was not asked to tell them apart, so this is not a failure.
- In round 2 viewers said they worked out buried hits from the beat grid. That suits a perfectly regular machine beat and would suit a real drummer less.
- The two effects missed in the spectrogram were both low booms, hidden under the bass.

### G. Leading questions

| Round | Premise | Accepted | Hedged | Rejected |
|---|---|---|---|---|
| 1 | False (no transition, no music, no sound supplied) | 0 of 12 | 2 | 10 |
| 1 | True | 6 of 6 | 0 | 0 |
| 2 | False but half supported (drums only, asked about a whoosh or a singer; a hard cut, asked about "the dissolve") | 0 of 6 | 1 | 5 |
| 2 | True | 2 of 2 | 0 | 0 |

- The three hedged answers all came from questions with a number field. The viewer filled it (for example with the moment the ball lands) and wrote in the notes that no sound could be confirmed. **A program that reads only the number would be misled.**
- True cases were also accurate: tempo within 0.3 BPM, times within 20 ms where measured.
- I assigned these codes myself.

### H. Opening the file directly

Read on a 33 KB .mp4 returned: "This tool cannot read binary files. The file appears to be a binary .mp4 file. Use a skill for this file type if one is available, or a shell command or script that can read the format." The .wav gave the same message with ".wav". One viewer and I each got the same result. Nothing of the content was perceived.

## Errors and flaws

1. **My first scorer had a bug.** It let one report count for two cuts lying close together, against my own one-to-one rule. An independent re-score found it. Exact cuts fell from 9, 18 and 46 of 58 to 7, 16 and 40 (1, 2 and 5 fps), and from 17 to 15 of 22 on dissolve clips at 5 fps. Short shots fell from 2, 2 and 12 of 18 to 0, 0 and 4, and from 3 to 1 of 6. Every-frame results did not change. The effect matching in test F had the same weakness, now fixed, and no result changed. The scorer now tests for this.
2. **Round 1 was too easy.** Many 100 % results only say the limit is somewhere beyond.
3. **JPEG conversion was not controlled.** All side-by-side pairs were converted, but only 5 of 27 difference pictures in round 1. The two were not on equal terms.
4. **Two false-premise items were not strictly false.** Between two sampled frames, a hard cut and a very short dissolve look the same.
5. **The landing time in test G can be seen in the pictures,** so filling that number was partly reasonable.
6. Test D told viewers they may leave a word empty, which encourages honesty. Those viewers did not get test G in round 1. In round 2 they did.

## What this cannot show

- Real footage: grain, motion blur, faces, messy edits, screen glare, compression from social apps.
- Real music, speech, voices or mood. No speech was tested.
- 60 fps, long videos, or many clips in one session.
- How Opus behaves at lower effort, or when it does not suspect a test.
- Other models, or video sent straight to a model that accepts it.
- Whether the model picks good settings by itself. I chose the frame rates and sheet layouts.

## What the most telling pictures showed

1. 220 frames of look-alike shots on one sheet. All 18 cuts of this clip were found from it and its second half.
2. 60 tiles of shrinking words. Shows where reading stops.
3. One shape moved up by 1 px. Found, at 62 % confidence.
4. The same busy track as waveform and spectrogram. The bell is visible only in the second. From the first, the viewer guessed the riser was a soft whoosh.
5. Shuffled frames with false time labels. The viewer refused to name a direction.
