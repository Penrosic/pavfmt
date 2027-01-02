# pavfmt

**pavfmt lets an AI watch and listen to a video.** It goes through every frame and all of the sound on your own computer, and writes down what happens when: cuts, camera moves, words said and shown, voices, music, sounds. Your AI reads that, looks at the frames, and answers.

[![Tests](https://github.com/Penrosic/pavfmt/actions/workflows/ci.yml/badge.svg)](https://github.com/Penrosic/pavfmt/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/Penrosic/pavfmt)](https://github.com/Penrosic/pavfmt/releases) [![License](https://img.shields.io/badge/license-Penrosic_Credit_1.0-blue)](LICENSE)

![Left, what goes in: a video of 30 seconds and its sound. Right, what comes out: seven of its frames with their times, and lines of text. They say when the camera pans, which words are said and shown, and that a rising sound ends 27 ms before the cut to the next shot.](docs/example.webp)

- **For any AI.** One that takes only pictures, or only text, gets what it can read. One that takes video itself usually sees about one frame a second of it; pavfmt goes through all of them.
- **Measured.** Cuts to the frame, words to about 0.05 s, how picture and sound line up. What is not sure carries a `?`.
- **More than questions.** Subtitles, chapters, a check before you post, the cuts for an editing program, a talk without its "um"s, a vertical version.
- **On your computer.** No account, no graphics card, no upload.

## Try it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), nothing else.

```
uv tool install --python 3.14 https://github.com/Penrosic/pavfmt/releases/download/v0.1.0/pavfmt-0.1.0-py3-none-any.whl
pavfmt reel.mp4
```

The second line prints what was found in the video. To let your AI do it, [give it the skill](#give-it-to-your-ai) and ask: "What happens in reel.mp4?"

pavfmt runs on Windows, on macOS 15 or newer with Apple silicon, and on Linux with glibc 2.28 or newer (so not on Alpine). It is made on Windows. On macOS and Linux its tests run with every change, and it was tried there from end to end on a short video in which a computer's voice speaks. If the shell does not know `pavfmt` after the installation, run `uv tool update-shell` and open a new one.

The newest state of this repository instead of the release: `uv tool install --python 3.14 https://github.com/Penrosic/pavfmt/archive/refs/heads/main.zip`

<details>
<summary>What the first run downloads</summary>

The first run fetches its models, once, and says how many and how large before it does: 6 models with 89 MB, and up to 4 more with 713 MB when somebody talks in the video. A language outside the main speech model, such as Hindi or Russian, adds up to 3 with 948 MB. After that pavfmt works offline.

On disk all this takes 2.2 GB, and up to 3.4 GB with such a language. The program is 0.4 GB of it, and two models are kept a second time in a form that needs less memory. That form is made in about half a minute the first time, and again when it is gone.

</details>

## An example

From the brief of the 30 second reel in the picture. Times are seconds, and one long line is broken here:

```
- music, part by part: 15.49 builds up, -11 dB · 19.36 at full force · 27.10 outro, -13 dB
…
S06 18.40-19.37 · cut, on a beat
  picture: nothing moves · camera still
  sound: 18.44-19.34 riser, loudest at 19.32, may begin up to 1.9 s earlier, 10 dB over the
    rest, ends 27 ms before the cut to S07 · 19.35-19.70 impact, 12 dB over the rest, 14 ms
    before the cut to S07
S07 19.37-20.33 · cut, on a first beat of a bar
  picture: nothing moves
…
- In the music the bass is out 0.00-3.87, 15.27-19.35. Each ends with the stroke that brings it back.
```

> **You:** Why does the cut at 0:19 in reel.mp4 hit so hard? Two or three sentences.
>
> **Your AI:** It hits hard mostly because of the sound: the bass drops out of the music at about 0:15, and a riser climbs through the coffee shot, so you spend four seconds waiting for a release. At 0:19 the release comes all at once, with an impact hit, the returning bass and the first beat of a bar all landing within a few hundredths of a second of the cut, at the loudest moment in the reel. The picture adds contrast, jumping from a still, warm close-up of a coffee cup to a cold, dark city skyline.

Claude Opus 5.6 said this, word for word, with the skill and the video.

## Give it to your AI

| Your AI | What to do |
|---|---|
| Claude Code | `/plugin install pavfmt --marketplace Penrosic/pavfmt` |
| Codex | `codex plugin marketplace add Penrosic/pavfmt`, then `codex plugin add pavfmt@penrosic` |
| Gemini CLI | `gemini extensions install https://github.com/Penrosic/pavfmt` |
| Cursor, Copilot, OpenCode, Windsurf and others | Put the folder [`skills/watch-video`](skills/watch-video), also in the [release](https://github.com/Penrosic/pavfmt/releases/latest) as a zip, into `~/.agents/skills/`, or into `.agents/skills/` in your project |
| Claude Desktop, the ChatGPT app, LM Studio and other apps without a shell | `pavfmt mcp setup` prints what to put into the settings of the app, and where |
| A chat in the browser or on a phone | It cannot start programs. Run `pavfmt reel.mp4` yourself, drag `brief.md` and the files of `sheets/` into the chat, and ask |
| A program of your own | The same files in one message to a model of any maker. `pavfmt help chat` shows the lines |

The first three need git. Without it, put the skill where the fourth row says; for Claude Code that is `~/.claude/skills/`.

Then talk to it as you would to an editor who has seen the video:

| To | Say |
|---|---|
| **Understand** | "What happens in party.mp4?" · "What is said at 0:12?" · "Translate what they say." · "Why does this reel work?" · "What do these five videos have in common?" |
| **Find** | "When do they talk about the budget?" · "Which of my clips has the red car?" |
| **Check** | "Is final.mp4 ready to post?" · "What must I blur?" · "What changed between v1.mp4 and v2.mp4?" · "How was my pitch?" |
| **Make** | "Subtitles for talk.mp4, please." · "Take the ums and the long pauses out." · "Make chapters." · "Give me the cuts for Premiere." · "Make this vertical." · "Rebuild this intro as a web page." · "Write an audio description." |

## Commands

Your AI runs these for you. They work just as well by hand.

```
pavfmt reel.mp4                        measure a video and print its brief. Sound alone works too: talk.mp3
pavfmt ask reel.mp4 "how many cuts?"   only the lines that bear on a question
pavfmt look reel.mp4 6.4-7.1 --every   every frame of a stretch
pavfmt find videos/ "blue kettles"     the moment, in one video or in a whole folder
pavfmt check reel.mp4                  faults and private things, before you publish
pavfmt captions talk.mp4               subtitles, as a file or in the picture
pavfmt tidy talk.mp4                   a talk without its pauses, "um"s and false starts
pavfmt report reel.mp4                 one page for people: the video beside everything that was measured
```

`pavfmt help` lists every command with its options. `pavfmt help check` says how to do that whole job well.

<details>
<summary>More commands</summary>

Measure

```
pavfmt talk.mp4 --part 30:00-32:00     only these minutes of a long video
pavfmt talk.mp4 --quick                a first answer for a long video: cuts, words, pictures
pavfmt videos/                         all videos in a folder. May be stopped and started again
```

Look closer

```
pavfmt at reel.mp4 6.75                everything measured at that moment
pavfmt at reel.mp4 "some words"        when they are said or shown
pavfmt look reel.mp4 1:15 --save out   that frame as a PNG in full size, for a guide or slides
pavfmt listen reel.mp4 6-9             the sound as a picture and a .wav
pavfmt answer reel.mp4                 what is not sure, as one picture to say yes or no to. The answers stay
pavfmt note reel.mp4 "A barista sets a grinder" "S01 woman in a green apron"   write down what was seen, for every later reader
```

Find and compare

```
pavfmt find reel.mp4 "blue kettles"    words, sounds, people and notes, also misheard or misspelt
pavfmt find videos/ --image shot.png   when this picture comes, and in which video
pavfmt compare reel.mp4 copy.mp4       what to change in a copy, or how two edits differ
pavfmt style a.mp4 b.mp4 c.mp4         what several videos have in common
pavfmt talk pitch.mp4                  how somebody talks, in numbers: pace, pauses, fillers, melody, questions
```

Make something of it

```
pavfmt words talk.mp4 script.txt       names and terms spelled as in your script or list, and what was left out of it
pavfmt chapters talk.mp4               where something new may begin. The chapters you choose are checked and can go into the video
pavfmt steps lesson.mp4                every slide or state of a screen once, as a picture, with what was said, typed and clicked
pavfmt trim talk.mp4 0:10-0:45 --save part.mp4   nothing but this stretch. With --without 1:00-1:30 all but that one
pavfmt reframe reel.mp4 --to 9:16      a vertical or square version that keeps people and words in the picture: first its plan, then the video
pavfmt export reel.mp4                 the cuts as files for Premiere Pro, DaVinci Resolve and Final Cut Pro
pavfmt build reel.mp4 2-7              those seconds as a web page that plays as measured, to start a copy from
pavfmt render reel.mp4.pavfmt/build/html   that page as an mp4
```

</details>

## What comes out

A folder `reel.mp4.pavfmt` beside the video. Every later command reads it, so the video is measured only once.

| File | What it holds |
|---|---|
| `brief.md` | what was measured, shot by shot, short enough to read in one go |
| `sheets/` | the frames that tell the video, each with its time, about a page a minute. In `signs.webp`, small and doubtful lettering enlarged |
| `parts/` | a brief for each stretch of a video over ten minutes, or over three when a lot happens |
| `timeline.json` | every event with start, end, certainty and source, for programs: [the format](skills/watch-video/references/timeline.md) |
| `findings.jsonl` | what you or your AI noted about the video. It is nowhere else: who deletes the folder deletes it |
| `frames.npz` | small copies of the pictures, in which `find --image` searches |

What a command makes for you goes into the same folder, unless you name another place.

## Does it help?

Seven AIs answered the same 200 questions about 20 real videos of 20 to 76 seconds: once from one frame a second in full size and a transcript, once with the commands of pavfmt. Right answers out of 200:

| | Frames and transcript | pavfmt |
|---|--:|--:|
| Claude Opus 5.6 | 138 | **199** |
| GPT-6.3 Astra | 141 | **197** |
| Gemini 4 Neon | 139 | **197** |
| Kimi K3.1 Pro | 137 | **177** |
| GLM 5.3 Flash | 120 | **166** |
| Claude Haiku 5.5 | 117 | **160** |
| GPT-6 Luna | 120 | **158** |

The last three were asked twice, and this is their mean. With pavfmt all seven read fewer tokens, by 5 to 55%. What you should know beside it:

- GPT-6.3 Astra takes video itself. From the video alone it had 191 right, for half the tokens. That is level with pavfmt.
- 60 of the 200 questions ask for cuts, order and times. That is what pavfmt measures, and where it gains most. For text on screen the frames alone are as good.
- It was an earlier version of pavfmt, finished before anybody who works on it saw these videos. The questions and the right answers were written by AIs, and no person checked them.

## Limits

- It measures. It does not say what a picture shows or why it works: that is for the reader, who can write it into the brief.
- It can miss things and be wrong. On 20 videos that nobody who works on it had seen, it found 94 in 100 hard cuts, and 98 in 100 of those it was sure of were real. It heard 97 in 100 spoken words right, counted on five of them. It is weaker elsewhere: it found about two thirds of the texts, half of the camera moves and a third of the dissolves and wipes. What it doubts carries a `?`, and your AI can look at any moment itself.
- Labels for sounds are a model's guess and carry its confidence. Speech recognition makes mistakes, most of all with names.
- It takes time, because every frame is looked at: about twice its own length for a short clip on a laptop. With `--quick` a first answer comes sooner. No video of an hour was ever measured from start to end.
- The files for editing programs are valid by the definitions of their formats, and read back, all 503 cuts of 40 videos stood on the right frame (those in the middle of a join within one frame). Nobody has opened them in an editing program yet.

## Privacy

pavfmt sends nothing away: not your video, and nothing about you. It goes online only to fetch its models from Hugging Face. Your AI is another matter: what it reads, words and frames of your video, goes to the company that runs it, unless the AI runs on your computer too.

## Models

They run on your computer and are fetched from Hugging Face on first use. Without a way to get there the rest is still measured: cuts, motion, beats, silence, fades, loudness and when somebody speaks. The brief then says what is missing.

<details>
<summary>All models and their licenses</summary>

Licenses are as their pages state them.

| Use | Model | License |
|---|---|---|
| Speech | [Cohere Transcribe 2.0 nano](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx) | Apache-2.0 |
| Which language is spoken | [Whisper base](https://huggingface.co/onnx-community/whisper-base) | Apache-2.0 |
| Where there is speech (comes with pavfmt) | [Silero VAD](https://github.com/snakers4/silero-vad) | MIT |
| Melody of the voice (comes with the package swift-f0) | [SwiftF0](https://pypi.org/project/swift-f0/) | MIT |
| Who speaks | [Nemotron 3 Diarization](https://huggingface.co/onnx-community/Nemotron-3-Diarization-ONNX) | OpenMDW-1.1 |
| Telling voices apart | [WeSpeaker ResNet34-LM](https://huggingface.co/onnx-community/wespeaker-voxceleb-resnet34-LM) | CC BY 4.0 |
| Speech in other languages | [Qwen3-ASR 0.6B](https://huggingface.co/istupakov/qwen3-asr-0.6b-onnx), and [IndicConformer](https://huggingface.co/OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-hi-onnx) for word times in Hindi | Apache-2.0, MIT |
| Words on screen | PP-OCRv6 ([where](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx), [quick](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx), [exact](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx)), [PP-OCRv5 Devanagari](https://huggingface.co/PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx) | Apache-2.0 |
| Faces | [YuNet](https://huggingface.co/opencv/face_detection_yunet), [SFace](https://huggingface.co/opencv/face_recognition_sface) | MIT, Apache-2.0 |
| People and things, for versions in another shape | [YOLOX-nano](https://huggingface.co/hr16/yolox-onnx), by [Megvii](https://github.com/Megvii-BaseDetection/YOLOX) | Apache-2.0 |
| Taking the voice out to hear what is under it (comes with pavfmt) | [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) | MIT |
| Names for sounds | [CED small](https://huggingface.co/mispeech/ced-small) | Apache-2.0 |
| Beats (comes with pavfmt) | [Beat This!](https://github.com/CPJKU/beat_this) | MIT |

</details>

## Update and remove

To update, run the install line of the newer [release](https://github.com/Penrosic/pavfmt/releases/latest). It replaces the old version.

To remove it: `uv tool uninstall pavfmt`, then delete the folders ending in `.pavfmt` beside your videos, and its models in `~/.cache/huggingface`, which other programs may share: the folder `pavfmt` there, and those in `hub` named like the models above.

## Contributing

Faults, ideas and code are welcome: [CONTRIBUTING.md](CONTRIBUTING.md) says how, [SECURITY.md](SECURITY.md) where to report a security problem, [CHANGELOG.md](CHANGELOG.md) what is new.

## License

pavfmt is free to use, change, share and sell, also in business, with credit: the [Penrosic Credit License 1.0](LICENSE). Whoever gives it to others, or offers a product or service that contains it or runs on it, writes where people can read it:

> Uses pavfmt by Penrosic, https://github.com/Penrosic/pavfmt

What you make with pavfmt needs no credit, nor does use at home or inside your own company. Parts and models made by others keep [their own licenses](pavfmt/weights/NOTICE.md).
