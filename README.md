# pavfmt

pavfmt turns a video and its sound into a pack that an AI can read and look at: a short timed brief, sheets of frames, and pictures of the sound.

Some AIs take a video themselves by now, but they usually see about one frame a second of it, or only parts. pavfmt goes through every frame and all of the sound, on your own computer, and gives your AI numbers: cuts to the frame, words to about 0.05 s, and how picture and sound line up. Measure the video again and the numbers are the same. They serve just as well an AI that cannot take in video or hear.

A few lines of a brief. `?` marks a guess:

```
S01 0.00-3.90
  picture: medium shot · person 1 on the left · 0.00-1.87 zoom in x1.15, slowing down, made in the edit
  text: 0.30 “Your videos are”? · 1.13-2.07 “too quiet”?
  said: V1 (low voice) “0.29 Your 0.48 videos 0.95 are 1.11 too 1.33 quiet.” to 1.73, pause 2.83 s
  sound: 3.81-4.08 whoosh, 22 dB over the rest, loudest 58 ms before the middle of the whip left to S02
S02 3.90-11.60 · joined by whip left? 3.90-4.17
```

## Install

You need [uv](https://docs.astral.sh/uv/). pavfmt runs on Windows, on Linux (glibc 2.28 or newer, so not on Alpine) and on macOS 15 or newer, without a graphics card. It is made and tested on Windows.

```
uv tool install git+https://github.com/Penrosic/pavfmt
```

Then give your agent the skill:

| Agent | Run |
|---|---|
| Claude Code | `/plugin install pavfmt --marketplace Penrosic/pavfmt` |
| Codex | `codex plugin marketplace add Penrosic/pavfmt`, then `codex plugin add pavfmt@penrosic` |
| Gemini CLI | `gemini extensions install https://github.com/Penrosic/pavfmt` |
| Cursor, Copilot, OpenCode, Windsurf and others | Copy the folder `skills/watch-video` to `~/.agents/skills/`, or to `.agents/skills/` in your project |

An app without a shell, such as Claude Desktop, the ChatGPT app or LM Studio, takes pavfmt as an MCP server. This prints what to put into its settings, with the right path, and where:

```
pavfmt mcp setup
```

A chat in the browser or on a phone cannot start programs. Make the pack yourself, drag its `brief.md` and the files of its `sheets/` into the chat, and ask. They hold words and frames of your video, which then go to the company behind that chat.

A program of your own does the same: `brief.md` as text and the files of `sheets/` as pictures, in one message to a model of any maker. `pavfmt help chat` shows the lines.

Now talk to it as you would to an editor who has seen the video:

- "What happens in party.mp4?", "What is said at 0:12?", "Translate what they say."
- "Is final.mp4 ready to post?", "What changed between v1.mp4 and v2.mp4?"
- "Subtitles for talk.mp4, please", "Give me the cuts for Premiere", "Take the ums and the long pauses out", "How was my pitch?"
- "When do they talk about the budget?", "Make chapters for lecture.mp4."
- "Why does this reel work?", "What do these five videos have in common?", "Rebuild this intro as a web page."
- "Write an audio description", "Log this footage", "Is this clip fit for children?"

The first run downloads its models, once, and says how many and how large before it does: 6 models with 89 MB, and up to 4 more with 713 MB when somebody talks in the video. A language outside the main speech model, such as Hindi or Russian, adds up to 3 with 948 MB. After that it works offline. On disk all this takes 2.2 GB, and up to 3.4 GB with such a language: the program is 0.4 GB, and two models are kept a second time in a form that needs less memory, made in about half a minute the first time and again when it is gone. Your video is not uploaded by pavfmt; your agent sends what it reads to its own model.

## Use it yourself

```
pavfmt reel.mp4                      make the pack and print the brief. Sound alone works too: talk.mp3
pavfmt talk.mp4 --part 30:00-32:00   only these minutes of a long video
pavfmt talk.mp4 --quick              a first answer for a long video: cuts, words, pictures
pavfmt at reel.mp4 6.75              everything measured at that moment
pavfmt at reel.mp4 "some words"      when they are said or shown
pavfmt look reel.mp4 6.4-7.1 --every every frame of a stretch
pavfmt look reel.mp4 1:15 --save out that frame as a PNG in full size, for a guide or slides
pavfmt listen reel.mp4 6-9           the sound as a picture and a .wav
pavfmt note reel.mp4 "A barista sets a grinder" "S01 woman in a green apron"   write down what was seen, for every later reader
pavfmt answer reel.mp4               what is not sure, as one picture to say yes or no to; the answers stay
pavfmt find reel.mp4 "blue kettles"  the same words, sounds, people and notes, also misheard or misspelt
pavfmt videos/                       the packs of all videos in a folder; may be stopped and started again
pavfmt find videos/ "blue kettles"   the moment in all of them, best first
pavfmt find videos/ --image shot.png when this picture comes, and in which of them
pavfmt words talk.mp4 script.txt     names and terms spelled as in your script or list, and what was left out of it
pavfmt compare reel.mp4 copy.mp4     what to change in a copy, or how two edits differ
pavfmt steps lesson.mp4              every slide or state of a screen once, as a picture, with what was said, typed and clicked
pavfmt check reel.mp4                before you publish: private things and how to blur them, hangs, stray frames, holes in the sound
pavfmt export reel.mp4               the cuts as files for Premiere Pro, DaVinci Resolve and Final Cut Pro
pavfmt report reel.mp4               one page for people: the video beside everything that was measured
pavfmt reframe reel.mp4 --to 9:16    a vertical or square version that keeps people and words in the picture: the plan, and with --out the video
pavfmt trim talk.mp4 0:10-0:45       nothing but this stretch, with --save part.mp4; with --without 1:00-1:30 all but that one
pavfmt tidy talk.mp4                 a talk without its pauses, "um"s and false starts: first the list, then the video. Also a short version of it
pavfmt captions talk.mp4             what is said as captions: srt, vtt, or in the picture in four looks. Also the transcript to read
pavfmt talk pitch.mp4                how somebody talks, in numbers: pace, pauses, fillers, melody, questions
pavfmt chapters talk.mp4             where something new may begin; the chapters you choose are checked and can go into the video
pavfmt build reel.mp4 2-7            those seconds as a web page that plays as measured, to start a copy from
pavfmt render reel.mp4.pavfmt/build/html   that page as an mp4
pavfmt style a.mp4 b.mp4 c.mp4       what several videos have in common
pavfmt help check                    how to do a whole job well; `pavfmt help` lists the jobs
pavfmt mcp setup                     all of this as tools for an AI app without a shell
```

## What comes out

A folder `reel.mp4.pavfmt` beside the video:

| | |
|---|---|
| `brief.md` | everything that was measured, shot by shot, short enough to read in one go |
| `sheets/` | the frames that tell the video, about a page a minute, with their times and the words said meanwhile |
| `look/` | what `look` and `listen` drew when they were asked: frames in full size, the sound as a picture |
| `parts/` | a brief for each stretch of a video over ten minutes, or over three when a lot happens |
| `timeline.json` | every event with start, end, error and source, for programs |
| `findings.jsonl` | what you or your AI noted about the video. It is nowhere else: who deletes the folder deletes it |
| `frames.npz` | small copies of the pictures, in which `find --image` searches |

`look`, `listen`, `steps`, `export`, `build`, `reframe` and `report` put their files into the same folder, unless you name another place.

To remove pavfmt: `uv tool uninstall pavfmt`, then delete the folders ending in `.pavfmt` beside your videos, and its models in `~/.cache/huggingface`, which other programs may share: the folder `pavfmt` there, and those named like the models below in `hub`.

## Limits

- The files for editing programs follow the published formats, but nobody has opened them in the programs yet.
- It measures. It does not say what a picture shows or why it works: that is for the reader, who can write it into the brief.
- It can miss things and be wrong. On 40 videos it had never seen it found about 9 in 10 hard cuts, and about 1 in 8 of those it was sure of was none. Dissolves and wipes, camera moves, small print and the names of sounds are less certain than that. What it doubts carries a `?`, and your AI can look at any moment itself.
- Labels for sounds are a model's guess and carry its confidence. Speech recognition makes mistakes, most of all with names.
- A long video takes a while, one to two times its own length on a laptop: every frame is looked at.

## Models

They run on your computer and are fetched from Hugging Face on first use. Licences are as their pages state them.
Without a way to Hugging Face the rest is still measured: cuts, motion, beats, silence, fades, loudness and when somebody speaks. The brief then says what is missing.

| Use | Model | Licence |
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
