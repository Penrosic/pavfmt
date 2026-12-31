# pavfmt

pavfmt turns a video and its sound into a pack that an AI can read and look at: a short timed brief, sheets of frames, and pictures of the sound. The AI then knows every shot, move, word, beat, effect and silence, and how they line up, also when it cannot take in video or hear.

## Install

You need [uv](https://docs.astral.sh/uv/). pavfmt runs on Windows, macOS and Linux without a graphics card.

```
uv tool install git+https://github.com/Penrosic/pavfmt
```

Then give your agent the skill:

| Agent | Run |
|---|---|
| Claude Code | `/plugin install pavfmt --marketplace Penrosic/pavfmt` |
| Codex | `codex plugin marketplace add Penrosic/pavfmt`, then `codex plugin add pavfmt@penrosic` |
| Gemini CLI | `gemini extensions install https://github.com/Penrosic/pavfmt` |
| Others | Copy `skills/watch-video` to the folder your agent reads skills from |

Now give it a video: "Break down reel.mp4", "What is said at 0:12?", "Rebuild this intro".

The first run downloads its models and says so: about 100 MB, and 720 MB more the first time a video has voices in it. A language outside the main speech model, such as Hindi or Russian, adds up to 940 MB. After that it works offline. Your video is not uploaded by pavfmt; your agent sends what it reads to its own model.

## Use it yourself

```
pavfmt reel.mp4                      make the pack and print the brief
pavfmt at reel.mp4 6.75              everything measured at that moment
pavfmt at reel.mp4 "some words"      when they are said or shown
pavfmt look reel.mp4 6.4-7.1 --every every frame of a stretch
pavfmt listen reel.mp4 6-9           the sound as a picture and a .wav
pavfmt listen reel.mp4 6-9 --track 2 the second soundtrack
pavfmt note reel.mp4 notes.txt       add what a reader saw to the brief
```

Track numbers start at 1. The shot lines use the first soundtrack. The brief lists other tracks separately and identifies exact duplicates. If sound continues past the last frame, use `at` or `listen` for that stretch. The waveform in the WAV keeps the original channel polarity even when analysis corrected cancellation.

## What comes out

A folder `reel.mp4.pavfmt` beside the video:

| | |
|---|---|
| `brief.md` | everything that was measured, shot by shot, short enough to read in one go |
| `sheets/` | frames that show every visible change, with their times and the sound under them |
| `film/` | every distinct frame, small (videos up to a minute) |
| `sound/` | sound pictures for distinct tracks on short clips and for sound after the last frame |
| `stills/` | one full-size frame per shot |
| `parts/` | a brief for each stretch of a video over ten minutes |
| `timeline.json` | every event with start, end, error and source, for programs |

A few lines of a brief:

```
S04 7.50-10.00 (2.50 s) · joined by push left 7.50-7.96
  picture: camera still · 8.10-8.40 card moves 120,300,400,220 → 760,300,400,220, slowing down
  text: 8.42-9.90 “ONE step finer”
  said: 8.45-9.80 “Grind one step finer”, stress on “one”
  sound: 7.54-7.85 whoosh, +14 dB over the rest, loudest exactly in the middle of the push left to S04
```

## Limits

- It measures. It does not say what a picture shows or why it works: that is for the reader, who can write it into the brief.
- Labels for sounds are a model's guess and carry its confidence. Speech recognition makes mistakes, most of all with names.
- A long video takes a while: every frame is looked at.

## Models

All models run locally. The package includes the beat and voice activity models. The others download from Hugging Face on first use. Check the warnings for missing models. Voice activity marks where a voice was detected when transcription is unavailable.

| Use | Model | Licence |
|---|---|---|
| Speech | [Cohere Transcribe 2.0 nano](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx) | Apache-2.0 |
| Which language is spoken | [Whisper base](https://huggingface.co/onnx-community/whisper-base) | Apache-2.0 |
| Where there is speech | [Silero VAD](https://pypi.org/project/silero-vad/6.3/) | MIT |
| Who speaks | [Nemotron 3 Diarization](https://huggingface.co/onnx-community/Nemotron-3-Diarization-ONNX) | OpenMDW-1.1 |
| Telling voices apart | [WeSpeaker ResNet34-LM](https://huggingface.co/onnx-community/wespeaker-voxceleb-resnet34-LM) | CC BY 4.0 |
| Speech in other languages | [Qwen3-ASR 0.6B](https://huggingface.co/istupakov/qwen3-asr-0.6b-onnx), and [IndicConformer](https://huggingface.co/OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-hi-onnx) for word times in Hindi | Apache-2.0, MIT |
| Words on screen | [PP-OCRv6](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx), [PP-OCRv5 Devanagari](https://huggingface.co/PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx) | Apache-2.0 |
| Faces | [YuNet](https://huggingface.co/opencv/face_detection_yunet), [SFace](https://huggingface.co/opencv/face_recognition_sface) | MIT, Apache-2.0 |
| Taking the voice out to hear what is under it | [DPDFNet](https://huggingface.co/Ceva-IP/DPDFNet) | Apache-2.0 |
| Names for sounds | [CED small](https://huggingface.co/mispeech/ced-small) | Apache-2.0 |
| Beats (comes with pavfmt) | [Beat This!](https://github.com/CPJKU/beat_this) | MIT |

## Running the evaluations on Linux

On Debian or Ubuntu install `libflite1` and `fonts-liberation`. Run `uv run evals/make_clips.py --out DIR` with a directory outside the checkout. The Linux generator takes word boundaries from the phonemes that produced the audio. Windows uses the system voices and fonts. Rebuild the truth files alongside the clips when changing voices.
