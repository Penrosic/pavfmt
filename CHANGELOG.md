# Changelog

Every version of pavfmt and what changed for those who use it. The form follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), the numbers follow [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2027-01-02

The first release. pavfmt measures the picture and the sound of a video on your own computer and writes them down, so that any AI can work with the whole video: one that takes video, only pictures, or only text.

### What it measures

- Picture: cuts to the frame, dissolves, wipes and whips, flashes, frozen pictures, camera moves, things that move over the picture and how they speed up and slow down, faces and who is who, the pointer and its clicks in a screen recording.
- Words on screen: what they say, where they stand, when they come and go.
- Speech: every word with its time, who says it, pauses, loudness and melody of the voice, in 29 languages.
- Sound: music with tempo, beats, key and parts, sound effects, silence, fades, loudness, and how the sound lines up with the picture.
- Doubt is part of the answer: `?` marks a guess, and what could not be read is named.

### What you get

- A pack, a folder beside the video: a timed brief to read, sheets of frames to look at, and every event for programs.
- Commands to look and listen closer, to ask, and to find a moment in one video or in many.
- Jobs: compare two edits, check a video before it is published, tidy a talk, trim, captions, chapters, slides and steps, a vertical version, a web page that plays the edit as measured, a report for people, files for editing programs, the style several videos share.
- Recordings without a picture too (mp3, m4a, wav): every command answers on them, or says what it needs.

### For which AI

- A skill and plugins for agents with a shell, an MCP server for apps without one, and plain text and pictures for everything else.

### Runs on

- Windows, Linux and macOS on Apple silicon, with Python 3.12 to 3.14, without a graphics card. It is made and tried mostly on Windows. Captions drawn into the picture on Linux need a font that is installed there.

What it cannot do, and how often it is wrong, stands in the [README](https://github.com/Penrosic/pavfmt#limits).

[0.1.0]: https://github.com/Penrosic/pavfmt/releases/tag/v0.1.0
