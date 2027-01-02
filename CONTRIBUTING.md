# Contributing

Faults, wrong measurements and wishes are as welcome as code. For more than a small mend, open an issue first, so that nobody works in vain.

## Set up

You need [uv](https://docs.astral.sh/uv/). It fetches Python and all packages.

```
git clone https://github.com/Penrosic/pavfmt
cd pavfmt
uv sync --python 3.14
uv run pavfmt some.mp4
uv run pytest -n auto
```

The tests make their own clips. Some need the small models, 89 MB, which are fetched once. All of them take about four minutes on four processors, so run one file while you work: `uv run pytest tests/test_shots.py`. Every push runs them on Linux, Windows and macOS.

## How the code is laid out

- `cli.py` reads the command and runs the stages side by side. What a stage has finished is kept in `.work/`, so a run that was cut off goes on.
- `media.py` reads the file, `scan.py` decodes every frame once and keeps small copies.
- Stages of the picture: `shots.py` (with `joins.py`, `news.py`), `motion.py` (with `ground.py`, `things.py`), `text.py`, `people.py`, `pointer.py`.
- Stages of the sound: `speech.py` (with `languages.py`, `voices.py`, `prosody.py`), `music.py`, `sound.py` (both with `hearing.py`).
- Each stage has a function `run(job)` that appends `Event`s (`core.py`). All times are milliseconds from the first frame.
- `links.py` and `finish.py` work on finished events: how sound and picture line up, what a viewer knows at once.
- `pack.py`, `brief.py`, `sheets.py`, `screens.py` and `signs.py` write what the reader gets, `look.py` and `notes.py` answer when he asks for more.
- Each job has a module of its own: `compare.py`, `check.py`, `find.py`, `tidy.py`, `subtitles.py`, `reframe.py`, `build.py` and so on.
- `mcp.py` gives the same commands to apps without a shell. `pavfmt/guide/` holds the pages of `pavfmt help NAME`, `skills/` what an agent reads first.
- `models.py` fetches the models at fixed revisions, `weights/` holds those that come with the package.

A new command needs its page in `pavfmt/guide/`, its row in `skills/watch-video/SKILL.md` and its row in `mcp.TOOLS`. Tests fail without them. What events look like stands in `skills/watch-video/references/timeline.md`.

## What we look for in a change

- A wrong line is worse than a missing one. What is not sure gets a confidence under 0.6 and is told with `?`. What was not read is named.
- A fault is mended where it begins, with a test that failed before.
- No limit that fits one clip. Show what the change does to videos it was not made on.
- It must run on a laptop without a graphics card. A new package or model needs a strong reason and a license that allows commercial use.
- Names, words and voices in tests are invented, never taken from somebody's video.

## Measuring how good it is

`evals/` makes clips of which every cut, word, beat and move is known, and scores packs against that truth. Making them needs Windows, for its offline voices and fonts:

```
uv run evals/make_clips.py --out set
uv run python evals/run.py set packs
```

The second line measures every clip and prints the scores. `evals/ask.py` lets an AI answer questions about the clips from the pack alone, `evals/contradictions.py` finds statements in packs that cannot both be true. The first lines of each file say how to use it.

## A good report

The version (`pavfmt --version`), your system, the exact command, what you expected and what came. If a step failed, `problems.txt` in the pack says where. Please do not send the video: a time and a few words on what is seen or heard there are enough.

Something that endangers people goes another way: see [SECURITY.md](SECURITY.md).

## License

What you contribute comes under the license of the project, the [Penrosic Credit License 1.0](LICENSE).
