import shutil

import numpy as np
import pytest
from test_export import film
from test_tidy import FPS, made, talk  # noqa: F401  (a fixture)

from pavfmt import cli, trim
from pavfmt.cli import main
from pavfmt.media import Media


def shown(path) -> list[int]:
    """Which frames of the talk these are: it counts them by the grey of its two halves."""
    return [round((f.image[:28].mean() - 20) / 30) + 8 * round((f.image[36:].mean() - 20) / 30) for f in Media(path).frames()]


@pytest.fixture(autouse=True)
def unmeasured(monkeypatch):
    monkeypatch.setattr(cli, "make", lambda *_, **__: pytest.fail("it was measured"))


@pytest.mark.parametrize(
    ("asked", "stays"),
    [
        (["2-3.2", "0:09-0:10"], [(50, 80), (225, 250)]),
        (["11-end"], [(275, 300)]),
        (["--without", "start-0:10", "10.4-11.6"], [(250, 260), (290, 300)]),
        (["--without=0-10", "--without=10.4-11.6"], [(250, 260), (290, 300)]),
    ],
)
def test_only_these_stretches_stay_and_every_frame_of_them(talk, tmp_path, capsys, asked, stays):  # noqa: F811
    main(["trim", str(talk), *asked, "--save", str(tmp_path / "new.mp4")])
    frames = [n for a, b in stays for n in range(a, b)]
    assert shown(tmp_path / "new.mp4") == [n % 64 for n in frames]
    assert Media(tmp_path / "new.mp4").duration_ms == pytest.approx(len(frames) * 1000 / FPS, abs=45)
    assert "is as it was" in capsys.readouterr().out


def test_the_sound_goes_with_its_picture(talk, tmp_path):  # noqa: F811
    main(["trim", str(talk), "7.4-7.72", "9.36-9.84", "--save", str(tmp_path / "new.mp4")])
    sound = Media(tmp_path / "new.mp4").audio(48000, 1)[:, 0]
    for at, word in ((0.2, 9), (0.56, 12)):  # the middle of "It", then of "easy."
        heard = np.abs(np.fft.rfft(sound[round((at - 0.05) * 48000) :][:4800]))
        assert np.argmax(heard) * 10 == pytest.approx(200 + 40 * word, abs=10)


def test_a_word_that_an_edge_cuts_into_is_named(talk, tmp_path, capsys):  # noqa: F811
    main(["trim", str(made(talk).folder), "4.16-5.52", "--save", str(tmp_path / "new.mp4")])
    told = capsys.readouterr().out
    assert "0:04.16 cuts a spoken word in two: “Today”, said from 0:04 to 0:04.3." in told and "bake" not in told and "not known" not in told
    (tmp_path / "other.mp4").write_bytes(talk.read_bytes())
    main(["trim", str(tmp_path / "other.mp4"), "4.16-5.52", "--save", str(tmp_path / "newer.mp4")])
    assert "Whether an edge falls into a word is not known" in capsys.readouterr().out


def measured_in_part(video, start, end):
    """Only this stretch of it was measured, in the times of the whole."""
    pack = made(video, folder=f"{video.name}.part-{start}-{end}.pavfmt")
    pack.timeline["source"]["part"] = [start * 1000, end * 1000]
    pack.timeline["events"] = [e for e in pack.timeline["events"] if e["start"] < end * 1000 and e["end"] > start * 1000]
    pack.save()
    return pack.folder


@pytest.mark.parametrize("given", ["video", "pack"])
def test_a_video_measured_in_parts_is_trimmed_anywhere_and_their_words_are_known(talk, tmp_path, capsys, given):  # noqa: F811
    video = shutil.copy(talk, tmp_path / "long.mp4")
    folder = measured_in_part(video, 2, 6)
    measured_in_part(video, 7, 9)
    main(["trim", str(video if given == "video" else folder), "4.16-5.52", "7.6-7.9", "10-11", "--save", str(tmp_path / "new.mp4")])
    told = capsys.readouterr().out
    assert shown(tmp_path / "new.mp4") == [n % 64 for a, b in ((104, 138), (190, 198), (250, 275)) for n in range(a, b)]
    assert "in two: “Today”" in told and ("in two: “It”" in told) == (given == "video")


@pytest.mark.parametrize("damaged", [False, True])
def test_a_pack_of_an_earlier_video_or_a_damaged_one_starts_no_measuring(talk, tmp_path, capsys, damaged):  # noqa: F811
    video = shutil.copy(talk, tmp_path / "clip.mp4")
    pack = made(video, folder="clip.mp4.pavfmt")
    pack.timeline["source"] |= {"id": "of another video", "stamp": [1, 1]}
    pack.save()
    if damaged:
        (pack.folder / "timeline.json").write_text("{", "utf-8")
    main(["trim", str(video), "4.16-5.52", "--save", str(tmp_path / "new.mp4")])
    assert shown(tmp_path / "new.mp4") == [n % 64 for n in range(104, 138)] and "within" not in capsys.readouterr().out


def test_a_half_file_takes_no_name_that_somebody_has(talk, tmp_path, monkeypatch):  # noqa: F811
    mine = [tmp_path / name for name in ("new.part.mp4", "new.part1.mp4")]
    for file in mine:
        file.write_bytes(b"mine")
    main(["trim", str(talk), "1-2", "--save", str(tmp_path / "new.mp4")])
    monkeypatch.setattr(trim, "film", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        main(["trim", str(talk), "1-2", "--save", str(tmp_path / "other.mp4")])
    assert [file.read_bytes() for file in mine] == [b"mine", b"mine"] and {p.name for p in tmp_path.glob("*.mp4")} == {"new.mp4", "new.part.mp4", "new.part1.mp4"}


def test_sound_tracks_that_are_left_behind_are_told(tmp_path, capsys):
    film(tmp_path / "two.mp4", 25, sound="stereo mono")
    for name in ("n.mp4", "n.wav"):
        main(["trim", str(tmp_path / "two.mp4"), "0-2", "--save", str(tmp_path / name)])
        assert "has 2 sound tracks, and only the first is in the new one" in capsys.readouterr().out
    film(tmp_path / "one.mp4", 25, sound="stereo")
    main(["trim", str(tmp_path / "one.mp4"), "0-2", "--save", str(tmp_path / "m.mp4")])
    assert "sound tracks" not in capsys.readouterr().out


def test_the_sound_of_a_silent_film_is_refused(tmp_path):
    film(tmp_path / "mute.mp4", 25)
    with pytest.raises(SystemExit, match="mute.mp4 has no sound"):
        main(["trim", str(tmp_path / "mute.mp4"), "0-2", "--save", str(tmp_path / "n.wav")])
    main(["trim", str(tmp_path / "mute.mp4"), "0-2", "--save", str(tmp_path / "n.mp4")])
    assert not (tmp_path / "n.wav").exists() and (tmp_path / "n.mp4").exists()


def test_a_recording_is_trimmed_too(talk, tmp_path):  # noqa: F811
    main(["trim", str(talk), "2-3", "--save", str(tmp_path / "new.m4a")])
    main(["trim", str(tmp_path / "new.m4a"), "0.5-1", "--save", str(tmp_path / "newer.wav")])
    assert Media(tmp_path / "newer.wav").duration_ms == pytest.approx(500, abs=30)


@pytest.mark.parametrize(
    ("asked", "says"),
    [
        ([], "Say which stretches stay"),
        (["2-3", "--without", "5-6"], "not both"),
        (["5-6", "2-3"], "in the order of the video"),
        (["13-14"], "only 0:12 long"),
        (["2"], "a start and an end"),
        (["--without", "0-end"], "Nothing would be left"),
    ],
)
def test_what_cannot_be_trimmed_is_said(talk, tmp_path, asked, says):  # noqa: F811
    with pytest.raises(SystemExit, match=says):
        main(["trim", str(talk), *asked, "--save", str(tmp_path / "new.mp4")])
