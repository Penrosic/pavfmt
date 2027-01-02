import numpy as np
import pytest
from test_tidy import FPS, made, talk  # noqa: F401  (a fixture)

from pavfmt import cli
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
    assert "0:04.16 is within “Today”, 0:04-0:04.3." in told and "bake" not in told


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
