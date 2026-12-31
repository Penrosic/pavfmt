"""The helpers a rebuilder uses, on tiny pictures drawn here."""

import sys
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parents[1] / "skills/watch-video/scripts"))
import redraw


@pytest.mark.parametrize("over", [5, 10, 25])
def test_curves_start_end_and_overshoot_as_told(over):
    for kind in ("linear", "in", "out", "in-out", "overshoot", "spring"):
        assert redraw.ease(kind, 0, over) == pytest.approx(0, abs=1e-9) and redraw.ease(kind, 1, over) == pytest.approx(1)
    path = [redraw.ease("overshoot", t, over) for t in np.linspace(0, 1, 501)]
    assert max(path) == pytest.approx(1 + over / 100, abs=0.002)
    assert redraw.ease("in", 0.5, power=2) == 0.25 and redraw.ease("in-out", 0.25) == pytest.approx(1 - redraw.ease("in-out", 0.75))
    assert max(redraw.ease("spring", t, over) for t in np.linspace(0, 1, 501)) == pytest.approx(1 + over / 100, abs=0.02)


def test_a_time_between_frames_gives_the_nearest():
    shown = redraw.Shown({3.2: "a", 3.23: "b"})
    assert shown[3.2] == "a" and shown[3.24] == "b"
    with pytest.raises(KeyError):
        shown[4.0]


def card(x, scale=1):
    picture = Image.fromarray(np.random.default_rng(1).integers(60, 120, (120 * scale, 200 * scale, 3), np.uint8))
    ImageDraw.Draw(picture).rectangle([x * scale, 40 * scale, (x + 50) * scale - 1, 70 * scale - 1], fill=(220, 60, 40))
    return picture


@pytest.mark.parametrize("scale", [1, 4])
def test_follow_finds_a_card_also_half_outside(scale):
    places = [-20, 90, 170]
    shown = {k / 10: np.asarray(card(x, scale)) for k, x in enumerate(places)}
    assert [p[1:3] for p in redraw.follow(shown, (90 * scale, 40 * scale, 50 * scale, 30 * scale), 0.1)] == [(x * scale, 40 * scale) for x in places]


def test_apart_names_the_worst_place(tmp_path, capsys):
    redraw.apart(lambda t: card(30), {0.0: np.asarray(card(30)), 0.5: np.asarray(card(90))}, tmp_path / "a.png")
    first, second, _ = capsys.readouterr().out.splitlines()
    assert "worst 0.0" in first and "0.50" in second and "worst 0.0" not in second
    assert Image.open(tmp_path / "a.png").width > 0


def test_movie_keeps_frames_colours_and_sound(tmp_path):
    tone = np.sin(np.arange(9600) / 20)
    redraw.movie(tmp_path / "m.mp4", (64, 48), 10, 0.5, lambda t: Image.new("RGB", (64, 48), (200, 40, 90) if t < 0.2 else (10, 10, 10)), tone)
    with av.open(str(tmp_path / "m.mp4")) as box:
        seen = [f.reformat(format="rgb24", src_colorspace="ITU709").to_ndarray().mean((0, 1)) for f in box.decode(video=0)]
    assert len(seen) == 5 and np.abs(seen[0] - (200, 40, 90)).max() < 8 and np.abs(seen[4] - 10).max() < 8
    with av.open(str(tmp_path / "m.mp4")) as box:
        heard = np.concatenate([f.to_ndarray() for f in box.decode(audio=0)], 1)
    assert heard.shape[0] == 2 and heard.std() == pytest.approx(0.7, abs=0.1)


def test_font_is_found_again(tmp_path, monkeypatch):
    from PIL import ImageFont

    there = [d for d in map(lambda d: Path(d).expanduser(), redraw.FONTS) if d.is_dir()]
    files = sorted(f for d in there for f in d.rglob("*.ttf") if f.stem.lower() in ("arial", "arialbd", "dejavusans", "dejavusans-bold", "georgia", "verdana"))[:2]
    if len(files) < 2:
        pytest.skip("no known fonts here")
    monkeypatch.setattr(redraw, "FONTS", [tmp_path])
    for f in files:
        (tmp_path / f.name).write_bytes(f.read_bytes())
    picture = Image.fromarray(np.random.default_rng(2).integers(20, 90, (90, 400, 3), np.uint8))
    ImageDraw.Draw(picture).text((30, 20), "Ready in 3 days", font=ImageFont.truetype(files[1], 34), fill=(250, 220, 90))
    a, b, c, d = ImageFont.truetype(files[1], 34).getbbox("Ready in 3 days")
    error, file, size, x, y = redraw.font(np.asarray(picture), (30 + a, 20 + b, c - a, d - b), "Ready in 3 days", (250, 220, 90))[0]
    assert (Path(file).name, size, x, y) == (files[1].name, 34, 30, 20) and error < 0.1
