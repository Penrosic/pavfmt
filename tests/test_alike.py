import cv2
import numpy as np
import pytest
from PIL import Image
from test_pack import event, timeline
from test_pack import pack as pack, video as video  # noqa: PLC0414 fixtures

from pavfmt import alike
from pavfmt.cli import main
from pavfmt.find import find
from pavfmt.pack import Pack, describe_source

HIGH, WIDE = 270, 480


def scene(seed: int) -> np.ndarray:
    """A picture with large and small things in it."""
    rng = np.random.default_rng(seed)
    parts = [cv2.resize(rng.integers(0, 255, (n * 9, n * 16), np.uint8), (WIDE, HIGH), interpolation=cv2.INTER_CUBIC).astype(float) for n in (1, 2, 4)]
    return np.clip(sum(parts) / 3, 0, 255).astype(np.uint8)


@pytest.fixture
def film(tmp_path):
    """Five seconds: a scene a second, the second one comes again at the end."""
    shown = [scene(1), scene(2), np.zeros((HIGH, WIDE), np.uint8), scene(3), scene(2)]
    shots = [event("shot", 1000 * k, 1000 * k + 1000, id=f"S{k + 1:02d}", n=k + 1) for k in range(5)]
    made = timeline(shots, 5000)
    made["source"] |= {"file": "film.mp4", "path": "../film.mp4", "width": WIDE, "height": HIGH}
    pack = Pack(tmp_path / "film.mp4.pavfmt", made)
    pack.save()
    small = np.stack([cv2.resize(shown[i // 25], (96, 54), interpolation=cv2.INTER_AREA) for i in range(125)])
    alike.keep(pack.folder, np.arange(125) * 40.0, small)
    return tmp_path


def asked(folder, picture: np.ndarray, *more, name="shot.png") -> str:
    Image.fromarray(picture).save(folder / name)
    return find([str(folder), "--image", str(folder / name), *more])


def edited(picture: np.ndarray, how: str) -> np.ndarray:
    if how == "smaller, lighter and packed hard":
        return cv2.convertScaleAbs(cv2.imdecode(cv2.imencode(".jpg", cv2.resize(picture, (240, 135), interpolation=cv2.INTER_AREA), [1, 40])[1], 0), alpha=0.85, beta=18)
    if how == "cropped":
        return picture[40:220, 90:410]
    if how == "in a player":
        bars = np.full((350, 700), 18, np.uint8)
        bars[40:310, 110:590] = picture
        return bars
    return picture


@pytest.mark.parametrize("how", ["as it is", "smaller, lighter and packed hard", "cropped", "in a player"])
def test_a_picture_is_found_where_it_comes(film, how):
    told = asked(film, edited(scene(3), how)).splitlines()
    assert told[0] == "shot.png comes once, in 1 of 1 video." and told[1].startswith("1. film.mp4 3.00-4.00 in S04, likeness ") and "pavfmt look" in told[2] and told[2].endswith("3.50")


def test_only_bars_of_one_colour_are_taken_off(tmp_path):
    page = np.full((270, 480), 240, np.uint8)
    page[100:180, 200:300] = scene(1)[100:180, 200:300]
    Image.fromarray(edited(page, "in a player")).save(tmp_path / "a.png")
    whole, bare = alike.opened(str(tmp_path / "a.png"))
    assert whole.shape[1] == 400 and bare.shape[1] == pytest.approx(480 * 400 / 700, abs=3)  # and not only what is on the page


def test_every_time_it_comes_is_told_and_times_can_be_narrowed(film):
    told = asked(film, scene(2))
    assert "comes 2 times" in told and "1.00-2.00 in S02" in told and "4.00-5.00 in S05" in told
    assert "comes once" in (late := asked(film, scene(2), "--from", "3")) and "S05" in late


def test_another_picture_is_not_passed_off_as_found(film):
    told = asked(film, scene(9))
    assert told.startswith("shot.png was not found in 1 video.") and "\n1. " not in told


def test_a_plain_picture_says_nothing_and_what_is_no_picture_is_named(film):
    with pytest.raises(SystemExit, match="almost one colour"):
        asked(film, np.zeros((90, 160), np.uint8))
    (film / "a.png").write_text("x")
    with pytest.raises(SystemExit, match="a.png cannot be read as a picture"):
        find([str(film), "--image", str(film / "a.png")])
    with pytest.raises(SystemExit, match="words or a picture"):
        asked(film, scene(2), "blue kettles")


def test_few_frames_are_kept_and_all_that_differ(tmp_path):
    still, moving = np.repeat(scene(1)[None, ::5, ::5], 50, 0), np.stack([np.roll(scene(2)[::5, ::5], 3 * k, 1) for k in range(50)])
    alike.keep(tmp_path, np.arange(100) * 40.0, np.concatenate([still, moving]))
    ms, frames = alike.kept(tmp_path)
    assert ms[0] == 0 and ms[1] == 2000 and np.diff(ms[2:]).min() >= alike.GAP and 15 < len(ms) < 25 and frames.shape[1:] == (54, 96)


def test_of_a_part_only_its_own_frames_are_kept(tmp_path):
    frames = np.stack([scene(k)[::5, ::5] for k in range(6)])
    alike.keep(tmp_path, np.arange(6) * 1000.0, frames, 2500, 4000)
    assert list(alike.kept(tmp_path)[0]) == [2000, 3000]


def test_a_pack_from_before_reads_its_video(video, tmp_path, capsys):
    from pavfmt.core import Job

    made = timeline([event("shot", 0, 1000, id="S01", n=1), event("shot", 1000, 3000, id="S02", n=2)])
    folder = tmp_path / "old.pavfmt"
    made["source"] = describe_source(Job(video, folder), folder, [])
    Pack(folder, made).save()
    image = np.full((320, 180, 3), (20, 40, 160), np.uint8)
    image[240:280, 40:140] = 255
    Image.fromarray(image).save(tmp_path / "end.png")
    main(["find", str(folder), "--image", str(tmp_path / "end.png")])
    told = capsys.readouterr().out
    assert "comes once" in told and "-3.00 in S02" in told and not (folder / alike.FILE).exists()


def test_a_new_pack_keeps_its_frames(pack):
    ms, frames = alike.kept(pack.folder)
    assert ms[0] == 0 and len(ms) > 3 and min(frames.shape[1:]) == alike.SHORT
