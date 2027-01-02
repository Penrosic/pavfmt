from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest

from pavfmt import cover
from pavfmt.media import Media

WIDE, HIGH, FPS = 480, 270, 30
PAGE = cv2.resize(np.random.default_rng(3).integers(0, 255, (200, 120), np.uint8), (WIDE, 800), interpolation=cv2.INTER_NEAREST)


class Film:
    """Three seconds of a page, of which `top(s)` is the row at the upper edge."""

    width, height, stretch, origin, has_audio, frame_ms, duration_ms = WIDE, HIGH, 1, 0, True, 1000 / FPS, 3000.0
    times = np.arange(3 * FPS) * 1000 / FPS

    def __init__(self, top, zoom=lambda s: 1):
        self.top, self.zoom = top, zoom

    def frames(self, start=0, end=float("inf"), width=None, fmt="gray", pick=None):
        for i, ms in enumerate(self.times):
            if start - 0.01 <= ms < end - 0.01 and (pick is None or i in pick):
                top = round(self.top(ms / 1000))
                image, zoom = PAGE[top : top + HIGH], self.zoom(ms / 1000)
                image = image if zoom == 1 else cv2.warpAffine(image, np.float32([[zoom, 0, 0], [0, zoom, 0]]), (WIDE, HIGH))
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if fmt == "bgr24" else image
                yield SimpleNamespace(index=i, ms=float(ms), image={w: image for w in pick[i]} if isinstance(pick, dict) else image)


def followed(top, row: int = 200, read=(100, 300)) -> list[tuple[float, float]]:
    """How far off the cover is, (ms, px), in every frame in which a spot on the page is in the picture."""
    film = Film(top)
    (places,) = cover.follow(film, [(*read, [60, row - top(0.3), 120, 16], "")])
    there = {round(p.ms): p for p in places}
    shown = [ms for ms in film.times if -8 < row - round(top(ms / 1000)) < HIGH - 8]
    return [(ms, abs(there[round(ms)].y + there[round(ms)].h / 2 - 8.5 - (row - round(top(ms / 1000)))) if round(ms) in there else 999) for ms in shown]


def test_a_cover_stays_on_a_page_that_scrolls_jumps_and_stops_half_way_out():
    for top in (lambda s: 0, lambda s: 100 * max(0, s - 1), lambda s: 90 * int(2 * s), lambda s: min(208, 250 * max(0, s - 1)), lambda s: max(0, 120 * (1 - s))):
        assert max(off for _, off in followed(top)) < 4


@pytest.mark.parametrize("after", ["negative", "other"])
def test_a_text_that_changes_its_colours_stays_covered_as_long_as_it_was_read(after):
    class Turned(Film):
        def frames(self, *args, **more):
            for f in super().frames(*args, **more):
                flip = lambda image: image if f.ms < 1500 else 255 - image if after == "negative" else np.full_like(image, 90)
                yield SimpleNamespace(index=f.index, ms=f.ms, image={w: flip(image) for w, image in f.image.items()} if isinstance(f.image, dict) else flip(f.image))

    scrolls = lambda s: 60 * max(0, s - 2) * (after == "negative")
    (places,) = cover.follow(Turned(scrolls), [(0, 2900, [60, 200, 120, 16], "")])
    there = {round(p.ms): p for p in places}
    wanted = [ms for ms in Film.times if ms <= 2900]
    assert all(round(ms) in there for ms in wanted)
    assert max(abs(there[round(ms)].y + there[round(ms)].h / 2 - 8.5 - (200 - round(scrolls(ms / 1000)))) for ms in wanted) < 4
    assert all(p.seen for p in places if p.ms < 1400) and any(not p.seen for p in places) == (after == "other")


def test_a_cover_grows_with_a_page_that_is_zoomed():
    zoom = lambda s: 1 + np.clip(s - 1, 0, 1)
    (places,) = cover.follow(Film(lambda s: 0, zoom), [(100, 300, [60, 80, 120, 16], "")])
    assert len(places) == 90
    for p in places:
        left, wide = zoom(p.ms / 1000) * 60, zoom(p.ms / 1000) * 120
        assert p.x < left + 4 and p.x + p.w > left + wide - 4 and p.w < 1.3 * wide


def test_the_new_film_has_the_cover_where_the_thing_is_and_silence_where_it_is_said(tmp_path):
    file, out = tmp_path / "a page.mp4", tmp_path / "covered.mp4"
    with av.open(str(file), "w") as box:
        picture, track = box.add_stream("libx264", FPS, options={"crf": "12"}), box.add_stream("aac", 48000, layout="mono")
        picture.width, picture.height, picture.pix_fmt = WIDE, HIGH, "yuv420p"
        for k in range(FPS):
            box.mux(picture.encode(av.VideoFrame.from_ndarray(PAGE[2 * k : 2 * k + HIGH], "gray").reformat(format="yuv420p")))
        box.mux(picture.encode(None))
        sound = av.AudioFrame.from_ndarray(0.2 * np.sin(np.arange(48000)[None] * 0.06).astype(np.float32), "fltp", "mono")
        sound.sample_rate = 48000
        for stream in (sound, None):
            box.mux(track.encode(stream))
    places = [cover.Place(1000 / FPS * k, 60, 200 - 2 * k, 120, 16) for k in range(FPS)]
    cover.save(Media(file), [places], [(300, 500)], out, tmp_path)
    film = Media(out)
    for frame in film.frames(fmt="gray"):
        row = 200 - 2 * frame.index
        under, beside = frame.image[row : row + 16, 60:180], frame.image[row : row + 16, 300:420]
        assert under.std() < 0.35 * beside.std()
        assert np.abs(beside.astype(int) - PAGE[2 * frame.index :][row : row + 16, 300:420]).mean() < 8
    heard = film.audio(48000, 1)[:, 0]
    assert np.abs(heard[330 * 48 : 470 * 48]).max() < 0.01 < np.abs(heard[700 * 48 : 800 * 48]).max() and not film.warnings
