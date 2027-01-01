import re
from types import SimpleNamespace

import av
import cv2
import numpy as np

from pavfmt import cover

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


def test_a_cover_grows_with_a_page_that_is_zoomed():
    zoom = lambda s: 1 + np.clip(s - 1, 0, 1)
    (places,) = cover.follow(Film(lambda s: 0, zoom), [(100, 300, [60, 80, 120, 16], "")])
    assert len(places) == 90
    for p in places:
        left, wide = zoom(p.ms / 1000) * 60, zoom(p.ms / 1000) * 120
        assert p.x < left + 4 and p.x + p.w > left + wide - 4 and p.w < 1.3 * wide


def test_the_command_has_the_cover_where_the_thing_is(tmp_path, monkeypatch):
    film = Film(lambda s: 0)
    film.path = tmp_path / "a page.mp4"
    with av.open(str(film.path), "w") as box:
        box.add_stream("mpeg4", rate=FPS)
        for packet in box.streams.video[0].encode(av.VideoFrame(64, 64, "yuv420p")):
            box.mux(packet)
        box.mux(box.streams.video[0].encode(None))
    places = [cover.Place(ms, 50, 200 - 0.08 * max(0, ms - 1000), 100, 20) for ms in film.times]
    told = cover.command(film, [places], [(500, 900)])
    assert told.startswith('ffmpeg -i "') and 'a page-covered.mp4"' in told and "volume=0:enable='between(t,0.50,0.90)'" in told
    w, h, x, y = re.search(r"crop=(\d+):(\d+):'([^']+)':'([^']+)'", told).groups()
    clip = lambda v, low, high: max(low, min(v, high))
    for p in places:
        left, upper = (eval(path, {"clip": clip, "t": p.ms / 1000}) for path in (x, y))
        assert left < p.x - 4 and left + int(w) > p.x + p.w + 4 and upper < p.y - 4 and upper + int(h) > p.y + p.h + 4
