from types import SimpleNamespace

import cv2
import numpy as np
from test_scan import save, textured, view

from pavfmt import shots
from pavfmt.scan import Scan


def found(path, frames):
    media = save(path, frames)
    job = SimpleNamespace(scan=Scan(media), media=media, events=[], absent=[])
    shots.run(job)
    at = lambda ms: round(ms / media.frame_ms)
    return [(e.kind, at(e.start), at(e.end), e.data) for e in job.events], job.absent


def test_cuts_flash_and_two_frame_insert_are_exact(tmp_path):
    a, b, c = (view(textured(k)) for k in (1, 2, 3))
    white = [cv2.addWeighted(a, 1, np.full_like(a, 255), k, 0) for k in (0.95, 0.6, 0.3)]
    events, absent = found(tmp_path / "a.mp4", [a] * 20 + white + [a] * 20 + [b] * 2 + [a] * 15 + [c] * 20)
    assert [e[1] for e in events if e[0] == "cut"] == [43, 45, 60]
    assert [e[1:3] for e in events if e[0] == "flash"] == [(20, 23)]
    cuts = [e for e in events if e[0] == "shot"]
    assert [e[3]["setup"] for e in cuts] == [1, 2, 1, 3] and [e[3].get("insert") for e in cuts] == [None, True, None, None]
    assert len(absent) == 1 and "dissolve" in absent[0]


def test_same_take_shown_tighter_is_a_punch_in_and_a_fast_pan_is_no_cut(tmp_path):
    picture = textured(4)
    pan = [view(picture, 1.15, dx=x) for x in (4, 20, 60, 100, 116, 120)]
    events, _ = found(tmp_path / "a.mp4", [view(picture)] * 20 + [view(picture, 1.15)] * 20 + pan + [pan[-1]] * 20)
    joins = [e for e in events if e[0] != "shot"]
    assert [e[:2] for e in joins] == [("cut", 20)]
    assert joins[0][3]["jump_cut"] and abs(joins[0][3]["punch_in"] - 1.15) < 0.02


def test_joins_get_their_type_and_span(tmp_path):
    a, b, c = (view(textured(k)) for k in (5, 6, 7))
    mix = [cv2.addWeighted(a, 1 - k / 13, b, k / 13, 0) for k in range(1, 13)]
    push = [np.hstack([b, c])[:, x : x + b.shape[1]] for x in (10, 60, 160, 260, 360, 440, 475)]
    dark = [(c * (1 - k / 10)).astype(np.uint8) for k in range(1, 11)]
    events, _ = found(tmp_path / "a.mp4", [a] * 20 + mix + [b] * 20 + push + [c] * 20 + dark)
    joins = [e for e in events if e[0] != "shot"]
    assert [(e[0], e[3]["type"], e[3].get("direction")) for e in joins] == [("transition", "dissolve", None), ("transition", "push", "left"), ("transition", "fade_out", None)]
    for (_, start, end, _), true in zip(joins, ((20, 32), (52, 59), (79, 88))):
        assert abs(start - true[0]) <= 1 and abs(end - true[1]) <= 1


def test_a_tall_picture_between_black_bars_is_judged_on_its_own_size(tmp_path):
    def barred(picture):
        frame = np.zeros((360, 640), np.uint8)
        frame[:, 218:422] = cv2.resize(picture, (204, 360), interpolation=cv2.INTER_AREA)
        return frame

    a, b = (view(textured(k)) for k in (8, 9))
    events, _ = found(tmp_path / "a.mp4", [barred(a)] * 20 + [barred(b)] * 20 + [barred(view(textured(9), 1.12, dx=20))] * 20)
    assert [e[:2] for e in events if e[0] != "shot"] == [("cut", 20), ("cut", 40)]


def test_a_wipe_has_an_edge_that_travels():
    rows, cols = 40, 30
    film = SimpleNamespace(scan=SimpleNamespace(luma=np.zeros((1, 2 * rows, 2 * cols))))
    across = np.tile(np.arange(cols) / cols, rows)
    for turn, way in ((across, "right"), (1 - across, "left"), (np.random.default_rng(1).permutation(across), None)):
        inside = np.stack([np.where(turn < k / 12, 200.0, 50.0) for k in range(1, 12)])
        assert shots.Film.sweep(film, inside, np.full(rows * cols, 50.0), np.full(rows * cols, 200.0)) == way


def test_dim_flash_and_fade_behind_a_caption(tmp_path):
    image = view(textured(37)) // 4
    frames = [image] * 20 + [cv2.add(image, n) for n in (12, 8, 4)] + [image] * 20
    frames += [(image * (1 - k / 15)).astype(np.uint8) for k in range(1, 16)] + [image * 0] * 10
    frames = [cv2.putText(frame.copy(), "Caption", (85, 520), 0, 2, 240, 4) for frame in frames]
    events, _ = found(tmp_path / "dim.mp4", frames)
    assert [e[1:3] for e in events if e[0] == "flash"] == [(20, 23)]
    assert [(e[3]["type"], e[2]) for e in events if e[0] == "transition"] == [("fade_out", 57)]


def test_dissolve_of_two_moving_shots(tmp_path):
    a, b = textured(14), textured(15)
    frames = []
    for i in range(60):
        p = np.clip((i - 19) / 18, 0, 1)
        one, two = view(a, dx=i - 30), view(b, dx=60 - i * 2)
        frames.append(cv2.addWeighted(one, 1 - p, two, p, 0))
    events, _ = found(tmp_path / "moving.mp4", frames)
    joins = [e for e in events if e[0] == "transition"]
    assert len(joins) == 1 and joins[0][3]["type"] == "dissolve"
    assert abs(joins[0][2] - 37) <= 1
