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


def test_a_dissolve_is_found_while_both_pictures_move(tmp_path):
    a, b = (lambda k: view(textured(12), 1.2, dx=5 * k - 80)), (lambda k: view(textured(13), 1.2, dy=60 - 4 * k))
    mix = [cv2.addWeighted(a(k), 1 - (k - 19) / 16, b(k), (k - 19) / 16, 0) for k in range(20, 35)]
    events, _ = found(tmp_path / "a.mp4", [a(k) for k in range(20)] + mix + [b(k) for k in range(35, 56)])
    ((kind, start, end, data),) = [e for e in events if e[0] != "shot"]
    assert (kind, data["type"]) == ("transition", "dissolve") and abs(start - 20) <= 2 and abs(end - 35) <= 2


def test_one_moving_shot_is_no_dissolve(tmp_path):
    events, _ = found(tmp_path / "a.mp4", [view(textured(14), 1.4, dx=9 * k - 200, dy=3 * k - 60) for k in range(45)])
    assert [e[0] for e in events] == ["shot"]


def fading(picture):
    still, dark = [picture] * 20, [np.zeros_like(picture)] * 8
    return [(picture * (k / 12)).astype(np.uint8) for k in range(12)] + still + [(picture * (1 - k / 12)).astype(np.uint8) for k in range(1, 12)] + dark


def test_a_picture_between_bars_and_a_dark_one_with_a_lit_face_fade(tmp_path):
    barred, night = np.zeros((640, 360), np.uint8), (view(textured(10)) * 0.03).astype(np.uint8)
    barred[219:421] = cv2.resize(view(textured(10)), (360, 202), interpolation=cv2.INTER_AREA)
    night[200:380, 180:300] = view(textured(11))[200:380, 180:300]
    for name, picture in (("a.mp4", barred), ("b.mp4", night)):
        events, _ = found(tmp_path / name, fading(picture))
        assert [e[3]["type"] for e in events if e[0] == "transition"] == ["fade_in", "fade_out"]


def test_a_card_that_fades_in_on_an_empty_page_joins_no_pictures(tmp_path):
    page = np.full((640, 480), 14, np.uint8)
    full = page.copy()
    full[200:420, 90:390] = cv2.resize(textured(12), (300, 220))
    events, _ = found(tmp_path / "a.mp4", [page] * 15 + [cv2.addWeighted(page, 1 - k / 10, full, k / 10, 0) for k in range(1, 10)] + [full] * 20)
    assert [e[0] for e in events] == ["shot"]
