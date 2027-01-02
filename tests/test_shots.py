from fractions import Fraction
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest
from test_scan import save, textured, view

from pavfmt import joins, shots
from pavfmt.brief import colour
from pavfmt.media import Media
from pavfmt.scan import Scan


def told(path, frames, fps=30):
    media = save(path, frames, fps)
    job = SimpleNamespace(scan=Scan(media), media=media, events=[], absent=[])
    shots.run(job)
    return job


def found(path, frames, fps=30):
    job = told(path, frames, fps)
    media = job.media
    at = lambda ms: round(ms / media.frame_ms)
    return [(e.kind, at(e.start), at(e.end), e.data) for e in job.events if e.kind != "gap"], [*job.absent, *(e.data["what"] for e in job.events if e.kind == "gap")]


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


def test_a_push_is_told_with_doubt_and_a_dissolve_is_sure(tmp_path):
    a, b, c = (view(textured(k)) for k in (5, 6, 7))
    mix = [cv2.addWeighted(a, 1 - k / 13, b, k / 13, 0) for k in range(1, 13)]
    push = [np.hstack([b, c])[:, x : x + b.shape[1]] for x in (10, 60, 160, 260, 360, 440, 475)]
    joins = {e.data["type"]: e.conf for e in told(tmp_path / "a.mp4", [a] * 20 + mix + [b] * 20 + push + [c] * 20).events if e.kind == "transition"}
    assert joins["push"] < 0.6 <= joins["dissolve"]


def test_a_fast_pan_that_sinks_into_black_is_a_fade(tmp_path):
    """No two frames of it are alike, but the light goes down evenly."""
    street, room = np.hstack([view(textured(k)) for k in (180, 181, 182)]), view(textured(183))
    pan = [street[:, 24 * k : 24 * k + room.shape[1]] for k in range(32)]
    dark = [(picture * (1 - max(0, k - 17) / 14)).astype(np.uint8) for k, picture in enumerate(pan)]
    joins = [e for e in found(tmp_path / "a.mp4", [pan[0]] * 20 + dark + [room] * 20)[0] if e[0] == "transition"]
    assert [e[3]["type"] for e in joins] == ["fade_out"] and abs(joins[0][1] - 38) < 3 and abs(joins[0][2] - 51) < 3


def test_a_join_that_two_finders_see_is_sure_and_one_that_only_one_sees_is_a_doubt():
    first, second = [(10, 20, 0.77, {"type": "dissolve"}), (50, 60, 0.95, {"type": "fade_out"})], [(12, 24, 0.55, {"type": "wipe"}), (80, 95, 0.9, {"type": "dissolve"})]
    assert joins.agreed(first, second) == [(10, 20, 0.9, {"type": "dissolve"}), (50, 60, 0.55, {"type": "fade_out"}), (80, 95, 0.55, {"type": "dissolve"})]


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


def test_a_zoom_through_a_blur_and_a_spin_are_joins_and_no_cuts(tmp_path):
    a, b = view(textured(41)), view(textured(42))

    def turned(picture, grow, angle):
        rows, cols = picture.shape
        looks = [cv2.warpAffine(picture, cv2.getRotationMatrix2D((cols / 2, rows / 2), angle * (1 + 0.15 * n), 1 + grow * (1 + 0.15 * n)), (cols, rows), borderMode=cv2.BORDER_REFLECT) for n in range(6)]
        return np.mean(looks, 0).astype(np.uint8)

    zoom = [turned(a, g, 0) for g in (0.15, 0.5, 1.1)] + [turned(b, g, 0) for g in (1.1, 0.5, 0.15)]
    spin = [turned(b, 0, w) for w in (10, 35, 70)] + [turned(a, 0, w) for w in (-70, -35, -10)]
    events, _ = found(tmp_path / "a.mp4", [a] * 20 + zoom + [b] * 20 + spin + [a] * 20)
    joins = [e for e in events if e[0] in ("cut", "transition")]
    assert [e[0] for e in joins] == ["transition", "transition"] and joins[0][3]["type"] == "zoom"
    assert all(abs(e[1] - at) <= 1 and abs(e[2] - at - 6) <= 1 for e, at in zip(joins, (20, 46)))


@pytest.mark.parametrize(
    ("steps", "lost", "grow", "told"),
    [
        ((20, 26, 30, 28, 24, 18), (0.6, 0.8, 0.9, 0.9, 0.8, 0.6), 0, [(20, 26)]),  # a whip: nothing of it can be followed
        ((70, 26, 24, 22, 16, 12), (1, 0.7, 0.6, 0.3, 0.2, 0.1), 0, []),  # a cut into a picture that still swings: one frame alone parts the two
        ((30, 30, 31, 30, 32, 31, 33, 32, 40), (0.1, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.6, 1), 0.05, []),  # the camera hurries in, which can be followed, and then there is a cut
        ((100, 6, 6, 5, 5), (1, 0.2, 0.2, 0.1, 0.1), 0, []),  # a cut into a picture in which things change and the camera stands
    ],
)
def test_only_what_hides_the_join_for_some_frames_is_a_whip(steps, lost, grow, told):
    diff, gone, sharp, wild = np.full(50, 1.0), np.zeros(50), np.full(50, 4.0), np.zeros(50)
    step, part = np.zeros((50, 4)), slice(20, 20 + len(steps))
    diff[part], gone[part], sharp[part], wild[part], step[part, 2] = steps, lost, 1.0, 0.7, grow
    scan = SimpleNamespace(diff=diff, sharp=sharp, step=step, lost=lambda k: (gone[k], 0.6, 0.6))
    film = SimpleNamespace(n=50, frame_ms=33.3, jump=wild, swap=wild, alien=gone, leap=np.abs(step[:, 2]), turns=[], same_hurried=lambda t, way: False, scan=scan, page=lambda a, b: 0, same=lambda a, b: False, unlike=lambda a, b: np.ones(1))
    assert [join[:2] for join in joins.hurried(film, [])] == told
    assert bool(film.turns) == (grow > 0)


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


def page(*things, ink=60):
    """A plain page with drawings (x, y, size, seed) on it."""
    frame = np.full((640, 480), 245, np.uint8)
    for x, y, size, seed in things:
        frame[y : y + size, x : x + size] = np.where(cv2.resize(textured(seed)[:200, :200], (size, size)) > 120, 200, ink)
    return frame


def test_drawings_that_leap_about_on_one_page_are_no_new_shot_and_other_drawings_are(tmp_path):
    leaping = [page((60 + 36 * (k // 4 % 3), 200 - 27 * (k // 4 % 2), 200, 21), (280, 400 + 36 * (k // 4 % 2), 160, 22)) for k in range(40)]
    events, _ = found(tmp_path / "a.mp4", leaping + [page((150, 80, 240, 23), (40, 400, 170, 24))] * 20)
    assert [e[:2] for e in events if e[0] != "shot"] == [("cut", 40)]


def test_a_page_that_turns_dark_is_the_same_page(tmp_path):
    light = page((40, 60, 200, 25), (260, 60, 180, 26), (40, 330, 290, 27))
    assert not [e for e in found(tmp_path / "a.mp4", [light] * 20 + [255 - light] * 20)[0] if e[0] != "shot"]


def _website(seed):
    """A long page of cards that are all built alike, each with other words."""
    rng, sheet = np.random.default_rng(seed), np.full((1500, 640), 150, np.uint8)
    for top in range(20, 1500, 190):
        sheet[top : top + 170, 150:490] = 250
        cv2.circle(sheet, (180, top + 28), 15, int(rng.integers(20, 200)), -1)
        for line in range(7):
            words = "".join(rng.choice(list("aeiou nrst lmdk"), 30 if line else 12))
            cv2.putText(sheet, words, (210 if line < 2 else 165, top + 30 + 20 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.45 if line else 0.7, 40, 1, cv2.LINE_AA)
    return sheet


def test_a_page_that_is_scrolled_in_steps_is_one_shot_and_another_page_is_a_new_one(tmp_path):
    def shown(sheet, top):
        frame = sheet[top : top + 360].copy()
        frame[:26] = 235
        cv2.putText(frame, "garden.example/tools    search    help    sign in    basket", (20, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 60, 1, cv2.LINE_AA)
        return frame

    long = _film(tmp_path / "b.mp4", [shown(_website(n), top) for n, top in ((1, 0), (1, 90), (2, 200)) for _ in range(8)])
    long.scan.small = None  # too long to keep more than thumbs
    assert long.moved_inside(7, 8) and not long.moved_inside(15, 16)
    long.scan.ms[9] = long.scan.ms[8] + 0.5  # some files hold two frames at nearly the same time
    assert long.moved_inside(7, 8)
    assert "may be a cut" not in found(tmp_path / "c.mp4", [shown(_website(1), top) for top in (0, 90, 210) for _ in range(12)])[1]
    tops = (0, 90, 210, 235, 400, 330, 170, 10)
    frames = [shown(_website(1), top) for top in tops for _ in range(8)] + [shown(_website(2), 100) for _ in range(20)]
    assert [e[:2] for e in found(tmp_path / "a.mp4", frames)[0] if e[0] != "shot"] == [("cut", 64)]


def test_a_drawing_that_is_moved_and_enlarged_in_its_window_is_one_shot(tmp_path):
    plan = np.full((1400, 1400), 245, np.uint8)
    rng = np.random.default_rng(7)
    for _ in range(260):
        (x, y), (w, h) = rng.integers(0, 1300, 2).tolist(), rng.integers(15, 90, 2).tolist()
        cv2.rectangle(plan, (x, y), (x + w, y + h), int(rng.integers(20, 180)), int(rng.integers(1, 4)))
    frames = []
    for left, top, size in ((300, 300, 1), (380, 350, 1), (340, 420, 1), (340, 420, 1.3), (340, 420, 0.8), (260, 300, 0.8)):
        frame = np.full((480, 640), 205, np.uint8)
        frame[40:440, 120:620] = cv2.warpAffine(plan, np.float32([[size, 0, -left * size + 60], [0, size, -top * size + 60]]), (500, 400), flags=cv2.INTER_AREA, borderValue=245)
        for row, word in enumerate(("layers", "walls", "doors", "text", "wires", "pipes", "view", "help")):
            cv2.putText(frame, word, (10, 70 + 44 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 30, 2, cv2.LINE_AA)
        frames += [frame] * 12
    events, gaps = found(tmp_path / "a.mp4", frames)
    assert [e[0] for e in events] == ["shot"]
    assert gaps.count("may be a cut") == 2  # where it is enlarged and made smaller: a slide that shows the picture of the one before closer looks the same


def test_the_next_slide_in_a_window_may_be_a_cut_and_one_more_line_on_it_is_not(tmp_path):
    """Both slides are white with a title and lines of text, so hardly anything changes to a quick look."""
    def app(*lines):
        frame = np.full((480, 640), 215, np.uint8)
        frame[50:450, 110:620] = 250
        for row, word in enumerate(("file", "view", "insert", "slide", "help")):
            cv2.putText(frame, word, (14, 90 + 60 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 40, 2, cv2.LINE_AA)
        for row, line in enumerate(lines):
            cv2.putText(frame, line, (130, 100 + 42 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.9 if row else 1.3, 30, 2, cv2.LINE_AA)
        return frame

    first = ("Why lamps hum", "the coil is pulled and let", "go a hundred times each", "second by the current", "old iron cores are loud")
    second = ("Cost of a pier", "stone from the next valley", "forty men for two summers", "wood only under the water", "rails for the small crane")
    gaps = lambda name, *slides: [e for e in told(tmp_path / name, [app(*s) for s in slides for _ in range(25)]).events if e.kind == "gap" and e.data["what"] == "may be a cut"]
    (gap,) = gaps("a.mp4", first, second)
    assert gap.start < 25 / 30 * 1000 < gap.end
    assert not gaps("b.mp4", first[:3], first[:4], first)


def test_a_filmed_talk_shown_closer_before_a_still_wall_is_a_cut(tmp_path):
    """The wall is plain and stays as it is, but this is film: grain, and somebody who moves."""
    head, rng = view(textured(160)), np.random.default_rng(8)

    def talks(k, size):
        frame = np.full((640, 480), 150, np.uint8)
        high, wide = round(260 * size), round(190 * size)
        top, left = 200 + round(4 * np.sin(k / 4)), 240 - wide // 2 + round(5 * np.cos(k / 5))
        frame[top : top + high, left : left + wide] = cv2.resize(head[150:410, 120:310], (wide, high), interpolation=cv2.INTER_AREA)
        return np.clip(frame + rng.normal(0, 2.5, frame.shape), 0, 255).astype(np.uint8)

    events, _ = found(tmp_path / "a.mp4", [talks(k, 1) for k in range(25)] + [talks(k, 1.4) for k in range(25, 50)])
    assert [e[:2] for e in events if e[0] != "shot"] == [("cut", 25)]


def test_pictures_taken_from_one_spot_and_shown_quickly_are_one_shot(tmp_path):
    def crowd(k):
        frame = view(textured(30))
        frame[260:, :] = view(textured(31 + k))[260:, :]
        return frame

    steps = [crowd(k // 4) for k in range(32)]
    events, _ = found(tmp_path / "a.mp4", [view(textured(50))] * 20 + steps + [view(textured(51))] * 20)
    assert [e[1] for e in events if e[0] == "cut"] == [20, 52]


def test_pictures_swapped_in_a_frame_that_stays_are_cuts(tmp_path):
    """A logo and a line below a window in which pictures change quickly: the frame does not make two pictures alike."""
    page = np.full((640, 480), 228, np.uint8)
    cv2.putText(page, "A LOGO", (90, 530), cv2.FONT_HERSHEY_TRIPLEX, 2, 20, 3, cv2.LINE_AA)
    cv2.putText(page, "and a line of small print below", (100, 590), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 60, 1, cv2.LINE_AA)
    frames = []
    for k in range(12):
        page[:420, 40:440] = cv2.resize(np.random.default_rng(k).integers(0, 255, (14, 14), np.uint8), (400, 420), interpolation=cv2.INTER_CUBIC)
        frames += [page.copy()] * 4
    assert [e[1] for e in found(tmp_path / "a.mp4", frames)[0] if e[0] == "cut"] == list(range(4, 48, 4))


def _picture(k, high, wide):
    """A soft picture that has nothing to do with another one, nor its brightness."""
    return np.uint8(cv2.resize(np.random.default_rng(k).integers(0, 150, (14, 14), np.uint8), (wide, high), interpolation=cv2.INTER_LINEAR) + 25 * (k % 4))


def _film(path, frames):
    return shots.Film(Scan(save(path, frames)))


def test_bright_pictures_in_a_dark_border_are_told_apart_though_the_border_looks_alike(tmp_path):
    frames = []
    for k in range(5):
        page = np.zeros((640, 480), np.uint8)
        page[85:553, 39:442] = 30 + _picture(k + 20, 468, 403)
        frames += [page] * 15
    assert [e[1] for e in found(tmp_path / "a.mp4", frames)[0] if e[0] == "cut"] == [15, 30, 45, 60]


def test_quick_pictures_in_a_frame_are_no_stop_motion_and_a_crowd_is(tmp_path):
    steps, page, crowd = np.arange(4, 40, 4), np.full((640, 480), 235, np.uint8), []
    for k in range(10):
        page[:440] = _picture(k, 440, 480)
        street = _picture(99, 640, 480)
        for n, (y, x) in enumerate(((40, 20), (170, 300), (300, 90), (420, 260))):  # people all over it, each somewhere else every time
            street[y + 17 * (k * (n + 1) % 5) :][:110, x + 23 * (k * (n + 2) % 4) :][:, :90] = _picture(7 * n + k, 110, 90)
        crowd.append((page.copy(), street))
    assert _film(tmp_path / "a.mp4", [p for p, _ in crowd for _ in range(4)]).framed(steps)
    assert not _film(tmp_path / "b.mp4", [p for _, p in crowd for _ in range(4)]).framed(steps)


@pytest.mark.parametrize(("things", "most"), ((4, 0), (9, 0.59)))
def test_things_that_wander_over_a_table_before_a_still_wall_are_no_sure_cuts(tmp_path, things, most):
    """Stop motion from a stand: the wall never changes, and sooner or later something has been everywhere on the table. Where nine things hide most of it at any time, it may as well be pictures in a frame."""
    table, rng = view(textured(60)), np.random.default_rng(2)
    table[:200] = 210
    frames = []
    for _ in range(16):
        now = table.copy()
        for n in range(things):
            cv2.ellipse(now, (int(rng.integers(0, now.shape[1])), int(rng.integers(230, now.shape[0] - 20))), (62, 70), 0, 0, 360, 20 + 25 * n, -1)
        frames += [np.clip(now + rng.normal(0, 3, now.shape), 0, 255).astype(np.uint8) for _ in range(5)]
    assert max((e.conf for e in told(tmp_path / "a.mp4", frames).events if e.kind in ("cut", "transition")), default=0) <= most


def test_a_fast_turn_in_one_take_is_no_join_and_a_cut_after_it_is_one(tmp_path):
    there, rng = np.hstack([view(textured(k)) for k in (90, 91, 92)]), np.random.default_rng(5)
    other = view(textured(93))
    wide = other.shape[1]

    def turns(share, speed):
        left, blur = round(share * 1.8 * wide), max(1, round(speed))
        frame = cv2.blur(there, (blur, 1))[:, left : left + wide]
        return np.clip(frame + rng.normal(0, 2, frame.shape), 0, 255).astype(np.uint8)

    path = [t * t * (3 - 2 * t) for t in np.arange(1, 9) / 8]
    turn = [turns(p, (p - q) * 1.8 * wide) for p, q in zip(path, [0, *path])]
    still, after = [turns(0, 1) for _ in range(20)], [turns(1, 1) for _ in range(20)]
    assert [e[0] for e in found(tmp_path / "a.mp4", still + turn + after)[0]] == ["shot"]
    joins = [e[:2] for e in found(tmp_path / "b.mp4", still + turn[:5] + [other] * 20)[0] if e[0] != "shot"]
    assert joins == [("cut", 25)]


@pytest.mark.parametrize("seed", range(4))
def test_a_cut_into_a_picture_that_still_hurries_is_a_cut(tmp_path, seed):
    """The new shot begins in the middle of a fast turn: blurred, and slower with every frame."""
    there, rng = np.hstack([view(textured(k + 10 * seed)) for k in (101, 102, 103)]), np.random.default_rng(seed)
    wide, shown = there.shape[1] // 3, []
    for left, speed in ((0, 200), (185, 170), (330, 120), (415, 50), (440, 1)):
        shown.append(np.clip(cv2.blur(there, (speed, 1))[:, left : left + wide] + rng.normal(0, 2, (there.shape[0], wide)), 0, 255).astype(np.uint8))
    before = view(textured(104 + 10 * seed))
    for frames, cut in (([before] * 20 + shown + [shown[-1]] * 20, 20), ([shown[-1]] * 20 + shown[::-1] + [before] * 20, 25)):
        assert [e[:2] for e in found(tmp_path / f"{cut}.mp4", frames)[0] if e[0] != "shot"] == [("cut", cut)]


def _dives(picture, sizes):
    """The camera goes closer or further so fast that it blurs."""
    return [cv2.GaussianBlur(view(picture, size), (0, 0), 0.1 + 2 * abs(np.log(size / before))) for before, size in zip([sizes[0], *sizes], sizes)]


def test_a_cut_in_the_middle_of_a_fast_move_is_a_cut(tmp_path):
    there, other = (cv2.resize(np.random.default_rng(k).integers(20, 235, (64, 144), np.uint8), (1440, 640), interpolation=cv2.INTER_CUBIC) for k in (140, 141))
    wide = 480
    shown = [cv2.blur(strip, (1 + speed // 2, 1))[:, left : left + wide] for strip, left, speed in ((there, 8, 8), (there, 32, 24), (there, 76, 44), (there, 140, 64), (other, 400, 64), (other, 444, 44), (other, 468, 24), (other, 476, 8))]
    frames = [there[:, :wide]] * 20 + shown + [other[:, 480 : 480 + wide]] * 20
    assert [e[:2] for e in found(tmp_path / "a.mp4", frames)[0] if e[0] != "shot"] == [("cut", 24)]
    one, two = (cv2.resize(np.random.default_rng(k).integers(20, 235, (90, 70), np.uint8), (700, 900), interpolation=cv2.INTER_CUBIC) for k in (142, 143))
    frames = [view(one)] * 20 + _dives(one, (1.03, 1.1, 1.22, 1.4)) + _dives(two, (1.45, 1.25, 1.12, 1.04, 1)) + [view(two)] * 20
    assert [e[:2] for e in found(tmp_path / "b.mp4", frames)[0] if e[0] != "shot"] == [("cut", 24)]


def test_a_fast_zoom_in_one_picture_is_no_join(tmp_path):
    drawn = textured(95)
    frames = [view(drawn, 2.8)] * 20 + _dives(drawn, (2.5, 2, 1.6, 1.35, 1.18, 1.08, 1.02, 1)) + [view(drawn)] * 20
    assert [e[0] for e in found(tmp_path / "a.mp4", frames)[0]] == ["shot"]


def test_a_cut_says_whether_its_step_stands_alone(tmp_path):
    a, b, c = (view(textured(k)) for k in (170, 171, 172))
    hand = [cv2.warpAffine(c, np.float32([[1, 0, 14 * (-1) ** k], [0, 1, 11 * (-1) ** (k // 2)]]), c.shape[::-1], borderMode=cv2.BORDER_REFLECT) for k in range(24)]
    cuts = {round(e.start / 1000 * 30): e.data.get("alone") for e in told(tmp_path / "a.mp4", [a] * 3 + [b] * 17 + [a] * 20 + hand).events if e.kind == "cut"}
    assert cuts[20] is True  # the next cut is far
    assert cuts[40] is False  # much goes on beside it
    assert cuts[3] is None  # too close to the beginning to say


def test_cuts_that_bring_hardly_anything_new_do_not_vouch_for_each_other(tmp_path, monkeypatch):
    a, b, c = (view(textured(k)) for k in (190, 191, 192))
    for new, alone in ((0.9, True), (0.05, False)):
        monkeypatch.setattr(shots, "witnessed", lambda scan, cuts, *_, new=new: {t: (conf, data | {"new": new}) for t, (conf, data) in cuts.items()})
        assert [e.data["alone"] for e in told(tmp_path / f"{new}.mp4", [a] * 20 + [b] * 4 + [c] * 20).events if e.kind == "cut"] == [alone] * 2


def test_every_cut_of_a_quick_montage_is_found(tmp_path):
    frames = [_picture(k + 40, 640, 480) for k in range(14) for _ in range(3)]
    assert [e[1] for e in found(tmp_path / "a.mp4", [frames[0]] * 20 + frames + [frames[-1]] * 20, 60)[0] if e[0] == "cut"] == list(range(23, 62, 3))


def test_cuts_beside_a_cut_are_no_picture_that_goes_on(tmp_path):
    frame, frames = np.zeros((640, 480), np.uint8), []
    for k in range(16):  # the upper and the lower half are exchanged in turn, every other frame
        frame[slice(0, 290) if k % 2 else slice(290, 640)] = _picture(k, 290 if k % 2 else 350, 480)
        frames += [frame.copy()] * 2
    film = _film(tmp_path / "a.mp4", frames)
    assert not any(film.goes_on_beside(t) for t in range(6, 28, 2))
    under = textured(90)
    over = [view(under, 1.2, dx=1.2 * k - 40) for k in range(30)]
    for k, picture in enumerate(over):
        picture[330:600, 30:450] = _picture(k // 15, 270, 420)
    assert _film(tmp_path / "b.mp4", over).goes_on_beside(15)


def test_frames_taken_out_before_a_still_camera_are_a_jump_cut_and_quick_hands_are_none(tmp_path):
    """Somebody talks in a room that stays just as it is. Suddenly head, arms and body are somewhere else."""
    room, rng = view(textured(70)), np.random.default_rng(4)
    looks = [[cv2.GaussianBlur(view(textured(80 + n), 1 + 0.06 * place), (0, 0), 9) for n in range(2)] for place in range(2)]

    def talks(k, place=0):
        frame = room.copy()
        for n, (x, y, w, h) in enumerate(((150, 150, 180, 160), (60, 320, 360, 260))):
            left, top = x + round(9 * np.sin(k / 5 + n)) + 22 * place * (1 - 2 * n), y + round(6 * np.cos(k / 4)) + 16 * place
            frame[top : top + h, left : left + w] = looks[place][n][y : y + h, x : x + w]
        return np.clip(frame + rng.normal(0, 2, frame.shape), 0, 255).astype(np.uint8)

    (cut,) = [e for e in found(tmp_path / "a.mp4", [talks(k) for k in range(25)] + [talks(k, 1) for k in range(25, 50)])[0] if e[0] == "cut"]
    assert cut[1] == 25 and cut[3]["jump_cut"]
    events, gaps = found(tmp_path / "b.mp4", [talks(k + 3 * (20 < k < 26) * (k - 20) / 2) for k in range(50)])
    assert not [e for e in events if e[0] == "cut"] and "may be a cut" not in gaps


def test_a_cut_amid_quick_action_is_found(tmp_path):
    def action(seed, k):
        frame = view(textured(seed), dx=8 * k - 80)
        for n, x in enumerate(range(0, 480, 160)):  # smoke, spray, a crowd: most of the picture is new in every frame
            frame[80:600, x : x + 92] = view(textured(seed + 5), dy=60 * (k % 5) - 120 + 50 * n)[80:600, x : x + 92]
        return frame

    events, _ = found(tmp_path / "a.mp4", [action(60, k) for k in range(20)] + [action(66, k) for k in range(20)])
    assert [e[1] for e in events if e[0] == "cut"] == [20]


def test_a_film_that_rises_out_of_black_begins_with_its_first_shot(tmp_path):
    picture = view(textured(70))
    events, _ = found(tmp_path / "a.mp4", [(picture * min(k / 20, 1)).astype(np.uint8) for k in range(50)])
    assert [e[:3] for e in events if e[0] == "shot"] == [("shot", 0, 50)]


def test_bright_pictures_shown_quickly_between_dark_ones_are_cuts_and_no_flash(tmp_path):
    night, street, beach = textured(150), view(textured(151)), view(textured(152))
    dark = lambda dx: (view(night, 1.3, dx=dx) * 0.25).astype(np.uint8)
    bright = [np.clip(picture * 0.8 + 70, 0, 255).astype(np.uint8) for picture in (street, beach)]
    events, _ = found(tmp_path / "a.mp4", [dark(0)] * 20 + [bright[0]] * 3 + [bright[1]] * 3 + [bright[0]] * 3 + [dark(70)] * 20)
    assert [e[:2] for e in events if e[0] != "shot"] == [("cut", 20), ("cut", 23), ("cut", 26), ("cut", 29)]


def test_lamps_that_go_by_are_no_flashes_but_a_light_over_everything_is(tmp_path):
    street, rng = textured(31), np.random.default_rng(2)
    light = np.repeat(rng.uniform(0.7, 1.25, 45), 2)  # it goes up and down all the time
    ride = [np.uint8(np.clip(view(street, 1.3, dx=2 * k).astype(np.float32) * light[k], 0, 255)) for k in range(90)]
    assert not [e for e in found(tmp_path / "a.mp4", ride)[0] if e[0] == "flash"]
    lit = [view(street, 1.3, dx=2 * k) for k in range(60)]
    lit[30:32] = [np.uint8(np.clip(f.astype(np.float32) * 1.9 + 90, 0, 255)) for f in lit[30:32]]
    assert [e[1:3] for e in found(tmp_path / "b.mp4", lit)[0] if e[0] == "flash"] == [(30, 32)]


def test_a_flash_of_red_is_a_flash_though_it_is_no_brighter(tmp_path):
    picture = np.dstack([view(textured(80))] * 3)
    red = cv2.addWeighted(picture, 0.45, np.full_like(picture, (210, 20, 30)), 0.55, 0)
    with av.open(str(tmp_path / "a.mp4"), "w") as box:
        stream = box.add_stream("libx264", rate=60, options={"crf": "18", "threads": "30"})
        stream.width, stream.height, stream.pix_fmt = 480, 640, "yuv420p"
        for k in range(60):
            box.mux(stream.encode(av.VideoFrame.from_ndarray(red if 30 <= k < 33 else picture, format="rgb24")))
        box.mux(stream.encode())
    media = Media(tmp_path / "a.mp4")
    job = SimpleNamespace(scan=Scan(media), media=media, events=[], absent=[])
    shots.run(job)
    (flash,) = [e for e in job.events if e.kind == "flash"]
    assert flash.data["colour"] == "red" and (flash.start, flash.end) == pytest.approx((500, 550), abs=1)
    assert not [e for e in job.events if e.kind in ("cut", "transition")]


def test_one_odd_frame_and_a_caption_that_changes_are_no_cuts(tmp_path):
    def scene(k, words):
        frame = view(textured(90), 1.2, dx=1.2 * k - 40)
        frame[330:600, 30:450] = np.where(cv2.resize(textured(words)[:120, :200], (420, 270)) > 125, 235, frame[330:600, 30:450])
        return frame

    flare = cv2.addWeighted(view(textured(93)), 0.77, view(textured(90), 1.2, dx=24.8), 0.33, 10)
    events, _ = found(tmp_path / "a.mp4", [scene(k, 91) for k in range(24)] + [scene(k, 92) for k in range(24, 40)] + [view(textured(90), 1.2, dx=1.2 * k - 40) for k in range(40, 54)] + [flare] + [view(textured(90), 1.2, dx=1.2 * k - 40) for k in range(55, 75)])
    assert not [e for e in events if e[0] in ("cut", "transition")]


def test_a_title_left_standing_on_black_is_a_shot_of_its_own(tmp_path):
    title = np.zeros((640, 480), np.uint8)
    cv2.putText(title, "THE END", (90, 330), cv2.FONT_HERSHEY_DUPLEX, 2, 230, 4)
    picture = view(textured(95))
    mix = [cv2.addWeighted(picture, 1 - k / 13, title, k / 13, 0) for k in range(1, 13)]
    events, _ = found(tmp_path / "a.mp4", [picture] * 25 + mix + [title] * 40)
    ((start, end, data),) = [e[1:] for e in events if e[0] == "transition"]
    assert data["type"] == "fade_out" and [e[1:3] for e in events if e[0] == "shot"] == [(0, end), (end, 77)]


def test_two_pictures_are_two_shots(tmp_path):
    events, _ = found(tmp_path / "a.mp4", [view(textured(1)), view(textured(2))])
    assert [e[:2] for e in events if e[0] != "shot"] == [("cut", 1)] and len([e for e in events if e[0] == "shot"]) == 2


def test_a_cut_between_pages_on_which_things_still_fade_in_is_found(tmp_path):
    one, two = [(40, 60, 180, 90), (60, 300, 90, 200)], [(270, 80, 150, 60), (250, 240, 180, 50), (300, 380, 80, 160), (40, 540, 160, 50)]
    pages = [np.full((640, 480), 245, np.uint8) for _ in range(80)]
    for k, sheet in enumerate(pages):
        for x, y, w, h in one if k < 15 else two:
            sheet[y : y + h, x : x + w] = 245 - 200 * np.clip((k - 5) / 40, 0, 1)
    events, _ = found(tmp_path / "a.mp4", pages)
    assert [e[:2] for e in events if e[0] != "shot"] == [("cut", 15)]


def test_a_shot_has_the_colours_a_viewer_names_without_the_bars(tmp_path):
    def told(*fields, bar=0):
        """Names for a picture of flat fields, each (share of its height, red, green, blue)."""
        rows = [np.tile(np.array(rgb, np.uint8), (round(share * 60), 96, 1)) for share, *rgb in fields]
        for row in rows:
            row[:, ::12] = np.minimum(row[:, ::12], 240) + 12  # no row of a picture is quite plain
        picture = np.concatenate([np.zeros((bar, 96, 3), np.uint8), *rows, np.zeros((bar, 96, 3), np.uint8)])
        yuv = cv2.cvtColor(picture, cv2.COLOR_RGB2YUV)
        film = SimpleNamespace(scan=SimpleNamespace(luma=np.stack([yuv[..., 0]] * 9), chroma=np.stack([yuv[::2, ::2, 1:]] * 9)))
        return [colour(c) for c in shots.Film.colours(film, np.arange(9))]

    sand, sky = (0.5, 230, 170, 60), (0.5, 120, 170, 220)
    assert told(sand, sky, bar=30) == told(sand, sky) == ["orange", "blue"]
    assert told((0.6, 8, 8, 10), (0.4, 240, 150, 60)) == ["orange", "black"]  # a low sun behind dark houses
    assert told((0.8, 30, 42, 26), (0.2, 90, 92, 96)) == ["dark green"]  # a wood from above


def test_a_page_that_is_emptied_and_filled_again_is_two_scenes(tmp_path):
    first, second, bare = page((60, 120, 300, 103), (120, 440, 150, 104)), page((200, 300, 240, 105)), page()
    gone = [cv2.addWeighted(first, 1 - k / 9, bare, k / 9, 0) for k in range(1, 9)]
    comes = [cv2.addWeighted(bare, 1 - k / 9, second, k / 9, 0) for k in range(1, 9)]
    events, _ = found(tmp_path / "a.mp4", [first] * 30 + gone + [bare] * 8 + comes + [second] * 30)
    assert [e[3]["type"] for e in events if e[0] == "transition"] == ["fade_out"] and len([e for e in events if e[0] == "shot"]) == 2


def test_black_is_no_view_to_come_back_to(tmp_path):
    a, black = view(textured(106)), np.full((640, 480), 6, np.uint8)
    events, _ = found(tmp_path / "a.mp4", [black] * 20 + [a] * 20 + [black] * 20)
    views = [e[3]["setup"] for e in events if e[0] == "shot"]
    assert len(views) == len(set(views)) == 3


def test_slides_that_stand_for_seconds_are_shots_though_each_is_one_frame(tmp_path):
    slides = [page((60, 120, 300, 110)), 255 - page((60, 110, 300, 111)), view(textured(112)), view(textured(113)), page((200, 300, 240, 114))]
    events = []
    for n, rate in enumerate((Fraction(1, 3), Fraction(1, 40))):
        media = save(tmp_path / f"{n}.mp4", slides, rate)
        job = SimpleNamespace(scan=Scan(media), media=media, events=[], absent=[])
        shots.run(job)
        events.append([(e.kind, round(e.start / media.frame_ms)) for e in job.events if e.kind not in ("shot", "gap")])
        assert not any("insert" in e.data for e in job.events)
    assert events == [[("cut", k) for k in range(1, 5)]] * 2


def test_a_fade_out_of_white_says_so_and_one_out_of_black_does_not(tmp_path):
    a, white, black = view(textured(121)), np.full((640, 480), 250, np.uint8), np.full((640, 480), 4, np.uint8)
    for n, (bare, colour) in enumerate(((white, "white"), (black, None))):
        frames = [bare] * 15 + [cv2.addWeighted(a, k / 15, bare, 1 - k / 15, 0) for k in range(1, 15)] + [a] * 20
        (fade,) = [e for e in found(tmp_path / f"{n}.mp4", frames)[0] if e[0] == "transition"]
        assert fade[3]["type"] == "fade_in" and fade[3].get("colour") == colour


def test_a_cut_through_a_light_leak_says_so_and_an_ordinary_one_does_not(tmp_path):
    a, b = (np.clip(view(textured(k)).astype(int) - 30, 0, 255) for k in (101, 102))
    leak = np.clip(np.linspace(1.4, 0.2, 480), 0, 1)[None, :]

    def lit(picture, much):
        return np.clip(picture + 90 * much * leak, 0, 255).astype(np.uint8)

    frames = [lit(a, 0)] * 40 + [lit(a, 1)] * 6 + [lit(b, 0.9)] * 4 + [lit(b, 0)] * 40 + [lit(a, 0)] * 30
    one, two = [e for e in found(tmp_path / "a.mp4", frames)[0] if e[0] == "cut"]
    assert one[1] == 46 and one[3]["light"] == pytest.approx([1333, 1667], abs=40) and one[3]["colour"] == "white"
    assert two[1] == 90 and "light" not in two[3]


def test_a_shot_with_one_thin_line_has_colours():
    for row in (20, 21):
        luma = np.zeros((5, 54, 96), np.uint8)
        luma[:, row, 10:60] = 200
        film = SimpleNamespace(scan=SimpleNamespace(luma=luma, chroma=np.full((5, 27, 48, 2), 128, np.uint8)))
        assert shots.Film.colours(film, np.arange(5))


@pytest.mark.parametrize("fps", [1, 2])
def test_a_moving_view_at_few_pictures_a_second_is_one_shot_and_a_row_of_photos_is_not(tmp_path, fps):
    def ride(k):  # far things hardly move, near ones are others every time
        road = view(textured(200 + k))
        road[:260] = view(textured(199), dx=3 * k)[:260]
        return road

    cuts = lambda name, pictures: [e[1] for e in found(tmp_path / name, pictures, fps)[0] if e[0] == "cut"]
    assert cuts("a.mp4", [ride(k) for k in range(12)]) == []
    assert cuts("b.mp4", [view(textured(220 + k)) for k in range(8)]) == list(range(1, 8))


def test_three_cuts_in_a_row_of_which_the_last_picture_stands():
    film = SimpleNamespace(n=8, frame_ms=33.3, scan=SimpleNamespace(diff=np.ones(8)), rests=np.arange(8) == 5, alien=np.full(8, 0.7), jump=np.full(8, 0.7), unlike=lambda a, b: np.zeros(1), same=lambda a, b: False)
    assert shots.Film.settled(film, {t: (0.8, {}) for t in (3, 4, 5)}) == {5: (0.8, {})}


def test_a_cut_under_burnt_film_says_so_and_one_into_a_bright_sky_does_not(tmp_path):
    a, b = (np.clip(view(textured(k)).astype(int) * 0.7, 0, 200).astype(np.uint8) for k in (131, 132))
    sky = b.copy()
    sky[:200] = 255

    def burnt(picture, k):
        out = picture.copy()
        cv2.ellipse(out, (120 + 60 * (k % 4), 200 + 70 * (k % 3)), (90, 60), 30 * k, 0, 360, 255, 48)
        return out

    frames = [a] * 50 + [burnt(a, k) for k in range(8)] + [burnt(b, k) for k in range(5)] + [b] * 60
    (cut,) = [e for e in found(tmp_path / "a.mp4", frames)[0] if e[0] == "cut"]
    assert cut[1] == 58 and cut[3]["light"] == pytest.approx([1667, 2100], abs=70)
    (cut,) = [e for e in found(tmp_path / "b.mp4", [a] * 50 + [sky] * 20 + [b] * 50)[0] if e[0] == "cut" and e[1] == 50]
    assert "light" not in cut[3]


def test_a_page_with_other_words_is_no_view_to_come_back_to_and_the_same_page_is(tmp_path):
    def slide(words):
        out = np.full((640, 480), 245, np.uint8)
        for row, word in enumerate(words):
            cv2.putText(out, word, (60, 200 + 80 * row), cv2.FONT_HERSHEY_DUPLEX, 1.8, 20, 4)
        return out

    one, other, between = slide(["Topic 1", "first point"]), slide(["Topic 3", "third point"]), view(textured(141))
    for last, views in ((one, [1, 2, 1]), (other, [1, 2, 3])):
        events, _ = found(tmp_path / f"{len(set(views))}.mp4", [one] * 20 + [between] * 20 + [last] * 20)
        assert [e[3]["setup"] for e in events if e[0] == "shot"] == views
