from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pavfmt.hangs import hangs

WALL = cv2.resize(np.random.default_rng(0).integers(0, 255, (18, 120), np.uint8), (1800, 270), interpolation=cv2.INTER_CUBIC)
SHOT = [{"start": 0, "end": 1e9, "data": {"setup": 1}}]


def film(draw, seconds: float = 2, fps: int = 60, times=None) -> SimpleNamespace:
    """What a scan holds of a made film: draw(t) is the picture at t seconds."""
    ms = np.arange(round(seconds * fps)) * 1000 / fps if times is None else np.array(times)
    luma = np.stack([draw(t / 1000) for t in ms])
    gap = np.abs(np.diff(luma.astype(np.int16), axis=0, prepend=luma[:1])).astype(np.uint8)
    change = np.array([cv2.resize(g.astype(np.float32), (g.shape[1] // 15, 18), interpolation=cv2.INTER_AREA).max() for g in gap])

    def window(start, end):
        a, b = np.searchsorted(ms, [start - 0.01, end - 0.01])
        return np.arange(a, b), ms[a:b], luma[a:b], 1

    return SimpleNamespace(ms=ms, diff=gap.mean((1, 2)), change=change, repeat=change < 0.5, window=window, media=SimpleNamespace(frame_ms=1000 / fps))


def wall(x: float) -> np.ndarray:
    """The view of a long wall from x on."""
    return cv2.warpAffine(WALL, np.float32([[1, 0, -x], [0, 1, 0]]), (480, 270))


def card(*spots: tuple[float, float]) -> np.ndarray:
    page = np.full((270, 480), 240, np.uint8)
    for x, y in spots:
        page = cv2.warpAffine(WALL[:60, 200:300], np.float32([[1, 0, x], [0, 1, y]]), (480, 270), page, borderMode=cv2.BORDER_TRANSPARENT)
    return page


def held(t: float, at: float, long: float) -> float:
    return at if at <= t < at + long else t


@pytest.mark.parametrize("long", [0.05, 0.1, 0.15, 0.3])
def test_a_hang_is_told_to_the_frame_with_its_length_and_how_it_goes_on(long):
    lost = hangs(film(lambda t: wall(200 * held(t, 1, long))), SHOT)
    assert [(round(ms), how) for ms, _, how in lost] == [(1000, "ahead")] and abs(lost[0][1] - 1000 * long) < 17
    late = hangs(film(lambda t: card((200 * (min(t, 1) + max(0, t - 1 - long)), 100))), SHOT)
    assert [(round(ms), how) for ms, _, how in late] == [(1000, "same")] and abs(late[0][1] - 1000 * long) < 34


def test_a_picture_held_between_flashes_is_flicker_and_no_hang():
    flickers, far = [{"start": 1000 + 17 * held, "end": 1040 + 17 * held} for held in (-3, 6)], [{"start": 200, "end": 240}]
    for flashes, lost in ((flickers[:1], []), (flickers[1:], []), (far, [1000])):
        assert [round(ms) for ms, *_ in hangs(film(lambda t: wall(200 * held(t, 1, 0.1))), SHOT, flashes)] == lost


def test_a_hang_in_a_file_that_leaves_the_frames_out():
    times = [t for t in np.arange(120) * 1000 / 60 if not 1001 < t < 1149]
    assert [ms for ms, *_ in hangs(film(lambda t: wall(200 * t), times=times), SHOT)] == [1000]


@pytest.mark.parametrize(
    "draw",
    [
        lambda t: wall(200 * t),
        lambda t: wall(200 * np.floor(t * 24 + 1e-6) / 24),  # film in a file with more frames
        lambda t: wall(200 * np.floor(t * 12 + 1e-6) / 12),  # drawn on twos
        lambda t: card((200 - 120 * np.cos(np.pi * min(t, 1)) + 60 * (1 - np.cos(np.pi * np.clip(t - 1.2, 0, 1))), 100)),  # eases to rest, and on again
        lambda t: card((200 * (min(t, 0.9) - max(0, t - 1.1)), 100)),  # there and back
        lambda t: card((200 * min(t, 0.9), 20), (200 * np.clip(t - 1.1, 0, 1), 190)),  # one stops, another one starts
        lambda t: card((200 * (min(t, 0.5) if t < 0.9 else np.clip(t - 1.2, 0, 1)), 100)),  # it is put back to where it began, and starts anew
        lambda t: np.uint8(120 + 100 * min(t, 0.9) - 100 * max(0, t - 1.1)) * np.ones((270, 480), np.uint8),  # a light goes up, and down
    ],
)
def test_what_rests_on_purpose_is_no_hang(draw):
    assert hangs(film(draw), SHOT) == []


def test_people_on_film_who_are_further_on_after_it():
    def crowd(t: float) -> np.ndarray:  # each part of the picture goes its own way
        ways = np.random.default_rng(1).uniform(-1, 1, (24, 2))
        tiles = [WALL[90 + round(20 * b * np.sin(9 * t + k)) :][:67, 300 + 40 * k + round(20 * a * np.sin(7 * t)) :][:, :80] for k, (a, b) in enumerate(ways)]
        return np.vstack([np.hstack(tiles[k : k + 6]) for k in range(0, 24, 6)])

    assert hangs(film(crowd, fps=30), SHOT) == []
    stops = film(lambda t: crowd(held(t, 1, 0.4)), fps=30)
    assert [(ms, how) for ms, _, how in hangs(stops, SHOT)] == [(1000, "ahead")]
    parted = lambda *views: [{"start": a, "end": b, "data": {"setup": n}} for a, b, n in zip((0, 1400), (1400, 2000), views)]
    assert len(hangs(stops, parted(1, 1))) == 1 and hangs(stops, parted(1, 2)) == []  # the same view after the leap, or another one


def grainy(t: float) -> np.ndarray:
    """Somebody filmed who hardly moves: every picture has its own grain."""
    noise = np.random.default_rng(round(t * 1000)).normal(0, 3, (270, 480))
    return np.clip(wall(300 + 6 * np.sin(5 * t)) + noise, 0, 255).astype(np.uint8)


def test_a_standstill_in_living_footage_is_a_hang_and_one_picture_shown_twice_is_none():
    assert hangs(film(lambda t: grainy(held(t, 1, 0.05)), 3, fps=30), SHOT) == []
    told = hangs(film(lambda t: grainy(held(t, 1, 0.3)), 3, fps=30), SHOT)
    assert [round(ms) for ms, *_ in told] == [1000] and abs(told[0][1] - 300) < 40


def test_a_calm_moment_between_two_key_frames_is_no_hang():
    """A film that is stored sparingly: the picture sharpens all at once every sixth frame, and hardly anything changes between."""
    made = film(lambda t: wall(200 * t), 3, fps=30)
    made.diff = np.array([2.1 if k % 6 == 0 else 0.6 for k in range(90)])
    made.change = made.diff * 8
    made.repeat = np.zeros(90, bool)
    made.diff[44:47], made.repeat[44:47], made.diff[47] = 0.5, True, 2.4
    assert hangs(made, SHOT) == []
