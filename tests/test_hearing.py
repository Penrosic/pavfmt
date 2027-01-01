import tracemalloc
from types import SimpleNamespace

import cv2
import numpy as np

from pavfmt import hearing

LINE = np.random.default_rng(5).normal(size=60)


def around(line: np.ndarray, before: int, after: int, mode: str) -> list[np.ndarray]:
    wide = np.pad(line, (before, after), mode)
    return [wide[i : i + before + after + 1] for i in range(len(line))]


def test_the_highest_the_mean_and_the_middle_of_the_neighbours():
    assert hearing.highest_near(LINE, 5).tolist() == [x.max() for x in around(LINE, 2, 2, "symmetric")]
    assert hearing.highest_near(LINE, 9, before=6).tolist() == [x.max() for x in around(LINE, 6, 2, "symmetric")]
    rows = LINE.reshape(6, 10)
    assert hearing.highest_near(rows, 3, axis=1).tolist() == [[x.max() for x in around(row, 1, 1, "symmetric")] for row in rows]
    assert hearing.highest_near(rows, 3).tolist() == hearing.highest_near(rows.T, 3, axis=1).T.tolist()
    assert np.allclose(hearing.mean_near(LINE, 8), [x.mean() for x in around(LINE, 4, 3, "symmetric")])
    assert np.allclose(hearing.mean_near(LINE, 7, cv2.BORDER_CONSTANT), [x.mean() for x in around(LINE, 3, 3, "constant")])
    assert hearing.rank_near(LINE, 32, 40, "edge", every=5).tolist() == [np.sort(x)[32] for x in around(LINE, 20, 19, "edge")][::5]


def test_only_short_breaks_between_two_stretches_are_bridged():
    mask = np.array([0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0], bool)
    assert hearing.bridged(mask, 2).tolist() == [False, False, True, True, True, True, True, False, False, False, True, False]
    assert not hearing.bridged(np.zeros(9, bool), 4).any()


def test_the_true_peak_is_the_same_in_pieces_and_as_a_whole(monkeypatch):
    monkeypatch.setattr(hearing, "RATE", 100)  # pieces of 3000 samples
    sound = np.random.default_rng(2).normal(size=7000).astype(np.float32)
    sound[2996:3004] = (5, -9, 9, 9, -9, -9, 9, -5)  # highest between two samples where two pieces meet
    whole = np.abs(hearing.resample(sound, 4, 1))
    assert hearing.true_peak(sound) == whole.max() > 9 and abs(int(whole.argmax()) - 12000) < 20


def test_a_long_sound_is_not_copied_to_be_named(monkeypatch):
    monkeypatch.setattr(hearing, "name_sounds", lambda clips: np.array([len(c) for c in clips]))
    job = SimpleNamespace(mono16=np.zeros(600 * 16000, np.float32))
    tracemalloc.start()
    starts, sizes = hearing.over_time(job)
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert set(sizes) == {48000} and len(sizes) == len(starts) == 200 and most < 2e6
    assert hearing.over_time(SimpleNamespace(mono16=np.zeros(16000)))[1].tolist() == [48000]
