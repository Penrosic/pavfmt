import numpy as np

from pavfmt.core import Event
from pavfmt.people import Face, _describe, _name, _near


def face(x, y, size, mark=None) -> Face:
    row = np.array([x, y, size * 0.8, size, *[0.0] * 10, 0.9])
    return Face([row, row], [] if mark is None else [np.array(mark, float)])


def test_the_same_face_moves_a_little_between_frames():
    a, b, c = (face(*at).rows[0] for at in ((100, 100, 80), (120, 110, 84), (400, 100, 80)))
    assert _near(a, b) and not _near(a, c)


def test_one_person_keeps_a_number_across_shots_and_two_in_a_shot_differ():
    one, two = [1, 0.1, 0], [0, 1, 0.1]
    shots = [[face(0, 0, 50, one)], [face(0, 0, 50, two)], [face(0, 0, 50, one), face(200, 0, 50, one)]]
    _name(shots)
    assert [[f.person for f in faces] for faces in shots][:2] == [[1], [2]]
    assert sorted(f.person for f in shots[2]) == [1, 3]


def test_size_ignores_the_bars_of_a_letterboxed_clip():
    shot = Event("picture", "shot", 0, 1000)
    _describe(shot, [face(400, 700, 380)], np.array([0, 340, 1080, 1580]), 1)
    assert (shot.data["faces"], shot.data["size"]) == (1, "close")
    assert shot.data["people"][0]["where"] == "centre"
    empty = Event("picture", "shot", 0, 1000)
    _describe(empty, [], np.array([0, 0, 1080, 1920]), 1)
    assert empty.data == {"faces": 0}
