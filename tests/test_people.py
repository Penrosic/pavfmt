import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pavfmt import models, people
from pavfmt.core import Event
from pavfmt.people import Face, _describe, _joined, _moments, _name, _near, _passing, _size


def face(x, y, size, mark=None) -> Face:
    row = np.array([x, y, size * 0.8, size, *[0.0] * 10, 0.9])
    return Face([row, row], [] if mark is None else [np.array(mark, float)])


def test_the_models_open_in_the_folder_of_a_user_with_an_umlaut(tmp_path, monkeypatch):
    home, real = tmp_path / "Jörg 小明", models.fetch
    home.mkdir()
    monkeypatch.setattr(models, "fetch", lambda *model: Path(shutil.copy(real(*model), home)))
    assert people.find_faces() and people.tell_faces() and len(list(home.iterdir())) == 2


def test_the_same_face_moves_a_little_between_frames():
    a, b, c = (face(*at).rows[0] for at in ((100, 100, 80), (120, 110, 84), (400, 100, 80)))
    assert _near(a, b) and not _near(a, c)


def test_a_turned_face_counts_when_it_stays_and_a_single_doubtful_hit_does_not():
    row = lambda score: np.array([0, 0, 40, 50, *[0.0] * 10, score])
    stays = lambda tries, *scores: Face([row(s) for s in scores]).stays(tries)
    assert stays(8, 0.75, 0.72, 0.78, 0.71) and stays(1, 0.9)
    assert not stays(1, 0.78) and not stays(8, 0.75, 0.75)


def test_one_person_keeps_a_number_across_shots_and_two_in_a_shot_differ():
    one, two = [1, 0.1, 0], [0, 1, 0.1]
    shots = [[face(0, 0, 50, one)], [face(0, 0, 50, two)], [face(0, 0, 50, one), face(200, 0, 50, one)]]
    _name(shots)
    assert [[f.person for f in faces] for faces in shots][:2] == [[1], [2]]
    assert sorted(f.person for f in shots[2]) == [1, 3]


def test_size_ignores_the_bars_of_a_letterboxed_clip():
    shot = Event("picture", "shot", 0, 1000)
    _describe(shot, [face(400, 700, 380)], np.array([0, 340, 1080, 1580]), 1)
    assert (shot.data["faces"], shot.data["size"]) == (1, "medium close-up")
    assert shot.data["people"][0]["where"] == "centre"
    empty = Event("picture", "shot", 0, 1000)
    _describe(empty, [], np.array([0, 0, 1080, 1920]), 1)
    assert empty.data == {"faces": 0}


def test_size_is_where_the_lower_edge_cuts_the_body_in_a_tall_and_in_a_wide_picture():
    said = lambda box, picture: _size(np.array(box, float), np.array(picture))
    for picture in ([0, 0, 1920, 1080], [0, 0, 608, 1080]):
        at = {below: said([300, 540 / (below + 0.5), 80, 1080 / (below + 0.5)], picture) for below in (1.4, 2.6, 4, 6.5, 9)}  # half a face of room above
        assert list(at.values()) == ["close-up", "medium close-up", "medium shot", "medium long shot", "long shot"]
        assert said([200, -60, 800, 1200], picture) == "extreme close-up" and said([200, 20, 800, 1000], picture) == "close-up"
        assert said([300, 500, 12, 15], picture) == "extreme long shot"


def test_no_size_is_told_when_the_picture_is_not_about_the_person():
    screen = np.array([0, 0, 1920, 1080])
    assert _size(np.array([60, 800, 80, 100.0]), screen) is None  # a face in the corner of a screen
    assert _size(np.array([900, 540, 80, 120.0]), screen) is None  # a small drawn figure with a large head
    shot = Event("picture", "shot", 0, 1000)
    _describe(shot, [face(60, 800, 100)], screen, 1)
    assert shot.data["faces"] == 1 and "size" not in shot.data


def piece(looks, mark, x=100, size=60, score=0.9) -> Face:
    return Face([np.array([x, 100, size * 0.8, size, *[0.0] * 10, score])] * len(looks), [np.array(mark, float)], looks=list(looks))


def test_a_long_shot_is_looked_at_once_a_second_and_a_very_long_one_within_bounds():
    job = SimpleNamespace(media=SimpleNamespace(times=np.arange(0, 4_000_000, 40.0)))
    looks = lambda seconds, gap: len(_moments(job, Event("picture", "shot", 0, seconds * 1000), gap))
    assert (looks(0.3, 1000), looks(8, 1000), looks(34, 1000), looks(3600, 15_000)) == (1, 8, 34, 240)


def test_somebody_who_walks_on_between_two_looks_stays_one_person():
    one, two = [1, 0.1, 0], [0, 1, 0.1]
    faces = _joined([piece([0, 1], one), piece([0, 1, 2, 3], two, 300), piece([3, 4], one, 500), piece([2, 3], two, 700)])
    assert sorted(f.looks for f in faces) == [[0, 1, 2, 3], [0, 1, 3, 4], [2, 3]]  # the last is there together with its like


def test_passers_by_are_told_when_more_than_one_look_shows_them():
    times, picture = [500.0, 1500.0, 2500.0], np.array([0, 0, 640, 360])
    crowd = [piece([0], [1, 0]), piece([1], [0, 1], 20, 90), piece([1], [1, 1], 400)]
    assert _passing(crowd, times, picture) == {"most": 2, "largest": 1500.0, "where": "left"}
    assert _passing(crowd[:1], times, picture) == {} == _passing([piece([0, 1], [1, 0], score=0.75)], times, picture)


def test_pieces_of_a_long_walk_are_joined_quickly_and_to_the_right_people():
    rng, who = np.random.default_rng(0), np.eye(3, 128)
    faces = [piece([k], who[p] + rng.normal(0, 0.03, 128), 100 + 200 * p) for k in range(60) for p in range(3)]
    begun = time.process_time()
    found = _joined(faces)
    assert time.process_time() - begun < 2
    assert [f.looks for f in found] == [list(range(60))] * 3 and [int(np.argmax(np.sum(f.marks, 0))) for f in found] == [0, 1, 2]
