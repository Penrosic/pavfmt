"""The page of signs: what goes on it, what stands together, and what it costs."""

import numpy as np
import pytest

from pavfmt import brief
from pavfmt.signs import LINE, MOST, WIDE, Sign, board, cut, signs


def text(start, end, box, words="KETTLE", conf=0.99, role="title", height=None, **data) -> dict:
    return {"id": f"{words}{start}{box[1]}", "track": "text", "kind": "text", "start": start, "end": end, "conf": conf, "data": {"text": words, "box": list(box), "height": height or box[3], "role": role} | data}


def chosen(*events) -> list[Sign]:
    return signs({"events": list(events)}, 0, 10_000, 0.25)


def test_only_what_is_small_or_doubtful_goes_on_the_page():
    large, small, doubtful = text(0, 5000, (100, 100, 400, 60)), text(0, 5000, (100, 300, 200, 20)), text(0, 5000, (700, 600, 400, 60), "BLUE", 0.8)
    said = text(0, 5000, (100, 650, 300, 20), role="caption")
    assert [s.text for s in chosen(large, small, doubtful, said)] == ["KETTLE", "BLUE"]
    assert chosen(large, said) == [] and len(chosen(said | {"conf": 0.9})) == 1


def test_lines_that_stand_together_are_one_sign_with_the_large_line_over_them():
    shop, street, far = text(0, 4000, (100, 100, 300, 20)), text(1000, 5000, (100, 125, 200, 20)), text(0, 9000, (900, 600, 100, 20))
    one, other = chosen(shop, street, far)
    assert one.box == (93, 93, 407, 152) and (one.start, one.end, one.ms) == (0, 5000, 1000)  # a third of a line around it
    assert other.box == (893, 593, 1007, 627)
    heading = text(0, 5000, (100, 92, 300, 32), height=46)  # large enough to be read on the pages, but a part of the sign
    assert chosen(heading, text(0, 5000, (100, 130, 200, 30)))[0].box[1] < 92


def test_print_in_the_scene_is_cut_from_the_frame_it_was_read_in():
    shirt, bag = text(1000, 4000, (100, 100, 200, 20), role="scene", best=3200), text(1000, 4000, (100, 125, 200, 20), role="scene", best=1400)
    assert [(s.ms, s.box) for s in chosen(shirt, bag)] == [(1400, (50, 101, 350, 169)), (3200, (50, 76, 350, 144))]  # the camera moves between: their boxes do not belong together. What was read may be a piece: more is shown
    assert len(chosen(shirt, bag | {"data": bag["data"] | {"best": 3200}})) == 1


def test_lettering_that_is_told_as_not_read_gets_a_sign_at_any_size():
    gap = {"kind": "gap", "track": "text", "start": 0, "end": 2000, "conf": 1, "data": {"what": "lettering in another script, not read", "box": [300, 300, 400, 90], "height": 90, "best": 500.0}}
    (found,) = chosen(gap, {**gap, "data": {"what": "12 lines too small to read"}})
    assert found.ms == 500 and found.tall == 90


def test_a_line_that_is_seen_beside_a_larger_sign_needs_no_place_of_its_own():
    lines = [text(0, 5000, (100, 100 + 60 * n, 200, 20 - n), f"row {n}", 0.8, height=20 - n) for n in range(2)]
    near = [text(0, 5000, (100, 100, 200, 30), "HARBOUR", 0.8), text(0, 5000, (120, 133, 60, 12), "est. 1902", 0.8)]
    assert len(chosen(*lines)) == 2 and [s.text for s in chosen(*near)] == ["HARBOUR"]


def noise(seed, w=300, h=21) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (h // 7, w // 7, 3), np.uint8).repeat(7, 0).repeat(7, 1)


def test_a_sign_is_enlarged_to_one_height_of_line_and_never_gets_wider_than_the_page():
    frame = np.zeros((720, 1280, 3), np.uint8)
    of = lambda box, tall: cut(frame, Sign(0, 1000, 500, box, tall, 1)).shape[:2]
    high, wide = of((100, 100, 300, 120), 10)
    assert high / 20 == pytest.approx(LINE / 10, abs=0.1) and wide > 400
    assert of((-9, -9, 1289, 20), 20)[1] <= WIDE - 110


def test_the_page_shows_each_sign_once_and_keeps_to_its_price():
    sign = lambda start, conf=1.0: Sign(start, start + 900, start, (0, 0, 300, 21), 21, conf)
    once = board([(sign(0), noise(1)), (sign(5000), noise(1)), (sign(2000), noise(2))])
    assert once.size == board([(sign(0), noise(1)), (sign(2000), noise(2))]).size
    shows = lambda *words: board([(sign(1000 * n)._replace(text=w), noise(1, 903)) for n, w in enumerate(words)]).height
    assert shows("zoom 132 %", "zoom 43 %") == shows("SEE YOU", "WHO IS IT") == 2 * shows("KETTLE", "KETTIE")
    many = board([(sign(1000 * n), noise(n)) for n in range(400)])
    assert MOST - 39 < many.width // 28 * (many.height // 28) <= MOST
    assert board([]) is None and board([(sign(0), np.zeros((0, 0, 3), np.uint8))]) is None


def test_the_brief_says_what_the_page_is_for():
    source = {"file": "a.mp4", "path": "../a.mp4", "width": 1280, "height": 720, "fps": 25, "frames": 100, "duration": 4000, "sound": False, "measured": list(brief.STAGES)}
    shot = {"id": "S01", "track": "picture", "kind": "shot", "start": 0, "end": 4000, "conf": 1, "err": 0, "by": "", "data": {"n": 1, "setup": 1}}
    page = {"file": "sheets/signs.webp", "kind": "signs", "start": 0, "end": 4000, "tokens": 117}
    told = brief.render({"version": 4, "source": source, "events": [shot], "links": [], "sync": {}, "absent": [], "warnings": [], "pictures": [page]}, [])
    assert "- sheets/signs.webp: open it with them." in told and "117 tokens" in told


def test_print_that_nobody_could_read_gets_a_sign_when_the_pages_make_it_small():
    unread = lambda box, words: {"kind": "unread", "track": "text", "start": 1000, "end": 1040, "conf": 0.6, "data": {"text": words, "box": list(box), "height": box[3], "best": 1000.0}}
    (found,) = chosen(unread((100, 300, 200, 20), "trains stop"), unread((800, 300, 200, 60), "LARGE"))
    assert found.text == "trains stop" and found.ms == 1000
