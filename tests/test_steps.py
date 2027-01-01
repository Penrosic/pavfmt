from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pavfmt import steps
from pavfmt.media import Frame

SIZE, FPS = (540, 960), 10


def slide(title, *lines, grey=250):
    image = np.full(SIZE, grey, np.uint8)
    for k, line in enumerate((title, *lines)):
        cv2.putText(image, line, (60, 90 + 70 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.4 if not k else 0.9, 255 - grey, 2, cv2.LINE_AA)
    return image


class Film:
    """A video of pictures, each held for so many seconds. `over` draws something on every frame."""

    def __init__(self, *parts, over=None):
        self.pictures = [image for image, seconds in parts for _ in range(round(seconds * FPS))]
        self.over = over or (lambda image, k: image)
        self.times = np.arange(len(self.pictures)) * 1000 / FPS
        self.height, self.width = SIZE

    def frames(self, pick, fmt="gray", width=None):
        for i in sorted(pick):
            noise = np.random.default_rng(i).integers(0, 3, SIZE, np.uint8)
            yield Frame(i, float(self.times[i]), cv2.add(self.over(self.pictures[i].copy(), i), noise))


def found(film, clicks=(), pointers=()):
    """When each state is on screen, in seconds, and the last moment of each."""
    return [([[round(a / 1000), round(b / 1000)] for a, b in s.shown], round(s.frame / FPS, 1)) for s in steps.states(film, list(clicks), list(pointers))]


PLAN, NEXT = slide("Spring", "Clean the floor", "Feed them twice"), slide("Spring", "Clean the roof", "Feed them twice")


def test_slides_that_differ_in_one_word_are_two():
    assert found(Film((PLAN, 4), (NEXT, 4))) == [([[0, 4]], 3.8), ([[4, 8]], 7.8)]


def test_a_slide_that_fills_line_by_line_is_one_and_told_when_it_is_full():
    lines = "Clean the floor", "Feed them twice", "Add a box"
    film = Film(*((slide("Spring", *lines[:k]), 2) for k in range(4)), (slide("Autumn", "Take the honey"), 3))
    assert found(film) == [([[0, 8]], 7.8), ([[8, 11]], 10.8)]


def test_a_slide_that_comes_back_is_no_new_one():
    assert found(Film((PLAN, 3), (NEXT, 3), (PLAN, 3))) == [([[0, 3], [6, 9]], 2.8), ([[3, 6]], 5.8)]


def test_somebody_who_talks_beside_the_slide_makes_no_new_ones():
    def talk(image, k):
        cv2.circle(image, (820 + k * 7 % 20, 400 - k * 5 % 30), 70, int(80 + k * 37 % 90), -1)
        return image

    assert [s[0] for s in found(Film((PLAN, 5), (NEXT, 5), over=talk))] == [[[0, 5]], [[5, 10]]]


def test_a_room_and_a_film_are_no_slides():
    def crowd(image, k):
        return np.random.default_rng(k // 2).integers(0, 255, (27, 48), np.uint8).repeat(20, 0).repeat(20, 1)

    assert not found(Film((PLAN, 6), over=crowd))


def test_what_a_click_opens_is_a_step_of_its_own():
    menu = PLAN.copy()
    cv2.rectangle(menu, (600, 60), (900, 300), 0, 2)
    assert len(found(Film((PLAN, 3), (menu, 3)))) == 1
    assert found(Film((PLAN, 3), (menu, 3)), clicks=[2900]) == [([[0, 3]], 2.8), ([[3, 6]], 5.8)]


def long_page(seed=3):
    rng, page = np.random.default_rng(seed), np.full((2000, 960), 250, np.uint8)
    for y in range(40, 1990, 34):
        text = " ".join("".join(rng.choice(list("aeinorstlmd"), rng.integers(3, 9))) for _ in range(8))
        cv2.putText(page, text, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 1, cv2.LINE_AA)
    return page


def test_a_page_scrolled_a_little_is_the_same_and_scrolled_on_another():
    page = long_page()
    assert [s[0] for s in found(Film(*((page[y : y + 540], 2) for y in (0, 150, 500, 620))))] == [[[0, 4]], [[4, 8]]]


def test_a_page_that_is_enlarged_and_goes_back_is_one_and_shown_whole():
    page = long_page()[:540]
    near = cv2.resize(page[100:440, 200:804], (960, 540), interpolation=cv2.INTER_LINEAR)
    assert found(Film((page, 2), (near, 3), (page, 2))) == [([[0, 7]], 6.8)]
    assert found(Film((near, 3), (page, 2))) == [([[0, 5]], 4.8)]
    chosen = cv2.rectangle(near.copy(), (300, 200), (600, 260), 0, 4)
    assert [s[0] for s in found(Film((page, 2), (near, 2), (chosen, 2)), clicks=[3900])] == [[[0, 4]], [[4, 6]]]


def test_the_pointer_makes_no_step():
    def arrow(image, k):
        return cv2.fillPoly(image, [np.array([(0, 0), (0, 18), (12, 12)]) + ((200, 300) if k < 30 else (600, 400))], 0)

    rests = [{"start": a, "end": b, "data": {"place": at}} for a, b, at in ((0, 2900, [200, 300]), (3000, 6000, [600, 400]))]
    assert len(found(Film((PLAN, 6), over=arrow), pointers=rests)) == 1


def test_steps_are_written_as_half_a_guide(tmp_path, monkeypatch):
    def event(kind, start, end, conf=1, **data):
        return {"id": kind, "track": "", "kind": kind, "start": start, "end": end, "conf": conf, "data": data}

    words = lambda text, start, end, y, **more: event("text", start, end, text=text, box=[60, y, 300, 30], height=40 if y < 100 else 25, role="title", **more)
    timeline = {
        "source": {"file": "bees.mp4", "duration": 9000},
        "events": [event("shot", 0, 9000, made="graphics"), words("Spring", 0, 9000, 60), words("Clean the floor", 0, 3000, 130), words("Feed them twice", 0, 9000, 200)]
        + [words("Clean the roof", 3000, 6000, 130), words("Clean the floor", 6000, 9000, 130)]
        + [event("speech", 500, 2500, text="First the floor."), event("speech", 3200, 5000, text="Then the roof.")]
        + [event("click", 2900, 2900, place=[700, 90], heard=True, on="Next", after=100, changes="something there")],
    }
    film = Film((PLAN, 3), (NEXT, 3), (PLAN, 3))
    monkeypatch.setattr("pavfmt.look.save_frames", lambda pack, wanted, folder, box=None: [(folder / f"{n}.png", film.times[i], 1) for n, i in enumerate(wanted, 1)])
    told = steps.steps(SimpleNamespace(timeline=timeline, media=film, folder=tmp_path), tmp_path)
    assert (tmp_path / "steps.md").read_text("utf-8") == told
    first, second = told.split("\n## ")[1:]
    assert first.startswith("1 · 0.00-3.00 and again 6.00-9.00 · “Spring”\n![](1.png)")
    assert "said: “First the floor.”" in first and "2.90 click at 700,90 on “Next”, something there changes 0.1 s later" in first
    assert "also on it: “Clean the roof”" in second and "Then the roof." in second and "Feed them twice" not in second


def test_a_video_without_slides_says_what_to_do_instead(tmp_path):
    film = Film((PLAN, 6), over=lambda image, k: np.random.default_rng(k).integers(0, 255, SIZE, np.uint8))
    with pytest.raises(SystemExit, match="pavfmt look"):
        steps.steps(SimpleNamespace(timeline={"source": {"file": "a.mp4", "duration": 6000}, "events": []}, media=film, folder=tmp_path), tmp_path)
