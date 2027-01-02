import re
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from pavfmt import steps
from pavfmt.media import Frame
from pavfmt.pack import Pack

SIZE, FPS = (540, 960), 10


def packed(timeline: dict, media, folder) -> Pack:
    pack = Pack(folder, timeline)
    pack.media = media
    return pack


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
    assert found(Film((PLAN, 4), (NEXT, 4))) == [([[0, 4]], 3.9), ([[4, 8]], 7.9)]


def test_a_slide_that_fills_line_by_line_is_one_and_told_when_it_is_full():
    lines = "Clean the floor", "Feed them twice", "Add a box"
    film = Film(*((slide("Spring", *lines[:k]), 2) for k in range(4)), (slide("Autumn", "Take the honey"), 3))
    assert found(film) == [([[0, 8]], 7.9), ([[8, 11]], 10.9)]


def test_a_slide_that_comes_back_is_no_new_one():
    assert found(Film((PLAN, 3), (NEXT, 3), (PLAN, 3))) == [([[0, 3], [6, 9]], 2.9), ([[3, 6]], 5.9)]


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
    assert found(Film((PLAN, 3), (menu, 3)), clicks=[2900]) == [([[0, 3]], 2.9), ([[3, 6]], 5.9)]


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
    assert found(Film((page, 2), (near, 3), (page, 2))) == [([[0, 7]], 6.9)]
    assert found(Film((near, 3), (page, 2))) == [([[0, 5]], 4.9)]
    chosen = cv2.rectangle(near.copy(), (300, 200), (600, 260), 0, 4)
    assert [s[0] for s in found(Film((page, 2), (near, 2), (chosen, 2)), clicks=[3900])] == [[[0, 4]], [[4, 6]]]


def test_messages_over_a_page_are_each_a_state_of_their_own():
    def message(text):
        image = PLAN.copy()
        cv2.rectangle(image, (300, 300), (800, 420), 0, 2)
        cv2.putText(image, text, (330, 370), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2, cv2.LINE_AA)
        return image

    film = Film((PLAN, 2), (message("Not saved"), 0.6), (PLAN, 1.4), (message("No network"), 1), (PLAN, 2))
    assert found(film) == [([[0, 2], [3, 4], [5, 7]], 1.9), ([[2, 2]], 2.5), ([[4, 5]], 4.9)]


def test_a_page_scrolled_in_small_steps_is_told_again_when_half_of_it_is_new():
    page = long_page()
    assert len(found(Film(*((page[y : y + 540], 1) for y in range(0, 1100, 100))))) in (3, 4)


def test_where_the_scrolling_ends_is_kept_when_much_of_it_is_new():
    page = long_page()
    film = Film((page[:540], 2), (page[500:1040], 2), (page[720:1260], 2))
    assert [round(s.frame / FPS, 1) for s in steps.states(film, [], [])] == [1.9, 3.9, 5.9]


def test_a_page_that_never_rests_between_two_cuts_is_told_all_the_same():
    """It loads piece by piece until the video ends."""
    lines = [f"Line {k} of the page that loads" for k in range(7)]
    film = Film((PLAN, 2), *((slide("Results", *lines[:k]), 0.3) for k in range(7)))
    assert len(steps.states(film, [], [])) == 1
    both = steps.states(film, [], [], [0, 2000])
    assert [round(s.frame / FPS, 1) for s in both] == [1.9, 4.0]


def test_somebody_who_pauses_while_he_talks_makes_no_new_ones():
    def talk(image, k):
        if k % 60 < 35:  # then he listens for a while, each time in another way
            cv2.circle(image, (820 + k * 7 % 20, 400 - k * 5 % 30), 70, int(80 + k * 37 % 90), -1)
        else:
            cv2.circle(image, (825 + k // 60 * 9, 400), 70, 60 + k // 60 * 30, -1)
        return image

    assert [s[0] for s in found(Film((PLAN, 24), over=talk))] == [[[0, 24]]]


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

    def save_frames(pack, wanted, folder, box=None):
        rows = [(folder / f"{n:02d}_{film.times[i] / 1000:.2f}.png", film.times[i], 1) for n, i in enumerate(wanted, 1)]
        for (path, *_), i in zip(rows, wanted):
            Image.fromarray(film.pictures[i]).save(path)
        return rows

    monkeypatch.setattr("pavfmt.look.save_frames", save_frames)
    told = steps.steps(packed(timeline=timeline, media=film, folder=tmp_path), tmp_path)
    assert told.startswith((tmp_path / "steps.md").read_text("utf-8")) and "steps.webp · " in told and (tmp_path / "steps.webp").is_file()
    first, second = told.split("\n## ")[1:]
    assert first.startswith("1 · 0.00-3.00 and again 6.00-9.00 · “Spring”\n![](01_2.90.png)")
    assert "a ring where it was clicked: 01_2.90_click.png" in first and "click at" not in second
    ring = np.asarray(Image.open(tmp_path / "01_2.90_click.png")).astype(int)
    red = np.argwhere((ring[..., 0] > 200) & (ring[..., 1] < 60))
    assert np.abs((red.min(0) + red.max(0)) / 2 - (90, 700)).max() < 3
    assert "No mouse pointer was found" in told
    assert "said: “First the floor.”" in first and "2.90 click at 700,90 on “Next”, something there changes 0.1 s later" in first
    assert second.startswith("2 · 3.00-6.00 · “Clean the roof”") and "Then the roof." in second and "Feed them twice" not in second


def test_a_heading_is_what_is_new_and_not_what_somebody_wears():
    def text(text, y, height, x=60, conf=1):
        return {"conf": conf, "data": {"text": text, "box": [x, y, 300, height], "height": height}}

    skip = np.zeros((45, 80), bool)
    skip[30:, 60:] = True  # somebody who talks
    page = [text("Kettle Desk", 10, 40), text("Name of the customer", 200, 24), text("125.00", 300, 60), text("VOA", 420, 90, x=700), text("New order", 90, 36), text("Nevv", 90, 50, conf=0.4)]
    name = lambda before: (steps.heading(page, before, skip, 1) or {"data": {"text": None}})["data"]["text"]
    assert name(set()) == "Kettle Desk" and name({"Kettle Desk"}) == "New order"
    assert name({t["data"]["text"] for t in page}) == "Kettle Desk"
    assert steps.heading([text("17", 10, 40)], set(), skip, 1) is None


def test_what_no_picture_shows_is_told(tmp_path, monkeypatch):
    monkeypatch.setattr("pavfmt.look.save_frames", lambda pack, wanted, folder, box=None: [])
    monkeypatch.setattr(steps, "states", lambda *_: [steps.State(None, np.zeros((45, 80), bool), 9, [[4000, 6000]]), steps.State(None, None, 9, [[6200, 8000]])])
    monkeypatch.setattr(steps, "is_page", lambda *_: True)
    monkeypatch.setattr(steps, "overview", lambda *_: [])
    flash = {"id": "t", "kind": "text", "start": 9000, "end": 9500, "conf": 1, "data": {"text": "New order / Saving failed (17)", "box": [0, 0, 9, 9], "role": "ui"}}
    timeline = {"source": {"file": "a.mp4", "duration": 12000}, "events": [flash, *(flash | {"data": flash["data"] | other} for other in ({"text": "Terror of the seas, offliners"}, {"text": "I cannot say how it ends", "role": "caption"}, {"text": "The first reader had an error of one letter in a hundred. " * 3}))]}
    told = steps.steps(packed(timeline=timeline, media=SimpleNamespace(width=960, height=540), folder=tmp_path), tmp_path)
    assert "nothing stood still: 0.00-4.00, 8.00-12.00." in told
    assert "first one first: 9.00 for 0.5 s “Saving failed (17)”\n" in told  # and neither a name, nor what somebody says, nor an article


def test_the_slides_come_as_one_file_too(tmp_path, monkeypatch):
    def save_frames(pack, wanted, folder, box=None):
        files = [folder / f"{n + 1:02d}_{n}.00.png" for n in range(len(wanted))]
        for n, file in enumerate(files):
            cv2.imwrite(str(file), np.full((90, 160, 3), 80 * n, np.uint8))
        return [(file, 1000.0 * n, None) for n, file in enumerate(files)]

    monkeypatch.setattr("pavfmt.look.save_frames", save_frames)
    monkeypatch.setattr(steps, "states", lambda *_: [steps.State(np.zeros((90, 160), np.uint8), np.zeros((7, 13), bool), n, [[2000 * n, 2000 * n + 1900]]) for n in range(3)])
    monkeypatch.setattr(steps, "is_page", lambda *_: True)
    pack, paper = packed(timeline={"source": {"file": "a.mp4", "duration": 6000}, "events": []}, media=SimpleNamespace(width=160, height=90), folder=tmp_path), tmp_path / "slides.pdf"
    for _ in range(2):  # a second try takes the place of the first
        assert str(paper) in steps.steps(pack, tmp_path, paper) and re.findall(rb"/Count (\d+)", paper.read_bytes())[-1] == b"3"
    paper.write_bytes(b"notes of somebody")
    with pytest.raises(SystemExit, match="nothing is overwritten"):
        steps.steps(pack, tmp_path, paper)


def test_a_guide_somebody_wrote_is_not_overwritten(tmp_path, monkeypatch):
    looked = []
    monkeypatch.setattr(steps, "states", lambda *_: looked.append(1) or [steps.State(np.zeros((90, 160), np.uint8), np.zeros((7, 13), bool), 0, [[0, 1900]])])
    monkeypatch.setattr(steps, "is_page", lambda *_: True)
    monkeypatch.setattr(steps, "overview", lambda *_: [])
    monkeypatch.setattr("pavfmt.look.save_frames", lambda *_: [(tmp_path / "guide/01_0.00.png", 0.0, 1)])
    pack, guide = packed(timeline={"source": {"file": "a.mp4", "duration": 6000}, "events": []}, media=SimpleNamespace(width=160, height=90), folder=tmp_path), tmp_path / "guide"
    guide.mkdir()
    for _ in range(2):
        steps.steps(pack, guide)
    (guide / "steps.md").write_text("my own words", "utf-8")
    looked.clear()
    with pytest.raises(SystemExit, match="steps.md is there already.*nothing is overwritten"):
        steps.steps(pack, guide)
    assert (guide / "steps.md").read_text("utf-8") == "my own words" and not looked  # said before the work, not after it


def test_a_filmed_shot_without_strokes_is_not_the_slide_with_less_on_it():
    sky = np.tile(np.linspace(40, 200, SIZE[1]), (SIZE[0], 1)).astype(np.uint8)
    film = Film((PLAN, 5), (sky, 4), (slide("Thank you", "joan@example.com"), 4))
    told = [[[round(a / 1000), round(b / 1000)] for a, b in s.shown] for s in steps.states(film, [], [], [0, 5000, 9000]) if np.abs(s.image.astype(int) - sky).mean() > 9]  # the filmed one is a state too, and no page
    assert told == [[[0, 5]], [[9, 13]]]


def test_a_video_without_slides_says_what_to_do_instead(tmp_path):
    film = Film((PLAN, 6), over=lambda image, k: np.random.default_rng(k).integers(0, 255, SIZE, np.uint8))
    with pytest.raises(SystemExit, match="pavfmt look"):
        steps.steps(packed(timeline={"source": {"file": "a.mp4", "duration": 6000}, "events": []}, media=film, folder=tmp_path), tmp_path)
