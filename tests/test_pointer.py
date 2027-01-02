from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pavfmt import brief, links, pointer
from pavfmt.core import Event
from pavfmt.media import Frame

MS = 1000 / 30
SIZE = 720, 1280


def page(*words, grey=245):
    image = np.full(SIZE, grey, np.uint8)
    for text, x, y in words:
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255 - grey, 2, cv2.LINE_AA)
    return image


def with_arrow(image, x, y, tall=24, dark=False):
    image, outline = image.copy(), np.array([(0, 0), (0, 0.87), (0.21, 0.69), (0.35, 1), (0.48, 0.94), (0.34, 0.64), (0.62, 0.64)])
    points = [((outline * tall + (x, y)) * 16).round().astype(np.int32)]
    cv2.fillPoly(image, points, 0 if dark else 255, cv2.LINE_AA, 4)
    cv2.polylines(image, points, True, 255 if dark else 0, 1, cv2.LINE_AA, 4)
    return image


class Film:
    """A screen recording from a list of (frames, page, where the pointer goes to)."""

    def __init__(self, *parts, start=(200, 500), dark=False, arrow=with_arrow):
        at, self.images = np.array(start, float), []
        for count, image, to in parts:
            goal = np.array(to or at, float)
            for k in range(count):
                share = (k + 1) / count
                self.images.append(arrow(image, *(at + (goal - at) * share * share * (3 - 2 * share)), dark=dark))
            at = goal
        self.times, self.frame_ms, self.keys = np.arange(len(self.images)) * MS, MS, np.zeros(1)
        (self.height, self.width), self.duration_ms = self.images[0].shape, len(self.images) * MS
        small = np.stack([cv2.resize(i, (480, 270), interpolation=cv2.INTER_AREA) for i in self.images])
        gaps = np.abs(np.diff(small.astype(int), axis=0, prepend=small[:1]))
        self.scan = SimpleNamespace(ms=self.times, small=small, step=np.zeros((len(small), 4)), change=gaps.max((1, 2)).astype(float), diff=gaps.mean((1, 2)))
        self.scan.window = lambda a, b: (None, None, small[(self.times >= a - 0.01) & (self.times < b - 0.01)], self.width / 480)

    def frames(self, pick, fmt, width):
        return (Frame(i, float(self.times[i]), self.images[i]) for i in sorted(pick))

    def job(self, *events):
        job = SimpleNamespace(media=self, scan=self.scan, events=list(events), absent=[])
        job.of = lambda *kinds: sorted((e for e in job.events if e.kind in kinds), key=lambda e: e.start)
        pointer.run(job)
        return job


LIST, DONE = page(("Save", 900, 200), ("Cancel", 900, 300)), page(("Save", 900, 200), ("Cancel", 900, 300), ("All saved", 300, 600))


@pytest.mark.parametrize("dark", [False, True])
def test_a_pointer_is_followed_to_where_it_rests(dark):
    job = Film((15, LIST, None), (20, LIST, (920, 190)), (30, LIST, None), (20, LIST, (500, 620)), (15, LIST, None), dark=dark).job()
    rests = job.of("pointer")
    assert [r.data["shape"] for r in rests] == ["arrow"] * 3
    for rest, place in zip(rests, [(200, 500), (920, 190), (500, 620)]):
        assert np.abs(np.subtract(rest.data["place"], place)).max() <= 3
    assert abs(rests[1].start - 35 * MS) < 120 and abs(rests[1].end - 65 * MS) < 160
    assert rests[1].data["from"] == rests[0].data["place"]


@pytest.mark.parametrize("at", [(700, 400), (3, 2), (1260, 690)])
def test_a_lost_pointer_is_looked_for_only_where_the_picture_has_changed_and_found_all_the_same(at):
    arrow, before = pointer.draw("arrow", 24, False)._replace(least=0.5), LIST
    image = with_arrow(page(("Save", 900, 200), ("Cancel", 900, 300), ("New", 100, 650)), *at)
    boxes = pointer.fresh(image, before, max(arrow.look.shape))
    near, whole = (pointer.Hunt._best(image, [arrow], [], where, 0) for where in (boxes, [(0, 0, *image.shape[::-1])]))
    assert whole.fit and near[1:] == whole[1:] and near.fit == pytest.approx(whole.fit, abs=1e-3)
    area = lambda boxes: sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes)
    assert area(boxes) < image.size / 4 and not pointer.fresh(image, image, 40) and area(pointer.fresh(255 - image, image, 40)) == image.size


def test_a_ball_and_a_button_that_grows_are_no_pointer():
    def ball(image, x, y, dark):
        return cv2.circle(image.copy(), (round(x), round(y)), 12, 40, -1, cv2.LINE_AA)

    assert not Film((15, LIST, None), (20, LIST, (920, 190)), (20, LIST, None), (20, LIST, (300, 620)), arrow=ball).job().events


def cross(image, x, y, dark):
    """A pointer of a shape that nobody knows, over half of the page."""
    if x > 640:
        return with_arrow(image, x, y, dark=dark)
    for a, b in (((-9, 0), (9, 0)), ((0, -12), (0, 12))):
        image = cv2.line(image.copy(), (round(x + a[0]), round(y + a[1])), (round(x + b[0]), round(y + b[1])), 20, 3, cv2.LINE_AA)
    return image


def test_an_arrow_is_found_though_most_of_what_moves_is_no_known_pointer():
    ways = [(200, 150), (450, 600), (120, 420), (560, 130), (300, 640), (900, 200), (1100, 500), (760, 320), (980, 610)]
    rests = Film((15, LIST, None), *(part for at in ways for part in ((20, LIST, at), (12, LIST, None))), arrow=cross).job().of("pointer")
    found = [r.data["place"] for r in rests if r.data.get("shape") == "arrow"]
    assert sum(any(np.abs(np.subtract(at, place)).max() <= 3 for place in found) for at in ways[5:]) >= 3


def test_a_bar_over_a_text_is_a_pointer_too():
    def bar(image, x, y, dark):
        if x > 640:
            return with_arrow(image, x, y, dark=dark)
        image = image.copy()
        for a, b in (((0, -11), (0, 11)), ((-4, -11), (4, -11)), ((-4, 11), (4, 11))):
            cv2.line(image, (round(x + a[0]), round(y + a[1])), (round(x + b[0]), round(y + b[1])), 20, 2, cv2.LINE_AA)
        return image

    ways = [(200, 150), (450, 600), (120, 420), (900, 200), (1100, 500), (760, 320), (300, 300)]
    rests = Film((15, LIST, None), *(part for at in ways for part in ((20, LIST, at), (12, LIST, None))), arrow=bar).job().of("pointer")
    assert sum(any(np.abs(np.subtract(at, r.data["place"])).max() <= 4 and r.conf > 0.6 for r in rests) for at in ways) >= 5


def test_an_arrow_is_not_lost_because_a_bar_fits_its_edge(monkeypatch):
    group, bar, turns = pointer.Hunt._group, pointer.draw("bar", 24, False), iter(range(99))
    fits = lambda self, sprite, least, cuts: (bar, [(c, 0, 0) for c in cuts] * 2) if next(turns) == 1 else group(self, sprite, least, cuts)
    monkeypatch.setattr(pointer.Hunt, "_group", fits)  # the second look tried is a bar that fits more often than the arrow
    rests = Film((15, LIST, None), (20, LIST, (920, 190)), (30, LIST, None), (20, LIST, (500, 620)), (15, LIST, None)).job().of("pointer")
    assert [r.data["shape"] for r in rests] == ["arrow"] * 3


def test_a_page_that_changes_under_a_resting_pointer_does_not_move_it():
    other = page(("Another page", 100, 100), ("with other words", 400, 400), ("and more of them", 700, 300), grey=20)
    rests = Film((15, LIST, None), (20, LIST, (920, 190)), (20, LIST, None), (30, other, None), (20, other, (300, 300)), (10, other, None)).job().of("pointer")
    assert [r.data["place"][0] // 10 for r in rests] == [20, 92, 30]


def text(words, start, end, box, **more):
    return Event("text", "text", start, end, data={"text": words, "box": box, "height": 20, "role": "ui"} | more)


def sound(at, shape="click"):
    return Event("sound", "effect", at, at + 20, data={"shape": shape})


def told(film, *events):
    menu = [text(word, 0, film.duration_ms, [20 + 90 * k, 10, 60, 22]) for k, word in enumerate(("Inbox", "Drafts", "Sent", "Spam"))]
    job = film.job(*menu, *events)
    pointer.clicks(job)
    return job, [(round(e.start), e.data) for e in job.of("click")]


def clicked(after=15):
    return Film((15, LIST, None), (20, LIST, (920, 190)), (after, LIST, None), (30, DONE, None), (20, DONE, (500, 620)), (15, DONE, None))


SAVE, SAVED = text("Save", 0, 3800, [900, 180, 60, 22]), text("All saved", 50 * MS, 3800, [300, 580, 120, 24])


def test_a_click_that_is_heard_gets_its_place_and_what_came_of_it():
    _, [(at, data)] = told(clicked(), SAVE, SAVED, sound(1500))
    assert at == 1500 and data["on"] == "Save" and data["heard"] and data["shows"] == ["All saved"] and abs(data["after"] - 167) < 40


def test_what_looks_like_a_pointer_in_a_drawing_is_none_and_clicks_nothing():
    for heard in ([], [sound(800)], [sound(800), sound(3000)]):  # what is heard while it is on its way decides nothing
        job = clicked().job(text("Terra", 0, 4000, [300, 300, 300, 90], role="title"), text("An old stone", 1500, 3000, [800, 600, 200, 30]), *heard)
        assert job.of("pointer")
        pointer.clicks(job)
        assert not job.of("pointer", "click")


@pytest.mark.parametrize("names", [(), ("Harbour", "Old Mill", "River Lane")])
def test_a_click_is_told_on_a_screen_with_few_words_too(names):
    signs = [text(name, 0, 4000, [300 * k + 60, 640, 90, 22], role="mark") for k, name in enumerate(names)]
    painted = LIST.copy()
    cv2.circle(painted, (920, 190), 60, 40, -1)
    draws = lambda: Film((15, LIST, None), (20, LIST, (920, 190)), (15, LIST, None), (30, painted, None), (20, painted, (500, 620)), (15, painted, None))
    for heard in ([], [sound(1630)]):  # it is heard, or what lies under it answers
        job = draws().job(*signs, *heard)
        pointer.clicks(job)
        (click,) = job.of("click")
        assert abs(click.start - 1650) < 60 and click.conf >= 0.9 and len(job.of("pointer")) == 3  # also where it only rests


def test_what_comes_late_belongs_to_the_click_before_and_is_no_click():
    wait, failed = (LIST.copy() for _ in range(2))
    cv2.rectangle(wait, (880, 170), (990, 212), 90, -1)
    cv2.putText(failed, "It did not work", (300, 600), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2, cv2.LINE_AA)
    late = text("It did not work", 110 * MS, 4700, [300, 580, 200, 24])
    _, [(_, data)] = told(Film((15, LIST, None), (20, LIST, (920, 190)), (15, LIST, None), (60, wait, None), (30, failed, None)), SAVE, text("Wait", 50 * MS, 3600, [900, 180, 60, 22]), late)
    assert data["shows"] == ["Wait"] and data["then"][1] == "It did not work" and abs(data["then"][0] - 2000) < 60


def test_the_same_answer_twice_may_be_two_clicks():
    one, two, three = (page(("Save", 900, 200), (n, 700, 300)) for n in "123")
    job, both = told(Film((15, one, None), (20, one, (920, 190)), (15, one, None), (30, two, None), (30, three, None)), SAVE)
    assert [round(at / MS) for at, _ in both] == [50, 80] and all(e.conf < 0.6 for e in job.of("click"))


def test_two_places_that_change_at_once_are_no_scrolling():
    one, two = (page(("+", 900, 200), (number, 850, 200), (total, 1000, 400)) for number, total in (("1", "49"), ("2", "98")))
    _, both = told(Film((15, one, None), (20, one, (906, 190)), (15, one, None), (70, two, None)), text("+", 0, 4000, [895, 180, 22, 22]))
    assert [round(at / MS) for at, _ in both] == [50]


def test_a_click_that_changes_nothing_is_told_so():
    film = Film((15, LIST, None), (20, LIST, (920, 190)), (60, LIST, None))
    _, [(_, data)] = told(film, SAVE, sound(1500))
    assert data["on"] == "Save" and data["after"] is None


def test_a_silent_click_is_a_guess_unless_what_is_under_the_pointer_answers():
    job, [(at, data)] = told(clicked(), SAVE, SAVED)
    assert abs(at - 50 * MS) < 40 and not data["heard"] and job.of("click")[0].conf < 0.6
    pressed = cv2.rectangle(LIST.copy(), (880, 170), (990, 212), 90, -1)
    job, [(at, data)] = told(Film((15, LIST, None), (20, LIST, (920, 190)), (15, LIST, None), (5, pressed, None), (30, LIST, None)), SAVE)
    assert abs(at - 50 * MS) < 40 and job.of("click")[0].conf > 0.8


def test_a_line_of_help_that_comes_up_under_the_pointer_is_no_answer_to_a_click():
    hint = cv2.rectangle(LIST.copy(), (915, 225), (1080, 250), 60, 1)
    cv2.putText(hint, "Save this list", (922, 243), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 30, 1, cv2.LINE_AA)
    assert not told(Film((15, LIST, None), (20, LIST, (920, 190)), (15, LIST, None), (30, hint, None)), SAVE)[1]


def test_keys_that_are_heard_without_a_text_are_no_clicks():
    film = Film((15, LIST, None), (20, LIST, (920, 190)), (60, LIST, None))
    assert not told(film, SAVE, *(sound(1500 + at) for at in (0, 130, 520, 650)))[1] and len(told(film, SAVE, sound(1500), sound(1700))[1]) == 1


def test_what_blinks_beside_a_resting_pointer_is_no_row_of_clicks():
    mark = cv2.rectangle(LIST.copy(), (640, 300), (644, 322), 20, -1)
    every = lambda *spans: [(n, mark if k % 2 else LIST, None) for k, n in enumerate(spans)]
    assert not told(Film((15, LIST, None), (20, LIST, (920, 190)), (10, LIST, None), *every(*[15] * 12)), SAVE)[1]
    missed = every(*[15] * 5, 30, *[15] * 3, 30, *[15] * 4)  # twice something else changed with it, and hid that
    assert not told(Film((15, LIST, None), (20, LIST, (920, 190)), (10, LIST, None), *missed), SAVE)[1]
    by_hand = every(20, 20, 20, 32, 20, 14, 20, 45)  # somebody who presses a switch again and again is not so even
    assert len(told(Film((15, LIST, None), (20, LIST, (920, 190)), (10, LIST, None), *by_hand), SAVE)[1]) >= 2


def test_the_address_of_a_link_one_points_at_is_no_click():
    foot = LIST.copy()
    cv2.putText(foot, "https://example.org/list/save", (8, 712), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 30, 1, cv2.LINE_AA)
    film = Film((15, LIST, None), (20, LIST, (920, 190)), (15, LIST, None), (40, foot, None))
    assert len(told(film, SAVE)[1]) == 1 and not told(film, SAVE, text("https://example.org/list/save", 50 * MS, 3000, [8, 700, 240, 16]))[1]


def test_a_picture_drawn_afresh_by_a_key_frame_is_no_answer():
    fresh = LIST.copy()
    fresh[188:200, 905:935] = np.clip(fresh[188:200, 905:935].astype(int) - 40, 0, 255)
    film = Film((15, LIST, None), (20, LIST, (920, 190)), (15, LIST, None), (30, fresh, None))
    assert len(told(film, SAVE)[1]) == 1
    film.keys = np.array([0, 50 * MS])
    assert not told(film, SAVE)[1]


def test_scrolling_is_no_click():
    rng = np.random.default_rng(1)
    long = np.full((1600, 1280), 245, np.uint8)
    for y in range(40, 1590, 36):
        cv2.putText(long, "".join(rng.choice(list("abcdefghiklmnop "), 50)), (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 10, 2, cv2.LINE_AA)
    scroll = [(1, long[y : y + 720], None) for y in range(0, 800, 40)]
    assert not told(Film((15, long[:720], None), (20, long[:720], (920, 190)), (15, long[:720], None), *scroll, (30, long[800:1520], None)))[1]


def test_a_typed_line_that_is_deleted_is_no_click():
    line = page(("Save", 900, 200), ("Cancel", 900, 300), ("harbour", 900, 400))
    typed = text("harbour", 200, 50 * MS, [900, 380, 90, 24], enter="type", enter_ms=300)
    film = Film((15, line, None), (20, line, (930, 395)), (15, line, None), (40, LIST, None))
    assert len(told(film)[1]) == 1 and not told(film, typed)[1]


def test_what_answers_first_is_the_answer():
    pressed = cv2.rectangle(LIST.copy(), (880, 170), (990, 212), 90, -1)
    film = Film((15, LIST, None), (20, LIST, (920, 190)), (15, LIST, None), (40, pressed, None))
    _, [(_, data)] = told(film, SAVE, text("News of today", 77 * MS, 3000, [300, 580, 120, 24]))
    assert data["after"] == 0 and data["changes"] == "something there" and data["then"][1] == "News of today"


def test_keys_are_no_clicks_and_neither_is_what_changes_by_itself_later():
    typing = text("harbour", 1400, 3000, [300, 300, 90, 24], enter="type", enter_ms=900)
    assert not told(Film((15, LIST, None), (20, LIST, (920, 190)), (60, LIST, None)), typing, *(sound(1500 + 120 * k) for k in range(6)))[1]
    assert not told(clicked(after=150), SAVE, sound(40_000), sound(41_000))[1]


def test_the_pointer_is_no_longer_told_as_something_that_moves():
    itself = Event("picture", "move", 520, 1150, data={"box_from": [200, 500, 16, 24], "box_to": [920, 190, 16, 24]})
    card = Event("picture", "move", 520, 1150, data={"box_from": [200, 500, 160, 240], "box_to": [920, 190, 160, 240]})
    job, _ = told(clicked(), itself, card)
    assert card in job.events and itself not in job.events


def test_the_brief_tells_a_click_with_its_place_and_its_answer():
    def event(kind, start, end, conf=1.0, **data):
        return {"id": f"{kind}{start}", "track": "picture", "kind": kind, "start": start, "end": end, "conf": conf, "data": data}

    events = [event("shot", 0, 9000, n=1) | {"id": "S01"}, event("pointer", 0, 2000, place=[200, 500], on="Inbox"), event("pointer", 2500, 9000, place=[920, 190], on="Save")]
    events += [event("click", 3000, 3000, place=[920, 190], on="Save", after=170, shows=["All saved"]), event("click", 5000, 5000, place=[920, 190], near="Save", after=None)]
    events += [event("click", 7000, 7000, conf=0.5, place=[920, 190], about=True, after=0, changes="most of the picture", double=True, then=[2300, "It failed"])]
    source = {"file": "a.mp4", "width": 1280, "height": 720, "fps": 30, "frames": 270, "duration": 9000, "sound": False, "measured": ["shots", "pointer"]}
    told = brief.render({"source": source, "events": events}, [])
    line = next(line for line in told.splitlines() if line.startswith("  pointer: "))
    assert line == (
        "  pointer: 0.00-2.00 the pointer rests at 200,500 on “Inbox” · 3.00 click at 920,190 on “Save”, “All saved” appears 0.2 s later"
        " · 5.00 click at 920,190 near “Save”, nothing changes · 7.00 double click about 920,190, most of the picture changes at once, then “It failed” 2.3 s later?"
    )


def test_a_click_that_is_heard_belongs_to_the_pointer_and_makes_no_habit():
    clicks = [Event("picture", "click", at, at, id=f"click{at}", data={"place": [9, 9]}) for at in (1000, 3000, 5000)]
    sounds = [Event("sound", "effect", at, at + 20, id=f"effect{at}", data={"shape": "click", "onset": at}) for at in (1000, 3000, 5000)]
    things = [Event("picture", "change", at + 4, at + 90, id=f"change{at}", data={"box": [0, 0, 9, 9]}) for at in (1000, 3000, 5000)]
    found, sync = links.join([*clicks, *sounds, *things], 6000, MS)
    assert [link["picture"] for link in found] == ["click1000", "click3000", "click5000"] and not sync.get("habits")
