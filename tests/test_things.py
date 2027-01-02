from types import SimpleNamespace

import cv2
import numpy as np
from test_scan import save, textured

from pavfmt.brief import tell
from pavfmt.core import Event, Job
from pavfmt.things import sift, soften

BOX = [120, 200, 240, 160]


def coming(path, soft: bool, leaves: bool = False) -> Job:
    """A card with a lot of detail that comes in over 12 frames, out of a blur or not, or goes that way."""
    page, (x, y, w, h) = np.full((640, 480), 30, np.float32), BOX
    full = page.copy()
    full[y : y + h, x : x + w] = textured(5)[300 : 300 + h, 200 : 200 + w]

    def frame(k):
        part = float(np.clip((k - 20) / 12, 0, 1))
        sharp = cv2.GaussianBlur(full, (0, 0), 0.3 + 14 * (1 - part)) if soft else full
        return (page + (sharp - page) * part).astype(np.uint8)

    pictures = [frame(k) for k in range(60)][:: -1 if leaves else 1]
    return Job(save(path, pictures).path, path.parent)


def event(kind, start, end, **data):
    return Event("picture", kind, start, end, 0.95, 16, "motion", data)


def test_a_card_that_sharpens_as_it_comes_or_goes_is_told_from_one_that_only_fades(tmp_path):
    for soft in (True, False):
        for leaves in (False, True):
            job = coming(tmp_path / f"{soft}{leaves}.mp4", soft, leaves)
            way = ("exit", 1320) if leaves else ("enter", 680)
            text = Event("text", "text", 0 if leaves else way[1], way[1] if leaves else 2000, 1, 16, "text", {"text": "SALE", "box": BOX, way[0]: "fade", f"{way[0]}_ms": 900})
            card = event("vanish" if leaves else "appear", way[1], way[1], box=BOX, style="pop")
            job.events = [event("shot", 0, 2000), text, card]
            soften(job)
            assert (text.data[way[0]], card.data["style"]) == (("blur", "blur") if soft else ("fade", "pop"))
            assert not soft or 200 < text.data[f"{way[0]}_ms"] < 500 and "blur" in tell(text.to_json())


def test_a_scene_goes_into_a_blur_when_what_stood_there_does(tmp_path):
    for soft in (True, False):
        job = coming(tmp_path / f"{soft}.mp4", soft, True)
        lines = [Event("text", "text", 0, 1320, 1, 16, "text", {"text": str(k), "box": [120 + 120 * k, 200, 120, 160], "exit": "fade"}) for k in range(2)]
        leaves = event("transition", 920, 1330, type="fade_out")
        job.events = [event("shot", 0, 2000), *lines, leaves]
        soften(job)
        assert ("into a blur" in tell(leaves.to_json())) == soft


def test_one_line_that_is_suddenly_there_is_never_called_a_blur_but_a_page_full_of_them_is(tmp_path):
    job = coming(tmp_path / "a.mp4", True)
    lines = [Event("text", "text", 680, 2000, 1, 16, "text", {"text": str(k), "box": [120 + 80 * k, 200, 80, 160], "enter": "cut"}) for k in range(3)]
    job.events = [event("shot", 0, 2000), lines[0]]
    soften(job)
    assert lines[0].data["enter"] == "cut"
    job.events += lines[1:]
    soften(job)
    assert [e.data["enter"] for e in lines] == ["blur"] * 3


def test_what_goes_with_the_whole_scene_or_is_being_typed_is_no_thing_of_its_own():
    line = Event("text", "text", 5000, 9000, 1, 16, "text", {"text": "You: install it", "box": [300, 290, 900, 40], "enter": "type", "enter_ms": 1800})
    scene, gone, typing, other = event("transition", 2000, 2200, type="fade_out"), event("vanish", 1950, 1950, box=[10, 10, 90, 90]), event("appear", 4700, 6800, box=[270, 240, 1300, 150], style="slide"), event("appear", 5200, 5400, box=[300, 700, 900, 90], style="fade")
    job = SimpleNamespace(media=SimpleNamespace(width=1920, height=1080), events=[event("shot", 0, 9000, made="graphics"), line, scene, gone, typing, other])
    job.of = lambda *kinds: [e for e in job.events if e.kind in kinds]
    sift(job)
    assert gone not in job.events and typing not in job.events and other in job.events


def film(*events, made=None) -> SimpleNamespace:
    """A crowd of 3 s that never rests. A card lies over it from 1 s on, and somebody in a light coat walks about."""
    rng = np.random.default_rng(3)
    crowd = textured(61)[:270, :480].astype(np.int16)
    small = np.stack([np.clip(crowd + rng.integers(-9, 10, crowd.shape) + 6 * np.sin(k / 3), 0, 255) for k in range(90)]).astype(np.uint8)
    for k, frame in enumerate(small):
        frame[150:250, 300 + k : 360 + k] = np.clip(frame[150:250, 300 + k : 360 + k].astype(int) + 70, 0, 255)
    small[30:, 30:90, 40:200] = 245
    media = SimpleNamespace(width=1920, height=1080, frame_ms=1000 / 30, duration_ms=3000)
    job = SimpleNamespace(media=media, scan=SimpleNamespace(ms=np.arange(90) * 1000 / 30, small=small, luma=None, media=media), events=[event("shot", 0, 3000, made=made, movement="still"), *events])
    job.of = lambda *kinds: [e for e in job.events if e.kind in kinds]
    return job


def test_in_film_only_what_was_laid_over_it_is_told_and_the_gap_is_named():
    def found():
        return event("appear", 1000, 1000, box=[160, 120, 640, 240], style="cut"), event("move", 1000, 1600, box_from=[1320, 600, 240, 400], box_to=[1392, 600, 240, 400]), event("change", 2000, 2000, box=[0, 0, 1920, 1080], light=0.5)

    card, coat, darker = found()
    job = film(card, coat, darker)
    sift(job)
    assert card in job.events and coat not in job.events and darker not in job.events
    assert job.of("shot")[0].data == {"made": None, "movement": "some", "stirs": [1000, 2000]}
    (gap,) = job.of("gap")
    assert (gap.start, gap.end) == (0, 3000) and "filmed" in gap.data["what"]
    drawn = film(*found(), made="graphics")
    sift(drawn)
    assert len(drawn.events) == 4 and not drawn.of("gap")


def test_what_is_proven_stays_though_the_picture_around_it_moves():
    """`loose`: the motion stage could not see it stand on its own."""
    card = event("appear", 1000, 1000, box=[160, 120, 640, 240], style="cut", loose=True)
    job = film(card)
    sift(job)
    assert card in job.events and card.conf == 0.95


def test_on_a_recorded_screen_things_are_told_though_photos_hide_that_it_is_drawn():
    def told(*signs):
        opens = event("appear", 2000, 2100, box=[900, 300, 400, 300], style="cut")
        job = film(opens, *signs)
        sift(job)
        return opens in job.events

    line = lambda k: Event("text", "text", 0, 3000, 1, 16, "text", {"text": f"Row {k}", "box": [40, 60 * k, 200, 30], "role": "ui"})
    assert not told() and not told(*map(line, range(8)))  # some signs on a film
    assert told(*map(line, range(14))) and told(Event("picture", "pointer", 500, 900, 0.9, 16, "pointer", {"box": [600, 500, 20, 30]}))


def test_the_scratches_of_an_old_film_are_no_things():
    job = SimpleNamespace(media=SimpleNamespace(width=960, height=720), events=[event("shot", 0, 9000, made="graphics")])
    job.of = lambda *kinds: [e for e in job.events if e.kind in kinds]
    scratches = [event("vanish", t, t, box=[x, 0, w, 720], style="pop") for t, x, w in ((1000, 827, 45), (1400, 208, 8), (2100, 472, 627), (2500, 91, 37))]
    bar, columns = event("appear", 3000, 3200, box=[0, 0, 60, 720], style="slide"), [event("appear", 9500 + t, 9600 + t, box=[t, 0, 240, 720], style="pop") for t in (0, 240, 480)]
    job.events += [*scratches, event("shot", 9400, 12000, made="graphics"), *columns, event("shot", 12000, 14000, made="graphics")]
    bar.start, bar.end = 12500, 12700
    job.events.append(bar)
    sift(job)
    assert not any(e in job.events for e in scratches) and all(e in job.events for e in [*columns, bar])
