import tracemalloc
import re
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pavfmt.brief import STAGES
from pavfmt.cli import main
from pavfmt.compare import Check, compare, looks_same
from pavfmt.pack import SCHEMA, Pack, tool

SHOTS = [(1, 2000), (2, 3000), (3, 1500), (4, 2500), (5, 1000), (6, 2000)]  # picture, ms


def event(track, kind, start, end=None, err=0, **data) -> dict:
    return {"track": track, "kind": kind, "start": start, "end": start if end is None else end, "conf": 1, "err": err, "by": "", "data": data}


def text(words, start, end, box=(20, 200, 100, 20), **data) -> dict:
    look = {"box": list(box), "height": 20, "colour": "white", "role": "title", "enter": "cut", "exit": "cut"}
    return event("text", "text", start, end, 20, text=words, **look | data)


def effect(at, shape="impact") -> dict:
    return event("sound", "effect", at, at + 100, 5, shape=shape, onset=at, peak=at + 5, level=20)


def beats(late=0, every=500) -> list[dict]:
    rows = [event("music", "beat", t + late, None, 8, down=k % 4 == 0) for k, t in enumerate(range(0, 11900, every))]
    return [event("music", "music", late, 12000, 1000, tempo=60000 / every, key="A minor", or_key="C major"), *rows]


THINGS = [text("hello there", 2500, 4000), text("buy now", 9200, 9900), effect(5000), effect(6510), effect(11000), *beats()]


@pytest.fixture
def pack(tmp_path):
    def make(name: str, shots=SHOTS, things=THINGS, fps=25, links=(), **source) -> Pack:
        folder, events, stills, at = tmp_path / f"{name}.mp4.pavfmt", [], [], 0
        (folder / "stills").mkdir(parents=True)
        for n, (picture, ms) in enumerate(shots, 1):
            events.append(event("picture", "shot", at, at + ms, 20, n=n, colours=["#204060"]))
            events += [event("picture", "cut", at, None, 20, frame=round(at / 40))] if at else []
            image = np.random.default_rng(picture).integers(0, 255, (16, 9, 3), np.uint8)
            Image.fromarray(image).resize((90, 160), Image.Resampling.BICUBIC).save(folder / f"stills/S{n:02d}.webp", quality=90)
            stills.append({"file": f"stills/S{n:02d}.webp", "kind": "stills", "start": at, "end": at + ms, "tokens": 1})
            at += ms
        counts = {}
        for e in (events := sorted(events + list(things), key=lambda e: e["start"])):
            counts[e["kind"]] = counts.get(e["kind"], 0) + 1
            e["id"] = f"S{e['data']['n']:02d}" if e["kind"] == "shot" else f"{e['kind']}{counts[e['kind']]}"
        about = {"file": f"{name}.mp4", "path": f"../{name}.mp4", "tool": "1", "width": 180, "height": 320, "fps": fps, "frames": at * fps // 1000}
        about |= {"duration": at, "sound": True, "measured": list(STAGES)}
        made = Pack(folder, {"version": 1, "source": about | source, "events": events, "links": list(links), "sync": {}, "absent": [], "warnings": [], "pictures": stills})
        made.save()
        return made

    return make


def faults(told: str) -> list[str]:
    return [line for line in told.splitlines() if line[0].isdigit() and ". " in line[:4]]


def moved(things, ms, after=0) -> list[dict]:
    return [e | {"start": e["start"] + ms, "end": e["end"] + ms, "data": e["data"] | {k: e["data"][k] + ms for k in ("onset", "peak") if k in e["data"]}} if e["start"] >= after else e for e in things]


def test_an_unchanged_copy_is_the_same_and_noise_within_the_error_is_no_fault(pack):
    noisy = [e | {"start": e["start"] + (-1) ** n * e["err"], "end": e["end"] + (-1) ** n * e["err"]} for n, e in enumerate(THINGS)]
    told = compare(pack("a"), pack("b", things=noisy))
    assert "same. All" in told and not faults(told)
    assert "Not compared: " in told and "single frames that are lost or shown twice" in told  # a pan with one of them twice is called the same


def test_one_long_shot_is_one_fault_whatever_the_sound_does(pack):
    a = pack("a")
    longer = [(p, ms + 200 * (p == 3)) for p, ms in SHOTS]
    for name, things in (("sound stays", [*moved(THINGS[:2], 200, 6500), *THINGS[2:]]), ("sound follows", moved(THINGS, 200, 6500))):
        told = compare(a, pack(name, longer, things))
        assert len(faults(told)) == 1, told
        assert "S03 is 0.20 s too long" in told and "at 6.50 and not 6.70" in told and "3 cuts after it then fit" in told


def test_a_late_cut_is_told_as_a_cut_and_not_as_two_wrong_lengths(pack):
    told = compare(pack("a"), pack("b", [(1, 2000), (2, 3080), (3, 1420), *SHOTS[3:]]))
    assert len(faults(told)) == 1 and "The cut to S03 is 0.08 s late (2 frames): move it from 5.08 to 5.00" in told


def test_a_pan_that_starts_under_a_wrong_dissolve_is_not_wrong_too(pack):
    pan = lambda start: event("picture", "camera", start, 6450, 50, move="pan_left", amount=80, ease="out", curve=["cubic"])
    a, b = pack("a", things=[pan(5000)]), pack("b", things=[pan(5400)])
    for e in b.timeline["events"]:
        if e["kind"] == "cut" and e["start"] == 5000:
            e |= {"kind": "transition", "end": 5400, "data": {"type": "dissolve"}}
    told = compare(a, b)
    assert len(faults(told)) == 1 and "S03 begins with a dissolve: make it a hard cut" in told, told
    assert len(faults(compare(pack("c", things=[pan(5000)]), pack("d", things=[pan(5400)])))) == 1  # without a dissolve it is late


def test_missing_added_and_swapped_shots_are_named_and_nothing_after_them_is_late(pack):
    a = pack("a", things=[])
    gone = compare(a, pack("gone", SHOTS[:2] + SHOTS[3:], []))
    assert len(faults(gone)) == 1 and "S03 of the original is missing (5.00-6.50" in gone and "put it after your S02" in gone
    held = compare(a, pack("held", [(1, 2000), (2, 4500), *SHOTS[3:]], []))
    assert len(faults(held)) == 1 and "cut to it at 5.00, where your S02 runs on" in held
    added = compare(a, pack("added", [*SHOTS[:2], (9, 800), *SHOTS[2:]], []))
    assert len(faults(added)) == 1 and "S03 (5.00-5.80) is not in the original" in added
    black = compare(a, pack("black", [*SHOTS[:2], (9, 120), (3, 1380), *SHOTS[3:]], []))
    assert len(faults(black)) == 1 and "S03 (5.00-5.12) is not in the original: take it out and start S04 at 5.00" in black, black
    early = compare(a, pack("early", [SHOTS[0], (3, 4500), *SHOTS[3:]], []))
    assert len(faults(early)) == 1 and "S02 of the original is missing" in early and "your S02 starts too early" in early, early
    swap = compare(a, pack("swap", [SHOTS[0], SHOTS[2], SHOTS[1], *SHOTS[3:]], []))
    assert len(faults(swap)) == 1 and "S02 (2.00-3.50) is in the wrong place: it comes after your S03. Move it to 5.00." in swap


def test_another_picture_in_the_same_place(pack):
    told = compare(pack("a"), pack("b", [*SHOTS[:3], (9, 2500), *SHOTS[4:]]))
    assert len(faults(told)) == 1 and "S04 (6.50-9.00) shows another picture" in told
    told = compare(pack("c"), pack("d", [(p + 20, ms) for p, ms in SHOTS]))
    assert not faults(told) and "6 of 6 shots show other pictures. Right if you replaced the footage." in told


def test_a_picture_120_times_as_wide_as_high_can_be_compared():
    strips = np.random.default_rng(1).integers(0, 255, (2, 2, 240, 3), np.uint8)
    alike = Check.liken(strips, strips)
    assert alike.shape == (2, 2) and np.isfinite(alike).all()


def test_a_picture_that_is_scaled_or_darker(pack):
    a, b = pack("a"), pack("b")
    still = b.folder / "stills/S02.webp"
    big = np.random.default_rng(5).integers(0, 255, (48, 27, 3), np.uint8)
    whole = Image.fromarray(big).resize((900, 1600), Image.Resampling.BICUBIC)
    whole.save(a.folder / "stills/S02.webp")
    whole.crop((90, 160, 810, 1440)).resize((900, 1600)).save(still)
    told = compare(a, b)
    assert len(faults(told)) == 1 and "The picture of S02 is framed differently: scale it x0.80." in told, told
    whole.point(lambda v: v * 0.6).save(still)
    a.media = b.media = Film()
    assert "same. All" in compare(a, b)  # only the stills were taken at different moments
    del a.media, b.media
    told = compare(a, b)
    assert "S02 is" in told and "too dark: raise its brightness" in told and "framed" not in told


def test_a_stray_frame_that_splits_a_shot_is_one_fault(pack):
    """What comes after it is the rest of the shot, and nobody should take that out."""
    split = [*SHOTS[:2], (3, 700), (9, 40), (3, 760), *SHOTS[3:]]
    told = compare(pack("a"), pack("b", split))
    assert len(faults(told)) == 1 and "S04 (5.70-5.74) is not in the original: take it out and let your S03 run on." in told, told
    assert told.startswith("b.mp4 (the copy) against a.mp4 (the original): 1 to fix")


def test_a_shot_that_lost_its_beginning_is_one_fault(pack):
    """The most common cut of all. What is said and written in it is all there, only earlier."""
    shots = [(1, 6000), (2, 3000), (3, 2000)]
    said = [event("voice", "word", at, at + 300, 20, text=word) for at, word in zip(range(500, 6000, 900), "every kettle sings when it is hot".split())]
    things = [*said, text("KETTLES", 400, 5500), text("sing along", 3000, 5000, (20, 100, 80, 20)), effect(7000)]
    left = [e | {"start": max(0, e["start"] - 2000), "end": e["end"] - 2000, "data": e["data"] | {k: e["data"][k] - 2000 for k in ("onset", "peak") if k in e["data"]}} for e in things if e["end"] > 2000]
    told = compare(pack("a", shots, things), pack("b", [(1, 4000), *shots[1:]], left))
    assert len(faults(told)) == 1 and "The first 2.00 s of S01 are missing: put 0.00-2.00 of the original before it, at 0.00. The 2 cuts after it then fit." in told, told
    ends = compare(pack("c", shots, things), pack("d", [(1, 4000), *shots[1:]], [e for e in things[:-1] if e["end"] < 4000] + [effect(5000)]))
    assert "S01 is 2.00 s too short: end it 2.00 s later" in ends and "The first" not in ends  # here the end is gone
    frame = compare(pack("e", shots, things), pack("f", [(1, 5960), *shots[1:]], moved(things, -40, 400)))
    assert "S01 is 0.04 s (1 frame) too short: end it" in frame  # so little the words cannot tell


def test_print_in_a_wrong_picture_belongs_to_the_picture(pack):
    wrong = [*SHOTS[:3], (9, 2500), *SHOTS[4:]]
    told = compare(pack("a"), pack("b", wrong, [*THINGS, text("ACME TOURS", 6500, 9000, (40, 250, 60, 10))]))
    assert len(faults(told)) == 1 and "shows another picture" in told
    told = compare(pack("c"), pack("d", wrong, [*THINGS, text("ACME TOURS", 7500, 8500, (40, 250, 60, 10))]))
    assert len(faults(told)) == 2  # this one comes and goes by itself


def test_an_effect_that_goes_along_with_a_slower_move_is_not_wrong_too(pack):
    card = lambda end: event("picture", "move", 3000, end, 20, box_from=[0, 100, 60, 40], box_to=[100, 100, 60, 40], ease="out", curve=["cubic"])
    hit = [{"sound": "effect1", "picture": "move1", "moment": "stop", "point": "onset", "offset": 10, "conf": 0.9, "also": []}]
    a = pack("a", things=[card(3500), effect(3510)], links=hit)
    told = compare(a, pack("b", things=[card(3930), effect(3900)], links=hit))  # the end of a move is only known to 20 ms
    assert len(faults(told)) == 1 and "takes 0.93 s: make it 0.50 s" in told
    assert len(faults(compare(a, pack("c", things=[card(3930), effect(3700)], links=hit)))) == 2


def test_lost_colour_is_told_with_the_factor_that_brings_it_back(pack):
    a, b = pack("a"), pack("b")
    full = np.asarray(Image.open(a.folder / "stills/S02.webp").convert("YCbCr")).astype(float)
    pale = full.copy()
    pale[..., 1:] = 128 + 0.4 * (full[..., 1:] - 128)
    Image.fromarray(pale.round().astype(np.uint8), "YCbCr").convert("RGB").save(b.folder / "stills/S02.webp", lossless=True)
    told = compare(a, b)
    factor = float(re.search(r"S02 has too little colour: saturation x(\d+\.\d+)", told)[1])
    assert len(faults(told)) == 1 and abs(factor - 2.5) < 0.15, told


def test_where_a_shot_looks_different_and_in_which_colour(pack):
    a, b = pack("a"), pack("b")
    still = np.asarray(Image.open(a.folder / "stills/S02.webp").convert("RGB")).copy()
    still[60:100, 20:50] = (20, 200, 60)  # a green plate at 40,120, 60 wide and 80 high, that the original does not have
    still[60:100, 50:60] = (200, 30, 200)  # and a pink one right beside it
    Image.fromarray(still).save(b.folder / "stills/S02.webp", lossless=True)
    told = compare(a, b)
    rows = [line for line in faults(told) if "S02 looks different at" in line]
    assert len(faults(told)) == len(rows) == 2 and "yours is green" in told and "yours is pink" in told or "purple" in told, told
    a.media, b.media = Film(), Film(40, 120, 80, 80)
    assert len(faults(compare(a, b))) == 2  # the frames say so too
    b.media = Film()
    assert "same. All" in compare(a, b)  # only the stills were taken at different moments


def test_a_plate_that_shades_is_one_part(pack):
    a, b = pack("a"), pack("b")
    still = np.asarray(Image.open(a.folder / "stills/S02.webp").convert("RGB")).copy()
    still[20:140, 20:50] = np.linspace((20, 240, 90), (10, 110, 40), 120)[:, None]
    Image.fromarray(still).save(b.folder / "stills/S02.webp", lossless=True)
    assert len(faults(compare(a, b))) == 1


def test_a_text_of_another_colour_is_told_once(pack):
    a, b = pack("a"), pack("b", things=[text("hello there", 2500, 4000, colour="#ffd400"), *THINGS[1:]])
    still = np.asarray(Image.open(a.folder / "stills/S02.webp").convert("RGB")).copy()
    for folder, ink in ((a.folder, (255, 255, 255)), (b.folder, (255, 212, 0))):
        still[100:110, 10:60] = ink
        Image.fromarray(still).save(folder / "stills/S02.webp", lossless=True)
    told = compare(a, b)
    assert len(faults(told)) == 1 and "is yellow: make it white" in told, told


def test_a_misread_text_in_a_shot_that_is_too_dark(pack):
    a, b = pack("a"), pack("b", things=[*THINGS, text("A", 2200, 4800, (100, 60, 30, 20))])
    still = np.asarray(Image.open(a.folder / "stills/S02.webp").convert("RGB"))
    Image.fromarray((still * 0.7).astype(np.uint8)).save(b.folder / "stills/S02.webp", lossless=True)
    a.media, b.media = Film(), Film()
    b.media.image = (b.media.image * 0.7).astype(np.uint8)
    told = compare(a, b)
    assert len(faults(told)) == 1 and "S02 is" in told and "too dark" in told, told


def test_a_missing_text_is_not_told_as_a_difference_of_the_picture_too(pack):
    a, b = pack("a"), pack("b", things=THINGS[1:])
    still = np.asarray(Image.open(a.folder / "stills/S02.webp").convert("RGB")).copy()
    still[100:110, 10:60] = 255
    Image.fromarray(still).save(a.folder / "stills/S02.webp", lossless=True)
    told = compare(a, b)
    assert len(faults(told)) == 1 and "“hello there” is missing" in told, told


def test_texts(pack):
    a = pack("a")
    told = compare(a, pack("gone", things=THINGS[1:]))
    assert len(faults(told)) == 1 and "Text “hello there” is missing: show it 2.50-4.00 at 20,200,100,20" in told
    wrong = [text("hello there", 2900, 4000, (20, 230, 100, 20), colour="#ffd400"), text("buy cow", 9200, 9900)]
    told = "\n".join(faults(compare(a, pack("wrong", things=wrong + THINGS[2:]))))
    assert "comes 0.40 s late: start it at 2.50, not 2.90" in told and "move it 30 px up" in told
    assert "is yellow: make it white" in told and "should read “buy now”" in told and len(told.splitlines()) == 4


def test_a_counter_read_as_one_chain_or_as_single_texts_is_the_same(pack):
    single = [text("LIVES 9 of 4", 0, 2600), text("LIVES 7 of 4", 2600, 5200), text("LIVES 4 of 4", 5200, 9800)]
    chain = text("LIVES 9 → 7 → 4 of 4", 0, 6400, counts={"from": "9", "to": "4", "stays": [["9", 8, 2600], ["7", 2600, 5200], ["4", 5200, 5300]]})
    a, b = pack("a", things=single), pack("b", things=[chain, text("LIVES 4 of 4", 5200, 9800)])  # the last number was read twice
    assert "same. All" in compare(a, b) and "same. All" in compare(b, a)
    late = [text("LIVES 9 of 4", 0, 2600), text("LIVES 7 of 4", 2600, 6200), text("LIVES 4 of 4", 6200, 9800)]
    told = compare(pack("c", things=late), b)
    assert "“LIVES 4 of 4”" in told and "should read" not in told, told
    runs = text("0 → 100", 1000, 3000, counts={"from": "0", "to": "100", "stays": [["100", 2400, 3000]]})  # it runs, and only the end stands still
    assert "same. All" in compare(pack("d", things=[runs]), pack("e", things=[runs]))


class Film:
    """Frames that hold one still picture, with something else in a box when asked, and a hum with a knock at `knock` ms."""

    width, height, frame_ms, has_picture = 180, 320, 40, True

    def __init__(self, *box, knock=None, without=(0, 0)):
        self.sound = np.random.default_rng(3).normal(0, 0.02, 12 * 48000).astype(np.float32)
        self.sound = np.delete(self.sound, slice(*(ms * 48 for ms in without)))
        if knock is not None:
            self.sound[knock * 48 : knock * 48 + 480] *= 2.5  # 10 ms, 8 dB over the hum
        self.times = np.arange(300) * 40.0
        self.image = np.random.default_rng(7).integers(0, 255, (32, 18, 3), np.uint8).repeat(10, 0).repeat(10, 1)
        if box:
            x, y, w, h = box
            self.image[y : y + h, x : x + w] = 255 - self.image[y : y + h, x : x + w]

    def write(self, y: int) -> "Film":
        """Something like a line of letters at 20,y, 100 wide and 20 high, light on a dark plate."""
        self.image[y - 4 : y + 24, 16:124] = 20
        self.image[y : y + 20, 20:120] = np.random.default_rng(1).integers(0, 2, (4, 20)).repeat(5, 0).repeat(5, 1)[..., None] * 230
        return self

    def audio(self, rate, channels, start=0, end=12000):
        assert 0 <= start <= end, "a stretch of negative length"
        return self.sound[round(start * 48) : round(end * 48), None]

    def frames(self, start=0, end=12000, pick=(), width=None):
        yield from (SimpleNamespace(index=i, ms=self.times[i], image=self.image) for i in sorted(pick) if start <= self.times[i] < end)


class Plates(Film):
    """A plate that slides to the right from 2.5 to 3.5 s, over footage that was shot again: alike, never the same."""

    def __init__(self, seed: int, slides=True):
        super().__init__()
        self.slides, self.ground = slides, np.clip(120 + np.random.default_rng(seed).normal(0, 14, (320, 180, 3)), 0, 255).astype(np.uint8)

    def frames(self, start=0, end=12000, pick=(), width=None):
        for i in sorted(pick):
            image = self.ground.copy()
            x = 20 + round(90 * np.clip((self.times[i] - 2500) / 1000, 0, 1)) * self.slides
            image[100:150, x : x + 50] = (30, 60, 220)
            if start <= self.times[i] < end:
                yield SimpleNamespace(index=i, ms=self.times[i], image=image)


def test_a_move_that_only_one_pack_has_is_looked_up_in_the_frames(pack):
    slide = event("picture", "move", 2500, 3500, 20, box_from=[20, 100, 50, 50], box_to=[110, 100, 50, 50], ease="linear", curve=["linear"])
    a, b = pack("a", things=[slide]), pack("b", things=[])
    a.media, b.media = Plates(1), Plates(2)
    assert "same. All" in compare(a, b)  # it moves in both
    b.media = Plates(2, slides=False)
    assert len(faults(compare(a, b))) == 1


def test_noise_in_a_flat_place_is_no_difference_and_a_faint_letter_is():
    """Filmed print: hardly any contrast, and encoding it again moves every pixel by a few levels."""
    noise = lambda seed: np.random.default_rng(seed).normal(0, 3, (36, 144, 3))
    flat = 110 + np.random.default_rng(1).normal(0, 3, (36, 144, 1)) + np.zeros(3)
    one, two = (np.clip(flat + noise(k), 0, 255).astype(np.uint8) for k in (2, 3))
    assert looks_same(one, two)
    two[9:27, 60:66] += 40  # one stroke more, grey on grey
    assert not looks_same(one, two)
    warm = np.where(np.arange(144)[None, :, None] < 72, (150, 100, 90), (80, 110, 140)) + np.zeros((36, 1, 1))
    grey = warm.mean(2, keepdims=True) + 0.4 * (warm - warm.mean(2, keepdims=True))
    assert not looks_same(warm.astype(np.uint8), grey.astype(np.uint8))  # less colour everywhere, and on average none of it


def test_a_damaged_frame_does_not_stop_the_comparison(pack):
    a, b = pack("a"), pack("b")
    b.timeline["pictures"], b.media = [], Film()
    b.media.frames = lambda width, pick: (SimpleNamespace(index=i, image=np.zeros((400, 225, 3), np.uint8)) for i in sorted(pick)[1:])
    assert "6 of 6 shots" in compare(a, b)


def test_the_frames_overrule_a_text_that_was_misread(pack):
    a, b = pack("a"), pack("b", things=[text("hello thore", 2700, 4000, (20, 230, 100, 20)), *THINGS[1:]])
    assert len(faults(compare(a, b))) == 2  # no video, so nobody can say better
    a.media = b.media = Film()
    assert "same. All" in compare(a, b)
    b.media = Film(60, 205, 20, 10)
    assert len(faults(compare(a, b))) == 2


def test_a_moved_text_is_found_again_in_the_picture(pack):
    """The pack of the original has the text 30 px too high. The frames know better."""
    a = pack("a", things=[text("hello there", 2500, 4000, (20, 170, 100, 20)), *THINGS[1:]])
    b = pack("b", things=[text("hello there", 2500, 4000, (20, 250, 100, 20)), *THINGS[1:]])
    a.media, b.media = Film().write(200), Film().write(250)
    told = compare(a, b)
    assert len(faults(told)) == 1 and "is in the wrong place: move it 50 px up, to 20,200,100,20" in told, told
    b.media = Film().write(200)
    assert "same. All" in compare(a, b)  # there it is in the same place


def test_a_text_that_slides_to_the_wrong_place_is_one_fault(pack):
    slide = lambda y: event("picture", "move", 2100, 2600, 20, box_from=[20, 320, 100, 20], box_to=[20, y, 100, 20], ease="out", curve=["cubic"])
    at = lambda y: [slide(y), text("hello there", 2500, 4000, (20, y, 100, 20), enter="slide"), *THINGS[1:]]  # it can be read only at the end of its way
    told = compare(pack("a", things=at(200)), pack("b", things=at(250)))
    assert len(faults(told)) == 1 and "is in the wrong place" in told, told


def test_another_word_is_not_missed_when_one_pack_has_the_wrong_place(pack):
    a = pack("a", things=[text("hello there", 2500, 4000, (20, 120, 100, 20)), *THINGS[1:]])
    b = pack("b", things=[text("hello thore", 2500, 4000, (20, 200, 100, 20)), *THINGS[1:]])
    a.media, b.media = Film().write(200), Film().write(200)
    b.media.image[200:220, 60:80] = 20  # one letter is another
    assert "should read “hello there”" in compare(a, b)


def test_the_sound_overrules_an_effect_that_was_heard_in_only_one(pack):
    a, b = pack("a"), pack("b", things=[*THINGS, effect(8000)])
    assert "Sound at 8.00 is not in the original" in compare(a, b)
    a.media = b.media = Film()
    assert "same. All" in compare(a, b)
    b.media = Film(knock=8000)
    assert len(faults(compare(a, b))) == 1


def test_a_sound_after_the_end_of_the_original_is_told(pack):
    longer = [*SHOTS[:-1], (6, 3500)]
    a, b = pack("a"), pack("b", longer, [*THINGS, effect(13_000)])
    a.media, b.media = Film(), Film()
    b.media.sound = np.concatenate([b.media.sound, b.media.sound[: round(1.5 * 48000)]])
    told = compare(a, b)
    assert "S06 is 1.50 s too long" in told and "Sound at 13.00 is not in the original" in told, told
    assert "the original above, the copy below" in compare(a, b, 2)


def test_a_stretch_that_is_quieter_is_told_from_when_to_when_and_by_how_much(pack):
    a, b = pack("a"), pack("b")
    a.media, b.media = Film(), Film()
    b.media.sound[9 * 48000 :] *= 10**-0.5
    told = compare(a, b)
    assert len(faults(told)) == 1 and "The sound is 10 dB too quiet from 9.00 to the end: raise it there." in told, told
    a.media.sound[11 * 48000 :] *= 0.001
    b.media.sound[11 * 48000 :] *= 0.001
    assert "10 dB too quiet from 9.00 to the end" in compare(a, b)  # what follows cannot be heard
    a.media = Film()
    b.media.sound = a.media.sound / 2
    assert "same. All" in compare(a, b)  # all of it: that is the loudness of the whole, which the packs say
    b.media.sound[3 * 48000 : 5 * 48000] *= 2
    assert "The sound is 6 dB too loud from 3.00 to 5.00, on top of the whole: lower it there." in compare(a, b)


def test_a_quieter_end_after_a_missing_shot_is_told_on_both_clocks(pack):
    a, b = pack("a", things=[]), pack("b", SHOTS[:2] + SHOTS[3:], [])
    a.media, b.media = Film(), Film(without=(5000, 6500))
    b.media.sound[round(7.5 * 48000) :] *= 10**-0.5
    told = compare(a, b)
    assert len(faults(told)) == 2 and "10 dB too quiet from 7.50 to the end (9.00-12.00 in the original)" in told, told


def test_what_a_quieter_stretch_hides_is_not_missing_and_a_missing_sound_is_no_quieter_stretch(pack):
    loud = lambda lufs: event("sound", "loudness", 0, 12000, lufs=lufs)
    a, b = pack("a", things=[*THINGS, loud(-20.0)]), pack("b", things=[*THINGS[:4], *THINGS[5:], loud(-22.0)])
    a.media, b.media = Film(knock=11000), Film(knock=11000)
    b.media.sound[9 * 48000 :] *= 10**-0.5
    told = compare(a, b)
    assert len(faults(told)) == 1 and "10 dB too quiet from 9.00" in told, told  # neither the sound at 11.00 nor the whole is a fault of its own
    word = event("voice", "word", 3000, 3900, 20, text="hello")
    a, b = pack("c", things=[*THINGS, word]), pack("d")
    a.media, b.media = Film(), Film()
    b.media.sound[3000 * 48 : 3900 * 48] = 0
    told = compare(a, b)
    assert len(faults(told)) == 1 and "“hello” is not said" in told, told
    b.media.sound[5000 * 48 : 8000 * 48] = 0
    assert "There is no sound from 5.00 to 8.00" in compare(a, b)


class Drawn(Film):
    """A drawing in which one thing comes after the other: `until` then it shows what nothing later shows."""

    def __init__(self, until=1000):
        super().__init__()
        self.until = until

    def frames(self, start=0, end=12000, pick=(), width=None):
        for i in sorted(pick):
            if start <= self.times[i] < end:
                yield SimpleNamespace(index=i, ms=self.times[i], image=self.image if self.times[i] >= self.until else 255 - self.image[::-1, ::-1])


@pytest.mark.parametrize("moment, other", [(1480.0, 0.0), (1000.0, 960.0)])
def test_two_stills_are_held_against_each_other_at_the_same_moment(pack, moment, other):
    a, b = pack("a"), pack("b")
    for p, first in ((a, moment), (b, other)):  # the sheets of each pack show their own moment of the first shot
        p.timeline["pictures"] = [{"file": "sheets/01.webp", "kind": "sheets", "start": 0, "end": 12000, "times": [first, 3000.0, 6000.0, 9000.0]}]
    a.media = b.media = Drawn()
    told = compare(a, b)
    assert "same. All" in told, told
    b.media = Drawn(until=2000)  # and where it really is another picture, that is told
    assert "S01 (0.00-2.00) shows another picture" in compare(a, b)


TURNS = [*SHOTS[:2], (3, 700), (8, 300), (9, 500), *SHOTS[3:]]  # in the third shot the camera turns fast, twice


class Turns(Film):
    """Another picture in every shot, and after every turn."""

    def frames(self, start=0, end=12000, pick=(), width=None):
        ends = np.cumsum([ms for _, ms in TURNS])
        for i in sorted(pick):
            if start <= self.times[i] < end:
                yield SimpleNamespace(index=i, ms=self.times[i], image=np.random.default_rng(int(np.searchsorted(ends, self.times[i], "right"))).integers(0, 255, (32, 18, 3), np.uint8).repeat(10, 0).repeat(10, 1))


class Logo(Turns):
    """The same film with a mark in the corner. What it lies over changes its colour."""

    def frames(self, *args, **asked):
        for f in super().frames(*args, **asked):
            f.image[250:300, 120:160] = 0.8 * np.uint8([250, 250, 250]) + 0.2 * f.image[250:300, 120:160]
            yield f


def test_a_mark_over_the_whole_film_is_one_fault_and_proves_no_other(pack):
    pan = event("picture", "camera", 2500, 4000, 20, move="pan_right", amount=60)
    a, b = pack("a", TURNS, [*THINGS, pan]), pack("b", TURNS)
    a.media, b.media = Turns(), Logo()
    for p in (a, b):
        p.timeline["pictures"] = [{"file": "sheets/01.webp", "kind": "sheets", "start": 0, "end": 12000, "times": [e["start"] + 200.0 for e in p.timeline["events"] if e["kind"] == "shot"]}]
    told = compare(a, b)
    assert len(faults(told)) == 1 and "looks different at" in told and "The same for" in told, told
    b.media = Turns()
    assert "same. All" in compare(a, b)


def test_a_cut_seen_in_one_of_two_same_films_is_no_fault(pack):
    """A camera that turns fast looks like a cut in one file, and not in the other."""
    a, b = pack("a"), pack("b", TURNS)
    a.media = b.media = Turns()
    for p in (a, b):
        p.timeline["pictures"] = [{"file": "sheets/01.webp", "kind": "sheets", "start": 0, "end": 12000, "times": [e["start"] + 200.0 for e in p.timeline["events"] if e["kind"] == "shot"]}]
    told = compare(a, b)
    assert "same. All" in told, told


class Wide(Film):
    """The same hum with something else on each side, `swapped` or the same on both."""

    def __init__(self, swapped=False, mono=False):
        super().__init__()
        apart = np.random.default_rng(5).normal(0, 0.01, len(self.sound)).astype(np.float32) * (not mono)
        self.both = np.stack([self.sound + apart, self.sound - apart], 1)[:, :: -1 if swapped else 1]

    def audio(self, rate, channels, start=0, end=12000):
        both = self.both[round(start * 48) : round(end * 48)]
        return both[:: 48000 // rate] if channels == 2 else both.mean(1, keepdims=True)


def test_a_stop_in_a_camera_move_is_one_fault(pack):
    """The camera stands while the picture does, so its move is shorter, smaller and another one."""
    pan = lambda start, end, amount: event("picture", "camera", start, end, 20, move="pan_right", amount=amount)
    stop = event("picture", "freeze", 3500, 4000, 20)
    told = compare(pack("a", things=[*THINGS, pan(2500, 4800, 300)]), pack("b", things=[*THINGS, pan(2500, 3500, 120), stop]))
    assert len(faults(told)) == 1 and "picture frozen" in told, told
    told = compare(pack("c", things=[*THINGS, pan(2500, 4800, 300), pan(7000, 8500, 300)]), pack("d", things=[*THINGS, pan(2500, 3500, 120), stop, pan(7000, 8500, 120)]))
    assert len(faults(told)) == 2 and "(7.00-8.50), which is too little" in told, told  # far from the stop it is a fault of its own


def test_the_sound_of_another_film_is_one_fault(pack):
    """It would be told as a wrong tempo, wrong words, too loud here and too quiet there."""
    a, b = pack("a"), pack("b", things=[*THINGS[:2], *(effect(at) for at in (900, 4100, 7700, 10_200))])
    a.media, b.media = Film(), Film()
    for film, seed in ((a.media, 1), (b.media, 2)):
        film.sound *= 10 ** (np.random.default_rng(seed).uniform(-1, 0, 48).repeat(12_000))
    told = compare(a, b)
    assert len(faults(told)) == 1 and "All of the sound is another one" in told and "Not compared: what is said and heard" in told, told
    b.media.sound[:] = 0.3 * np.roll(a.media.sound, 9600)  # quieter and late it is still the same one
    assert "another one" not in compare(a, b)


def test_sides_that_are_swapped_or_gone(pack):
    a, b = pack("a"), pack("b")
    a.media, b.media = Wide(), Wide()
    assert "same. All" in compare(a, b)
    b.media = Wide(swapped=True)
    assert "1 to fix" in compare(a, b) and "Left and right are the wrong way round" in compare(a, b)
    b.media = Wide(mono=True)
    assert "1 to fix" in compare(a, b) and "the same on both sides" in compare(a, b)
    a.media = Wide(mono=True)
    assert "same. All" in compare(a, b)
    a.media, b.media = Wide(), Wide()
    b.media.both = np.roll(b.media.both, 9600, 0)  # all of it comes 0.2 s late: two sides it still has
    assert "both sides" not in compare(a, b)
    b.media = Wide()
    b.media.both = b.media.both * 0.2  # much quieter has two sides too
    assert "both sides" not in compare(a, b)
    b.media = Wide(swapped=True)
    b.media.both = b.media.both * 0.35
    assert "Left and right are the wrong way round" in compare(a, b)


def test_sound_right_after_a_missing_shot_is_compared_on_its_own_side_of_the_edit(pack):
    a, b = pack("a", things=[]), pack("b", SHOTS[:2] + SHOTS[3:], [effect(5030)])
    a.media, b.media = Film(), Film(without=(5000, 6500))
    told = compare(a, b)
    assert len(faults(told)) == 1 and "S03 of the original is missing" in told


def test_sound_that_is_late_as_a_whole_and_one_effect_that_is_early(pack):
    a = pack("a")
    late = compare(a, pack("late", things=[*THINGS[:5], *beats(80)]))
    assert len(faults(late)) == 1 and "The music is 0.08 s late: move all of it 0.08 s earlier" in late
    everything = compare(a, pack("all", things=[*THINGS[:2], *moved(THINGS[2:], 120)]))
    assert len(faults(everything)) == 1 and "All sound is 0.12 s late" in everything
    alone = [e for e in THINGS if e["kind"] != "effect"] + [effect(6510)]  # one effect has no group of its own
    together = compare(pack("c", things=alone), pack("d", things=[*THINGS[:2], *moved(alone[2:], 120)]))
    assert len(faults(together)) == 1 and "All sound is 0.12 s late" in together
    burst = [*(effect(at) for at in (3000, 5010, 7400, 9030)), *(effect(at, "click") for at in (5600, 5690, 5770, 5920))]  # closer together than they are late
    assert len(faults(compare(pack("e", things=burst), pack("f", things=moved(burst, 150))))) == 1
    early = compare(a, pack("early", things=[*THINGS[:3], effect(6410), *THINGS[4:]]))
    assert len(faults(early)) == 1 and "The impact at 6.41 is 0.10 s early: move it to 6.51" in early


def test_sound_that_slowly_runs_away_from_a_long_video_is_one_fault(pack):
    shots = [(n, 8000 + 500 * (n % 3)) for n in range(30)]  # over four minutes
    word = lambda n, at: event("voice", "word", at, at + 300, 20, text=f"word{n}")
    say = lambda rate: [*(word(n, (2000 + 6100 * n) * rate) for n in range(38)), *(effect((5000 + 21000 * n) * rate) for n in range(11))]
    told = compare(pack("a", shots, say(1)), pack("b", shots, say(0.999)))
    assert len(faults(told)) == 1 and "The sound runs 0.10% too fast" in told and "0.26 s early at the end" in told, told
    late = say(1)[:20] + [e | {"start": e["start"] + 300, "end": e["end"] + 300} for e in say(1)[20:38]] + say(1)[38:]
    assert "runs 0." not in compare(pack("c", shots, say(1)), pack("d", shots, late))  # half of the words are late, which is no drift


def test_one_long_take_that_runs_a_little_fast_with_its_sound_has_no_wrong_sound(pack):
    word = lambda n, at: event("voice", "word", at, at + 300, 20, text=f"word{n}")
    say = lambda rate: [*(word(n, (2000 + 6100 * n) * rate) for n in range(38)), *(effect((5000 + 21000 * n) * rate) for n in range(11))]
    film = pack("a", [(1, 240_000)], say(1), fps=23.976)
    told = compare(film, pack("b", [(1, 240_000 / 1.001)], say(1 / 1.001), fps=24))
    assert "The sound runs" not in told and not any("word" in line or "impact" in line for line in faults(told)), told
    assert "The sound runs 0.10% too fast" in compare(film, pack("c", [(1, 240_000)], say(1 / 1.001), fps=23.976))
    assert "The sound runs 0.10% too fast" in compare(film, pack("d", [(1, 239_000)], say(1 / 1.001), fps=23.976))  # cut short, not played faster


def test_the_speed_of_a_long_talk_is_found_in_little_memory(pack):
    talk = lambda rate: [event("voice", "word", at * rate, (at + 200) * rate, 20, text=f"word{at}") for at in range(0, 1_200_000, 400)]
    a, b = pack("a", [(1, 1_200_000)], talk(1)), pack("b", [(1, 960_000)], talk(0.8))
    tracemalloc.start()
    told = compare(a, b)
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert "1.25x too fast: slow it down to 0.800x" in told and most < 60e6, (told, most)


def test_speed_size_and_rate_are_one_line_each(pack):
    a = pack("a")
    fast = lambda e: e | {"start": e["start"] / 1.25, "end": e["end"] / 1.25, "data": e["data"] | {k: e["data"][k] / 1.25 for k in ("onset", "peak") if k in e["data"]}}
    things = [fast(e) for e in THINGS[:5]] + beats(every=400)
    told = compare(a, pack("fast", [(p, ms / 1.25) for p, ms in SHOTS], things))
    assert len(faults(told)) == 1 and "1.25x too fast: slow it down to 0.800x" in told, told
    told = compare(a, pack("faster", [(p, ms / 1.25) for p, ms in SHOTS], [*things, effect(4000, "whoosh"), event("picture", "camera", 2000, 3000, 20, move="pan_left", amount=60)]))
    assert len(faults(told)) == 1 and "Not compared: effects and levels of the sound, camera moves and stops until the speed is right" in told, told
    assert "3 of 3 sound effects" in told  # the fourth could not be judged, so it is not said to fit
    half = [e | {"data": e["data"] | {"box": [v / 2 for v in e["data"]["box"]], "height": 10}} if e["kind"] == "text" else e for e in THINGS]
    told = compare(a, pack("half", things=half, width=90, height=160))
    assert len(faults(told)) == 1 and "The picture is 90x160: make it 180x320." in told
    told = compare(a, pack("rate", fps=30))
    assert len(faults(told)) == 1 and "30 frames a second: make it 25" in told


def test_two_different_edits_are_set_side_by_side(pack):
    quick = [(n + 30, 400 + 10 * (n % 5)) for n in range(30)]
    told = compare(pack("a"), pack("b", quick, [text("sale", 0, 900)]))
    assert told.startswith("Not a copy: 0 of 30 shots of b.mp4 are in a.mp4") and not faults(told)
    assert "| median shot | 2.00 s | 0.42 s |" in told and "| first cut | 2.00 | 0.40 |" in told
    assert "| first text | 2.50 | 0.00 |" in told and "voices" not in told


def test_captions_without_spaces_are_set_side_by_side_by_their_signs(pack):
    quick = [(n + 30, 400 + 10 * (n % 5)) for n in range(30)]
    captions = lambda words: [text(words, 1000 * k, 1000 * k + 900, role="caption") for k in range(5)]
    told = compare(pack("a", things=captions("今天天气很好")), pack("b", quick, captions("so good today")))
    assert "| captions | 6 characters at a time" in told and "| 3 words at a time" in told, told


def test_a_fault_is_shown_side_by_side(pack):
    a, b = pack("a"), pack("b", SHOTS[:2] + SHOTS[3:], moved(THINGS, -1500, 6500))
    a.media, b.media = Film(), Film(without=(5000, 6500))
    b.media.sound[round(7.5 * 48000) :] *= 10**-0.5
    told = compare(a, b)
    assert "1. S03 of the original is missing" in told and "2. The sound is 10 dB too quiet" in told, told
    assert "Nothing else differs" in told and "--show 1" in told
    first, file = compare(a, b, 1).splitlines()
    assert first.startswith("1. S03 of the original is missing") and "the original above, the copy below" in file
    above, below = np.split(np.asarray(Image.open(file.split(" · ")[0]).convert("L")), 2)
    assert above.mean() > 2 * below.mean()  # the copy has no picture to set against the missing shot, only what stands beside it
    sound = np.asarray(Image.open(compare(a, b, 2).splitlines()[1].split(" · ")[0]).convert("L"), float)
    above, below = np.split(sound[:, -400:], 2)  # the quiet end: on one scale the copy is darker
    assert above[200:400].mean() > 1.1 * below[200:400].mean()
    with pytest.raises(SystemExit, match="no fault 9"):
        compare(a, b, 9)
    assert [line[:3] for line in compare(a, b, 0).splitlines()[::2]] == ["1. ", "2. "] == [line[:3] for line in compare(a, b, 1, 2).splitlines()[::2]]


def test_when_nothing_is_wrong_no_picture_is_offered(pack):
    told = compare(pack("a"), pack("b"))
    assert "--show" not in told and "Nothing else differs" not in told and "the two briefs add nothing" in told


def test_faults_to_show_are_named_in_any_way(pack, capsys, monkeypatch):
    a, b = (str(pack(name).folder) for name in "ab")
    monkeypatch.setattr("pavfmt.compare.compare", lambda one, two, *show: f"{one.folder.name[0]}{two.folder.name[0]} {show}")
    for words, meant in ((["--show", "2", a, b], (2,)), ([a, b, "--show", "1", "3"], (1, 3)), ([a, b, "--show", "1,3"], (1, 3)), ([a, "--show=all", b], (0,)), ([a, b], ())):
        main(["compare", *words])
        assert capsys.readouterr().out.strip() == f"ab {meant}", words


def test_a_sound_file_is_refused_in_words(pack):
    a, b = pack("a"), pack("b")
    b.timeline["source"] |= {"picture": False, "width": 0, "height": 0}
    with pytest.raises(SystemExit, match="b.mp4 has no picture, only sound"):
        compare(a, b)


def test_packs_of_two_versions_are_not_compared_and_the_old_one_is_named(pack, tmp_path):
    """What only one version can measure would be told as a fault of the copy."""
    a, b = pack("it's a"), pack("b", tool=tool())
    b.timeline["version"] = SCHEMA
    (tmp_path / "it's a.mp4").write_bytes(b"film")
    with pytest.raises(SystemExit) as told:
        compare(a, b)
    (line,) = re.findall("`(.+?)`", str(told.value))
    assert line.startswith("pavfmt ") and "it's a.mp4" in line and line.endswith(" --again") and "b.mp4" not in line, told.value
    (tmp_path / "it's a.mp4").unlink()
    with pytest.raises(SystemExit, match="it's a.mp4, whose video is gone"):
        compare(a, b)
    a.timeline["version"], a.timeline["source"]["tool"] = SCHEMA, tool()
    assert "same. All" in compare(a, b)


def test_command(pack, capsys):
    a, b = pack("a"), pack("b")
    (a.folder / "brief.md").write_text("mine", "utf-8")
    main(["compare", str(a.folder), str(b.folder)])
    assert (a.folder / "brief.md").read_text("utf-8") == "mine"  # comparing changes no pack
    assert "same. All" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="two"):
        main(["compare", str(a.folder)])
