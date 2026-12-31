from types import SimpleNamespace

import cv2
import numpy as np

from test_scan import save, textured, view

from pavfmt import brief, cli, finish
from pavfmt.core import Event, Job
from pavfmt.links import pair_effects
from pavfmt.scan import chain, warp

MS = 1000 / 30


def scan(frames, chroma=None, steps=None):
    """Thumbs as the scan keeps them, of a video 20 times as large."""
    luma = np.stack(frames).astype(np.uint8)
    n, h, w = luma.shape
    chroma = np.full((n, h // 2, w // 2, 2), 128, np.uint8) if chroma is None else chroma
    media = SimpleNamespace(width=w * 20, height=h * 20, frame_ms=MS, duration_ms=n * MS, picture_ms=n * MS)
    step = np.zeros((n, 4)) if steps is None else steps
    return SimpleNamespace(luma=luma, chroma=chroma, small=None, ms=np.arange(n) * MS, step=step, media=media)


def job(s, *events):
    of = lambda *kinds: [e for e in events if e.kind in kinds]
    return SimpleNamespace(scan=s, media=s.media, events=list(events), of=of)


def made(s):
    return finish.made(s, 0, len(s.luma), finish.lit(s.luma))


def photo(seed, size=(54, 96)):
    rng = np.random.default_rng(seed)
    big = cv2.resize(rng.normal(128, 60, (size[0] // 4, size[1] // 4)).astype(np.float32), size[::-1], interpolation=cv2.INTER_CUBIC)
    return (big + rng.normal(0, 4, size)).clip(20, 235).astype(np.uint8)


def test_a_page_a_moved_photo_and_living_people_are_told_apart():
    page = np.full((54, 96), 240, np.uint8)
    page[10:14, 10:60] = page[20:40, 50:80] = 30
    pages = [np.roll(page, k, 1) for k in range(40)]
    steps = np.tile((0.5, 0.1, 0.004, 0), (40, 1))
    moved = [warp(photo(1), chain(steps[1 : k + 1])) for k in range(40)]
    alive = [photo(2).copy() for _ in range(40)]
    for k, f in enumerate(alive):
        f[10:50, 20:70] = photo(100 + k // 8)[10:50, 20:70]
    steps *= 20, 20, 1, 1
    assert made(scan(pages)) == {"made": "graphics"}
    assert made(scan(moved, steps=steps)) == {"made": "still"}
    assert made(scan(alive)) == {"made": "scene"}
    assert made(scan(moved[:20], steps=steps[:20])) == {}  # too short to know


def test_bars_and_missing_colour():
    frame = np.full((96, 54), 0, np.uint8)
    frame[20:80] = photo(3, (60, 54))
    s = scan([frame] * 10)
    assert finish.area(s, 0, 10) == {"area": [0, 400, 1080, 1200]} and finish.area(scan([photo(3)] * 10), 0, 10) == {}
    assert finish.grey(s, 0, 10) == {"grey": "plain"}
    colour = s.chroma.copy()
    colour[:, 20:30, 5:15] = 150, 100
    assert finish.grey(scan([frame] * 10, colour), 0, 10) == {}


def test_a_shot_too_dark_to_show_its_edge_has_the_bars_of_the_others():
    frame, dark = np.zeros((2, 96, 54), np.uint8)
    frame[20:80], dark[40:70, 10:40] = photo(3, (60, 54)), photo(4, (30, 30)) // 4 * np.linspace(0.05, 1, 30)
    full = photo(5, (96, 54))
    shots = [Event("picture", "shot", k * 40 * MS, (k + 1) * 40 * MS, data={"n": k + 1}) for k in range(3)]
    j = job(scan([frame] * 40 + [dark] * 40 + [full] * 40), *shots)
    finish.describe(j, j.scan)
    assert [s.data.get("area") for s in shots] == [[0, 400, 1080, 1200]] * 2 + [None]


def test_a_tint_counts_when_it_lies_over_every_view():
    frames = [photo(8)] * 40 + [photo(9)] * 40
    sepia = np.full((80, 27, 48, 2), (118, 138), np.uint8)
    shots = lambda: [Event("picture", "shot", k * 40 * MS, (k + 1) * 40 * MS, data={"n": k + 1, "setup": k + 1}) for k in (0, 1)]
    old = job(scan(frames, sepia), *shots())
    finish.describe(old, old.scan)
    assert [s.data["grey"] for s in old.events] == ["tinted", "tinted"]
    sepia[40:, :10] = 90, 160
    wall = job(scan(frames, sepia), *shots())
    finish.describe(wall, wall.scan)
    assert not any("grey" in s.data for s in wall.events)


def test_a_title_on_black_has_no_bars():
    card = np.zeros((96, 54), np.uint8)
    card[40:56, 10:44:3] = 255
    assert finish.area(scan([card] * 10), 0, 10) == {}


def test_light_that_sinks_is_told_and_a_camera_that_turns_to_a_dark_wall_is_not():
    picture = photo(4).astype(float)
    dim = [picture * g for g in np.r_[np.ones(30), np.linspace(1, 0.4, 60), np.full(30, 0.4)]]
    (event,) = finish.light(scan(dim), 0, 120)
    assert event.kind == "change" and 0.35 < event.data["light"] < 0.5 and abs(event.start - 1000) < 400 and abs(event.end - 3000) < 400
    assert not pair_effects([Event("sound", "effect", event.start, event.start + 50), event], 4000)  # no moment a sound could belong to
    wide = np.hstack([photo(5), photo(6) * 0.3])
    assert finish.light(scan([wide[:, k : k + 96] for k in range(96)]), 0, 96) == []


def test_how_it_ends():
    ball = lambda x: cv2.circle(photo(7).copy(), (int(x), 27), 8, 255, -1)
    ring = [ball(48 + 30 * np.sin(2 * np.pi * k / 60)) for k in range(60)]
    held = ring[:40] + [ring[40]] * 50
    tell = lambda frames, *events: finish.ending(job(scan(frames), *events), finish.blocks(np.stack(frames))).data
    assert tell(ring) == {"loops": True}
    assert tell(ring[:45]) == {}
    assert 1500 < tell(held)["still_for"] < 1800
    said = lambda text: Event("voice", "speech", 0, 1900, data={"text": text})
    assert tell(ring, said("We dig."), said("the machines and")) == {"loops": True, "cut_off": "speech"}
    assert tell(ring, said("We dig."), said("the machines.")) == {"loops": True}
    assert tell(ring, said("we dig"), said("the machines and")) == {"loops": True}  # nobody wrote stops
    assert tell(ring, said("We dig."), said("یہ آخری جملہ ہے۔")) == {"loops": True}
    late = lambda text: Event("voice", "speech", 1500, 1900, data={"text": text})
    assert tell(ring, said("We dig."), late("and I will"), Event("voice", "word", 1500, 1700, data={"text": "and", "sung": True})) == {"loops": True}
    longer = scan(ring[:45])
    longer.media.duration_ms += 2600
    assert finish.ending(job(longer), finish.blocks(np.stack(ring[:45]))).data == {"sound_after": 2600}


def test_the_brief_says_it_once_for_all_shots_and_names_the_exceptions():
    shots = [Event("picture", "shot", k * 1000, k * 1000 + 1000, id=f"S{k + 1:02d}", data={"n": k + 1, "made": "scene", "faces": 0}) for k in range(5)]
    for s in shots[:2]:
        s.data |= {"grey": "plain", "area": [0, 330 + 2 * s.data["n"], 1080, 1250]}
    shots[3].data |= {"made": "graphics", "faces": 1, "people": [{"person": 1, "box": [0, 0, 9, 9], "where": "left"}]}
    said = Event("voice", "speech", 2000, 5000, id="speech1", data={"text": "One two three.", "speaker": "V1"})
    last = Event("picture", "ending", 4000, 5000, id="ending1", data={"still_for": 1000, "cut_off": "speech"})
    source = {"file": "a.mp4", "width": 1080, "height": 1920, "fps": 30, "frames": 150, "duration": 5000, "sound": True}
    lines = brief.Brief({"source": source, "events": [e.to_json() for e in (*shots, said, last)]}, [], 3, 0, 5000).patterns()
    for line in (
        "- Probably drawn or rendered on a computer: S04.",
        "- Black and white: S01-S02.",
        "- Plain bars around the picture, which fills only 0,332,1080,1250: S01-S02.",
        "- Voices: V1 talks 60% of the time in 1 sentence, no face on screen meanwhile in S03, S05.",
        "- Ends: the last picture stands still for 1.0 s, the last sentence breaks off.",
    ):
        assert line in lines, lines


def test_it_runs_after_the_other_stages_and_cannot_take_them_down(tmp_path, monkeypatch):
    path = tmp_path / "a.mp4"
    save(path, [view(textured(1), 1 + k / 200) for k in range(40)] + [view(textured(2))] * 40)
    monkeypatch.setattr(cli, "NEXT", {})
    timeline = cli.measure(Job(path, tmp_path), path, tmp_path)
    kinds = {e["kind"]: e["data"] for e in timeline["events"]}
    assert kinds["ending"]["still_for"] > 1200 and kinds["shot"]["made"] == "still"
    monkeypatch.setattr(finish, "run", lambda job: 1 / 0)
    timeline = cli.measure(Job(path, tmp_path), path, tmp_path)
    assert len([e for e in timeline["events"] if e["kind"] == "shot"]) == 2
    assert any("how it ends failed" in line for line in timeline["warnings"])
