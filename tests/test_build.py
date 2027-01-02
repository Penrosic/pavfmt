"""A project that plays the edit, from tiny videos drawn here."""

from __future__ import annotations

import base64
import io
import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_pack import event, timeline

from pavfmt import browser, layers, lettering
from pavfmt.browser import render
from pavfmt.build import PLAYER, build
from pavfmt.cli import main
from pavfmt.media import Media
from pavfmt.pack import Pack

W, H, FPS = 240, 160, 20
GROUND = cv2.GaussianBlur(np.random.default_rng(3).integers(0, 255, (H, W, 3), np.uint8), (0, 0), 3) // 2 + 60
CARD = (70, 50, 60, 40)


def made(tmp_path, draw, events, count=30):
    """A pack of a video whose frame n is what `draw` makes of the ground."""
    path = tmp_path / "clip.mp4"
    with av.open(str(path), "w") as box:
        v = box.add_stream("libx264", rate=FPS, width=W, height=H, pix_fmt="yuv444p", options={"crf": "4", "preset": "ultrafast"})
        for n in range(count):
            box.mux(v.encode(av.VideoFrame.from_ndarray(np.asarray(draw(Image.fromarray(GROUND.copy()), n)), "rgb24")))
        box.mux(v.encode())
    media = Media(path)
    line = timeline([event("shot", 0, media.duration_ms, id="S01", n=1), *events])
    line["source"] |= {"file": path.name, "path": "../clip.mp4", "width": W, "height": H, "fps": FPS, "duration": media.duration_ms}
    pack = Pack(tmp_path / "clip.mp4.pavfmt", line)
    pack.save()
    return pack


def read(pack, folder="html"):
    """The scene, and the frames of the stand-in."""
    page = (pack.folder / "build" / folder / "index.html").read_text("utf-8")
    text = re.sub(r"^\s*//.*$", "", re.search(r"const scene = (\{.*?\n\});", page, re.S)[1], flags=re.M)
    scene = json.loads(re.sub(r",(\s*[}\]])", r"\1", re.sub(r"(?<=[{,\s])(\w+): ", r'"\1": ', text)))
    with av.open(io.BytesIO(base64.b64decode(re.search(r'"film\.mp4": "data:video/mp4;base64,(.+?)"', page)[1]))) as box:
        return scene, [f.to_ndarray(format="rgb24") for f in box.decode(video=0)]


def sliding(image, n, start=5, last=15):
    """A red card that comes in from the left at a steady pace."""
    x, y, w, h = CARD
    if n >= start:
        x = round(x - (x + w) * (1 - min(1, (n - start) / (last - start))))
        ImageDraw.Draw(image).rectangle([x, y, x + w - 1, y + h - 1], fill=(220, 40, 40))
    return image


def slide(to=CARD, **more):
    return event("move", 250, 750, id="move1", box_from=[-60, 50, 60, 40], box_to=list(to), ease="linear", curve=["linear"], colour="#dc2828", **more)


def test_a_card_is_cut_out_with_its_move_and_gone_from_the_stand_in(tmp_path):
    pack = made(tmp_path, sliding, [slide(), event("appear", 250, 750, id="appear1", box=list(CARD), style="slide")])
    said = build(str(pack.folder))
    scene, film = read(pack)
    (card,) = scene["things"]
    assert card["moves"] == [{"start": 0.25, "end": 0.75, "from": {"x": -130.0}, "to": {}, "ease": "linear"}] and "inFilm" not in card
    assert np.abs(np.subtract(card["box"], (CARD[0] - 6, CARD[1] - 6, CARD[2] + 12, CARD[3] + 12))).max() <= 1
    assert all(np.abs(f.astype(int) - GROUND).mean() < 6 for f in film)
    assert "0 texts, 1 thing" in said and "lines 10 to" in said


def test_what_does_not_come_out_like_the_original_stays_in_the_picture(tmp_path):
    pack = made(tmp_path, sliding, [slide(to=[150, 100, 60, 40])])
    build(str(pack.folder))
    scene, film = read(pack)
    assert [t.get("inFilm") for t in scene["things"]] == [True]
    x, y, w, h = CARD
    assert film[20][y + 5 : y + h - 5, x + 5 : x + w - 5, 0].mean() > 190


FONT = next((f for f in lettering.faces() if lettering.face(*f).getname() in (("Arial", "Bold"), ("DejaVu Sans", "Bold"), ("Helvetica", "Bold"))), None)
FEW = [FONT, *lettering.faces()[:20]]
needs_font = pytest.mark.skipif(not FONT, reason="none of the fonts it is drawn with is installed")


def written(size_of):
    """White words in the middle, as large as `size_of` says for each frame."""

    def draw(image, n):
        if size := size_of(n):
            ImageDraw.Draw(image).text((120, 80), "Say more", font=lettering.face(*FONT, size), fill=(255, 255, 255), anchor="mm")
        return image

    return draw


def words(start, **more):
    return event("text", start, 1500, "text", id="text1", text="Say more", box=[36, 62, 168, 42], height=34, colour="white", role="title", **{"enter": "cut", "exit": "cut"} | more)


@needs_font
def test_nothing_is_left_of_a_text_while_it_comes_out_of_a_blur_and_goes_into_one(tmp_path, monkeypatch):
    monkeypatch.setattr(lettering, "faces", lambda: FEW)

    def blurred(image, n):
        if not 8 <= n < 26:
            return image
        alone = np.array(written(lambda _: 40)(Image.new("RGB", image.size), n))
        far = max(12 - n, n - 21, 0)
        light = cv2.GaussianBlur(alone, (0, 0), 1.5 * far) if far else alone
        seen = (light[..., :1] / 255) * (1 - far / 6)
        return (np.asarray(image) * (1 - seen) + 255 * seen).astype(np.uint8)

    pack = made(tmp_path, blurred, [words(400, enter="blur", exit="blur", enter_ms=200, exit_ms=200) | {"end": 1300}])
    build(str(pack.folder))
    scene, film = read(pack)
    assert [t["text"] for t in scene["texts"]] == ["Say more"]
    assert max(np.abs(f[60:100, 30:210].astype(int) - GROUND[60:100, 30:210]).mean() for f in film) < 6


@needs_font
def test_a_text_that_hides_its_ground_all_the_time_after_a_cut_stays_in_the_picture(tmp_path, monkeypatch):
    monkeypatch.setattr(lettering, "faces", lambda: FEW)
    title = written(lambda n: 40 if n >= 2 else 0)
    pack = made(tmp_path, lambda image, n: title(image if n < 18 else Image.fromarray(GROUND[:, ::-1].copy()), n), [words(100), event("shot", 900, 1500, id="S02", n=2)])
    pack.timeline["events"][0]["end"] = 900
    said = build(str(pack.folder))
    assert "texts" not in read(pack)[0] or not read(pack)[0]["texts"]
    assert "Still part of the picture, because they could not be taken out cleanly: Say more 0.10-1.50." in said


@needs_font
def test_a_title_takes_no_move_from_the_picture_before_the_cut(tmp_path, monkeypatch):
    monkeypatch.setattr(lettering, "faces", lambda: FEW)
    title = written(lambda n: 40 if 8 <= n < 26 else 0)
    zoomed = event("move", 100, 380, id="move1", box_from=[40, 66, 160, 34], box_to=[30, 60, 180, 46], ease="linear", curve=["linear"])
    pack = made(tmp_path, title, [words(400) | {"end": 1300}, zoomed, event("shot", 400, 1500, id="S02", n=2)])
    pack.timeline["events"][0]["end"] = 400
    build(str(pack.folder))
    (text,) = read(pack)[0]["texts"]
    assert text["start"] == 0.4 and "moves" not in text


@needs_font
def test_a_text_is_live_in_its_font_size_and_place(tmp_path, monkeypatch):
    monkeypatch.setattr(lettering, "faces", lambda: FEW)  # all of them take seconds
    pack = made(tmp_path, written(lambda n: 40 if n >= 8 else 0), [words(400)])
    build(str(pack.folder))
    scene, film = read(pack)
    (text,) = scene["texts"]
    assert (text["text"], text["font"], text["weight"], text["align"]) == ("Say more", lettering.face(*FONT).getname()[0], 700, "center")
    assert abs(text["size"] - 40) < 0.5 and abs(text["x"] - 120) < 1 and text["start"] == 0.4
    assert np.abs(film[20].astype(int) - GROUND).mean() < 6


@needs_font
def test_how_a_text_pops_in_is_measured(tmp_path, monkeypatch):
    monkeypatch.setattr(lettering, "faces", lambda: FEW)
    grow = lambda n: 0 if n < 8 else 40 * (0.4 + 0.6 * min(1, (n - 8) / 6))
    pack = made(tmp_path, written(grow), [words(400, enter="pop", enter_ms=300)])
    build(str(pack.folder))
    (text,) = read(pack)[0]["texts"]
    (move,) = text["moves"]
    assert "enter" not in text and abs(move["from"]["scale"] - 0.4) < 0.08 and move["ease"] == "linear" and abs(move["end"] - 0.7) < 0.04


def test_a_stretch_begins_at_zero_and_an_earlier_project_is_kept(tmp_path):
    pack = made(tmp_path, sliding, [slide(), event("appear", 250, 750, id="appear1", box=list(CARD), style="slide")])
    main(["build", str(pack.folder), "0.5-1"])
    kept = (pack.folder / "build/html/index.html").read_bytes()
    main(["build", str(pack.folder), "0.9-1.4"])
    (first, film), (second, _) = read(pack), read(pack, "html-2")
    assert (first["from"], first["length"], len(film)) == (0.5, 0.5, 10) and first["things"][0]["moves"][0]["start"] == -0.25
    assert "moves" not in second["things"][0]  # it came before the stretch and stands still in it
    assert (pack.folder / "build/html/index.html").read_bytes() == kept


def test_joins_fades_and_camera_are_told_for_a_picture_of_ones_own(tmp_path):
    shots = [event("shot", 750, 1500, id="S02", n=2), event("transition", 750, 1000, type="push", direction="left"), event("flash", 300, 400, colour="white")]
    zoom = event("camera", 100, 600, move="zoom_in", amount=1.2, ease="in", curve=["quad", "cubic"], centre=[120, 80])
    pack = made(tmp_path, lambda image, n: image, [*shots, zoom])
    build(str(pack.folder))
    text = (pack.folder / "build/html/index.html").read_text("utf-8")
    assert 'join: {type: "push", way: "left", start: 0.75, end: 1.0}' in text and 'colour: "white", from: 1.0, to: 0.0' in text
    assert 'from: {}, to: {scale: 1.2}, ease: "in cubic", at: [120, 80]' in text


def test_words_on_screen_cannot_end_the_script():
    from pavfmt.build import script

    assert "</script>" not in script({"texts": ("", [{"text": "</script><b>"}])})


def test_too_long_or_no_page_is_said_in_plain_words(tmp_path):
    pack = made(tmp_path, lambda image, n: image, [])
    with pytest.raises(SystemExit, match="at least 0.2 s"):
        build(str(pack.folder), "0.1-0.2")
    with pytest.raises(SystemExit, match="only 1.50 s long"):
        build(str(pack.folder), "7-9")
    with pytest.raises(SystemExit, match="is no page"):
        render(str(pack.folder), [])


@pytest.mark.parametrize("taken_out", [False, True])
def test_a_film_of_a_page_takes_no_file_of_the_user(tmp_path, monkeypatch, taken_out):
    class Page(SimpleNamespace):
        """A browser that shows a page of half a second."""

        def __init__(self, path):
            super().__init__(path=path, width=160, height=90, fps=10, length=0.5, start=0, sound=lambda: None, frame=lambda t: None, js=lambda code: ["“A” lies on “B”"])

        __enter__, __exit__ = lambda self: self, lambda self, *_: None

    films = iter([b"first", b"second", b"third"])
    monkeypatch.setattr(browser, "Page", Page)
    monkeypatch.setattr(browser, "encode", lambda path, *_: path.write_bytes(next(films)))
    folder = tmp_path / ("site" if taken_out else "a.mp4.pavfmt/build/html")
    folder.mkdir(parents=True)
    (folder / "index.html").touch()
    if not taken_out:
        (tmp_path / "a.mp4.pavfmt/timeline.json").write_text("{}", "utf-8")
    told = [render(str(folder), []) for _ in range(2)]
    assert told[0].endswith("\nLook at this first: “A” lies on “B”")
    if taken_out:  # without a pack nobody knows whose the first one is
        assert "the new one is index-2.mp4" in told[1] and (folder / "index.mp4").read_bytes() == b"first"
        return
    assert "index-2" not in told[1] and (folder / "index.mp4").read_bytes() == b"second"  # a further try takes its place
    (folder / "index.mp4").write_bytes(b"cut by somebody")
    assert "index.mp4 was there already" in render(str(folder), []) and (folder / "index.mp4").read_bytes() == b"cut by somebody" and (folder / "index-2.mp4").read_bytes() == b"third"


def test_lines_are_broken_where_their_widths_say():
    assert lettering.broken("across seven real edits", [130, 100]) == ["across seven", "real edits"]
    assert lettering.broken("one / two", [30, 30]) == ["one", "two"]


def test_a_title_that_is_there_all_the_time_is_live_on_a_plain_ground(tmp_path, monkeypatch):
    monkeypatch.setattr(lettering, "faces", lambda: FEW)
    black = lambda image, n: written(lambda _: 40)(Image.new("RGB", image.size), n)
    pack = made(tmp_path, black, [words(0)])
    said = build(str(pack.folder))
    scene, film = read(pack)
    assert [t["text"] for t in scene["texts"]] == ["Say more"] and "1 text (“Say more”)" in said
    assert film[10].mean() < 3


def test_a_camera_that_is_none_keeps_nothing_in_the_film(tmp_path):
    """A card comes in and is told as a tilt as well."""
    tilt = event("camera", 250, 750, move="tilt_down", amount=90, ease="linear", made_by="unknown", conf=0.9)
    pack = made(tmp_path, sliding, [slide(), event("appear", 250, 750, id="appear1", box=list(CARD), style="slide"), tilt])
    build(str(pack.folder))
    scene, _ = read(pack)
    assert len(scene["things"]) == 1 and "inFilm" not in scene["things"][0]
    assert "camera" not in scene["shots"][0]  # nor is it played on a picture of ones own


def test_what_was_misread_is_put_right_before_it_is_drawn(tmp_path, monkeypatch):
    monkeypatch.setattr(lettering, "faces", lambda: FEW)
    wrong = words(400)
    wrong["data"]["text"] = "Sav m0re"
    pack = made(tmp_path, written(lambda n: 40 if n >= 8 else 0), [wrong])
    assert '--fix "read=as it is"' in build(str(pack.folder))
    pack.timeline["events"][1]["data"]["text"] = "Say more"
    pack.save()
    told = build(str(pack.folder), None, ["Say more=Nora Tiller"])
    assert "1 text (“Say more”)" in told and "Not done: “Nora Tiller” stays part of the picture with this --fix too. If these words stand there, they cannot be taken out" in told
    pack.timeline["events"][1]["data"]["text"] = "Sav m0re"
    pack.save()
    main(["build", str(pack.folder), "--fix", "sav m0re=Say more"])
    assert [t["text"] for t in read(pack, "html-3")[0]["texts"]] == ["Say more"]
    with pytest.raises(SystemExit, match="Read were: “Sav m0re”"):
        build(str(pack.folder), None, ["Summer=Winter"])


@needs_font
def test_two_dots_at_the_end_are_three_of_which_one_was_not_read(tmp_path, monkeypatch):
    monkeypatch.setattr(lettering, "faces", lambda: FEW)

    def title(image, n):
        if n >= 8:
            ImageDraw.Draw(image).text((120, 80), "Say more...", font=lettering.face(*FONT, 34), fill=(255, 255, 255), anchor="mm")
        return image

    read_as = words(400)
    read_as["data"] |= {"text": "Say more..", "box": [26, 62, 188, 42], "height": 30}
    pack = made(tmp_path, title, [read_as])
    build(str(pack.folder))
    assert [t["text"] for t in read(pack)[0]["texts"]] == ["Say more..."]


@needs_font
def test_what_lies_over_a_text_after_the_stretch_keeps_it_from_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(lettering, "faces", lambda: FEW)

    def later(image, n):
        image = written(lambda n: 40 if n >= 4 else 0)(image, n)
        if n >= 22:
            ImageDraw.Draw(image).rectangle((60, 50, 150, 110), fill=(200, 40, 40))
        return image

    pack = made(tmp_path, later, [words(200)])
    assert "0 texts" in build(str(pack.folder)) and "1 text (“Say more”)" in build(str(pack.folder), "0-1")


@needs_font
def test_a_line_between_two_others_is_neither_mixed_with_them_nor_larger_than_it_was(tmp_path, monkeypatch):
    monkeypatch.setattr(lettering, "faces", lambda: FEW)
    font, rows = lettering.face(*FONT, 30), (("SIGNAL", 42), ("SABER", 74), ("GUARDS", 106))

    def stack(image, n):
        for word, y in rows:
            ImageDraw.Draw(image).text((120, y), word, font=font, fill=(255, 204, 0), anchor="mm")
        return image

    texts = []
    for k, (word, y) in enumerate(rows):
        a, b, c, d = font.getbbox(word, anchor="mm")
        loose = 10 if word == "SABER" else 2  # the middle one was measured with a piece of its neighbours
        texts.append(event("text", 0, 1500, "text", id=f"text{k}", text=word, box=[120 + a - 2, y + b - loose, c - a + 4, d - b + 2 * loose], height=d - b, colour="#ffcc00", role="title", enter="cut", exit="cut"))
    pack = made(tmp_path, stack, texts)
    build(str(pack.folder))
    scene, film = read(pack)
    by = {t["text"]: t for t in scene["texts"]}
    assert set(by) == {"SIGNAL", "SABER", "GUARDS"} and len({t["font"] for t in by.values()}) == 1
    assert abs(by["SABER"]["size"] - 30) < 1.5 and abs(by["SABER"]["x"] - 120) < 3 and by["SABER"]["align"] == "center"
    assert abs(by["SABER"]["y"] - (by["SIGNAL"]["y"] + by["GUARDS"]["y"]) / 2) < 1.5
    yellow = lambda image: (image[..., 0] > 190) & (image[..., 1] > 150) & (image[..., 2] < 90)
    assert yellow(film[10])[62:86].mean() < 0.002  # nothing of the old word is left


@needs_font
def test_a_title_goes_with_the_picture_that_fades_under_it(tmp_path, monkeypatch):
    monkeypatch.setattr(lettering, "faces", lambda: FEW)
    title = written(lambda n: 40)
    dark = lambda n: min(1, n / 6) * min(1, max(0, (29 - n) / 9))
    pack = made(tmp_path, lambda image, n: Image.fromarray((np.asarray(title(image, n)) * dark(n)).astype(np.uint8)), [words(0), event("transition", 0, 300, type="fade_in"), event("transition", 1000, 1450, type="fade_out")])
    build(str(pack.folder))
    (text,) = read(pack)[0]["texts"]
    assert text["enter"]["style"] == text["exit"]["style"] == "fade"
    assert abs(text["enter"]["lasts"] - 0.3) < 0.06 and abs(text["exit"]["lasts"] - 0.5) < 0.06


@needs_font
def test_a_small_line_above_stays_and_what_moves_under_a_title_is_not_from_another_moment(tmp_path, monkeypatch):
    monkeypatch.setattr(lettering, "faces", lambda: FEW)
    title = written(lambda n: 40 if n >= 12 else 0)

    def draw(image, n):
        image = Image.fromarray(np.full((H, W, 3), 30, np.uint8))
        x = 70 + 4 * n
        ImageDraw.Draw(image).ellipse((x - 9, 72, x + 9, 90), fill=(200, 60, 40))  # moves behind the letters, never at the edge of their box
        if n >= 12:
            ImageDraw.Draw(image).text((120, 52), "SINCE 1907", font=lettering.face(*FONT, 9), fill="white", anchor="mm")
        return title(image, n)

    pack = made(tmp_path, draw, [words(600)])
    build(str(pack.folder))
    scene, film = read(pack)
    (text,) = scene["texts"]
    assert abs(text["size"] - 40) < 2
    small = np.s_[46:58, 90:150]
    bare = np.asarray(draw(None, 20))[small].astype(int)
    assert np.abs(film[20][small].astype(int) - bare).mean() < 12  # nobody wanted that one changed
    red = lambda image: np.median(np.flatnonzero((image[60:100, :, 0] > 120) & (image[60:100, :, 1] < 110)) % W)
    assert abs(red(film[20]) - 150) < 6


def test_scraps_are_not_told_as_live(tmp_path):
    letter, spark = words(400), event("appear", 300, 350, id="a1", box=[70, 50, 60, 40], style="cut")
    letter["data"]["text"] = "A"
    pack = made(tmp_path, sliding, [letter, spark, event("vanish", 500, 500, id="v1", box=[70, 50, 60, 40], style="cut")])
    assert "0 texts, 0 things" in build(str(pack.folder))


@pytest.mark.skipif(not shutil.which("node"), reason="the player runs in a browser, and node stands in for one")
def test_a_page_says_what_is_wrong_with_its_texts():
    texts = [
        {"text": "Row slower", "x": 500, "y": 200, "size": 100, "font": "Here", "start": 0, "end": 3},
        {"text": "KETTLE", "x": 500, "y": 260, "size": 120, "font": "Here", "start": 1, "end": 2},
        {"text": "later", "x": 500, "y": 260, "size": 100, "font": "Gone", "start": 4, "end": 5},
        {"text": "far too long for this", "x": 500, "y": 600, "size": 100, "font": "Here", "start": 0, "end": 3},
        {"text": "on the move", "x": 980, "y": 800, "size": 100, "font": "Here", "start": 0, "end": 3, "withCamera": True},
    ]
    code = f"""import {{ faults }} from {json.dumps((PLAYER / "motion.js").as_uri())};
    const box = (t) => [t.x - t.text.length * t.size * 0.3, t.y - 0.7 * t.size, t.x + t.text.length * t.size * 0.3, t.y];
    console.log(JSON.stringify(faults({{ width: 1000, height: 1000, texts: {json.dumps(texts)} }}, box, (font) => font === "Gone")));"""
    told = json.loads(subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, encoding="utf-8", check=True).stdout)
    assert len(told) == 3
    assert told[0].startswith("The font Gone is not on this computer, so “later”")
    assert told[1] == "“Row slower” and “KETTLE” lie on each other from 1.00-2.00, 24 px high. Move one of them or make it smaller."
    assert told[2] == "“far too long for this” 0.00-3.00 reaches 130 px out of the picture. With size 76 it fits."


@pytest.mark.skipif(not shutil.which("node"), reason="the player runs in a browser, and node stands in for one")
def test_a_picture_of_ones_own_fills_the_screen_through_every_move():
    pan = {"start": 0, "end": 1, "from": {}, "to": {"x": -300}, "ease": "linear", "at": [0, 0]}
    zoom = {"start": 0, "end": 1, "from": {"scale": 0.8}, "to": {}, "ease": "linear", "at": [500, 250]}
    shots = [{"start": 0, "end": 2}, {"start": 0, "end": 2, "camera": [pan]}, {"start": 0, "end": 2, "camera": [zoom]}, {"start": 0, "end": 2, "camera": [{"shake": 10, "start": 0, "end": 1}]}]
    code = f"import {{ cover }} from {json.dumps((PLAYER / 'motion.js').as_uri())}; console.log(JSON.stringify({json.dumps(shots)}.map((s) => cover(s, 1000, 500))))"
    run = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, check=True)
    assert json.loads(run.stdout) == ["translate(0.0px, 0.0px) scale(1.0000)", "translate(150.0px, 0.0px) scale(1.3000)", "translate(0.0px, 0.0px) scale(1.2500)", "translate(0.0px, 0.0px) scale(1.0400)"]


@pytest.mark.skipif(not shutil.which("node"), reason="the player runs in a browser, and node stands in for one")
def test_the_player_moves_things_as_they_were_tried_out():
    curves = ["linear", "in sine", "out quart", "in-out cubic", "overshoot 10", "overshoot 25", "spring 25 2", "spring 39 3"]
    steps = [n / 20 for n in range(21)]
    code = f"import {{ ease }} from {json.dumps((PLAYER / 'motion.js').as_uri())}; console.log(JSON.stringify({json.dumps(curves)}.map((c) => {json.dumps(steps)}.map((p) => ease(c, p)))))"
    run = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, check=True)
    for curve, path in zip(curves, json.loads(run.stdout)):
        assert path == pytest.approx([layers.ease(curve, p) for p in steps], abs=1e-3)
    assert max(layers.ease("spring 25 2", p) for p in np.linspace(0, 1, 401)) == pytest.approx(1.25, abs=0.001)
