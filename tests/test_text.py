import av
import cv2
import numpy as np
import pytest

from pavfmt import text
from pavfmt.core import Event, Job
from pavfmt.text import Line, Track, _alike, _continues, _spaced, reading_frames


def line(words: str, box, frame=0, conf=0.99, colour=(255, 255, 255), height=60) -> Line:
    x0, _, x1, _ = box
    at = list(x0 + (np.arange(len(words)) + 0.5) / len(words) * (x1 - x0))
    return Line(frame, np.array(box, float), words, conf, at, np.zeros((32, 64), np.uint8), np.zeros((48, 96, 3), np.uint8), (x0, x1), colour, height)


def test_reads_once_per_still_stretch_and_catches_short_ones():
    changes = np.zeros(200, int)
    changes[[50, 53, 120]] = 9
    reads = reading_frames(changes, 1000 / 30)
    assert any(50 <= r < 53 for r in reads)
    assert any(0 <= r < 50 for r in reads) and any(120 <= r for r in reads)
    assert len(reads) < 12


def test_reads_now_and_then_when_nothing_holds_still():
    reads = reading_frames(np.full(300, 9), 1000 / 30)
    assert 15 <= len(reads) <= 21


def test_one_changed_digit_in_a_long_line_is_seen():
    def picture(words):
        image = np.full((32, 520), 240, np.uint8)
        cv2.putText(image, words, (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 20, 2, cv2.LINE_AA)
        return image

    assert _alike(picture("Exporting 3 files now"), picture("Exporting 3 files now")) > 0.95
    assert _alike(picture("Exporting 3 files now"), picture("Exporting 4 files now")) < 0.9


def test_dropped_space_is_put_back():
    one = line("ABCD", (0, 0, 200, 60))
    one.mask = np.ones((60, 200), np.uint8)
    for a, b in ((48, 50), (100, 130), (152, 154)):
        one.mask[:, a:b] = 0
    one.at = [24, 75, 141, 177]
    assert _spaced(one).text == "AB CD"


def test_lines_of_one_text_join_and_others_do_not():
    above = Track([line("A hundred", (300, 1000, 760, 1070))], first=10, last=40)
    below = Track([line("percent", (340, 1090, 720, 1160))], first=10, last=40)
    later = Track([line("percent", (340, 1090, 720, 1160))], first=10, last=90)
    yellow = Track([line("percent", (340, 1090, 720, 1160), colour=(250, 220, 90))], first=10, last=40)
    assert _continues(above, below)
    assert not _continues(above, later) and not _continues(above, yellow)


def test_name_or_ai():
    lines = [line("use Al.", (0, 0, 200, 60)), line("Al Engineer", (0, 100, 300, 160))]
    text._name_or_ai(lines)
    assert [x.text for x in lines] == ["use AI.", "AI Engineer"] and lines[1].conf > 0.9
    alone = [line("Al Engineer", (0, 100, 300, 160))]
    text._name_or_ai(alone)
    assert alone[0].conf < 0.8


@pytest.fixture
def captions(tmp_path):
    """Two captions over a plain picture: one arrives word by word at frames 10 and 20, one replaces it at 40."""
    try:
        text.models.hf_hub_download(text.READ[0], "inference.onnx", revision=text.READ[1], local_files_only=True)
        text.models.hf_hub_download(text.DETECT[0], "inference.onnx", revision=text.DETECT[1], local_files_only=True)
        text.models.hf_hub_download(text.DRAFT[0], "inference.onnx", revision=text.DRAFT[1], local_files_only=True)
    except Exception:
        pytest.skip("model files are not on this machine")
    path = tmp_path / "a.mp4"
    with av.open(str(path), "w") as box:
        stream = box.add_stream("libx264", rate=30, options={"crf": "20"})
        stream.width, stream.height, stream.pix_fmt = 540, 960, "yuv420p"
        for i in range(70):
            image = np.full((960, 540, 3), (60, 90, 80), np.uint8)
            words = [("Hello", 100)] * (10 <= i < 40) + [("world", 272)] * (20 <= i < 40) + [("goodbye", 160)] * (40 <= i < 60)
            for word, x in words:
                cv2.putText(image, word, (x, 700), cv2.FONT_HERSHEY_DUPLEX, 1.8, (255, 255, 255), 4, cv2.LINE_AA)
            box.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        box.mux(stream.encode())
    return Job(path, tmp_path)


def test_words_that_light_up_get_their_own_times(captions, tmp_path):
    path = tmp_path / "b.mp4"
    with av.open(str(path), "w") as box:
        stream = box.add_stream("libx264", rate=30, options={"crf": "20"})
        stream.width, stream.height, stream.pix_fmt = 540, 960, "yuv420p"
        for i in range(60):
            image = np.full((960, 540, 3), (60, 90, 80), np.uint8)
            for k, (word, x) in enumerate((("one", 60), ("more", 180), ("time", 340))):
                lit = (5, 22, 41, 99)[k] <= i < (5, 22, 41, 99)[k + 1]
                cv2.putText(image, word, (x, 700), cv2.FONT_HERSHEY_DUPLEX, 1.8, (255, 220, 0) if lit else (255, 255, 255), 5, cv2.LINE_AA)
            box.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        box.mux(stream.encode())
    job = Job(path, tmp_path)
    text.run(job)
    (only,) = job.events
    assert only.data["text"] == "one more time"
    assert [round(w["start"] * 0.03) for w in only.data["words"]] == [5, 22, 41]


def test_captions_are_exact_to_the_frame(captions):
    captions.events.append(Event("picture", "appear", 40 * 1000 / 30, 40 * 1000 / 30, data={"box": [160, 650, 230, 70]}))
    text.run(captions)
    assert [e.kind for e in captions.events] == ["text", "text"], captions.events
    first, second = captions.events
    frame = 1000 / 30
    assert (first.data["text"], second.data["text"]) == ("Hello world", "goodbye")
    assert [round(w["start"] / frame) for w in first.data["words"]] == [10, 20]
    assert [round(v / frame) for v in (first.start, first.end, second.start, second.end)] == [10, 40, 40, 60]
    assert first.data["colour"] == "white" and first.data["enter"] == "cut"


def test_a_word_placed_past_the_ink_does_not_break_the_glow():
    one = line("one two", (100, 100, 200, 140))
    one.mask = np.ones((40, 100), np.uint8)
    one.at = [105, 120, 130, 201, 203, 205, 207]
    glow = text.Glow(Track([one], after=9), one, 2)
    glow.look(0, np.zeros((200, 200), np.uint8))
    assert len(glow.levels[0]) == 2


def test_text_that_stands_askew_or_goes_with_the_camera_was_filmed():
    class Steps:
        media = type("M", (), {"width": 1000, "height": 1000})
        scan = type("S", (), {"step": np.array([[2.0, 0, 0, 0]] * 31)})

    def seen(x, frame, tilt=0.0):
        one = line("EXIT", (x, 100, x + 200, 160), frame)
        one.found, one.tilt = one.box, tilt
        return one

    assert text._filmed(Steps, Track([seen(100, 0), seen(160, 30)]), [])
    assert not text._filmed(Steps, Track([seen(100, 0), seen(100, 30)]), [])
    assert text._filmed(Steps, Track([seen(100, 0, 12.0)]), [])


@pytest.mark.parametrize("style", ["cut", "slide", "fade"])
def test_last_frames_explain_how_letters_leave(style):
    frames = {}
    for i in range(20):
        step = max(0, i - 6)
        image = np.zeros((100, 280), np.uint8)
        if i < 16:
            x = 40 + (step * 12 if style == "slide" else 0)
            cv2.putText(image, "OPEN", (x, 65), 0, 1, 240 - (24 * step if style == "fade" else 0), 2)
        frames[i] = image
    seen = line("OPEN", (38, 39, 130, 72))
    track = Track([seen])
    text.Follower(track, seen, frames, 1, [], np.zeros(20, bool)).leave()
    assert track.exit == style
    assert abs(track.last - 16) <= 1


def test_clock_keeps_observed_readings_and_excludes_still_text():
    def reading(value, ms):
        return Event("text", "text", ms, ms + 1000, data={"text": value, "box": [10, 5, 60, 25]})

    events = [reading(x, i * 1000) for i, x in enumerate(["1:59", "2:00", "2:01"])]
    (clock,) = text.clocks(events)
    assert clock.end == 3000
    assert clock.data["clock"] == [[0, "1:59"], [1000, "2:00"], [2000, "2:01"]]
    assert len(text.clocks([reading("1:59", t) for t in (0, 1000)])) == 2
