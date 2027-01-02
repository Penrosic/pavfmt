import csv
import xml.etree.ElementTree as ET
from fractions import Fraction

import av
import numpy as np
import pytest
from test_export import pack_of
from test_pack import event

from pavfmt.cli import main
from pavfmt import film as films
from pavfmt import tidy
from pavfmt.media import Media
from pavfmt.tidy import Cut, Tidy, clipped, files, listing, summary

FPS = 25
TALK = [  # when each word is heard, in s
    ("Today", 2.0, 2.3), ("I", 2.4, 2.5), ("want", 2.6, 2.8), ("to.", 2.9, 3.1),
    ("Today", 4.0, 4.3), ("I", 4.4, 4.5), ("want", 4.6, 4.8), ("to", 4.9, 5.0), ("bake.", 5.1, 5.5),
    ("It", 7.5, 7.7), ("is,", 7.8, 8.1), ("um,", 8.6, 8.9), ("easy.", 9.4, 9.8),
]  # fmt: skip


@pytest.fixture(scope="module")
def talk(tmp_path_factory):
    """12 s of a picture that counts its frames in eights by the grey of its two halves, and a tone wherever somebody says a word, each at its own pitch."""
    path = tmp_path_factory.mktemp("talk") / "talk.mp4"
    time = np.arange(12 * 48000) / 48000
    sound = 0.001 * np.random.default_rng(0).standard_normal(len(time))
    for n, (_, a, b) in enumerate(TALK):
        here = (time >= a) & (time < b)
        sound[here] += 0.3 * np.sin(2 * np.pi * (200 + 40 * n) * time[here])
    with av.open(str(path), "w") as box:
        v = box.add_stream("libx264", FPS, width=64, height=64, pix_fmt="yuv420p", options={"crf": "10"})
        a = box.add_stream("aac", 48000, layout="mono")
        for i in range(12 * FPS):
            image = np.full((64, 64, 3), 20 + 30 * (i % 8), np.uint8)
            image[32:] = 20 + 30 * (i // 8 % 8)
            box.mux(v.encode(av.VideoFrame.from_ndarray(image, "rgb24")))
        block = av.AudioFrame.from_ndarray(sound[None].astype(np.float32), "fltp", "mono")
        block.rate, block.pts = 48000, 0
        box.mux([*a.encode(block), *v.encode(None), *a.encode(None)])
    return path


def made(path, *more, folder="talk.mp4.pavfmt"):
    words = [event("word", a * 1000, b * 1000, "voice", f"word{a}", text=w, speaker="V1", **({"filler": True} if w == "um," else {})) for w, a, b in TALK]
    lines = [event("speech", a, b, "voice", text=t, speaker="V1") for t, a, b in (("Today I want to.", 2000, 3100), ("Today I want to bake.", 4000, 5500), ("It is, um, easy.", 7500, 9800))]
    return pack_of(Media(path), [event("shot", 0, 12000, id="S01", n=1), *lines, *words, *more], folder)


def times(plan, sure=True):
    return [(round(c.start / 1000, 2), round(c.end / 1000, 2), c.kinds) for c in plan.cuts if c.sure == sure]


def test_cuts_lie_on_frames_in_the_quiet_and_leave_a_natural_pause(talk):
    plan = Tidy(made(talk))
    assert times(plan) == [(0, 3.68, ("start",)), (5.76, 7.24, ("silence",)), (8.24, 9.24, ("filler",)), (10.4, 12, ("silence",))]
    assert all((c.start * FPS / 1000).is_integer() for c in plan.cuts)
    for c in plan.cuts:
        assert all(c.end <= a * 1000 or c.start >= b * 1000 for w, a, b in TALK[4:] if w != "um,")


def test_a_shorter_pause_and_one_kind_alone(talk):
    assert times(Tidy(made(talk), only=["filler"])) == [(8.36, 9.12, ("filler",))]  # a pause of half a second was there without it too
    assert times(Tidy(made(talk), rest=0.2, skip=["start", "filler"]))[1] == (3.2, 3.88, ("silence",))


def test_habits_go_everywhere_when_asked_for(talk):
    (start, end, kinds), = times(Tidy(made(talk), only=["filler"], every=["it is"]))
    assert 5500 <= start * 1000 < 7500 and 8900 < end * 1000 <= 9400 and kinds == ("filler",)
    with pytest.raises(SystemExit, match="nobody says that by itself"):
        Tidy(made(talk), every=["bake"])


def test_a_short_version_keeps_what_is_named_and_no_more(talk):
    plan = Tidy(made(talk), keep=["7.5-9.8"])
    assert [w["data"]["text"] for i, w in enumerate(plan.words) if i not in plan.gone] == ["It", "is,", "easy."]
    assert plan.then(plan.length) < 3500 and times(plan)[0][:2] == (0, 7.2)
    assert summary(Tidy(made(talk), only=["take"], also=["4-4.5", "8.6-8.9"])).endswith("2 cuts: 2 parts you asked for.")
    both = Tidy(made(talk), keep=["7.5-9.8", "want to bake"])
    assert [w["data"]["text"] for i, w in enumerate(both.words) if i not in both.gone] == ["want", "to", "bake.", "It", "is,", "easy."]


def test_what_is_skipped_stays_and_what_is_asked_for_goes(talk):
    plan = Tidy(made(talk), skip=["8.7", "6-7"], also=["4-5.6"])
    assert times(plan) == [(0, 5.6, ("start", "part you asked for")), (10.4, 12, ("silence",))]  # and the pause behind it stays, as was said
    assert times(Tidy(made(talk), also=["it is"]))[2] == times(Tidy(made(talk), also=["7.5-8.1"]))[2]
    with pytest.raises(SystemExit, match="give the time, 2.00-2.50 or 4.00-4.50"):
        Tidy(made(talk), only=["silence"], also=["today I"])
    with pytest.raises(SystemExit, match="nothing is cut there"):
        Tidy(made(talk), skip=["4.5"])
    with pytest.raises(SystemExit, match="Kinds are silence"):
        Tidy(made(talk), only=["noise"])
    assert times(Tidy(made(talk), skip=["pauses", "starts"])) == times(Tidy(made(talk), only=["um"]))
    with pytest.raises(SystemExit, match="Give the stretch"):
        Tidy(made(talk), also=["4.5"])


def test_silence_stays_while_something_happens_and_goes_when_asked(talk):
    click = event("appear", 6500, 6600)
    assert (5.76, 7.24, ("silence",)) in times(Tidy(made(talk, click)), sure=False)
    assert "Silence that stays, because something happens in the picture: 5.76-7.24" in listing(Tidy(made(talk, click)))
    pack = made(talk, click)
    with pytest.raises(SystemExit, match="nothing to cut that is sure.\n.*something happens in the picture: 5.76-7.24\n.*--also"):
        main(["tidy", str(pack.folder), "--only", "silence", "--skip", "1", "3.5", "11", "--save", str(pack.folder / "new.mp4")])
    assert (5.76, 7.24, ("silence",)) in times(Tidy(made(talk, click), also=["6"]))
    assert all(why == ("silence",) for *_, why in times(Tidy(made(talk, event("music", -1, 12001, "music")), only=["silence"]), sure=False))
    hands = made(talk)
    hands.timeline["events"][0]["data"]["stirs"] = [6500]  # filmed, so nobody is told what it was
    assert (5.76, 7.24, ("silence",)) in times(Tidy(hands), sure=False)


def test_a_slip_beside_something_that_happens_goes_alone(talk):
    plan = Tidy(made(talk, event("appear", 9150, 9250)))
    (start, end), = [(c.start, c.end) for c in plan.cuts if c.kinds == ("filler",) and c.sure]
    assert 8440 <= start <= 8640 and 8880 <= end <= 9080


@pytest.mark.parametrize(("also", "start", "end"), [("8.6-8.9", (8440, 8640), (8880, 9080)), ("8.2-9.3", (8120, 8240), (9240, 9360))])
def test_what_is_asked_for_beside_something_that_happens_takes_no_more_than_that(talk, also, start, end):
    plan = Tidy(made(talk, event("appear", 9150, 9250)), also=[also])
    (cut,) = [c for c in plan.cuts if "filler" in c.kinds or 8000 < c.start < 9000]
    assert start[0] <= cut.start <= start[1] and end[0] <= cut.end <= end[1] and cut.sure


@pytest.mark.parametrize(
    ("options", "events", "stretches"),
    [
        ({"only": ["filler"], "also": ["6-6.6"]}, (), [(6.0, 6.6)]),  # silence, and no other silence goes
        ({"also": ["6-6.6"]}, (("music", 0, 12000),), [(6.0, 6.6)]),  # the music before and after it plays on
        ({"only": ["filler"], "also": ["5.8-6.2", "6.8-7.2"]}, (), [(5.8, 6.2), (6.8, 7.2)]),  # two in one pause
        ({"skip": ["silence"], "also": ["5.08-7.4"]}, (), [(5.08, 7.4)]),  # a word with the pause behind it
    ],
)
def test_a_stretch_that_is_named_goes_as_it_was_named(talk, options, events, stretches):
    plan = Tidy(made(talk, *(event(kind, a, b) for kind, a, b in events)), **options)
    found = [(c.start / 1000, c.end / 1000) for c in plan.cuts if c.sure and c.end > 5600 and c.start < 7500]
    assert len(found) == len(stretches) and np.allclose(found, stretches, atol=0.06), found
    assert all(f"- {a:.2f}-{b:.2f}" in listing(plan) for a, b in found)


MUSIC, TEXT, STIR, NOISE = ("music", 0, 12000), ("text", 5900, 6500), ("appear", 5900, 6000), ("effect", 5900, 6000)


@pytest.mark.parametrize("why", [(MUSIC,), (TEXT,), (STIR,), (NOISE,), (MUSIC, TEXT, NOISE)], ids=["music", "text", "stir", "sound", "all"])
@pytest.mark.parametrize(
    ("also", "goes"),
    [
        ("6.8-8.12", (6.8, 8.12)),  # two words, and some of the pause before them
        ("7.5-8.4", (7.48, 8.4)),  # two words, and some of the pause behind them
        ("5.72-7.32", (5.72, 7.32)),  # nothing but the pause
        ("5.25-7", (5.08, 7.0)),  # a word of which most was named goes whole
        ("it is", (7.48, 8.12)),
    ],
)
def test_whatever_is_beside_a_named_stretch_it_goes_as_it_was_named(talk, why, also, goes):
    others = [("text", 8250, 8300)] if MUSIC not in why else []  # and something behind it too
    plan = Tidy(made(talk, *(event(kind, a, b, **({"text": "x"} if kind == "text" else {})) for kind, a, b in [*why, *others])), also=[also], skip=["filler"])
    (cut,) = [c for c in plan.cuts if c.sure and 5000 < c.start < 8300]
    assert np.allclose((cut.start / 1000, cut.end / 1000), goes, atol=0.045), (cut.start, cut.end)


@pytest.mark.parametrize(("also", "goes"), [("0.52-1.52", (0.52, 1.52)), ("0-1", (0, 1)), ("10.2-11.4", (10.2, 11.4)), ("11-12", (11, 12)), ("0-3.2", (0, 3.2))])
def test_at_the_start_and_the_end_of_the_film_too(talk, also, goes):
    shown = [event("text", a, a + 50, text="x") for a in (200, 1600, 10_050, 10_500, 11_900)]
    plan = Tidy(made(talk, event(*MUSIC), *shown), also=[also], skip=["start"])
    assert [(c.start / 1000, c.end / 1000) for c in plan.cuts if c.sure] == [pytest.approx(goes, abs=0.045)]


def test_what_alone_stays_stays_whole(talk):
    """Where music plays between two words, the kept stretch may end in the middle of it."""
    plan = Tidy(made(talk, event(*MUSIC)), keep=["4-6.52", "8-12"])
    assert [(c.start / 1000, c.end / 1000) for c in plan.cuts if c.sure and c.start < 9000] == [pytest.approx((0, 3.7), abs=0.06), pytest.approx((6.52, 8.0), abs=0.2)]


def test_silence_beside_a_named_stretch_goes_as_silence_does_and_it_is_told(talk, capsys):
    main(["tidy", str(made(talk).folder), "--also", "7.48-8.12"])
    told = capsys.readouterr().out
    (cut,) = [c for c in Tidy(made(talk), also=["7.48-8.12"]).cuts if 5000 < c.start < 9000]
    assert cut.start < 6000 and f"--also 7.48-8.12 took out {cut.start / 1000:.2f}-{cut.end / 1000:.2f}" in told
    main(["tidy", str(made(talk, event(*MUSIC)).folder), "--also", "7.48-8.12"])
    assert "took out" not in capsys.readouterr().out


def test_a_stretch_that_takes_nothing_is_not_passed_over(talk):
    with pytest.raises(SystemExit, match="--also 5.2-5.3: nothing goes there.*“bake.”, 5.10-5.50"):
        Tidy(made(talk), also=["5.2-5.3"])


def test_the_answer_to_a_question_takes_what_was_asked_about(talk):
    busy = [event("text", 8200 + 50 * k, 8230 + 50 * k, "text", text="x") for k in range(6)]
    asked = [c for c in Tidy(made(talk, *busy, event("text", 8700, 8750, "text", text="x"))).cuts if not c.sure and c.kinds == ("filler",)]
    (c,) = asked
    (done,) = [d for d in Tidy(made(talk, *busy, event("text", 8700, 8750, "text", text="x")), also=[f"{(c.start + c.end) / 2000:.2f}"]).cuts if d.kinds == ("filler",)]
    assert done.sure and (done.start, done.end) == (c.start, c.end)


def test_a_word_said_twice_without_a_breath_is_joined_within_itself(tmp_path):
    said = [("So", 1.0, 1.3, [300]), ("we", 1.3, 1.54, [500, 900]), ("we", 1.54, 1.78, [500, 900]), ("bake.", 1.78, 2.2, [1700]), ("Well", 2.4, 2.7, [300]), ("they", 2.7, 2.94, [700, 1200]), ("we", 2.94, 3.18, [500, 900])]
    time = np.arange(4 * 48000) / 48000
    sound = 0.001 * np.random.default_rng(0).standard_normal(len(time))
    for _, a, b, tones in said:
        for n, pitch in enumerate(tones):
            here = (time >= a + n * (b - a) / len(tones)) & (time < a + (n + 1) * (b - a) / len(tones))
            sound[here] += 0.3 * np.sin(2 * np.pi * pitch * time[here])
    path = tmp_path / "talk.wav"
    with av.open(str(path), "w") as box:
        track = box.add_stream("pcm_s16le", 48000, layout="mono")
        block = av.AudioFrame.from_ndarray((sound * 32767).astype(np.int16)[None], "s16", "mono")
        block.rate, block.pts = 48000, 0
        box.mux([*track.encode(block), *track.encode(None)])
    words = [event("word", a * 1000 - 30, b * 1000 - 30, "voice", f"word{a}", text=w, speaker="V1") for w, a, b, _ in said]  # as far off as a recogniser may be
    pack = pack_of(Media(path), [*words, event("speech", 1000, 3180, "voice", text="So we we bake. Well they we", speaker="V1")])
    pack.timeline["source"]["picture"] = False
    plan = Tidy(pack, only=["stutter"])
    (cut,) = plan.cuts
    assert cut.sure and 1300 <= cut.start < 1540 <= cut.end < 1780 and cut.end - cut.start == pytest.approx(240, abs=20)
    left = [(e["data"]["text"], e["start"]) for e in plan.after()["events"] if e["kind"] == "word"]
    assert [w for w, _ in left] == ["So", "we", "bake.", "Well", "they", "we"] and left[1][1] == pytest.approx(1270, abs=1)


def test_the_sentences_of_the_new_video_hold_only_what_is_still_said(talk):
    assert [e["data"]["text"] for e in Tidy(made(talk)).after()["events"] if e["kind"] == "speech"] == ["Today I want to bake.", "It is, easy."]


def test_the_list_says_who_speaks_where_several_do(talk):
    pack = made(talk)
    assert "V1: " not in listing(Tidy(pack))
    for e in pack.timeline["events"]:
        if e["kind"] in ("word", "speech") and e["start"] >= 7500:
            e["data"]["speaker"] = "V2"
    pack.timeline["events"].append(event("name", 0, 0, name="Nora", sure=True, speaker="V2"))
    assert "  4.00  V1: Today I want to bake." in listing(Tidy(pack)) and "  7.50  Nora: It is," in listing(Tidy(pack))


def test_a_word_that_is_heard_at_another_time_is_a_question(talk):
    pack = made(talk)
    filler = next(e for e in pack.timeline["events"] if e["data"].get("filler"))
    filler |= {"start": 8200, "end": 8350}
    assert [(kinds, "“easy.” at 9.40" in c.why) for c, (*_, kinds) in zip([c for c in Tidy(pack).cuts if not c.sure], times(Tidy(pack), sure=False))] == [(("filler",), True)]


def test_the_film_keeps_picture_and_sound_together(talk, tmp_path):
    plan, out = Tidy(made(talk)), tmp_path / "new.mp4"
    films.film(made(talk).media, plan.edit.own, plan.kept, plan.sound(), out)
    film, kept = Media(out), [f for a, b in plan.kept for f in range(a, b)]
    assert [[round((half.mean() - 20) / 30) for half in (f.image[:28], f.image[36:])] for f in film.frames()] == [[f % 8, f // 8 % 8] for f in kept]
    sound, step = film.audio(48000, 1)[:, 0], 48000 // FPS
    for n, (word, a, b) in enumerate(TALK[4:], 4):
        if word != "um,":
            at = (kept.index(round(a * FPS)) * step, kept.index(round(b * FPS) - 1) * step)
            loud = np.abs(np.fft.rfft(sound[at[0] : at[1]]))
            assert np.argmax(loud) * 48000 / (at[1] - at[0]) == pytest.approx(200 + 40 * n, abs=6), word
    assert len(sound) == pytest.approx(len(kept) * step, abs=step)


def test_every_second_piece_of_a_face_is_shown_closer(talk, tmp_path):
    pack = made(talk)
    assert not Tidy(pack).jumps  # nobody is seen
    pack.timeline["events"][0]["data"]["people"] = [{"person": 1, "box": [40, 8, 8, 8]}]
    plan = Tidy(pack)
    point = (44 / 180, 12 / 320)
    assert plan.jumps == [(7240, 8240, point), (9240, 12000, point)]  # not back again after one second
    assert plan.closer(8000) == point and plan.closer(5000) is None


def test_a_picture_is_enlarged_around_a_point_that_stays():
    image = np.full((96, 64), 128, np.uint8)
    image[:64] = np.arange(64)[:, None] * 2 + np.arange(64)
    image[64:80] = 90
    new = films.enlarged(image, 64, 16 / 63, 32 / 63)
    assert abs(int(new[32, 16]) - int(image[32, 16])) <= 1 and int(new[32, 60]) < image[32, 60] - 3 and int(new[60, 16]) < image[60, 16] - 5
    assert (new[64:80] == 90).all() and (new[80:] == 128).all()


def test_no_join_clicks(talk):
    plan = Tidy(made(talk))
    sound, edges = np.concatenate(list(plan.sound()))[:, 0], np.cumsum([b - a for a, b in plan.kept])[:-1] * 48000 // FPS
    for at in edges:
        assert np.abs(np.diff(sound[at - 500 : at + 500])).max() < 0.02


def test_the_files_hold_the_same_cuts_and_captions_have_new_times(talk, capsys):
    pack = made(talk)
    main(["tidy", str(pack.folder)])
    told = capsys.readouterr().out
    assert "12.00 s, 4.24 s after 4 cuts: 2 silences, 1 filler and 1 broken start. Nothing has been cut yet." in told
    folder, plan = pack.folder / "tidy", Tidy(pack)
    clips = [(int(c.find("in").text), int(c.find("out").text)) for c in ET.parse(folder / "talk.xml").findall(".//video/track/clipitem")]
    spine = [(Fraction(c.get("start")[:-1]) * FPS, (Fraction(c.get("start")[:-1]) + Fraction(c.get("duration")[:-1])) * FPS) for c in ET.parse(folder / "talk.fcpxml").iter("asset-clip")]
    rows = [(round(float(a) * FPS), round(float(b) * FPS)) for a, b, _ in csv.reader((folder / "talk.csv").open())]
    assert clips == spine == rows == plan.kept
    assert all(f"between(n,{a},{b - 1})" in (folder / "ffmpeg.txt").read_text("utf-8") for a, b in plan.kept)
    assert "00:00:00,320 --> 00:00:02,340\nToday I want to bake.\n" in (captions := (folder / "talk.srt").read_text("utf-8")) and "It is easy." in captions
    assert Media(talk).duration_ms == 12000


def test_a_program_that_counts_from_the_start_of_the_file_gets_such_times(talk):
    plan = Tidy(made(talk))
    plan.begin = 0.05  # the sound begins before the picture
    files(plan)
    assert (plan.pack.folder / "tidy/talk.csv").read_text("utf-8").startswith("3.730,5.810,1\n")


def test_the_files_beside_a_saved_video_have_the_same_cuts(talk, tmp_path, capsys):
    pack = made(talk)
    main(["tidy", str(pack.folder)])
    main(["tidy", str(pack.folder), "--also", "4-5.6", "--save", str(tmp_path / "new.mp4")])
    rows = [(round(float(a) * FPS), round(float(b) * FPS)) for a, b, _ in csv.reader((pack.folder / "tidy/talk.csv").open())]
    assert rows == Tidy(pack, also=["4-5.6"]).kept and "bake" not in (pack.folder / "tidy/talk.srt").read_text("utf-8") + (pack.folder / "tidy/cuts.txt").read_text("utf-8").split("\n- ")[-1]
    assert "talk.xml (Premiere Pro and DaVinci Resolve)" in capsys.readouterr().out.split("Saved as")[1]


def test_captions_of_a_tidied_talk_that_somebody_corrected_stay(talk, capsys):
    pack = made(talk)
    main(["tidy", str(pack.folder)])
    srt = pack.folder / "tidy/talk.srt"
    srt.write_text(mine := srt.read_text("utf-8").replace("bake", "bake bread"), "utf-8")
    capsys.readouterr()
    main(["tidy", str(pack.folder)])
    told = capsys.readouterr().out
    assert srt.read_text("utf-8") == mine and "bread" not in (pack.folder / "tidy/talk-2.srt").read_text("utf-8")
    assert "talk-2.srt (captions" in told and "talk.srt was there already" in told


def test_signs_stand_without_spaces_between_them(talk, tmp_path, capsys):
    pack = made(talk)
    words = [e for e in pack.timeline["events"] if e["kind"] == "word"]
    for e, text in zip(words, [*"我们去海", *"我们去", "海", "边。", "我，", "去，", "嗯，", "iPhone"]):
        e["data"]["text"] = text
    pack.timeline["events"] = [e for e in pack.timeline["events"] if e["kind"] != "speech"] + [event("speech", a, b, "voice", text="", speaker="V1") for a, b in ((2000, 3100), (4000, 5500), (7500, 9800))]
    pack.save()
    main(["tidy", str(pack.folder), "--also", "4.4-4.8"])
    told = capsys.readouterr().out
    assert all(words in told for words in ("“我们去海”", "“们去”", "  海边。 [5.76", "  我，去，\n")), told
    main(["tidy", str(pack.folder), "--also", "4.4-4.8", "--save", str(tmp_path / "n.mp4")])
    assert "我海边。我，去，" in capsys.readouterr().out.split("Now it says")[1].splitlines()[0]


def test_the_end_of_the_video_has_a_name(talk):
    assert Tidy(made(talk), also=["10-end"]).cuts == Tidy(made(talk), also=["10-12"]).cuts and Tidy(made(talk), keep=["start-5.6"]).kept == Tidy(made(talk), keep=["0-5.6"]).kept


def test_what_a_first_reader_has_to_know_stands_in_the_first_lines(talk, capsys):
    main(["tidy", str(made(talk).folder)])
    assert "The pauses go too: --skip silence leaves them." in capsys.readouterr().out
    for more in (["--skip", "silence"], ["--only", "silence"]):
        main(["tidy", str(made(talk).folder), *more])
        assert "--skip silence" not in capsys.readouterr().out


def test_a_short_version_says_where_a_piece_points_back(talk, capsys):
    main(["tidy", str(made(talk).folder), "--keep", "4-5.6", "7.5-9.9"])
    assert "7.50 “It is, easy.”" in capsys.readouterr().out.split("without what was before")[1].splitlines()[0]
    main(["tidy", str(made(talk).folder), "--keep", "4-5.6"])
    assert "without what was before" not in capsys.readouterr().out


def test_a_long_talk_gets_no_sound_to_try_unasked(talk, capsys, monkeypatch):
    monkeypatch.setattr(tidy, "TRIES", 3000)
    pack = made(talk)
    for file in (pack.folder / "tidy").glob("*.m4a"):
        file.unlink()
    main(["tidy", str(pack.folder)])
    told = capsys.readouterr().out
    assert not (pack.folder / "tidy/talk.m4a").exists() and "talk.m4a (" not in told and "--save NAME.m4a writes how it will sound" in told


def test_the_sound_is_read_once(talk, monkeypatch):
    reads, audio = [], Media.audio
    monkeypatch.setattr(Media, "audio", lambda *given, **more: reads.append(given[1:]) or audio(*given, **more))
    main(["tidy", str(made(talk).folder)])
    assert reads == [(48000, 2)]


@pytest.mark.parametrize("sure", [True, False])
def test_a_row_named_as_the_list_prints_it_takes_no_word_more(talk, sure):
    plan = Tidy(made(talk))
    at = next(i for i, w in enumerate(plan.words) if w["data"]["text"] == "bake.")
    word, gone = plan.words[at], set(plan.gone)
    plan.alone = [Cut(word["start"] - 200, word["end"] - 10, ("stutter",), "“to” said twice", sure, at - 2, at)]  # the join lies late in the word that stays
    plan.take(word["start"] - 200, word["end"] - 10, "4.9-5.49")
    assert at not in plan.gone and plan.gone - gone == (set() if sure else {at - 1}) and not plan.named


def test_what_went_and_what_may_still_be_a_slip_is_said_with_times(talk, tmp_path, capsys):
    pack = made(talk, event("word", 10000, 10300, "voice", "w10", text="So", speaker="V1"), event("word", 10700, 11000, "voice", "w11", text="so", speaker="V1"))
    main(["tidy", str(pack.folder), "--skip", "start", "--save", str(tmp_path / "new.mp4")])
    told = capsys.readouterr().out
    assert "Besides silences went: 8.24-9.24 “um,”.\n" in told and "Nobody has watched or heard it, and its loudness is as it was." in told
    main(["tidy", str(pack.folder)])
    assert "Besides silences went" not in capsys.readouterr().out  # the list says it


def test_to_decide_is_only_what_is_asked(talk):
    covered = [event("music", 0, 12000), *(event("text", a, a + 50, text="x") for a in (200, 1600, 10_500, 11_900))]
    plan, asks = (Tidy(made(talk, *covered), only=kinds) for kinds in (["silence"], ["silence", "filler"]))
    assert plan.cuts and not any(c.sure for c in [*plan.cuts, *asks.cuts])
    assert "?" not in listing(plan) and "decide" not in summary(plan)
    assert "? " in listing(asks) and "something to decide" in summary(asks)


def test_all_of_it_cannot_go(talk):
    with pytest.raises(SystemExit, match="Nothing would be left"):
        Tidy(made(talk), also=["0-12"])
    assert Tidy(made(talk, event("text", 11_000, 11_050, text="x")), also=["0-9.92"]).kept == [(248, 300)]


def test_nothing_is_written_over(talk, tmp_path):
    with pytest.raises(SystemExit, match="is there already"):
        main(["tidy", str(made(talk).folder), "--save", str(talk)])
    pack = made(talk).folder
    main(["tidy", str(pack), "--save", str(tmp_path / "new.mp4")])
    assert Media(tmp_path / "new.mp4").duration_ms == pytest.approx(4240, abs=45)
    main(["tidy", str(pack), "--keep", "7.5-9.8", "--save", str(tmp_path / "new.mp4")])  # another try
    assert Media(tmp_path / "new.mp4").duration_ms < 3000
    with (tmp_path / "new.mp4").open("ab") as file:  # the user worked on it
        file.write(b"more")
    with pytest.raises(SystemExit, match="changed it since"):
        main(["tidy", str(pack), "--save", str(tmp_path / "new.mp4")])


def test_a_video_without_a_voice_says_so(talk):
    with pytest.raises(SystemExit, match="Nobody talks"):
        Tidy(pack_of(Media(talk), [event("shot", 0, 12000, id="S01", n=1)], "silent"))


def test_distorted_sound_is_told_from_loud_sound():
    time = np.arange(96000) / 48000
    voice = np.random.default_rng(1).standard_normal(len(time)) * (0.3 + 0.2 * np.sin(7 * time))
    assert not clipped(voice) and clipped(np.clip(voice, -0.3, 0.3))


@pytest.mark.parametrize("ending", ["m4a", "mp3", "wav"])
def test_a_recording_without_a_picture_is_tidied_too(talk, tmp_path, ending, capsys):
    path = tmp_path / "talk.wav"
    with av.open(str(talk)) as old, av.open(str(path), "w") as box:
        track = box.add_stream("pcm_s16le", 48000, layout="mono")
        for frame in old.decode(audio=0):
            box.mux(track.encode(frame))
        box.mux(track.encode(None))
    pack = made(path)
    pack.timeline["source"] |= {"picture": False, "width": 0, "height": 0}
    pack.timeline["events"] = [e for e in pack.timeline["events"] if e["kind"] != "shot"]
    pack.save()
    assert [round(b - a, 1) for a, b, _ in times(Tidy(pack))] == [3.7, 1.5, 1.0, 1.6]
    with pytest.raises(SystemExit, match=".m4a or .mp3 or .wav"):
        main(["tidy", str(pack.folder), "--save", str(tmp_path / "new.mp4")])
    main(["tidy", str(pack.folder), "--save", str(tmp_path / f"new.{ending}")])
    assert Media(tmp_path / f"new.{ending}").duration_ms == pytest.approx(Tidy(pack).then(12000), abs=60)
    main(["tidy", str(pack.folder)])
    assert ".fcpxml" not in capsys.readouterr().out.split("In ")[-1] and (pack.folder / "tidy/talk.csv").is_file()
