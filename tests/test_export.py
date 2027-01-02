import json
import xml.etree.ElementTree as ET
from fractions import Fraction
from urllib.parse import unquote, urlsplit

import av
import numpy as np
import pytest
from av.filter import Graph
from test_pack import event, timeline

from pavfmt import export
from pavfmt.cli import main
from pavfmt.film import new
from pavfmt.media import Media
from pavfmt.pack import Pack

FILM = 24, 25, 30, 50, 60, *(Fraction(n * 1000, 1001) for n in (24, 30, 60))
CUTS = 7, 31, 32, 60


def film(path, rate, times=None, sound=None, code=None, seconds=1):
    """70 frames of 32x32, each shot in its own grey. `times` moves the frames off the steady rate, in thousandths of a frame. `sound` may be several tracks."""
    rate = Fraction(rate)
    with av.open(str(path), "w") as box:
        if code:
            box.metadata["timecode"] = code
        v = box.add_stream("mpeg4", rate=rate, width=32, height=32, pix_fmt="yuv420p")
        v.codec_context.time_base = 1 / rate / 1000 if times else 1 / rate
        tracks = [(box.add_stream("aac", rate=48000, layout=layout), layout) for layout in (sound or "").split()]
        for i, at in enumerate(times or range(70)):
            shade = 50 + 60 * (sum(i >= c for c in CUTS) % 3)
            picture = av.VideoFrame.from_ndarray(np.full((32, 32, 3), shade, np.uint8), "rgb24")
            picture.pts, picture.time_base = at, v.codec_context.time_base
            box.mux(v.encode(picture))
        box.mux(v.encode(None))
        for a, layout in tracks:
            quiet = av.AudioFrame.from_ndarray(np.zeros((a.codec_context.channels, 48000 * seconds), np.float32), "fltp", layout)
            quiet.rate, quiet.pts = 48000, 0
            box.mux([*a.encode(quiet), *a.encode(None)])
    return Media(path)


def pack_of(media, events, folder="pack") -> Pack:
    made = timeline(events)
    made["source"] |= {"file": media.path.name, "path": f"../{media.path.name}", "duration": media.duration_ms}
    pack = Pack(media.path.parent / folder, made)
    pack.save()
    return pack


def shots(media, cuts=CUTS) -> list[dict]:
    starts = [0, *(round(float(media.times[c]), 1) for c in cuts), media.duration_ms]
    return [event("shot", a, b, id=f"S{n:02}", n=n) for n, (a, b) in enumerate(zip(starts, starts[1:]), 1)]


def read(pack) -> tuple[dict, dict]:
    """What an editing program finds in the two files, read by nothing of ours."""
    export.export(str(pack.folder))
    old, new = (ET.parse(next(pack.folder.glob(f"export/*{ending}"))).getroot() for ending in (".xml", ".fcpxml"))
    number = lambda where, tag: int(where.find(tag).text)
    speed = lambda where: Fraction(number(where, "rate/timebase") * 1000, 1001 if where.find("rate/ntsc").text == "TRUE" else 1000)
    seconds = lambda value: Fraction(value.removesuffix("s"))
    sequence = old.find("sequence")
    premiere = {
        "rate": speed(sequence),
        "clips": [(number(c, "start"), number(c, "end"), number(c, "in") / speed(c), number(c, "out") / speed(c)) for c in old.findall(".//video/track/clipitem")],
        "markers": [(number(m, "in"), number(m, "out"), m.find("name").text, m.find("comment").text) for m in sequence.findall("marker")],
        "path": old.find(".//pathurl").text,
        "root": old,
    }
    step, asset = seconds(new.find(".//format").get("frameDuration")), new.find(".//asset")
    place = lambda c, key: seconds(c.get(key))
    clips = [(place(c, "offset") / step, (place(c, "offset") + place(c, "duration")) / step, place(c, "start"), place(c, "start") + place(c, "duration")) for c in new.iter("asset-clip")]
    markers = [((place(m, "start") - place(asset, "start")) / step, m.get("value"), m.get("note")) for m in new.iter("marker")]
    return premiere, {"rate": 1 / step, "clips": clips, "markers": markers, "path": new.find(".//media-rep").get("src"), "start": place(asset, "start"), "root": new}


@pytest.mark.parametrize("rate", FILM, ids=lambda r: f"{float(r):.5g}")
def test_every_cut_is_on_its_frame_and_no_frame_is_lost(tmp_path, rate):
    media = film(tmp_path / "a.mp4", rate)
    for program in read(pack_of(media, shots(media))):
        assert program["rate"] == rate
        assert [c[:2] for c in program["clips"]] == list(zip((0, *CUTS), (*CUTS, 70)))
        assert all((start, end) == (into * rate, out * rate) for start, end, into, out in program["clips"])


def test_a_slow_file_gets_a_timeline_the_programs_know(tmp_path):
    media = film(tmp_path / "a.mp4", 15)
    for program in read(pack_of(media, shots(media))):
        assert program["rate"] == 30 and [c[1] for c in program["clips"]] == [2 * c for c in (*CUTS, 70)]
        assert all((start, end) == (into * 30, out * 30) for start, end, into, out in program["clips"])


@pytest.mark.parametrize("rate, program", [(48, 24), (120, 60), (240, 60)])
def test_a_fast_file_gets_a_timeline_the_programs_know(tmp_path, rate, program):
    media = film(tmp_path / "a.mov", rate)
    pack, every = pack_of(media, shots(media)), rate / Fraction(program)
    for found in read(pack):
        assert found["rate"] == program and [c[1] for c in found["clips"]] == [*sorted({-(-c // every) for c in CUTS}), 70 // every]
        assert all((start, end) == (into * program, out * program) for start, end, into, out in found["clips"])
    assert f"every {every}. of them" in export.export(str(pack.folder))
    assert export.rates(119.88, np.arange(100) * 1001 / 120) == (Fraction(120000, 1001), Fraction(1, 2), True)


@pytest.mark.parametrize("rate", FILM, ids=lambda r: f"{float(r):.5g}")
def test_two_hours_in_the_frame_is_still_the_right_one(rate):
    for i in range(0, round(7200 * rate), 997):
        assert export.frame(round(float(i * 1000 / Fraction(rate)), 1), Fraction(rate)) == i


def test_uneven_frames_cut_where_a_steady_copy_would(tmp_path):
    waits = np.random.default_rng(3).integers(400, 2600, 70)
    media = film(tmp_path / "a.mp4", 30, times=[int(t) for t in np.cumsum(waits) - waits[0]])
    pack = pack_of(media, shots(media, CUTS[:1]))
    old, new = read(pack)
    with av.open(str(media.path)) as box:
        graph, v = Graph(), box.streams.video[0]
        source, steady, sink = graph.add_buffer(template=v), graph.add("fps", f"fps={old['rate']}"), graph.add("buffersink")
        source.link_to(steady), steady.link_to(sink), graph.configure()
        for picture in [*box.decode(v), None]:
            source.push(picture)
        greys = []
        while True:
            try:
                greys.append(sink.pull().to_ndarray(format="gray").mean())
            except (av.EOFError, av.BlockingIOError):
                break
    assert old["clips"][1][0] == new["clips"][1][0] == np.flatnonzero(np.diff(greys) > 20)[0] + 1
    assert "steady frame rate" in export.export(str(pack.folder))


@pytest.mark.parametrize("rate, program", [("25/2", 25), ("15/2", 30), ("50/3", 50), (1, 24)])
def test_the_rates_of_gifs_are_steady_too(tmp_path, rate, program):
    media = film(tmp_path / "a.mp4", rate)
    pack = pack_of(media, shots(media))
    for found in read(pack):
        assert found["rate"] == program and [c[1] for c in found["clips"]] == [c * program / Fraction(rate) for c in (*CUTS, 70)]
        assert all((start, end) == (into * program, out * program) for start, end, into, out in found["clips"])
    assert "steady" not in export.export(str(pack.folder))


def test_a_missing_frame_does_not_make_a_file_uneven():
    assert export.rates(24, np.delete(np.arange(100), 40) * 1000 / 24) == (24, 1, True)


@pytest.mark.parametrize(
    "code, rate, number",
    [("01:00:00;00", 25, 90000), ("01:00:00:00", 25, 90000), ("00:01:00;02", FILM[6], 1800), ("00:10:00;00", FILM[6], 17982), ("01:00:00;00", FILM[6], 107892), ("00:01:00;04", FILM[7], 3600)],
)
def test_timecodes_count_as_the_standard_says(code, rate, number):
    assert export.first_frame(code, Fraction(rate)) == number


def test_a_file_with_its_own_timecode_keeps_it(tmp_path):
    media = film(tmp_path / "a.mov", 25, code="01:00:00:00")
    old, new = read(pack_of(media, [*shots(media), event("effect", 400, 500, "sound", shape="click")]))
    assert [old["root"].find(f".//file/timecode/{tag}").text for tag in ("string", "frame", "displayformat")] == ["01:00:00:00", "90000", "NDF"]
    assert new["start"] == 3600 and new["clips"][1][2] == 3600 + Fraction(7, 25)
    assert new["markers"][0][0] == 10 and old["clips"][1][2] == Fraction(7, 25)


def test_a_timecode_is_found_under_any_name_and_a_broken_one_is_none():
    assert export.timecode({"TIMECODE": "10:00:00:00"}) == export.timecode({"timecode": "01:00"}, {"Timecode": "10:00:00:00"}) == "10:00:00:00"
    assert export.timecode({"timecode": ""}, {}) == export.timecode({"timecode": "00:00:00:00:00"}) == "00:00:00:00"


def test_what_was_noted_about_a_shot_is_the_name_of_its_clip(tmp_path):
    media = film(tmp_path / "a.mp4", 25)
    pack = pack_of(media, shots(media))
    pack.add([{"target": "S02", "start": 280, "end": 1240, "text": "a hand turns the dial"}])
    for program in read(pack):
        assert [c.find("name").text if c.find("name") is not None else c.get("name") for c in [*program["root"].iter("clipitem"), *program["root"].iter("asset-clip")]][:2] == ["S01", "S02 a hand turns the dial"]


def test_a_control_sign_breaks_no_file(tmp_path):
    media = film(tmp_path / "a.mp4", 25)
    old, new = read(pack_of(media, [*shots(media), event("text", 1000, 1500, "text", text="Sale\x0c now", role="title")]))
    assert "Sale  now" in old["markers"][0][3] and "Sale  now" in new["markers"][0][2]


def test_a_join_that_takes_time_is_one_cut_and_a_marker(tmp_path):
    media = film(tmp_path / "a.mp4", 25)
    whole = [event("shot", 0, 1000, id="S01", n=1), event("shot", 1000, 2800, id="S02", n=2), event("transition", 1000, 1480, type="dissolve")]
    old, new = read(pack_of(media, [*whole, event("speed", 2000, 2200, **{"from": 1, "to": 2})]))
    assert old["clips"][0][1] == new["clips"][0][1] == 31
    assert old["markers"] == [(25, 37, "join: dissolve", "1.00-1.48 join: dissolve"), (50, 55, "speed: playback speed goes from x1 to x2", "2.00-2.20 speed: playback speed goes from x1 to x2")]
    assert not {e.tag for tree in (old, new) for e in tree["root"].iter()} & {"transitionitem", "transition", "filter", "timeMap"}


def test_things_on_one_frame_share_a_marker_and_the_user_names_what_gets_one(tmp_path, capsys):
    media = film(tmp_path / "a.mp4", 25)
    events = [
        event("beat", 1003, track="music", down=True, bar=2),
        event("text", 1000, 1500, "text", text="50% <OFF> & more", role="title"),
        event("text", 1400, 1500, "text", text="EXIT", role="scene"),
        event("speech", 990, 2000, "voice", text="Half price.", speaker="V1"),
        event("effect", 2799, 2800, "sound", shape="click"),
    ]
    pack = pack_of(media, [*shots(media), *events])
    told = export.export(str(pack.folder))
    main(["export", str(pack.folder), "--markers", "beats", "sounds"])
    chosen = ET.parse(pack.folder / "export" / "a.fcpxml").getroot()
    assert "2 markers for 1 sound effect, 1 beat.\n" in capsys.readouterr().out and [m.get("value")[:5] for m in chosen.iter("marker")] == ["beat,", "sound"]
    assert "what comes at the same moment shares one." in told  # 2 markers for 4 things looks like a fault
    assert "No subtitle file, because no spoken words were made out." in told
    old, new = read(pack)
    assert old["markers"][0][:3] == (25, 38, "text: “50% <OFF> & more”, title +2")
    assert old["markers"][0][3].count(" · ") == 2 and "first of bar 2" in old["markers"][0][3]
    assert [m[0] for m in old["markers"]] == [25, 69] == [m[0] for m in new["markers"]]
    assert new["markers"][0][1:] == old["markers"][0][2:]


def test_too_many_beats_leave_the_first_of_each_bar(tmp_path):
    media = film(tmp_path / "a.mp4", 25)
    pack = pack_of(media, [*shots(media), *(event("beat", i * 5, track="music", down=i % 4 == 0) for i in range(504))])
    told = export.export(str(pack.folder))
    assert "only the first of each bar" in told and "for 126 beats" in told
    crowd = [event("text", i * 40, i * 40 + 30, "text", text=f"Line {i}", role="title") for i in range(68)]
    spoken = [event("speech", i, i + 1, "voice", text="Well.", speaker="V1") for i in range(0, 2800, 4)]
    pack.timeline["events"] += crowd + spoken
    pack.save()
    told = export.export(str(pack.folder))
    assert "68 markers for 68 texts." in told and "none for a sentence and a beat" in told


def test_no_file_of_the_user_is_overwritten(tmp_path):
    media = film(tmp_path / "talk.mp4", 25, sound="stereo")
    pack = str(pack_of(media, [*shots(media), *said("Hello there.", 200)]).folder)
    mine, out = tmp_path / "talk.srt", tmp_path / "edit"
    mine.write_text("put right by hand", "utf-8")
    with pytest.raises(SystemExit, match="talk.srt is there already.*nothing is overwritten"):
        export.export(pack, tmp_path)
    assert mine.read_text("utf-8") == "put right by hand" and not list(tmp_path.glob("*.xml"))  # all or none
    for _ in range(2):  # its own files give way to the next try
        export.export(pack, out)
    (out / "talk.srt").write_text("put right by hand", "utf-8")  # until somebody has worked on one
    with pytest.raises(SystemExit, match="nothing is overwritten"):
        export.export(pack, out)
    assert (out / "talk.srt").read_text("utf-8") == "put right by hand"


@pytest.fixture
def talk(tmp_path):
    """The pack of somebody who says hello."""
    media = film(tmp_path / "talk.mp4", 25, sound="stereo")
    words = said("Hello there.", 200)
    for e in words:
        e["data"]["language"] = "en"
    return pack_of(media, [*shots(media), *words], "talk.mp4.pavfmt").folder


def test_the_commands_that_write_into_the_pack_do_not_stand_in_each_others_way(talk):
    for line in (["export"], ["captions"], ["export"], ["captions", "--fix", "Hello=Hallo"], ["export"], ["export", "--out", str(talk / "export")]):
        main([line[0], str(talk), *line[1:]])
    assert sorted(p.name for p in (talk / "export").iterdir()) == ["talk.fcpxml", "talk.srt", "talk.words.srt", "talk.xml"]
    assert "Hallo there" in (talk / "export/talk.srt").read_text("utf-8")


def test_what_somebody_changed_in_the_pack_stays_and_the_new_file_lies_beside_it(talk, capsys):
    main(["export", str(talk)])
    (talk / "export/talk.srt").write_text("put right by hand", "utf-8")
    for _ in range(2):  # the second try takes the place of the first
        main(["export", str(talk)])
        told = capsys.readouterr().out
        assert "talk.srt was there already and may hold somebody's work, so it stays as it is: the new one is talk-2.srt." in told and "talk-2.srt (subtitles)" in told
    assert (talk / "export/talk.srt").read_text("utf-8") == "put right by hand" and "Hello there" in (talk / "export/talk-2.srt").read_text("utf-8")
    assert sorted(p.name for p in (talk / "export").iterdir()) == ["talk-2.srt", "talk.fcpxml", "talk.srt", "talk.words.srt", "talk.xml"]


def test_a_file_nobody_knows_stays_too_unless_it_says_the_same(talk):
    """One of an earlier version, which kept no list."""
    main(["export", str(talk)])
    (talk / "made.json").unlink()
    (talk / "export/talk.xml").write_text("of an earlier version, or of somebody", "utf-8")
    main(["export", str(talk)])
    assert sorted(p.name for p in (talk / "export").iterdir()) == ["talk-2.xml", "talk.fcpxml", "talk.srt", "talk.words.srt", "talk.xml"]
    assert (talk / "export/talk.xml").read_text("utf-8") == "of an earlier version, or of somebody"


def test_a_pack_that_was_moved_still_knows_its_own_files(talk, tmp_path):
    main(["export", str(talk)])
    (tmp_path / "elsewhere").mkdir()
    for name in ("talk.mp4", "talk.mp4.pavfmt"):
        (tmp_path / name).rename(tmp_path / "elsewhere" / name)
    main(["captions", str(tmp_path / "elsewhere/talk.mp4.pavfmt"), "--fix", "Hello=Hallo"])
    assert not (tmp_path / "elsewhere/talk.mp4.pavfmt/export/talk-2.srt").exists() and "Hallo" in (tmp_path / "elsewhere/talk.mp4.pavfmt/export/talk.srt").read_text("utf-8")


@pytest.mark.parametrize("list_of_files", ["[]", "3", "{", ""])
def test_a_list_of_made_files_that_is_none_counts_as_empty(tmp_path, list_of_files):
    """It lies in the pack, and packs come from strangers too."""
    media = film(tmp_path / "talk.mp4", 25)
    pack = pack_of(media, shots(media))
    (pack.folder / "made.json").write_text(list_of_files, "utf-8")
    with new(tmp_path / "talk-tidy.mp4", (".mp4",), pack.folder) as part:
        part.write_bytes(b"film")
    export.export(str(pack.folder), tmp_path / "edit")
    assert (tmp_path / "talk-tidy.mp4").read_bytes() == b"film" and (tmp_path / "edit/talk.xml").is_file()
    assert len(json.loads((pack.folder / "made.json").read_text("utf-8"))) == 3


def test_it_is_said_where_the_beats_end_before_the_music_does(tmp_path):
    media = film(tmp_path / "a.mp4", 25)
    beats = lambda until: [event("beat", ms, track="music", down=False) for ms in range(100, until, 500)]
    told = lambda *more: export.export(str(pack_of(media, [*shots(media), event("music", 0, 12_000, "music", tempo=120), *more]).folder))
    assert "The beats go from 0.10 to 7.60, 0.50 s apart" in told(*beats(8000)) and "The beats go" not in told(*beats(11_900))


def test_awkward_names_lead_to_the_file(tmp_path):
    media = film(tmp_path / "50% más & #1 [a+b].mp4", 25)
    for program in read(pack_of(media, shots(media))):
        url = urlsplit(program["path"])
        assert url.netloc in ("", "localhost") and not url.fragment and unquote(url.path).lstrip("/") == media.path.resolve().as_posix().lstrip("/")


@pytest.mark.parametrize("sound, channels", [(None, 0), ("mono", 1), ("stereo", 2)])
def test_each_channel_has_its_track_and_moves_with_the_picture(tmp_path, sound, channels):
    media = film(tmp_path / "a.mp4", 25, sound=sound)
    old, new = read(pack_of(media, shots(media)))
    tracks = old["root"].findall("sequence/media/audio/track")
    assert [t.find("clipitem/sourcetrack/trackindex").text for t in tracks] == [str(n + 1) for n in range(channels)]
    names = {c.get("id") for c in old["root"].iter("clipitem")}
    assert len(names) == 5 * (1 + channels) and {l.text for l in old["root"].iter("linkclipref")} == (names if channels else set())
    assert new["root"].find(".//asset").get("audioChannels") == (str(channels) if channels else None)


def test_sound_that_outlasts_the_picture_stays_in_the_edit(tmp_path):
    media = film(tmp_path / "a.mp4", 25, sound="mono", seconds=5)
    for program in read(pack_of(media, [*shots(media), event("effect", 4000, 4100, "sound", shape="click")])):
        assert program["clips"][-1][:2] == (60, 125) and program["markers"][0][0] == 100


def test_the_sound_track_that_was_measured_is_the_one_in_the_edit(tmp_path):
    film(tmp_path / "a.mp4", 25, sound="mono stereo")
    media = Media(tmp_path / "a.mp4", 2)
    pack = pack_of(media, shots(media))
    pack.timeline["source"]["track"] = 2
    pack.save()
    old, new = read(pack)
    assert [t.find("clipitem/sourcetrack/trackindex").text for t in old["root"].findall("sequence/media/audio/track")] == ["2", "3"]
    assert old["root"].find(".//file/media/audio/channelcount").text == new["root"].find(".//asset").get("audioChannels") == "3"
    assert [(s.get("srcCh"), s.get("enabled")) for s in new["root"].find(".//asset-clip").iter("audio-channel-source")] == [("2, 3", "1"), ("1", "0")]
    assert "2 sound tracks. The edit has number 2" in export.export(str(pack.folder))


def said(text, start, step=300, **data) -> list[dict]:
    parts, who = data.pop("parts", text.split()), data.pop("speaker", "V1")
    words = [event("word", start + i * step, start + i * step + step - 50, "voice", text=w, speaker=who) for i, w in enumerate(parts)]
    return [event("speech", start, words[-1]["end"], "voice", text=text, speaker=who), *words]


def test_no_subtitle_outlasts_the_video(tmp_path):
    media = film(tmp_path / "a.mp4", 25, sound="mono")
    pack = pack_of(media, [*shots(media), *said("Hello there.", 2250)])
    export.export(str(pack.folder))
    assert (pack.folder / "export/a.srt").read_text("utf-8").split(" --> ")[1].startswith("00:00:02,800")


def test_the_command_writes_the_files_and_says_what_is_in_them(tmp_path, capsys):
    media = film(tmp_path / "reel.mp4", 30, sound="stereo")
    pack_of(media, [*shots(media), *said("Hello there.", 200)], "reel.mp4.pavfmt")
    main(["export", str(media.path)])
    out = capsys.readouterr().out
    assert "5 clips at 30 frames a second. 1 marker for 1 sentence." in out and len(out) < 1500
    assert {p.name for p in tmp_path.glob("reel.mp4.pavfmt/export/*")} == {"reel.xml", "reel.fcpxml", "reel.srt", "reel.words.srt"}
    main(["export", str(media.path), "--out", str(tmp_path / "edit")])
    assert f"{tmp_path / 'edit' / 'reel.xml'} (Premiere Pro and DaVinci Resolve)\n" in capsys.readouterr().out and (tmp_path / "edit/reel.xml").is_file()
