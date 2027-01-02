import pytest
from test_find import packed, talk
from test_pack import event, timeline

from pavfmt import library
from pavfmt.cli import main
from pavfmt.pack import Pack, fingerprint, folder_for, tool


@pytest.fixture
def films(tmp_path, monkeypatch):
    """Three files, one of them broken, and instead of measuring a pack that says hello."""
    for name in ("b.mp4", "deep/a b.MOV", "broken.mkv", "notes.txt", ".trash/old.mp4"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(name.encode())
    asked = []

    def measure(video, out, again, quick):
        asked.append(video.name)
        if "broken" in video.name:
            return "broken.mkv cannot be read as a video"
        made = timeline(talk("Hello there"), 65_000)
        made["source"] |= {"file": video.name, "id": fingerprint(video), "tool": tool()}
        Pack(folder_for(video, out), made).save()
        return ""

    monkeypatch.setattr(library, "measure", measure)
    return tmp_path, asked


def test_all_videos_of_a_folder_get_a_pack_and_those_that_have_one_are_kept(films, capsys):
    folder, asked = films
    main([str(folder)])
    said = capsys.readouterr()
    assert asked == ["b.mp4", "broken.mkv", "a b.MOV"] and "[3 of 3] deep/a b.MOV" in said.err
    assert said.out.startswith("2 videos, 2:10 in all, and 1 that cannot be read: ") and "broken.mkv has no pack: broken.mkv cannot be read" in said.out
    asked.clear()
    main([str(folder)])
    assert asked == ["broken.mkv"] and "2 done before" in capsys.readouterr().err
    (folder / "b.mp4").write_bytes(b"another cut")
    main([str(folder)])
    assert "b.mp4" in asked and "a b.MOV" not in asked


def test_many_new_videos_are_listed_with_their_price_before_any_is_measured(films, capsys, monkeypatch):
    folder, asked = films
    (folder / "b.mp4").rename(folder / "c.mp4")
    main([str(folder / "deep")])  # one is there already
    for n in range(4):
        (folder / "deep" / f"new {n}.mp4").write_bytes(b"x%d" % n)
    monkeypatch.setattr(library, "length", lambda v: 120_000.0)
    asked.clear()
    capsys.readouterr()
    main([str(folder / "deep")])
    said = capsys.readouterr().out
    assert not asked and said.startswith("1 video, 1:05 in all") and "4 videos here are not measured yet, 8:00 in all. Measuring them takes about 14:00. Nothing was measured now." in said
    assert "new 2.mp4, 2:00" in said and "--all" in said
    main([str(folder / "deep"), "--all"])
    assert len(asked) == 4
    monkeypatch.setattr(library, "length", lambda v: 900_000.0)
    asked.clear()
    main([str(folder), "--again"])
    assert not asked and "Nothing was measured now" in capsys.readouterr().out  # few, but long


def test_a_folder_in_which_every_video_was_exported_anew_is_no_dead_end(films, capsys, monkeypatch):
    folder, asked = films
    monkeypatch.setattr(library, "FEW", 1)
    main([str(folder), "--all"])
    for name in ("b.mp4", "deep/a b.MOV"):
        (folder / name).write_bytes(b"another film " + name.encode())
    asked.clear()
    main([str(folder)])
    told = capsys.readouterr().out.split("Nothing was measured now.")[-2:]
    assert "b.mp4" in told[-1] and "--all" in told[-1] and not asked  # what it costs, and the line that does it
    main([str(folder), "--all"])
    assert {"b.mp4", "a b.MOV"} <= set(asked) and "begins “Hello there”" in capsys.readouterr().out


def test_packs_may_go_to_another_folder_under_the_same_names(films, tmp_path_factory, capsys):
    folder, out = films[0], tmp_path_factory.mktemp("out")
    main([str(folder), "--out", str(out)])
    assert (out / "deep" / "a b.MOV.pavfmt" / "brief.md").is_file() and not (folder / "b.mp4.pavfmt").exists()
    assert "2 videos" in capsys.readouterr().out


def test_a_line_tells_what_a_video_is(tmp_path, capsys):
    name = event("name", 0, name="ILSE BRANDT", sure=True, person=1, speaker="V1", signs=[])
    title = event("text", 0, 900, "text", text="BREAD AT HOME", role="title", height=40)
    song = event("music", 0, 9000, "music", tempo=96.2)
    packed(tmp_path, "a.mp4", [*talk("Good morning and welcome to my kitchen where we bake"), name, title, song])
    packed(tmp_path, "b.mp4", [], findings=[("video", 0, 60_000, "A dog runs along a beach"), ("S01", 0, 30_000, "A brown dog")])
    main(["find", str(tmp_path)])
    told = capsys.readouterr().out
    assert "a.mp4.pavfmt · 1:00 · people: Ilse Brandt · shows “BREAD AT HOME” · begins “Good morning and" in told and "music 96 BPM" in told
    assert "b.mp4.pavfmt · 1:00 · A dog runs along a beach · nobody talks · 1 note" in told and "1 of 2 videos have no notes" in told


def test_sound_files_count_where_there_is_no_video(tmp_path):
    for name in ("talk.mp3", "deep/song.FLAC", "notes.txt"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).touch()
    assert [v.name for v in library.walk(tmp_path)[1]] == ["talk.mp3", "song.FLAC"]
    (tmp_path / "old.VOB").touch()
    assert [v.name for v in library.walk(tmp_path)[1]] == ["old.VOB"]


def test_a_folder_without_videos_says_so(tmp_path):
    with pytest.raises(SystemExit, match="There is no video in"):
        main([str(tmp_path)])
