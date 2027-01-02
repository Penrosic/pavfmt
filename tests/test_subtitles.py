import re
from pathlib import Path

import numpy as np
import pytest
from test_export import film, pack_of, said, shots
from test_pack import event

from pavfmt import subtitles
from pavfmt.cli import main
from pavfmt.media import Media
from pavfmt.pack import Pack
from pavfmt.subtitles import TALL, WIDE, one_by_one, spoken


def captions(events, line, *length):
    return subtitles.captions(spoken(events), line, *length)


def told(events, line=WIDE) -> list[str]:
    return [" / ".join(map(subtitles.text, cue.lines)) for cue in captions(events, line)]


def test_a_caption_ends_with_a_thought_and_its_lines_are_of_one_length():
    events = said("We went up the hill in the morning, and nobody was there to open the gate for us.", 1000, 200)
    assert told(events) == ["We went up the hill in the morning,", "and nobody was there / to open the gate for us."]
    for line in told(events, TALL):
        assert all(len(part) <= TALL and " " in part for part in line.split(" / "))


def test_a_name_stays_in_one_caption():
    assert any("Maria Joana Lopes" in cue for cue in told(said("we sent all of it to our friend Maria Joana Lopes last week", 0, 250), TALL))


def test_no_line_ends_with_the():
    events = said("There is nothing in this box that anybody in the whole wide world could ever want to buy from the man next door", 0, 250)
    assert not [part for cue in told(events, TALL) for part in cue.split(" / ") if part.endswith((" the", " to", " in"))]


def test_short_sentences_of_one_voice_share_a_caption_and_those_of_two_do_not():
    assert told(said("Yes. I know.", 0) + said("So do I.", 1000, speaker="V2")) == ["Yes. I know.", "So do I."]


def test_an_abbreviation_ends_no_sentence():
    assert told(said("She asked Dr. Lind about the results of the long test today", 0, 200), TALL)[0] != "She asked Dr."


def test_a_caption_stays_a_moment_but_never_into_the_next():
    events = said("Go.", 0, 300) + said("Then we wait here.", 5000) + said("And we leave.", 6300)
    assert [(c.start, c.end) for c in captions(events, WIDE)] == [(0, 1000), (5000, 7650)]
    assert [(c.start, c.end) for c in one_by_one(spoken(events))][:2] == [(0, 250), (5000, 5250)]


def test_two_who_talk_at_once_share_a_caption_or_are_both_read_to_the_end():
    events = said("Yes I am sure", 3_600_000)
    events[2]["data"]["doubt"] = True
    events += said("No", 3_600_900, speaker="V2")
    assert subtitles.srt(captions(events, WIDE)) == "1\n01:00:00,000 --> 01:00:01,650\n- Yes I am sure\n- No\n"
    long = said("Yes I am sure that we left the key of the old boat house under the blue pot", 0)
    cues = captions(long + said("No", 900, speaker="V2"), WIDE)
    assert cues[0].end == long[-1]["end"] and [subtitles.text(part) for part in cues[1].lines] == ["No"]


def test_the_last_caption_ends_with_the_video():
    assert captions(said("We wait here.", 1000), WIDE, 1900)[0].end == 1900


def test_one_word_that_was_given_to_another_voice_goes_to_its_sentence():
    events = said("The", 0, 200, speaker="V2") + said("beekeeper waits", 200, 300) + said("here.", 800, 300, speaker="V2") + said("Why?", 1100, 300, speaker="V3")
    assert told(events) == ["The beekeeper waits here.", "Why?"]


def test_hesitation_is_left_out_and_its_capital_and_stop_are_not():
    events = said("Um, most cats, uh, sleep a lot, um. Hmm, yes.", 0)
    for e in events:
        if e["kind"] == "word" and e["data"]["text"] in ("Um,", "uh,", "um.", "Hmm,"):
            e["data"]["filler"] = True
    assert told(events) == ["Most cats, sleep a lot. Hmm, yes."]


def test_a_line_too_long_for_the_picture_is_written_smaller():
    size = lambda text: re.search(r",,0,0,0,,(?:\{\\fs(\d+)\})?", subtitles.ass(captions(said(text, 0), TALL), (1080, 1920)))[1]
    assert size("Short words") is None and int(size("Donaudampfschifffahrtsgesellschaft")) <= 50 and int(size("WE WANT MORE ROOM NOW")) < 72


def test_chinese_has_no_spaces_and_counts_twice():
    text = "你今天看起来很高兴因为我们终于可以一起去海边看日出了"
    lines = [part for cue in told(said(text, 0, 150, parts=list(text))) for part in cue.split(" / ")]
    assert "".join(lines) == text and max(map(len, lines)) <= WIDE // 2


def test_a_word_longer_than_a_line_stays_whole():
    word = "Donaudampfschifffahrtsgesellschaft"
    assert told(said(f"Die {word} ist pleite", 0), TALL) == ["Die", word, "ist pleite"]


def test_the_word_that_is_said_is_lit():
    rows = [r for r in subtitles.ass(captions(said("Keep {it} simple", 1000), TALL), (1080, 1920)).splitlines() if r.startswith("Dialogue")]
    assert [re.search(r"\{\\c&H00D7FF&\}(.+?)\{\\c\}", r)[1] for r in rows] == ["Keep", "(it)", "simple"]
    assert [r.split(",")[1:3] for r in rows] == [["0:00:01.00", "0:00:01.30"], ["0:00:01.30", "0:00:01.60"], ["0:00:01.60", "0:00:02.35"]]


def test_a_fix_is_kept_for_every_later_file(tmp_path, capsys):
    events = said("Ask Joan Doe, or Mister Lee. Joan Doe knows.", 0)
    for e in events:
        e["data"]["language"] = "en"
    pack_of(film(tmp_path / "a.mp4", 25, seconds=2), events, "a.mp4.pavfmt")
    video, new = str(tmp_path / "a.mp4"), tmp_path / "talk.srt"
    main(["captions", video, "--fix", "joan doe=Joanne van Dow", "Mister Lee=Li"])
    main(["captions", video, "--save", str(new)])
    assert "Ask Joanne van Dow, or Li. Joanne van Dow knows." in " ".join(row for row in new.read_text("utf-8").split("\n") if row.strip("0123456789") and "-->" not in row)
    assert str(new) in capsys.readouterr().out
    (tmp_path / "mine.srt").write_text("by hand", "utf-8")
    for given, says in ((["--fix", "Jane=Joan"], "Not heard.*Jane"), (["--fix", "Jane"], "--fix takes"), (["--save", str(tmp_path / "mine.srt")], "there already")):
        with pytest.raises(SystemExit, match=says):
            main(["captions", video, *given])


def test_captions_put_right_by_hand_stay_and_are_named(tmp_path, capsys):
    events = said("Ask Joan now.", 0)
    for e in events:
        e["data"]["language"] = "en"
    folder = pack_of(film(tmp_path / "a.mp4", 25, seconds=2), events, "a.mp4.pavfmt").folder / "export"
    video = str(tmp_path / "a.mp4")
    main(["captions", video])
    (folder / "a.srt").write_text("by hand", "utf-8")
    capsys.readouterr()
    main(["captions", video, "--as", "vtt", "--fix", "Joan=Joanne"])  # writes the .srt anew as well
    assert "Written anew with these words: a-2.srt (a.srt may hold somebody's work and stays as it is)." in capsys.readouterr().out
    main(["captions", video])
    told = capsys.readouterr().out
    assert "the new one is a-2.srt" in told and f"in {folder / 'a-2.srt'}" in told
    assert (folder / "a.srt").read_text("utf-8") == "by hand" and "Ask Joanne now." in (folder / "a-2.srt").read_text("utf-8")
    assert sorted(p.name for p in folder.iterdir()) == ["a-2.srt", "a.srt", "a.vtt"]


def test_a_fix_given_twice_is_no_fault_and_files_made_before_it_are_written_anew(tmp_path, capsys):
    events = said("Ask Joan now.", 0)
    for e in events:
        e["data"]["language"] = "en"
    pack_of(film(tmp_path / "a.mp4", 25, seconds=2), events, "a.mp4.pavfmt")
    video, srt = str(tmp_path / "a.mp4"), tmp_path / "a.mp4.pavfmt/export/a.srt"
    main(["captions", video])
    main(["captions", video, "--as", "vtt", "--fix", "Joan=Joanne"])
    assert "Ask Joanne now." in srt.read_text("utf-8") and "Written anew with these words: a.srt." in capsys.readouterr().out
    main(["captions", video, "--fix", "Joan=Joanne"])
    assert "Ask Joanne now." in srt.read_text("utf-8")


def test_a_file_with_times_becomes_captions_and_what_is_too_long_is_cut_anew():
    text = "\ufeffWEBVTT\n\n00:01.000 --> 00:03.500 align:start\n<i>Wir warten</i> hier.\n\n2\n00:00:04,000 --> 00:00:10,000\nDann gehen wir zusammen den ganzen Weg hinunter zum Fluss, und dort wartet schon das kleine Boot auf uns.\n3\n00:00:11,000 --> 00:00:13,000\n你好，世界很大。iPhone 也很好。\n"
    first, *middle, last = subtitles.entries(text, TALL)
    assert (first.start, first.end, subtitles.text(first.lines[0])) == (1000, 3500, "Wir warten hier.")
    assert middle[0].start == 4000 and middle[-1].end == 10000 and len(middle) > 1
    assert all(len(c.lines) < 3 and max(subtitles.width(subtitles.text(part)) for part in c.lines) <= TALL for c in middle)
    assert " ".join(subtitles.text(part) for c in middle for part in c.lines) == "Dann gehen wir zusammen den ganzen Weg hinunter zum Fluss, und dort wartet schon das kleine Boot auf uns."
    assert "".join(subtitles.text(part) for part in last.lines).replace(" ", "") == "你好，世界很大。iPhone也很好。"


def test_captions_of_your_own_are_burnt_in(tmp_path, capsys):
    pack_of(film(tmp_path / "a.mp4", 25, seconds=2), said("We wait here.", 0), "a.mp4.pavfmt")
    video, own = str(tmp_path / "a.mp4"), tmp_path / "a.de.srt"
    own.write_text("1\n00:00:00,500 --> 00:00:01,500\nWir warten hier.\n", "utf-8")
    main(["captions", video, "--from", str(own), "--save", str(tmp_path / "de.mp4")])
    told = capsys.readouterr().out
    made = (tmp_path / "a.mp4.pavfmt/export/a.de.ass").read_text("utf-8")
    assert "Dialogue: 0,0:00:00.50,0:00:01.50,Words,,0,0,0,,Wir warten hier." in made and "We wait" not in made
    assert (tmp_path / "de.mp4").is_file() and "1 caption" in told and "misheard" not in told and "in the picture, in white." in told
    for more, says in ((["--look", "words"], "time of every word"), (["--fix", "a=b"], "as it is"), (["--as", "txt"], "as it is")):
        with pytest.raises(SystemExit, match=says):
            main(["captions", video, "--from", str(own), *more])
    inside = tmp_path / "a.mp4.pavfmt/export/a.srt"
    inside.write_text(mine := "1\n00:00:00,500 --> 00:00:01,500\nMine, as I left it, and much longer than one line.\n", "utf-8")
    with pytest.raises(SystemExit, match="is that file already"):
        main(["captions", video, "--from", str(inside), "--as", "srt"])
    assert inside.read_text("utf-8") == mine
    own.write_text("Wir warten hier.", "utf-8")
    with pytest.raises(SystemExit, match="holds no captions with times"):
        main(["captions", video, "--from", str(own)])
    own.write_text("1\n00:01:00,500 --> 00:01:01,500\nWir warten hier.\n", "utf-8")
    with pytest.raises(SystemExit, match="after the end"):
        main(["captions", video, "--from", str(own)])


@pytest.mark.parametrize(
    ("asked", "says"),
    [
        ("--part 0-1 --track --save n.mp4", "Cut the part out first"),
        ("--part 0-1 --save n.mp4", "Cut the part out first"),
        ("--part 0-1 --as srt --save n.mp4", "Cut the part out first"),
        ("--part 0-1 --from own.srt", "as it is"),
        ("--track", "add --save NEW"),
        ("--track --save n.srt", "add --save NEW"),
        ("--track --as vtt --save n.mp4", "--as vtt writes a file"),
        ("--track --look box --save n.mp4", "nothing is drawn"),
        ("--track --place top --save n.mp4", "nothing is drawn"),
        ("--track --from own.ass --save n.mp4", "is drawn as it is"),
        ("--as srt --save n.mp4", "--as srt writes a file"),
        ("--as txt --save n.mp4", "--as txt writes a file"),
        ("--as vtt --save n.srt", "ends in .srt, and --as says vtt"),
        ("--as txt --save n.srt", "ends in .srt, and --as says txt"),
        ("--look box", "--look and --place are for captions that are drawn"),
        ("--place top --as vtt", "--look and --place are for captions that are drawn"),
        ("--look plain --save n.srt", "--look and --place are for captions that are drawn"),
        ("--from own.srt --as vtt --look box", "--look and --place are for captions that are drawn"),
        ("--from own.ass --as vtt", "is drawn as it is"),
        ("--from own.ass", "is drawn as it is"),
        ("--from own.srt --save own.srt", "is that file already"),
        ("--from own.srt --names", "as it is"),
    ],
)
def test_what_does_not_go_together_is_refused_and_nothing_is_written(tmp_path, monkeypatch, asked, says):
    talked(tmp_path, monkeypatch)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit, match=says):
        main(["captions", "a.mp4", *asked.split()])
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize(
    ("asked", "drawn", "track", "written"),
    [
        ("", 0, "", "export/a.srt: We wait"),
        ("--as vtt", 0, "", "export/a.vtt: We wait"),
        ("--as txt --save n.txt", 0, "", "n.txt: We wait"),
        ("--as ass --look box --place top", 0, "", "export/a.ass: We wait"),
        ("--part 0-1 --save n.srt", 0, "", "n.srt: We wait"),
        ("--part 0-1 --as ass --look plain", 0, "", "export/a.0-1.ass: We wait"),
        ("--save n.mp4", 1, "", "export/a.ass: We"),
        ("--as ass --look plain --save n.mp4", 1, "", "export/a.ass: We wait"),
        ("--track --save n.mp4", 0, "We wait here.", ""),
        ("--track --names --save n.mp4", 0, "V1: We wait here.", ""),
        ("--from own.srt", 0, "", "export/own.ass: Mine"),
        ("--from own.srt --as vtt", 0, "", "export/own.vtt: Mine"),
        ("--from own.srt --save n.mp4 --look box", 1, "", "export/own.ass: Mine"),
        ("--from own.srt --track --save n.mp4", 0, "Mine now.", ""),
        ("--from a.mp4.pavfmt/export/a.srt --track --save n.mp4", 0, "Put right.", ""),
        ("--from a.mp4.pavfmt/export/a.srt --save n.mp4", 1, "", "export/a.ass: Put right"),
        ("--from own.ass --save n.mp4", 1, "", ""),
    ],
)
def test_what_goes_together_does_what_was_asked(tmp_path, monkeypatch, asked, drawn, track, written):
    import av

    talked(tmp_path, monkeypatch, corrected="a.mp4.pavfmt" in asked)
    main(["captions", "a.mp4", *asked.split()])
    if "n.mp4" in asked:
        with av.open("n.mp4") as new:
            told = [bytes(p)[2:].decode("utf-8") for s in new.streams.subtitles for p in new.demux(s) if p.size > 2]
        plain, made = (np.stack([f.image for f in Media(tmp_path / name).frames(width=32)][:6]).astype(int) for name in ("a.mp4", "n.mp4"))
        assert " ".join(told) == track and (np.abs(plain - made).max() > 12) == bool(drawn)
    if "own.srt" in asked:
        assert Path("own.srt").read_text("utf-8").endswith("Mine now.\n")
    if "a.mp4.pavfmt" in asked:
        assert Path("a.mp4.pavfmt/export/a.srt").read_text("utf-8").endswith("Put right.\n") and not Path("a.mp4.pavfmt/export/a-2.srt").exists()
    if written:
        name, words = written.split(": ")
        assert words in re.sub(r"\{[^}]*\}", "", Path(name.replace("export", "a.mp4.pavfmt/export")).read_text("utf-8"))


@pytest.mark.parametrize("more", ["", " --track"])
def test_the_way_to_a_part_with_its_captions_is_told_and_works(tmp_path, monkeypatch, more):
    import shlex

    import av

    talked(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as said:
        main(["captions", "a.mp4", "--part", "0.4-2", *more.split(), "--save", "n.mp4"])
    for line in re.findall(r"pavfmt (.+?)(?:, then|$)", str(said.value)):
        main(shlex.split(line))
    with av.open("NEW.mp4") as new:
        assert new.duration / av.time_base == pytest.approx(1.6, abs=0.09) and len(new.streams.subtitles) == bool(more)
    assert "here." in Path("PART.srt").read_text("utf-8") and not Path("n.mp4").exists()


def talked(tmp_path, monkeypatch, corrected=False):
    """A video of two seconds in which somebody talks, two files with captions of the user's own, and maybe one of ours that was put right."""
    pack = pack_of(film(tmp_path / "a.mp4", 25, seconds=2), said("We wait here.", 0), "a.mp4.pavfmt")
    monkeypatch.chdir(tmp_path)
    own = "1\n00:00:00,000 --> 00:00:01,500\n{}\n"
    Path("own.srt").write_text(own.format("Mine now."), "utf-8")
    Path("own.ass").write_text(subtitles.ass(subtitles.entries(own.format("Mine now."), WIDE), (32, 32), "plain"), "utf-8")
    if corrected:
        (pack.folder / "export").mkdir()
        (pack.folder / "export/a.srt").write_text(own.format("Put right."), "utf-8")


def test_another_colour_and_size_by_changing_the_file_that_is_drawn(tmp_path, capsys):
    source = film(tmp_path / "a.mp4", 25, seconds=2)
    pack_of(source, said("We wait here.", 0), "a.mp4.pavfmt")
    video, own = str(source.path), tmp_path / "red.ass"
    main(["captions", video, "--as", "ass", "--look", "plain"])
    made = (tmp_path / "a.mp4.pavfmt/export/a.ass").read_text("utf-8")
    own.write_text(re.sub(r"(Style: Words,Arial),\d+,&H00FFFFFF", r"\1,20,&H000000FF", made), "utf-8")
    main(["captions", video, "--from", str(own), "--save", str(tmp_path / "red.mp4")])
    picture = next(iter(Media(tmp_path / "red.mp4").frames(pick={5}, width=32))).image.astype(int)
    assert (picture[..., 0] - picture[..., 1]).max() > 30 and "drawn as it is" in capsys.readouterr().out
    for more in ([], ["--save", str(tmp_path / "b.mp4"), "--place", "top"]):
        with pytest.raises(SystemExit, match="drawn as it is"):
            main(["captions", video, "--from", str(own), *more])


@pytest.mark.parametrize(("ending", "to"), [("mp4", "mp4"), ("mkv", "mkv"), ("mp4", "mkv")])
def test_captions_as_a_track_leave_picture_and_sound_as_they_are(tmp_path, capsys, ending, to):
    import av

    source = film(tmp_path / f"a.{ending}", 25, sound="stereo", seconds=2)
    pack_of(source, said("We wait here.", 0), f"a.{ending}.pavfmt")
    own, made = tmp_path / "a.de.srt", tmp_path / f"b.{to}"
    own.write_text("1\n00:00:00,500 --> 00:00:01,500\nWir warten\nhier.\n\n2\n00:00:01,400 --> 00:00:02,000\nUnd dann?\n", "utf-8")
    main(["captions", str(source.path), "--from", str(own), "--track", "--save", str(made)])
    told = capsys.readouterr().out
    assert "switch on and off" in told and "Chrome shows none" in told and ("--save NEW.mkv" in told) == (to == "mp4")
    with av.open(str(made)) as new, av.open(str(source.path)) as old:
        assert new.streams.subtitles[0].metadata["language"] == "deu"
        told = [(round(float(p.pts * p.time_base), 2), round(float(p.duration * p.time_base), 2), bytes(p).decode("utf-8", "ignore").lstrip("\0\x01\x02\x10\x11\t")) for p in new.demux(subtitles=0) if p.size > 2]
        assert [(a, b) for a, b, _ in told] == [(0.5, 0.9), (1.4, 0.6)] and [t.split() for *_, t in told] == [["Wir", "warten", "hier."], ["Und", "dann?"]]
    with av.open(str(made)) as new, av.open(str(source.path)) as old:
        assert [bytes(p) for p in new.demux(video=0, audio=0) if p.size] == [bytes(p) for p in old.demux() if p.size]
    main(["captions", str(made), "--from", str(own), "--track", "--save", str(tmp_path / "twice.mkv")])  # one that has a track already
    for more, says in ((["--track"], "--save NEW"), (["--track", "--look", "box", "--save", str(made)], "nothing is drawn")):
        with pytest.raises(SystemExit, match=says):
            main(["captions", str(source.path), *more])


def test_no_words_in_a_part_say_nothing_of_the_rest(tmp_path, capsys):
    source = film(tmp_path / "a.mp4", 25, seconds=2)
    pack = pack_of(source, said("We wait here.", 1500), "a.mp4.pavfmt")
    with pytest.raises(SystemExit) as told:
        main(["captions", str(source.path), "--part", "0.2-1.2"])
    assert str(told.value) == "Nobody talks in a.mp4 from 0:00.2 to 0:01.2, as measured. There is nothing to write down: say so to the user."
    pack.timeline |= {"events": [], "source": pack.timeline["source"] | {"part": [200, 1200]}}
    pack.save()
    only = "Nobody talks in a.mp4 from 0:00.2 to 0:01.2, as measured. Only that part was measured, the rest is not known: `pavfmt VIDEO` measures it."
    for command in (["captions"], ["talk"], ["words", "Tamsin"]):
        with pytest.raises(SystemExit) as told:
            main([command[0], str(pack.folder), *command[1:]])
        assert str(told.value) == only


def test_repeats_stay_in_captions_and_are_said_with_their_times(tmp_path, capsys):
    source = film(tmp_path / "a.mp4", 25, seconds=70)
    pack_of(source, said("She went went back inside.", 62000), "a.mp4.pavfmt")
    main(["captions", str(source.path)])
    assert "Word for word, repeats too. Said twice: 1:02 went." in capsys.readouterr().out


def test_your_own_captions_need_no_measuring(tmp_path, capsys, monkeypatch):
    from pavfmt import cli

    monkeypatch.setattr(cli, "make", lambda *_, **__: pytest.fail("it was measured"))
    film(tmp_path / "a.mp4", 25, seconds=2)
    (tmp_path / "mine.srt").write_text("1\n00:00:00,500 --> 00:00:01,500\nWir warten hier.\n", "utf-8")
    main(["captions", str(tmp_path / "a.mp4"), "--from", str(tmp_path / "mine.srt"), "--save", str(tmp_path / "b.mp4"), "--look", "box"])
    told = capsys.readouterr().out
    assert (tmp_path / "b.mp4").is_file() and "whether they lie over text" in told and "in the picture, white on a dark box." in told
    assert not (tmp_path / "a.mp4.pavfmt/timeline.json").exists()


def test_your_own_captions_are_for_the_whole_video_though_only_a_part_was_measured(tmp_path, capsys, monkeypatch):
    talked(tmp_path, monkeypatch)
    Path("a.mp4.pavfmt").rename("a.mp4.part-0-1.pavfmt")
    pack = Pack(Path("a.mp4.part-0-1.pavfmt"))
    pack.timeline["source"]["part"] = [0, 1000]
    pack.save()
    main(["captions", "a.mp4", "--from", "own.srt", "--track", "--save", "n.mp4"])
    assert "ONLY" not in capsys.readouterr().out and Path("n.mp4").is_file()


def test_what_the_user_put_right_is_doubted_no_more(tmp_path, capsys):
    events = said("Ask Joan about Perl now.", 0)
    for e in events:
        e["data"]["language"] = "en"
        if e["data"]["text"] in ("Joan", "Perl"):
            e["conf"], e["data"]["doubt"] = 0.3, True
    pack_of(film(tmp_path / "a.mp4", 25, seconds=2), events, "a.mp4.pavfmt")
    main(["captions", str(tmp_path / "a.mp4"), "--fix", "Joan=Joanne"])
    (line,) = [x for x in capsys.readouterr().out.splitlines() if x.startswith("These words may be misheard")]
    assert "Perl" in line and "Joanne" not in line


def test_a_word_that_the_caption_in_the_picture_says_too_is_not_doubted(tmp_path):
    events = said("More boats than in Sousse.", 0)
    for e in events:
        if e["data"]["text"] in ("More", "Sousse."):
            e["data"]["doubt"] = True
    events.append(event("text", 0, 2000, "text", text="more boats than in souse", role="caption", conf=1.0))
    (line,) = [x for x in subtitles.save(pack_of(film(tmp_path / "a.mp4", 25, seconds=2), events), "srt").splitlines() if x.startswith("These words may be misheard")]
    assert "Sousse" in line and "More" not in line


def test_what_was_hardly_heard_stays_and_is_named(tmp_path):
    events = said("We went to Sousse.", 0)
    events[-1]["data"]["doubt"] = True
    pack = pack_of(film(tmp_path / "a.mp4", 25, seconds=2), events)
    pack.timeline["source"]["part"] = [60_000, 120_000]
    told = subtitles.save(pack, "srt")
    assert "We went to Sousse." in next(pack.folder.glob("export/*.srt")).read_text("utf-8")
    assert "misheard: 0:00 Sousse." in told and told.startswith("ONLY 1:00 to 2:00 was measured")


def test_a_name_stands_where_somebody_else_begins():
    events = said("We wait here. Then we go.", 0) + said("Why?", 3000, speaker="V2") + said("It rains.", 4000, speaker="V2")
    events.append(event("name", 0, 0, name="Nora", sure=True, speaker="V2"))
    cues = subtitles.captions(spoken(events, named=True), WIDE)
    assert [" ".join(map(subtitles.text, c.lines)) for c in cues] == ["V1: We wait here. Then we go.", "Nora: Why?", "It rains."]


def test_captions_of_a_part_begin_at_0(tmp_path):
    events = said("We wait here.", 0) + said("Then it rains.", 1000) + said("And it stops.", 3000)
    pack = pack_of(film(tmp_path / "a.mp4", 25, seconds=5), events)
    told = subtitles.save(pack, "srt", out=tmp_path / "bit.srt", part=(900, 2500))
    assert (tmp_path / "bit.srt").read_text("utf-8").startswith("1\n00:00:00,100 --> ") and "Then it rains." in (made := (tmp_path / "bit.srt").read_text("utf-8")) and "wait" not in made and "stops" not in made
    assert "its times begin at 0" in told and "00:00:01,450" in made
    with pytest.raises(SystemExit, match="Cut the part out first"):
        subtitles.save(pack, "ass", out=tmp_path / "b.mp4", part=(900, 2500))


def test_a_transcript_has_a_time_and_a_name_where_somebody_begins():
    events = said("We wait here. Um, then we go.", 61_000) + said("Why?", 64_000, speaker="V2") + said("It rains.", 65_000, speaker="V2") + said("And stops.", 70_000, speaker="V2")
    next(e for e in events if e["data"]["text"] == "Um,")["data"]["filler"] = True
    events.append(event("name", 0, 0, name="Nora", sure=True, speaker="V2"))
    assert subtitles.transcript(events) == "1:01 V1: We wait here. Then we go.\n\n1:04 Nora: Why? It rains.\n\n1:10 Nora: And stops.\n"


def test_a_sign_that_was_hardly_heard_is_named_with_its_neighbours(tmp_path):
    events = said("我们去海边。", 0, 200, parts=list("我们去海边。")[:5])
    next(e for e in events if e["kind"] == "word" and e["data"]["text"] == "海")["conf"] = 0.3
    assert "misheard: 0:00 去海边." in subtitles.save(pack_of(film(tmp_path / "a.mp4", 25, seconds=2), events), "srt")


def test_several_languages_are_told(tmp_path):
    events = said("We wait here now.", 0) + said("Hasta luego.", 1400)
    for e, code in zip([e for e in events if e["kind"] == "speech"], ("en", "es")):
        e["data"]["language"] = code
    assert "Several languages are spoken: en 67%, es 33%." in subtitles.save(pack_of(film(tmp_path / "a.mp4", 25, seconds=2), events), "srt")


def test_a_quick_look_that_knows_no_voices_has_captions_too():
    events = said("We wait here. Then we go.", 0)
    for e in events:
        del e["data"]["speaker"]
    assert told(events) == ["We wait here. Then we go."]


def test_text_under_the_captions_is_named():
    cues = captions(said("Hello there.", 1000), TALL)
    low, high, late = (event("text", at, at + 900, "text", text="x", box=[200, y, 600, 80]) for at, y in ((1200, 1400), (1200, 300), (9000, 1400)))
    assert subtitles.covered([low, high, late], cues, (1080, 1920)) == [low]
    assert subtitles.covered([low, high, late], cues, (1080, 1920), place="top") == [high]


def test_few_words_at_a_time_never_run_over_a_stop():
    cues = subtitles.few(spoken(said("So we go. It was a really extraordinary day for all of us", 0)), 5000)
    told = [subtitles.text(c.lines[0]) for c in cues]
    assert told[:2] == ["So we go.", "It was a"] and all(len(t) <= 14 or " " not in t for t in told) and max(len(t.split()) for t in told) <= 3
    assert all(a.end <= b.start for a, b in zip(cues, cues[1:])) and cues[-1].end <= 5000


@pytest.mark.parametrize(("look", "rows"), [("lit", 3), ("words", 3), ("plain", 1), ("box", 1)])
def test_looks_differ_in_what_is_lit(look, rows):
    made = subtitles.ass(captions(said("Keep it simple", 1000), TALL), (1080, 1920), look, "top")
    assert made.count("Dialogue") == rows and made.count("00D7FF") == (rows if rows > 1 else 0) and re.search(r"Style: .*,8,54,54,230,-1", made)


def test_captions_are_drawn_into_a_new_video(tmp_path):
    media = film(tmp_path / "a.mp4", 25, sound="stereo", seconds=2)
    pack_of(media, [*shots(media), *said("MMMM MMMM", 400, 700)], "a.mp4.pavfmt")
    main(["captions", str(media.path), "--save", str(tmp_path / "b.mp4")])
    old, new = ({f.index: f.image.astype(int) for f in Media(tmp_path / name).frames()} for name in ("a.mp4", "b.mp4"))
    drawn = [i for i in new if np.abs(new[i] - old[i]).max() > 30]
    assert len(new) == len(old) and drawn == list(range(10, max(drawn) + 1)) and max(drawn) >= 43


def test_linux_is_given_fonts_that_are_there(tmp_path, monkeypatch):
    from pavfmt import lettering
    from pavfmt.film import with_fonts

    (folder := tmp_path / "fonts").mkdir()
    made = subtitles.ass(captions(said("Keep it", 0), WIDE), (640, 360)).replace("Arial", "No Such Font").replace("Keep", r"{\fnNone Either}Keep")
    (tmp_path / "a.ass").write_text(made, "utf-8")
    drawn = with_fonts(tmp_path / "a.ass", folder).read_text("utf-8")
    names = {lettering.face(file, n).getname()[0] for file, n in lettering.faces() if (folder / Path(file).name).is_file()}
    (name,) = {a or b for a, b in re.findall(r"Style: Words,([^,]+)|\\fn([^}]+)", drawn)}
    assert name in names and drawn.replace(name, "") == re.sub("No Such Font|None Either", "", made)
    monkeypatch.setattr(lettering, "faces", list)
    with pytest.raises(SystemExit, match="No font on this computer"):
        with_fonts(tmp_path / "a.ass", folder)


def test_web_captions_keep_signs_that_mean_something_there():
    assert subtitles.vtt(captions(said("Salt & pepper <3", 0), WIDE)) == "WEBVTT\n\n00:00:00.000 --> 00:00:01.650\nSalt &amp; pepper &lt;3\n"
