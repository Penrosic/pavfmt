import re

import numpy as np
import pytest
from test_export import film, pack_of, said, shots
from test_pack import event

from pavfmt import subtitles
from pavfmt.cli import main
from pavfmt.media import Media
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


def test_what_the_user_put_right_is_doubted_no_more(tmp_path, capsys):
    events = said("Ask Joan about Perl now.", 0)
    for e in events:
        e["data"]["language"] = "en"
        if e["data"]["text"] in ("Joan", "Perl"):
            e["conf"], e["data"]["doubt"] = 0.3, True
    pack_of(film(tmp_path / "a.mp4", 25, seconds=2), events, "a.mp4.pavfmt")
    main(["captions", str(tmp_path / "a.mp4"), "--fix", "Joan=Joanne"])
    (line,) = [x for x in capsys.readouterr().out.splitlines() if x.startswith("Look over these words")]
    assert "Perl" in line and "Joanne" not in line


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
    drawn = [i for i in new if np.abs(new[i] - old[i]).max() > 60]
    assert len(new) == len(old) and drawn == list(range(10, max(drawn) + 1)) and max(drawn) >= 43


def test_web_captions_keep_signs_that_mean_something_there():
    assert subtitles.vtt(captions(said("Salt & pepper <3", 0), WIDE)) == "WEBVTT\n\n00:00:00.000 --> 00:00:01.650\nSalt &amp; pepper &lt;3\n"
