import re

import numpy as np
import pytest
from test_export import film, pack_of, said, shots
from test_pack import event

from pavfmt import subtitles
from pavfmt.cli import main
from pavfmt.media import Media
from pavfmt.subtitles import TALL, WIDE, one_by_one, spoken


def captions(events, line):
    return subtitles.captions(spoken(events), line)


def told(events, line=WIDE) -> list[str]:
    return [" / ".join(map(subtitles.text, cue.lines)) for cue in captions(events, line)]


def test_a_caption_ends_with_a_thought_and_its_lines_are_of_one_length():
    events = said("We went up the hill in the morning, and nobody was there to open the gate for us.", 1000, 200)
    assert told(events) == ["We went up the hill in the morning,", "and nobody was there / to open the gate for us."]
    for line in told(events, TALL):
        assert all(len(part) <= TALL and " " in part for part in line.split(" / "))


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


def test_doubtful_words_are_left_out_and_two_voices_never_overlap():
    events = said("Yes I am sure", 3_600_000)
    events[2]["data"]["doubt"] = True
    events += said("No", 3_600_900, speaker="V2")
    assert subtitles.srt(captions(events, WIDE)) == "1\n01:00:00,000 --> 01:00:00,900\nYes am sure\n\n2\n01:00:00,900 --> 01:00:01,900\nNo\n"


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


def test_a_misheard_name_is_mended_everywhere_and_keeps_its_time():
    talk = subtitles.mended(spoken(said("Ask Joan Doe, or Mister Lee. Joan Doe knows.", 0)), ["joan doe=Joanne van Dow", "Mister Lee=Li"])
    words = [w for part in talk for w in part]
    assert " ".join(w.text for w in words) == "Ask Joanne van Dow, or Li. Joanne van Dow knows."
    assert (words[1].start, words[3].end, words[5]) == (300, 850, (1200, 1750, "Li.", True))
    with pytest.raises(SystemExit, match="nobody says"):
        subtitles.mended(talk, ["Jane=Joan"])


def test_text_under_the_captions_is_named():
    cues = captions(said("Hello there.", 1000), TALL)
    low, high, late = (event("text", at, at + 900, "text", text="x", box=[200, y, 600, 80]) for at, y in ((1200, 1400), (1200, 300), (9000, 1400)))
    assert subtitles.covered([low, high, late], cues, (1080, 1920)) == [low]


def test_captions_are_drawn_into_a_new_video(tmp_path):
    media = film(tmp_path / "a.mp4", 25, sound="stereo", seconds=2)
    pack_of(media, [*shots(media), *said("MMMM MMMM", 400, 700)], "a.mp4.pavfmt")
    main(["captions", str(media.path), "--save", str(tmp_path / "b.mp4")])
    old, new = ({f.index: f.image.astype(int) for f in Media(tmp_path / name).frames()} for name in ("a.mp4", "b.mp4"))
    drawn = [i for i in new if np.abs(new[i] - old[i]).max() > 60]
    assert len(new) == len(old) and drawn == list(range(10, max(drawn) + 1)) and max(drawn) >= 43


def test_web_captions_keep_signs_that_mean_something_there():
    assert subtitles.vtt(captions(said("Salt & pepper <3", 0), WIDE)) == "WEBVTT\n\n00:00:00.000 --> 00:00:01.650\nSalt &amp; pepper &lt;3\n"
