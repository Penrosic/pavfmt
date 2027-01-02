import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "evals"))
import ask  # noqa: E402


def test_a_reader_gets_what_pavfmt_wrote_and_never_the_answers(tmp_path):
    data, packs, box = tmp_path / "data", tmp_path / "packs", tmp_path / "box"
    pack = packs / "clip.mp4.pavfmt"
    for folder in (data / "clips", pack / "sheets", pack / "parts", box):
        folder.mkdir(parents=True)
    (data / "clips/clip.mp4").write_bytes(b"film")
    for name in ("brief.md", "timeline.json", "sheets/01.webp", "parts/01.md", "held-1a2b.json", "truth.json", "notes.txt"):
        (pack / name).write_text("the cut is at 3.20")
    ask.prepare("pack", "clip", data, packs, box)
    given = {p.relative_to(box).as_posix() for p in box.rglob("*") if p.is_file()}
    assert given == {"clip.mp4", "HOW-TO-READ.md", *(f"clip.mp4.pavfmt/{name}" for name in ("brief.md", "timeline.json", "sheets/01.webp", "parts/01.md"))}
