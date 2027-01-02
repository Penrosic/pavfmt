"""The pack on which the tests run every command: a made clip of ten seconds, really measured, cut down to what a pack can hold.

    uv run --with scikit-image evals/measured.py        when SCHEMA was raised, or an analyser tells something new

Writes tests/measured.json. Windows only, because of the voice. The test that reads it draws a clip of its own.
"""

import json
import tempfile
from pathlib import Path

from clip import Clip

from pavfmt import cli


def draw(c: Clip) -> None:
    c.shot(0, "astronaut", zoom=1.05, centre=(0, -120))  # so that the face is in the picture
    c.text("Kettleby Lamps", (320, 50), 300, 3300, px=40, enter="fade", enter_ms=300)
    words = c.say("hazel", 400, "My name is Nora Kettleby. This lamp, um, hums like a bee.")
    c.captions(words, 320, px=26)
    opens = max(4000, c.snap(words[-1][2] + 300))
    c.link(c.fx("whoosh", opens - 60, "peak", level=-7), c.shot(opens, "stone:8"), point="peak")
    c.thing("card", 440, 260, "#f4f4f6", (320, 180), opens, what="white window")
    c.text("Lamp settings", (230, 90), opens, px=22, colour="#30343f", font="segoeui", outline=None, role="ui")
    c.thing("button", 110, 36, "#3b6cf6", (430, 190), opens, what="blue button")
    c.text("Save", (430, 190), opens, px=18, font="segoeui", outline=None, role="ui")
    c.move(c.thing("cursor", 30, 40, "white", (150, 280), opens, what="cursor"), opens + 400, 900, to=(432, 200), ease="in-out")
    c.fx("click", opens + 1400, level=-8)
    c.text("Lamp saved", (420, 250), c.snap(opens + 1440), px=18, colour="#1e8449", font="segoeui", outline=None, role="ui")
    c.shot(c.snap(opens + 3000), "ridge:1")
    c.camera("zoom_in", opens + 3000, 1900, 1.2)
    c.play([("steady", 6, 120)], "A minor", level=-20)


def main() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as place:
        c = Clip("measured", (640, 360), 25, 10, 1, "every kind of thing once")
        c.cache = Path(place, "voices")
        draw(c)
        c.finish()
        video = Path(place, "measured.mp4")
        c.write(video, c.mix())
        cli.make(video, None, True)
        timeline = json.loads((cli.folder_for(video) / "timeline.json").read_text("utf-8"))
    for own in ("file", "path", "stamp", "id"):  # those of the clip that the test draws
        timeline["source"].pop(own, None)
    timeline.pop("pictures", None)
    rows = (json.dumps({k: v for k, v in e.items()}, ensure_ascii=False, separators=(",", ":")) for e in timeline.pop("events"))
    text = json.dumps(timeline, ensure_ascii=False, separators=(",", ":"))[:-1] + ',"events":[\n' + ",\n".join(rows) + "\n]}\n"
    (Path(__file__).parents[1] / "tests" / "measured.json").write_text(text, "utf-8", newline="\n")
    print(len(text), "letters;", timeline["warnings"])


if __name__ == "__main__":
    main()
