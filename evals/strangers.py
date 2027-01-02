"""What `pavfmt style` compares with: unrelated videos in numbers, without their names. uv run python evals/strangers.py PACK PACK ..."""

import json
import sys
from pathlib import Path

from pavfmt import style
from pavfmt.pack import Pack

rows = []
for given in sys.argv[1:]:
    v = style.Video(Pack(given).timeline)
    numbers = {name: float(f"{value:.3g}") for name, value in v.numbers.items()}
    kinds = {name: value for name, value in v.kinds.items() if value}
    rows.append([numbers, kinds, sorted(thing for thing, count in v.things.items() if count), {style.key(name): m.shown for name, m in v.meetings.items() if m.could}])
file = Path(style.__file__).with_name("strangers.json")
file.write_text("[\n" + ",\n".join(sorted(json.dumps(row, separators=(",", ":")) for row in rows)) + "\n]\n", "utf-8", newline="\n")
print(len(rows), "videos,", file.stat().st_size, "bytes")
