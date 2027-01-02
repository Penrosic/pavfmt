"""Make a pack of every clip in a test set, a few at a time, and score them.

    uv run python evals/run.py SET PACKS [--clips c01 c05] [--jobs 2]
"""

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data", type=Path)
parser.add_argument("packs", type=Path)
parser.add_argument("--clips", nargs="*")
parser.add_argument("--jobs", type=int, default=2)
args = parser.parse_args()


def make(clip: Path) -> str:
    begun = time.time()
    call = [sys.executable, "-m", "pavfmt", str(clip), "--out", str(args.packs), "--again"]
    done = subprocess.run(call, capture_output=True, text=True, encoding="utf-8")
    trouble = [line for line in done.stderr.splitlines() if "failed" in line or "Error" in line]
    return f"{clip.stem}: {time.time() - begun:.0f} s {'; '.join(trouble)}"


args.packs.mkdir(parents=True, exist_ok=True)
clips = sorted(c for c in (args.data / "clips").iterdir() if not args.clips or c.stem in args.clips)
with ThreadPoolExecutor(args.jobs) as pool:
    for line in pool.map(make, clips):
        print(line, flush=True)
if not args.clips:
    subprocess.run([sys.executable, str(Path(__file__).with_name("score.py")), str(args.data / "truth"), str(args.packs)])
