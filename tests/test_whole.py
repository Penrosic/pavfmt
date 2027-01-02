"""One small video through everything, as somebody runs it who has just installed pavfmt. All other tests look at a part."""

import json
import subprocess
import sys

import av
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from pavfmt.models import WEIGHTS, kept

RATE = 48000


@pytest.mark.skipif(not all(kept(repo, file, revision).is_file() for of in ("picture", "faces", "sound") for repo, revision, file, _ in WEIGHTS[of]), reason="model files are not on this machine")
def test_a_video_is_measured_from_end_to_end(tmp_path):
    clip, noise = tmp_path / "two lamps.mp4", np.random.default_rng(4)
    grounds = [np.asarray(Image.fromarray(noise.integers(a, a + 70, (9, 16, 3), np.uint8)).resize((640, 360), Image.Resampling.BICUBIC)) for a in (20, 150)]
    with av.open(str(clip), "w") as box:
        film, sound = box.add_stream("libx264", 30, width=640, height=360, pix_fmt="yuv420p"), box.add_stream("aac", RATE, layout="mono")
        for i in range(150):
            image = Image.fromarray(grounds[i >= 75])
            if i >= 90:
                ImageDraw.Draw(image).text((320, 180), "Kettleby Lamps", "black", ImageFont.load_default(56), anchor="mm")
            box.mux(film.encode(av.VideoFrame.from_image(image)))
        box.mux(film.encode(None))
        t = np.arange(5 * RATE) / RATE
        tone = 0.3 * np.sin(2 * np.pi * 440 * t) * np.exp(-6 * (t % 0.5))
        wave = av.AudioFrame.from_ndarray(tone.astype(np.float32)[None], "fltp", "mono")
        wave.rate, wave.pts = RATE, 0
        box.mux([*sound.encode(wave), *sound.encode(None)])
    done = subprocess.run([sys.executable, "-m", "pavfmt", clip.name], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8")
    pack = tmp_path / "two lamps.mp4.pavfmt"
    assert done.returncode == 0 and not (pack / "problems.txt").exists(), done.stdout + done.stderr
    found = json.loads((pack / "timeline.json").read_text("utf-8"))
    at = lambda kind: [e["start"] for e in found["events"] if e["kind"] == kind]
    assert at("cut") == [pytest.approx(2500, abs=1)] and [e["data"]["text"] for e in found["events"] if e["kind"] == "text"] == ["Kettleby Lamps"]
    assert at("text") == [pytest.approx(3000, abs=40)] and (at("music") or at("effect")) and not found["warnings"]
    assert "Kettleby Lamps" in done.stdout and [*(pack / "sheets").glob("*.webp")]
