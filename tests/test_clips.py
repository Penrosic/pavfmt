import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux generator")
def test_linux_voice_and_font(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "evals"))
    import picture
    import sound

    samples, words = sound.speak("zira", "First word <break time='500ms'/> then more.", tmp_path)
    assert [w.lower() for w, *_ in words] == ["first", "word", "then", "more"]
    assert words[2][1] - words[1][2] >= 500
    for _, a, b in words:
        assert 0 <= a < b <= len(samples) / 48
        assert np.max(np.abs(samples[round(a * 48) : round(b * 48)])) > 0.01
    for font in ("arialbd", "georgiab", "segoeui"):
        assert picture.text_sprite("Words", 42, font=font)[1] > 0
