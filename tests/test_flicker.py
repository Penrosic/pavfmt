from types import SimpleNamespace

import numpy as np

from pavfmt.flicker import flicker


def film(light, fps: int = 30) -> SimpleNamespace:
    """Four seconds. light(s) is a picture of 54 x 96 or one grey."""
    ms = np.arange(4 * fps) * 1000 / fps
    return SimpleNamespace(ms=ms, luma=np.stack([np.full((54, 96), 1, np.uint8) * light(t / 1000) for t in ms]).astype(np.uint8))


def strobe(times: float, low: int = 20, high: int = 230):
    return lambda s: high if 1 <= s < 2.5 and (s * times) % 1 < 0.5 else low


def test_more_than_three_flashes_a_second_in_a_large_part_of_the_picture():
    ((start, end, most),) = flicker(film(strobe(5)))
    assert 900 < start < 1100 and 2300 < end < 2600 and most == 5
    assert flicker(film(strobe(3))) == []
    assert flicker(film(strobe(5, 235, 255))) == []  # both are bright
    corner = np.zeros((54, 96))
    corner[:12, :20] = 1
    assert flicker(film(lambda s: 20 + strobe(5, 0, 210)(s) * corner)) == []  # a lamp in a corner
    assert flicker(film(lambda s: 125 + 100 * np.sin(np.arange(96) / 6 - 20 * s))) == []  # stripes that pass
