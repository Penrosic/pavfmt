import cv2
import numpy as np
import pytest

from pavfmt.faint import contrast


@pytest.mark.parametrize(("ground", "outline", "true"), [(0, None, 21), (150, None, 2.96), (225, None, 1.3), (225, 0, 21)])
def test_contrast_of_letters_against_what_is_right_around_them(ground, outline, true):
    letters = cv2.putText(np.zeros((120, 480), np.uint8), "HARBOUR", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 5)
    picture = np.full((120, 480), ground, np.uint8)
    if outline is not None:
        picture[cv2.dilate(letters, np.ones((9, 9), np.uint8)) > 0] = outline
    picture = np.maximum(picture, letters)[..., None].repeat(3, 2)
    found = contrast(picture, {"box": [36, 32, 330, 52], "height": 48, "colour": "white"})
    assert found == pytest.approx(true, rel=0.15)
