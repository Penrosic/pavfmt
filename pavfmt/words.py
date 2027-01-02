"""The words of a text, in any script."""

from __future__ import annotations

import re
import unicodedata

# signs that are written or left out at will: Hebrew points, Arabic vowel marks, joiners
SPARE = re.compile("[\u0591-\u05bd\u05bf\u05c1-\u05c7\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u200c\u200d]")

NO_SPACES = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")  # scripts that put none between words


def tokens(text: str) -> list[str]:
    """In small letters, without punctuation. Vowel signs belong to their word, as in Hindi and Thai, though `\\w` does not hold them."""
    text = text.lower()
    if text.isascii():
        return re.findall(r"\w+", text)
    text = SPARE.sub("", unicodedata.normalize("NFC", text))
    return "".join(c if c.isalnum() or c == "_" or unicodedata.category(c)[0] == "M" else " " for c in text).split()
