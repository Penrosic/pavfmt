import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy sets 34 MB aside for each of its threads and is no faster with them here


@contextmanager
def unheard() -> Iterator[None]:
    """What a library writes past Python while it is loaded goes nowhere: an agent would read it beside every answer."""
    try:
        told = os.dup(2)
    except OSError:  # started without a place for errors
        yield
        return
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 2)
    try:
        yield
    finally:
        os.dup2(told, 2)
        os.close(told)
        os.close(nowhere)


if sys.platform == "darwin":  # each of them brings FFmpeg's camera, which nothing here uses, and macOS writes two long lines about that
    with unheard():
        import av  # noqa: F401
        import cv2  # noqa: F401
