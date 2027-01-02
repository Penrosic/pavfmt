import os

import cv2
import pytest

from pavfmt import earned, signs

os.environ["HF_HUB_OFFLINE"] = "1"  # no test downloads a model


def pytest_report_header() -> str:
    return f"OpenCV: {'with' if cv2.ipp.useIPP() else 'without'} Intel's IPP, {cv2.getNumThreads()} threads,{cv2.getCPUFeaturesLine()}"


@pytest.fixture(autouse=True)
def all_is_sure(monkeypatch):
    """What the brief says of an event is tested without the table of how often such lines were right: that is learned anew from time to time."""
    monkeypatch.setattr(earned, "CASES", {})


@pytest.fixture(autouse=True)
def no_reader(monkeypatch):
    """Pages are drawn without the models that look for unread print: tests need no download."""
    monkeypatch.setattr(signs, "unread", lambda *_: [])
