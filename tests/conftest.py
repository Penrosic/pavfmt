import pytest

from pavfmt import earned


@pytest.fixture(autouse=True)
def all_is_sure(monkeypatch):
    """What the brief says of an event is tested without the table of how often such lines were right: that is learned anew from time to time."""
    monkeypatch.setattr(earned, "CASES", {})
