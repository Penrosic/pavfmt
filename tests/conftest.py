import pytest

from pavfmt import earned, signs


@pytest.fixture(autouse=True)
def all_is_sure(monkeypatch):
    """What the brief says of an event is tested without the table of how often such lines were right: that is learned anew from time to time."""
    monkeypatch.setattr(earned, "CASES", {})


@pytest.fixture(autouse=True)
def no_reader(monkeypatch):
    """Pages are drawn without the models that look for unread print: tests need no download."""
    monkeypatch.setattr(signs, "unread", lambda *_: [])
