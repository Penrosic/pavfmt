from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pavfmt.private import codes, heard, in_line, shown

CARD, ACCOUNT = "4242 4242 4242 4242", "GB82 WEST 1234 5698 7654 32"  # the ones every manual shows
KEY = "sk-" + "demo" * 3 + "7" * 6


def text(line: str, role: str = "ui", box=(300, 100, 200, 20), start: float = 0, end: float = 2000) -> dict:
    return {"start": start, "end": end, "data": {"text": line, "role": role, "box": list(box)}}


def words(said: str) -> list[dict]:
    return [{"start": 300 * k, "end": 300 * k + 250, "data": {"text": word}} for k, word in enumerate(said.split())]


@pytest.mark.parametrize(
    ("line", "kind", "sure"),
    [
        ("Write to mira@castell.example today", "an e-mail address", True),
        ("mira.castell+news @castell.example", "an e-mail address", True),
        (r"C:\Users\mira\notes.txt", "a user name", True),
        ("cd /home/mira/work", "a user name", True),
        (f"Card {CARD}", "a card number", True),
        ("4242-4242-4242-4242", "a card number", True),
        ("4242 4242 4242 4243", "a card number", False),  # one digit may have been misread
        (ACCOUNT, "a bank account number", True),
        (ACCOUNT.replace(" ", ""), "a bank account number", True),
        ("+44 20 7946 0958", "a phone number", True),
        ("(020) 7946 0958", "a phone number", False),
        ("555-010-4477", "a phone number", False),
        ("ssh root@203.0.113.77", "the address of a computer", True),
        (KEY, "a key", True),
        ("ghp_" + "demo" * 9, "a key", True),
        ("Password: harbour7lane", "a password or key", False),
        ("API_KEY=demo7demo7demo", "a password or key", False),
    ],
)
def test_what_is_private_is_named_with_its_proof_and_never_told_whole(line, kind, sure):
    (found,) = shown([text(line)])
    assert (found.kind, found.sure) == (kind, sure)
    assert len(found.masked) <= 5 and "…" in found.masked


@pytest.mark.parametrize(
    "line",
    [
        "Invoice 2026-000418", "1 234 567 890 views", "12:30:45 on 2026-01-01", "01.01.2026 to 31.12.2026", "$1,299.00 or 3 x 433.00", "Version 4.12.0.3", "192.168.1.20 and 127.0.0.1",
        "Order 1234 5678 9012 3456", "ISBN 978-3-16-148410-0", "4242424242424241", "follow @mira on the app", "3840 x 2160 at 60", "0 10 20 30 40 50 60", "800 - 1200 - 1600", "GB82 is a start",
        "sk-8 grade steel", "Forgot password?", "Password ••••••••", "Password: required", "/home/user/work", r"C:\Users\Public\Music", "300.1.2.3", "10-12-14 16:20", "20 000 000 000 stars",
    ],
)  # fmt: skip
def test_ordinary_numbers_and_names_are_not_private(line):
    assert in_line(line) == []


def test_a_password_that_stands_beside_its_name():
    (found,) = shown([text("Password", box=(40, 100, 80, 20)), text("harbour7lane", box=(200, 102, 120, 20)), text("seats14", box=(200, 300, 80, 20))])
    assert (found.kind, found.masked, found.sure) == ("a password or key", "ha…ne", False)


def test_what_a_title_or_a_sign_says_is_there_to_be_read():
    assert shown([text("Call +44 20 7946 0958", "title"), text("203.0.113.77", "scene")]) == []
    (found,) = shown([text("hello@castell.example", "title")])
    assert not found.sure


def test_what_is_said_aloud():
    (card,) = heard(words(f"my card is {CARD} thanks"))
    assert (card.kind, card.sure, card.start, card.end, card.line) == ("a card number", True, 900, 2050, None)
    (phone,) = heard(words("call me on 020 7946 0958 tomorrow"))
    assert (phone.kind, phone.sure) == ("a phone number", False)
    (mail,) = heard(words("my mail is mira at castell dot example okay"))
    assert (mail.kind, mail.start, mail.end) == ("an e-mail address", 900, 2350)
    assert heard(words("in 2026 we sold 1,200,000 of them and 300 400 500 more")) == []
    assert heard(words("look at example dot com for the recipe")) == []


def test_a_code_that_gives_something_away(tmp_path):
    page = np.full((720, 1280), 235, np.uint8)
    for k, content in enumerate(("WIFI:T:WPA;S:Harbour;P:demodemo;;", "https://castell.example/menu")):  # the second one only leads to a page
        page[200:440, 200 + 500 * k :][:, :240] = cv2.resize(cv2.QRCodeEncoder.create().encode(content), (240, 240), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(tmp_path / "S01.webp"), page)
    media = SimpleNamespace(times=np.arange(50) * 40.0, frames=lambda pick, fmt: [SimpleNamespace(ms=40.0 * i, image=page) for i in pick])
    pack = SimpleNamespace(folder=tmp_path, media=media, timeline={"pictures": [{"kind": "stills", "file": "S01.webp", "times": [1000]}]})
    (found,) = codes(pack)
    assert (found.kind, found.sure, found.start) == ("a QR code with the password of a network", True, 1000) and "demo" not in found.masked
    assert np.abs(np.array(found.box) - [200, 200, 240, 240]).max() < 35
