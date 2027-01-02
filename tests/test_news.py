from types import SimpleNamespace

import cv2
import numpy as np
from av.codec.codec import UnknownCodecError
from test_shots import save, textured, view

from pavfmt import shots
from pavfmt.news import news
from pavfmt.scan import Scan
from pavfmt.shots import witnessed


def ground(seed: int) -> np.ndarray:
    return cv2.resize(np.random.default_rng(seed).integers(20, 200, (60, 90), np.uint8), (720, 480), interpolation=cv2.INTER_CUBIC)


def film(draw, n=24) -> np.ndarray:
    return news(SimpleNamespace(small=np.stack([draw(i) for i in range(n)])))


def pan(i: int) -> np.ndarray:
    return ground(1)[100:280, 3 * i : 3 * i + 320].copy()


def test_a_picture_that_is_swapped_in_a_frame_is_new_there_and_nowhere_else():
    def draw(i):
        image = pan(i)
        image[48:128, 96:224] = ground(2 + (i >= 12))[:80, :128]
        return image

    new = film(draw)
    inside = new[12, 3:8, 6:14]
    assert inside.mean() > 0.6 and np.delete(new.mean((1, 2)), 12).max() < 0.05
    assert new[12].sum() - inside.sum() < 0.1 * inside.sum()


def test_what_passes_by_and_a_change_of_light_are_not_new_both_ways():
    def passes(i):
        image = pan(i)
        image[:, max(0, 40 * i - 400) : max(0, 40 * i - 200)] = 30
        return image

    assert film(passes).mean((1, 2)).max() < 0.25
    assert film(lambda i: np.clip(pan(i) * (1.05 if i >= 12 else 1.0), 0, 255).astype(np.uint8)).mean((1, 2)).max() < 0.1


def test_told_cuts_are_judged_without_coding_the_whole_video(monkeypatch):
    import pavfmt.news

    pictures = np.stack([pan(i) if i < 60 else ground(5)[100:280, 2 * i : 2 * i + 320] for i in range(120)])
    scan, coded = SimpleNamespace(small=pictures), []
    whole = pavfmt.news.news
    monkeypatch.setattr(pavfmt.news, "news", lambda scan, a, b: coded.append(b - a) or whole(scan, a, b))
    cut, none, first = pavfmt.news.at(scan, [60, 100, 1])
    assert cut > 0.6 and none < 0.05 and first < 0.05
    assert sum(coded) < 90


def test_a_cut_is_sure_only_where_the_picture_is_new_from_both_sides(monkeypatch):
    def draw(i):
        image = pan(i) if i < 60 else ground(5)[100:280, 2 * i - 120 : 2 * i + 200].copy()
        if i >= 100:  # a sixth of the picture is another one
            image[:90, :112] = ground(7)[:90, :112]
        if i >= 115:  # a third of it
            image[:, 200:] = ground(9)[:180, 200:320]
        return image

    scan = SimpleNamespace(small=np.stack([draw(i) for i in range(130)]))
    told = {30: (0.9, {}), 60: (0.9, {"jump_cut": True}), 100: (0.9, {})}
    seen = witnessed(scan, told)
    assert {t: conf for t, (conf, _) in seen.items()} == {30: 0.55, 60: 0.9, 100: 0.55} and seen[60][1]["jump_cut"]
    assert seen[60][1]["new"] > 0.6 > 0.15 > seen[100][1]["new"]  # what was measured is told as well
    assert witnessed(SimpleNamespace(small=None), told) == told
    for beside_a_turn, sure in (((), 0.9), ((115,), 0.55)):
        assert [conf for conf, _ in witnessed(scan, {60: (0.9, {}), 115: (0.9, {})}, beside_a_turn).values()] == [0.9, sure]

    def none(*_):
        raise UnknownCodecError("mpeg4")

    monkeypatch.setattr("pavfmt.news.av", SimpleNamespace(CodecContext=SimpleNamespace(create=none)))
    assert witnessed(scan, told) == told


def test_the_stage_asks_it_about_every_cut(tmp_path, monkeypatch):
    media = save(tmp_path / "a.mp4", [view(textured(5))] * 20 + [view(textured(6))] * 20, 30)
    asked = []

    def told() -> list[float]:
        job = SimpleNamespace(scan=Scan(media), media=media, events=[], absent=[])
        shots.run(job)
        return [e.conf for e in job.events if e.kind == "cut"]

    [sure] = told()
    monkeypatch.setattr("pavfmt.news.at", lambda scan, steps: asked.append(steps) or [0.0] * len(steps))
    [unsure] = told()
    assert asked == [[20]] and sure > 0.6 > unsure
