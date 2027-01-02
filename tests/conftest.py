import cv2
import pytest

from pavfmt import earned, signs

# OpenCV rounds differently from one kind of processor to another. What these tests draw lies so near to a limit that the answer then changes
NEAR_A_LIMIT = (
    "test_a_dissolve_is_found_while_both_pictures_move",
    "test_a_filmed_talk_shown_closer_before_a_still_wall_is_a_cut",
    "test_panels_that_slide_over_each_other_are_told_one_by_one_and_are_no_camera[True]",
    "test_things_that_wander_over_a_table_before_a_still_wall_are_no_sure_cuts[9-0.59]",
    "test_what_opens_is_found_while_the_page_behind_it_dims",
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if cv2.ipp.useIPP() and "*AVX512-SKX " not in f"{cv2.getCPUFeaturesLine()} ":  # one that is missing has a question mark
        return
    for item in items:
        if item.name in NEAR_A_LIMIT:
            item.add_marker(pytest.mark.skip(reason="OpenCV rounds differently on this processor than on those its limit was measured on"))


def pytest_report_header() -> str:
    return f"OpenCV: {'with' if cv2.ipp.useIPP() else 'without'} Intel's IPP, {cv2.getNumThreads()} threads,{cv2.getCPUFeaturesLine()}"


@pytest.fixture(autouse=True)
def all_is_sure(monkeypatch):
    """What the brief says of an event is tested without the table of how often such lines were right: that is learned anew from time to time."""
    monkeypatch.setattr(earned, "CASES", {})


@pytest.fixture(autouse=True)
def no_reader(monkeypatch):
    """Pages are drawn without the models that look for unread print: that would take time and a download."""
    monkeypatch.setattr(signs, "unread", lambda *_: [])
