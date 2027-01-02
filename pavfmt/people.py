"""Faces in each shot: how many, where, how close, and which shots show the same person."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import models
from .core import Event, Job
from .text import inside_bars

FIND = "opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx", "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"
TELL = "opencv/face_recognition_sface", "face_recognition_sface_2021dec.onnx", "3d7082438a6e4551e840c9b2bb60b71e8da4b524"
NOTHING = np.zeros(0, np.uint8)
SIDE = 640  # longest side faces are looked for at
SIZES = (  # face heights seen from the top of the face down
    (0, "extreme close-up"),
    (1.8, "close-up"),  # neck
    (3, "medium close-up"),  # chest
    (5, "medium shot"),  # waist
    (7.5, "medium long shot"),  # knees
    (12, "long shot"),  # feet
)
SAME = 0.4  # likeness of two faces above which they are one person
MAYBE, SURE = 0.7, 0.8  # what the finder must score: turned faces lie between the two, and once in a while a round thing


LOOKS = 240  # in a whole video, so that a long one costs no more than a few seconds


@dataclass
class Face:
    """One face over the frames of a shot. Rows are what the finder returns: box, five landmarks, confidence. `looks` are the numbers of the frames it was in."""

    rows: list[np.ndarray]
    marks: list[np.ndarray] = field(default_factory=list)
    person: int = 0
    looks: list[int] = field(default_factory=list)

    @property
    def box(self) -> np.ndarray:
        return np.median([r[:4] for r in self.rows], axis=0)

    def stays(self, tries: int) -> bool:
        """Seen in enough of the frames looked at, and more than once if no frame was sure."""
        sure = max(r[14] for r in self.rows) >= SURE
        return len(self.rows) >= max(1 if sure else 2, 0.4 * tries)


def read(model: Path) -> np.ndarray:
    """Its bytes: on Windows OpenCV opens no path with a letter outside ASCII, such as the one in the name of a user."""
    return np.fromfile(model, np.uint8)


def find_faces() -> cv2.FaceDetectorYN:
    return cv2.FaceDetectorYN.create("onnx", read(models.fetch(*FIND)), NOTHING, (320, 320), MAYBE, 0.3, 50)


def tell_faces() -> cv2.FaceRecognizerSF:
    return cv2.FaceRecognizerSF.create("onnx", read(models.fetch(*TELL)), NOTHING)


def run(job: Job) -> None:
    media, shots = job.media, job.of("shot")
    if not shots:
        return
    gap = max(1000, sum(shot.end - shot.start for shot in shots) / LOOKS)
    picks = {i: n for n, shot in enumerate(shots) for i in _moments(job, shot, gap)}
    ratio = min(1, SIDE / max(media.width, media.height))
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # it warns about a GPU nobody asked for
    finder, teller = find_faces(), tell_faces()
    seen: list[list[Face]] = [[] for _ in shots]
    looked: list[list[float]] = [[] for _ in shots]
    for frame in media.frames(width=round(media.width * ratio), pick=set(picks)):
        n, bgr = picks[frame.index], frame.image[..., ::-1].copy()
        look = len(looked[n])
        looked[n].append(frame.ms)
        finder.setInputSize(bgr.shape[1::-1])
        rows = finder.detect(bgr)[1]
        for row in rows if rows is not None else ():
            face = next((f for f in seen[n] if look not in f.looks and _near(f.rows[-1], row)), None)
            if not face:
                face = Face([])
                seen[n].append(face)
            face.rows.append(row)
            face.looks.append(look)
            if row[3] > 28 and len(face.marks) < 4:
                face.marks.append(teller.feature(teller.alignCrop(bgr, row)).ravel().copy())
    seen = [_joined(faces) for faces in seen]
    steady = [[f for f in faces if f.stays(len(times))] for faces, times in zip(seen, looked)]
    _name(steady)
    for shot, faces, stay, times in zip(shots, seen, steady, looked):
        picture = inside_bars(job, shot.start, shot.end)
        _describe(shot, sorted(stay, key=lambda f: -f.box[3]), picture, 1 / ratio)
        if passing := _passing([f for f in faces if not any(f is s for s in stay)], times, picture * ratio):
            shot.data["passing"] = passing
    if not any(s.data.get("faces") or "passing" in s.data for s in shots):
        job.absent.append(f"No faces large and clear enough to be told: {len(picks)} frames were searched, at least one per shot.")


def _moments(job: Job, shot: Event, gap: float) -> list[int]:
    """Frames spread over the shot, one every `gap` ms, away from its edges."""
    count = max(1, round((shot.end - shot.start) / gap))
    at = shot.start + (shot.end - shot.start) * (np.arange(count) + 0.5) / count
    return sorted({int(i) for i in np.searchsorted(job.media.times, at).clip(0, len(job.media.times) - 1)})


def _near(a: np.ndarray, b: np.ndarray) -> bool:
    middle = np.abs(a[:2] + a[2:4] / 2 - b[:2] - b[2:4] / 2)
    return bool((middle < 0.8 * np.maximum(a[2:4], b[2:4])).all() and 0.5 < a[3] / b[3] < 2)


def _joined(faces: list[Face]) -> list[Face]:
    """Somebody who walked on between two looks is still one face: pieces that are alike and never there together are put together."""
    told, gone = [f for f in faces if f.marks], set()
    if not told:
        return faces
    marks = np.array([np.sum([m / np.linalg.norm(m) for m in f.marks], axis=0) for f in told])
    there = np.zeros((len(told), max(max(f.looks, default=0) for f in told) + 1), bool)  # in which looks
    for row, face in zip(there, told):
        row[face.looks] = True

    def likeness(k: int) -> np.ndarray:
        alike = marks @ marks[k] / np.linalg.norm(marks, axis=1) / np.linalg.norm(marks[k])
        alike[(there & there[k]).any(1)] = alike[k] = 0
        return alike

    alike = np.stack([likeness(k) for k in range(len(told))])
    while alike.max() > SAME:
        j, i = sorted(divmod(int(alike.argmax()), len(told)))
        one, two = told[j], told[i]
        order = np.argsort(one.looks + two.looks)
        rows, looks = one.rows + two.rows, one.looks + two.looks
        one.rows, one.looks, one.marks = [rows[k] for k in order], [looks[k] for k in order], one.marks + two.marks
        marks[j], there[j], there[i] = marks[j] + marks[i], there[j] | there[i], True  # what was joined is everywhere, so nothing more is joined to it
        alike[i] = alike[:, i] = 0
        alike[j] = alike[:, j] = likeness(j)
        gone.add(id(two))
    return [f for f in faces if id(f) not in gone]


def _passing(faces: list[Face], times: list[float], picture: np.ndarray) -> dict:
    """Faces that come and go: the most at once, and when and where the largest was. A single look at one could be a mistake."""
    sure = [(row, look) for f in faces for row, look in zip(f.rows, f.looks) if row[14] >= SURE]
    at_once = np.bincount([look for _, look in sure], minlength=1)
    if (at_once > 0).sum() < 2:
        return {}
    row, look = max(sure, key=lambda r: r[0][3])
    return {"most": int(at_once.max()), "largest": round(times[look], 1), "where": _where(row[0] + row[2] / 2, picture[0], picture[2] - picture[0])}


def _name(seen: list[list[Face]]) -> None:
    """Number the people. Two faces are one person when their average marks are alike, and never within one shot."""
    people: list[np.ndarray] = []
    for faces in seen:
        taken: set[int] = set()
        for face in sorted((f for f in faces if f.marks), key=lambda f: -len(f.rows)):
            mark = np.mean([m / np.linalg.norm(m) for m in face.marks], axis=0)
            alike = [float(mark @ p / np.linalg.norm(mark) / np.linalg.norm(p)) if k not in taken else -1 for k, p in enumerate(people)]
            if alike and max(alike) > SAME:
                face.person = int(np.argmax(alike)) + 1
                people[face.person - 1] = people[face.person - 1] + mark
            else:
                people.append(mark)
                face.person = len(people)
            taken.add(face.person - 1)


def _describe(shot: Event, faces: list[Face], picture: np.ndarray, ratio: float) -> None:
    shot.data["faces"] = len(faces)
    if not faces:
        return
    x, w = picture[0], picture[2] - picture[0]
    if size := _size(faces[0].box * ratio, picture):
        shot.data["size"] = size
    shot.data["people"] = [
        {
            "person": f.person,
            "box": [round(float(v)) for v in f.box * ratio],
            "where": _where((f.box[0] + f.box[2] / 2) * ratio, x, w),
            "conf": round(float(np.median([r[14] for r in f.rows])), 2),
        }
        for f in faces
    ]


def _size(face: np.ndarray, picture: np.ndarray) -> str | None:
    """The editor's word for how close a shot is, from where the lower edge of the picture cuts the body.

    Counted in face heights from the top of the face, so that a tall phone picture and a wide one are judged alike.
    Nobody frames a person with so much room above: then it is a small whole figure, or a face in the corner of a screen.
    """
    if face[3] > picture[3] - picture[1]:
        return SIZES[0][1]
    seen = (picture[3] - face[1]) / face[3]
    above = (face[1] - picture[1]) / face[3]
    if above > 2 and above > 0.67 * seen and seen < SIZES[-2][0]:
        return None
    return next((name for most, name in SIZES[1:] if seen < most), "extreme long shot")


def _where(at: float, start: float, length: float) -> str:
    place = (at - start) / length
    return "left" if place < 0.4 else "right" if place > 0.6 else "centre"
