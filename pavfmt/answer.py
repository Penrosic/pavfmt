"""Answers to an AI that reads a video by itself: the calls of its tool `video_read` in, frames and sound out, all from this computer."""

from __future__ import annotations

import base64
import io
import json
import wave
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from .media import Media

RATE = 24_000  # Hz of the sound
PIXELS = 400_000_000  # of all frames of one answer, before they are packed
SOUND = 600  # s of sound in one answer


def answer(video: Path, asked: str) -> str:
    """One call as JSON, or the whole `output` of a response: an output for each call in it."""
    from .media import Media

    try:
        found = json.loads(asked)
        calls = [c for c in (found if isinstance(found, list) else [found]) if c["type"] in ("video_read_call", "video_metadata_call")]
    except (ValueError, KeyError, TypeError):
        raise SystemExit("Give the calls of the tool as JSON: one video_read_call, or the whole output list of the response.") from None
    try:
        media = Media(video)
    except (ValueError, OSError) as problem:
        raise SystemExit(f"{video} cannot be read as a video: {problem}") from None
    replies = [{"type": f"{c['type']}_output", "call_id": c["call_id"], "execution": "client"} | (known(media) if c["type"] == "video_metadata_call" else {"status": "completed", "output": read(media, c)}) for c in calls]
    return json.dumps(replies if isinstance(found, list) else replies[0])


def known(media: Media) -> dict:
    return {"output": {"duration_seconds": round(media.duration_ms / 1000, 3), "width": media.width, "height": media.height, "source_fps": round(media.fps, 3), "has_audio": media.has_audio}}


def read(media: Media, call: dict) -> dict | str:
    """What one call asks for, or in a sentence why not: then the AI asks again in another way."""
    length = media.duration_ms / 1000
    try:
        start, end, wants = float(call["start_seconds"]), min(float(call["end_seconds"]), length), {*call["modalities"]}
        shape = call.get("frames") or {}
        fps, size, crop = float(shape.get("fps", 1)), shape.get("size") or {}, shape.get("crop")
        size = int(size.get("width", media.width)), int(size.get("height", media.height))
        crop = [int(crop[k]) for k in ("x", "y", "width", "height")] if crop else [0, 0, media.width, media.height]
    except (KeyError, TypeError, ValueError):
        return "This read was not understood: it needs start_seconds, end_seconds and modalities, and for frames fps, size and, if wanted, crop with x, y, width and height."
    if not 0 <= start < end:
        return f"The video is {length:.3f} seconds long. Ask for a stretch inside it."
    if fps <= 0 or min(size) < 1 or min(crop[2:]) < 1 or crop[0] >= media.width or crop[1] >= media.height:
        return f"The frames asked for have no size or lie outside the picture of {media.width}x{media.height}."
    times = start + np.arange(np.ceil((end - start) * fps - 1e-6)) / fps
    if "frames" in wants and len(times) * size[0] * size[1] > PIXELS or "audio" in wants and end - start > SOUND:
        return "Result too large; request a shorter interval, fewer frames a second or smaller frames."
    found = {}
    if "frames" in wants and media.has_picture:
        found["frames"] = pictures(media, times, size, crop)
    if "audio" in wants and media.has_audio and end - start >= 0.0125:
        found["audio"] = {"start_seconds": start, "audio_url": f"data:audio/wav;base64,{base64.b64encode(sound(media, start, end)).decode()}"}
    return found or "There is nothing of that kind in this stretch: " + ("the video has no sound." if not media.has_audio else "the file has no picture.")


def pictures(media: Media, times: np.ndarray, size: tuple[int, int], crop: list[int]) -> list[dict]:
    """The frame that is on screen at each time, cut out and then made as large as asked."""
    shown = np.maximum(np.searchsorted(media.times, times * 1000 + 0.5, side="right") - 1, 0)
    x, y, w, h = crop
    made = {}
    for f in media.frames(pick=set(shown.tolist())):
        part = f.image[y : y + h, x : x + w]
        small = cv2.resize(part, size, interpolation=cv2.INTER_AREA if size[0] < part.shape[1] else cv2.INTER_CUBIC)
        made[f.index] = base64.b64encode(cv2.imencode(".jpg", small[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
    return [{"timestamp_seconds": round(float(t), 6), "image_url": f"data:image/jpeg;base64,{made[i]}"} for t, i in zip(times, shown.tolist()) if i in made]


def sound(media: Media, start: float, end: float) -> bytes:
    samples = media.audio(RATE, 1, start * 1000, end * 1000)[:, 0]
    with wave.open(out := io.BytesIO(), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((samples.clip(-1, 1) * 32767).astype("<i2").tobytes())
    return out.getvalue()
