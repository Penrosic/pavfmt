"""Answers to an AI that reads a video by itself: what its tool `video_read` asks for in, frames and sound out, all from this computer.

GPT has that tool. To any other model it is given as a function of one's own, `TOOL`, and the answer comes in the form its maker wants.
"""

from __future__ import annotations

import base64
import io
import json
import wave
from math import ceil
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from .media import Media

RATE = 24_000  # Hz of the sound
PIXELS = 400_000_000  # of all frames of one answer, before they are packed
SOUND = 600  # s of sound in one answer
TOKENS = 3000  # of all frames of one answer for which the AI gave no size


TOOL = {
    "name": "video_read",
    "description": "Look at a stretch of the video and listen to it. Frames come with their exact times in seconds. Many small frames find a moment, a few large ones or a crop show a detail. Without a size they come as small as their number asks for.",
    "parameters": {
        "type": "object",
        "properties": {
            "start_seconds": {"type": "number", "description": "Where the stretch begins."},
            "end_seconds": {"type": "number", "description": "Where it ends. This moment does not belong to it."},
            "modalities": {"type": "array", "items": {"type": "string", "enum": ["frames", "audio"]}},
            "frames": {
                "type": "object",
                "properties": {
                    "fps": {"type": "number", "description": "Frames for each second."},
                    "size": {"type": "object", "properties": {"width": {"type": "integer"}, "height": {"type": "integer"}}},
                    "crop": {"type": "object", "description": "Only this part, in pixels of the original.", "properties": {side: {"type": "integer"} for side in ("x", "y", "width", "height")}},
                },
            },
        },
        "required": ["start_seconds", "end_seconds", "modalities"],
    },
}


def tool(maker: str) -> str:
    """The function as each maker wants to hear of it."""
    if maker == "claude":
        return json.dumps({k: v for k, v in TOOL.items() if k != "parameters"} | {"input_schema": TOOL["parameters"]}, indent=1)
    return json.dumps({"type": "function"} | (TOOL if maker == "gemini" else {"function": TOOL}), indent=1)


def blocks(read: dict | str, maker: str) -> list[dict]:
    """What was read as the content of a tool's result."""
    if isinstance(read, str):
        return [{"type": "text", "text": read}]
    raw = lambda url: url.partition(",")[2]
    shows = {
        "gemini": lambda url: {"type": "image", "mime_type": "image/jpeg", "data": raw(url)},
        "claude": lambda url: {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": raw(url)}},
        "chat": lambda url: {"type": "image_url", "image_url": {"url": url}},
    }[maker]
    found = [block for f in read.get("frames", []) for block in ({"type": "text", "text": f"{f['timestamp_seconds']:g} s"}, shows(f["image_url"]))]
    if "audio" in read:
        begins = f"The sound from {read['audio']['start_seconds']:g} s"
        found += [{"type": "text", "text": f"{begins}:"}, {"type": "audio", "mime_type": "audio/wav", "data": raw(read["audio"]["audio_url"])}] if maker == "gemini" else [{"type": "text", "text": f"{begins} cannot be given to you. What is said and heard stands in the brief."}]
    return found


def answer(video: Path, asked: str, maker: str = "gpt") -> str:
    """One call as JSON, or the whole `output` of a response of GPT: an output for each call in it. For other makers the arguments of one call, and the content of its result."""
    from .media import Media

    try:
        found = json.loads(asked)
        calls = [found | {}] if maker != "gpt" else [c for c in (found if isinstance(found, list) else [found]) if c["type"] in ("video_read_call", "video_metadata_call")]
    except (ValueError, KeyError, TypeError):
        raise SystemExit("Give the calls of the tool as JSON: one video_read_call, or the whole output list of the response. With --for the arguments of one call.") from None
    try:
        media = Media(video)
    except (ValueError, OSError) as problem:
        raise SystemExit(f"{video} cannot be read as a video: {problem}") from None
    if maker != "gpt":
        return json.dumps(blocks(read(media, calls[0]), maker))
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
        crop = [int(crop[k]) for k in ("x", "y", "width", "height")] if crop else [0, 0, media.width, media.height]
        size = (int(size["width"]), int(size["height"])) if size else ()
    except (KeyError, TypeError, ValueError):
        return "This read was not understood: it needs start_seconds, end_seconds and modalities, and for frames fps, size and, if wanted, crop with x, y, width and height."
    if not 0 <= start < end:
        return f"The video is {length:.3f} seconds long. Ask for a stretch inside it."
    if fps <= 0 or min(size, default=1) < 1 or min(crop[2:]) < 1 or crop[0] >= media.width or crop[1] >= media.height:
        return f"The frames asked for have no size or lie outside the picture of {media.width}x{media.height}."
    times = start + np.arange(np.ceil((end - start) * fps - 1e-6)) / fps
    size = size or fitting(*crop[2:], len(times))
    if "frames" in wants and len(times) * size[0] * size[1] > PIXELS or "audio" in wants and end - start > SOUND:
        return "Result too large; request a shorter interval, fewer frames a second or smaller frames."
    found = {}
    if "frames" in wants and media.has_picture:
        found["frames"] = pictures(media, times, size, crop)
    if "audio" in wants and media.has_audio and end - start >= 0.0125:
        found["audio"] = {"start_seconds": start, "audio_url": f"data:audio/wav;base64,{base64.b64encode(sound(media, start, end)).decode()}"}
    return found or "There is nothing of that kind in this stretch: " + ("the video has no sound." if not media.has_audio else "the file has no picture.")


def fitting(wide: int, high: int, count: int) -> tuple[int, int]:
    """A size for frames of which the AI said none: as they are for one or two, else so small that all of them together cost no more than TOKENS. Full size for a whole clip costs a hundred times as much."""
    w, h, scale = wide, high, 1.0
    while count > 2 and count * ceil(w / 32) * ceil(h / 32) * 1.2 > TOKENS and max(w, h) > 32:
        scale *= 0.95
        w, h = max(8, round(wide * scale)), max(8, round(high * scale))
    return w, h


def pictures(media: Media, times: np.ndarray, size: tuple[int, int], crop: list[int]) -> list[dict]:
    """The frame that is on screen at each time, cut out and then made as large as asked."""
    shown = np.maximum(np.searchsorted(media.times, times * 1000 + 0.5, side="right") - 1, 0)
    x, y, w, h = crop
    made = {}
    for f in media.frames(pick=set(shown.tolist())):
        part = f.image[y : y + h, x : x + w]
        small = cv2.resize(part, size, interpolation=cv2.INTER_AREA if size[0] < part.shape[1] else cv2.INTER_CUBIC)
        made[f.index] = base64.b64encode(cv2.imencode(".jpg", small[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
    told = np.ceil(times * 1e6 - 1e-3) / 1e6  # never before the time that was asked for, not by a billionth: the whole answer would be refused
    return [{"timestamp_seconds": t, "image_url": f"data:image/jpeg;base64,{made[i]}"} for t, i in zip(told.tolist(), shown.tolist()) if i in made]


def sound(media: Media, start: float, end: float) -> bytes:
    samples = media.audio(RATE, 1, start * 1000, end * 1000)[:, 0]
    with wave.open(out := io.BytesIO(), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((samples.clip(-1, 1) * 32767).astype("<i2").tobytes())
    return out.getvalue()
