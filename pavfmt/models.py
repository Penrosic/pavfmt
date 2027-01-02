"""Model files: fetched once from Hugging Face at a pinned revision, run on the CPU."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from math import ceil
from pathlib import Path
from threading import Lock
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if not sys.stderr.isatty():  # an agent would read every step of the bar
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from huggingface_hub import constants  # noqa: E402

from . import unheard  # noqa: E402

with unheard():  # on a virtual computer with Linux it warns of a graphics card it cannot make out
    import onnxruntime as ort

SHARE = Path("/sys/fs/cgroup/cpu.max")  # where Linux says how much of the processor a container may use
refused: dict[str, str] = {}  # models that could not be fetched, and why: to ask again takes most of a minute each time. "" is for all of them: there is no line
asking = Lock()


def cores() -> int:
    """How many processors this program may use. In a container that is fewer than the computer has."""
    have = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 4
    try:
        most, of = SHARE.read_text().split()
        return max(1, min(have, ceil(int(most) / int(of))))
    except (OSError, ValueError):
        return have


THREADS = max(1, cores() // 2)


# All models by what calls for them: repository, revision, the largest file of it, MB. So it can be said what has to be downloaded before anything is
WEIGHTS = {
    "picture": (
        ("PaddlePaddle/PP-OCRv6_tiny_det_onnx", "2ba1506c0380b8f0b03dd142459aac66d4421f6c", "inference.onnx", 1.8),
        ("PaddlePaddle/PP-OCRv6_tiny_rec_onnx", "2612ab37152ae0a677521bae4e1e3d4fb4cf7c30", "inference.onnx", 4.5),
        ("PaddlePaddle/PP-OCRv6_small_rec_onnx", "b8f84f0b80c529de40b4fbb3544b84fa7233a513", "inference.onnx", 21.3),
    ),
    "faces": (
        ("opencv/face_detection_yunet", "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310", "face_detection_yunet_2023mar.onnx", 0.2),
        ("opencv/face_recognition_sface", "3d7082438a6e4551e840c9b2bb60b71e8da4b524", "face_recognition_sface_2021dec.onnx", 38.7),
    ),
    "sound": (
        ("mispeech/ced-small", "06bb40c5ec089e96867ebc5246be02441f4a71e4", "model.onnx", 22.8),
    ),
    "voice": (
        ("istupakov/cohere-transcribe-2.0-nano-onnx", "973ca64d832712b3f731cf6c3aa6e36235400fe4", "encoder-model.int8.onnx", 489.4),
    ),
    "talk": (
        ("onnx-community/whisper-base", "27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c", "onnx/decoder_model_quantized.onnx", 76.5),
        ("onnx-community/Nemotron-3-Diarization-ONNX", "353b6f8ad2cac3580e982d7fbdf0a010786b0406", "onnx/model_quantized.onnx_data", 121.0),
        ("onnx-community/wespeaker-voxceleb-resnet34-LM", "6a61a1833ff2583aabeba044f5c8221f00b67ceb", "onnx/model.onnx", 26.5),
    ),
    "another language": (
        ("PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx", "251aec19e36739540d35e2cc943f6aa7503b98e5", "inference.onnx", 7.9),
        ("istupakov/qwen3-asr-0.6b-onnx", "03725e0c15add5ec3431d837ddb72394cab1e9b9", "decoder-model.int8.onnx", 802.0),
        ("OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-hi-onnx", "8960b8611af5b8c375d442d52907360176410c8b", "model.int8.onnx", 137.7),
    ),
    "reframe": (
        ("hr16/yolox-onnx", "a124b32c3b7c5cebda1c7cd96178f0f9d2050125", "yolox_nano.onnx", 3.7),
    ),
}


class Missing(OSError):
    """A model that is not on this computer and cannot be fetched."""


def announce(*kinds: str, why: str = "", later: str = "") -> None:
    """Says how much is to be downloaded, when models are missing that are needed now whatever the video holds. `later`: those that only some videos need after them."""
    lacks = lambda kind: [mb for repo, revision, file, mb in WEIGHTS[kind] if not kept(repo, file, revision).is_file()]
    amount = lambda sizes, more="": f"{len(sizes)}{more} model{'s' * (len(sizes) > 1)} with {sum(sizes):.0f} MB"
    if not (now := [mb for kind in kinds for mb in lacks(kind)]) or offline():
        return
    minutes, rest = ceil(sum(now) * 8 / 50 / 60), lacks(later) if later else []
    text = f"{why}Downloading {amount(now)}, only this once: about {minutes} minute{'s' * (minutes > 1)} on a line of 50 Mbit a second."
    print(text + f" Up to {amount(rest, ' more')} may follow." * bool(rest), file=sys.stderr, flush=True)


def unless_missing(warnings: list[str], lost: str, work: Callable[[], Any]) -> Any:
    """What `work` gives. Nothing, and a word on what is `lost`, when its model is missing."""
    try:
        return work()
    except Missing as problem:
        warnings.append(f"{lost}: {problem}.")


def kept(repo: str, file: str, revision: str) -> Path:
    """Where a file lies once it is downloaded."""
    return Path(constants.HF_HUB_CACHE, f"models--{repo.replace('/', '--')}", "snapshots", revision, file)


def offline() -> bool:
    """Whether there is no line to huggingface.co. The download library would try for most of a minute, for each model."""
    import socket
    from urllib.parse import urlsplit
    from urllib.request import getproxies

    with asking:  # several stages want their first model at the same time
        if "" not in refused and not getproxies():
            try:
                place = urlsplit(constants.ENDPOINT)
                socket.create_connection((place.hostname, place.port or 443), 5).close()
            except OSError as problem:
                refused[""] = str(problem)
        return "" in refused


def fetch(repo: str, file: str, revision: str) -> Path:
    if (here := kept(repo, file, revision)).is_file():
        return here
    name = repo.split("/")[1]
    if name not in refused and offline():
        raise Missing(f"the model {name} could not be fetched from huggingface.co ({refused['']})")
    if name in refused:
        raise Missing(refused[name])
    from huggingface_hub import hf_hub_download  # over a second of CPU, so only for a download
    from huggingface_hub.utils import logging

    logging.set_verbosity_error()  # no advice about accounts: none is needed
    try:
        size = hf_hub_download(repo, file, revision=revision, dry_run=True).file_size / 1e6
        if size > 1:
            print(f"  downloading {name}: {size:,.0f} MB, only this once", file=sys.stderr, flush=True)
        return Path(hf_hub_download(repo, file, revision=revision))
    except Exception as problem:
        why = (str(problem) or type(problem).__name__).splitlines()[0].split(". ")[0][:150]
        refused[name] = f"the model {name} could not be fetched from huggingface.co ({why})"
        raise Missing(refused[name]) from problem


def options(threads: int = THREADS) -> ort.SessionOptions:
    how = ort.SessionOptions()
    how.intra_op_num_threads = threads
    how.log_severity_level = 3
    how.enable_cpu_mem_arena = False  # the arena keeps over 1 GB after long inputs
    # waiting threads would otherwise burn the CPU that the other chain needs
    how.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return how


def session(path: Path, threads: int = THREADS) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), options(threads), providers=["CPUExecutionProvider"])
