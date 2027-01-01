"""Model files: fetched once from Hugging Face at a pinned revision, run on the CPU."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if not sys.stderr.isatty():  # an agent would read every step of the bar
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import onnxruntime as ort  # noqa: E402
from huggingface_hub import constants  # noqa: E402

THREADS = max(1, (os.cpu_count() or 4) // 2)
refused: dict[str, str] = {}  # models that could not be fetched, and why: to ask again takes most of a minute each time


class Missing(OSError):
    """A model that is not on this computer and cannot be fetched."""


def unless_missing(warnings: list[str], lost: str, work: Callable[[], Any]) -> Any:
    """What `work` gives. Nothing, and a word on what is `lost`, when its model is missing."""
    try:
        return work()
    except Missing as problem:
        warnings.append(f"{lost}: {problem}.")


def kept(repo: str, file: str, revision: str) -> Path:
    """Where a file lies once it is downloaded."""
    return Path(constants.HF_HUB_CACHE, f"models--{repo.replace('/', '--')}", "snapshots", revision, file)


def fetch(repo: str, file: str, revision: str) -> Path:
    if (here := kept(repo, file, revision)).is_file():
        return here
    name = repo.split("/")[1]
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
