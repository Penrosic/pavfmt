"""Model files: fetched once from Hugging Face at a pinned revision, run on the CPU."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if not sys.stderr.isatty():  # an agent would read every step of the bar
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import onnxruntime as ort  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from huggingface_hub.utils import logging  # noqa: E402

logging.set_verbosity_error()  # no advice about accounts: none is needed
THREADS = max(1, (os.cpu_count() or 4) // 2)


class Unavailable(OSError):
    """A missing model should not undo independent measurements."""


def fetch(repo: str, file: str, revision: str) -> Path:
    try:
        return _download(repo, file, revision)
    except Exception as error:
        raise Unavailable(f"{repo}/{file}: {error}") from error


def _download(repo: str, file: str, revision: str) -> Path:
    try:
        return Path(hf_hub_download(repo, file, revision=revision, local_files_only=True))
    except FileNotFoundError:
        size = hf_hub_download(repo, file, revision=revision, dry_run=True).file_size / 1e6
        if size > 1:
            print(f"  downloading {repo.split('/')[1]}: {size:,.0f} MB, only this once", file=sys.stderr, flush=True)
        return Path(hf_hub_download(repo, file, revision=revision))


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
