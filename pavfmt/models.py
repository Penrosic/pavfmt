"""Model files: fetched once from Hugging Face at a pinned revision, run on the CPU."""

from __future__ import annotations

import os
from pathlib import Path

import onnxruntime as ort
from huggingface_hub import hf_hub_download

THREADS = max(1, (os.cpu_count() or 4) // 2)


def fetch(repo: str, file: str, revision: str) -> Path:
    try:
        return Path(hf_hub_download(repo, file, revision=revision, local_files_only=True))
    except FileNotFoundError:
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
