"""Locate the portable folder that holds config, models, and the log."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def detect_home(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Directory next to the program, not a profile folder.

    Resolution order: ``--home`` / ``READOUT_HOME``, the parent of a
    ``runtime`` folder when running under the bundled interpreter, then the
    source checkout that contains this file.
    """
    if explicit:
        return Path(explicit).resolve()
    env = os.environ.get("READOUT_HOME") or os.environ.get("KOLOREAD_HOME")
    if env:
        return Path(env).resolve()
    executable = Path(sys.executable).resolve()
    if executable.parent.name.lower() == "runtime":
        return executable.parent.parent
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "src" / "readout").is_dir() or (parent / "build").is_dir():
            return parent
    return Path.cwd()


def model_root(home: Path) -> Path:
    """Prefer the folder shipped beside the exe, then the download cache."""
    bundled = home / "models"
    if (bundled / "phonon" / "model.q8.gguf").is_file() or (
        bundled / "kokoro" / "kokoro-v1.0.onnx"
    ).is_file():
        return bundled
    cached = home / ".cache" / "models"
    if (cached / "phonon" / "model.q8.gguf").is_file() or (
        cached / "kokoro" / "kokoro-v1.0.onnx"
    ).is_file():
        return cached
    return bundled


def enable_offline_runtime(home: Path) -> None:
    """Refuse Hub downloads. Models are files inside the portable folder."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["PYTHONNOUSERSITE"] = "1"
    hub = home / "cache" / "huggingface"
    os.environ.setdefault("HF_HOME", str(hub))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hub / "hub"))
