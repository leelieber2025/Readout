"""Open the models that live in the portable folder."""

from __future__ import annotations

import threading
from pathlib import Path

# One synthesis at a time so document conversion and clipboard reading queue
# instead of using an ONNX or Phonon session from two threads.
synth_lock = threading.Lock()

from readout.engines.kokoro import KokoroEngine
from readout.engines.phonon import PhononEngine
from readout.paths import model_root


def open_engine(home: Path, name: str, kokoro_provider: str = "auto"):
    root = model_root(home)
    if name == "kokoro":
        return KokoroEngine(
            root / "kokoro" / "kokoro-v1.0.onnx",
            root / "kokoro" / "voices-en.npz",
            preference=kokoro_provider,
            bench_cache=home / "cache" / "kokoro_bench.json",
        )
    if name == "phonon":
        return PhononEngine(root / "phonon", root / "phonon" / "voices.en.jsonl")
    raise ValueError(f"unknown engine {name}")
