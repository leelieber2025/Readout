"""Open the models that live in the portable folder."""

from __future__ import annotations

import threading
from pathlib import Path

# One synthesis at a time so document conversion and clipboard reading queue
# instead of using an ONNX or Phonon session from two threads.
synth_lock = threading.Lock()

from readout.engines.kitten import KittenEngine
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
        return PhononEngine(
            root / "phonon",
            root / "phonon" / "voices.en.jsonl",
            engine_id="phonon",
            label="Phonon 31M",
        )
    if name == "phonon13":
        return PhononEngine(
            root / "phonon13",
            root / "phonon" / "voices.en.jsonl",
            engine_id="phonon13",
            label="Phonon 13.3M",
        )
    if name == "phonon40":
        return PhononEngine(
            root / "phonon40",
            root / "phonon" / "voices.en.jsonl",
            engine_id="phonon40",
            label="Phonon 40M",
        )
    if name == "kitten":
        return KittenEngine(
            root / "kitten" / "kitten_tts_2_mini.onnx",
            root / "kitten" / "voices_en.npz",
            root / "kitten" / "vocab.json",
        )
    raise ValueError(f"unknown engine {name}")
