"""Shared engine types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol

import numpy as np

# Silence added after a trimmed whole-sentence synthesis (at 1x speed).
_SENTENCE_PAUSE = 0.25
_PARAGRAPH_PAUSE = 0.5
_CLAUSE_PAUSE = 0.1


def pause_seconds(text: str) -> float:
    """Silence to leave after ``text``, from its paragraph flag and final punctuation."""
    if getattr(text, "ends_paragraph", False):
        return _PARAGRAPH_PAUSE
    mark = text.rstrip().rstrip("\"'”’)]")[-1:]
    if mark and mark in ".!?…":
        return _SENTENCE_PAUSE
    if mark and mark in ",;:—–":
        return _CLAUSE_PAUSE
    return 0.0


@dataclass(frozen=True)
class VoiceInfo:
    id: str
    label: str
    group: str
    locale: str = ""


@dataclass(frozen=True)
class AudioChunk:
    samples: np.ndarray
    sample_rate: int


class Engine(Protocol):
    id: str
    label: str

    def device_summary(self) -> str: ...

    def voices(self) -> list[VoiceInfo]: ...

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float,
        stop,
    ) -> Iterator[AudioChunk]: ...
