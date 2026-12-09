"""Shared engine types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol

import numpy as np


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
