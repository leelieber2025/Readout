"""Phonon 31M through the bundled ptts runtime.

The published Windows/Linux wheels of ptts 0.8.1 expose only the CPU device.
Quantized weights (q8) are what the model card ships, and this build runs them
on CPU. Generation yields PCM while the rest of the utterance is still running.
"""

from __future__ import annotations

import json
import math
import queue
import threading
from pathlib import Path
from typing import Iterator

import numpy as np

from readout.engines.base import AudioChunk, VoiceInfo
from readout.logutil import get_logger

# ptts 0.8.1 names the GGUF format q8_0. The file on disk is model.q8.gguf.
QUANT = "q8_0"


SPEED_MIN = 0.5
SPEED_MAX = 1.5


def effective_speed(speed: float) -> float:
    """The speed Phonon really uses. Values are kept in 0.5–1.5."""
    if not math.isfinite(float(speed)):
        return 1.0
    return min(SPEED_MAX, max(SPEED_MIN, float(speed)))


def speed_to_duration_delta(speed: float) -> float:
    """Map a speaking-rate multiplier onto Phonon's native duration_delta.

    1.0 is the model's own pace. Faster speech uses a negative delta, clamped
    at -0.5. Slower speech maps linearly up to +2.0 at 0.5. Non-finite values
    return 0.0. This is Phonon's native condition only; audio is not
    time-stretched.
    """
    raw = float(speed)
    if not math.isfinite(raw):
        return 0.0
    if raw < 1.0:
        return min(2.0, (1.0 - raw) * 4.0)
    return max(-0.5, 1.0 - raw)


def phonon_voice_catalog(catalog_path: Path) -> list[VoiceInfo]:
    """Parse ``voices.en.jsonl`` without loading the Phonon model weights."""
    if not catalog_path.is_file():
        return []
    meta = [
        json.loads(line)
        for line in catalog_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    order = {"en-us": 0, "en-gb": 1}
    group_names = {
        ("en-us", "female"): "English (US) · female",
        ("en-us", "male"): "English (US) · male",
        ("en-gb", "female"): "English (UK) · female",
        ("en-gb", "male"): "English (UK) · male",
    }
    rows = []
    for row in meta:
        locale = str(row.get("locale") or "")
        gender = row.get("gender") or ""
        if locale == "characters" or not gender:
            group = "Characters"
            sort = (2, 0, str(row.get("name")))
        else:
            group = group_names.get((locale, gender), "English")
            sort = (order.get(locale, 9), 0 if gender == "female" else 1, str(row["name"]))
        label = str(row["name"])
        if gender:
            label = f"{label} · {gender}"
        rows.append(
            (
                sort,
                VoiceInfo(
                    id=str(row["name"]),
                    label=label,
                    group=group,
                    locale=locale,
                ),
            )
        )
    rows.sort(key=lambda item: item[0])
    return [voice for _sort, voice in rows]


class PhononEngine:
    id = "phonon"
    label = "Phonon 31M"

    def __init__(
        self,
        model_dir: Path,
        catalog_path: Path | None = None,
        *,
        engine_id: str = "phonon",
        label: str = "Phonon 31M",
    ) -> None:
        self.id = engine_id
        self.label = label
        self.model_dir = Path(model_dir)
        self.catalog_path = Path(catalog_path) if catalog_path else self.model_dir / "voices.en.jsonl"
        self._lock = threading.RLock()
        self._tts = None
        self._device = "not loaded"
        self._quant = QUANT
        self._runtime = ""

    def _ensure(self):
        with self._lock:
            if self._tts is not None:
                return self._tts
            import ptts

            logger = get_logger()
            weights = self.model_dir / "model.q8.gguf"
            if not weights.is_file():
                raise FileNotFoundError(f"Phonon weights missing: {weights}")
            devices = list(ptts.available_devices())
            logger.info(
                "Phonon runtime ptts %s devices=%s quants_include_q8=%s build=%s",
                ptts.__version__,
                devices,
                QUANT in list(ptts.available_quants()),
                ptts.build_info(),
            )
            kwargs = {
                "quant": QUANT,
                "lang": "en",
                "rewrites": "all",
                "device": "cpu",
            }
            if self.catalog_path.is_file():
                kwargs["voice_catalog"] = str(self.catalog_path)
            tts = ptts.TTS(str(self.model_dir), **kwargs)
            self._device = str(tts.device)
            self._quant = str(tts.quant)
            self._runtime = ptts.__version__
            self._tts = tts
            logger.info(
                "Phonon ready device=%s quant=%s sample_rate=%s voices=%s",
                self._device,
                self._quant,
                tts.sample_rate,
                len(tts.voices),
            )
            return tts

    def device_summary(self) -> str:
        try:
            self._ensure()
        except Exception as exc:  # pragma: no cover - shown in the tray
            return f"{self.label} q8 · unavailable ({exc})"
        gpu = "CPU only in this ptts build" if self._device == "cpu" else self._device
        return f"{self.label} · {self._quant} · {gpu} · ptts {self._runtime}"

    def voices(self) -> list[VoiceInfo]:
        catalog = phonon_voice_catalog(self.catalog_path)
        if catalog:
            return catalog
        self._ensure()
        return [
            VoiceInfo(id=name, label=name, group="English")
            for name in self._tts.voices
        ]

    def synthesize(self, text: str, voice: str, speed: float, stop) -> Iterator[AudioChunk]:
        if stop.is_set():
            return
        # Stream chunks through an unbounded queue so a worker thread holds
        # synth_lock only while generating and never stalls on paused playback,
        # while callers still receive the first chunk immediately.
        chunk_q: queue.Queue[tuple[str, object]] = queue.Queue()

        def _worker() -> None:
            from readout.runtime import synth_lock

            try:
                with synth_lock:
                    for chunk in self._synthesize(text, voice, speed, stop):
                        chunk_q.put(("chunk", chunk))
            except BaseException as exc:
                chunk_q.put(("error", exc))
            finally:
                chunk_q.put(("done", None))

        worker = threading.Thread(target=_worker, name="readout-phonon-synth", daemon=True)
        worker.start()
        while True:
            if stop.is_set():
                return
            try:
                kind, payload = chunk_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if kind == "chunk":
                yield payload  # type: ignore[misc]
            elif kind == "error":
                raise payload  # type: ignore[misc]
            else:
                return

    def _synthesize(self, text: str, voice: str, speed: float, stop) -> Iterator[AudioChunk]:
        if stop.is_set():
            return
        tts = self._ensure()
        if stop.is_set():
            return
        delta = speed_to_duration_delta(speed)
        tts.set_conditions({"duration_delta": f"{delta:.3f}"})
        get_logger().info("Phonon speak voice=%s speed=%.2f delta=%.3f", voice, speed, delta)
        stream = tts.stream(text, voice=voice or None)
        try:
            rate = int(stream.sample_rate)
            for chunk in stream:
                if stop.is_set():
                    break
                samples = np.asarray(chunk, dtype=np.float32).reshape(-1)
                if samples.size == 0:
                    continue
                yield AudioChunk(samples=samples, sample_rate=rate)
        finally:
            stream.close()
