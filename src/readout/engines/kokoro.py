"""Kokoro-82M v1.0 fp32 ONNX. DirectML when a warm-up run succeeds, else CPU."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from readout.engines.base import AudioChunk, VoiceInfo
from readout.engines.kokoro_voices import kokoro_lang, kokoro_voice_catalog
from readout.engines.providers import CPU, DIRECTML, provider_label
from readout.logutil import get_logger

# One short utterance. ConvTranspose on some DirectML drivers (observed on a
# Quadro P1000) accepts the session and then fails the first run.
_WARMUP_TEXT = "Hello."
_WARMUP_VOICE = "af_heart"


def load_attempts(preference: str, available: list[str]) -> list[tuple[list[str], bool]]:
    """Provider attempts, as ``(providers, disable_graph_fusion)``.

    DirectML is tried twice: once with the default graph optimizations, then
    with fusion disabled, because a fused ConvTranspose is a known DirectML
    failure. The last attempt is CPU whenever DirectML was in the list.
    """
    preference = (preference or "auto").lower()
    cpu = [CPU]
    if preference == "cpu" or DIRECTML not in available:
        return [(cpu, False)]
    directml = [DIRECTML]
    if CPU in available:
        directml.append(CPU)
    return [(directml, False), (directml, True), (cpu, False)]


def run_load_attempts(
    attempts, install: Callable, warmup: Callable
) -> tuple[list[str], bool, list[BaseException]]:
    """Call ``install`` then ``warmup`` until one attempt stays up.

    ``install(providers, disable_fusion)`` must leave a session ready.
    ``warmup()`` must perform a real inference. Earlier failures are returned
    so the caller can explain a CPU fallback. The exception from the last
    attempt propagates.
    """
    logger = get_logger()
    errors: list[BaseException] = []
    for index, (providers, disable_fusion) in enumerate(attempts):
        try:
            install(providers, disable_fusion)
            warmup()
            return providers, disable_fusion, errors
        except Exception as exc:
            errors.append(exc)
            last = index == len(attempts) - 1
            logger.warning(
                "Kokoro load on %s (fusion_disabled=%s) failed: %s",
                providers,
                disable_fusion,
                exc,
            )
            if last:
                raise
            logger.info("trying the next Kokoro provider")
    raise RuntimeError("no Kokoro provider attempts")


class KokoroEngine:
    id = "kokoro"
    label = "Kokoro 82M"

    def __init__(
        self,
        model_path: Path,
        voices_path: Path,
        preference: str = "auto",
    ) -> None:
        self.model_path = Path(model_path)
        self.voices_path = Path(voices_path)
        self.preference = preference
        self._kokoro = None
        self._active = "not loaded"
        self._detail = ""
        self._available: list[str] = []
        self._fallback_reason = ""

    def _session(self, providers: list[str], disable_fusion: bool):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        if disable_fusion:
            # Keep the original Conv and ConvTranspose nodes. DirectML has
            # rejected the fused ConvTranspose in this graph (0x80070057).
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            options.add_session_config_entry("session.disable_prepacking", "1")
        return ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=providers,
        )

    def _install(self, providers: list[str], disable_fusion: bool) -> None:
        from kokoro_onnx import Kokoro

        session = self._session(providers, disable_fusion)
        # Kokoro.from_session reads this private attribute to validate the file.
        session._model_path = str(self.model_path)
        self._kokoro = Kokoro.from_session(session, str(self.voices_path))
        active = list(session.get_providers())
        self._active = provider_label(active)
        self._detail = ", ".join(active) + (" · fusion off" if disable_fusion else "")

    def _warmup(self) -> None:
        if self._kokoro is None:
            raise RuntimeError("Kokoro session is not loaded")
        self._kokoro.create(
            _WARMUP_TEXT,
            voice=_WARMUP_VOICE,
            speed=1.0,
            lang="en-us",
            trim=True,
        )

    def _switch_to_cpu(self, reason: BaseException) -> None:
        logger = get_logger()
        self._fallback_reason = f"{type(reason).__name__}: {reason}"
        logger.warning("Kokoro DirectML failed (%s); loading the CPU provider", reason)
        self._kokoro = None
        self._install([CPU], False)
        self._active = "CPU"
        logger.info("Kokoro CPU session ready after DirectML failure")

    def _ensure(self):
        if self._kokoro is not None:
            return self._kokoro
        import onnxruntime as ort

        logger = get_logger()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Kokoro model missing: {self.model_path}")
        if not self.voices_path.is_file():
            raise FileNotFoundError(f"Kokoro voices missing: {self.voices_path}")
        self._available = list(ort.get_available_providers())
        attempts = load_attempts(self.preference, self._available)
        logger.info(
            "Kokoro ONNX available=%s preference=%s attempts=%s",
            self._available,
            self.preference,
            attempts,
        )

        def install(providers: list[str], disable_fusion: bool) -> None:
            self._kokoro = None
            self._install(providers, disable_fusion)

        providers, disable_fusion, errors = run_load_attempts(attempts, install, self._warmup)
        if providers[0] == CPU and DIRECTML in self._available and self.preference != "cpu":
            self._fallback_reason = str(errors[-1]) if errors else "DirectML warm-up failed"
            logger.warning("Kokoro is on CPU because DirectML could not synthesize: %s", self._fallback_reason)
        logger.info(
            "Kokoro ready provider=%s (%s) fusion_disabled=%s voices=%s",
            self._active,
            self._detail,
            disable_fusion,
            len(self._kokoro.get_voices()),
        )
        return self._kokoro

    def device_summary(self) -> str:
        try:
            self._ensure()
        except Exception as exc:
            return f"Kokoro 82M fp32 · unavailable ({exc})"
        if self._active == "DirectML":
            extra = " · GPU via DirectML"
            if "fusion off" in self._detail:
                extra += " (graph fusion off)"
        elif self._fallback_reason:
            reason = self._fallback_reason.replace("\n", " ")
            if len(reason) > 160:
                reason = reason[:157] + "..."
            extra = f" · CPU after DirectML failed ({reason})"
        elif DIRECTML not in self._available:
            extra = " · DirectML is not in this ONNX Runtime build"
        else:
            extra = ""
        return f"Kokoro 82M fp32 · {self._active}{extra}"

    def voices(self) -> list[VoiceInfo]:
        kokoro = self._ensure()
        return kokoro_voice_catalog(set(kokoro.get_voices()))

    def _synthesize_once(self, text: str, voice: str, speed: float) -> AudioChunk | None:
        kokoro = self._ensure()
        speed = min(2.0, max(0.5, float(speed)))
        lang = kokoro_lang(voice)
        get_logger().info(
            "Kokoro speak voice=%s lang=%s speed=%.2f provider=%s",
            voice,
            lang,
            speed,
            self._active,
        )
        samples, sample_rate = kokoro.create(
            text,
            voice=voice,
            speed=speed,
            lang=lang,
            trim=True,
        )
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return None
        return AudioChunk(samples=audio, sample_rate=int(sample_rate))

    def synthesize(self, text: str, voice: str, speed: float, stop) -> Iterator[AudioChunk]:
        from readout.runtime import synth_lock

        with synth_lock:
            yield from self._synthesize(text, voice, speed, stop)

    def _synthesize(self, text: str, voice: str, speed: float, stop) -> Iterator[AudioChunk]:
        if stop.is_set():
            return
        try:
            chunk = self._synthesize_once(text, voice, speed)
        except Exception as exc:
            if self._active != "DirectML":
                raise
            self._switch_to_cpu(exc)
            if stop.is_set():
                return
            chunk = self._synthesize_once(text, voice, speed)
        if stop.is_set() or chunk is None:
            return
        yield chunk
