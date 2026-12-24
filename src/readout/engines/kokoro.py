"""Kokoro-82M v1.0 fp32 ONNX. DirectML when a warm-up run succeeds, else CPU."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from readout.engines.base import AudioChunk, VoiceInfo
from readout.engines.dxgi import choose_dml_device_id, dml_device_name
from readout.engines.kokoro_voices import kokoro_lang, kokoro_voice_catalog
from readout.engines.providers import CPU, DIRECTML, provider_label
from readout.fetch import sha256_file
from readout.logutil import get_logger

# Patched graph of the pinned kokoro-v1.0.onnx. Regenerated when the hash differs.
DML_MODEL_NAME = "kokoro-v1.0-dml.onnx"
DML_MODEL_SHA256 = "5d1256e453e44af58b050347db92c7e0284835d8486590ef363b14198890d464"
DML_MODEL_SIZE = 325_510_548

# One short utterance. ConvTranspose on some DirectML drivers (observed on a
# Quadro P1000) accepts the session and then fails the first run.
_WARMUP_TEXT = "Hello."
_WARMUP_VOICE = "af_heart"
_BENCH_TEXT = "The quick brown fox jumps over the lazy dog."


# kokoro-onnx trims each call and pauses only between batches inside that call.
# ReadOut makes one call per sentence, so it adds the pause itself (at 1x speed).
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


def dml_model_path(original: Path) -> Path:
    return Path(original).with_name(DML_MODEL_NAME)


def _patched_ok(path: Path) -> bool:
    return path.is_file() and path.stat().st_size == DML_MODEL_SIZE and sha256_file(path) == DML_MODEL_SHA256


def ensure_dml_model(original: Path) -> Path:
    """Write ``kokoro-v1.0-dml.onnx`` next to the original. CPU keeps the original file."""
    original = Path(original)
    dest = dml_model_path(original)
    if _patched_ok(dest):
        return dest
    logger = get_logger()
    logger.info("patching %s for DirectML", original.name)
    from readout.engines.kokoro_dml_patch import patch_kokoro_for_dml

    patched = patch_kokoro_for_dml(original.read_bytes())
    digest = hashlib.sha256(patched).hexdigest()
    if digest != DML_MODEL_SHA256 or len(patched) != DML_MODEL_SIZE:
        raise RuntimeError(
            f"patched Kokoro is {len(patched)} bytes sha256 {digest}, expected {DML_MODEL_SIZE} {DML_MODEL_SHA256}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    temporary = Path(raw_tmp)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(patched)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, dest)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    logger.info("wrote %s (%s bytes)", dest.name, len(patched))
    return dest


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
    # One call returns the whole sentence and cannot be interrupted.
    whole_sentence = True

    def __init__(
        self,
        model_path: Path,
        voices_path: Path,
        preference: str = "auto",
        bench_cache: Path | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.voices_path = Path(voices_path)
        self.preference = preference
        self.bench_cache = Path(bench_cache) if bench_cache is not None else None
        self._lock = threading.RLock()
        self._kokoro = None
        self._active = "not loaded"
        self._detail = ""
        self._available: list[str] = []
        self._fallback_reason = ""
        self._bench_note = ""

    def _session(self, providers: list[str], disable_fusion: bool, model_path: Path, device_id: int | None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        if DIRECTML in providers:
            # ONNX Runtime DirectML recommends disabling mem_pattern for dynamic shapes
            # and running sequentially to avoid redundant GPU memory reallocations.
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if disable_fusion:
            # Keep the original Conv and ConvTranspose nodes. DirectML has
            # rejected the fused ConvTranspose in this graph (0x80070057).
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            options.add_session_config_entry("session.disable_prepacking", "1")
        ort_providers: list = []
        for name in providers:
            if name == DIRECTML and device_id is not None:
                ort_providers.append((DIRECTML, {"device_id": str(device_id)}))
            else:
                ort_providers.append(name)
        return ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=ort_providers,
        )

    def _build_kokoro(
        self,
        providers: list[str],
        disable_fusion: bool,
        model_path: Path | None = None,
        device_id: int | None = None,
    ):
        from kokoro_onnx import Kokoro

        path = Path(model_path) if model_path is not None else self.model_path
        session = self._session(providers, disable_fusion, path, device_id)
        # Kokoro.from_session reads this private attribute to validate the file.
        session._model_path = str(path)
        kokoro = Kokoro.from_session(session, str(self.voices_path))
        active = list(session.get_providers())
        active_label = provider_label(active)
        detail = ", ".join(active) + (" · fusion off" if disable_fusion else "")
        return kokoro, active_label, detail

    def _install(
        self,
        providers: list[str],
        disable_fusion: bool,
        model_path: Path | None = None,
        device_id: int | None = None,
    ) -> None:
        kokoro, active_label, detail = self._build_kokoro(providers, disable_fusion, model_path, device_id)
        self._kokoro = kokoro
        self._active = active_label
        self._detail = detail

    def _warmup_instance(self, kokoro) -> None:
        if kokoro is None:
            raise RuntimeError("Kokoro session is not loaded")
        kokoro.create(
            _WARMUP_TEXT,
            voice=_WARMUP_VOICE,
            speed=1.0,
            lang="en-us",
            trim=True,
        )

    def _warmup(self) -> None:
        self._warmup_instance(self._kokoro)

    def _switch_to_cpu(self, reason: BaseException) -> None:
        with self._lock:
            logger = get_logger()
            self._fallback_reason = f"{type(reason).__name__}: {reason}"
            logger.warning("Kokoro DirectML failed (%s); loading the CPU provider", reason)
            self._kokoro = None
            kokoro, _active, detail = self._build_kokoro([CPU], False)
            self._kokoro = kokoro
            self._active = "CPU"
            self._detail = detail
            logger.info("Kokoro CPU session ready after DirectML failure")

    def _read_bench(self, key: str) -> dict | None:
        if self.bench_cache is None or not self.bench_cache.is_file():
            return None
        try:
            data = json.loads(self.bench_cache.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None
        entry = data.get(key) if isinstance(data, dict) else None
        return entry if isinstance(entry, dict) else None

    def _write_bench(self, key: str, entry: dict) -> None:
        if self.bench_cache is None:
            return
        try:
            existing: dict = {}
            if self.bench_cache.is_file():
                try:
                    loaded = json.loads(self.bench_cache.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        existing = loaded
                except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                    existing = {}
            existing[key] = entry
            self.bench_cache.parent.mkdir(parents=True, exist_ok=True)
            self.bench_cache.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass

    @staticmethod
    def _bench_key(device_id: int) -> str:
        """Identify this PC. The portable folder may be copied to another one."""
        import onnxruntime as ort

        parts = (
            f"dml:{device_id}",
            dml_device_name(device_id),
            os.environ.get("PROCESSOR_IDENTIFIER", ""),
            f"{os.cpu_count() or 0} threads",
            f"ort {ort.__version__}",
        )
        return " | ".join(parts)

    def _time_sentence(self, kokoro) -> int:
        start = time.perf_counter()
        kokoro.create(
            _BENCH_TEXT,
            voice=_WARMUP_VOICE,
            speed=1.0,
            lang="en-us",
            trim=True,
        )
        return max(1, int(round((time.perf_counter() - start) * 1000)))

    def _ensure(self):
        with self._lock:
            if self._kokoro is not None:
                return self._kokoro
            import onnxruntime as ort

            logger = get_logger()
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Kokoro model missing: {self.model_path}")
            if not self.voices_path.is_file():
                raise FileNotFoundError(f"Kokoro voices missing: {self.voices_path}")
            self._available = list(ort.get_available_providers())
            logger.info(
                "Kokoro ONNX available=%s preference=%s",
                self._available,
                self.preference,
            )
            pref = (self.preference or "auto").lower()
            chosen_dml = choose_dml_device_id() if DIRECTML in self._available else 0
            bench_key = self._bench_key(chosen_dml)
            skip_dml_for_speed = False
            if pref == "auto" and DIRECTML in self._available:
                cached = self._read_bench(bench_key)
                if cached and cached.get("winner") == "cpu":
                    skip_dml_for_speed = True
                    self._bench_note = (
                        f"auto benchmark picked CPU ({cached.get('cpu_ms')}ms vs DirectML {cached.get('dml_ms')}ms)"
                    )
                    logger.info("Kokoro %s", self._bench_note)

            if pref != "cpu" and not skip_dml_for_speed and DIRECTML in self._available:
                device_ids = [chosen_dml] if chosen_dml == 0 else [chosen_dml, 0]
                errors: list[BaseException] = []
                for device_id in device_ids:
                    try:
                        patched = ensure_dml_model(self.model_path)
                        providers = [DIRECTML]
                        if CPU in self._available:
                            providers.append(CPU)
                        kokoro, active_label, detail = self._build_kokoro(providers, False, patched, device_id)
                        if active_label != "DirectML":
                            raise RuntimeError(
                                f"DirectML device_id={device_id} silently fell back to {detail}"
                            )
                        self._warmup_instance(kokoro)
                        if pref == "auto" and self.bench_cache is not None and self._read_bench(bench_key) is None:
                            dml_ms = self._time_sentence(kokoro)
                            cpu_kokoro, cpu_label, cpu_detail = self._build_kokoro([CPU], False, self.model_path, None)
                            self._warmup_instance(cpu_kokoro)
                            cpu_ms = self._time_sentence(cpu_kokoro)
                            winner = "directml" if dml_ms < cpu_ms else "cpu"
                            self._write_bench(bench_key, {"winner": winner, "dml_ms": dml_ms, "cpu_ms": cpu_ms})
                            logger.info(
                                "Kokoro auto benchmark device_id=%s: DirectML=%sms CPU=%sms -> %s",
                                device_id,
                                dml_ms,
                                cpu_ms,
                                winner,
                            )
                            if winner == "cpu":
                                self._bench_note = f"auto benchmark picked CPU ({cpu_ms}ms vs DirectML {dml_ms}ms)"
                                self._kokoro = cpu_kokoro
                                self._active = cpu_label
                                self._detail = cpu_detail
                                return self._kokoro
                            self._bench_note = f"auto benchmark picked DirectML ({dml_ms}ms vs CPU {cpu_ms}ms)"
                        self._kokoro = kokoro
                        self._active = active_label
                        self._detail = detail
                        logger.info(
                            "Kokoro ready provider=%s (%s) device_id=%s voices=%s",
                            self._active,
                            self._detail,
                            device_id,
                            len(self._kokoro.get_voices()),
                        )
                        return self._kokoro
                    except Exception as exc:
                        errors.append(exc)
                        self._kokoro = None
                        logger.warning("Kokoro DirectML device_id=%s failed: %s", device_id, exc)
                self._fallback_reason = str(errors[-1]) if errors else "DirectML warm-up failed"
                logger.warning("Kokoro is on CPU because DirectML could not synthesize: %s", self._fallback_reason)
            kokoro, active_label, detail = self._build_kokoro([CPU], False, self.model_path, None)
            self._warmup_instance(kokoro)
            self._kokoro = kokoro
            self._active = active_label
            self._detail = detail
            logger.info(
                "Kokoro ready provider=%s (%s) voices=%s",
                self._active,
                self._detail,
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
            if self._bench_note:
                extra += f" ({self._bench_note})"
        elif self._bench_note:
            extra = f" · {self._bench_note}"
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
        raw_speed = float(speed)
        if not math.isfinite(raw_speed):
            raw_speed = 1.0
        speed = min(2.0, max(0.5, raw_speed))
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
        silence = int(pause_seconds(text) / speed * int(sample_rate))
        if silence:
            audio = np.concatenate([audio, np.zeros(silence, dtype=np.float32)])
        return AudioChunk(samples=audio, sample_rate=int(sample_rate))

    def synthesize(self, text: str, voice: str, speed: float, stop) -> Iterator[AudioChunk]:
        from readout.runtime import synth_lock

        if stop.is_set():
            return
        with synth_lock:
            chunk = self._synthesize_chunk(text, voice, speed, stop)
        # Hand over a finished sentence even after a stop: the caller may keep it.
        if chunk is not None:
            yield chunk

    def _synthesize_chunk(self, text: str, voice: str, speed: float, stop) -> AudioChunk | None:
        if stop.is_set():
            return None
        try:
            return self._synthesize_once(text, voice, speed)
        except (KeyError, ValueError, TypeError):
            raise
        except Exception as exc:
            if self._active != "DirectML":
                raise
            self._switch_to_cpu(exc)
            if stop.is_set():
                return None
            return self._synthesize_once(text, voice, speed)
