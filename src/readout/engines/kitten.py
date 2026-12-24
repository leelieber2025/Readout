"""Kitten TTS 2 Mini through ONNX Runtime (int8 weights, CPU-first).

Runs ``KittenML/kitten-tts-2-mini`` directly via ``onnxruntime`` without
pulling in ``kittenml`` (which depends on ``torch``, ``transformers``, and
``diffusers``). Text normalization uses the zero-dependency
``kitten-text-processing`` wheel when installed, and English phonemization
reuses the already-bundled ``espeakng_loader`` + ``phonemizer`` backend mapped
into Kitten TTS 2's phoneme vocabulary.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import unicodedata
from pathlib import Path
from typing import Iterator

import numpy as np

from readout.engines.base import AudioChunk, VoiceInfo, pause_seconds
from readout.logutil import get_logger

SAMPLE_RATE = 24000
END_TOKEN = 10
MAX_PHON = 350
GAP_S = 0.15
DEFAULT_KITTEN_VOICE = "eleanor"

# English voices shipped in KittenML/kitten-tts-2-mini (voices_en.npz).
_KITTEN_VOICE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("eleanor", "Eleanor", "Somber historian", "female"),
    ("martha", "Martha", "Weathered radio journalist", "female"),
    ("serena", "Serena", "Gentle yoga instructor", "female"),
    ("iris", "Iris", "Hushed museum guide", "female"),
    ("grace", "Grace", "Soothing nurse", "female"),
    ("edith", "Edith", "Elderly grandmother soft", "female"),
    ("diana", "Diana", "Stern military officer", "female"),
    ("otis", "Otis", "Rumbling blues musician", "male"),
    ("vincent", "Vincent", "Hushed museum guide", "male"),
    ("max", "Max", "Energetic sports announcer", "male"),
    ("danny", "Danny", "Cheerful podcast host", "male"),
)

# espeak-ng IPA -> misaki / Kitten TTS 2 phoneme alphabet (en-us).
_E2M: tuple[tuple[str, str], ...] = tuple(
    sorted(
        {
            "ʔˌn\u0329": "ʔn",
            "ʔn\u0329": "ʔn",
            "a^ɪ": "I",
            "a^ʊ": "W",
            "d^ʒ": "ʤ",
            "e^ɪ": "A",
            "e": "A",
            "t^ʃ": "ʧ",
            "ɔ^ɪ": "Y",
            "ə^l": "ᵊl",
            "ʲo": "jo",
            "ʲə": "jə",
            "ʲ": "",
            "ɚ": "əɹ",
            "r": "ɹ",
            "x": "k",
            "ç": "k",
            "ɐ": "ə",
            "ɬ": "l",
            "\u0303": "",
        }.items(),
        key=lambda kv: -len(kv[0]),
    )
)

# Phonemizer v1 + v2 folding table from Kitten TTS 2 training.
_FOLD: dict[str, str] = {
    "\u032a": "",
    "\u0329": "",
    "\u030d": "",
    "\u032f": "",
    "\u026d": "l",
    "\u026b": "l",
    "\u0275": "\u00f8",
    "\u03b5": "\u025b",
    "\u2009": " ",
    "\t": " ",
    "«": "",
    "»": "",
    "‘": "",
    "’": "",
    "'": "",
    "~": "",
    "·": "",
    "#": "",
    "g": "ɡ",
}

_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def kitten_voice_catalog() -> list[VoiceInfo]:
    """Return the 11 English voices in Kitten TTS 2 Mini."""
    rows: list[VoiceInfo] = []
    for key, name, desc, gender in _KITTEN_VOICE_SPECS:
        group = f"English (US) · {gender}"
        rows.append(
            VoiceInfo(
                id=key,
                label=f"{name} · {desc}",
                group=group,
                locale="en-us",
            )
        )
    return rows


def resolve_kitten_voice(voice: str | None) -> str:
    """Resolve a voice key or display name (case-insensitive) to a voices_en.npz key."""
    if not voice or not str(voice).strip():
        return DEFAULT_KITTEN_VOICE
    want = str(voice).strip().casefold()
    for key, name, desc, _gender in _KITTEN_VOICE_SPECS:
        if want in {key.casefold(), name.casefold(), desc.casefold()}:
            return key
    raise ValueError(
        f"unknown kitten voice: {voice!r} "
        f"(available: {', '.join(spec[0] for spec in _KITTEN_VOICE_SPECS)})"
    )


def normalize_kitten_text(text: str) -> str:
    """Normalize English text for Kitten TTS 2 Mini using kitten-text-processing if available."""
    cleaned = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not cleaned:
        return ""
    try:
        from kitten_text_processing import normalize_text
    except ImportError:
        normalize_text = None
    if normalize_text is not None:
        try:
            cleaned = normalize_text(cleaned, locale="en-US")
        except Exception as exc:
            get_logger().warning("kitten-text-processing failed: %s", exc)
    cleaned = (
        cleaned.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("—", " - ")
        .replace("–", "-")
        .replace("…", "...")
    )
    cleaned = re.sub(r"[_*`^|\\/\[\]{}<>]", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def _espeak_to_kitten_phonemes(raw: str) -> str:
    """Convert raw espeak-ng en-us IPA (with ``tie='^'``) into Kitten TTS 2 phonemes."""
    ps = raw.strip()
    if not ps:
        return ""
    for old, new in _E2M:
        ps = ps.replace(old, new)
    ps = re.sub(r"(\S)\u0329", r"ᵊ\1", ps).replace("\u0329", "")
    ps = ps.replace("o^ʊ", "O")
    ps = ps.replace("ɜːɹ", "ɜɹ")
    ps = ps.replace("ɜː", "ɜɹ")
    ps = ps.replace("ɪə", "iə")
    ps = ps.replace("ː", "")
    ps = ps.replace("o", "ɔ")
    ps = ps.replace("ɾ", "T").replace("ʔ", "t")
    ps = ps.replace("^", "")
    for src, dst in _FOLD.items():
        if src in ps:
            ps = ps.replace(src, dst)
    return ps.strip()


def _wrap_phonemes(ps: str, max_phon: int = MAX_PHON) -> list[str]:
    """Split an over-long phoneme string at spaces into pieces <= ``max_phon``."""
    out: list[str] = []
    rest = ps.strip()
    while len(rest) > max_phon:
        cut = rest.rfind(" ", 0, max_phon)
        if cut <= 0:
            cut = max_phon
        out.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        out.append(rest)
    return [piece for piece in out if piece]


def phonemes_to_token_ids(phonemes: str, vocab: dict[str, int]) -> list[int]:
    """Encode a Kitten TTS 2 phoneme string into ``[0, ..., END_TOKEN, 0]``."""
    comma = vocab.get(",")
    ids: list[int] = []
    for ch in phonemes:
        if ch in vocab:
            ids.append(int(vocab[ch]))
        elif ch in "()" and comma is not None:
            ids.append(int(comma))
    return [0, *ids, END_TOKEN, 0]


def _make_espeak_backend():
    """Initialize espeak-ng via espeakng_loader + phonemizer."""
    import espeakng_loader
    import phonemizer
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    data_path = espeakng_loader.get_data_path()
    os.environ.setdefault("ESPEAK_DATA_PATH", data_path)
    if hasattr(EspeakWrapper, "set_data_path"):
        EspeakWrapper.set_data_path(data_path)
    return phonemizer.backend.EspeakBackend(
        language="en-us",
        preserve_punctuation=True,
        with_stress=True,
        tie="^",
    )


def _postprocess_waveform(wav: np.ndarray, dur: np.ndarray, *, keep_start: bool) -> np.ndarray:
    """Trim start/end padding frames and apply ~5 ms linear fades."""
    w = np.clip(np.asarray(wav, dtype=np.float32).reshape(-1), -1.0, 1.0)
    if w.size == 0:
        return w
    dur_arr = np.asarray(dur).reshape(-1)
    if dur_arr.size >= 2:
        total = int(dur_arr.sum())
        spf = max(1, round(len(w) / max(total, 1)))
        lead = 0 if keep_start else max(0, int(dur_arr[0]) - 1) * spf
        trail = max(0, int(dur_arr[-1]) - 1) * spf
        if lead + trail + spf < len(w):
            w = w[lead : len(w) - trail] if trail else w[lead:]
    w = np.ascontiguousarray(w, dtype=np.float32)
    fade = min(120, len(w) // 8)
    if fade > 0:
        w[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        w[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return w


class KittenEngine:
    id = "kitten"
    label = "Kitten TTS 2 Mini"
    whole_sentence = True

    def __init__(
        self,
        model_path: Path,
        voices_path: Path,
        vocab_path: Path,
        *,
        phonemize_fn=None,
    ) -> None:
        self.model_path = Path(model_path)
        self.voices_path = Path(voices_path)
        self.vocab_path = Path(vocab_path)
        self._phonemize_fn = phonemize_fn
        self._lock = threading.RLock()
        self._session = None
        self._vocab: dict[str, int] | None = None
        self._en_vocab: dict[str, int] | None = None
        self._voices_pack: dict[str, np.ndarray] | None = None
        self._espeak = None
        self._ort_version = ""

    def _ensure_vocab(self) -> tuple[dict[str, int], dict[str, int]]:
        if self._vocab is not None and self._en_vocab is not None:
            return self._vocab, self._en_vocab
        if not self.vocab_path.is_file():
            raise FileNotFoundError(f"Kitten vocab missing: {self.vocab_path}")
        raw = json.loads(self.vocab_path.read_text(encoding="utf-8"))
        vocab = {str(k): int(v) for k, v in raw.items()}
        # English filters with the v1 symbol set (without U+0289), matching KittenTTS2Tiny.
        en_vocab = {k: v for k, v in vocab.items() if k != "\u0289"}
        self._vocab = vocab
        self._en_vocab = en_vocab
        return vocab, en_vocab

    def _ensure_voices(self) -> dict[str, np.ndarray]:
        if self._voices_pack is not None:
            return self._voices_pack
        if not self.voices_path.is_file():
            raise FileNotFoundError(f"Kitten voices missing: {self.voices_path}")
        with np.load(self.voices_path) as packed:
            self._voices_pack = {k: packed[k].astype(np.float32) for k in packed.files}
        return self._voices_pack

    def _ensure_session(self):
        with self._lock:
            if self._session is not None:
                return self._session
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Kitten ONNX model missing: {self.model_path}")
            self._ensure_vocab()
            self._ensure_voices()
            import onnxruntime as ort

            opts = ort.SessionOptions()
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._ort_version = str(getattr(ort, "__version__", ""))
            get_logger().info(
                "Kitten TTS 2 Mini ready model=%s provider=CPUExecutionProvider ort=%s",
                self.model_path.name,
                self._ort_version,
            )
            return self._session

    def _phonemize_raw(self, text: str) -> str:
        if self._phonemize_fn is not None:
            return str(self._phonemize_fn(text))
        with self._lock:
            if self._espeak is None:
                self._espeak = _make_espeak_backend()
            result = self._espeak.phonemize([text])
        return result[0] if result else ""

    def phonemize_chunks(self, text: str) -> list[str]:
        """Normalize and phonemize ``text`` into vocab-filtered chunks <= ``MAX_PHON``."""
        _vocab, en_vocab = self._ensure_vocab()
        normalized = normalize_kitten_text(text)
        if not normalized:
            return []

        def _one(piece: str) -> str:
            ps = _espeak_to_kitten_phonemes(self._phonemize_raw(piece))
            return "".join(ch for ch in ps if ch in en_vocab or ch in "()").strip()

        whole = _one(normalized)
        if not whole:
            return []
        if len(whole) <= MAX_PHON:
            return [whole]

        chunks: list[str] = []
        current = ""
        for sent in _SENT_SPLIT.split(normalized):
            sent = sent.strip()
            if not sent:
                continue
            for piece in _wrap_phonemes(_one(sent), MAX_PHON):
                if current and len(current) + 1 + len(piece) > MAX_PHON:
                    chunks.append(current)
                    current = piece
                else:
                    current = f"{current} {piece}".strip()
        if current:
            chunks.append(current)
        return chunks

    def device_summary(self) -> str:
        try:
            self._ensure_session()
        except Exception as exc:  # pragma: no cover - shown in the tray
            return f"Kitten TTS 2 Mini int8 · unavailable ({exc})"
        ver = f" · ort {self._ort_version}" if self._ort_version else ""
        return f"Kitten TTS 2 Mini · int8 · CPU{ver}"

    def voices(self) -> list[VoiceInfo]:
        return kitten_voice_catalog()

    def synthesize(self, text: str, voice: str, speed: float, stop) -> Iterator[AudioChunk]:
        if stop.is_set():
            return
        from readout.runtime import synth_lock

        key = resolve_kitten_voice(voice)
        rate = float(speed)
        if not math.isfinite(rate) or rate <= 0:
            rate = 1.0
        session = self._ensure_session()
        vocab, _en_vocab = self._ensure_vocab()
        pack = self._ensure_voices()[key]
        phoneme_chunks = self.phonemize_chunks(text)
        if not phoneme_chunks:
            return

        get_logger().info(
            "Kitten speak voice=%s speed=%.2f chunks=%d",
            key,
            rate,
            len(phoneme_chunks),
        )
        gap = np.zeros(int(GAP_S * SAMPLE_RATE), dtype=np.float32)
        parts: list[np.ndarray] = []
        for index, phonemes in enumerate(phoneme_chunks):
            if stop.is_set():
                return
            tokens = phonemes_to_token_ids(phonemes, vocab)
            if len(tokens) <= 3:
                continue
            style = pack[min(len(tokens) - 1, pack.shape[0] - 1)][None].astype(np.float32)
            with synth_lock:
                if stop.is_set():
                    return
                wav, dur = session.run(
                    None,
                    {
                        "input_ids": np.array([tokens], dtype=np.int64),
                        "style": style,
                        "speed": np.array([rate], dtype=np.float32),
                    },
                )
            samples = _postprocess_waveform(wav, dur, keep_start=(index == 0))
            if samples.size == 0:
                continue
            if parts and gap.size > 0:
                parts.append(gap)
            parts.append(samples)
        if not parts:
            return
        audio = parts[0] if len(parts) == 1 else np.concatenate(parts)
        silence = int(pause_seconds(text) / rate * SAMPLE_RATE)
        if silence > 0:
            audio = np.concatenate([audio, np.zeros(silence, dtype=np.float32)])
        # Hand over a finished sentence even after a stop: the caller may cache it.
        yield AudioChunk(samples=audio, sample_rate=SAMPLE_RATE)
