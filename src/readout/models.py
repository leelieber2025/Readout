"""Download, verify, and import Phonon and Kokoro weights into models/."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

import numpy as np

from readout.fetch import DownloadError, download_verified, sha256_file
from readout.logutil import get_logger
from readout.model_pins import FILES, VOICE_ROWS, PinnedFile

ENGLISH_KOKORO_PREFIXES = ("af_", "am_", "bf_", "bm_")


def models_dir(home: Path) -> Path:
    return home / "models"


def _pins(engine: str | None = None) -> list[PinnedFile]:
    if engine is None:
        return list(FILES)
    return [item for item in FILES if item.engine == engine]


def file_ok(home: Path, item: PinnedFile) -> bool:
    path = models_dir(home) / item.relpath
    if not path.is_file() or path.stat().st_size != item.size:
        return False
    return sha256_file(path) == item.sha256


def engine_ready(home: Path, engine: str) -> bool:
    root = models_dir(home)
    if engine == "phonon":
        return (root / "phonon" / "model.q8.gguf").is_file() and (
            root / "phonon" / "voices.en.jsonl"
        ).is_file() and all(file_ok(home, item) for item in _pins("phonon"))
    if engine == "kokoro":
        return (root / "kokoro" / "kokoro-v1.0.onnx").is_file() and (
            root / "kokoro" / "voices-en.npz"
        ).is_file() and all(file_ok(home, item) for item in _pins("kokoro"))
    return False


def status_lines(home: Path) -> list[str]:
    lines = []
    for engine, label in (("phonon", "Phonon 31M"), ("kokoro", "Kokoro 82M fp32")):
        pins = _pins(engine)
        ready = sum(1 for item in pins if file_ok(home, item))
        state = "ready" if engine_ready(home, engine) else f"{ready}/{len(pins)} files"
        lines.append(f"{label}: {state}")
    return lines


def _write_voice_catalog(home: Path) -> None:
    path = models_dir(home) / "phonon" / "voices.en.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in VOICE_ROWS:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_kokoro_english_voices(home: Path) -> None:
    blob = models_dir(home) / "kokoro" / "voices-v1.0.bin"
    packed = np.load(blob)
    english = sorted(name for name in packed.files if name.startswith(ENGLISH_KOKORO_PREFIXES))
    if "af_heart" not in english:
        raise DownloadError("af_heart is missing from voices-v1.0.bin")
    target = models_dir(home) / "kokoro" / "voices-en.npz"
    np.savez(target, **{name: packed[name] for name in english})


def ensure_models(
    home: Path,
    progress=None,
    cancel: threading.Event | None = None,
    *,
    force: bool = False,
) -> bool:
    """Download any missing or corrupt pinned file. Leaves a ready engine usable."""
    logger = get_logger()
    logger.info("checking models in %s", models_dir(home))
    downloaded = False
    for item in FILES:
        if cancel is not None and cancel.is_set():
            raise DownloadError("model download cancelled")
        dest = models_dir(home) / item.relpath
        if not force and file_ok(home, item):
            continue
        if force and dest.is_file():
            dest.unlink()
        part = dest.with_name(dest.name + ".part")
        if force and part.is_file():
            part.unlink()
        logger.info("downloading %s", item.relpath)
        downloaded = True
        try:
            download_verified(item.url, dest, item.sha256, progress, cancel)
        except Exception as exc:
            logger.exception("model download failed: %s", item.relpath)
            raise DownloadError(f"{item.relpath}: {exc}") from exc
    _write_voice_catalog(home)
    if (models_dir(home) / "kokoro" / "voices-v1.0.bin").is_file():
        _write_kokoro_english_voices(home)
    logger.info("models ready: %s", ", ".join(status_lines(home)))
    return downloaded


def import_model_folder(source: Path, home: Path) -> list[str]:
    """Copy pinned filenames found under ``source`` and verify their hashes."""
    found: dict[str, Path] = {}
    if source.is_file():
        found[source.name] = source
    else:
        for path in source.rglob("*"):
            if path.is_file():
                found.setdefault(path.name, path)
    copied: list[str] = []
    for item in FILES:
        candidate = found.get(Path(item.relpath).name)
        if candidate is None:
            continue
        digest = sha256_file(candidate)
        if digest != item.sha256:
            raise DownloadError(
                f"{candidate.name} hash {digest} does not match the pinned {item.relpath}"
            )
        dest = models_dir(home) / item.relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate, dest)
        copied.append(item.relpath)
    if not copied:
        raise DownloadError(f"no known model files in {source}")
    if any(name.startswith("phonon/") for name in copied):
        _write_voice_catalog(home)
    if (models_dir(home) / "kokoro" / "voices-v1.0.bin").is_file() and file_ok(
        home, next(item for item in FILES if item.relpath.endswith("voices-v1.0.bin"))
    ):
        _write_kokoro_english_voices(home)
    return copied
