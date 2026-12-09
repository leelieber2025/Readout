"""Download, verify, and import Phonon and Kokoro weights into models/."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from pathlib import Path

import numpy as np

from readout.fetch import DownloadError, download_verified, sha256_file
from readout.logutil import get_logger
from readout.model_pins import (
    FILES,
    VOICE_CATALOG_COUNT,
    VOICE_CATALOG_RELPATH,
    VOICE_CATALOG_SHA256,
    VOICE_CATALOG_SIZE,
    VOICES_JSONL_RELPATH,
    VOICES_JSONL_SHA256,
    VOICES_JSONL_SIZE,
    PinnedFile,
)

ENGLISH_KOKORO_PREFIXES = ("af_", "am_", "bf_", "bm_")


def models_dir(home: Path) -> Path:
    return home / "models"


def download_order(files: tuple[PinnedFile, ...] | list[PinnedFile] | None = None) -> list[PinnedFile]:
    """Phonon files first, then Kokoro. Order within an engine stays as pinned."""
    items = list(FILES if files is None else files)
    return sorted(items, key=lambda item: 0 if item.engine == "phonon" else 1)


def _pins(engine: str | None = None) -> list[PinnedFile]:
    ordered = download_order()
    if engine is None:
        return ordered
    return [item for item in ordered if item.engine == engine]


def file_ok(home: Path, item: PinnedFile) -> bool:
    path = models_dir(home) / item.relpath
    if not path.is_file() or path.stat().st_size != item.size:
        return False
    return sha256_file(path) == item.sha256


def catalog_path(home: Path) -> Path:
    return models_dir(home) / VOICE_CATALOG_RELPATH


def catalog_ok(home: Path) -> bool:
    path = catalog_path(home)
    if not path.is_file() or path.stat().st_size != VOICE_CATALOG_SIZE:
        return False
    return sha256_file(path) == VOICE_CATALOG_SHA256


def engine_ready(home: Path, engine: str) -> bool:
    root = models_dir(home)
    if engine == "phonon":
        return catalog_ok(home) and (root / "phonon" / "model.q8.gguf").is_file() and all(
            file_ok(home, item) for item in _pins("phonon")
        )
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


def english_voice_catalog_bytes(source: bytes) -> bytes:
    """English rows of a phonon ``voices.jsonl``, in file order, original fields kept.

    This is how the 1.1.0 bundle built ``voices.en.jsonl``: keep ``language == en``
    and write each object back with the same key order. That file is 12,934 bytes
    and lists the 37 pinned ``voices/*.safetensors``.
    """
    lines: list[str] = []
    for line in source.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("language") != "en":
            continue
        lines.append(json.dumps(row, ensure_ascii=False))
    return ("\n".join(lines) + "\n").encode("utf-8")


def derive_english_voice_catalog(source: bytes) -> bytes:
    """Filter a verified ``voices.jsonl`` into the pinned English catalog."""
    digest = hashlib.sha256(source).hexdigest()
    if digest != VOICES_JSONL_SHA256 or len(source) != VOICES_JSONL_SIZE:
        raise DownloadError(
            f"voices.jsonl hash {digest} ({len(source)} bytes) does not match the pinned source"
        )
    derived = english_voice_catalog_bytes(source)
    derived_digest = hashlib.sha256(derived).hexdigest()
    rows = [json.loads(line) for line in derived.decode("utf-8").splitlines() if line.strip()]
    if (
        derived_digest != VOICE_CATALOG_SHA256
        or len(derived) != VOICE_CATALOG_SIZE
        or len(rows) != VOICE_CATALOG_COUNT
    ):
        raise DownloadError(
            "derived voices.en.jsonl does not match the 1.1.0 English catalog "
            f"({len(derived)} bytes, {len(rows)} voices, {derived_digest})"
        )
    return derived


def refresh_english_voice_catalog(home: Path) -> str | None:
    """Write ``voices.en.jsonl`` when the pinned source is present. None means ok."""
    if catalog_ok(home):
        return None
    pin = next((item for item in FILES if item.relpath == VOICES_JSONL_RELPATH), None)
    if pin is None or not file_ok(home, pin):
        return "pinned voices.jsonl is missing or failed verification"
    source = models_dir(home) / VOICES_JSONL_RELPATH
    try:
        derived = derive_english_voice_catalog(source.read_bytes())
    except DownloadError as exc:
        return str(exc)
    path = catalog_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(derived)
    os.replace(temporary, path)
    if not catalog_ok(home):
        return "wrote a catalog that does not match the expected hash"
    get_logger().info("wrote %s (%s bytes, %s voices)", VOICE_CATALOG_RELPATH, len(derived), VOICE_CATALOG_COUNT)
    return None


def _write_kokoro_english_voices(home: Path) -> None:
    blob = models_dir(home) / "kokoro" / "voices-v1.0.bin"
    packed = np.load(blob)
    english = sorted(name for name in packed.files if name.startswith(ENGLISH_KOKORO_PREFIXES))
    if "af_heart" not in english:
        raise DownloadError("af_heart is missing from voices-v1.0.bin")
    target = models_dir(home) / "kokoro" / "voices-en.npz"
    np.savez(target, **{name: packed[name] for name in english})


def _format_failures(failures: list[tuple[str, BaseException]]) -> str:
    detail = "; ".join(f"{name}: {exc}" for name, exc in failures)
    return f"model files failed ({len(failures)}): {detail}"


def ensure_models(
    home: Path,
    progress=None,
    cancel: threading.Event | None = None,
    *,
    force: bool = False,
) -> bool:
    """Download missing or corrupt pinned files. A good file is left in place.

    ``force`` is the tray's Re-download / repair action. It retries only files
    that are missing or fail their size and SHA-256 check. One failure does not
    skip the remaining files; every failure is reported together. Phonon is
    fetched before Kokoro. A verified engine stays usable when the other fails.
    """
    logger = get_logger()
    logger.info("checking models in %s (repair=%s)", models_dir(home), force)
    downloaded = False
    failures: list[tuple[str, BaseException]] = []
    cancelled = False
    for item in download_order():
        if cancel is not None and cancel.is_set():
            cancelled = True
            break
        if file_ok(home, item):
            continue
        dest = models_dir(home) / item.relpath
        logger.info("downloading %s", item.relpath)
        downloaded = True
        try:
            download_verified(item.url, dest, item.sha256, progress, cancel)
        except Exception as exc:
            if cancel is not None and cancel.is_set():
                cancelled = True
                break
            logger.exception("model download failed: %s", item.relpath)
            failures.append((item.relpath, exc))
    catalog_error = refresh_english_voice_catalog(home)
    if catalog_error:
        failures.append((VOICE_CATALOG_RELPATH, DownloadError(catalog_error)))
    bin_pin = next((item for item in FILES if item.relpath.endswith("voices-v1.0.bin")), None)
    if bin_pin is not None and file_ok(home, bin_pin):
        try:
            _write_kokoro_english_voices(home)
        except Exception as exc:
            logger.exception("could not build Kokoro English voices")
            failures.append((bin_pin.relpath, exc))
    if cancelled:
        raise DownloadError("model download cancelled")
    if failures:
        message = _format_failures(failures)
        logger.error(message)
        raise DownloadError(message)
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
    for item in download_order():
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
    catalog = found.get("voices.en.jsonl")
    if catalog is not None and catalog.stat().st_size == VOICE_CATALOG_SIZE:
        digest = sha256_file(catalog)
        if digest == VOICE_CATALOG_SHA256:
            dest = catalog_path(home)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(catalog, dest)
            copied.append(VOICE_CATALOG_RELPATH)
        else:
            raise DownloadError(
                f"voices.en.jsonl hash {digest} does not match the English catalog"
            )
    if not copied:
        raise DownloadError(f"no known model files in {source}")
    refresh_english_voice_catalog(home)
    bin_pin = next((item for item in FILES if item.relpath.endswith("voices-v1.0.bin")), None)
    if bin_pin is not None and file_ok(home, bin_pin):
        _write_kokoro_english_voices(home)
    return copied
