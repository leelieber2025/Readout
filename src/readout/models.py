"""Download, verify, and import Phonon, Kokoro, and Kitten weights into models/."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
from pathlib import Path

import numpy as np

from readout.fetch import DownloadError, download_verified, sha256_file
from readout.logutil import get_logger
from readout.model_pins import (
    FILES,
    OPTIONAL_ENGINES,
    PUBLIC_ENGINES,
    VOICE_CATALOG_COUNT,
    VOICE_CATALOG_RELPATH,
    VOICE_CATALOG_SHA256,
    VOICE_CATALOG_SIZE,
    VOICES_JSONL_RELPATH,
    VOICES_JSONL_SHA256,
    VOICES_JSONL_SIZE,
    PinnedFile,
    engine_notice,
)

ENGLISH_KOKORO_PREFIXES = ("af_", "am_", "bf_", "bm_")
_ENGINE_ORDER = {
    "phonon": 0,
    "kitten": 1,
    "phonon13": 2,
    "phonon40": 3,
    "kokoro": 4,
}
_PHONON_ENGINES = ("phonon", "phonon13", "phonon40")
_HASH_CACHE_LOCK = threading.Lock()


def _hash_cache_path(home: Path) -> Path:
    return home / "cache" / "model_hashes.json"


def _load_hash_cache(home: Path) -> dict[str, dict]:
    cache_file = _hash_cache_path(home)
    if not cache_file.is_file():
        return {}
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_hash_cache(home: Path, data: dict[str, dict]) -> None:
    cache_file = _hash_cache_path(home)
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        fd, raw_tmp = tempfile.mkstemp(dir=cache_file.parent, prefix=".hashes.", suffix=".tmp")
        tmp = Path(raw_tmp)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(data, indent=2) + "\n")
                handle.flush()
            os.replace(tmp, cache_file)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    except OSError:
        pass


def _verified_file(
    home: Path,
    relpath: str,
    path: Path,
    expected_size: int,
    expected_sha256: str,
    *,
    use_cache: bool = True,
) -> bool:
    if not path.is_file():
        return False
    try:
        st = path.stat()
    except OSError:
        return False
    if st.st_size != expected_size:
        return False
    expected = expected_sha256.lower()
    if not expected:
        return True
    if use_cache:
        with _HASH_CACHE_LOCK:
            entry = _load_hash_cache(home).get(relpath)
            if (
                isinstance(entry, dict)
                and entry.get("size") == st.st_size
                and entry.get("mtime_ns") == st.st_mtime_ns
                and entry.get("sha256") == expected
            ):
                return True
    digest = sha256_file(path)
    if digest == expected:
        with _HASH_CACHE_LOCK:
            cache = _load_hash_cache(home)
            cache[relpath] = {
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha256": digest,
            }
            _save_hash_cache(home, cache)
        return True
    with _HASH_CACHE_LOCK:
        cache = _load_hash_cache(home)
        if relpath in cache:
            cache.pop(relpath, None)
            _save_hash_cache(home, cache)
    return False


def models_dir(home: Path) -> Path:
    return home / "models"


def download_order(files: tuple[PinnedFile, ...] | list[PinnedFile] | None = None) -> list[PinnedFile]:
    """Phonon files first, then Kokoro, Kitten, and optional Phonon variants."""
    items = list(FILES if files is None else files)
    return sorted(items, key=lambda item: _ENGINE_ORDER.get(item.engine, 99))


def _pins(engine: str | None = None) -> list[PinnedFile]:
    ordered = download_order()
    if engine is None:
        return ordered
    return [item for item in ordered if item.engine == engine]


def _phonon_voice_pins() -> list[PinnedFile]:
    """Shared public Phonon voice files under ``phonon/voices*``."""
    return [
        item
        for item in download_order()
        if item.engine == "phonon"
        and (item.relpath == VOICES_JSONL_RELPATH or item.relpath.startswith("phonon/voices/"))
    ]


def file_ok(home: Path, item: PinnedFile, *, use_cache: bool = True) -> bool:
    path = models_dir(home) / item.relpath
    return _verified_file(home, item.relpath, path, item.size, item.sha256, use_cache=use_cache)


def catalog_path(home: Path) -> Path:
    return models_dir(home) / VOICE_CATALOG_RELPATH


def catalog_ok(home: Path, *, use_cache: bool = True) -> bool:
    path = catalog_path(home)
    return _verified_file(
        home,
        VOICE_CATALOG_RELPATH,
        path,
        VOICE_CATALOG_SIZE,
        VOICE_CATALOG_SHA256,
        use_cache=use_cache,
    )


def phonon_voices_ready(home: Path) -> bool:
    """True when the shared public Phonon English voice catalog and embeddings are ready."""
    return catalog_ok(home) and all(file_ok(home, item) for item in _phonon_voice_pins())


def engine_weights_ready(home: Path, engine: str) -> bool:
    """True when the engine's own pinned model files are present and verified."""
    root = models_dir(home)
    if engine in {"phonon", "phonon13", "phonon40"}:
        return (root / engine / "model.q8.gguf").is_file() and all(
            file_ok(home, item) for item in _pins(engine)
        )
    if engine == "kokoro":
        return (root / "kokoro" / "kokoro-v1.0.onnx").is_file() and (
            root / "kokoro" / "voices-en.npz"
        ).is_file() and all(file_ok(home, item) for item in _pins("kokoro"))
    if engine == "kitten":
        return (
            (root / "kitten" / "kitten_tts_2_mini.onnx").is_file()
            and (root / "kitten" / "voices_en.npz").is_file()
            and (root / "kitten" / "vocab.json").is_file()
            and all(file_ok(home, item) for item in _pins("kitten"))
        )
    return False


def engine_ready(home: Path, engine: str) -> bool:
    if engine == "phonon":
        return catalog_ok(home) and engine_weights_ready(home, "phonon")
    if engine in {"phonon13", "phonon40"}:
        return engine_weights_ready(home, engine) and phonon_voices_ready(home)
    if engine in {"kokoro", "kitten"}:
        return engine_weights_ready(home, engine)
    return False


def status_lines(home: Path) -> list[str]:
    lines = []
    entries = (
        ("phonon", "Phonon 31M"),
        ("kokoro", "Kokoro 82M fp32"),
        ("kitten", "Kitten TTS 2 Mini"),
        ("phonon13", "Phonon 13.3M (CC BY-NC)"),
        ("phonon40", "Phonon 40M (CC BY-NC)"),
    )
    for engine, label in entries:
        pins = _pins(engine)
        ready = sum(1 for item in pins if file_ok(home, item))
        ok = engine_ready(home, engine)
        if ok:
            state = "ready"
        elif engine in {"phonon13", "phonon40"} and engine_weights_ready(home, engine):
            state = "voices missing"
        elif ready == 0:
            state = "not downloaded (optional)" if engine in OPTIONAL_ENGINES else "not downloaded"
        else:
            state = f"{ready}/{len(pins)} files"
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
    with np.load(blob) as packed:
        english = sorted(name for name in packed.files if name.startswith(ENGLISH_KOKORO_PREFIXES))
        if "af_heart" not in english:
            raise DownloadError("af_heart is missing from voices-v1.0.bin")
        arrays = {name: packed[name] for name in english}
    target = models_dir(home) / "kokoro" / "voices-en.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    tmp = Path(raw_tmp)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_copy(src: Path, dest: Path) -> None:
    if dest.exists() and src.resolve() == dest.resolve():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp = Path(raw_tmp)
    try:
        with src.open("rb") as reader, os.fdopen(fd, "wb") as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _format_failures(failures: list[tuple[str, BaseException]]) -> str:
    detail = "; ".join(f"{name}: {exc}" for name, exc in failures)
    return f"model files failed ({len(failures)}): {detail}"


def ensure_models(
    home: Path,
    progress=None,
    cancel: threading.Event | None = None,
    *,
    force: bool = False,
    engines: tuple[str, ...] | list[str] | None = None,
) -> bool:
    """Download missing or corrupt pinned files. A good file is left in place.

    ``force`` is the tray's Re-download / repair action. It bypasses the hash
    cache and retries only files that are missing or fail their size and SHA-256
    check. When ``engines`` is given, only files for those engine(s) are checked
    or downloaded (on-demand download).
    """
    logger = get_logger()
    # Default download covers public engines only; non-commercial / gated engines
    # (phonon13, phonon40) are only downloaded when explicitly requested.
    target_engines = set(engines) if engines is not None else set(PUBLIC_ENGINES)
    use_cache = not force
    logger.info(
        "checking models in %s (repair=%s engines=%s)",
        models_dir(home),
        force,
        sorted(target_engines),
    )
    items: list[PinnedFile] = [
        item for item in download_order() if item.engine in target_engines
    ]
    # Optional Phonon variants share the public English voice catalog under models/phonon/.
    need_phonon_voices = bool(target_engines & set(_PHONON_ENGINES))
    if need_phonon_voices and "phonon" not in target_engines:
        items.extend(_phonon_voice_pins())
    downloaded = False
    failures: list[tuple[str, BaseException]] = []
    cancelled = False
    for item in items:
        if cancel is not None and cancel.is_set():
            cancelled = True
            break
        if file_ok(home, item, use_cache=use_cache):
            continue
        dest = models_dir(home) / item.relpath
        logger.info("downloading %s", item.relpath)
        downloaded = True
        try:
            notice = engine_notice(item.engine)
            gated = bool(notice and notice.gated)
            if item.sha256 and not gated:
                download_verified(item.url, dest, item.sha256, progress, cancel)
            else:
                download_verified(
                    item.url,
                    dest,
                    item.sha256,
                    progress,
                    cancel,
                    expected_size=item.size,
                    send_auth=gated,
                )
            # Prime hash cache after verified download.
            file_ok(home, item, use_cache=False)
        except Exception as exc:
            if cancel is not None and cancel.is_set():
                cancelled = True
                break
            logger.exception("model download failed: %s", item.relpath)
            notice = engine_notice(item.engine)
            if notice is not None and "access denied" in str(exc).lower():
                failures.append((item.relpath, DownloadError(f"{exc} ({notice.repo_url})")))
            else:
                failures.append((item.relpath, exc))
    if cancelled:
        raise DownloadError("model download cancelled")
    if need_phonon_voices:
        catalog_error = refresh_english_voice_catalog(home)
        if catalog_error:
            failures.append((VOICE_CATALOG_RELPATH, DownloadError(catalog_error)))
    if "kokoro" in target_engines:
        bin_pin = next((item for item in FILES if item.relpath.endswith("voices-v1.0.bin")), None)
        voices_npz = models_dir(home) / "kokoro" / "voices-en.npz"
        if bin_pin is not None and file_ok(home, bin_pin, use_cache=use_cache) and (
            force or downloaded or not voices_npz.is_file()
        ):
            try:
                _write_kokoro_english_voices(home)
            except Exception as exc:
                logger.exception("could not build Kokoro English voices")
                failures.append((bin_pin.relpath, exc))
    if failures:
        message = _format_failures(failures)
        logger.error(message)
        raise DownloadError(message)
    logger.info("models ready: %s", ", ".join(status_lines(home)))
    return downloaded


def import_model_folder(source: Path, home: Path) -> list[str]:
    """Copy pinned filenames found under ``source`` and verify their hashes."""
    found: dict[str, list[Path]] = {}
    if source.is_file():
        found[source.name] = [source]
    else:
        for path in source.rglob("*"):
            if path.is_file():
                found.setdefault(path.name, []).append(path)
    ordered_pins = download_order()
    pins_by_name: dict[str, list[PinnedFile]] = {}
    for item in ordered_pins:
        pins_by_name.setdefault(Path(item.relpath).name, []).append(item)

    copied: list[str] = []
    matched_dirs: dict[str, set[Path]] = {}
    digest_cache: dict[Path, str] = {}

    def _digest(path: Path) -> str:
        if path not in digest_cache:
            digest_cache[path] = sha256_file(path)
        return digest_cache[path]

    # First pass: files with a pinned SHA-256 (identifies which engine folder each file belongs to).
    for item in ordered_pins:
        if not item.sha256:
            continue
        name = Path(item.relpath).name
        candidates = found.get(name, [])
        if not candidates:
            continue
        preferred = source / item.relpath
        ordered = [preferred] + [c for c in candidates if c != preferred] if preferred.is_file() else candidates
        matched: Path | None = None
        last_digest = ""
        for candidate in ordered:
            digest = _digest(candidate)
            last_digest = digest
            if digest == item.sha256:
                matched = candidate
                break
        if matched is None:
            # If the filename is shared across multiple engines (e.g. model.q8.gguf,
            # config.json, tokenizer.json), only error if no engine pin matches it.
            shared = len(pins_by_name.get(name, ())) > 1
            if not shared and (len(candidates) == 1 and source.is_file() or name != "config.json"):
                raise DownloadError(
                    f"{candidates[0].name} hash {last_digest} does not match the pinned {item.relpath}"
                )
            continue
        dest = models_dir(home) / item.relpath
        _atomic_copy(matched, dest)
        copied.append(item.relpath)
        matched_dirs.setdefault(item.engine, set()).add(matched.parent)

    # Second pass: optional non-LFS files pinned by exact byte size (e.g. phonon13/40 config.json).
    for item in ordered_pins:
        if item.sha256:
            continue
        name = Path(item.relpath).name
        candidates = found.get(name, [])
        if not candidates:
            continue
        preferred = source / item.relpath
        engine_dirs = matched_dirs.get(item.engine, set())
        ordered = []
        if preferred.is_file():
            ordered.append(preferred)
        ordered.extend(c for c in candidates if c not in ordered and c.parent in engine_dirs)
        ordered.extend(c for c in candidates if c not in ordered)
        for candidate in ordered:
            if candidate.stat().st_size == item.size:
                # Avoid copying another engine's config.json/tokenizer.json unless its directory
                # matches or the file is explicitly placed under <engine>/.
                if engine_dirs and candidate.parent not in engine_dirs and candidate != preferred:
                    continue
                if not engine_dirs and candidate != preferred:
                    continue
                dest = models_dir(home) / item.relpath
                _atomic_copy(candidate, dest)
                copied.append(item.relpath)
                break

    for catalog in found.get("voices.en.jsonl", []):
        digest = _digest(catalog)
        if catalog.stat().st_size == VOICE_CATALOG_SIZE and digest == VOICE_CATALOG_SHA256:
            _atomic_copy(catalog, catalog_path(home))
            copied.append(VOICE_CATALOG_RELPATH)
            break
    else:
        if found.get("voices.en.jsonl") and not copied:
            raise DownloadError("voices.en.jsonl hash does not match the English catalog")
    if not copied:
        # Surface a clear hash mismatch error when the user passed a known shared filename
        # whose hash didn't match any engine (e.g. corrupt model.q8.gguf).
        for name, candidates in found.items():
            if name in pins_by_name and name != "config.json":
                raise DownloadError(
                    f"{candidates[0].name} hash {_digest(candidates[0])} does not match any pinned {name}"
                )
        raise DownloadError(f"no known model files in {source}")
    catalog_err = refresh_english_voice_catalog(home)
    if catalog_err and not catalog_ok(home):
        get_logger().warning("voice catalog refresh during import: %s", catalog_err)
    bin_pin = next((item for item in FILES if item.relpath.endswith("voices-v1.0.bin")), None)
    if bin_pin is not None and file_ok(home, bin_pin):
        _write_kokoro_english_voices(home)
    return copied
