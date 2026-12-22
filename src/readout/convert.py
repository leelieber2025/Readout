"""Turn documents into one MP3 per chapter."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path

import numpy as np

from readout.chapters import Chapter
from readout.chunker import split_for_speech
from readout.documents import NoExtractableText, chapters_from_path
from readout.logutil import get_logger
from readout.mp3encode import write_mp3, write_mp3_stream

_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_MANIFEST_NAME = ".readout-manifest.json"
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


class _ConversionCancelled(Exception):
    """Internal signal to abort streaming a chapter MP3 cleanly on cancel."""


def safe_title(title: str) -> str:
    cleaned = _UNSAFE.sub(" ", title)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned[:80].strip().rstrip(".")
    if not cleaned:
        return "Chapter"
    if cleaned.upper() in _WINDOWS_RESERVED:
        return f"_{cleaned}"
    return cleaned


def output_dir_for(source: Path, parent: Path | None = None) -> Path:
    base = Path(parent) if parent is not None else source.parent
    stem = safe_title(source.stem)
    return base / f"{stem} (audio)"


def _source_key(source: Path) -> str:
    try:
        resolved = source.resolve()
    except OSError:
        resolved = source
    return os.path.normpath(str(resolved)).replace("\\", "/").casefold()


def _read_manifest(folder: Path) -> dict | None:
    manifest_path = folder / _MANIFEST_NAME
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _write_manifest(folder: Path, source: Path, files: list[str]) -> None:
    payload = json.dumps({"source": _source_key(source), "files": list(files)}, indent=2) + "\n"
    fd, raw_tmp = tempfile.mkstemp(dir=folder, prefix=".manifest.", suffix=".tmp")
    tmp = Path(raw_tmp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, folder / _MANIFEST_NAME)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _dir_available_for(candidate: Path, source_key: str, used: set[str]) -> bool:
    key = str(candidate).casefold()
    if key in used:
        return False
    if not candidate.exists():
        return True
    manifest = _read_manifest(candidate)
    if manifest is None:
        return False
    return str(manifest.get("source") or "").casefold() == source_key


def plan_output_dirs(sources: list[Path], parent: Path | None = None) -> dict[Path, Path]:
    """Assign collision-free, order-independent output directories across batches."""
    assigned: dict[Path, Path] = {}
    used: set[str] = set()
    # Sort by normalized source key so directory assignment is independent of input order.
    ordered = sorted(sources, key=lambda p: (_source_key(p), str(p)))
    for source in ordered:
        base = Path(parent) if parent is not None else source.parent
        stem = safe_title(source.stem)
        skey = _source_key(source)
        candidates: list[Path] = [base / f"{stem} (audio)"]
        ext = source.suffix.lstrip(".").lower()
        if ext:
            candidates.append(base / f"{stem} ({ext}) (audio)")
        chosen: Path | None = None
        for cand in candidates:
            if _dir_available_for(cand, skey, used):
                chosen = cand
                break
        counter = 2
        while chosen is None:
            cand = base / f"{stem} (audio) ({counter})"
            if _dir_available_for(cand, skey, used):
                chosen = cand
            counter += 1
        used.add(str(chosen).casefold())
        assigned[source] = chosen
    return {source: assigned[source] for source in sources}


def default_output_parent(saved: str | None, sources: list[Path]) -> Path:
    """Last folder the user picked, or the first source file's folder."""
    text = (saved or "").strip()
    if text and Path(text).is_dir():
        return Path(text)
    if sources:
        return Path(sources[0]).parent
    return Path.cwd()


def parse_convert_invocation(argv: list[str]) -> tuple[list[str], str | None, bool] | None:
    """Return ``(files, out_dir, interactive)`` for convert or drag-and-drop.

    ``interactive`` is true when the arguments are dropped files and the
    folder picker should be shown. ``None`` means this is not a conversion.
    """
    if not argv:
        return None
    if argv[0] == "convert":
        files: list[str] = []
        out: str | None = None
        index = 1
        while index < len(argv):
            item = argv[index]
            if item == "--out":
                if index + 1 >= len(argv) or not argv[index + 1].strip():
                    raise ValueError("convert --out needs a folder")
                out = argv[index + 1]
                index += 2
                continue
            if item.startswith("--out="):
                value = item.split("=", 1)[1].strip()
                if not value:
                    raise ValueError("convert --out needs a folder")
                out = value
                index += 1
                continue
            if item.startswith("-"):
                raise ValueError(f"unknown convert option: {item}")
            files.append(item)
            index += 1
        return files, out, False
    if all(not item.startswith("-") and Path(item).is_file() for item in argv):
        return list(argv), None, True
    return None


def chapter_path(folder: Path, index: int, title: str, total: int = 0) -> Path:
    width = max(2, len(str(max(index, total))))
    return folder / f"{index:0{width}d} - {safe_title(title)}.mp3"


def _fallback_output_dir(folder: Path) -> Path:
    counter = 2
    while True:
        candidate = folder.parent / f"{folder.name} ({counter})"
        if not candidate.exists():
            return candidate
        counter += 1


def _partial_output_dir(folder: Path) -> Path:
    candidate = folder.parent / f"{folder.name} (partial)"
    if not candidate.exists():
        return candidate
    counter = 2
    while True:
        candidate = folder.parent / f"{folder.name} (partial {counter})"
        if not candidate.exists():
            return candidate
        counter += 1


def _commit_to_fresh_folder(folder: Path, source: Path, staged_files: list[Path]) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    final_mp3s: list[Path] = []
    for staged in staged_files:
        dest = folder / staged.name
        os.replace(staged, dest)
        if dest.suffix.lower() == ".mp3":
            final_mp3s.append(dest)
    _write_manifest(folder, source, [item.name for item in staged_files])
    return final_mp3s


def _commit_staged_outputs(
    stage: Path,
    folder: Path,
    source: Path,
    staged_files: list[Path],
    *,
    partial: bool = False,
) -> list[Path]:
    logger = get_logger()
    folder.mkdir(parents=True, exist_ok=True)
    old_manifest = _read_manifest(folder)
    old_files = set(old_manifest.get("files") or []) if old_manifest else set()
    new_names = {item.name for item in staged_files}
    backup = stage / ".backup"
    backup.mkdir(exist_ok=True)
    moved_out: list[tuple[Path, Path]] = []
    moved_in: list[tuple[Path, Path]] = []

    def _rollback() -> None:
        for dest, orig_staged in reversed(moved_in):
            try:
                os.replace(dest, orig_staged)
            except OSError:
                logger.exception("rollback of staged file failed: %s", dest)
        for dest, bkp in reversed(moved_out):
            try:
                os.replace(bkp, dest)
            except OSError:
                logger.exception("rollback of backup file failed: %s", dest)

    try:
        # Phase 1: move existing targets into backup so locked files fail before any replacement.
        for staged in staged_files:
            dest = folder / staged.name
            if dest.exists():
                bkp = backup / staged.name
                os.replace(dest, bkp)
                moved_out.append((dest, bkp))
        # Phase 2: move newly rendered files into place.
        final_mp3s: list[Path] = []
        for staged in staged_files:
            dest = folder / staged.name
            os.replace(staged, dest)
            moved_in.append((dest, staged))
            if dest.suffix.lower() == ".mp3":
                final_mp3s.append(dest)
    except OSError as exc:
        logger.warning(
            "could not replace files in %s (%s); rolling back and saving new audio to a fresh folder",
            folder,
            exc,
        )
        _rollback()
        fallback = _fallback_output_dir(folder)
        return _commit_to_fresh_folder(fallback, source, staged_files)

    if not partial:
        for stale_name in old_files - new_names:
            stale_path = folder / stale_name
            if stale_path.parent == folder:
                try:
                    stale_path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("could not remove stale file %s: %s", stale_path, exc)
    manifest_files = sorted(old_files | new_names) if partial else [item.name for item in staged_files]
    _write_manifest(folder, source, manifest_files)
    return final_mp3s


def convert_document(
    path: Path,
    engine,
    voice: str,
    speed: float,
    *,
    clean_pdf: bool = True,
    cancel: threading.Event | None = None,
    progress=None,
    output_parent: Path | None = None,
    output_dir: Path | None = None,
    merge: bool = False,
    max_chars: int | None = None,
) -> list[Path]:
    """Synthesize ``path`` into MP3 file(s) under ``output_parent`` (or ``output_dir``)."""
    logger = get_logger()
    if cancel is not None and cancel.is_set():
        logger.info("conversion cancelled before start: %s", path.name)
        return []
    chapters = chapters_from_path(path, clean_pdf=clean_pdf)
    chapters = [chapter for chapter in chapters if chapter.text.strip()]
    if not chapters:
        raise NoExtractableText("no extractable text (OCR not supported)")
    if max_chars is None:
        max_chars = 480 if getattr(engine, "id", "") == "kokoro" else 320
    folder = (
        Path(output_dir)
        if output_dir is not None
        else plan_output_dirs([path], output_parent)[path]
    )
    folder.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=folder.parent, prefix=f".{folder.name}.tmp."))
    total = len(chapters)
    try:
        if merge:
            staged_dest = stage / f"{safe_title(path.stem)}.mp3"
            try:
                wrote = write_mp3_stream(
                    staged_dest,
                    _iter_merged_chunks(
                        path, chapters, engine, voice, speed, cancel, progress, max_chars
                    ),
                    title=path.stem,
                    album=path.stem,
                    track=1,
                    total=1,
                )
            except _ConversionCancelled:
                logger.info("conversion cancelled mid-book: %s", path.name)
                return []
            if not wrote or (cancel is not None and cancel.is_set()):
                return []
            committed = _commit_staged_outputs(stage, folder, path, [staged_dest])
            logger.info("wrote merged %s", committed[0])
            return committed

        staged_mp3s: list[Path] = []
        cancelled = False
        for index, chapter in enumerate(chapters, start=1):
            if cancel is not None and cancel.is_set():
                logger.info("conversion cancelled: %s", path.name)
                cancelled = True
                break
            if progress:
                progress(path.name, index, total, chapter.title)
            destination = chapter_path(stage, index, chapter.title, total=total)
            try:
                wrote = write_mp3_stream(
                    destination,
                    _iter_chapter_chunks(engine, chapter, voice, speed, cancel, max_chars=max_chars),
                    title=chapter.title,
                    album=path.stem,
                    track=index,
                    total=total,
                )
            except _ConversionCancelled:
                logger.info("conversion cancelled mid-chapter: %s", path.name)
                cancelled = True
                break
            if not wrote:
                continue
            staged_mp3s.append(destination)
        if not staged_mp3s:
            return []
        staged_all = list(staged_mp3s)
        if len(staged_mp3s) > 1:
            staged_all.append(_write_playlist(stage, staged_mp3s))
        target_folder = folder
        if cancelled and folder.exists() and any(folder.glob("*.mp3")):
            # Preserve an existing complete conversion untouched by saving partial
            # cancelled outputs into a separate folder.
            target_folder = _partial_output_dir(folder)
            logger.info("saving partial cancelled output to %s", target_folder)
            committed = _commit_to_fresh_folder(target_folder, path, staged_all)
        else:
            committed = _commit_staged_outputs(stage, target_folder, path, staged_all, partial=cancelled)
        for item in committed:
            logger.info("wrote %s", item)
        return committed
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _write_playlist(folder: Path, files: list[Path]) -> Path:
    playlist = folder / "playlist.m3u8"
    lines = ["#EXTM3U"]
    for item in files:
        lines.append(item.name)
    playlist.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return playlist


def _iter_merged_chunks(path: Path, chapters: list[Chapter], engine, voice: str, speed: float, cancel, progress, max_chars: int):
    total = len(chapters)
    silence = np.zeros(int(24000 * 0.6), dtype=np.float32)
    for index, chapter in enumerate(chapters, start=1):
        if cancel is not None and cancel.is_set():
            raise _ConversionCancelled()
        if progress:
            progress(path.name, index, total, chapter.title)
        if index > 1:
            yield silence, 24000
        yield from _iter_chapter_chunks(engine, chapter, voice, speed, cancel, max_chars=max_chars)


def _iter_chapter_chunks(engine, chapter: Chapter, voice: str, speed: float, cancel, *, max_chars: int = 320):
    stop = cancel or threading.Event()
    for sentence in split_for_speech(chapter.text, max_chars=max_chars, max_total=None, clean_pdf=False):
        if stop.is_set():
            raise _ConversionCancelled()
        for audio in engine.synthesize(sentence, voice, speed, stop):
            if stop.is_set():
                raise _ConversionCancelled()
            samples = np.asarray(audio.samples, dtype=np.float32).reshape(-1)
            if samples.size:
                yield samples, int(audio.sample_rate)
    if stop.is_set():
        raise _ConversionCancelled()


def _speak_chapter(engine, chapter: Chapter, voice: str, speed: float, cancel) -> tuple[np.ndarray, int]:
    pieces: list[np.ndarray] = []
    rate = 24000
    try:
        for samples, sample_rate in _iter_chapter_chunks(engine, chapter, voice, speed, cancel):
            pieces.append(samples)
            rate = sample_rate
    except _ConversionCancelled:
        pass
    if not pieces:
        return np.zeros(0, dtype=np.float32), rate
    return np.concatenate(pieces), rate
