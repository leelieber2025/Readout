"""Turn documents into one MP3 per chapter."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from readout.chapters import Chapter
from readout.chunker import split_for_speech
from readout.config import ENGINES, SPEED_MAX, SPEED_MIN
from readout.documents import NoExtractableText, chapters_from_path
from readout.logutil import get_logger
from readout.mp3encode import join_mp3, retag_mp3, write_mp3, write_mp3_stream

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


class ConversionIncomplete(RuntimeError):
    """Some chapters failed. The finished ones are saved and listed in ``written``."""

    def __init__(self, written: list[Path], failures: list[tuple[str, Exception]], total: int) -> None:
        self.written = written
        self.failures = failures
        title, reason = failures[0]
        self.folder = written[0].parent if written else None
        super().__init__(
            f"{len(written)} of {total} chapters saved; \"{title}\" failed: {reason}. "
            "Convert the document again to finish the rest"
        )


# Raise this when the audio made from the same text and settings changes.
_AUDIO_VERSION = 2
# Give up on a document after this many chapters fail in a row.
_MAX_CONSECUTIVE_FAILURES = 3


def _chapter_key(chapter: Chapter, engine, voice: str, speed: float, max_chars: int) -> str:
    """Identify a chapter's audio by its text and every setting that changes the sound."""
    name = str(getattr(engine, "id", "") or type(engine).__name__)
    payload = json.dumps([_AUDIO_VERSION, name, voice, float(speed), int(max_chars), chapter.text])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _incomplete_chapters(folder: Path, source: Path) -> dict[str, str]:
    """``{file name: chapter key}`` when ``folder`` holds an unfinished conversion of ``source``."""
    manifest = _read_manifest(folder)
    if manifest is None or manifest.get("complete") is not False:
        return {}
    if str(manifest.get("source") or "").casefold() != _source_key(source):
        return {}
    chapters = manifest.get("chapters")
    if not isinstance(chapters, dict):
        return {}
    return {
        name: key
        for name, key in chapters.items()
        if isinstance(key, str) and Path(name).name == name and (folder / name).is_file()
    }


def _partial_dirs(folder: Path) -> list[Path]:
    prefix = f"{folder.name} (partial"
    try:
        return sorted(item for item in folder.parent.iterdir() if item.name.startswith(prefix) and item.is_dir())
    except OSError:
        return []


def _finished_chapters(folder: Path, source: Path) -> dict[str, Path]:
    """Chapter audio left by earlier runs that were cancelled or failed, by chapter key."""
    found: dict[str, Path] = {}
    for candidate in [folder, *_partial_dirs(folder)]:
        for name, key in _incomplete_chapters(candidate, source).items():
            found.setdefault(key, candidate / name)
    return found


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


def _write_manifest(
    folder: Path,
    source: Path,
    files: list[str],
    chapters: dict[str, str] | None = None,
    complete: bool = True,
) -> None:
    data = {
        "source": _source_key(source),
        "files": list(files),
        "complete": complete,
        "chapters": dict(chapters or {}),
    }
    payload = json.dumps(data, indent=2) + "\n"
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


@dataclass
class ConvertOptions:
    """``convert`` flags. ``None`` means use config.json."""

    engine: str | None = None
    voice: str | None = None
    speed: float | None = None
    merge: bool | None = None


def split_convert_options(argv: list[str]) -> tuple[list[str], ConvertOptions]:
    """Take ``--engine``, ``--voice``, ``--speed``, and ``--merge`` out of a ``convert`` command."""
    options = ConvertOptions()
    if not argv or argv[0] != "convert":
        return list(argv), options
    rest = [argv[0]]
    items = iter(argv[1:])
    for item in items:
        name, equals, value = item.partition("=")
        if item == "--merge" or item == "--no-merge":
            options.merge = item == "--merge"
        elif name in {"--engine", "--voice", "--speed"}:
            value = (value if equals else next(items, "")).strip()
            if not value or value.startswith("--"):
                raise ValueError(f"convert {name} needs a value")
            if name == "--engine":
                if value not in ENGINES:
                    raise ValueError(f"convert --engine must be one of: {', '.join(ENGINES)}")
                options.engine = value
            elif name == "--voice":
                options.voice = value
            else:
                try:
                    options.speed = float(value)
                except ValueError:
                    raise ValueError(f"convert --speed is not a number: {value}") from None
                if not SPEED_MIN <= options.speed <= SPEED_MAX:
                    raise ValueError(f"convert --speed must be from {SPEED_MIN} to {SPEED_MAX}")
        elif item == "--out":
            rest.append(item)
            rest.extend(value for value in [next(items, None)] if value is not None)
        else:
            rest.append(item)
    return rest, options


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


def _commit_to_fresh_folder(
    folder: Path,
    source: Path,
    staged_files: list[Path],
    chapters: dict[str, str] | None = None,
    complete: bool = True,
) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    final_mp3s: list[Path] = []
    for staged in staged_files:
        dest = folder / staged.name
        os.replace(staged, dest)
        if dest.suffix.lower() == ".mp3":
            final_mp3s.append(dest)
    _write_manifest(folder, source, [item.name for item in staged_files], chapters, complete)
    return final_mp3s


def _commit_staged_outputs(
    stage: Path,
    folder: Path,
    source: Path,
    staged_files: list[Path],
    *,
    partial: bool = False,
    chapters: dict[str, str] | None = None,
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
        return _commit_to_fresh_folder(fallback, source, staged_files, chapters, not partial)

    if not partial:
        for stale_name in old_files - new_names:
            stale_path = folder / stale_name
            if stale_path.parent == folder:
                try:
                    stale_path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("could not remove stale file %s: %s", stale_path, exc)
    manifest_files = sorted(old_files | new_names) if partial else [item.name for item in staged_files]
    _write_manifest(folder, source, manifest_files, chapters, not partial)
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
    """Synthesize ``path`` into MP3 file(s) under ``output_parent`` (or ``output_dir``).

    Chapters that an earlier cancelled or failed run finished are reused when their
    text, engine, voice, and speed are the same. A chapter that fails does not lose
    the others: they are saved, then ``ConversionIncomplete`` is raised.
    """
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
    keys = [_chapter_key(chapter, engine, voice, speed, max_chars) for chapter in chapters]
    finished = _finished_chapters(folder, path)
    try:
        staged: list[tuple[str, Path]] = []
        staged_keys: dict[str, str] = {}
        failures: list[tuple[str, Exception]] = []
        reused = 0
        in_a_row = 0
        cancelled = False
        gave_up = False
        for index, (chapter, key) in enumerate(zip(chapters, keys), start=1):
            destination = chapter_path(stage, index, chapter.title, total=total)
            tag = {"title": chapter.title, "album": path.stem, "track": index, "total": total}
            earlier = finished.get(key)
            if earlier is not None:
                try:
                    retag_mp3(earlier, destination, **tag)
                    staged.append((chapter.title, destination))
                    staged_keys[destination.name] = key
                    reused += 1
                    continue
                except OSError as exc:
                    logger.warning("could not reuse %s: %s", earlier, exc)
            if cancel is not None and cancel.is_set():
                cancelled = True
            if cancelled or gave_up:
                # Keep looking for chapters that an earlier run already finished.
                continue
            if progress:
                progress(path.name, index, total, chapter.title)
            try:
                wrote = write_mp3_stream(
                    destination,
                    _iter_chapter_chunks(engine, chapter, voice, speed, cancel, max_chars=max_chars),
                    **tag,
                )
            except _ConversionCancelled:
                logger.info("conversion cancelled mid-chapter: %s", path.name)
                cancelled = True
                continue
            except Exception as exc:
                logger.exception("chapter %s of %s failed: %s", index, path.name, chapter.title)
                failures.append((chapter.title, exc))
                in_a_row += 1
                # A full disk or a missing model file will not fix itself on the next chapter.
                gave_up = isinstance(exc, OSError) or in_a_row >= _MAX_CONSECUTIVE_FAILURES
                continue
            in_a_row = 0
            if wrote:
                staged.append((chapter.title, destination))
                staged_keys[destination.name] = key
        if reused:
            logger.info("%s: reused %s finished chapter(s) from an earlier run", path.name, reused)
        if not staged:
            if failures:
                raise failures[0][1]
            return []
        partial = cancelled or bool(failures)
        if merge and not partial:
            merged = stage / f"{safe_title(path.stem)}.mp3"
            if merged.exists():
                merged = stage / f"{safe_title(path.stem)} (merged).mp3"
            join_mp3(merged, staged, title=path.stem, album=path.stem)
            staged_all = [merged]
            staged_keys = {}
        else:
            # An unfinished merge is saved as chapters, so the next run can go on from them.
            staged_all = [item for _title, item in staged]
            if len(staged_all) > 1:
                staged_all.append(_write_playlist(stage, staged_all))
        if partial:
            target_folder = _partial_target(folder, path, set(keys))
            if target_folder != folder:
                logger.info("saving partial output to %s", target_folder)
        else:
            target_folder = folder
        committed = _commit_staged_outputs(
            stage, target_folder, path, staged_all, partial=partial, chapters=staged_keys
        )
        for item in committed:
            logger.info("wrote %s", item)
        if failures and not cancelled:
            raise ConversionIncomplete(committed, failures, total)
        return committed
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _partial_target(folder: Path, source: Path, keys: set[str]) -> Path:
    """Where unfinished output goes. An existing complete conversion is never touched."""
    if not (folder.exists() and any(folder.glob("*.mp3"))):
        return folder
    # Add to an earlier unfinished run of the same text and settings.
    for candidate in [folder, *_partial_dirs(folder)]:
        earlier = _incomplete_chapters(candidate, source)
        if earlier and set(earlier.values()) <= keys:
            return candidate
    return _partial_output_dir(folder)


def _write_playlist(folder: Path, files: list[Path]) -> Path:
    playlist = folder / "playlist.m3u8"
    lines = ["#EXTM3U"]
    for item in files:
        lines.append(item.name)
    playlist.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return playlist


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
