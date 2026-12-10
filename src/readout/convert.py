"""Turn documents into one MP3 per chapter."""

from __future__ import annotations

import re
import threading
from pathlib import Path

import numpy as np

from readout.chapters import Chapter
from readout.chunker import split_for_speech
from readout.documents import NoExtractableText, chapters_from_path
from readout.logutil import get_logger
from readout.mp3encode import write_mp3, write_mp3_stream

_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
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


def plan_output_dirs(sources: list[Path], parent: Path | None = None) -> dict[Path, Path]:
    """Assign collision-free output directories for a batch of source documents."""
    assigned: dict[Path, Path] = {}
    used: set[str] = set()
    for source in sources:
        base = Path(parent) if parent is not None else source.parent
        stem = safe_title(source.stem)
        candidate = base / f"{stem} (audio)"
        key = str(candidate).casefold()
        if key in used:
            ext = source.suffix.lstrip(".").lower()
            if ext:
                alt = base / f"{stem} ({ext}) (audio)"
                if str(alt).casefold() not in used:
                    candidate = alt
                    key = str(candidate).casefold()
        counter = 2
        while key in used:
            candidate = base / f"{stem} (audio) ({counter})"
            key = str(candidate).casefold()
            counter += 1
        used.add(key)
        assigned[source] = candidate
    return assigned


def _clear_stale_outputs(folder: Path) -> None:
    """Remove MP3s and playlist from a previous conversion in ``folder``."""
    for old in folder.glob("*.mp3"):
        old.unlink(missing_ok=True)
    (folder / "playlist.m3u8").unlink(missing_ok=True)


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
    chapters = chapters_from_path(path, clean_pdf=clean_pdf)
    chapters = [chapter for chapter in chapters if chapter.text.strip()]
    if not chapters:
        raise NoExtractableText("no extractable text (OCR not supported)")
    if max_chars is None:
        max_chars = 480 if getattr(engine, "id", "") == "kokoro" else 320
    folder = Path(output_dir) if output_dir is not None else output_dir_for(path, output_parent)
    folder.mkdir(parents=True, exist_ok=True)
    _clear_stale_outputs(folder)
    total = len(chapters)
    if merge:
        destination = folder / f"{safe_title(path.stem)}.mp3"
        try:
            wrote = write_mp3_stream(
                destination,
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
        if not wrote:
            return []
        logger.info("wrote merged %s", destination)
        return [destination]

    written: list[Path] = []
    for index, chapter in enumerate(chapters, start=1):
        if cancel is not None and cancel.is_set():
            logger.info("conversion cancelled: %s", path.name)
            break
        if progress:
            progress(path.name, index, total, chapter.title)
        destination = chapter_path(folder, index, chapter.title, total=total)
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
            break
        if not wrote:
            continue
        written.append(destination)
        logger.info("wrote %s", destination)
    if len(written) > 1 and (cancel is None or not cancel.is_set()):
        _write_playlist(folder, written)
    return written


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
