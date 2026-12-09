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
from readout.mp3encode import write_mp3
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_title(title: str) -> str:
    cleaned = _UNSAFE.sub(" ", title).strip().rstrip(".")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return (cleaned or "Chapter")[:80]


def output_dir_for(source: Path, parent: Path | None = None) -> Path:
    base = Path(parent) if parent is not None else source.parent
    return base / f"{source.stem} (audio)"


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
                if index + 1 >= len(argv):
                    raise ValueError("convert --out needs a folder")
                out = argv[index + 1]
                index += 2
                continue
            if item.startswith("--out="):
                out = item.split("=", 1)[1]
                index += 1
                continue
            files.append(item)
            index += 1
        return files, out, False
    if all(not item.startswith("-") and Path(item).is_file() for item in argv):
        return list(argv), None, True
    return None


def chapter_path(folder: Path, index: int, title: str) -> Path:
    return folder / f"{index:02d} - {safe_title(title)}.mp3"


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
) -> list[Path]:
    """Synthesize ``path`` into one MP3 per chapter under ``output_parent``."""
    logger = get_logger()
    chapters = chapters_from_path(path, clean_pdf=clean_pdf)
    chapters = [chapter for chapter in chapters if chapter.text.strip()]
    if not chapters:
        raise NoExtractableText("no extractable text (OCR not supported)")
    folder = output_dir_for(path, output_parent)
    folder.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    total = len(chapters)
    for index, chapter in enumerate(chapters, start=1):
        if cancel is not None and cancel.is_set():
            logger.info("conversion cancelled: %s", path.name)
            break
        if progress:
            progress(path.name, index, total, chapter.title)
        samples, rate = _speak_chapter(engine, chapter, voice, speed, cancel)
        if samples.size == 0:
            continue
        destination = chapter_path(folder, index, chapter.title)
        write_mp3(
            destination,
            samples,
            rate,
            title=chapter.title,
            album=path.stem,
            track=index,
            total=total,
        )
        written.append(destination)
        logger.info("wrote %s", destination)
    return written


def _speak_chapter(engine, chapter: Chapter, voice: str, speed: float, cancel) -> tuple[np.ndarray, int]:
    pieces: list[np.ndarray] = []
    rate = 24000
    stop = cancel or threading.Event()
    for sentence in split_for_speech(chapter.text, clean_pdf=False):
        if stop.is_set():
            break
        for audio in engine.synthesize(sentence, voice, speed, stop):
            pieces.append(np.asarray(audio.samples, dtype=np.float32).reshape(-1))
            rate = audio.sample_rate
    if not pieces:
        return np.zeros(0, dtype=np.float32), rate
    return np.concatenate(pieces), rate
