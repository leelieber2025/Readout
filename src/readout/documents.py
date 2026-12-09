"""Extract text from PDF, DOCX, TXT, and Markdown."""

from __future__ import annotations

from pathlib import Path

from readout.chapters import Chapter, chapters_from_blocks, chapters_from_text
from readout.chunker import clean_text_for_speech
from readout.encoding import decode_text


class NoExtractableText(Exception):
    """Raised when a PDF has no text layer. OCR is not supported."""


def _clean(text: str, clean_pdf: bool) -> str:
    return clean_text_for_speech(text, clean_pdf=clean_pdf)


def chapters_from_path(path: Path, *, clean_pdf: bool = True) -> list[Chapter]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_chapters(path, clean_pdf=clean_pdf)
    if suffix == ".docx":
        return _docx_chapters(path, clean_pdf=clean_pdf)
    if suffix in {".txt", ".md", ".markdown"}:
        text = decode_text(path.read_bytes())
        chapters = chapters_from_text(text)
        return [Chapter(chapter.title, _clean(chapter.text, clean_pdf)) for chapter in chapters if chapter.text.strip()]
    raise ValueError(f"unsupported document type: {path.suffix}")


def _docx_chapters(path: Path, *, clean_pdf: bool) -> list[Chapter]:
    from docx import Document

    document = Document(str(path))
    blocks = []
    for paragraph in document.paragraphs:
        style = paragraph.style.name if paragraph.style is not None else ""
        blocks.append((style or "", paragraph.text or ""))
    chapters = chapters_from_blocks(blocks)
    if not chapters:
        raise NoExtractableText("no extractable text (OCR not supported)")
    return [Chapter(chapter.title, _clean(chapter.text, clean_pdf)) for chapter in chapters if chapter.text.strip()]


def _pdf_chapters(path: Path, *, clean_pdf: bool) -> list[Chapter]:
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(str(path))
    try:
        pages = []
        for index in range(len(document)):
            page = document[index]
            text_page = page.get_textpage()
            try:
                pages.append(text_page.get_text_bounded() or "")
            finally:
                text_page.close()
                page.close()
        raw = "\n\n".join(pages).strip()
        if not raw:
            raise NoExtractableText("no extractable text (OCR not supported)")
        outline = _pdf_outline(document)
    finally:
        document.close()
    if outline:
        return _chapters_from_outline(raw, outline, clean_pdf)
    chapters = chapters_from_text(raw)
    return [Chapter(chapter.title, _clean(chapter.text, clean_pdf)) for chapter in chapters if chapter.text.strip()]


def _pdf_outline(document) -> list[str]:
    try:
        toc = document.get_toc()
    except Exception:
        return []
    titles = []
    for item in toc or []:
        title = getattr(item, "title", None) or (item[0] if item else "")
        title = str(title).strip()
        if title:
            titles.append(title)
    return titles


def _chapters_from_outline(raw: str, titles: list[str], clean_pdf: bool) -> list[Chapter]:
    """Cut the extracted text at each bookmark title that appears in the text."""
    positions: list[tuple[int, str]] = []
    cursor = 0
    folded = raw.lower()
    for title in titles:
        needle = title.strip().lower()
        if len(needle) < 3:
            continue
        found = folded.find(needle, cursor)
        if found >= 0:
            positions.append((found, title.strip()))
            cursor = found + len(needle)
    if len(positions) < 1:
        chapters = chapters_from_text(raw)
        return [Chapter(chapter.title, _clean(chapter.text, clean_pdf)) for chapter in chapters]
    chapters: list[Chapter] = []
    if positions[0][0] > 0:
        preface = raw[: positions[0][0]].strip()
        if preface:
            chapters.append(Chapter("Introduction", _clean(preface, clean_pdf)))
    for index, (start, title) in enumerate(positions):
        end = positions[index + 1][0] if index + 1 < len(positions) else len(raw)
        body = raw[start:end].strip()
        if body:
            chapters.append(Chapter(title, _clean(body, clean_pdf)))
    return chapters or [Chapter("Full text", _clean(raw, clean_pdf))]
