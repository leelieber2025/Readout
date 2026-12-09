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


def _finalize_chapters(chapters: list[Chapter], clean_pdf: bool) -> list[Chapter]:
    cleaned: list[Chapter] = []
    for chapter in chapters:
        text = _clean(chapter.text, clean_pdf)
        if text.strip():
            cleaned.append(Chapter(chapter.title, text))
    return cleaned


def chapters_from_path(path: Path, *, clean_pdf: bool = True) -> list[Chapter]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_chapters(path, clean_pdf=clean_pdf)
    if suffix == ".docx":
        return _docx_chapters(path, clean_pdf=clean_pdf)
    if suffix in {".txt", ".md", ".markdown"}:
        text = decode_text(path.read_bytes())
        chapters = chapters_from_text(text)
        return _finalize_chapters(chapters, clean_pdf)
    raise ValueError(f"unsupported document type: {path.suffix}")


def _iter_docx_blocks(document) -> list[tuple[str, str]]:
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    blocks: list[tuple[str, str]] = []
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            paragraph = Paragraph(child, document)
            style = paragraph.style.name if paragraph.style is not None else ""
            blocks.append((style or "", paragraph.text or ""))
        elif isinstance(child, CT_Tbl):
            table = Table(child, document)
            for row in table.rows:
                seen: set[int] = set()
                cells: list[str] = []
                for cell in row.cells:
                    ident = id(cell._tc)
                    if ident in seen:
                        continue
                    seen.add(ident)
                    text = " ".join(p.text.strip() for p in cell.paragraphs if p.text and p.text.strip())
                    if text:
                        cells.append(text)
                if cells:
                    blocks.append(("", " — ".join(cells)))
    return blocks


def _docx_chapters(path: Path, *, clean_pdf: bool) -> list[Chapter]:
    from docx import Document

    document = Document(str(path))
    blocks = _iter_docx_blocks(document)
    chapters = _finalize_chapters(chapters_from_blocks(blocks), clean_pdf)
    if not chapters:
        raise NoExtractableText("no extractable text in document")
    return chapters


def _pdf_chapters(path: Path, *, clean_pdf: bool) -> list[Chapter]:
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(str(path))
    try:
        pages = []
        for index in range(len(document)):
            page = document[index]
            text_page = None
            try:
                text_page = page.get_textpage()
                pages.append(text_page.get_text_bounded() or "")
            finally:
                if text_page is not None:
                    text_page.close()
                page.close()
        raw = "\n\n".join(pages).strip()
        if not raw:
            raise NoExtractableText("no extractable text (OCR not supported)")
        outline = _pdf_outline(document)
    finally:
        document.close()
    if outline:
        return _chapters_from_outline(pages, raw, outline, clean_pdf)
    chapters = chapters_from_text(raw)
    return _finalize_chapters(chapters, clean_pdf)


def _pdf_outline(document) -> list[tuple[str, int | None, int]]:
    entries: list[tuple[str, int | None, int]] = []
    try:
        toc = document.get_toc()
        for item in toc or []:
            if hasattr(item, "title"):
                raw_title = getattr(item, "title", None)
                page_index = getattr(item, "page_index", None)
                level = getattr(item, "level", 0)
            elif isinstance(item, (tuple, list)) and item:
                raw_title = item[0]
                page_index = item[1] if len(item) > 1 and isinstance(item[1], int) else None
                level = item[2] if len(item) > 2 and isinstance(item[2], int) else 0
            else:
                continue
            title = str(raw_title or "").strip()
            if not title:
                continue
            page = int(page_index) if isinstance(page_index, int) and page_index >= 0 else None
            entries.append((title, page, int(level) if isinstance(level, int) else 0))
    except Exception:
        return []
    return entries


def _chapters_from_outline(
    pages: list[str],
    raw: str,
    entries: list[tuple[str, int | None, int]],
    clean_pdf: bool,
) -> list[Chapter]:
    """Split pages using PDF bookmark page indices (preferring top-level entries)."""
    min_level = min(level for _, _, level in entries)
    top_level = [(title, page) for title, page, level in entries if level == min_level and page is not None]
    with_pages = top_level or [(title, page) for title, page, _ in entries if page is not None]
    # Keep only valid, non-decreasing page indices within document bounds.
    spans: list[tuple[int, str]] = []
    for title, page in with_pages:
        if page is None or page < 0 or page >= len(pages):
            continue
        if spans and page < spans[-1][0]:
            continue
        if spans and page == spans[-1][0]:
            continue
        spans.append((page, title))
    if spans:
        chapters: list[Chapter] = []
        if spans[0][0] > 0:
            preface = "\n\n".join(pages[: spans[0][0]]).strip()
            if preface:
                chapters.append(Chapter("Introduction", preface))
        for index, (start_page, title) in enumerate(spans):
            end_page = spans[index + 1][0] if index + 1 < len(spans) else len(pages)
            body = "\n\n".join(pages[start_page:end_page]).strip()
            if body:
                chapters.append(Chapter(title, body))
        finalized = _finalize_chapters(chapters, clean_pdf)
        if finalized:
            return finalized
    fallback = _finalize_chapters(chapters_from_text(raw), clean_pdf)
    return fallback or _finalize_chapters([Chapter("Full text", raw)], clean_pdf)
