"""Extract text from PDF, DOCX, EPUB, TXT, and Markdown."""

from __future__ import annotations

import posixpath
import re
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

from readout.chapters import Chapter, chapters_from_blocks, chapters_from_text
from readout.chunker import clean_text_for_speech
from readout.encoding import decode_text
from readout.logutil import get_logger

_DIGITS = re.compile(r"\d+")
_NOTE_MARK = re.compile(r"^\s*[\[(]?\s*(?:\d{1,4}|[a-z]|[*†‡§]+)\s*[\])]?\s*$")


class NoExtractableText(Exception):
    """Raised when a document has no extractable text layer. OCR is not supported."""


def _clean(
    text: str,
    clean_pdf: bool,
    *,
    strip_page_numbers: bool = False,
    clean_markdown: bool = False,
) -> str:
    return clean_text_for_speech(
        text,
        clean_pdf=clean_pdf,
        strip_page_numbers=strip_page_numbers,
        clean_markdown=clean_markdown,
    )


def _finalize_chapters(
    chapters: list[Chapter],
    clean_pdf: bool,
    *,
    strip_page_numbers: bool = False,
    clean_markdown: bool = False,
) -> list[Chapter]:
    cleaned: list[Chapter] = []
    for chapter in chapters:
        text = _clean(
            chapter.text,
            clean_pdf,
            strip_page_numbers=strip_page_numbers,
            clean_markdown=clean_markdown,
        )
        if text.strip():
            cleaned.append(Chapter(chapter.title, text))
    return cleaned


def strip_repeating_headers_footers(pages: list[str]) -> list[str]:
    """Remove repeating running headers/footers that appear on >=40% of pages."""
    if len(pages) < 3:
        return pages

    def _norm(line: str) -> str:
        return re.sub(r"\s+", " ", _DIGITS.sub("#", line.strip())).casefold()

    split_pages = [page.replace("\r\n", "\n").replace("\r", "\n").split("\n") for page in pages]
    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    for lines in split_pages:
        non_empty = [line.strip() for line in lines if line.strip()]
        if not non_empty:
            continue
        first = _norm(non_empty[0])
        if 2 <= len(first) <= 90:
            top_counts[first] += 1
        if len(non_empty) > 1:
            last = _norm(non_empty[-1])
            if 2 <= len(last) <= 90:
                bottom_counts[last] += 1

    threshold = max(3, int(len(pages) * 0.4 + 0.9999))
    bad_top = {key for key, count in top_counts.items() if count >= threshold}
    bad_bottom = {key for key, count in bottom_counts.items() if count >= threshold}
    if not bad_top and not bad_bottom:
        return pages

    cleaned_pages: list[str] = []
    for lines in split_pages:
        indices = [i for i, line in enumerate(lines) if line.strip()]
        if indices and _norm(lines[indices[0]]) in bad_top:
            lines[indices[0]] = ""
        if len(indices) > 1 and _norm(lines[indices[-1]]) in bad_bottom:
            lines[indices[-1]] = ""
        cleaned_pages.append("\n".join(lines))
    return cleaned_pages


class _XhtmlTextExtractor(HTMLParser):
    _BLOCK_TAGS = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "blockquote"}
    _SKIP_TAGS = {"script", "style", "head"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._heading_depth = 0
        self._heading_parts: list[str] = []
        self._title_depth = 0
        self._title_parts: list[str] = []
        self._chunks: list[str] = []
        # Note references: <a epub:type="noteref">, or a superscript link such as <sup><a href="#n1">1</a></sup>.
        self._links: list[tuple[bool, bool]] = []  # (is note reference, has #fragment)
        self._sup_depth = 0
        self._sup_linked = False
        self._sup_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        lowered = tag.lower()
        if lowered == "title":
            self._title_depth += 1
            return
        if lowered in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if lowered == "a":
            values = {str(name).lower(): value or "" for name, value in attrs}
            kinds = f"{values.get('epub:type', '')} {values.get('role', '')}".lower().split()
            is_note = "noteref" in kinds or "doc-noteref" in kinds
            self._links.append((is_note, "#" in values.get("href", "")))
            if self._sup_depth and self._links[-1][1]:
                self._sup_linked = True
        elif lowered == "sup":
            if self._sup_depth == 0:
                self._sup_parts = []
                self._sup_linked = any(has_fragment for _note, has_fragment in self._links)
            self._sup_depth += 1
        if lowered in {"h1", "h2"} and not self._heading_parts:
            self._heading_depth += 1
        if lowered in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.lower()
        if lowered == "title":
            self._title_depth = max(0, self._title_depth - 1)
            return
        if lowered in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if lowered == "a" and self._links:
            self._links.pop()
        elif lowered == "sup" and self._sup_depth:
            self._sup_depth -= 1
            if self._sup_depth == 0:
                self._end_sup()
        elif lowered in self._BLOCK_TAGS and lowered != "br" and self._sup_depth:
            # Unclosed <sup>: do not swallow the rest of the chapter.
            self._sup_depth = 0
            self._end_sup()
        if lowered in {"h1", "h2"} and self._heading_depth > 0:
            self._heading_depth -= 1
        if lowered in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._title_depth > 0:
            self._title_parts.append(data)
            return
        if self._skip_depth:
            return
        if any(is_note for is_note, _fragment in self._links):
            return
        if self._sup_depth:
            self._sup_parts.append(data)
            return
        self._emit(data)

    def _emit(self, data: str) -> None:
        if self._heading_depth > 0:
            self._heading_parts.append(data)
        self._chunks.append(data)

    def _end_sup(self) -> None:
        text = "".join(self._sup_parts)
        self._sup_parts = []
        if text and not (self._sup_linked and _NOTE_MARK.match(text)):
            self._emit(text)

    @property
    def heading(self) -> str:
        heading = re.sub(r"\s+", " ", "".join(self._heading_parts)).strip()
        if heading:
            return heading
        return re.sub(r"\s+", " ", "".join(self._title_parts)).strip()

    @property
    def text(self) -> str:
        raw = "".join(self._chunks)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
        return "\n\n".join(line for line in lines if line)


def _epub_chapters(path: Path, *, clean_pdf: bool) -> list[Chapter]:
    with zipfile.ZipFile(path, "r") as archive:
        names = set(archive.namelist())
        opf_path = ""
        if "META-INF/container.xml" in names:
            root = ET.fromstring(archive.read("META-INF/container.xml"))
            for elem in root.iter():
                if elem.tag.endswith("rootfile") and elem.attrib.get("full-path"):
                    opf_path = elem.attrib["full-path"]
                    break
        if not opf_path:
            opf_candidates = [n for n in sorted(names) if n.lower().endswith(".opf")]
            if not opf_candidates:
                raise NoExtractableText("no OPF manifest found in EPUB")
            opf_path = opf_candidates[0]
        opf_dir = posixpath.dirname(opf_path)
        opf_root = ET.fromstring(archive.read(opf_path))

        manifest: dict[str, tuple[str, str]] = {}
        nav_ids: set[str] = set()
        spine_ids: list[str] = []
        auxiliary_ids: set[str] = set()
        for elem in opf_root.iter():
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag == "item":
                item_id = elem.attrib.get("id", "")
                href = elem.attrib.get("href", "")
                media = elem.attrib.get("media-type", "")
                if item_id and href:
                    manifest[item_id] = (href, media)
                    if "nav" in elem.attrib.get("properties", "").split():
                        nav_ids.add(item_id)
            elif tag == "itemref":
                idref = elem.attrib.get("idref", "")
                if idref:
                    spine_ids.append(idref)
                    if elem.attrib.get("linear", "").strip().lower() == "no":
                        auxiliary_ids.add(idref)

        # Leave out the table of contents and pages outside the reading order,
        # unless the book has nothing else.
        main_ids = [item for item in spine_ids if item not in nav_ids and item not in auxiliary_ids]
        spine_ids = main_ids or spine_ids

        chapters: list[Chapter] = []
        missing_items: list[str] = []
        for index, item_id in enumerate(spine_ids, start=1):
            entry = manifest.get(item_id)
            if not entry:
                missing_items.append(item_id)
                continue
            href, media = entry
            if media and "html" not in media.lower() and "xml" not in media.lower():
                continue
            raw_rel = href.split("#", 1)[0]
            decoded_rel = urllib.parse.unquote(raw_rel)
            candidates = []
            for rel in (decoded_rel, raw_rel):
                joined = posixpath.normpath(posixpath.join(opf_dir, rel.lstrip("/"))) if rel.startswith("/") else posixpath.normpath(posixpath.join(opf_dir, rel))
                if joined not in candidates:
                    candidates.append(joined)
                stripped = rel.lstrip("/")
                if stripped not in candidates:
                    candidates.append(stripped)
            full = next((cand for cand in candidates if cand in names), None)
            if full is None:
                missing_items.append(decoded_rel or raw_rel)
                continue
            parser = _XhtmlTextExtractor()
            parser.feed(decode_text(archive.read(full)))
            text = parser.text.strip()
            if not text:
                continue
            title = parser.heading or f"Section {index}"
            chapters.append(Chapter(title, text))
        if missing_items:
            get_logger().warning(
                "EPUB %s skipped %s missing spine item(s): %s",
                path.name,
                len(missing_items),
                ", ".join(missing_items[:5]),
            )

    finalized = _finalize_chapters(chapters, clean_pdf)
    if not finalized:
        raise NoExtractableText("no extractable text in EPUB")
    return finalized


def chapters_from_path(path: Path, *, clean_pdf: bool = True) -> list[Chapter]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_chapters(path, clean_pdf=clean_pdf)
    if suffix == ".docx":
        return _docx_chapters(path, clean_pdf=clean_pdf)
    if suffix == ".epub":
        return _epub_chapters(path, clean_pdf=clean_pdf)
    if suffix in {".txt", ".md", ".markdown"}:
        text = decode_text(path.read_bytes())
        chapters = chapters_from_text(text)
        return _finalize_chapters(
            chapters,
            clean_pdf,
            clean_markdown=suffix in {".md", ".markdown"},
        )
    raise ValueError(f"unsupported document type: {path.suffix}")


def _extract_docx_table_rows(table, document) -> list[str]:
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    lines: list[str] = []
    for row in table.rows:
        seen: set[int] = set()
        cells: list[str] = []
        for cell in row.cells:
            ident = id(cell._tc)
            if ident in seen:
                continue
            seen.add(ident)
            parts: list[str] = []
            for child in cell._tc.iterchildren():
                if isinstance(child, CT_P):
                    text = (Paragraph(child, document).text or "").strip()
                    if text:
                        parts.append(text)
                elif isinstance(child, CT_Tbl):
                    nested = _extract_docx_table_rows(Table(child, document), document)
                    parts.extend(nested)
            if parts:
                cells.append(" ".join(parts))
        if cells:
            lines.append(" — ".join(cells))
    return lines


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
            for row_text in _extract_docx_table_rows(Table(child, document), document):
                blocks.append(("", row_text))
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
        if clean_pdf:
            pages = strip_repeating_headers_footers(pages)
        raw = "\n\n".join(pages).strip()
        if not raw:
            raise NoExtractableText("no extractable text (OCR not supported)")
        outline = _pdf_outline(document)
    finally:
        document.close()
    if outline:
        return _chapters_from_outline(pages, raw, outline, clean_pdf)
    chapters = chapters_from_text(raw)
    return _finalize_chapters(chapters, clean_pdf, strip_page_numbers=clean_pdf)


def _pdf_outline(document) -> list[tuple[str, int | None, int]]:
    entries: list[tuple[str, int | None, int]] = []
    try:
        toc = document.get_toc()
        for item in toc or []:
            if hasattr(item, "get_title") and callable(item.get_title):
                raw_title = item.get_title()
                dest = item.get_dest() if hasattr(item, "get_dest") and callable(item.get_dest) else None
                page_index = (
                    dest.get_index()
                    if dest is not None and hasattr(dest, "get_index") and callable(dest.get_index)
                    else None
                )
                level = item.get_level() if hasattr(item, "get_level") and callable(item.get_level) else getattr(item, "level", 0)
            elif hasattr(item, "title"):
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
        finalized = _finalize_chapters(chapters, clean_pdf, strip_page_numbers=clean_pdf)
        if finalized:
            return finalized
    fallback = _finalize_chapters(chapters_from_text(raw), clean_pdf, strip_page_numbers=clean_pdf)
    return fallback or _finalize_chapters([Chapter("Full text", raw)], clean_pdf, strip_page_numbers=clean_pdf)
