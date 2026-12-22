"""Split a document into titled chapters."""

from __future__ import annotations

import re
from dataclasses import dataclass

_MD_HEADING = re.compile(r"^#{1,3}\s+(\S.*)$")
_NUMBER_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|"
    "eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty"
)
_CHAPTER = re.compile(
    rf"^(chapter|part|book)\s+(?:([0-9]+)|([ivxlcdm]+)|({_NUMBER_WORDS}))(?:(\s*[:.\-—]\s*|\s+)(\S.*))?$",
    re.IGNORECASE,
)
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)+|\d+[.)])\s+(\S.{0,80})$")
_ALL_CAPS = re.compile(r"^[A-Z][A-Z0-9][A-Z0-9 ,:'’\-]{1,58}[A-Z0-9.]$")
_FENCE = re.compile(r"^\s*(?:`{3,}|~{3,})")


@dataclass(frozen=True)
class Chapter:
    title: str
    text: str


def _is_heading_line(
    line: str,
    *,
    allow_numbered: bool = True,
    next_line: str = "",
) -> tuple[str, str, bool] | None:
    """Return ``(title, spoken_heading, is_numbered)`` when ``line`` is a heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return None
    match = _MD_HEADING.match(stripped)
    if match:
        clean = match.group(1).strip()
        return clean, clean, False
    next_stripped = next_line.strip()
    next_continues_prose = bool(next_stripped) and next_stripped[0].islower()
    match = _CHAPTER.match(stripped)
    if match and not next_continues_prose and not stripped.endswith((",", ";")):
        keyword, _digits, roman, _word_num, sep, subtitle = match.groups()
        if subtitle:
            has_punct_sep = bool(sep) and any(ch in sep for ch in ":.-—")
            if not has_punct_sep:
                # Reject prose like "part I enjoyed..." or "Part I enjoyed...".
                if keyword[0].islower() or subtitle[0].islower():
                    return None
                if roman and roman.islower():
                    return None
        elif keyword[0].islower() and roman and roman.islower():
            return None
        return stripped, stripped, False
    if allow_numbered and not next_continues_prose:
        match = _NUMBERED.match(stripped)
        if match and not stripped.endswith((".", ",", ";")):
            return stripped, stripped, True
    if _ALL_CAPS.match(stripped) and len(stripped.split()) <= 8:
        # Use title case for the filename/title, but keep original ALL CAPS for speech
        # so acronyms like FBI or NASA are pronounced as acronyms.
        return stripped.title(), stripped, False
    return None


def _assemble_chapters(
    preface: str,
    sections: list[tuple[str, str, str]],
) -> list[Chapter]:
    """Assemble ``(title, spoken_heading, body)`` entries into chapters.

    - A single heading with no body (e.g. ``PART ONE`` before ``Chapter 1``) is
      merged into the start of the next chapter so it is spoken without creating
      a tiny standalone MP3.
    - Two or more consecutive body-less headings (e.g. a Table of Contents) are
      collapsed into one chapter instead of one MP3 per line.
    """
    chapters: list[Chapter] = []
    if preface:
        chapters.append(Chapter("Introduction", preface))

    pending_empty: list[tuple[str, str]] = []

    def _flush_pending_as_chapter() -> None:
        if not pending_empty:
            return
        if len(pending_empty) == 1:
            title, spoken = pending_empty[0]
            chapters.append(Chapter(title, spoken))
        else:
            toc_text = "\n\n".join(spoken for _title, spoken in pending_empty)
            if chapters and chapters[-1].title == "Introduction":
                prev = chapters[-1]
                chapters[-1] = Chapter(prev.title, f"{prev.text}\n\n{toc_text}")
            else:
                chapters.append(Chapter("Table of Contents", toc_text))
        pending_empty.clear()

    for title, spoken, body in sections:
        if not body:
            pending_empty.append((title, spoken))
            continue
        parts: list[str] = []
        if len(pending_empty) == 1:
            parts.append(pending_empty[0][1])
            pending_empty.clear()
        elif len(pending_empty) > 1:
            _flush_pending_as_chapter()
        if spoken:
            parts.append(spoken)
        parts.append(body)
        chapters.append(Chapter(title, "\n\n".join(parts)))

    _flush_pending_as_chapter()
    return chapters


def chapters_from_text(text: str) -> list[Chapter]:
    """Split plain text or Markdown. One chapter when nothing looks like a heading."""
    headings: list[tuple[int, str, str, bool]] = []
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    in_fence = False
    for index, line in enumerate(lines):
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        prev_blank = index == 0 or not lines[index - 1].strip()
        next_line = lines[index + 1] if index + 1 < len(lines) else ""
        hit = _is_heading_line(line, allow_numbered=prev_blank, next_line=next_line)
        if hit:
            headings.append((index, hit[0], hit[1], hit[2]))
    # Drop numbered "headings" that have no body before the next heading (ordinary numbered lists).
    filtered: list[tuple[int, str, str]] = []
    for position, (start, title, spoken, is_numbered) in enumerate(headings):
        end = headings[position + 1][0] if position + 1 < len(headings) else len(lines)
        body = "\n".join(lines[start + 1 : end]).strip()
        if is_numbered and not body:
            continue
        filtered.append((start, title, spoken))
    if not filtered:
        body = text.strip()
        return [Chapter("Full text", body)] if body else []
    first_line = filtered[0][0]
    preface = "\n".join(lines[:first_line]).strip()
    sections: list[tuple[str, str, str]] = []
    for position, (start, title, spoken) in enumerate(filtered):
        end = filtered[position + 1][0] if position + 1 < len(filtered) else len(lines)
        body = "\n".join(lines[start + 1 : end]).strip()
        sections.append((title, spoken, body))
    return _assemble_chapters(preface, sections) or [Chapter("Full text", text.strip())]


def chapters_from_blocks(blocks: list[tuple[str, str]]) -> list[Chapter]:
    """Split ``(style, text)`` blocks. Heading styles start a chapter."""
    preface_parts: list[str] = []
    sections: list[tuple[str, str, str]] = []
    current_title: str | None = None
    body: list[str] = []

    def flush() -> None:
        text = "\n\n".join(part for part in body if part.strip()).strip()
        if current_title is None:
            if text:
                preface_parts.append(text)
        else:
            sections.append((current_title, current_title, text))

    for style, text in blocks:
        stripped = text.strip()
        if style.lower().startswith("heading") and stripped:
            flush()
            current_title = stripped
            body = []
        elif stripped:
            body.append(stripped)
    flush()
    preface = "\n\n".join(preface_parts).strip()
    if not sections:
        return [Chapter("Full text", preface)] if preface else []
    chapters = _assemble_chapters(preface, sections)
    if preface and chapters and chapters[0].title == "Introduction":
        chapters[0] = Chapter("Full text", chapters[0].text)
    return chapters or []
