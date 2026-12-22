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
) -> tuple[str, bool] | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return None
    match = _MD_HEADING.match(stripped)
    if match:
        return match.group(1).strip(), False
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
        return stripped, False
    if allow_numbered and not next_continues_prose:
        match = _NUMBERED.match(stripped)
        if match and not stripped.endswith((".", ",", ";")):
            return stripped, True
    if _ALL_CAPS.match(stripped) and len(stripped.split()) <= 8:
        return stripped.title(), False
    return None


def chapters_from_text(text: str) -> list[Chapter]:
    """Split plain text or Markdown. One chapter when nothing looks like a heading."""
    headings: list[tuple[int, str, bool]] = []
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
            headings.append((index, hit[0], hit[1]))
    # Drop numbered "headings" that have no body before the next heading (ordinary numbered lists).
    filtered: list[tuple[int, str]] = []
    for position, (start, title, is_numbered) in enumerate(headings):
        end = headings[position + 1][0] if position + 1 < len(headings) else len(lines)
        body = "\n".join(lines[start + 1 : end]).strip()
        if is_numbered and not body:
            continue
        filtered.append((start, title))
    if not filtered:
        body = text.strip()
        return [Chapter("Full text", body)] if body else []
    chapters: list[Chapter] = []
    first_line, _title = filtered[0]
    preface = "\n".join(lines[:first_line]).strip()
    if preface:
        chapters.append(Chapter("Introduction", preface))
    for position, (start, title) in enumerate(filtered):
        end = filtered[position + 1][0] if position + 1 < len(filtered) else len(lines)
        body = "\n".join(lines[start + 1 : end]).strip()
        chapter_text = f"{title}\n\n{body}" if body else title
        chapters.append(Chapter(title, chapter_text))
    return chapters or [Chapter("Full text", text.strip())]


def chapters_from_blocks(blocks: list[tuple[str, str]]) -> list[Chapter]:
    """Split ``(style, text)`` blocks. Heading styles start a chapter."""
    chapters: list[Chapter] = []
    title = ""
    body: list[str] = []

    def flush() -> None:
        parts: list[str] = []
        if title:
            parts.append(title)
        parts.extend(part for part in body if part.strip())
        text = "\n\n".join(parts).strip()
        if text:
            chapters.append(Chapter(title or "Full text", text))

    for style, text in blocks:
        if style.lower().startswith("heading") and text.strip():
            flush()
            title = text.strip()
            body = []
        elif text.strip():
            body.append(text.strip())
    flush()
    return chapters or []
