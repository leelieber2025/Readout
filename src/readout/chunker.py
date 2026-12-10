"""Split clipboard text so the first sentence can be spoken immediately."""

from __future__ import annotations

import re

# Words whose trailing period is not the end of a sentence.
_ABBREVIATIONS = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "sr",
    "jr",
    "st",
    "vs",
    "etc",
    "eg",
    "ie",
    "inc",
    "ltd",
    "co",
    "gen",
    "hon",
    "rev",
    "capt",
    "sgt",
    "col",
    "no",
    "fig",
    "vol",
    "pp",
    "ca",
    "approx",
    "am",
    "pm",
}

_CLAUSE = re.compile(r"(?<=[,;:—–])\s+")
_SPACE = re.compile(r"\s+")
_LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " ",
        "\u200b": "",
        "\u00ad": "",
    }
)
_PDF_HYPHEN_BREAK = re.compile(r"([A-Za-z]{2,})-[ \t]*\n[ \t]*([a-z]{2,})")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_URL_TRAILING = ".!?;:,)]"
_CITATION = re.compile(r"\s*\[\s*\d+(?:\s*[-–,]\s*\d+)*\s*\]")
_LIST_ITEM = re.compile(r"^(?:[-*•◦▪‣]|\d+[.)]|[A-Za-z][.)])\s+")
_STANDALONE_PAGE_NUM = re.compile(r"^\d{1,4}$")
_CLOSERS = "\"'”’)]"


def _strip_url(match: re.Match[str]) -> str:
    token = match.group(0)
    stripped = token.rstrip(_URL_TRAILING)
    return token[len(stripped) :]


def _strip_citation(match: re.Match[str]) -> str:
    end = match.end()
    text = match.string
    if end < len(text) and text[end].isalnum():
        return " "
    return ""


def clean_text_for_speech(text: str, *, clean_pdf: bool = True) -> str:
    """Normalize text for TTS, optionally repairing PDF line breaks and noise."""
    cleaned = text.translate(_LIGATURES).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return ""
    if not clean_pdf:
        return cleaned

    # Rejoin words split across PDF line endings (e.g. "compu-\nter" -> "computer").
    cleaned = _PDF_HYPHEN_BREAK.sub(r"\1\2", cleaned)

    raw_lines = cleaned.split("\n")
    has_prose_lines = len(raw_lines) > 1 and any(
        line.strip() and not _STANDALONE_PAGE_NUM.match(line.strip()) for line in raw_lines
    )

    paragraphs: list[str] = []
    current_lines: list[str] = []

    def _flush() -> None:
        if not current_lines:
            return
        paragraph = " ".join(current_lines)
        paragraph = _URL.sub(_strip_url, paragraph)
        paragraph = _CITATION.sub(_strip_citation, paragraph)
        paragraph = _SPACE.sub(" ", paragraph).strip()
        if paragraph:
            paragraphs.append(paragraph)
        current_lines.clear()

    for raw_line in raw_lines:
        line = raw_line.strip()
        if not line:
            _flush()
            continue
        if has_prose_lines and _STANDALONE_PAGE_NUM.match(line):
            continue
        if _LIST_ITEM.match(line):
            _flush()
            current_lines.append(line)
            continue
        current_lines.append(line)

    _flush()
    return "\n".join(paragraphs)


def _word_before(text: str, index: int) -> str:
    """Letters immediately before a period, so ``U.S.`` stays one sentence."""
    end = index
    start = end
    while start > 0 and text[start - 1].isalnum():
        start -= 1
    return text[start:end].lower()


def _sentence_end_after(text: str, index: int) -> int | None:
    """Return inclusive end index of the sentence if ``index`` closes it, else None."""
    mark = text[index]
    if mark not in ".!?":
        return None
    previous = text[index - 1] if index else ""
    nxt = text[index + 1] if index + 1 < len(text) else ""
    if mark == "." and previous.isdigit() and nxt.isdigit():
        return None
    if mark == "." and nxt == ".":
        # Wait for the final dot of an ellipsis.
        return None
    if mark == ".":
        word = _word_before(text, index)
        if word in _ABBREVIATIONS:
            return None
        # Single-letter initialism like "U.S." or "J. Smith", not empty (after ')'/'"'/'...') or digits.
        if len(word) == 1 and word.isalpha():
            before_letter = text[index - 2] if index >= 2 else ""
            if before_letter == "." or (index >= 1 and text[index - 1].isupper() and word != "i"):
                return None
    end = index
    length = len(text)
    while end + 1 < length and text[end + 1] in _CLOSERS:
        end += 1
    if end + 1 >= length or text[end + 1].isspace():
        return end
    return None


def _is_sentence_end(text: str, index: int) -> bool:
    return _sentence_end_after(text, index) is not None


def _split_sentences(text: str) -> list[str]:
    pieces: list[str] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        end = _sentence_end_after(text, index)
        if end is not None:
            piece = text[start : end + 1].strip()
            if piece:
                pieces.append(piece)
            start = end + 1
            index = start
            continue
        index += 1
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def _wrap(text: str, max_chars: int) -> list[str]:
    max_chars = max(1, int(max_chars))
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    for pattern in (_CLAUSE, _SPACE):
        parts = [part.strip() for part in pattern.split(text) if part.strip()]
        if len(parts) > 1:
            packed: list[str] = []
            buf = ""
            for part in parts:
                candidate = f"{buf} {part}".strip() if buf else part
                if buf and len(candidate) > max_chars:
                    packed.append(buf)
                    buf = part
                else:
                    buf = candidate
            if buf:
                packed.append(buf)
            out: list[str] = []
            for part in packed:
                if len(part) > max_chars and pattern is _CLAUSE:
                    out.extend(_wrap(part, max_chars))
                elif len(part) > max_chars:
                    for offset in range(0, len(part), max_chars):
                        bit = part[offset : offset + max_chars].strip()
                        if bit:
                            out.append(bit)
                else:
                    out.append(part)
            return out
    return [text[offset : offset + max_chars].strip() for offset in range(0, len(text), max_chars)]


def split_for_speech(
    text: str,
    max_chars: int = 320,
    max_total: int | None = 30000,
    *,
    clean_pdf: bool = True,
) -> list[str]:
    """Return ordered chunks. The first chunk is one short sentence when possible."""
    cleaned = clean_text_for_speech(text, clean_pdf=clean_pdf)
    if not cleaned:
        return []
    if max_total is not None and max_total > 0 and len(cleaned) > max_total:
        from readout.logutil import get_logger

        original_len = len(cleaned)
        cleaned = cleaned[:max_total].rsplit(" ", 1)[0].rstrip() or cleaned[:max_total]
        get_logger().warning("text truncated from %s to %s chars (limit %s)", original_len, len(cleaned), max_total)
    chunks: list[str] = []
    for line in cleaned.split("\n"):
        line = line.strip()
        if not line:
            continue
        for sentence in _split_sentences(line):
            chunks.extend(_wrap(sentence, max_chars))
    return [chunk for chunk in chunks if chunk.strip()]
