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
_URL = re.compile(r"(?:https?://|www\.)\S+?(?=[.!?;:,)\]]*(?:\s|$))", re.IGNORECASE)
_CITATION = re.compile(r"\s*\[\s*\d+(?:\s*[-–,]\s*\d+)*\s*\]")
_LIST_ITEM = re.compile(r"^(?:[-*•◦▪‣]|\d+[.)]|[A-Za-z][.)])\s+")
_STANDALONE_PAGE_NUM = re.compile(r"^\d{1,4}$")


def clean_text_for_speech(text: str, *, clean_pdf: bool = True) -> str:
    """Normalize text for TTS, optionally repairing PDF line breaks and noise."""
    cleaned = text.translate(_LIGATURES).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return ""
    if not clean_pdf:
        return cleaned

    # Rejoin words split across PDF line endings (e.g. "compu-\nter" -> "computer").
    cleaned = _PDF_HYPHEN_BREAK.sub(r"\1\2", cleaned)

    paragraphs: list[str] = []
    current_lines: list[str] = []

    def _flush() -> None:
        if not current_lines:
            return
        paragraph = " ".join(current_lines)
        paragraph = _URL.sub("", paragraph)
        paragraph = _CITATION.sub("", paragraph)
        paragraph = _SPACE.sub(" ", paragraph).strip()
        if paragraph:
            paragraphs.append(paragraph)
        current_lines.clear()

    for raw_line in cleaned.split("\n"):
        line = raw_line.strip()
        if not line:
            _flush()
            continue
        if _STANDALONE_PAGE_NUM.match(line):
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


def _is_sentence_end(text: str, index: int) -> bool:
    mark = text[index]
    if mark not in ".!?":
        return False
    previous = text[index - 1] if index else ""
    nxt = text[index + 1] if index + 1 < len(text) else ""
    if mark == "." and previous.isdigit() and nxt.isdigit():
        return False
    if mark == ".":
        word = _word_before(text, index)
        if word in _ABBREVIATIONS or len(word) <= 1:
            return False
    rest = text[index + 1 :]
    if rest == "":
        return True
    if not rest[0].isspace():
        return False
    return True


def _split_sentences(text: str) -> list[str]:
    pieces: list[str] = []
    start = 0
    for index, _char in enumerate(text):
        if _is_sentence_end(text, index):
            piece = text[start : index + 1].strip()
            if piece:
                pieces.append(piece)
            start = index + 1
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def _wrap(text: str, max_chars: int) -> list[str]:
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
    max_total: int = 30000,
    *,
    clean_pdf: bool = True,
) -> list[str]:
    """Return ordered chunks. The first chunk is one short sentence when possible."""
    cleaned = clean_text_for_speech(text, clean_pdf=clean_pdf)
    if not cleaned:
        return []
    if len(cleaned) > max_total:
        cleaned = cleaned[:max_total].rsplit(" ", 1)[0].rstrip() or cleaned[:max_total]
    chunks: list[str] = []
    for line in cleaned.split("\n"):
        line = line.strip()
        if not line:
            continue
        for sentence in _split_sentences(line):
            chunks.extend(_wrap(sentence, max_chars))
    return [chunk for chunk in chunks if chunk.strip()]
