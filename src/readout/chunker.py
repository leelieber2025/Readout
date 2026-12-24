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
# Abbreviations that also end sentences ("I know who I am. You do not."). They
# close the sentence when the next word starts with a capital letter.
_MAY_END_SENTENCE = {"am", "pm", "etc", "co", "inc", "ltd"}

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
        "\x02": "",
    }
)
_PDF_STX_BREAK = re.compile(r"([A-Za-z]{2,})\x02[ \t]*\n?[ \t]*([a-z]{2,})")
_PDF_HYPHEN_BREAK = re.compile(r"([A-Za-z]{2,})[-\u2010\u00ad][ \t]*\n[ \t]*([a-z]{2,})")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_URL_TRAILING = ".!?;:,)]"
_CITATION = re.compile(r"\s*\[\s*\d+(?:\s*[-–,]\s*\d+)*\s*\]")
_LIST_ITEM = re.compile(r"^(?:[-*•◦▪‣]|\d+[.)]|[A-Za-z][.)])\s+")
_STANDALONE_PAGE_NUM = re.compile(r"^\d{1,4}$")
_MD_TABLE_SEP = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_MD_HR = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
_MD_HEADING_PREFIX = re.compile(r"^#{1,6}\s+")
_MD_BLOCKQUOTE = re.compile(r"^>\s?")
_MD_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_CODE = re.compile(r"`([^`\n]+)`")
_MD_BOLD_STAR = re.compile(r"\*\*([^\n*]+?)\*\*")
_MD_BOLD_UNDER = re.compile(r"(?<!\w)__([^\n_]+?)__(?!\w)")
_MD_STRIKE = re.compile(r"~~([^\n~]+?)~~")
_MD_ITALIC_STAR = re.compile(r"(?<!\w)\*([^\s*][^\n*]*?[^\s*]|[^\s*])\*(?!\w)")
_MD_ITALIC_UNDER = re.compile(r"(?<!\w)_([^\s_][^\n_]*?[^\s_]|[^\s_])_(?!\w)")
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


def _is_standalone_page_number(line: str) -> bool:
    if not _STANDALONE_PAGE_NUM.match(line):
        return False
    # Preserve likely 4-digit years (e.g. "1984", "2024") rather than stripping them as page numbers.
    value = int(line)
    if 1900 <= value <= 2099:
        return False
    return True


def _clean_markdown_inline(text: str) -> str:
    text = _MD_IMAGE.sub(r"\1", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _MD_CODE.sub(r"\1", text)
    text = _MD_BOLD_STAR.sub(r"\1", text)
    text = _MD_BOLD_UNDER.sub(r"\1", text)
    text = _MD_STRIKE.sub(r"\1", text)
    text = _MD_ITALIC_STAR.sub(r"\1", text)
    text = _MD_ITALIC_UNDER.sub(r"\1", text)
    return text


def _clean_markdown_table_row(line: str) -> str | None:
    if "|" not in line:
        return None
    if not (line.startswith("|") or line.endswith("|") or line.count("|") >= 2):
        return None
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    cells = [cell for cell in cells if cell]
    return " — ".join(cells) if cells else ""


def clean_text_for_speech(
    text: str,
    *,
    clean_pdf: bool = True,
    strip_page_numbers: bool | None = None,
    clean_markdown: bool = False,
) -> str:
    """Normalize text for TTS, optionally repairing PDF line breaks and noise."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not clean_pdf:
        return normalized.translate(_LIGATURES).strip()

    # Rejoin words split across PDF line endings, including pdfium's \x02 soft hyphen.
    normalized = _PDF_STX_BREAK.sub(r"\1\2", normalized)
    normalized = _PDF_HYPHEN_BREAK.sub(r"\1\2", normalized)
    cleaned = normalized.translate(_LIGATURES).strip()
    if not cleaned:
        return ""

    do_strip_pages = clean_pdf if strip_page_numbers is None else strip_page_numbers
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
        if clean_markdown:
            paragraph = _clean_markdown_inline(paragraph)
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
        if clean_markdown and (_MD_TABLE_SEP.match(line) or _MD_HR.match(line)):
            _flush()
            continue
        if do_strip_pages and has_prose_lines and _is_standalone_page_number(line):
            continue
        if clean_markdown:
            table_row = _clean_markdown_table_row(line)
            if table_row is not None:
                _flush()
                if table_row:
                    current_lines.append(table_row)
                    _flush()
                continue
            if _MD_HEADING_PREFIX.match(line):
                _flush()
                current_lines.append(_MD_HEADING_PREFIX.sub("", line).strip())
                _flush()
                continue
            if _MD_BLOCKQUOTE.match(line):
                line = _MD_BLOCKQUOTE.sub("", line).strip()
                if not line:
                    _flush()
                    continue
        if _LIST_ITEM.match(line):
            _flush()
            current_lines.append(line)
            continue
        current_lines.append(line)

    _flush()
    return "\n".join(paragraphs)


class SpeechChunk(str):
    """A piece of text to speak. ``ends_paragraph`` asks for a longer pause after it."""

    ends_paragraph: bool = False

    def __new__(cls, text: str, ends_paragraph: bool = False) -> "SpeechChunk":
        chunk = super().__new__(cls, text)
        chunk.ends_paragraph = ends_paragraph
        return chunk


def _word_before(text: str, index: int) -> str:
    """Letters immediately before a period, so ``U.S.`` stays one sentence."""
    end = index
    start = end
    while start > 0 and text[start - 1].isalnum():
        start -= 1
    return text[start:end].lower()


def _abbreviation_continues(text: str, index: int, word: str) -> bool:
    """True when the period at ``index`` belongs to an abbreviation, not a sentence end."""
    if word not in _ABBREVIATIONS:
        return False
    if word != "no" and word not in _MAY_END_SENTENCE:
        return True
    rest = text[index + 1 :index + 80].lstrip(_CLOSERS).lstrip().lstrip("\"'“‘([")
    if word == "no":
        # "No. 5" is a number; "He said no. Then he left." is two sentences.
        return rest[:1].isdigit()
    if not rest[:1].isupper():
        return True
    following = re.match(r"[A-Za-z]+(?=\.)", rest)
    # "Acme Co. Ltd. said" keeps going.
    return following is not None and following.group(0).lower() in _MAY_END_SENTENCE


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
        if _abbreviation_continues(text, index, word):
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
    lines = [line for line in (raw.strip() for raw in cleaned.split("\n")) if line]
    for position, line in enumerate(lines):
        pieces: list[str] = []
        for sentence in _split_sentences(line):
            pieces.extend(_wrap(sentence, max_chars))
        # Skip separators such as "* * *". Kokoro raises on text without phonemes.
        pieces = [piece for piece in pieces if any(char.isalnum() for char in piece)]
        if not pieces:
            continue
        following = lines[position + 1] if position + 1 < len(lines) else ""
        # A hard-wrapped line (cleanup off) runs on into a lowercase line.
        runs_on = line[-1] not in ".!?:" + _CLOSERS and following[:1].islower()
        chunks.extend(SpeechChunk(piece) for piece in pieces[:-1])
        chunks.append(SpeechChunk(pieces[-1], ends_paragraph=not runs_on))
    return chunks


def shorten_first_chunk(chunks: list[str], max_chars: int = 120, min_chars: int = 20) -> list[str]:
    """Split a long first chunk at a clause so an engine that cannot stream starts sooner."""
    if not chunks or len(chunks[0]) <= max_chars:
        return chunks
    first = chunks[0]
    cuts = [m for m in _CLAUSE.finditer(first) if m.start() >= min_chars and len(first) - m.end() >= min_chars]
    if not cuts:
        return chunks
    within = [m for m in cuts if m.start() <= max_chars]
    cut = within[-1] if within else cuts[0]
    tail = SpeechChunk(first[cut.end() :], getattr(first, "ends_paragraph", False))
    return [SpeechChunk(first[: cut.start()]), tail, *chunks[1:]]
