"""Encode 24 kHz mono float audio to MP3 and attach a small ID3v2 tag."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np


def _id3_frame(frame_id: str, text: str) -> bytes:
    payload = b"\x01" + text.encode("utf-16")
    # ID3v2.3 frame size is a big-endian integer, not synchsafe.
    return frame_id.encode("ascii") + len(payload).to_bytes(4, "big") + b"\x00\x00" + payload


def id3v2_tag(
    title: str,
    album: str,
    track: int,
    total: int,
    chapters: list[tuple[str, int, int]] | None = None,
) -> bytes:
    frames = _id3_frame("TIT2", title) + _id3_frame("TALB", album) + _id3_frame("TRCK", f"{track}/{total}")
    if chapters:
        frames += _chapter_frames(chapters)
    size = len(frames)
    synchsafe = bytes(
        (
            (size >> 21) & 0x7F,
            (size >> 14) & 0x7F,
            (size >> 7) & 0x7F,
            size & 0x7F,
        )
    )
    return b"ID3" + bytes((3, 0, 0)) + synchsafe + frames


def id3_size(path: Path) -> int:
    """Bytes taken by the ID3v2 tag at the start of ``path``."""
    with path.open("rb") as handle:
        head = handle.read(10)
    if len(head) < 10 or head[:3] != b"ID3":
        return 0
    size = 0
    for byte in head[6:10]:
        size = (size << 7) | (byte & 0x7F)
    return 10 + size


def _audio_blocks(path: Path) -> Iterable[bytes]:
    with path.open("rb") as handle:
        handle.seek(id3_size(path))
        while block := handle.read(1024 * 1024):
            yield block


def retag_mp3(source: Path, dest: Path, *, title: str, album: str, track: int, total: int) -> None:
    """Copy the audio of ``source`` to ``dest`` under a new tag."""
    _atomic_write_mp3(dest, id3v2_tag(title, album, track, total), _audio_blocks(source))


def _chapter_frames(chapters: list[tuple[str, int, int]]) -> bytes:
    """ID3v2 CHAP and CTOC frames for ``(title, start_ms, end_ms)`` entries."""

    def frame(frame_id: bytes, payload: bytes) -> bytes:
        return frame_id + len(payload).to_bytes(4, "big") + b"\x00\x00" + payload

    ids = [f"chp{index}".encode("ascii") + b"\x00" for index in range(len(chapters))]
    out = b""
    # The entry count is one byte. Past that, players still find the CHAP frames.
    if len(ids) <= 255:
        out += frame(b"CTOC", b"toc\x00\x03" + bytes([len(ids)]) + b"".join(ids))
    for ident, (title, start, end) in zip(ids, chapters):
        times = start.to_bytes(4, "big") + end.to_bytes(4, "big") + b"\xff" * 8
        out += frame(b"CHAP", ident + times + _id3_frame("TIT2", title))
    return out


def _pcm16(samples: np.ndarray, sample_rate: int, target_rate: int = 24000) -> bytes:
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not audio.size:
        return b""
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    if sample_rate != target_rate:
        duration = audio.size / float(sample_rate)
        target_length = max(1, int(round(duration * target_rate)))
        source_x = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
        target_x = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
        audio = np.interp(target_x, source_x, audio).astype(np.float32)
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767.0).astype(np.int16).tobytes()


def _make_encoder(bitrate: int):
    import lameenc

    encoder = lameenc.Encoder()
    encoder.set_bit_rate(bitrate)
    encoder.set_in_sample_rate(24000)
    encoder.set_channels(1)
    encoder.set_quality(2)
    return encoder


def _atomic_write_mp3(path: Path, header: bytes, chunks: Iterable[bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(raw_tmp)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(header)
            for block in chunks:
                if block:
                    handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def write_mp3(
    path: Path,
    samples: np.ndarray,
    sample_rate: int,
    *,
    title: str,
    album: str,
    track: int,
    total: int,
    bitrate: int = 64,
) -> None:
    pcm = _pcm16(samples, sample_rate)
    encoder = _make_encoder(bitrate)
    header = id3v2_tag(title, album, track, total)
    _atomic_write_mp3(path, header, (encoder.encode(pcm), encoder.flush()))


def join_mp3(
    path: Path,
    parts: list[tuple[str, Path]],
    *,
    title: str,
    album: str,
    gap_seconds: float = 0.6,
    bitrate: int = 64,
) -> None:
    """Join ``(chapter title, mp3)`` parts written by this module into one MP3 with chapter marks.

    The parts are constant bit rate, so bytes give the exact time of each chapter,
    and each was encoded on its own, so no frame depends on the part before it.
    """
    encoder = _make_encoder(bitrate)
    gap = encoder.encode(_pcm16(np.zeros(int(24000 * gap_seconds), dtype=np.float32), 24000)) + encoder.flush()
    marks: list[tuple[str, int, int]] = []
    offset = 0
    for index, (chapter_title, part) in enumerate(parts):
        start = offset
        offset += part.stat().st_size - id3_size(part) + (len(gap) if index + 1 < len(parts) else 0)
        marks.append((chapter_title, start * 8 // bitrate, offset * 8 // bitrate))

    def blocks() -> Iterable[bytes]:
        for index, (_title, part) in enumerate(parts):
            if index:
                yield gap
            yield from _audio_blocks(part)

    _atomic_write_mp3(path, id3v2_tag(title, album, 1, 1, marks), blocks())


def write_mp3_stream(
    path: Path,
    chunks: Iterable[tuple[np.ndarray, int]],
    *,
    title: str,
    album: str,
    track: int,
    total: int,
    bitrate: int = 64,
) -> bool:
    """Stream float32 audio chunks to an MP3 file without buffering a whole chapter."""
    encoder = _make_encoder(bitrate)
    header = id3v2_tag(title, album, track, total)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(raw_tmp)
    wrote_audio = False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(header)
            for samples, sample_rate in chunks:
                pcm = _pcm16(samples, sample_rate)
                if not pcm:
                    continue
                wrote_audio = True
                encoded = encoder.encode(pcm)
                if encoded:
                    handle.write(encoded)
            if wrote_audio:
                tail = encoder.flush()
                if tail:
                    handle.write(tail)
                handle.flush()
                os.fsync(handle.fileno())
        if not wrote_audio:
            tmp.unlink(missing_ok=True)
            return False
        os.replace(tmp, path)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
