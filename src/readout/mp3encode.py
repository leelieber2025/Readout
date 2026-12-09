"""Encode 24 kHz mono float audio to MP3 and attach a small ID3v2 tag."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _id3_frame(frame_id: str, text: str) -> bytes:
    payload = b"\x01" + text.encode("utf-16")
    # ID3v2.3 frame size is a big-endian integer, not synchsafe.
    return frame_id.encode("ascii") + len(payload).to_bytes(4, "big") + b"\x00\x00" + payload


def id3v2_tag(title: str, album: str, track: int, total: int) -> bytes:
    frames = _id3_frame("TIT2", title) + _id3_frame("TALB", album) + _id3_frame("TRCK", f"{track}/{total}")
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


def _pcm16(samples: np.ndarray, sample_rate: int, target_rate: int = 24000) -> bytes:
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if sample_rate != target_rate and audio.size:
        duration = audio.size / float(sample_rate)
        target_length = max(1, int(round(duration * target_rate)))
        source_x = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
        target_x = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
        audio = np.interp(target_x, source_x, audio).astype(np.float32)
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767.0).astype(np.int16).tobytes()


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
    import lameenc

    pcm = _pcm16(samples, sample_rate)
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(bitrate)
    encoder.set_in_sample_rate(24000)
    encoder.set_channels(1)
    encoder.set_quality(2)
    payload = encoder.encode(pcm) + encoder.flush()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(id3v2_tag(title, album, track, total) + payload)
