"""Playback. Windows uses winmm so no extra audio DLL is required."""

from __future__ import annotations

import sys
import threading
import time
from typing import Protocol

import numpy as np

from readout.audio import float_to_int16
from readout.logutil import get_logger


class PcmPlayer(Protocol):
    @property
    def paused(self) -> bool: ...

    def write(self, samples: np.ndarray, sample_rate: int, *, chunk_index: int | None = None) -> None: ...

    def pause(self) -> None: ...

    def resume(self) -> None: ...

    def stop(self) -> None: ...

    def close(self) -> None: ...


class MemoryPlayer:
    """Collects audio. Used by tests and by ``--out`` file rendering."""

    def __init__(self) -> None:
        self.parts: list[np.ndarray] = []
        self.sample_rate: int | None = None
        self._stopped = False
        self._paused = False
        self._current_chunk_index: int | None = None

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def current_chunk_index(self) -> int | None:
        return self._current_chunk_index

    def write(self, samples: np.ndarray, sample_rate: int, *, chunk_index: int | None = None) -> None:
        if self._stopped:
            return
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return
        if chunk_index is not None:
            self._current_chunk_index = chunk_index
        self.parts.append(audio)
        self.sample_rate = int(sample_rate)

    def pause(self) -> None:
        if not self._stopped:
            self._paused = True

    def resume(self) -> None:
        self._paused = False

    def stop(self) -> None:
        self._stopped = True
        self._paused = False

    def close(self) -> None:
        return None

    def audio(self) -> tuple[np.ndarray, int]:
        rate = self.sample_rate or 24000
        if not self.parts:
            return np.zeros(0, dtype=np.float32), rate
        return np.concatenate(self.parts), rate


class WaveOutPlayer:
    """Queued PCM through winmm. ``stop`` calls waveOutReset immediately."""

    def __init__(self, max_inflight: int = 6) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WaveOutPlayer is only available on Windows")
        self._max = max_inflight
        self._lock = threading.Lock()
        self._stopped = False
        self._paused = False
        self._hwo = None
        self._rate: int | None = None
        self._inflight: list[tuple[object, bytes, int | None, float]] = []
        self._last_finished_index: int | None = None
        self._winmm = None

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def current_chunk_index(self) -> int | None:
        with self._lock:
            self._reap()
            for _header, _payload, idx, _dur in self._inflight:
                if idx is not None:
                    return idx
            return self._last_finished_index

    def _open(self, sample_rate: int) -> None:
        import ctypes

        from readout.winapi import WAVEFORMATEX, WAVEHDR, bind, winmm

        bind()
        self._winmm = winmm
        self._WAVEHDR = WAVEHDR
        self._WHDR_DONE = 0x00000001
        handle = ctypes.c_void_p()
        fmt = WAVEFORMATEX()
        fmt.wFormatTag = 1
        fmt.nChannels = 1
        fmt.nSamplesPerSec = int(sample_rate)
        fmt.wBitsPerSample = 16
        fmt.nBlockAlign = 2
        fmt.nAvgBytesPerSec = int(sample_rate) * 2
        fmt.cbSize = 0
        code = winmm.waveOutOpen(
            ctypes.byref(handle),
            0xFFFFFFFF,
            ctypes.byref(fmt),
            None,
            None,
            0,
        )
        if code != 0:
            raise RuntimeError(f"waveOutOpen failed with code {code}")
        self._hwo = handle
        self._rate = int(sample_rate)
        if self._paused:
            pause_code = winmm.waveOutPause(self._hwo)
            if pause_code != 0:
                get_logger().warning("waveOutPause after open returned %s", pause_code)
        get_logger().info("waveOut open %s Hz mono", sample_rate)

    def _reap(self) -> None:
        winmm = self._winmm
        if self._hwo is None or winmm is None:
            return
        still = []
        for header, payload, chunk_index, duration in self._inflight:
            if header.dwFlags & self._WHDR_DONE:
                winmm.waveOutUnprepareHeader(self._hwo, ctypes_byref(header), ctypes_sizeof(header))
                if chunk_index is not None:
                    self._last_finished_index = chunk_index
            else:
                still.append((header, payload, chunk_index, duration))
        self._inflight = still

    def write(self, samples: np.ndarray, sample_rate: int, *, chunk_index: int | None = None) -> None:
        import ctypes

        with self._lock:
            if self._stopped:
                return
            if self._hwo is None:
                self._open(sample_rate)
            elif self._rate != int(sample_rate):
                self._reset_locked()
                self._close_device()
                self._open(sample_rate)
            payload = float_to_int16(samples)
            if not payload:
                return
            self._reap()
            while len(self._inflight) >= self._max and not self._stopped:
                self._lock.release()
                try:
                    time.sleep(0.02)
                finally:
                    self._lock.acquire()
                if self._stopped or self._hwo is None:
                    return
                self._reap()
            if self._stopped or self._hwo is None:
                return
            header = self._WAVEHDR()
            buffer = ctypes.create_string_buffer(payload)
            header.lpData = ctypes.addressof(buffer)
            header.dwBufferLength = len(payload)
            winmm = self._winmm
            if winmm.waveOutPrepareHeader(self._hwo, ctypes.byref(header), ctypes.sizeof(header)) != 0:
                raise RuntimeError("waveOutPrepareHeader failed")
            if winmm.waveOutWrite(self._hwo, ctypes.byref(header), ctypes.sizeof(header)) != 0:
                winmm.waveOutUnprepareHeader(self._hwo, ctypes.byref(header), ctypes.sizeof(header))
                raise RuntimeError("waveOutWrite failed")
            duration = len(payload) / (2.0 * float(self._rate or sample_rate))
            self._inflight.append((header, buffer, chunk_index, duration))

    def _reset_locked(self) -> None:
        if self._hwo is not None and self._winmm is not None:
            self._winmm.waveOutReset(self._hwo)
            deadline = time.monotonic() + 1.0
            self._reap()
            while self._inflight and time.monotonic() < deadline:
                time.sleep(0.01)
                self._reap()

    def _close_device(self) -> None:
        if self._hwo is not None and self._winmm is not None:
            code = self._winmm.waveOutClose(self._hwo)
            if code != 0:
                get_logger().warning("waveOutClose returned %s (inflight=%s)", code, len(self._inflight))
        self._hwo = None
        self._rate = None

    def pause(self) -> None:
        with self._lock:
            if self._stopped or self._paused:
                return
            self._paused = True
            if self._hwo is not None and self._winmm is not None:
                self._winmm.waveOutPause(self._hwo)

    def resume(self) -> None:
        with self._lock:
            if self._stopped or not self._paused:
                return
            self._paused = False
            if self._hwo is not None and self._winmm is not None:
                self._winmm.waveOutRestart(self._hwo)

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            self._paused = False
            self._reset_locked()

    def close(self) -> None:
        with self._lock:
            if not self._stopped:
                last_head = self._inflight[0][0] if self._inflight else None
                stalled_seconds = 0.0
                while self._inflight and self._hwo is not None and not self._stopped:
                    self._reap()
                    if not self._inflight or self._stopped:
                        break
                    head_entry = self._inflight[0]
                    head_header = head_entry[0]
                    head_duration = float(head_entry[3]) if len(head_entry) > 3 else 0.0
                    head_timeout = max(30.0, head_duration + 15.0)
                    if head_header is not last_head:
                        last_head = head_header
                        stalled_seconds = 0.0
                    elif not self._paused:
                        stalled_seconds += 0.02
                        if stalled_seconds >= head_timeout:
                            get_logger().warning(
                                "waveOut drain stalled for %.1fs (device disconnected?); resetting",
                                stalled_seconds,
                            )
                            break
                    self._lock.release()
                    try:
                        time.sleep(0.02)
                    finally:
                        self._lock.acquire()
            self._reset_locked()
            self._close_device()


def ctypes_byref(obj):
    import ctypes

    return ctypes.byref(obj)


def ctypes_sizeof(obj):
    import ctypes

    return ctypes.sizeof(obj)


def make_player() -> PcmPlayer:
    if sys.platform == "win32":
        return WaveOutPlayer()
    return MemoryPlayer()
