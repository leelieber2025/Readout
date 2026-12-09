"""Speak text one chunk at a time with decoupled synthesis and playback."""

from __future__ import annotations

import queue
import threading
from typing import Callable

import numpy as np

from readout.audio import write_wav
from readout.chunker import split_for_speech
from readout.engines.base import AudioChunk, Engine
from readout.logutil import get_logger, logged_thread
from readout.player import MemoryPlayer, PcmPlayer

_SENTINEL = object()


class Speaker:
    def __init__(
        self,
        player_factory: Callable[[], PcmPlayer] | None = None,
        on_state_change: Callable[[str], None] | None = None,
    ) -> None:
        self._player_factory = player_factory
        self._on_state_change = on_state_change
        self._lock = threading.Lock()
        self._op_lock = threading.Lock()
        self._stop = threading.Event()
        self._unpaused = threading.Event()
        self._unpaused.set()
        self._threads: list[threading.Thread] = []
        self._player: PcmPlayer | None = None
        self._generation = 0
        self.active = False
        self.paused = False
        self.last_error: str | None = None

    def _emit_state(self, state: str) -> None:
        cb = self._on_state_change
        if cb is not None:
            try:
                cb(state)
            except Exception:
                get_logger().exception("state callback failed")

    def start(
        self,
        text: str,
        engine: Engine,
        voice: str,
        speed: float,
        *,
        clean_pdf: bool = True,
    ) -> None:
        with self._op_lock:
            self._stop_locked()
            stop = threading.Event()
            unpaused = threading.Event()
            unpaused.set()
            audio_q: queue.Queue[AudioChunk | object] = queue.Queue(maxsize=4)
            with self._lock:
                self._generation += 1
                generation = self._generation
                self._stop = stop
                self._unpaused = unpaused
                self.active = True
                self.paused = False
                self.last_error = None
            producer = logged_thread(
                self._produce,
                name="readout-synth",
                args=(text, engine, voice, speed, clean_pdf, stop, unpaused, audio_q, generation),
            )
            consumer = logged_thread(
                self._consume,
                name="readout-play",
                args=(stop, unpaused, audio_q, generation),
            )
            with self._lock:
                self._threads = [producer, consumer]
            self._emit_state("speaking")
            producer.start()
            consumer.start()

    def pause(self) -> bool:
        with self._lock:
            if not self.active or self.paused:
                return False
            self.paused = True
            self._unpaused.clear()
            player = self._player
        if player is not None:
            try:
                player.pause()
            except Exception:
                get_logger().exception("player pause failed")
        self._emit_state("paused")
        return True

    def resume(self) -> bool:
        with self._lock:
            if not self.active or not self.paused:
                return False
            self.paused = False
            self._unpaused.set()
            player = self._player
        if player is not None:
            try:
                player.resume()
            except Exception:
                get_logger().exception("player resume failed")
        self._emit_state("speaking")
        return True

    def toggle_pause(self) -> str | None:
        with self._lock:
            if not self.active:
                return None
            should_resume = self.paused
        if should_resume:
            return "speaking" if self.resume() else None
        return "paused" if self.pause() else None

    def stop(self) -> None:
        with self._op_lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        with self._lock:
            stop = self._stop
            unpaused = self._unpaused
            player = self._player
            threads = list(self._threads)
            self.paused = False
        stop.set()
        unpaused.set()
        if player is not None:
            try:
                player.stop()
            except Exception:
                get_logger().exception("player stop failed")
        current = threading.current_thread()
        for thread in threads:
            if thread is not current and thread.is_alive():
                thread.join(timeout=8)
        emit_idle = False
        with self._lock:
            if self.active:
                self.active = False
                self.paused = False
                self._player = None
                emit_idle = True
        if emit_idle:
            self._emit_state("idle")

    def _put_chunk(
        self,
        audio_q: queue.Queue[AudioChunk | object],
        item: AudioChunk | object,
        stop: threading.Event,
    ) -> bool:
        while not stop.is_set():
            try:
                audio_q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _produce(
        self,
        text: str,
        engine: Engine,
        voice: str,
        speed: float,
        clean_pdf: bool,
        stop: threading.Event,
        unpaused: threading.Event,
        audio_q: queue.Queue[AudioChunk | object],
        generation: int,
    ) -> None:
        logger = get_logger()
        try:
            chunks = split_for_speech(text, clean_pdf=clean_pdf)
            if not chunks:
                logger.info("nothing to read")
                return
            logger.info("reading %s chunk(s), %s characters", len(chunks), sum(map(len, chunks)))
            for index, sentence in enumerate(chunks, start=1):
                if stop.is_set():
                    break
                logger.info("chunk %s/%s (%s chars)", index, len(chunks), len(sentence))
                for audio in engine.synthesize(sentence, voice, speed, stop):
                    if stop.is_set():
                        break
                    if not self._put_chunk(audio_q, audio, stop):
                        break
                if stop.is_set():
                    break
        except Exception as exc:
            self.last_error = str(exc)
            logger.exception("speech failed")
        finally:
            # Always wake the consumer so it can close cleanly.
            while True:
                try:
                    audio_q.put_nowait(_SENTINEL)
                    break
                except queue.Full:
                    try:
                        audio_q.get_nowait()
                    except queue.Empty:
                        pass

    def _consume(
        self,
        stop: threading.Event,
        unpaused: threading.Event,
        audio_q: queue.Queue[AudioChunk | object],
        generation: int,
    ) -> None:
        logger = get_logger()
        player = self._player_factory() if self._player_factory else _default_player()
        with self._lock:
            if self._generation != generation:
                stale = True
            else:
                stale = False
                self._player = player
                if self.paused:
                    player.pause()
        if stale:
            try:
                player.close()
            except Exception:
                logger.exception("stale player close failed")
            return
        try:
            while not stop.is_set():
                try:
                    item = audio_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is _SENTINEL:
                    break
                while not unpaused.is_set() and not stop.is_set():
                    unpaused.wait(timeout=0.05)
                if stop.is_set():
                    break
                assert isinstance(item, AudioChunk)
                player.write(item.samples, item.sample_rate)
        except Exception as exc:
            self.last_error = str(exc)
            logger.exception("playback failed")
        finally:
            try:
                player.close()
            except Exception:
                logger.exception("player close failed")
            became_idle = False
            with self._lock:
                if self._generation == generation:
                    self.active = False
                    self.paused = False
                    self._player = None
                    became_idle = True
            if became_idle:
                self._emit_state("idle")


def _default_player() -> PcmPlayer:
    from readout.player import make_player

    return make_player()


def render_to_wav(
    engine: Engine,
    text: str,
    voice: str,
    speed: float,
    path,
    *,
    clean_pdf: bool = True,
) -> tuple[float, float]:
    """Synthesize every chunk in order and write one WAV. Returns (seconds, rms)."""
    from readout.audio import rms

    player = MemoryPlayer()
    stop = threading.Event()
    rate = 24000
    for sentence in split_for_speech(text, clean_pdf=clean_pdf):
        for audio in engine.synthesize(sentence, voice, speed, stop):
            player.write(audio.samples, audio.sample_rate)
            rate = audio.sample_rate
    samples, rate = player.audio()
    write_wav(path, samples, rate)
    seconds = float(samples.size) / float(rate) if rate else 0.0
    return seconds, rms(samples)


def concat_chunks(chunks: list[np.ndarray]) -> np.ndarray:
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate([np.asarray(chunk, dtype=np.float32).reshape(-1) for chunk in chunks])
