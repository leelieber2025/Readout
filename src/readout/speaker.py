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
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self._player_factory = player_factory
        self._on_state_change = on_state_change
        self._on_error = on_error
        self._lock = threading.Lock()
        self._op_lock = threading.Lock()
        self._stop = threading.Event()
        self._unpaused = threading.Event()
        self._unpaused.set()
        self._threads: list[threading.Thread] = []
        self._player: PcmPlayer | None = None
        self._generation = 0
        self._chunks: list[str] = []
        self._chunk_index = 0
        self._session_params: tuple[Engine, str, float] | None = None
        self._repeat = False
        self.active = False
        self.paused = False
        self.last_error: str | None = None

    @property
    def repeat(self) -> bool:
        with self._lock:
            return self._repeat

    def set_repeat(self, enabled: bool) -> None:
        with self._lock:
            self._repeat = bool(enabled)

    def _emit_state(self, state: str) -> None:
        cb = self._on_state_change
        if cb is not None:
            try:
                cb(state)
            except Exception:
                get_logger().exception("state callback failed")

    def _emit_error(self, message: str) -> None:
        cb = self._on_error
        if cb is not None:
            try:
                cb(message)
            except Exception:
                get_logger().exception("error callback failed")

    def start(
        self,
        text: str,
        engine: Engine,
        voice: str,
        speed: float,
        *,
        clean_pdf: bool = True,
        repeat: bool | None = None,
    ) -> None:
        chunks = split_for_speech(text, max_total=None, clean_pdf=clean_pdf)
        with self._op_lock:
            if repeat is not None:
                with self._lock:
                    self._repeat = bool(repeat)
            self._start_chunks_locked(chunks, 0, engine, voice, speed)

    def _start_chunks_locked(
        self,
        chunks: list[str],
        start_index: int,
        engine: Engine,
        voice: str,
        speed: float,
    ) -> None:
        self._stop_locked()
        stop = threading.Event()
        unpaused = threading.Event()
        unpaused.set()
        audio_q: queue.Queue[tuple[int, AudioChunk] | object] = queue.Queue(maxsize=4)
        with self._lock:
            self._generation += 1
            generation = self._generation
            self._stop = stop
            self._unpaused = unpaused
            self._chunks = list(chunks)
            self._chunk_index = start_index
            self._session_params = (engine, voice, speed)
            self.active = True
            self.paused = False
            self.last_error = None
        producer = logged_thread(
            self._produce,
            name="readout-synth",
            args=(chunks, start_index, engine, voice, speed, stop, unpaused, audio_q, generation),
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

    def _active_chunk_index_locked(self) -> int:
        player = self._player
        if player is not None:
            played = getattr(player, "current_chunk_index", None)
            if isinstance(played, int):
                return played
        return self._chunk_index

    def skip_next(self) -> bool:
        """Jump to the next sentence while speaking. Returns False if nothing left."""
        with self._op_lock:
            with self._lock:
                if not self.active or not self._chunks or self._session_params is None:
                    return False
                target = self._active_chunk_index_locked() + 1
                chunks = list(self._chunks)
                engine, voice, speed = self._session_params
                repeat = self._repeat
            if target >= len(chunks):
                if repeat:
                    target = 0
                else:
                    self._stop_locked()
                    return False
            self._start_chunks_locked(chunks, target, engine, voice, speed)
            return True

    def prev_sentence(self) -> bool:
        """Repeat the previous sentence (or restart the first) while speaking."""
        with self._op_lock:
            with self._lock:
                if not self.active or not self._chunks or self._session_params is None:
                    return False
                target = max(0, self._active_chunk_index_locked() - 1)
                chunks = list(self._chunks)
                engine, voice, speed = self._session_params
            self._start_chunks_locked(chunks, target, engine, voice, speed)
            return True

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
        chunks: list[str],
        start_index: int,
        engine: Engine,
        voice: str,
        speed: float,
        stop: threading.Event,
        unpaused: threading.Event,
        audio_q: queue.Queue[tuple[int, AudioChunk] | object],
        generation: int,
    ) -> None:
        logger = get_logger()
        try:
            if not chunks or start_index >= len(chunks):
                logger.info("nothing to read")
                return
            logger.info(
                "reading %s chunk(s) from %s, %s characters",
                len(chunks),
                start_index + 1,
                sum(map(len, chunks[start_index:])),
            )
            cur_start = start_index
            while not stop.is_set():
                produced_any = False
                for idx in range(cur_start, len(chunks)):
                    sentence = chunks[idx]
                    if stop.is_set():
                        break
                    logger.info("chunk %s/%s (%s chars)", idx + 1, len(chunks), len(sentence))
                    for audio in engine.synthesize(sentence, voice, speed, stop):
                        if stop.is_set():
                            break
                        produced_any = True
                        if not self._put_chunk(audio_q, (idx, audio), stop):
                            break
                    if stop.is_set():
                        break
                if stop.is_set() or not produced_any or not self.repeat:
                    break
                cur_start = 0
                logger.info("repeating %s chunk(s)", len(chunks))
        except Exception as exc:
            self.last_error = str(exc)
            logger.exception("speech failed")
            self._emit_error(self.last_error)
        finally:
            # On normal completion, wait for queue space so no audio chunk is dropped.
            # On cancel or consumer failure (stop.is_set()), exit immediately without blocking.
            self._put_chunk(audio_q, _SENTINEL, stop)

    def _consume(
        self,
        stop: threading.Event,
        unpaused: threading.Event,
        audio_q: queue.Queue[tuple[int, AudioChunk] | object],
        generation: int,
    ) -> None:
        logger = get_logger()
        player: PcmPlayer | None = None
        stale = False
        try:
            player = self._player_factory() if self._player_factory else _default_player()
            with self._lock:
                if self._generation != generation:
                    stale = True
                else:
                    self._player = player
                    if self.paused:
                        player.pause()
            if stale:
                return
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
                assert isinstance(item, tuple)
                idx, chunk = item
                with self._lock:
                    if self._generation == generation:
                        self._chunk_index = idx
                try:
                    player.write(chunk.samples, chunk.sample_rate, chunk_index=idx)
                except TypeError:
                    player.write(chunk.samples, chunk.sample_rate)
        except Exception as exc:
            self.last_error = str(exc)
            stop.set()
            logger.exception("playback failed")
            self._emit_error(self.last_error)
        finally:
            if not stale:
                stop.set()
            if player is not None:
                try:
                    player.close()
                except Exception:
                    logger.exception("player close failed")
            if not stale:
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
    max_total: int | None = None,
) -> tuple[float, float]:
    """Synthesize every chunk in order and write one WAV. Returns (seconds, rms)."""
    from readout.audio import rms

    player = MemoryPlayer()
    stop = threading.Event()
    rate = 24000
    for sentence in split_for_speech(text, max_total=max_total, clean_pdf=clean_pdf):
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
