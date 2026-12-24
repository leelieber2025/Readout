"""Integrity regression tests for v1.3.1 (bugs #1-#6)."""

from __future__ import annotations

import queue
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from readout.convert import convert_document, plan_output_dirs  # noqa: E402
from readout.documents import chapters_from_path  # noqa: E402
from readout.engines.base import AudioChunk  # noqa: E402
from readout.speaker import Speaker, _SENTINEL  # noqa: E402


class LongChapterIntegrityTests(unittest.TestCase):
    def test_end_marker_reaches_engine_for_split_and_merged_mp3(self) -> None:
        long_text = ("Hello world. " * 3000) + "END_MARKER."
        self.assertGreater(len(long_text), 39000)
        for merge in (False, True):
            seen: list[str] = []

            class RecordingEngine:
                id = "phonon"

                def synthesize(self, text, voice, speed, stop):
                    seen.append(text)
                    yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)

            with tempfile.TemporaryDirectory() as tmp:
                doc = Path(tmp) / "long.txt"
                doc.write_text(long_text, encoding="utf-8")
                with mock.patch("readout.mp3encode._make_encoder") as make_enc:
                    enc = SimpleNamespace(encode=lambda b: b"\xff\xfb" + b[:8], flush=lambda: b"")
                    make_enc.return_value = enc
                    written = convert_document(doc, RecordingEngine(), "Easton", 1.0, merge=merge)
            self.assertEqual(len(written), 1)
            self.assertTrue(any("END_MARKER" in item for item in seen), f"END_MARKER missing (merge={merge})")


class SpeakerLifecycleIntegrityTests(unittest.TestCase):
    def test_normal_completion_never_drops_audio_when_queue_full(self) -> None:
        speaker = Speaker()
        audio_q: queue.Queue = queue.Queue(maxsize=4)
        stop = threading.Event()
        unpaused = threading.Event()
        unpaused.set()

        class FourChunkEngine:
            def synthesize(self, text, voice, speed, stop_ev):
                for i in range(4):
                    yield AudioChunk(samples=np.array([float(i)], dtype=np.float32), sample_rate=24000)

        t = threading.Thread(
            target=speaker._produce,
            args=(["One."], 0, FourChunkEngine(), "Easton", 1.0, stop, unpaused, audio_q, 1),
        )
        t.start()
        # Wait until producer fills the 4-item queue and blocks waiting to enqueue _SENTINEL.
        deadline = time.monotonic() + 2.0
        while audio_q.qsize() < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(audio_q.qsize(), 4)
        self.assertTrue(t.is_alive())

        received: list[float] = []
        while True:
            item = audio_q.get(timeout=2.0)
            if item is _SENTINEL:
                break
            _idx, chunk = item
            received.append(float(chunk.samples[0]))
        t.join(timeout=2.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(received, [0.0, 1.0, 2.0, 3.0])

    def test_player_write_failure_stops_producer_and_allows_next_run(self) -> None:
        lock = threading.Lock()
        generator_closed = threading.Event()

        class LockedEngine:
            def synthesize(self, text, voice, speed, stop_ev):
                with lock:
                    try:
                        for i in range(20):
                            if stop_ev.is_set():
                                return
                            yield AudioChunk(samples=np.full(240, float(i), dtype=np.float32), sample_rate=24000)
                    finally:
                        generator_closed.set()

        class FailingPlayer:
            paused = False

            def write(self, samples, sample_rate, *, chunk_index=None):
                raise RuntimeError("device lost")

            def pause(self):
                pass

            def resume(self):
                pass

            def stop(self):
                pass

            def close(self):
                pass

        speaker = Speaker(player_factory=FailingPlayer)
        speaker.start("Hello world.", LockedEngine(), "Easton", 1.0)
        deadline = time.monotonic() + 3.0
        while (speaker.active or any(t.is_alive() for t in speaker._threads)) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(speaker.active)
        self.assertTrue(all(not t.is_alive() for t in speaker._threads))
        self.assertTrue(generator_closed.is_set())
        self.assertIn("device lost", speaker.last_error or "")
        # Lock must be released so subsequent synthesis can acquire it immediately.
        self.assertTrue(lock.acquire(blocking=False))
        lock.release()

    def test_skip_and_prev_use_played_index_not_submitted_index(self) -> None:
        submitted: list[int] = []
        played_index = 0
        all_submitted = threading.Event()
        release_drain = threading.Event()
        restarted_with: list[str] = []

        class BufferedAsyncPlayer:
            def __init__(self) -> None:
                self.paused = False

            @property
            def current_chunk_index(self) -> int:
                return played_index

            def write(self, samples, sample_rate, *, chunk_index=None) -> None:
                if chunk_index is not None:
                    submitted.append(chunk_index)
                    if len(submitted) >= 3:
                        all_submitted.set()

            def pause(self) -> None:
                self.paused = True

            def resume(self) -> None:
                self.paused = False

            def stop(self) -> None:
                release_drain.set()

            def close(self) -> None:
                release_drain.wait(timeout=2.0)

        class RecordingEngine:
            def synthesize(self, text, voice, speed, stop_ev):
                restarted_with.append(text)
                yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)

        speaker = Speaker(player_factory=BufferedAsyncPlayer)
        speaker.start("First. Second. Third.", RecordingEngine(), "Easton", 1.0)
        self.assertTrue(all_submitted.wait(timeout=2.0))
        # All 3 chunks submitted (chunk_index=2), but audio device is still playing chunk 0!
        self.assertEqual(submitted, [0, 1, 2])
        self.assertTrue(speaker.skip_next())
        deadline = time.monotonic() + 2.0
        while len(submitted) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        speaker.stop()
        # Should have jumped from played chunk 0 -> chunk 1 ("Second."), NOT stopped at end!
        self.assertEqual(submitted[3], 1)
        # Its audio was ready, so it came from the cache.
        self.assertEqual(restarted_with.count("Second."), 1)


class OutputCollisionAndEpubUriTests(unittest.TestCase):
    def test_plan_output_dirs_disambiguates_same_stem_and_clears_stale_mp3(self) -> None:
        parent = Path("/tmp/out")
        sources = [Path("/a/book.txt"), Path("/b/book.txt"), Path("/a/book.pdf")]
        planned = plan_output_dirs(sources, parent)
        self.assertEqual(len(set(planned.values())), 3)

        class FakeEngine:
            id = "phonon"

            def synthesize(self, text, voice, speed, stop):
                yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)

        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "doc.txt"
            doc.write_text("# One\nAlpha.\n\n# Two\nBeta.\n", encoding="utf-8")
            out_dir = Path(tmp) / "doc (audio)"
            with mock.patch("readout.mp3encode._make_encoder") as make_enc:
                enc = SimpleNamespace(encode=lambda b: b"\xff\xfb" + b[:8], flush=lambda: b"")
                make_enc.return_value = enc
                first = convert_document(doc, FakeEngine(), "Easton", 1.0, output_dir=out_dir)
                self.assertEqual(len(first), 2)
                # Re-convert with fewer chapters: old manifest-owned chapter 2 must be removed.
                doc.write_text("Only one chapter.", encoding="utf-8")
                written = convert_document(doc, FakeEngine(), "Easton", 1.0, output_dir=out_dir)
            self.assertEqual(len(written), 1)
            self.assertFalse(first[1].exists())

    def test_epub_percent_encoded_plus_non_ascii_and_fragment(self) -> None:
        container = (
            '<?xml version="1.0"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            "<rootfiles>"
            '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
            "</rootfiles></container>"
        )
        opf = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            "<manifest>"
            '<item id="c1" href="chapter%201+plus.xhtml#sec1" media-type="application/xhtml+xml"/>'
            '<item id="c2" href="caf%C3%A9.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c3" href="missing.xhtml" media-type="application/xhtml+xml"/>'
            "</manifest>"
            '<spine><itemref idref="c1"/><itemref idref="c2"/><itemref idref="c3"/></spine>'
            "</package>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            epub = Path(tmp) / "encoded.epub"
            with zipfile.ZipFile(epub, "w") as zf:
                zf.writestr("META-INF/container.xml", container)
                zf.writestr("OEBPS/content.opf", opf)
                zf.writestr("OEBPS/chapter 1+plus.xhtml", "<html><body><h1>One</h1><p>Space and plus ok.</p></body></html>")
                zf.writestr("OEBPS/café.xhtml", "<html><body><h1>Two</h1><p>Unicode path ok.</p></body></html>")
            chapters = chapters_from_path(epub)
        self.assertEqual([c.title for c in chapters], ["One", "Two"])
        self.assertIn("Space and plus ok.", chapters[0].text)
        self.assertIn("Unicode path ok.", chapters[1].text)


if __name__ == "__main__":
    unittest.main()
