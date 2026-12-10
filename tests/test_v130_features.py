"""Unit tests for v1.3.0 features (EPUB, PDF header/footer strip, merge MP3, skip/prev, benchmark)."""

from __future__ import annotations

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

from readout.config import Config, config_from_dict  # noqa: E402
from readout.convert import convert_document  # noqa: E402
from readout.documents import chapters_from_path, strip_repeating_headers_footers  # noqa: E402
from readout.engines.base import AudioChunk  # noqa: E402
from readout.engines.kokoro import KokoroEngine  # noqa: E402
from readout.hotkeys import parse_hotkey  # noqa: E402
from readout.player import MemoryPlayer  # noqa: E402
from readout.speaker import Speaker  # noqa: E402


def _make_sample_epub(dest: Path) -> None:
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
        '<item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="ch2" href="ch2.xhtml" media-type="application/xhtml+xml"/>'
        "</manifest>"
        "<spine><itemref idref=\"ch1\"/><itemref idref=\"ch2\"/></spine>"
        "</package>"
    )
    ch1 = "<html><head><title>First</title></head><body><h1>Dawn</h1><p>First chapter text.</p></body></html>"
    ch2 = "<html><head><title>Second Chapter</title></head><body><p>Second chapter text.</p></body></html>"
    with zipfile.ZipFile(dest, "w") as zf:
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/ch1.xhtml", ch1)
        zf.writestr("OEBPS/ch2.xhtml", ch2)


class V130DocumentTests(unittest.TestCase):
    def test_epub_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            epub = Path(tmp) / "book.epub"
            _make_sample_epub(epub)
            chapters = chapters_from_path(epub)
        self.assertEqual([c.title for c in chapters], ["Dawn", "Second Chapter"])
        self.assertIn("First chapter text.", chapters[0].text)
        self.assertIn("Second chapter text.", chapters[1].text)

    def test_strip_repeating_headers_and_footers(self) -> None:
        pages = [
            "My Great Book\nPage one body text.\nPage 1 of 4",
            "My Great Book\nPage two body text.\nPage 2 of 4",
            "My Great Book\nPage three body text.\nPage 3 of 4",
            "My Great Book\nPage four body text.\nPage 4 of 4",
        ]
        cleaned = strip_repeating_headers_footers(pages)
        for idx, page in enumerate(cleaned, start=1):
            self.assertNotIn("My Great Book", page)
            self.assertNotIn(f"Page {idx} of 4", page)
            self.assertIn("body text.", page)

    def test_merge_mp3_and_playlist(self) -> None:
        class FakeEngine:
            id = "kokoro"

            def synthesize(self, text, voice, speed, stop):
                yield AudioChunk(samples=np.full(2400, 0.1, dtype=np.float32), sample_rate=24000)

        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "story.txt"
            doc.write_text("# One\nAlpha.\n\n# Two\nBeta.\n", encoding="utf-8")
            with mock.patch("readout.mp3encode._make_encoder") as make_enc:
                enc = SimpleNamespace(encode=lambda b: b"\xff\xfb" + b[:16], flush=lambda: b"")
                make_enc.return_value = enc
                split_files = convert_document(doc, FakeEngine(), "af_heart", 1.0, merge=False)
                self.assertEqual(len(split_files), 2)
                playlist = (Path(tmp) / "story (audio)" / "playlist.m3u8").read_text(encoding="utf-8")
                self.assertIn("01 - One.mp3", playlist)
                self.assertIn("02 - Two.mp3", playlist)

                merged_dir = Path(tmp) / "merged"
                merged_files = convert_document(
                    doc, FakeEngine(), "af_heart", 1.0, output_parent=merged_dir, merge=True
                )
                self.assertEqual(len(merged_files), 1)
                self.assertEqual(merged_files[0].name, "story.mp3")

    def test_real_pdf_extraction_if_pypdfium2_available(self) -> None:
        try:
            import pypdfium2  # noqa: F401
        except ImportError:
            self.skipTest("pypdfium2 not installed in this environment")
        # Minimal valid single-page PDF with text "Hello PDF World"
        pdf_bytes = (
            b"%PDF-1.4\n"
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
            b"4 0 obj << /Length 46 >> stream\nBT /F1 12 Tf 20 100 Td (Hello PDF World) Tj ET\nendstream endobj\n"
            b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
            b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
            b"0000000115 00000 n \n0000000241 00000 n \n0000000338 00000 n \n"
            b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n408\n%%EOF\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "hello.pdf"
            pdf.write_bytes(pdf_bytes)
            chapters = chapters_from_path(pdf)
        self.assertEqual(len(chapters), 1)
        self.assertIn("Hello PDF World", chapters[0].text)

    def test_long_chapter_over_30k_chars_is_not_truncated(self) -> None:
        seen_chars = 0

        class CountingEngine:
            id = "phonon"

            def synthesize(self, text, voice, speed, stop):
                nonlocal seen_chars
                seen_chars += len(text)
                yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)

        long_text = ("This is a full sentence for a long chapter. " * 1000).strip()
        self.assertGreater(len(long_text), 40000)
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "long.txt"
            doc.write_text(long_text, encoding="utf-8")
            with mock.patch("readout.mp3encode._make_encoder") as make_enc:
                enc = SimpleNamespace(encode=lambda b: b"\xff\xfb" + b[:8], flush=lambda: b"")
                make_enc.return_value = enc
                written = convert_document(doc, CountingEngine(), "Easton", 1.0)
        self.assertEqual(len(written), 1)
        self.assertGreater(seen_chars, 40000)


class V130PlaybackAndConfigTests(unittest.TestCase):
    def test_arrow_hotkeys_and_config_fields(self) -> None:
        _mods, vk_left = parse_hotkey("ctrl+alt+left")
        _mods2, vk_right = parse_hotkey("ctrl+alt+right")
        self.assertEqual(vk_left, 0x25)
        self.assertEqual(vk_right, 0x27)
        cfg = config_from_dict({"convert_merge_mp3": True, "hotkey_next": "ctrl+alt+pagedown"})
        self.assertTrue(cfg.convert_merge_mp3)
        self.assertEqual(cfg.hotkey_next, "ctrl+alt+pagedown")
        self.assertEqual(Config().hotkey_prev, "ctrl+alt+left")

    def test_speaker_skip_next_and_prev_sentence(self) -> None:
        spoken: list[str] = []
        first_started = threading.Event()
        second_started = threading.Event()

        class SlowEngine:
            def synthesize(self, text, voice, speed, stop):
                spoken.append(text)
                if "First" in text:
                    first_started.set()
                    for _ in range(40):
                        if stop.is_set():
                            return
                        time.sleep(0.01)
                elif "Second" in text:
                    second_started.set()
                yield AudioChunk(samples=np.zeros(480, dtype=np.float32), sample_rate=24000)

        speaker = Speaker(player_factory=MemoryPlayer)
        speaker.start("First sentence. Second sentence.", SlowEngine(), "Easton", 1.0)
        self.assertTrue(first_started.wait(timeout=2.0))
        self.assertTrue(speaker.skip_next())
        self.assertTrue(second_started.wait(timeout=2.0))
        speaker.stop()
        self.assertIn("Second sentence.", spoken)

    def test_kokoro_bench_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "kokoro_bench.json"
            engine = KokoroEngine(Path(tmp) / "m.onnx", Path(tmp) / "v.npz", bench_cache=cache)
            self.assertIsNone(engine._read_bench("dml:0"))
            engine._write_bench("dml:0", {"winner": "cpu", "dml_ms": 420, "cpu_ms": 180})
            loaded = engine._read_bench("dml:0")
            self.assertEqual(loaded, {"winner": "cpu", "dml_ms": 420, "cpu_ms": 180})


if __name__ == "__main__":
    unittest.main()
