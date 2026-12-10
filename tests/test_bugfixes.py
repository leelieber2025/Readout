"""Regression tests for 1.2.3 bug fixes. No speech models or Windows required."""

from __future__ import annotations

import math
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from readout.audio import float_to_int16  # noqa: E402
from readout.chapters import chapters_from_text  # noqa: E402
from readout.chunker import clean_text_for_speech, split_for_speech  # noqa: E402
from readout.config import config_from_dict, load_config  # noqa: E402
from readout.convert import (  # noqa: E402
    chapter_path,
    convert_document,
    parse_convert_invocation,
    safe_title,
)
from readout.documents import _chapters_from_outline, _pdf_outline  # noqa: E402
from readout.encoding import decode_text  # noqa: E402
from readout.engines.base import AudioChunk  # noqa: E402
from readout.engines.phonon import speed_to_duration_delta  # noqa: E402
from readout.engines.providers import choose_providers  # noqa: E402
from readout.hotkeys import parse_hotkey  # noqa: E402
from readout.player import MemoryPlayer  # noqa: E402
from readout.speaker import Speaker  # noqa: E402
from readout.startup import registered_path, same_exe, startup_state  # noqa: E402


class ChapterAndDocumentFixTests(unittest.TestCase):
    def test_standalone_chapter_and_part_headings(self) -> None:
        text = "Chapter 1\nFirst body.\n\nPart I\nSecond body.\n"
        chapters = chapters_from_text(text)
        self.assertEqual([c.title for c in chapters], ["Chapter 1", "Part I"])

    def test_prose_and_numbered_list_not_destroyed(self) -> None:
        text = "Part of the problem is simple.\n1. Apples\n2. Bananas\n3. Cherries\n"
        chapters = chapters_from_text(text)
        self.assertEqual(len(chapters), 1)
        self.assertIn("Apples", chapters[0].text)
        self.assertIn("Bananas", chapters[0].text)

    def test_markdown_code_fence_comments_ignored(self) -> None:
        text = "# Real Heading\nIntro.\n```python\n# not a heading\nx = 1\n```\nAfter.\n"
        chapters = chapters_from_text(text)
        self.assertEqual([c.title for c in chapters], ["Real Heading"])
        self.assertIn("# not a heading", chapters[0].text)

    def test_pdf_outline_handles_empty_title_and_broken_generator(self) -> None:
        class FakeItem:
            def __init__(self, title, page_index, level=0):
                self.title = title
                self.page_index = page_index
                self.level = level

        class FakeDoc:
            def get_toc(self):
                yield FakeItem("", 0, 0)
                yield FakeItem(None, 1, 0)
                yield FakeItem("Chapter One", 2, 0)

        entries = _pdf_outline(FakeDoc())
        self.assertEqual(entries, [("Chapter One", 2, 0)])

        class BrokenDoc:
            def get_toc(self):
                yield FakeItem("Ok", 0, 0)
                raise RuntimeError("corrupt bookmark")

        self.assertEqual(_pdf_outline(BrokenDoc()), [])

    def test_chapters_from_outline_uses_page_index_over_toc(self) -> None:
        pages = [
            "Table of Contents\nChapter One ... 2\nChapter Two ... 3",
            "Chapter One\nBody of chapter one.",
            "Chapter Two\nBody of chapter two.",
        ]
        entries = [("Chapter One", 1, 0), ("Chapter Two", 2, 0)]
        chapters = _chapters_from_outline(pages, "\n\n".join(pages), entries, clean_pdf=False)
        self.assertEqual([c.title for c in chapters], ["Introduction", "Chapter One", "Chapter Two"])
        self.assertIn("Body of chapter one.", chapters[1].text)
        self.assertIn("Body of chapter two.", chapters[2].text)


class ConvertAndEncodingFixTests(unittest.TestCase):
    def test_safe_title_and_chapter_path(self) -> None:
        self.assertEqual(safe_title("CON"), "_CON")
        long_with_dot = "a" * 79 + ".trailing"
        self.assertFalse(safe_title(long_with_dot).endswith("."))
        self.assertEqual(chapter_path(Path("out"), 5, "Intro", total=120).name, "005 - Intro.mp3")

    def test_parse_convert_rejects_unknown_flags_and_empty_out(self) -> None:
        with self.assertRaises(ValueError):
            parse_convert_invocation(["convert", "--unknown", "a.pdf"])
        with self.assertRaises(ValueError):
            parse_convert_invocation(["convert", "--out=", "a.pdf"])

    def test_cancel_mid_chapter_does_not_write_truncated_mp3(self) -> None:
        cancel = threading.Event()

        class FakeEngine:
            def synthesize(self, text, voice, speed, stop):
                yield AudioChunk(samples=np.zeros(2400, dtype=np.float32), sample_rate=24000)
                cancel.set()

        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "book.txt"
            doc.write_text("First sentence. Second sentence.", encoding="utf-8")
            with mock.patch("readout.mp3encode._make_encoder") as make_enc:
                enc = SimpleNamespace(encode=lambda b: b"\xff\xfb" + b[:10], flush=lambda: b"")
                make_enc.return_value = enc
                written = convert_document(doc, FakeEngine(), "Easton", 1.0, cancel=cancel)
            self.assertEqual(written, [])
            self.assertEqual(list((Path(tmp) / "book (audio)").glob("*.mp3")), [])

    def test_decode_text_utf32_and_bad_cp1252(self) -> None:
        self.assertEqual(decode_text(b"\xff\xfe\x00\x00" + "Hello".encode("utf-32-le")), "Hello")
        self.assertEqual(decode_text(b"\x00\x00\xfe\xff" + "Hello".encode("utf-32-be")), "Hello")
        # 0x81 is undefined in cp1252; must not raise UnicodeDecodeError.
        decoded = decode_text(b"abc\x81def")
        self.assertTrue(decoded.startswith("abc") and decoded.endswith("def"))

    def test_split_multisz_unicode_buffer(self) -> None:
        import ctypes
        from readout.winloop import _split_multisz

        single = ctypes.create_unicode_buffer(64)
        for i, ch in enumerate("C:\\Docs\\paper.docx\x00\x00"):
            single[i] = ch
        self.assertEqual(_split_multisz(single), ["C:\\Docs\\paper.docx"])

        multi = ctypes.create_unicode_buffer(64)
        for i, ch in enumerate("C:\\Docs\x00a.docx\x00b.pdf\x00\x00ignored"):
            multi[i] = ch
        self.assertEqual(
            _split_multisz(multi),
            [str(Path("C:\\Docs") / "a.docx"), str(Path("C:\\Docs") / "b.pdf")],
        )

    def test_docx_paragraphs_and_tables(self) -> None:
        import docx
        from readout.documents import chapters_from_path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.docx"
            doc = docx.Document()
            doc.add_heading("Chapter 1", level=1)
            doc.add_paragraph("Hello from Word.")
            table = doc.add_table(rows=1, cols=2)
            table.cell(0, 0).text = "Col A"
            table.cell(0, 1).text = "Col B"
            doc.save(path)
            chapters = chapters_from_path(path)
        self.assertEqual(len(chapters), 1)
        self.assertEqual(chapters[0].title, "Chapter 1")
        self.assertIn("Hello from Word.", chapters[0].text)
        self.assertIn("Col A", chapters[0].text)


class ChunkerConfigAndMiscFixTests(unittest.TestCase):
    def test_sentence_splitting_quotes_parens_and_numbers(self) -> None:
        pieces = split_for_speech('She said "Hello." Then he left (quickly). Done!')
        self.assertEqual(len(pieces), 3)
        self.assertEqual(pieces[0], 'She said "Hello."')
        self.assertEqual(pieces[1], "Then he left (quickly).")
        self.assertEqual(pieces[2], "Done!")

    def test_standalone_number_and_citation_spacing(self) -> None:
        self.assertEqual(clean_text_for_speech("2024", clean_pdf=True), "2024")
        self.assertEqual(clean_text_for_speech("foo [1]bar", clean_pdf=True), "foo bar")

    def test_config_bom_nan_and_bool_strings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_bytes('{"speed": 1.15, "auto_read_on_copy": "false"}'.encode("utf-8-sig"))
            cfg = load_config(cfg_path)
            self.assertAlmostEqual(cfg.speed, 1.15)
            self.assertFalse(cfg.auto_read_on_copy)
        cfg_nan = config_from_dict({"speed": "NaN"})
        self.assertEqual(cfg_nan.speed, 1.0)
        self.assertEqual(speed_to_duration_delta(float("nan")), 0.0)

    def test_startup_empty_quotes_and_normpath(self) -> None:
        self.assertEqual(registered_path('""'), "")
        self.assertEqual(startup_state('""', Path(r"C:\Tools\ReadOut\ReadOut.exe")), "absent")
        self.assertTrue(
            same_exe(r'"C:\Tools\ReadOut\.\ReadOut.exe"', Path(r"C:\Tools\ReadOut\ReadOut.exe"))
        )

    def test_hotkey_rejects_non_ascii(self) -> None:
        with self.assertRaises(ValueError):
            parse_hotkey("ctrl+alt+ß")

    def test_float_to_int16_sanitizes_nan(self) -> None:
        raw = float_to_int16(np.array([math.nan, math.inf, -math.inf], dtype=np.float32))
        values = np.frombuffer(raw, dtype=np.int16)
        self.assertEqual(values.tolist(), [0, 32767, -32767])

    def test_providers_fallback(self) -> None:
        self.assertEqual(choose_providers(["CUDAExecutionProvider"], "auto"), ["CUDAExecutionProvider"])
        self.assertEqual(choose_providers(["DmlExecutionProvider"], "cpu"), ["CPUExecutionProvider"])

    def test_speaker_toggle_pause_idle_and_concurrent_start(self) -> None:
        speaker = Speaker(player_factory=MemoryPlayer)
        self.assertIsNone(speaker.toggle_pause())

        class FastEngine:
            def synthesize(self, text, voice, speed, stop):
                yield AudioChunk(samples=np.zeros(480, dtype=np.float32), sample_rate=24000)

        threads = [
            threading.Thread(target=speaker.start, args=(f"Line {i}.", FastEngine(), "Easton", 1.0))
            for i in range(5)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        speaker.stop()
        self.assertFalse(speaker.active)


if __name__ == "__main__":
    unittest.main()
