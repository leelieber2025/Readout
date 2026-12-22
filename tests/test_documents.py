"""Chapter splitting and text encoding. No speech models required."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from readout.chapters import chapters_from_blocks, chapters_from_text  # noqa: E402
from readout.encoding import decode_text  # noqa: E402
from readout.mp3encode import id3v2_tag, write_mp3  # noqa: E402
import numpy as np  # noqa: E402


class ChapterTests(unittest.TestCase):
    def test_markdown_and_chapter_lines(self) -> None:
        text = "Preface line.\n\n# First\nHello there.\n\nChapter 2 The road\nMore text.\n"
        chapters = chapters_from_text(text)
        titles = [chapter.title for chapter in chapters]
        self.assertEqual(titles[0], "Introduction")
        self.assertIn("First", titles[1])
        self.assertTrue(any(title.lower().startswith("chapter 2") for title in titles))
        self.assertIn("Hello there.", chapters[1].text)

    def test_no_headings_is_one_chapter(self) -> None:
        chapters = chapters_from_text("Just a paragraph with no headings.")
        self.assertEqual(len(chapters), 1)
        self.assertEqual(chapters[0].title, "Full text")

    def test_docx_heading_styles(self) -> None:
        chapters = chapters_from_blocks(
            [
                ("Normal", "Before."),
                ("Heading 1", "Alpha"),
                ("Normal", "Body A"),
                ("Heading 2", "Beta"),
                ("Normal", "Body B"),
            ]
        )
        self.assertEqual([chapter.title for chapter in chapters], ["Full text", "Alpha", "Beta"])
        self.assertEqual(chapters[1].text, "Alpha\n\nBody A")


class EncodingTests(unittest.TestCase):
    def test_bom_and_fallback(self) -> None:
        self.assertEqual(decode_text("café".encode("utf-8-sig")), "café")
        self.assertEqual(decode_text("你好".encode("utf-16")), "你好")
        self.assertEqual(decode_text("Café".encode("cp1252")), "Café")


class Mp3Tests(unittest.TestCase):
    def test_id3_and_encode(self) -> None:
        tag = id3v2_tag("Hello", "Album", 1, 2)
        self.assertTrue(tag.startswith(b"ID3"))
        self.assertIn(b"TIT2", tag)
        samples = (0.2 * np.sin(2 * np.pi * 220 * np.arange(24000) / 24000)).astype(np.float32)
        path = Path("/tmp/readout-test.mp3")
        write_mp3(path, samples, 24000, title="Hello", album="Album", track=1, total=1)
        data = path.read_bytes()
        self.assertTrue(data.startswith(b"ID3"))
        self.assertGreater(len(data), 1000)


if __name__ == "__main__":
    unittest.main()
