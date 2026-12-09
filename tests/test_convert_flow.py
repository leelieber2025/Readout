"""Output folder selection for document conversion. Dialogs are Windows-only."""

from __future__ import annotations

import ctypes
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from readout.convert import (  # noqa: E402
    default_output_parent,
    output_dir_for,
    parse_convert_invocation,
)
from readout.folderdialog import folder_dialog_options, is_cancel  # noqa: E402


class OutputFolderTests(unittest.TestCase):
    def test_chapter_folder_inside_chosen_parent(self) -> None:
        source = Path("Docs") / "Report.pdf"
        parent = Path("Audio")
        self.assertEqual(output_dir_for(source, parent), parent / "Report (audio)")
        self.assertEqual(output_dir_for(source), Path("Docs") / "Report (audio)")

    def test_default_is_saved_dir_else_source_folder(self) -> None:
        source = ROOT / "README.md"
        missing = ROOT / "no-such-output-folder"
        self.assertEqual(default_output_parent(str(missing), [source]), source.parent)
        self.assertEqual(default_output_parent(str(ROOT), [source]), ROOT)
        self.assertEqual(default_output_parent("", [source]), source.parent)
        self.assertEqual(default_output_parent(None, []), Path.cwd())

    def test_cli_out_and_drag_drop(self) -> None:
        parsed = parse_convert_invocation(["convert", "--out", r"D:\Audio", "a.pdf", "b.docx"])
        assert parsed is not None
        files, out, interactive = parsed
        self.assertEqual(files, ["a.pdf", "b.docx"])
        self.assertEqual(out, r"D:\Audio")
        self.assertFalse(interactive)
        equals = parse_convert_invocation(["convert", "--out=D:\\Audio", "a.pdf"])
        assert equals is not None
        self.assertEqual(equals[1], r"D:\Audio")
        self.assertIsNone(parse_convert_invocation(["--text", "Hello"]))
        with self.assertRaises(ValueError):
            parse_convert_invocation(["convert", "--out"])

    def test_drag_drop_needs_real_files(self) -> None:
        parsed = parse_convert_invocation([str(ROOT / "README.md")])
        assert parsed is not None
        self.assertTrue(parsed[2])
        self.assertIsNone(parsed[1])
        self.assertIsNone(parse_convert_invocation(["missing-file.pdf"]))

    def test_picker_options_include_folders(self) -> None:
        options = folder_dialog_options(0)
        self.assertTrue(options & 0x20)
        self.assertTrue(options & 0x40)
        self.assertTrue(is_cancel(0x800704C7))
        self.assertTrue(is_cancel(ctypes.c_int32(0x800704C7).value))
        self.assertFalse(is_cancel(0))


if __name__ == "__main__":
    unittest.main()
