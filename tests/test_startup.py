"""Run-key path checks. The registry itself is only touched on Windows."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from readout.startup import quote_exe, registered_path, same_exe, startup_state  # noqa: E402


class StartupTests(unittest.TestCase):
    def test_quote_and_parse(self) -> None:
        exe = Path(r"C:\Tools\ReadOut\ReadOut.exe")
        quoted = quote_exe(exe)
        self.assertEqual(quoted, r'"C:\Tools\ReadOut\ReadOut.exe"')
        self.assertEqual(registered_path(quoted), r"C:\Tools\ReadOut\ReadOut.exe")
        self.assertEqual(registered_path(r'"C:\Old\ReadOut.exe" --extra'), r"C:\Old\ReadOut.exe")

    def test_moved_folder_is_not_current(self) -> None:
        exe = Path(r"C:\New\ReadOut\ReadOut.exe")
        old = r'"C:\Old\ReadOut\ReadOut.exe"'
        self.assertFalse(same_exe(old, exe))
        self.assertEqual(startup_state(old, exe), "moved")
        self.assertEqual(startup_state(None, exe), "absent")
        self.assertEqual(startup_state(quote_exe(exe), exe), "current")

    def test_case_insensitive_match(self) -> None:
        exe = Path(r"C:\Tools\ReadOut\ReadOut.exe")
        self.assertTrue(same_exe(r'"c:\tools\readout\readout.exe"', exe))


if __name__ == "__main__":
    unittest.main()
