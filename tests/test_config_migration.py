"""An older KoloRead config.json must still load next to ReadOut."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from readout.config import load_config  # noqa: E402


class ConfigMigrationTests(unittest.TestCase):
    def test_old_koloread_config_loads(self) -> None:
        old = {
            "version": 1,
            "engine": "kokoro",
            "voices": {"phonon": "Easton", "kokoro": "af_heart"},
            "speed": 1.15,
            "auto_read_on_copy": True,
            "hotkey_read": "ctrl+alt+r",
            "hotkey_stop": "ctrl+alt+s",
            "kokoro_provider": "cpu",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(old), encoding="utf-8")
            loaded = load_config(path)
        self.assertEqual(loaded.engine, "kokoro")
        self.assertAlmostEqual(loaded.speed, 1.15)
        self.assertEqual(loaded.kokoro_provider, "cpu")
        self.assertEqual(loaded.hotkey_selection, "ctrl+alt+x")
        self.assertEqual(loaded.hotkey_pause, "ctrl+alt+p")
        self.assertTrue(loaded.clean_pdf_text)
        self.assertEqual(loaded.convert_output_dir, "")


if __name__ == "__main__":
    unittest.main()
