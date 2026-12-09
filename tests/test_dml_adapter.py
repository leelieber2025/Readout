"""DirectML adapter pick. No GPU and no Kokoro weights."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from readout.engines.dxgi import pick_device_id  # noqa: E402


class AdapterPickTests(unittest.TestCase):
    def test_most_dedicated_vram_wins(self) -> None:
        adapters = [
            {"index": 0, "name": "Intel UHD", "dedicated": 128 * 1024 * 1024, "software": False},
            {"index": 1, "name": "NVIDIA RTX A3000", "dedicated": 6 * 1024**3, "software": False},
        ]
        self.assertEqual(pick_device_id(adapters), 1)

    def test_skips_software_and_basic_render(self) -> None:
        adapters = [
            {"index": 0, "name": "Microsoft Basic Render Driver", "dedicated": 0, "software": True},
            {"index": 1, "name": "NVIDIA RTX A3000", "dedicated": 1024, "software": False},
        ]
        self.assertEqual(pick_device_id(adapters), 1)

    def test_second_adapter_when_none_are_hardware(self) -> None:
        adapters = [
            {"index": 0, "name": "Microsoft Basic Render Driver", "dedicated": 0, "software": True},
            {"index": 1, "name": "Microsoft Basic Render Driver", "dedicated": 0, "software": True},
        ]
        self.assertEqual(pick_device_id(adapters), 1)
        self.assertEqual(pick_device_id([]), 0)


if __name__ == "__main__":
    unittest.main()
