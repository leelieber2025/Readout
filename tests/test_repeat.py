"""Unit tests for the Repeat (重复) playback option."""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from readout.app import App  # noqa: E402
from readout.config import Config, config_from_dict, load_config  # noqa: E402
from readout.engines.base import AudioChunk  # noqa: E402
from readout.player import MemoryPlayer  # noqa: E402
from readout.speaker import Speaker  # noqa: E402


def _recording_player(on_write):
    """Replays may come from the sentence cache, so count what is played, not synthesized."""

    class RecordingPlayer(MemoryPlayer):
        def write(self, samples, sample_rate, *, chunk_index=None):
            on_write(chunk_index)
            super().write(samples, sample_rate, chunk_index=chunk_index)

    return RecordingPlayer


class RepeatConfigTests(unittest.TestCase):
    def test_default_is_false_and_roundtrips(self) -> None:
        cfg = Config()
        self.assertFalse(cfg.repeat)
        self.assertIn("repeat", cfg.to_dict())
        self.assertFalse(cfg.to_dict()["repeat"])

        cfg_true = config_from_dict({"repeat": True})
        self.assertTrue(cfg_true.repeat)
        self.assertTrue(config_from_dict({"repeat": "true"}).repeat)
        self.assertFalse(config_from_dict({"repeat": "false"}).repeat)
        self.assertFalse(config_from_dict({}).repeat)


class RepeatSpeakerTests(unittest.TestCase):
    def test_without_repeat_plays_once_and_stops(self) -> None:
        spoken: list[str] = []
        idle = threading.Event()

        class CountingEngine:
            def synthesize(self, text, voice, speed, stop):
                spoken.append(text)
                yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)

        def on_state(state: str) -> None:
            if state == "idle":
                idle.set()

        speaker = Speaker(player_factory=MemoryPlayer, on_state_change=on_state)
        speaker.start("First. Second.", CountingEngine(), "Easton", 1.0, repeat=False)
        self.assertTrue(idle.wait(timeout=2.0))
        self.assertEqual(spoken, ["First.", "Second."])
        self.assertFalse(speaker.active)

    def test_with_repeat_loops_until_stop(self) -> None:
        played: list[int] = []
        three_passes = threading.Event()
        idle = threading.Event()

        def on_write(index) -> None:
            played.append(index)
            if len(played) >= 6:
                three_passes.set()

        class CountingEngine:
            def synthesize(self, text, voice, speed, stop):
                yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)

        def on_state(state: str) -> None:
            if state == "idle":
                idle.set()

        speaker = Speaker(player_factory=_recording_player(on_write), on_state_change=on_state)
        speaker.start("First. Second.", CountingEngine(), "Easton", 1.0, repeat=True)
        self.assertTrue(three_passes.wait(timeout=2.0))
        self.assertTrue(speaker.active)
        speaker.stop()
        self.assertTrue(idle.wait(timeout=2.0))
        self.assertFalse(speaker.active)
        self.assertGreaterEqual(len(played), 6)
        self.assertEqual(played[:6], [0, 1, 0, 1, 0, 1])

    def test_disabling_repeat_mid_playback_finishes_pass_and_stops(self) -> None:
        played: list[int] = []
        idle = threading.Event()

        def on_write(index) -> None:
            played.append(index)
            if len(played) == 3:
                # Turn off repeat during the second pass.
                speaker.set_repeat(False)
            time.sleep(0.05)

        class SlowEngine:
            def synthesize(self, text, voice, speed, stop):
                yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)

        def on_state(state: str) -> None:
            if state == "idle":
                idle.set()

        speaker = Speaker(player_factory=_recording_player(on_write), on_state_change=on_state)
        speaker.start("One. Two.", SlowEngine(), "Easton", 1.0, repeat=True)
        self.assertTrue(idle.wait(timeout=3.0))
        self.assertFalse(speaker.active)
        # Audio is synthesized a little ahead, so a pass already queued still plays.
        # It must end on a whole pass.
        self.assertGreaterEqual(len(played), 4)
        self.assertLessEqual(len(played), 10)
        self.assertEqual(played, [0, 1] * (len(played) // 2))

    def test_empty_synthesis_does_not_spin_forever(self) -> None:
        idle = threading.Event()

        class SilentEngine:
            def synthesize(self, text, voice, speed, stop):
                if False:
                    yield  # pragma: no cover

        def on_state(state: str) -> None:
            if state == "idle":
                idle.set()

        speaker = Speaker(player_factory=MemoryPlayer, on_state_change=on_state)
        speaker.start("Hello.", SilentEngine(), "Easton", 1.0, repeat=True)
        self.assertTrue(idle.wait(timeout=2.0))
        self.assertFalse(speaker.active)

    def test_skip_next_wraps_when_repeat_enabled(self) -> None:
        wrapped = threading.Event()
        second_started = threading.Event()

        class SlowEngine:
            def synthesize(self, text, voice, speed, stop):
                if text == "Second.":
                    second_started.set()
                    for _ in range(40):
                        if stop.is_set():
                            return
                        time.sleep(0.01)
                yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)

        def on_write(index) -> None:
            if index == 0 and second_started.is_set():
                wrapped.set()

        speaker = Speaker(player_factory=_recording_player(on_write))
        speaker.start("First. Second.", SlowEngine(), "Easton", 1.0, repeat=True)
        self.assertTrue(second_started.wait(timeout=2.0))
        # Give consumer a brief moment to record chunk index 1.
        time.sleep(0.05)
        self.assertTrue(speaker.skip_next())
        self.assertTrue(wrapped.wait(timeout=2.0))
        speaker.stop()


class RepeatMenuTests(unittest.TestCase):
    def test_menu_contains_repeat_item_and_toggles_config(self) -> None:
        class FakeMenuItem:
            def __init__(self, text, action, **kwargs):
                self.text = text
                self.action = action
                self.kwargs = kwargs

        class FakeMenu:
            SEPARATOR = object()

            def __init__(self, items):
                self.items = items

        fake_pystray = types.SimpleNamespace(MenuItem=FakeMenuItem, Menu=FakeMenu)

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            app = App(home)
            self.assertFalse(app.config.repeat)
            self.assertFalse(app.speaker.repeat)

            with mock.patch.dict(sys.modules, {"pystray": fake_pystray}):
                items = list(app._menu())

            repeat_items = [it for it in items if isinstance(it, FakeMenuItem) and it.text == "Repeat"]
            self.assertEqual(len(repeat_items), 1)
            repeat_item = repeat_items[0]
            checked_fn = repeat_item.kwargs["checked"]
            self.assertFalse(checked_fn(repeat_item))

            # Trigger menu action -> enables repeat and saves config.
            repeat_item.action(None, repeat_item)
            self.assertTrue(app.config.repeat)
            self.assertTrue(app.speaker.repeat)
            self.assertTrue(checked_fn(repeat_item))
            self.assertTrue(load_config(home / "config.json").repeat)

            # Trigger again -> disables repeat.
            repeat_item.action(None, repeat_item)
            self.assertFalse(app.config.repeat)
            self.assertFalse(app.speaker.repeat)
            self.assertFalse(checked_fn(repeat_item))
            self.assertFalse(load_config(home / "config.json").repeat)


if __name__ == "__main__":
    unittest.main()
