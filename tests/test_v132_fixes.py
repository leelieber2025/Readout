"""Regression tests for v1.3.2 fixes (R1-R5 from reveiw.md)."""

from __future__ import annotations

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

from readout.convert import convert_document, plan_output_dirs  # noqa: E402
from readout.documents import chapters_from_path  # noqa: E402
from readout.engines.base import AudioChunk  # noqa: E402
from readout.player import WaveOutPlayer  # noqa: E402


class R1AtomicStagingTests(unittest.TestCase):
    def test_cancelled_encoder_failure_and_mid_failure_preserve_previous_outputs(self) -> None:
        class GoodEngine:
            id = "phonon"

            def synthesize(self, text, voice, speed, stop):
                yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)

        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "book.txt"
            doc.write_text("# One\nAlpha.\n\n# Two\nBeta.\n", encoding="utf-8")
            parent = Path(tmp) / "out"
            with mock.patch("readout.mp3encode._make_encoder") as make_enc:
                enc = SimpleNamespace(encode=lambda b: b"\xff\xfb" + b[:8], flush=lambda: b"")
                make_enc.return_value = enc
                initial = convert_document(doc, GoodEngine(), "Easton", 1.0, output_parent=parent)
            self.assertEqual(len(initial), 2)
            out_dir = initial[0].parent
            playlist = out_dir / "playlist.m3u8"
            self.assertTrue(playlist.is_file())
            user_mp3 = out_dir / "user_custom.mp3"
            user_mp3.write_bytes(b"user-owned")

            # 1) Pre-cancelled run must preserve all existing files.
            cancel = threading.Event()
            cancel.set()
            res = convert_document(doc, GoodEngine(), "Easton", 1.0, cancel=cancel, output_parent=parent)
            self.assertEqual(res, [])
            self.assertTrue(initial[0].is_file() and initial[1].is_file() and playlist.is_file() and user_mp3.is_file())

            # 2) Encoder init failure must preserve all existing files.
            with mock.patch("readout.mp3encode._make_encoder", side_effect=RuntimeError("no encoder")):
                with self.assertRaises(RuntimeError):
                    convert_document(doc, GoodEngine(), "Easton", 1.0, output_parent=parent)
            self.assertTrue(initial[0].is_file() and initial[1].is_file() and playlist.is_file() and user_mp3.is_file())

            # 3) Chapter 2 synthesis failure must preserve all existing files.
            class FailOnSecondEngine:
                id = "phonon"

                def synthesize(self, text, voice, speed, stop):
                    if "Beta" in text:
                        raise RuntimeError("chapter 2 boom")
                    yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)

            with mock.patch("readout.mp3encode._make_encoder") as make_enc:
                enc = SimpleNamespace(encode=lambda b: b"\xff\xfb" + b[:8], flush=lambda: b"")
                make_enc.return_value = enc
                with self.assertRaises(RuntimeError):
                    convert_document(doc, FailOnSecondEngine(), "Easton", 1.0, output_parent=parent)
            self.assertTrue(initial[0].is_file() and initial[1].is_file() and playlist.is_file() and user_mp3.is_file())

            # 4) Successful re-conversion keeps unrelated user_custom.mp3 untouched.
            doc.write_text("Single chapter now.", encoding="utf-8")
            with mock.patch("readout.mp3encode._make_encoder") as make_enc:
                enc = SimpleNamespace(encode=lambda b: b"\xff\xfb" + b[:8], flush=lambda: b"")
                make_enc.return_value = enc
                updated = convert_document(doc, GoodEngine(), "Easton", 1.0, output_parent=parent)
            self.assertEqual(len(updated), 1)
            self.assertTrue(user_mp3.is_file())
            self.assertEqual(user_mp3.read_bytes(), b"user-owned")
            self.assertFalse(playlist.is_file())


class R2CrossBatchDirOwnershipTests(unittest.TestCase):
    def test_cross_batch_order_independent_and_unknown_dir_avoidance(self) -> None:
        class GoodEngine:
            id = "phonon"

            def synthesize(self, text, voice, speed, stop):
                yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "out"
            parent.mkdir()
            a = root / "a" / "book.txt"
            b = root / "b" / "book.txt"
            c = root / "a" / "book.pdf"
            a.parent.mkdir(parents=True)
            b.parent.mkdir(parents=True)
            a.write_text("From A.", encoding="utf-8")
            b.write_text("From B.", encoding="utf-8")

            # Order-independence within a batch: [a, b] and [b, a] yield identical mapping.
            map_ab = plan_output_dirs([a, b], parent)
            map_ba = plan_output_dirs([b, a], parent)
            self.assertEqual(map_ab[a], map_ba[a])
            self.assertEqual(map_ab[b], map_ba[b])
            self.assertNotEqual(map_ab[a], map_ab[b])

            # Cross-batch: convert a, then convert b in a separate call -> b must NOT overwrite a.
            with mock.patch("readout.mp3encode._make_encoder") as make_enc:
                enc = SimpleNamespace(encode=lambda b_in: b"\xff\xfb" + b_in[:8], flush=lambda: b"")
                make_enc.return_value = enc
                out_a = convert_document(a, GoodEngine(), "Easton", 1.0, output_parent=parent)
                out_b = convert_document(b, GoodEngine(), "Easton", 1.0, output_parent=parent)
                self.assertNotEqual(out_a[0].parent, out_b[0].parent)
                # Re-converting a reuses a's own folder.
                out_a2 = convert_document(a, GoodEngine(), "Easton", 1.0, output_parent=parent)
                self.assertEqual(out_a2[0].parent, out_a[0].parent)

            # Different extension with same stem also gets its own folder.
            planned_c = plan_output_dirs([c], parent)[c]
            self.assertNotEqual(planned_c, out_a[0].parent)
            self.assertNotEqual(planned_c, out_b[0].parent)

            # Unknown existing folder (no manifest) is avoided.
            unknown = root / "other" / "novel (audio)"
            unknown.mkdir(parents=True)
            novel = root / "novel.txt"
            novel.write_text("Novel text.", encoding="utf-8")
            planned_novel = plan_output_dirs([novel], root / "other")[novel]
            self.assertNotEqual(planned_novel, unknown)


class R3AndR4WaveOutPlayerTests(unittest.TestCase):
    def _make_fake_player(self) -> WaveOutPlayer:
        player = object.__new__(WaveOutPlayer)
        player._max = 6
        player._lock = threading.Lock()
        player._stopped = False
        player._paused = False
        player._hwo = object()
        player._rate = 24000
        player._inflight = []
        player._last_finished_index = None
        player._WHDR_DONE = 1
        return player

    def test_45s_chunk_not_reset_at_30s_and_stalled_chunk_exits(self) -> None:
        player = self._make_fake_player()
        ticks = {"count": 0}
        reset_called = {"flag": False}
        fake_header = SimpleNamespace(dwFlags=0)
        player._inflight = [(fake_header, b"", 0, 45.0)]
        player._winmm = SimpleNamespace(
            waveOutReset=lambda h: reset_called.__setitem__("flag", True) or 0,
            waveOutClose=lambda h: 0,
            waveOutUnprepareHeader=lambda *a: 0,
        )

        def fake_reap():
            ticks["count"] += 1
            # Chunk finishes cleanly at ~45s (2250 ticks of 0.02s), well past 30s!
            if ticks["count"] >= 2250:
                player._inflight.clear()

        player._reap = fake_reap  # type: ignore[method-assign]
        with mock.patch("readout.player.time.sleep", return_value=None):
            player.close()
        # Completed naturally before 60s timeout; _inflight was empty before _reset_locked ran.
        self.assertGreaterEqual(ticks["count"], 2250)

        # Now test a truly stalled 5s chunk -> must time out cleanly (at 30s = 1500 ticks).
        player2 = self._make_fake_player()
        player2._inflight = [(SimpleNamespace(dwFlags=0), b"", 0, 5.0)]
        ticks2 = {"count": 0}
        player2._winmm = SimpleNamespace(waveOutReset=lambda h: 0, waveOutClose=lambda h: 0)
        player2._reset_locked = lambda: None  # type: ignore[method-assign]
        player2._reap = lambda: ticks2.__setitem__("count", ticks2["count"] + 1)  # type: ignore[method-assign]
        with mock.patch("readout.player.time.sleep", return_value=None):
            player2.close()
        self.assertGreaterEqual(ticks2["count"], 1500)
        self.assertLessEqual(ticks2["count"], 1502)

    def test_pause_before_open_applies_waveOutPause_on_open(self) -> None:
        calls: list[str] = []

        class FakeWinmm:
            def waveOutOpen(self, phwo, *_args):
                calls.append("open")
                return 0

            def waveOutPause(self, hwo):
                calls.append("pause")
                return 0

        player = self._make_fake_player()
        player._hwo = None
        player._winmm = None
        player.pause()
        self.assertTrue(player.paused)
        fake_winmm = FakeWinmm()
        with mock.patch("readout.winapi.bind", return_value=None), mock.patch(
            "readout.winapi.winmm", fake_winmm
        ):
            player._open(24000)
        self.assertEqual(calls, ["open", "pause"])


class R5DocxNestedTablesTests(unittest.TestCase):
    def test_nested_tables_preserve_order_and_deduplicate_merged_cells(self) -> None:
        import docx

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested.docx"
            doc = docx.Document()
            doc.add_paragraph("Outside text.")
            outer = doc.add_table(rows=2, cols=2)
            cell = outer.cell(0, 0)
            cell.paragraphs[0].text = "Before nested."
            inner = cell.add_table(rows=1, cols=2)
            inner.cell(0, 0).text = "IMPORTANT_NESTED_A"
            inner.cell(0, 1).text = "IMPORTANT_NESTED_B"
            cell.add_paragraph("After nested.")
            # Merge row 1 horizontally and set text once.
            merged = outer.cell(1, 0).merge(outer.cell(1, 1))
            merged.text = "MERGED_ONCE"
            doc.save(path)

            chapters = chapters_from_path(path, clean_pdf=False)
        self.assertEqual(len(chapters), 1)
        text = chapters[0].text
        self.assertIn("Outside text.", text)
        self.assertIn("IMPORTANT_NESTED_A", text)
        self.assertIn("IMPORTANT_NESTED_B", text)
        self.assertEqual(text.count("MERGED_ONCE"), 1)
        self.assertLess(text.index("Before nested."), text.index("IMPORTANT_NESTED_A"))
        self.assertLess(text.index("IMPORTANT_NESTED_B"), text.index("After nested."))


if __name__ == "__main__":
    unittest.main()
