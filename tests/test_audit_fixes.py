"""Regression tests for all high, medium, and improvement audit fixes."""

from __future__ import annotations

import os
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

from readout.app import App  # noqa: E402
from readout.chapters import chapters_from_blocks, chapters_from_text  # noqa: E402
from readout.chunker import clean_text_for_speech, split_for_speech  # noqa: E402
from readout.config import SPEED_PRESETS, load_config  # noqa: E402
from readout.convert import _read_manifest, convert_document  # noqa: E402
from readout.documents import _pdf_outline, chapters_from_path  # noqa: E402
from readout.engines.base import AudioChunk  # noqa: E402
from readout.engines.phonon import PhononEngine  # noqa: E402
from readout.model_pins import PinnedFile  # noqa: E402
from readout.models import ensure_models, file_ok  # noqa: E402
from readout.player import MemoryPlayer  # noqa: E402
from readout.runtime import synth_lock  # noqa: E402
from readout.speaker import Speaker  # noqa: E402


class HighPriorityFixTests(unittest.TestCase):
    def test_pdf_outline_pypdfium2_v5_bookmark_api(self) -> None:
        class FakeDest:
            def __init__(self, idx):
                self._idx = idx

            def get_index(self):
                return self._idx

        class FakeV5Bookmark:
            def __init__(self, title, idx, level=0):
                self._title = title
                self._idx = idx
                self.level = level

            def get_title(self):
                return self._title

            def get_dest(self):
                return FakeDest(self._idx) if self._idx is not None else None

        class FakeDoc:
            def get_toc(self):
                yield FakeV5Bookmark("Chapter 1", 0, 0)
                yield FakeV5Bookmark("Section 1.1", 1, 1)
                yield FakeV5Bookmark("Chapter 2", 3, 0)

        entries = _pdf_outline(FakeDoc())
        self.assertEqual(entries, [("Chapter 1", 0, 0), ("Section 1.1", 1, 1), ("Chapter 2", 3, 0)])

    def test_pdf_stx_hyphen_break_rejoined(self) -> None:
        self.assertEqual(clean_text_for_speech("com\x02puter", clean_pdf=True), "computer")
        self.assertEqual(clean_text_for_speech("com\x02\nputer", clean_pdf=True), "computer")
        self.assertEqual(clean_text_for_speech("compu-\nter", clean_pdf=True), "computer")

    def test_false_headings_not_dropped_and_real_headings_spoken(self) -> None:
        prose = (
            "Intro paragraph.\n\n"
            "25 people attended the meeting on Monday and they\n"
            "agreed on the schedule.\n\n"
            "part I enjoyed the most was the ending.\n"
        )
        chapters = chapters_from_text(prose)
        self.assertEqual(len(chapters), 1)
        self.assertIn("25 people attended", chapters[0].text)
        self.assertIn("part I enjoyed", chapters[0].text)

        book = "PART ONE\n\nChapter 1\nBody text here.\n"
        chapters2 = chapters_from_text(book)
        self.assertEqual([c.title for c in chapters2], ["Chapter 1"])
        self.assertEqual(chapters2[0].text, "PART ONE\n\nChapter 1\n\nBody text here.")

        toc_book = (
            "Chapter 1 The Boy\n"
            "Chapter 2 The Girl\n"
            "Chapter 3 The End\n\n"
            "Chapter 1 The Boy\n"
            "Once upon a time.\n\n"
            "Chapter 2 The Girl\n"
            "Then came dawn.\n"
        )
        toc_chapters = chapters_from_text(toc_book)
        self.assertEqual(
            [c.title for c in toc_chapters],
            ["Table of Contents", "Chapter 1 The Boy", "Chapter 2 The Girl"],
        )
        self.assertIn("Chapter 3 The End", toc_chapters[0].text)

        caps_book = "FBI AND NASA REPORT\nFindings follow.\n"
        caps_chapters = chapters_from_text(caps_book)
        self.assertEqual(caps_chapters[0].title, "Fbi And Nasa Report")
        self.assertTrue(caps_chapters[0].text.startswith("FBI AND NASA REPORT\n\n"))

        docx_chapters = chapters_from_blocks([("Heading 1", "PART ONE"), ("Heading 2", "Ch 1"), ("Normal", "Body.")])
        self.assertEqual([c.title for c in docx_chapters], ["Ch 1"])
        self.assertEqual(docx_chapters[0].text, "PART ONE\n\nCh 1\n\nBody.")

    def test_locked_mp3_rolls_back_and_saves_new_audio_to_fallback_folder(self) -> None:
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
                first = convert_document(doc, GoodEngine(), "Easton", 1.0, output_parent=parent)
            self.assertEqual(len(first), 2)
            old_bytes = [p.read_bytes() for p in first]
            locked_target = first[1]

            real_replace = os.replace

            def locked_replace(src, dst):
                if Path(src) == locked_target:
                    raise PermissionError("file in use by media player")
                return real_replace(src, dst)

            with mock.patch("readout.mp3encode._make_encoder") as make_enc, mock.patch(
                "readout.convert.os.replace", side_effect=locked_replace
            ):
                enc = SimpleNamespace(encode=lambda b: b"\xff\xfbNEW" + b[:5], flush=lambda: b"")
                make_enc.return_value = enc
                second = convert_document(doc, GoodEngine(), "Easton", 1.0, output_parent=parent)

            # Original folder must remain 100% untouched (rolled back cleanly).
            self.assertEqual([p.read_bytes() for p in first], old_bytes)
            # Newly rendered audio must be preserved in a fresh sibling folder.
            self.assertEqual(len(second), 2)
            self.assertNotEqual(second[0].parent, first[0].parent)
            self.assertTrue(all(p.is_file() for p in second))

    def test_launchers_preserve_working_directory(self) -> None:
        c_src = (ROOT / "launcher" / "readout.c").read_text(encoding="utf-8")
        self.assertNotIn("SetCurrentDirectoryW(home)", c_src)
        self.assertNotIn("NULL, home, &startup, &process", c_src)

        vbs_src = (ROOT / "ReadOut.vbs").read_text(encoding="utf-8")
        self.assertNotIn("CurrentDirectory", vbs_src)

        bat_src = (ROOT / "ReadOut-debug.bat").read_text(encoding="utf-8")
        self.assertNotIn('cd /d "%~dp0"', bat_src)

    def test_speaker_error_notifies_tray_and_unready_model_notifies(self) -> None:
        errors: list[str] = []

        class BrokenEngine:
            def synthesize(self, text, voice, speed, stop):
                raise FileNotFoundError("weights missing")
                yield  # pragma: no cover

        done = threading.Event()
        speaker = Speaker(
            player_factory=MemoryPlayer,
            on_state_change=lambda state: done.set() if state == "idle" else None,
            on_error=errors.append,
        )
        speaker.start("Hello.", BrokenEngine(), "Easton", 1.0)
        self.assertTrue(done.wait(timeout=3.0))
        speaker.stop()
        self.assertTrue(any("weights missing" in msg for msg in errors))

        with tempfile.TemporaryDirectory() as tmp:
            app = App(Path(tmp))
            notices: list[str] = []
            app._notify = lambda msg, always=True: notices.append(msg)  # type: ignore[method-assign]
            app._async = lambda name, fn: None  # type: ignore[method-assign]
            app._speak("Hello world.")
            self.assertTrue(any("not ready" in msg.lower() for msg in notices))


class MediumPriorityFixTests(unittest.TestCase):
    def test_phonon_streams_immediately_and_releases_synth_lock_while_paused(self) -> None:
        engine = PhononEngine(Path("/tmp/fake-phonon"))
        allow_second = threading.Event()
        worker_done = threading.Event()

        class FakeStream:
            sample_rate = 24000

            def __iter__(self):
                yield np.zeros(120, dtype=np.float32)
                allow_second.wait(timeout=2.0)
                yield np.zeros(120, dtype=np.float32)

            def close(self):
                worker_done.set()

        class FakeTTS:
            def set_conditions(self, cond):
                pass

            def stream(self, text, voice=None):
                return FakeStream()

        engine._tts = FakeTTS()
        stop = threading.Event()
        gen = engine.synthesize("Hello.", "Easton", 1.0, stop)
        # First chunk arrives immediately BEFORE second chunk is produced (streaming preserved!).
        first = next(gen)
        self.assertEqual(first.sample_rate, 24000)
        self.assertFalse(worker_done.is_set())
        # Let worker finish synthesizing into the unbounded queue while consumer stays paused.
        allow_second.set()
        self.assertTrue(worker_done.wait(timeout=2.0))
        # Give worker a moment to exit the `with synth_lock:` block.
        deadline = time.monotonic() + 1.0
        acquired = False
        while time.monotonic() < deadline:
            if synth_lock.acquire(blocking=False):
                acquired = True
                break
            time.sleep(0.01)
        try:
            self.assertTrue(acquired)
        finally:
            if acquired:
                synth_lock.release()
        second = next(gen)
        self.assertEqual(second.sample_rate, 24000)
        gen.close()

    def test_epub_paragraphs_do_not_merge_and_1984_preserved(self) -> None:
        container = (
            '<?xml version="1.0"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            "<rootfiles>"
            '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
            "</rootfiles></container>"
        )
        opf = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/opf" version="3.0">'
            "<manifest>"
            '<item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>'
            "</manifest>"
            '<spine><itemref idref="c1"/></spine>'
            "</package>"
        )
        html = (
            "<html><body>"
            "<h1>The Storm</h1>"
            "<p>1984</p>"
            "<p>It was dark</p>"
            "<p>Nobody spoke.</p>"
            "</body></html>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            epub = Path(tmp) / "storm.epub"
            with zipfile.ZipFile(epub, "w") as zf:
                zf.writestr("META-INF/container.xml", container)
                zf.writestr("OEBPS/content.opf", opf)
                zf.writestr("OEBPS/c1.xhtml", html)
            chapters = chapters_from_path(epub, clean_pdf=True)
        self.assertEqual(len(chapters), 1)
        lines = chapters[0].text.splitlines()
        self.assertEqual(lines, ["The Storm", "1984", "It was dark", "Nobody spoke."])

    def test_speaker_does_not_truncate_over_30k_chars(self) -> None:
        seen_end = threading.Event()
        long_text = ("Hello world. " * 2800) + "FINAL_SENTENCE."
        self.assertGreater(len(long_text), 35000)

        class CheckingEngine:
            def synthesize(self, text, voice, speed, stop):
                if "FINAL_SENTENCE" in text:
                    seen_end.set()
                    stop.set()
                yield AudioChunk(samples=np.zeros(10, dtype=np.float32), sample_rate=24000)

        speaker = Speaker(player_factory=MemoryPlayer)
        speaker.start(long_text, CheckingEngine(), "Easton", 1.0)
        self.assertTrue(seen_end.wait(timeout=5.0))
        speaker.stop()

    def test_cancel_conversion_preserves_completed_chapters_and_old_folder(self) -> None:
        class GoodEngine:
            id = "phonon"

            def synthesize(self, text, voice, speed, stop):
                yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)

        cancel = threading.Event()

        class CancelOnThirdEngine:
            id = "phonon"

            def synthesize(self, text, voice, speed, stop):
                if "Gamma" in text:
                    cancel.set()
                    return
                yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)

        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "book.txt"
            doc.write_text("# One\nAlpha.\n\n# Two\nBeta.\n\n# Three\nGamma.\n", encoding="utf-8")
            with mock.patch("readout.mp3encode._make_encoder") as make_enc:
                enc = SimpleNamespace(encode=lambda b: b"\xff\xfbOLD" + b[:5], flush=lambda: b"")
                make_enc.return_value = enc
                initial = convert_document(doc, GoodEngine(), "Easton", 1.0)
            self.assertEqual(len(initial), 3)
            old_bytes = [p.read_bytes() for p in initial]
            old_playlist = (initial[0].parent / "playlist.m3u8").read_text(encoding="utf-8")

            # Re-converting and cancelling on chapter 3 must NOT touch the existing 3-chapter folder.
            with mock.patch("readout.mp3encode._make_encoder") as make_enc:
                enc = SimpleNamespace(encode=lambda b: b"\xff\xfbNEW" + b[:5], flush=lambda: b"")
                make_enc.return_value = enc
                partial = convert_document(doc, CancelOnThirdEngine(), "Easton", 1.0, cancel=cancel)
            self.assertEqual(len(partial), 2)
            self.assertNotEqual(partial[0].parent, initial[0].parent)
            self.assertIn("(partial)", partial[0].parent.name)
            self.assertEqual([p.read_bytes() for p in initial], old_bytes)
            self.assertEqual((initial[0].parent / "playlist.m3u8").read_text(encoding="utf-8"), old_playlist)

    def test_build_script_does_not_package_config_json(self) -> None:
        build_src = (ROOT / "build" / "build_windows.py").read_text(encoding="utf-8")
        self.assertNotIn('(WORK / "config.json").write_text', build_src)
        self.assertIn("config.json must not be packaged", build_src)

    def test_non_utf8_config_and_manifest_do_not_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_bytes(b"\xff\xfe\x80\x81invalid")
            cfg = load_config(cfg_path)
            self.assertEqual(cfg.engine, "phonon")
            self.assertTrue(cfg_path.with_suffix(".json.bak").is_file())

            manifest_dir = Path(tmp) / "audio"
            manifest_dir.mkdir()
            (manifest_dir / ".readout-manifest.json").write_bytes(b"\x80\x81\xff")
            self.assertIsNone(_read_manifest(manifest_dir))

    def test_markdown_symbols_cleaned_only_for_markdown(self) -> None:
        md = (
            "Read **important** *notes* in [the docs](https://example.com) "
            "and `run_cmd` with snake_case.\n\n"
            "| Name | Role |\n"
            "| --- | --- |\n"
            "| Alice | Admin |\n"
        )
        cleaned = clean_text_for_speech(md, clean_pdf=True, clean_markdown=True)
        self.assertIn("Read important notes in the docs and run_cmd with snake_case.", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("[the docs]", cleaned)
        self.assertNotIn("|", cleaned)
        self.assertIn("Name — Role", cleaned)
        self.assertIn("Alice — Admin", cleaned)

        # Plain text / clipboard / PDF must NOT be mangled by Markdown rules.
        plain = "P(A|B) is not P(B|A).\n\n> 50 mg per day."
        plain_cleaned = clean_text_for_speech(plain, clean_pdf=True, clean_markdown=False)
        self.assertIn("P(A|B) is not P(B|A).", plain_cleaned)
        self.assertIn("> 50 mg per day.", plain_cleaned)

    def test_speed_menu_formats_115_correctly(self) -> None:
        labels = [f"{s:g}×" if s != 1.0 else "1× (normal)" for s in SPEED_PRESETS]
        self.assertIn("1.15×", labels)
        self.assertIn("0.75×", labels)


class ImprovementTests(unittest.TestCase):
    def test_model_hash_cache_avoids_rehashing_until_force(self) -> None:
        import hashlib

        payload = b"hello model weights"
        digest = hashlib.sha256(payload).hexdigest()
        pin = PinnedFile(
            engine="phonon",
            relpath="phonon/test.bin",
            url="https://example.com/test.bin",
            size=len(payload),
            sha256=digest,
        )
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            target = home / "models" / pin.relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)

            with mock.patch("readout.models.sha256_file", wraps=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()) as spy:
                self.assertTrue(file_ok(home, pin))
                self.assertTrue(file_ok(home, pin))
                self.assertEqual(spy.call_count, 1)
                self.assertTrue(file_ok(home, pin, use_cache=False))
                self.assertEqual(spy.call_count, 2)

    def test_ensure_models_on_demand_engine_filter(self) -> None:
        downloaded_urls: list[str] = []

        def fake_download(url, dest, sha, progress, cancel):
            downloaded_urls.append(url)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"x")

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with mock.patch("readout.models.download_verified", side_effect=fake_download), mock.patch(
                "readout.models.file_ok", return_value=False
            ), mock.patch("readout.models.refresh_english_voice_catalog", return_value=None):
                ensure_models(home, engines=("phonon",))
            self.assertTrue(downloaded_urls)
            self.assertFalse(any("kokoro" in u.lower() for u in downloaded_urls))

    def test_download_progress_does_not_rebuild_tray_menu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = App(Path(tmp))
            menu_calls = {"count": 0}
            titles: list[str] = []

            class FakeIcon:
                def __init__(self) -> None:
                    self._title = ""

                @property
                def title(self):
                    return self._title

                @title.setter
                def title(self, value):
                    self._title = value
                    titles.append(value)

                def update_menu(self):
                    menu_calls["count"] += 1

                def notify(self, msg, title):
                    pass

            app._icon = FakeIcon()

            def fake_ensure(home, progress, cancel, *, force=False, engines=None):
                for i in range(1, 50):
                    progress("model.q8.gguf", i * 256 * 1024, 50 * 256 * 1024)
                return True

            with mock.patch("readout.models.ensure_models", side_effect=fake_ensure), mock.patch(
                "readout.models.status_lines", return_value=["Phonon 31M: ready"]
            ):
                app._download_models(engines=("phonon",))

            # Progress loop must NOT spam update_menu(); only _refresh_model_status updates menu at the end.
            self.assertLessEqual(menu_calls["count"], 1)
            self.assertLess(len(titles), 10)

    def test_hotkey_conflict_notifies_user(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = App(Path(tmp))
            notices: list[str] = []
            app._icon = object()
            app._notify = lambda msg, always=True: notices.append(msg)  # type: ignore[method-assign]
            app._on_hotkey_failed(["ctrl+alt+r"])
            self.assertEqual(len(notices), 1)
            self.assertIn("ctrl+alt+r", notices[0])

    def test_switching_engine_during_download_queues_next_engine(self) -> None:
        started_phonon = threading.Event()
        release_phonon = threading.Event()
        calls: list[tuple[str, ...] | None] = []

        def fake_ensure(home, progress, cancel, *, force=False, engines=None):
            calls.append(tuple(engines) if engines is not None else None)
            if engines and "phonon" in engines:
                started_phonon.set()
                release_phonon.wait(timeout=2.0)
            return True

        with tempfile.TemporaryDirectory() as tmp:
            app = App(Path(tmp))
            app._notify = lambda msg, always=True: None  # type: ignore[method-assign]
            with mock.patch("readout.models.ensure_models", side_effect=fake_ensure), mock.patch(
                "readout.models.status_lines", return_value=["Phonon 31M: ready", "Kokoro 82M fp32: ready"]
            ):
                t = threading.Thread(target=lambda: app._download_models(engines=("phonon",)))
                t.start()
                self.assertTrue(started_phonon.wait(timeout=2.0))
                # Request Kokoro while Phonon is still downloading.
                app._download_models(engines=("kokoro",))
                release_phonon.set()
                t.join(timeout=3.0)
            self.assertEqual(calls, [("phonon",), ("kokoro",)])


if __name__ == "__main__":
    unittest.main()
