"""Chapter failures and resume, sentence splitting and pauses, skip latency, clipboard, and EPUB notes."""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from readout import cli, winloop  # noqa: E402
from readout.app import App  # noqa: E402
from readout.chunker import SpeechChunk, shorten_first_chunk, split_for_speech  # noqa: E402
from readout.config import SPEED_MIN, SPEED_PRESETS, config_from_dict  # noqa: E402
from readout.convert import ConversionIncomplete, convert_document, split_convert_options  # noqa: E402
from readout.documents import chapters_from_path  # noqa: E402
from readout.engines.base import AudioChunk  # noqa: E402
from readout.engines.kokoro import KokoroEngine, pause_seconds  # noqa: E402
from readout.engines.phonon import effective_speed, speed_to_duration_delta  # noqa: E402
from readout.mp3encode import id3_size  # noqa: E402
from readout.player import MemoryPlayer  # noqa: E402
from readout.speaker import Speaker  # noqa: E402


def wait_until(check, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.005)
    return bool(check())


class ToneEngine:
    id = "phonon"

    def __init__(self, fail_on: str = "", error: type[Exception] = RuntimeError) -> None:
        self.fail_on = fail_on
        self.error = error
        self.spoken: list[str] = []

    def synthesize(self, text, voice, speed, stop):
        self.spoken.append(str(text))
        if self.fail_on and self.fail_on in text:
            raise self.error("synthesis failed")
        yield AudioChunk(samples=np.full(12000, 0.1, dtype=np.float32), sample_rate=24000)


class ConversionTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.doc = self.root / "book.txt"
        self.doc.write_text(
            "\n\n".join(f"Chapter {i}\n\nBody number {i}." for i in range(1, 6)), encoding="utf-8"
        )
        self.folder = self.root / "book (audio)"

    def names(self, folder: Path) -> list[str]:
        return sorted(item.name for item in folder.glob("*.mp3"))

    def cancel_at(self, chapter: int):
        cancel = threading.Event()

        def progress(_name, index, _total, _title) -> None:
            if index == chapter:
                cancel.set()

        return {"cancel": cancel, "progress": progress}

    def test_one_failed_chapter_keeps_the_others_and_is_filled_in_later(self) -> None:
        with self.assertRaises(ConversionIncomplete) as caught:
            convert_document(self.doc, ToneEngine("number 3"), "v", 1.0)
        self.assertEqual(len(caught.exception.written), 4)
        self.assertEqual([title for title, _exc in caught.exception.failures], ["Chapter 3"])
        self.assertEqual(len(self.names(self.folder)), 4)

        engine = ToneEngine()
        written = convert_document(self.doc, engine, "v", 1.0)
        self.assertEqual(engine.spoken, ["Chapter 3", "Body number 3."])
        self.assertEqual(len(written), 5)
        playlist = (self.folder / "playlist.m3u8").read_text(encoding="utf-8").splitlines()
        self.assertEqual(playlist[1:], self.names(self.folder))
        self.assertFalse(list(self.root.glob(".*tmp*")))

    def test_cancelled_run_continues_but_not_with_another_voice(self) -> None:
        convert_document(self.doc, ToneEngine(), "v", 1.0, **self.cancel_at(4))
        self.assertEqual(len(self.names(self.folder)), 3)
        other = ToneEngine()
        convert_document(self.doc, other, "other", 1.0, **self.cancel_at(2))
        self.assertIn("Body number 1.", other.spoken)
        # The first run is untouched; the other voice went next to it.
        self.assertEqual(len(self.names(self.folder)), 3)
        self.assertEqual(len(self.names(self.root / "book (audio) (partial)")), 1)
        engine = ToneEngine()
        convert_document(self.doc, engine, "v", 1.0)
        self.assertEqual(engine.spoken, ["Chapter 4", "Body number 4.", "Chapter 5", "Body number 5."])

    def test_repeated_cancel_never_loses_finished_chapters(self) -> None:
        convert_document(self.doc, ToneEngine(), "v", 1.0, **self.cancel_at(4))
        cancelled = threading.Event()
        cancelled.set()
        convert_document(self.doc, ToneEngine(), "v", 1.0, cancel=cancelled)
        convert_document(self.doc, ToneEngine(), "v", 1.0, **self.cancel_at(5))
        self.assertEqual(len(self.names(self.folder)), 4)
        self.assertEqual([item.name for item in self.root.iterdir() if item.is_dir()], [self.folder.name])

    def test_finished_conversion_is_rendered_again_and_never_replaced_by_a_partial_one(self) -> None:
        convert_document(self.doc, ToneEngine(), "v", 1.0)
        engine = ToneEngine()
        convert_document(self.doc, engine, "v", 1.0)
        self.assertEqual(len(engine.spoken), 10)
        with self.assertRaises(ConversionIncomplete):
            convert_document(self.doc, ToneEngine("number 5"), "v", 1.0)
        self.assertEqual(len(self.names(self.folder)), 5)
        self.assertEqual(len(self.names(self.root / "book (audio) (partial)")), 4)

    def test_gives_up_early_when_every_chapter_would_fail(self) -> None:
        for engine, tries in ((ToneEngine("Chapter"), 3), (ToneEngine("Chapter", OSError), 1)):
            with self.assertRaises(engine.error):
                convert_document(self.doc, engine, "v", 1.0)
            self.assertEqual(len(engine.spoken), tries)
        self.assertFalse(self.folder.exists())

    def test_cancelled_merge_continues_into_one_file_with_chapter_marks(self) -> None:
        convert_document(self.doc, ToneEngine(), "v", 1.0, merge=True, **self.cancel_at(4))
        self.assertEqual(len(self.names(self.folder)), 3)
        engine = ToneEngine()
        written = convert_document(self.doc, engine, "v", 1.0, merge=True)
        self.assertEqual(len(engine.spoken), 4)
        self.assertEqual([item.name for item in written], ["book.mp3"])
        self.assertEqual(self.names(self.folder), ["book.mp3"])
        self.assertFalse((self.folder / "playlist.m3u8").exists())
        data = written[0].read_bytes()
        tag, audio = data[: id3_size(written[0])], data[id3_size(written[0]) :]
        self.assertEqual(tag.count(b"CHAP"), 5)
        self.assertEqual(tag.count(b"CTOC"), 1)
        end = 0
        for index in range(5):
            at = tag.index(b"chp%d\x00" % index, tag.index(b"CHAP")) + 5
            start, stop = (int.from_bytes(tag[at + n : at + n + 4], "big") for n in (0, 4))
            self.assertEqual(start, end)
            end = stop
        self.assertEqual(end, len(audio) * 8 // 64)


class ConvertCommandTests(unittest.TestCase):
    def test_options_are_separated_from_files(self) -> None:
        rest, options = split_convert_options(
            ["convert", "--engine=kokoro", "a.pdf", "--voice", "bf_emma", "--speed", "0.6", "--merge", "--out", "D"]
        )
        self.assertEqual(rest, ["convert", "a.pdf", "--out", "D"])
        self.assertEqual((options.engine, options.voice, options.speed, options.merge), ("kokoro", "bf_emma", 0.6, True))
        self.assertFalse(split_convert_options(["convert", "--no-merge"])[1].merge)
        self.assertIsNone(split_convert_options(["convert", "a.pdf"])[1].merge)
        # Not a convert command: left alone.
        self.assertEqual(split_convert_options(["--speed", "9"])[0], ["--speed", "9"])
        for bad in (["--speed", "fast"], ["--speed", "nan"], ["--speed", "3"], ["--engine", "x"], ["--voice"]):
            with self.assertRaises(ValueError):
                split_convert_options(["convert", *bad])

    def test_flags_reach_the_conversion_without_changing_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            doc = home / "a.txt"
            doc.write_text("Hello there.", encoding="utf-8")
            command = ["convert", "--engine", "kokoro", "--voice", "BF_EMMA", "--speed", "0.5", "--merge", str(doc)]
            with mock.patch.dict("os.environ", {"READOUT_HOME": tmp}), mock.patch(
                "readout.models.ensure_models"
            ), mock.patch("readout.cli.open_engine") as opened, mock.patch(
                "readout.convert.convert_document", return_value=[]
            ) as convert, mock.patch("readout.cli.setup_logging"):
                self.assertEqual(cli.main(command), 0)
                self.assertEqual(cli.main(["convert", "--voice", "nobody", str(doc)]), 2)
            self.assertEqual(opened.call_args.args[1], "kokoro")
            self.assertEqual(convert.call_args.args[2:4], ("bf_emma", 0.5))
            self.assertTrue(convert.call_args.kwargs["merge"])
            self.assertIn('"engine": "phonon"', (home / "config.json").read_text(encoding="utf-8"))


class SentenceTests(unittest.TestCase):
    def test_words_that_look_like_abbreviations_can_end_a_sentence(self) -> None:
        for text in (
            "He said no. Then he left.",
            "He said 'no.' Then he left.",
            "I know who I am. You do not.",
            "We met at 5 pm. It rained.",
            "Pens, paper, etc. Next topic.",
        ):
            self.assertEqual(len(split_for_speech(text)), 2, text)

    def test_real_abbreviations_stay_whole(self) -> None:
        for text in (
            "See No. 5 for details.",
            "We met at 5 pm. on Monday.",
            "Pens, paper, etc. are here.",
            "Acme Co. Ltd. sells tea.",
            "Dr. Smith saw Fig. 3 today.",
        ):
            self.assertEqual(split_for_speech(text), [text])

    def test_separators_are_skipped_and_paragraph_ends_are_marked(self) -> None:
        chunks = split_for_speech("One. Two.\n\n* * *\n\nThree.")
        self.assertEqual(chunks, ["One.", "Two.", "Three."])
        self.assertEqual([chunk.ends_paragraph for chunk in chunks], [False, True, True])
        wrapped = split_for_speech("A hard wrapped\nline goes on.", clean_pdf=False)
        self.assertEqual([chunk.ends_paragraph for chunk in wrapped], [False, True])

    def test_long_first_sentence_is_cut_at_a_clause(self) -> None:
        text = "This is the opening clause of a sentence, " + "and it keeps going with more words, " * 5 + "until it ends."
        parts = shorten_first_chunk([SpeechChunk(text, True), SpeechChunk("Next.")])
        self.assertEqual(len(parts), 3)
        self.assertLessEqual(len(parts[0]), 120)
        self.assertEqual(f"{parts[0]} {parts[1]}", text)
        self.assertTrue(parts[1].ends_paragraph)
        self.assertEqual(shorten_first_chunk(["word " * 60]), ["word " * 60])


class KokoroTests(unittest.TestCase):
    def test_pause_follows_punctuation_and_speed(self) -> None:
        self.assertEqual(
            [pause_seconds(t) for t in ("End.", 'He said "go."', "first,", "cut here", SpeechChunk("Title", True))],
            [0.25, 0.25, 0.1, 0.0, 0.5],
        )
        engine = KokoroEngine(Path("m"), Path("v"))
        engine._kokoro = mock.Mock(create=lambda *a, **k: (np.ones(2400, dtype=np.float32), 24000))
        for speed, silence in ((1.0, 6000), (0.5, 12000)):
            (chunk,) = engine.synthesize("End.", "af_heart", speed, threading.Event())
            self.assertEqual(chunk.samples.size, 2400 + silence)
            self.assertFalse(chunk.samples[2400:].any())

    def test_benchmark_is_not_shared_between_computers(self) -> None:
        with mock.patch.dict(sys.modules, {"onnxruntime": mock.Mock(__version__="1.0")}):
            with mock.patch("readout.engines.kokoro.dml_device_name", return_value="GPU A"):
                first = KokoroEngine._bench_key(0)
            with mock.patch("readout.engines.kokoro.dml_device_name", return_value="GPU B"):
                self.assertNotEqual(first, KokoroEngine._bench_key(0))


class SlowWholeEngine(ToneEngine):
    """Like Kokoro: a sentence cannot be interrupted once it started."""

    id = "kokoro"
    whole_sentence = True

    def __init__(self, seconds: float) -> None:
        super().__init__()
        self.seconds = seconds
        self.inside = 0
        self.overlapped = False
        self.finished: list[str] = []

    def synthesize(self, text, voice, speed, stop):
        if stop.is_set():
            return
        self.inside += 1
        self.overlapped = self.overlapped or self.inside > 1
        self.spoken.append(str(text))
        time.sleep(self.seconds)
        self.finished.append(str(text))
        self.inside -= 1
        yield AudioChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)


class PlayerThatStaysOnFirst(MemoryPlayer):
    """Playback never gets past the first chunk written."""

    log: list[int] = []

    def write(self, samples, sample_rate, *, chunk_index=None):
        self.log.append(chunk_index)
        if self._current_chunk_index is None:
            self._current_chunk_index = chunk_index
        while not self._stopped:
            time.sleep(0.005)


class SkipLatencyTests(unittest.TestCase):
    def test_controls_do_not_wait_for_the_engine_and_ready_audio_is_reused(self) -> None:
        engine = SlowWholeEngine(0.4)
        player = type("Player", (PlayerThatStaysOnFirst,), {"log": []})
        speaker = Speaker(player_factory=player)
        speaker.start("One. Two. Three. Four.", engine, "v", 1.0)
        # "Two." is ready and the engine is busy with "Three.".
        self.assertTrue(wait_until(lambda: len(engine.spoken) == 3))
        started = time.monotonic()
        self.assertTrue(speaker.skip_next())
        self.assertTrue(wait_until(lambda: player.log == [0, 1]))
        self.assertTrue(speaker.prev_sentence())
        self.assertTrue(wait_until(lambda: player.log == [0, 1, 0]))
        self.assertLess(time.monotonic() - started, 0.25)
        # The interrupted sentence is kept too, and the engine is never used twice at once.
        self.assertTrue(wait_until(lambda: len(engine.finished) == 4))
        self.assertEqual(engine.spoken, ["One.", "Two.", "Three.", "Four."])
        self.assertFalse(engine.overlapped)
        started = time.monotonic()
        speaker.stop()
        self.assertLess(time.monotonic() - started, 0.25)
        self.assertFalse(speaker.active)

    def test_new_text_does_not_get_audio_or_errors_of_the_old_one(self) -> None:
        errors: list[str] = []
        played = threading.Event()

        class LateFailure(SlowWholeEngine):
            def synthesize(self, text, voice, speed, stop):
                time.sleep(0.2)
                raise RuntimeError("old read")
                yield

        speaker = Speaker(player_factory=MemoryPlayer, on_error=errors.append)
        speaker.start("Old text.", LateFailure(0), "v", 1.0)
        time.sleep(0.05)
        engine = SlowWholeEngine(0.01)
        speaker._on_state_change = lambda state: played.set() if state == "idle" else None
        speaker.start("New text.", engine, "v", 1.0)
        self.assertTrue(wait_until(lambda: not speaker.active))
        self.assertEqual(engine.spoken, ["New text."])
        self.assertEqual(errors, [])
        self.assertIsNone(speaker.last_error)

    def test_wait_for_synthesis_covers_a_stopped_read(self) -> None:
        engine = SlowWholeEngine(0.3)
        speaker = Speaker(player_factory=MemoryPlayer)
        speaker.start("One.", engine, "v", 1.0)
        self.assertTrue(wait_until(lambda: engine.inside == 1))
        speaker.stop()
        speaker.wait_for_synthesis(timeout=3.0)
        self.assertEqual(engine.inside, 0)


class SettingsTests(unittest.TestCase):
    def test_slow_presets_are_usable_by_both_engines(self) -> None:
        self.assertEqual(SPEED_PRESETS[:3], (0.5, 0.6, 0.7))
        self.assertGreaterEqual(min(SPEED_PRESETS), SPEED_MIN)
        slow = (0.5, 0.6, 0.7, 0.75, 0.8, 0.9)
        fast = (1.1, 1.15, 1.3, 1.5)
        for speed in SPEED_PRESETS:
            self.assertEqual(config_from_dict({"speed": speed}).speed, speed)
            self.assertEqual(effective_speed(speed), speed)
        for speed in slow:
            self.assertAlmostEqual(
                speed_to_duration_delta(speed), min(2.0, (1.0 - speed) * 4.0)
            )
        self.assertAlmostEqual(speed_to_duration_delta(0.9), 0.4)
        self.assertAlmostEqual(speed_to_duration_delta(0.75), 1.0)
        self.assertAlmostEqual(speed_to_duration_delta(0.7), 1.2)
        self.assertAlmostEqual(speed_to_duration_delta(0.5), 2.0)
        self.assertAlmostEqual(speed_to_duration_delta(1.0), 0.0)
        for speed in fast:
            self.assertAlmostEqual(speed_to_duration_delta(speed), 1.0 - speed)
        self.assertAlmostEqual(speed_to_duration_delta(1.5), -0.5)
        self.assertEqual(speed_to_duration_delta(float("nan")), 0.0)
        self.assertEqual(speed_to_duration_delta(float("inf")), 0.0)

    def test_empty_hotkey_is_off_and_missing_one_is_default(self) -> None:
        config = config_from_dict({"hotkey_stop": "", "hotkey_next": None})
        self.assertEqual(config.hotkey_stop, "")
        self.assertEqual(config_from_dict(config.to_dict()).hotkey_stop, "")
        self.assertEqual(config.hotkey_next, "ctrl+alt+right")
        self.assertEqual(config.hotkey_read, "ctrl+alt+r")

    def test_unreachable_phonon_speed_is_reported_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = App(Path(tmp))
            app._notify = mock.Mock()
            app.config.speed = 2.0
            app._warn_if_speed_is_limited("kokoro")
            app._notify.assert_not_called()
            app._warn_if_speed_is_limited("phonon")
            app._warn_if_speed_is_limited("phonon")
            app._notify.assert_called_once()


class ModelQueueTests(unittest.TestCase):
    def test_request_made_while_the_lock_is_released_still_runs(self) -> None:
        for first in ("download", "import"):
            with self.subTest(first), tempfile.TemporaryDirectory() as tmp:
                app = App(Path(tmp))
                app._notify = mock.Mock()
                calls: list[tuple[str, ...]] = []
                late = threading.Thread(target=lambda app=app: app._download_models(engines=("kokoro",)))
                real = app._models_lock

                class LockWithLateRequest:
                    """Starts another request at the last moment before the release."""

                    def acquire(self, blocking=True, real=real):
                        return real.acquire(blocking)

                    def release(self, real=real, late=late):
                        if late.ident is None:
                            late.start()
                            time.sleep(0.05)
                        real.release()

                app._models_lock = LockWithLateRequest()

                def ensure(_home, _progress, _cancel, *, force=False, engines=None, calls=calls):
                    calls.append(engines)
                    return False

                with mock.patch("readout.models.ensure_models", ensure), mock.patch(
                    "readout.models.status_lines", return_value=[]
                ), mock.patch("readout.app.choose_folder", return_value=None):
                    if first == "download":
                        app._download_models(engines=("phonon",))
                    else:
                        app._import_models()
                    late.join(timeout=3.0)
                self.assertIn(("kokoro",), calls)
                self.assertFalse(app._pending_download_engines)

    def test_engine_queued_during_an_import_is_downloaded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = App(Path(tmp))
            app._notify = mock.Mock()

            def pick(_title):
                app._download_models(engines=("kokoro",))

            with mock.patch("readout.models.ensure_models", return_value=False) as ensure, mock.patch(
                "readout.models.status_lines", return_value=[]
            ), mock.patch("readout.app.choose_folder", pick):
                app._import_models()
            self.assertEqual(ensure.call_args.kwargs["engines"], ("kokoro",))


class ClipboardListenerTests(unittest.TestCase):
    def updates(self, *, wanted: bool, private: bool) -> tuple[int, int]:
        heard: list[str] = []
        loop = winloop.WinLoop("", "", None, None, heard.append, clipboard_wanted=lambda: wanted)
        loop._spawn = lambda _name, fn, *args: fn(*args)
        with mock.patch.object(winloop, "user32", mock.Mock()), mock.patch.object(
            winloop, "clipboard_is_private", return_value=private
        ), mock.patch.object(winloop, "read_clipboard", return_value="secret") as read:
            loop._dispatch(1, winloop.WM_CLIPBOARDUPDATE, 0, 0)
        return read.call_count, len(heard)

    def test_clipboard_is_read_only_when_wanted_and_not_private(self) -> None:
        self.assertEqual(self.updates(wanted=True, private=False), (1, 1))
        self.assertEqual(self.updates(wanted=False, private=False), (0, 0))
        self.assertEqual(self.updates(wanted=True, private=True), (0, 0))


@unittest.skipUnless(sys.platform == "win32", "uses the Windows clipboard")
class WindowsClipboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.loop = winloop.WinLoop("", "", None, None, lambda _text: None, clipboard_wanted=lambda: False)
        self.loop.start()
        self.addCleanup(self.loop.close)
        self.assertTrue(wait_until(lambda: bool(self.loop.hwnd)))

    def put(self, text: str) -> int:
        from readout.winapi import user32

        block = [(winloop.CF_UNICODETEXT, (text + "\0").encode("utf-16-le"))]
        self.assertTrue(
            winloop.restore_clipboard(self.loop.hwnd, block, int(user32.GetClipboardSequenceNumber()))
        )
        return int(user32.GetClipboardSequenceNumber())

    def test_content_is_put_back_unless_something_newer_was_copied(self) -> None:
        self.put("before")
        saved = winloop.save_clipboard(self.loop.hwnd)
        sequence = self.put("selection")
        self.assertTrue(winloop.restore_clipboard(self.loop.hwnd, saved, sequence))
        self.assertEqual(winloop.read_clipboard(), "before")
        sequence = self.put("selection")
        self.put("newer")
        self.assertFalse(winloop.restore_clipboard(self.loop.hwnd, saved, sequence))
        self.assertEqual(winloop.read_clipboard(), "newer")

    def test_private_marker_is_seen(self) -> None:
        from readout.winapi import user32

        self.put("plain")
        self.assertFalse(winloop.clipboard_is_private())
        marker = user32.RegisterClipboardFormatW(winloop.PRIVATE_CLIPBOARD_FORMATS[0])
        winloop.restore_clipboard(self.loop.hwnd, [(marker, b"\0" * 4)], int(user32.GetClipboardSequenceNumber()))
        self.assertTrue(winloop.clipboard_is_private())


class EpubTests(unittest.TestCase):
    def book(self, pages: dict[str, tuple[str, str, str]]) -> list:
        """``{id: (manifest attributes, itemref attributes, body)}``"""
        items = "".join(
            f'<item id="{k}" href="{k}.xhtml" media-type="application/xhtml+xml" {v[0]}/>' for k, v in pages.items()
        )
        refs = "".join(f'<itemref idref="{k}" {v[1]}/>' for k, v in pages.items())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.epub"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("c.opf", f"<package><manifest>{items}</manifest><spine>{refs}</spine></package>")
                for key, value in pages.items():
                    archive.writestr(f"{key}.xhtml", f"<html><body>{value[2]}</body></html>")
            return chapters_from_path(path)

    def test_contents_and_pages_outside_the_reading_order_are_left_out(self) -> None:
        nav = ('properties="nav"', "", "<h1>Contents</h1><p>One</p>")
        chapters = self.book(
            {"nav": nav, "a": ("", "", "<h1>One</h1><p>Text.</p>"), "x": ("", 'linear="no"', "<p>Answers.</p>")}
        )
        self.assertEqual([chapter.title for chapter in chapters], ["One"])
        # A book with nothing else is still read.
        self.assertEqual([chapter.title for chapter in self.book({"nav": nav})], ["Contents"])

    def test_note_references_are_dropped_but_other_superscripts_stay(self) -> None:
        body = (
            '<p>He came<sup><a href="#n1">1</a></sup> home<a href="n.xhtml#n2"><sup>[2]</sup></a>.</p>'
            '<p xmlns:epub="x">Then<a epub:type="noteref" href="#n3">3</a> he slept.</p>'
            '<p>The 1<sup>st</sup> x<sup>2</sup> <a href="#c">chapter 4</a>.</p>'
            "<p>Open<sup>5</p><p>After.</p>"
        )
        (chapter,) = self.book({"a": ("", "", body)})
        self.assertEqual(
            chapter.text.splitlines(),
            ["He came home.", "Then he slept.", "The 1st x2 chapter 4.", "Open5", "After."],
        )


if __name__ == "__main__":
    unittest.main()
