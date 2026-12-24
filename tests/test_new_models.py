"""Tests for Kitten TTS 2 Mini, Phonon 13.3M / 40M, license notices, and model pins."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from readout.chunker import SpeechChunk  # noqa: E402
from readout.config import DEFAULT_VOICES, ENGINES, config_from_dict, load_config  # noqa: E402
from readout.convert import split_convert_options  # noqa: E402
from readout.engines.base import pause_seconds  # noqa: E402
from readout.engines.kitten import (  # noqa: E402
    END_TOKEN,
    SAMPLE_RATE,
    KittenEngine,
    _espeak_to_kitten_phonemes,
    _postprocess_waveform,
    kitten_voice_catalog,
    normalize_kitten_text,
    phonemes_to_token_ids,
    resolve_kitten_voice,
)
from readout.engines.phonon import PhononEngine  # noqa: E402
from readout.fetch import _hf_token_for, download_verified  # noqa: E402
from readout.model_pins import (  # noqa: E402
    FILES,
    OPTIONAL_ENGINES,
    PUBLIC_ENGINES,
    engine_notice,
    format_engine_notice,
)
from readout.models import (  # noqa: E402
    engine_ready,
    engine_weights_ready,
    ensure_models,
    import_model_folder,
    status_lines,
)
from readout.runtime import open_engine  # noqa: E402


class KittenEngineTests(unittest.TestCase):
    def test_voice_catalog_and_resolution(self) -> None:
        voices = kitten_voice_catalog()
        self.assertEqual(len(voices), 11)
        ids = [v.id for v in voices]
        self.assertIn("eleanor", ids)
        self.assertIn("danny", ids)
        self.assertEqual(resolve_kitten_voice("Eleanor"), "eleanor")
        self.assertEqual(resolve_kitten_voice("DANNY"), "danny")
        self.assertEqual(resolve_kitten_voice(""), "eleanor")
        with self.assertRaises(ValueError):
            resolve_kitten_voice("nonexistent_voice")

    def test_espeak_mapping_and_tokenization(self) -> None:
        ps = _espeak_to_kitten_phonemes("həlˈo^ʊ wˈɜːld! d^ʒʌst a^ɪ t^ʃɛk.")
        self.assertIn("O", ps)
        self.assertIn("ʤ", ps)
        self.assertIn("I", ps)
        self.assertIn("ʧ", ps)
        self.assertNotIn("^", ps)
        self.assertNotIn("ː", ps)

        vocab = {",": 3, "h": 50, "i": 51, " ": 16}
        tokens = phonemes_to_token_ids("hi (i)", vocab)
        self.assertEqual(tokens[0], 0)
        self.assertEqual(tokens[-2:], [END_TOKEN, 0])
        self.assertEqual(tokens, [0, 50, 51, 16, 3, 51, 3, END_TOKEN, 0])

    def test_normalize_kitten_text_uses_locale_and_logs_errors(self) -> None:
        seen_kwargs: list[dict] = []

        def _fake_normalize(text: str, **kwargs) -> str:
            seen_kwargs.append(kwargs)
            self.assertEqual(kwargs.get("locale"), "en-US")
            return "five dollars twenty cents on march fourth twenty twenty five"

        fake_mod = mock.MagicMock(normalize_text=_fake_normalize)
        with mock.patch.dict(sys.modules, {"kitten_text_processing": fake_mod}):
            out = normalize_kitten_text("$5.20 on 3/4/2025")
        self.assertEqual(out, "five dollars twenty cents on march fourth twenty twenty five")
        self.assertEqual(seen_kwargs, [{"locale": "en-US"}])

        # Errors from normalize_text are logged as warnings rather than silently swallowed.
        bad_mod = mock.MagicMock(normalize_text=mock.MagicMock(side_effect=RuntimeError("boom")))
        with mock.patch.dict(sys.modules, {"kitten_text_processing": bad_mod}):
            with self.assertLogs("readout", level="WARNING") as logs:
                out = normalize_kitten_text("Hello world.")
        self.assertEqual(out, "Hello world.")
        self.assertTrue(any("kitten-text-processing failed" in line for line in logs.output))

    def test_normalize_kitten_text_with_real_library(self) -> None:
        try:
            import kitten_text_processing  # noqa: F401
        except ImportError:
            self.skipTest("kitten-text-processing is not installed in this environment")
        out = normalize_kitten_text("$5.20 on 3/4/2025")
        self.assertEqual(out, "five dollars twenty cents on march fourth twenty twenty five")

    def test_postprocess_waveform_trims_and_fades(self) -> None:
        wav = np.ones(1000, dtype=np.float32) * 0.5
        dur = np.array([2, 6, 2], dtype=np.int64)
        trimmed = _postprocess_waveform(wav, dur, keep_start=False)
        self.assertLess(len(trimmed), len(wav))
        self.assertAlmostEqual(float(trimmed[0]), 0.0, places=5)
        self.assertAlmostEqual(float(trimmed[-1]), 0.0, places=5)

    def test_synthesize_appends_pause_and_joins_long_utterance_into_one_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "kitten_tts_2_mini.onnx"
            model_path.write_bytes(b"fake-onnx")
            vocab_path = root / "vocab.json"
            vocab = {",": 3, ".": 4, " ": 16, "h": 50, "e": 47, "l": 54, "o": 57, "O": 31}
            vocab_path.write_text(json.dumps(vocab), encoding="utf-8")
            voices_path = root / "voices_en.npz"
            pack = np.zeros((510, 256), dtype=np.float32)
            pack[:, 0] = 1.0
            np.savez(voices_path, eleanor=pack)

            calls: list[dict] = []

            class _FakeSession:
                def run(self, _outputs, feeds):
                    calls.append(feeds)
                    wav = np.full((1200,), 0.25, dtype=np.float32)
                    dur = np.array([1, 2, 2, 1], dtype=np.int64)
                    return wav, dur

            # Long phoneme string (> 350 chars) forces multiple ONNX calls, which must be
            # concatenated into a single AudioChunk with trailing sentence/paragraph silence.
            long_phonemes = ("hɛlO " * 90).strip() + "."
            engine = KittenEngine(
                model_path,
                voices_path,
                vocab_path,
                phonemize_fn=lambda text: long_phonemes,
            )
            engine._session = _FakeSession()
            stop = threading.Event()
            sentence = SpeechChunk("Hello world.", ends_paragraph=True)
            chunks = list(engine.synthesize(sentence, "Eleanor", 1.0, stop))
            self.assertEqual(len(chunks), 1)
            self.assertGreater(len(calls), 1)
            self.assertEqual(chunks[0].sample_rate, SAMPLE_RATE)
            expected_pause = int(pause_seconds(sentence) * SAMPLE_RATE)
            self.assertEqual(expected_pause, int(0.5 * SAMPLE_RATE))
            self.assertTrue(np.all(chunks[0].samples[-expected_pause:] == 0.0))

            # Respects stop event immediately.
            stop.set()
            self.assertEqual(list(engine.synthesize("Hello.", "eleanor", 1.0, stop)), [])


class OptionalPhononAndPinsTests(unittest.TestCase):
    def test_pins_and_notices(self) -> None:
        self.assertEqual(OPTIONAL_ENGINES, frozenset({"phonon13", "phonon40"}))
        self.assertIn("kitten", PUBLIC_ENGINES)
        self.assertNotIn("phonon13", PUBLIC_ENGINES)
        self.assertNotIn("phonon40", PUBLIC_ENGINES)
        for eng in ("phonon13", "phonon40"):
            notice = engine_notice(eng)
            self.assertIsNotNone(notice)
            assert notice is not None
            self.assertTrue(notice.non_commercial)
            self.assertTrue(notice.gated)
            text = format_engine_notice(eng)
            self.assertIsNotNone(text)
            assert text is not None
            self.assertIn("CC BY-NC 4.0", text)
            self.assertIn("HF_TOKEN", text)
            self.assertIn(notice.repo_url, text)
        self.assertIsNone(engine_notice("kitten"))
        self.assertIsNone(engine_notice("phonon"))

        kitten_pins = [item for item in FILES if item.engine == "kitten"]
        self.assertEqual(len(kitten_pins), 4)
        self.assertTrue(all(item.sha256 for item in kitten_pins))

    def test_default_ensure_models_never_downloads_optional_engines(self) -> None:
        seen_urls: list[str] = []

        def _fake_download(url, dest, sha256, progress=None, cancel=None, **kwargs):
            seen_urls.append(url)
            raise RuntimeError("stop")

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("readout.models.download_verified", side_effect=_fake_download):
                with self.assertRaises(Exception):
                    ensure_models(Path(tmp))
        self.assertFalse(any("phonon-13.3m" in u or "phonon-40m" in u for u in seen_urls))
        self.assertTrue(any("kitten-tts-2-mini" in u for u in seen_urls))

    def test_hf_token_scoped_and_stripped_on_cross_origin_redirect(self) -> None:
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_secret_123"}, clear=False):
            self.assertEqual(
                _hf_token_for("https://huggingface.co/gradium/phonon-13.3m-en/resolve/main/model.q8.gguf"),
                "hf_secret_123",
            )
            self.assertEqual(
                _hf_token_for("https://github.com/thewh1teagle/kokoro-onnx/releases/download/v1/x"),
                "",
            )

        payload = b"redirected-model-bytes"
        digest = hashlib.sha256(payload).hexdigest()
        received_target: list[str | None] = []
        received_origin: list[str | None] = []

        class _TargetHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                received_target.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                pass

        target_server = http.server.HTTPServer(("127.0.0.1", 0), _TargetHandler)
        target_port = target_server.server_address[1]

        class _RedirectHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                received_origin.append(self.headers.get("Authorization"))
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{target_port}/blob")
                self.end_headers()

            def log_message(self, format, *args):
                pass

        origin_server = http.server.HTTPServer(("127.0.0.1", 0), _RedirectHandler)
        origin_port = origin_server.server_address[1]

        t1 = threading.Thread(target=target_server.serve_forever, daemon=True)
        t2 = threading.Thread(target=origin_server.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dest1 = Path(tmp) / "gated.bin"
                dest2 = Path(tmp) / "public.bin"
                url = f"http://127.0.0.1:{origin_port}/file"
                with mock.patch("readout.fetch._hf_token_for", return_value="hf_secret_123"):
                    download_verified(url, dest1, digest, send_auth=True)
                    download_verified(url, dest2, digest, send_auth=False)
                self.assertEqual(dest1.read_bytes(), payload)
                self.assertEqual(dest2.read_bytes(), payload)
        finally:
            origin_server.shutdown()
            target_server.shutdown()
            origin_server.server_close()
            target_server.server_close()

        # First download (send_auth=True): origin gets token, redirected target does NOT.
        # Second download (send_auth=False): neither origin nor target gets token.
        self.assertEqual(received_origin, ["Bearer hf_secret_123", None])
        self.assertEqual(received_target, [None, None])

    def test_config_runtime_and_convert_options(self) -> None:
        for eng in ("phonon", "kokoro", "kitten", "phonon13", "phonon40"):
            self.assertIn(eng, ENGINES)
            self.assertIn(eng, DEFAULT_VOICES)
        cfg = config_from_dict({"engine": "kitten", "voices": {"kitten": "danny"}})
        self.assertEqual(cfg.engine, "kitten")
        self.assertEqual(cfg.voice_for("kitten"), "danny")
        self.assertEqual(cfg.voice_for("phonon13"), "Easton")
        self.assertEqual(cfg.voice_for("phonon40"), "Easton")

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            k = open_engine(home, "kitten")
            self.assertIsInstance(k, KittenEngine)
            self.assertEqual(k.id, "kitten")
            p13 = open_engine(home, "phonon13")
            self.assertIsInstance(p13, PhononEngine)
            self.assertEqual(p13.id, "phonon13")
            self.assertEqual(p13.label, "Phonon 13.3M")
            self.assertEqual(p13.catalog_path, home / "models" / "phonon" / "voices.en.jsonl")
            p40 = open_engine(home, "phonon40")
            self.assertEqual(p40.id, "phonon40")
            self.assertEqual(p40.label, "Phonon 40M")

        rest, opts = split_convert_options(["convert", "--engine", "kitten", "--voice", "eleanor", "a.txt"])
        self.assertEqual(rest, ["convert", "a.txt"])
        self.assertEqual(opts.engine, "kitten")
        self.assertEqual(opts.voice, "eleanor")

    def test_optional_phonon_requires_shared_voices_for_ready_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            # Simulate phonon13 weights present, but shared Phonon voices missing.
            with mock.patch("readout.models.engine_weights_ready", side_effect=lambda h, e: e == "phonon13"):
                with mock.patch("readout.models.phonon_voices_ready", return_value=False):
                    self.assertFalse(engine_ready(home, "phonon13"))
                    lines = status_lines(home)
                    self.assertIn("Phonon 13.3M (CC BY-NC): voices missing", lines)

            # Verify import_model_folder matches size-pinned phonon13 config.json alongside its directory.
            drop = home / "drop" / "phonon13"
            drop.mkdir(parents=True)
            cfg_pin = next(p for p in FILES if p.relpath == "phonon13/config.json")
            (drop / "config.json").write_bytes(b"x" * cfg_pin.size)
            copied = import_model_folder(home / "drop", home)
            self.assertIn("phonon13/config.json", copied)

    def test_app_cancel_optional_engine_keeps_previous_engine(self) -> None:
        from readout.app import App

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            app = App(home)
            self.assertEqual(app.config.engine, "phonon")
            with (
                mock.patch.object(app, "_confirm_optional_download", return_value=False) as confirm,
                mock.patch.object(app, "_download_models") as dl,
                mock.patch.object(app, "_async") as run_async,
            ):
                app.set_engine("phonon13")
                confirm.assert_called_once_with("phonon13")
                dl.assert_not_called()
                run_async.assert_not_called()
            # Cancelling must NOT switch the active engine or save phonon13 to config.json.
            self.assertEqual(app.config.engine, "phonon")
            self.assertEqual(load_config(home / "config.json").engine, "phonon")


if __name__ == "__main__":
    unittest.main()
