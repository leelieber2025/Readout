"""Phonon English catalog derived from the pinned voices.jsonl, and download order."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from readout.fetch import DownloadError  # noqa: E402
from readout.model_pins import (  # noqa: E402
    FILES,
    VOICE_CATALOG_COUNT,
    VOICE_CATALOG_SHA256,
    VOICE_CATALOG_SIZE,
    VOICES_JSONL_RELPATH,
    VOICES_JSONL_SHA256,
    VOICES_JSONL_SIZE,
    PinnedFile,
)
from readout.models import (  # noqa: E402
    catalog_ok,
    derive_english_voice_catalog,
    download_order,
    english_voice_catalog_bytes,
    ensure_models,
    file_ok,
    refresh_english_voice_catalog,
)

FIXTURE = ROOT / "tests" / "fixtures" / "phonon-voices.jsonl"


def fixture_bytes() -> bytes:
    """The pinned voices.jsonl uses LF. A Windows checkout may have added CR."""
    return FIXTURE.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def _pin(relpath: str, payload: bytes, engine: str) -> PinnedFile:
    return PinnedFile(
        relpath,
        f"https://example.invalid/{relpath}",
        hashlib.sha256(payload).hexdigest(),
        len(payload),
        engine,
    )


class VoiceCatalogTests(unittest.TestCase):
    def test_filter_keeps_english_rows_and_original_fields(self) -> None:
        source = "\n".join(
            [
                json.dumps(
                    {"filename": "voices/a.safetensors", "name": "Zoey", "language": "en", "locale": "en-us"},
                    ensure_ascii=False,
                ),
                json.dumps(
                    {"filename": "voices/b.safetensors", "name": "Camille", "language": "fr"},
                    ensure_ascii=False,
                ),
                json.dumps(
                    {"filename": "voices/c.safetensors", "name": "Easton", "language": "en", "age": "Young Adult"},
                    ensure_ascii=False,
                ),
            ]
        ).encode()
        derived = english_voice_catalog_bytes(source)
        rows = [json.loads(line) for line in derived.decode().splitlines()]
        self.assertEqual([row["name"] for row in rows], ["Zoey", "Easton"])
        self.assertEqual(rows[1]["age"], "Young Adult")
        self.assertTrue(derived.endswith(b"\n"))

    def test_pinned_source_matches_the_1_1_0_catalog(self) -> None:
        source = fixture_bytes()
        self.assertEqual(len(source), VOICES_JSONL_SIZE)
        self.assertEqual(hashlib.sha256(source).hexdigest(), VOICES_JSONL_SHA256)
        pin = next(item for item in FILES if item.relpath == VOICES_JSONL_RELPATH)
        self.assertEqual(pin.sha256, VOICES_JSONL_SHA256)
        self.assertEqual(pin.size, VOICES_JSONL_SIZE)
        self.assertEqual(pin.engine, "phonon")
        derived = derive_english_voice_catalog(source)
        self.assertEqual(len(derived), VOICE_CATALOG_SIZE)
        self.assertEqual(len(derived), 12934)
        self.assertEqual(hashlib.sha256(derived).hexdigest(), VOICE_CATALOG_SHA256)
        rows = [json.loads(line) for line in derived.decode().splitlines() if line.strip()]
        self.assertEqual(len(rows), VOICE_CATALOG_COUNT)
        self.assertEqual(len(rows), 37)
        names = {row["name"] for row in rows}
        self.assertIn("Easton", names)
        pinned = {
            Path(item.relpath).name
            for item in FILES
            if item.relpath.startswith("phonon/voices/") and item.relpath.endswith(".safetensors")
        }
        self.assertEqual({Path(row["filename"]).name for row in rows}, pinned)
        self.assertTrue(all(row.get("language") == "en" for row in rows))

    def test_refresh_writes_catalog_from_verified_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            dest = home / "models" / VOICES_JSONL_RELPATH
            dest.parent.mkdir(parents=True)
            dest.write_bytes(fixture_bytes())
            stale = home / "models" / "phonon" / "voices.en.jsonl"
            stale.write_bytes(b'{"name":"Easton","filename":"voices/x.safetensors"}\n')
            self.assertFalse(catalog_ok(home))
            self.assertIsNone(refresh_english_voice_catalog(home))
            self.assertTrue(catalog_ok(home))
            catalog = (home / "models" / "phonon" / "voices.en.jsonl").read_bytes()
            self.assertEqual(len(catalog), 12934)
            self.assertIn(b"Easton", catalog)

    def test_phonon_files_are_downloaded_before_kokoro(self) -> None:
        ordered = download_order()
        engines = [item.engine for item in ordered]
        self.assertLess(engines.index("kokoro"), len(engines))
        first_kokoro = engines.index("kokoro")
        self.assertNotIn("phonon", engines[first_kokoro:])
        self.assertIn("phonon", engines[:first_kokoro])
        self.assertEqual(ordered[-1].engine, "kokoro")
        self.assertEqual(ordered[-2].engine, "kokoro")

    def test_one_failure_does_not_stop_later_files(self) -> None:
        phonon_a = _pin("phonon/a.bin", b"a", "phonon")
        phonon_c = _pin("phonon/c.bin", b"c", "phonon")
        kokoro_z = _pin("kokoro/z.bin", b"z", "kokoro")
        pins = (kokoro_z, phonon_a, phonon_c)
        seen: list[str] = []

        def fake_download(url, dest, expected, progress, cancel, retries=4):
            del expected, progress, cancel, retries
            seen.append(url)
            if url.endswith("phonon/c.bin"):
                raise DownloadError("boom")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"a" if url.endswith("phonon/a.bin") else b"z")

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("readout.models.FILES", pins):
                with mock.patch("readout.models.download_verified", fake_download):
                    with mock.patch("readout.models.refresh_english_voice_catalog", return_value=None):
                        with self.assertRaises(DownloadError) as caught:
                            ensure_models(Path(tmp), force=True)
        self.assertEqual(
            seen,
            [
                "https://example.invalid/phonon/a.bin",
                "https://example.invalid/phonon/c.bin",
                "https://example.invalid/kokoro/z.bin",
            ],
        )
        message = str(caught.exception)
        self.assertIn("phonon/c.bin", message)
        self.assertIn("boom", message)
        self.assertNotIn("phonon/a.bin", message)

    def test_repair_retries_only_missing_or_bad_files(self) -> None:
        good = _pin("phonon/good.bin", b"good", "phonon")
        bad = _pin("phonon/bad.bin", b"bad", "phonon")
        pins = (bad, good)
        seen: list[str] = []

        def fake_download(url, dest, expected, progress, cancel, retries=4):
            del expected, progress, cancel, retries
            seen.append(url)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"bad")

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            good_path = home / "models" / good.relpath
            good_path.parent.mkdir(parents=True)
            good_path.write_bytes(b"good")
            bad_path = home / "models" / bad.relpath
            bad_path.write_bytes(b"corrupt")
            with mock.patch("readout.models.FILES", pins):
                with mock.patch("readout.models.download_verified", fake_download):
                    with mock.patch("readout.models.refresh_english_voice_catalog", return_value=None):
                        with mock.patch("readout.models._write_kokoro_english_voices"):
                            changed = ensure_models(home, force=True)
            self.assertTrue(changed)
            self.assertEqual(seen, ["https://example.invalid/phonon/bad.bin"])
            self.assertEqual(good_path.read_bytes(), b"good")
            self.assertTrue(file_ok(home, good))
            self.assertTrue(file_ok(home, bad))


if __name__ == "__main__":
    unittest.main()
