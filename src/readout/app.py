"""Tray application. This module is the Windows entry point."""

from __future__ import annotations

import ctypes
import datetime
import gc
import os
import sys
import threading
import time
from pathlib import Path

from readout import __version__
from readout.config import SPEED_PRESETS, Config, load_config, save_config
from readout.engines.kitten import kitten_voice_catalog
from readout.engines.kokoro_voices import kokoro_voice_catalog
from readout.engines.phonon import effective_speed, phonon_voice_catalog
from readout.engines.providers import choose_providers, provider_label
from readout.logutil import get_logger, log_path, logged_thread
from readout.model_pins import OPTIONAL_ENGINES, format_engine_notice
from readout.paths import model_root
from readout.runtime import open_engine
from readout.speaker import Speaker, render_to_wav
from readout.winloop import (
    WinLoop,
    choose_folder,
    choose_open_documents,
    choose_save_wav_path,
    copy_selection_to_clipboard,
    read_clipboard,
)
from readout.folderdialog import choose_output_folder

_mutex_handle = None


def _message_box(text: str, title: str = "ReadOut") -> None:
    if sys.platform != "win32":
        return
    from readout.winapi import bind, user32

    bind()
    user32.MessageBoxW(None, text, title, 0x00000040)


def _confirm_box(text: str, title: str = "ReadOut") -> bool:
    """Return True if the user clicks OK (or when running headless off Windows)."""
    if sys.platform != "win32":
        return True
    from readout.winapi import bind, user32

    bind()
    # MB_OKCANCEL (0x1) | MB_ICONINFORMATION (0x40); IDOK == 1.
    return int(user32.MessageBoxW(None, text, title, 0x00000041)) == 1


def _already_running() -> bool:
    global _mutex_handle
    if sys.platform != "win32":
        return False
    from readout.winapi import bind, kernel32

    bind()
    ctypes.set_last_error(0)
    handle = kernel32.CreateMutexW(None, False, "Local\\ReadOut.SingleInstance")
    err = ctypes.get_last_error()
    if err == 183:
        if handle:
            kernel32.CloseHandle(handle)
        return True
    _mutex_handle = handle
    return False


def _release_mutex() -> None:
    global _mutex_handle
    if sys.platform != "win32" or not _mutex_handle:
        return
    from readout.winapi import bind, kernel32

    bind()
    kernel32.CloseHandle(_mutex_handle)
    _mutex_handle = None


def _make_icons() -> dict[str, object]:
    from PIL import Image, ImageDraw

    def _base(color: tuple[int, int, int, int]) -> Image.Image:
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((2, 2, 61, 61), radius=14, fill=color)
        return img

    idle = _base((28, 98, 214, 255))
    ImageDraw.Draw(idle).polygon([(24, 16), (24, 48), (50, 32)], fill=(255, 255, 255, 255))

    speaking = _base((22, 150, 74, 255))
    ImageDraw.Draw(speaking).polygon([(24, 16), (24, 48), (50, 32)], fill=(255, 255, 255, 255))

    paused = _base((214, 134, 18, 255))
    pdraw = ImageDraw.Draw(paused)
    pdraw.rounded_rectangle((19, 16, 28, 48), radius=3, fill=(255, 255, 255, 255))
    pdraw.rounded_rectangle((36, 16, 45, 48), radius=3, fill=(255, 255, 255, 255))

    return {"idle": idle, "speaking": speaking, "paused": paused}


class App:
    def __init__(self, home: Path) -> None:
        self.home = home
        self.config_path = home / "config.json"
        self.exports_dir = home / "exports"
        self.config = load_config(self.config_path)
        self.speaker = Speaker(
            on_state_change=self._on_speaker_state,
            on_error=self._on_speaker_error,
        )
        self.speaker.set_repeat(self.config.repeat)
        self._engines: dict = {}
        self._lock = threading.Lock()
        self._exporting = threading.Lock()
        self._models_lock = threading.Lock()
        self._pending_models_lock = threading.Lock()
        self._pending_download_engines: set[str] = set()
        self._convert_lock = threading.Lock()
        self._model_lines = [
            "Phonon 31M: not checked",
            "Kokoro 82M fp32: not checked",
            "Kitten TTS 2 Mini: not checked",
            "Phonon 13.3M (CC BY-NC): not checked",
            "Phonon 40M (CC BY-NC): not checked",
        ]
        self._model_cancel = threading.Event()
        self._convert_cancel = threading.Event()
        self._convert_thread: threading.Thread | None = None
        self._converting = False
        self._convert_status = ""
        self._quitting = False
        self.status = {
            "phonon": "Phonon 31M · loading on first use",
            "kokoro": "Kokoro 82M fp32 · not loaded",
            "kitten": "Kitten TTS 2 Mini int8 · not loaded",
            "phonon13": "Phonon 13.3M · optional (CC BY-NC)",
            "phonon40": "Phonon 40M · optional (CC BY-NC)",
        }
        self._last_clipboard = ""
        self._speed_notice: tuple[str, float] | None = None
        self._icon = None
        self._icons: dict[str, object] = {}
        self._win: WinLoop | None = None

    def engine(self, name: str | None = None):
        name = name or self.config.engine
        with self._lock:
            if name not in self._engines:
                self._engines[name] = open_engine(
                    self.home, name, self.config.kokoro_provider
                )
            return self._engines[name]

    def _voice_catalog(self, engine_name: str | None = None):
        name = engine_name or self.config.engine
        if name in {"phonon", "phonon13", "phonon40"}:
            return phonon_voice_catalog(model_root(self.home) / "phonon" / "voices.en.jsonl")
        if name == "kokoro":
            return kokoro_voice_catalog()
        if name == "kitten":
            return kitten_voice_catalog()
        return []

    def _confirm_optional_download(self, engine_name: str) -> bool:
        """Show the non-commercial / gated notice before downloading an optional engine."""
        notice = format_engine_notice(engine_name)
        if not notice:
            return True
        self._notify(notice)
        return _confirm_box(
            notice + "\n\nClick OK to attempt downloading now (requires HF_TOKEN), or Cancel to import files later.",
            "ReadOut · Optional Model License Notice",
        )

    def _update_menu(self) -> None:
        icon = self._icon
        if icon is None or self._quitting:
            return
        try:
            icon.update_menu()
        except Exception:
            get_logger().exception("tray menu refresh failed")

    def _speaker_state(self) -> str:
        if self.speaker.paused:
            return "paused"
        if self.speaker.active:
            return "speaking"
        return "idle"

    def _restore_tray(self) -> None:
        self._on_speaker_state(self._speaker_state())

    def _save(self) -> None:
        save_config(self.config_path, self.config)

    def _notify(self, message: str, *, always: bool = True) -> None:
        get_logger().info(message)
        if not always and not self.config.notify_on_read:
            return
        icon = self._icon
        if icon is None:
            return
        try:
            icon.notify(message, "ReadOut")
        except Exception:
            pass

    def _on_speaker_state(self, state: str) -> None:
        icon = self._icon
        if icon is None or self._quitting:
            return
        try:
            if state in self._icons:
                icon.icon = self._icons[state]
            titles = {
                "idle": "ReadOut",
                "speaking": "ReadOut · Speaking",
                "paused": "ReadOut · Paused",
            }
            icon.title = titles.get(state, "ReadOut")
        except Exception:
            pass
        try:
            icon.update_menu()
        except Exception:
            get_logger().exception("tray menu refresh failed")

    def read_clipboard_aloud(self) -> None:
        if self.speaker.active:
            self.speaker.stop()
            self._notify("Stopped", always=False)
            return
        text = read_clipboard().strip()
        if not text:
            self._notify("Clipboard has no text")
            return
        self._speak(text)

    def read_selection_aloud(self) -> None:
        if self.speaker.active:
            self.speaker.stop()
        if self._win is not None:
            self._win.suppress_clipboard(0.9)
        text = copy_selection_to_clipboard(hwnd=self._win.hwnd if self._win is not None else None).strip()
        if self._win is not None:
            # Putting the earlier clipboard content back also raises an update.
            self._win.suppress_clipboard(0.5)
        if not text:
            self._notify("No selected text found")
            return
        if self._win is not None:
            self._win.mark_clipboard_seen(text)
        self._speak(text)

    def toggle_pause(self) -> None:
        state = self.speaker.toggle_pause()
        if state == "paused":
            self._notify("Paused", always=False)
        elif state == "speaking":
            self._notify("Resumed", always=False)
        else:
            self._notify("Nothing is playing", always=False)

    def stop(self) -> None:
        self.speaker.stop()
        self._notify("Stopped", always=False)

    def prev_sentence(self) -> None:
        if not self.speaker.prev_sentence():
            self._notify("Nothing is playing", always=False)

    def next_sentence(self) -> None:
        if not self.speaker.skip_next():
            self._notify("Reached end of text", always=False)

    def _on_speaker_error(self, message: str) -> None:
        self._notify(f"Read failed: {message}", always=True)

    def _on_hotkey_failed(self, failed: list[str]) -> None:
        # Wait briefly for the tray icon to initialize so the notification is visible.
        for _ in range(40):
            if self._icon is not None or self._quitting:
                break
            time.sleep(0.1)
        if self._quitting:
            return
        keys = ", ".join(failed)
        self._notify(
            f"Hotkey conflict ({keys}). Another app may be using it; edit config.json and restart.",
            always=True,
        )

    def _speak(self, text: str) -> None:
        from readout.models import engine_ready, engine_weights_ready

        engine_name = self.config.engine
        voice = self.config.voice_for(engine_name)
        if not engine_ready(self.home, engine_name):
            if self._models_lock.locked():
                self._notify(f"Downloading {engine_name} model, please wait...")
            elif engine_name in OPTIONAL_ENGINES and not engine_weights_ready(self.home, engine_name):
                if self._confirm_optional_download(engine_name):
                    self._async("readout-models", lambda: self._download_models(engines=(engine_name,)))
            else:
                self._notify(f"{engine_name} model is not ready. Downloading now...")
                self._async("readout-models", lambda: self._download_models(engines=(engine_name,)))
            return
        try:
            engine = self.engine(engine_name)
        except Exception as exc:
            self._notify(f"Could not load {engine_name}: {exc}")
            return
        self._warn_if_speed_is_limited(engine_name)
        self.status[engine_name] = engine.device_summary()
        get_logger().info("device: %s", self.status[engine_name])
        self._last_clipboard = text.strip()
        self.speaker.start(
            text,
            engine,
            voice,
            self.config.speed,
            clean_pdf=self.config.clean_pdf_text,
            repeat=self.config.repeat,
        )
        self._notify(f"Reading with {engine.label} · {voice}", always=False)

    def _warn_if_speed_is_limited(self, engine_name: str) -> None:
        """Say once when config.json asks Phonon for a speed that it cannot reach."""
        speed = self.config.speed
        used = effective_speed(speed) if engine_name.startswith("phonon") else speed
        if used == speed or self._speed_notice == (engine_name, speed):
            return
        self._speed_notice = (engine_name, speed)
        self._notify(f"Phonon supports up to {used:g}×; {speed:g}× is read at {used:g}×")

    def export_clipboard_to_wav(self) -> None:
        if not self._exporting.acquire(blocking=False):
            self._notify("An audio export is already in progress")
            return
        try:
            text = read_clipboard().strip()
            if not text:
                self._notify("Clipboard has no text to export")
                return
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            default_name = f"readout_{stamp}.wav"
            destination = choose_save_wav_path(self.exports_dir, default_name)
            if destination is None:
                return
            engine_name = self.config.engine
            voice = self.config.voice_for(engine_name)
            self._notify(f"Exporting WAV ({engine_name} · {voice})...")
            engine = self.engine(engine_name)
            seconds, _rms = render_to_wav(
                engine,
                text,
                voice,
                self.config.speed,
                destination,
                clean_pdf=self.config.clean_pdf_text,
            )
            self._notify(f"Saved {seconds:.1f}s audio to {destination.name}")
        except Exception as exc:
            get_logger().exception("WAV export failed")
            self._notify(f"Export failed: {exc}")
        finally:
            self._exporting.release()

    def on_clipboard(self, text: str) -> None:
        if not self.config.auto_read_on_copy:
            return
        cleaned = text.strip()
        if not cleaned or cleaned == self._last_clipboard:
            return
        if self.speaker.active:
            self.speaker.stop()
        self._speak(cleaned)

    def set_engine(self, name: str) -> None:
        from readout.models import engine_ready, engine_weights_ready

        if name == self.config.engine:
            return
        if name in OPTIONAL_ENGINES and not engine_weights_ready(self.home, name):
            if not self._confirm_optional_download(name):
                self._notify(
                    f"Kept {self.config.engine} (import {name} files later via Models -> Import model files from folder...)"
                )
                return
        self.speaker.stop()
        self.config.engine = name
        self._save()
        # Evict previously loaded engines to free RAM/VRAM.
        with self._lock:
            for key in list(self._engines.keys()):
                if key != name:
                    self._engines.pop(key, None)
        gc.collect()
        self._update_menu()
        if not engine_ready(self.home, name):
            self._notify(f"Engine: {name} (downloading model...)")
            self._async(f"readout-models-{name}", lambda: self._download_models(engines=(name,)))
        else:
            self._notify(f"Engine: {name}")

    def set_voice(self, voice: str) -> None:
        self.config.voices[self.config.engine] = voice
        self._save()
        self._update_menu()

    def set_speed(self, speed: float) -> None:
        self.config.speed = speed
        self._save()
        self._update_menu()

    def toggle_repeat(self) -> None:
        self.config.repeat = not self.config.repeat
        self.speaker.set_repeat(self.config.repeat)
        self._save()
        self._update_menu()
        state = "on" if self.config.repeat else "off"
        self._notify(f"Repeat: {state}")

    def toggle_auto(self) -> None:
        self.config.auto_read_on_copy = not self.config.auto_read_on_copy
        self._save()
        self._update_menu()
        state = "on" if self.config.auto_read_on_copy else "off"
        self._notify(f"Auto-read on copy: {state}")

    def toggle_clean_pdf(self) -> None:
        self.config.clean_pdf_text = not self.config.clean_pdf_text
        self._save()
        self._update_menu()
        state = "on" if self.config.clean_pdf_text else "off"
        self._notify(f"PDF / text cleanup: {state}")

    def toggle_notify(self) -> None:
        self.config.notify_on_read = not self.config.notify_on_read
        self._save()
        self._update_menu()
        state = "on" if self.config.notify_on_read else "off"
        self._notify(f"Read notifications: {state}")

    def toggle_merge_mp3(self) -> None:
        self.config.convert_merge_mp3 = not self.config.convert_merge_mp3
        self._save()
        self._update_menu()
        state = "on" if self.config.convert_merge_mp3 else "off"
        self._notify(f"Merge chapters into one MP3: {state}")

    def _set_busy(self, title: str, *, update_menu: bool = True) -> None:
        icon = self._icon
        if icon is None or self._quitting:
            return
        try:
            icon.title = title[:127]
            if update_menu:
                icon.update_menu()
        except Exception:
            pass

    def _refresh_model_status(self) -> None:
        from readout.models import status_lines

        self._model_lines = status_lines(self.home)
        self._restore_tray()

    def _download_models(
        self,
        force: bool = False,
        *,
        engines: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        # Try the lock and join the queue as one step. _release_models does the reverse
        # as one step, so a request is either started here or seen there.
        with self._pending_models_lock:
            started = self._models_lock.acquire(blocking=False)
            if not started and engines is not None:
                self._pending_download_engines.update(engines)
        if not started:
            if engines is not None:
                self._notify("Queued model download after current download finishes")
            else:
                self._notify("A model download or import is already in progress")
            return
        from readout.models import ensure_models

        last_update = {"at": 0.0, "pct": -1, "name": ""}

        def progress(name: str, done: int, total: int) -> None:
            pct = int(done * 100 / total) if total else 0
            now = time.monotonic()
            if (
                name == last_update["name"]
                and pct == last_update["pct"]
                and (now - last_update["at"]) < 0.5
            ):
                return
            if pct < 100 and (now - last_update["at"]) < 0.5 and name == last_update["name"]:
                return
            last_update["at"] = now
            last_update["pct"] = pct
            last_update["name"] = name
            # Update tooltip only so an open tray menu is not closed mid-download.
            self._set_busy(f"ReadOut · {name} {pct}%", update_menu=False)

        next_engines: tuple[str, ...] = ()
        try:
            changed = ensure_models(
                self.home,
                progress,
                self._model_cancel,
                force=force,
                engines=engines,
            )
            if changed:
                self._notify("Models are ready")
        except Exception as exc:
            get_logger().exception("model download failed")
            self._notify(f"Model download failed: {exc}")
        finally:
            next_engines = self._release_models()
            self._refresh_model_status()
        if next_engines:
            self._download_models(force=False, engines=next_engines)

    def _release_models(self) -> tuple[str, ...]:
        """Release the models lock and return the engines that were queued meanwhile."""
        with self._pending_models_lock:
            queued: tuple[str, ...] = ()
            if not self._quitting and not self._model_cancel.is_set():
                queued = tuple(sorted(self._pending_download_engines))
                self._pending_download_engines.clear()
            self._models_lock.release()
        return queued

    def _import_models(self) -> None:
        if not self._models_lock.acquire(blocking=False):
            self._notify("A model download or import is already in progress")
            return
        from readout.models import engine_weights_ready, import_model_folder, phonon_voices_ready

        next_engines: tuple[str, ...] = ()
        need_voices_for: list[str] = []
        try:
            folder = choose_folder("Choose a folder that contains model files")
            # No early return: engines queued meanwhile are started below.
            if folder is not None:
                copied = import_model_folder(folder, self.home)
                self._notify("Imported " + ", ".join(copied))
                for opt in ("phonon13", "phonon40"):
                    if any(item.startswith(f"{opt}/") for item in copied):
                        if engine_weights_ready(self.home, opt) and not phonon_voices_ready(self.home):
                            need_voices_for.append(opt)
        except Exception as exc:
            get_logger().exception("model import failed")
            self._notify(f"Model import failed: {exc}")
        finally:
            next_engines = self._release_models()
            self._refresh_model_status()
        to_fetch = tuple(dict.fromkeys([*next_engines, *need_voices_for]))
        if to_fetch:
            self._download_models(force=False, engines=to_fetch)

    def _remember_output_dir(self, folder: Path) -> None:
        self.config.convert_output_dir = str(folder)
        save_config(self.config_path, self.config)

    def _start_conversion(self, paths: list[Path], output_parent: Path) -> None:
        with self._convert_lock:
            if self._converting:
                self._notify("A document conversion is already running")
                return
            self._converting = True
            self._convert_status = f"Converting {paths[0].name}..."
            self._convert_cancel = threading.Event()
        self._set_busy(f"ReadOut · Converting {paths[0].name}...")
        self._notify(f"Converting {len(paths)} document(s) to MP3...")
        thread = logged_thread(
            lambda: self._convert_worker(list(paths), output_parent),
            name="readout-convert",
        )
        with self._convert_lock:
            self._convert_thread = thread
        thread.start()

    def convert_documents(self) -> None:
        from readout.convert import default_output_parent

        logger = get_logger()
        try:
            chosen = choose_open_documents()
            if not chosen:
                logger.info("convert_documents: no files selected")
                return
            logger.info("convert_documents: selected %s file(s): %s", len(chosen), [p.name for p in chosen])
            initial = default_output_parent(self.config.convert_output_dir, chosen)
            folder = choose_output_folder("Choose where to save the MP3 files", initial)
            if folder is None:
                logger.info("convert_documents: folder picker cancelled")
                return
            logger.info("convert_documents: output folder=%s", folder)
            self._remember_output_dir(folder)
            self._start_conversion(chosen, folder)
        except Exception as exc:
            logger.exception("convert_documents failed")
            self._notify(f"Document conversion failed: {exc}")

    def _convert_worker(self, paths: list[Path], output_parent: Path) -> None:
        from readout.convert import ConversionIncomplete, convert_document, plan_output_dirs
        from readout.documents import NoExtractableText
        from readout.models import engine_ready

        logger = get_logger()
        try:
            name = self.config.engine
            if not engine_ready(self.home, name):
                self._notify(f"{name} is not downloaded yet")
                return
            try:
                engine = self.engine(name)
            except Exception as exc:
                logger.exception("could not load %s for conversion", name)
                self._notify(f"Could not load {name}: {exc}")
                return
            voice = self.config.voice_for(name)
            output_dirs = plan_output_dirs(paths, output_parent)
            for path in paths:
                if self._convert_cancel.is_set():
                    self._notify("Conversion cancelled")
                    break

                def progress(filename, index, total, title, path=path):
                    self._convert_status = f"Converting {path.name} ({index}/{total})"
                    self._set_busy(f"ReadOut · {path.name} {index}/{total}")

                try:
                    written = convert_document(
                        path,
                        engine,
                        voice,
                        self.config.speed,
                        clean_pdf=self.config.clean_pdf_text,
                        cancel=self._convert_cancel,
                        progress=progress,
                        output_parent=output_parent,
                        output_dir=output_dirs[path],
                        merge=self.config.convert_merge_mp3,
                    )
                    if self._convert_cancel.is_set():
                        self._notify(f"Conversion cancelled ({len(written)} MP3 file(s) written)")
                        break
                    self._notify(f"{path.name}: {len(written)} MP3 file(s)")
                except ConversionIncomplete as exc:
                    logger.warning("%s: %s", path.name, exc)
                    self._notify(f"{path.name}: {exc}")
                except NoExtractableText as exc:
                    self._notify(f"{path.name}: {exc}")
                except Exception as exc:
                    logger.exception("conversion failed for %s", path)
                    self._notify(f"{path.name}: {exc}")
        finally:
            with self._convert_lock:
                self._converting = False
                self._convert_status = ""
                self._convert_thread = None
            self._restore_tray()

    def cancel_conversion(self) -> None:
        self._convert_cancel.set()
        self._notify("Cancelling conversion")

    def _open_path(self, path: Path) -> None:
        if sys.platform != "win32":
            return
        try:
            if path.name in {"exports", "models"}:
                path.mkdir(parents=True, exist_ok=True)
            os.startfile(str(path))  # type: ignore[attr-defined]
        except Exception as exc:
            self._notify(f"Could not open {path.name}: {exc}")

    def startup_enabled(self) -> bool:
        from readout.startup import is_enabled

        return is_enabled(self.home)

    def toggle_startup(self) -> None:
        from readout.startup import set_enabled

        enabled = not self.startup_enabled()
        try:
            set_enabled(self.home, enabled)
        except OSError as exc:
            get_logger().exception("could not update the Windows Run key")
            self._notify(f"Start with Windows failed: {exc}")
            return
        self._notify("Start with Windows: " + ("on" if enabled else "off"))
        self._restore_tray()

    def _preload(self) -> None:
        logger = get_logger()
        try:
            from readout.startup import reconcile_moved_install

            reconcile_moved_install(self.home)
        except OSError:
            logger.exception("could not refresh the Windows Run key")
        try:
            from readout.models import engine_weights_ready

            if self.config.engine in OPTIONAL_ENGINES and not engine_weights_ready(self.home, self.config.engine):
                # Never auto-download non-commercial / gated weights silently on startup.
                self._refresh_model_status()
            else:
                self._download_models(force=False, engines=(self.config.engine,))
        except Exception:
            logger.exception("startup model download failed")
        try:
            import onnxruntime as ort

            available = list(ort.get_available_providers())
            chosen = choose_providers(available, self.config.kokoro_provider)
            label = provider_label(chosen)
            if label == "DirectML":
                label += " (used after a warm-up; CPU if that synthesis fails)"
            self.status["kokoro"] = (
                f"Kokoro 82M fp32 · {label} · providers {', '.join(available)}"
            )
            logger.info(self.status["kokoro"])
        except Exception as exc:
            self.status["kokoro"] = f"Kokoro 82M · ONNX Runtime not loaded ({exc})"
            logger.warning(self.status["kokoro"])
        try:
            engine = self.engine(self.config.engine)
            self.status[self.config.engine] = engine.device_summary()
            logger.info("startup device: %s", self.status[self.config.engine])
        except Exception as exc:
            self.status[self.config.engine] = f"{self.config.engine} failed to load: {exc}"
            logger.exception("engine preload failed")
        self._update_menu()

    def _async(self, name: str, fn) -> None:
        logged_thread(fn, name=name).start()

    def _menu_action(self, what: str, fn) -> None:
        get_logger().info("tray click: %s (active=%s paused=%s)", what, self.speaker.active, self.speaker.paused)
        # Clicking the icon or the default item while reading toggles pause
        # instead of stopping, so a paused read can always be resumed.
        if what == "read" and self.speaker.active:
            fn = self.toggle_pause
        self._async("readout-menu-" + what.replace("/", "-"), fn)

    def _menu(self):
        import pystray

        def item(text, callback, **kwargs):
            return pystray.MenuItem(text, callback, **kwargs)

        def choose(callback, value, *, async_name: str | None = None):
            def activate(icon, _item):
                if async_name:
                    self._async(async_name, lambda: callback(value))
                else:
                    callback(value)
            return activate

        def is_value(current, value):
            return lambda _item: current() == value

        def engine_menu():
            for name, label in (
                ("phonon", "Phonon 31M (default quality)"),
                ("kokoro", "Kokoro 82M fp32"),
                ("kitten", "Kitten TTS 2 Mini (int8)"),
                ("phonon13", "Phonon 13.3M (CC BY-NC · optional)"),
                ("phonon40", "Phonon 40M (CC BY-NC · optional)"),
            ):
                yield item(
                    label,
                    choose(self.set_engine, name, async_name=f"readout-engine-{name}"),
                    checked=is_value(lambda: self.config.engine, name),
                    radio=True,
                )

        def voice_menu():
            try:
                voices = self._voice_catalog()
            except Exception as exc:
                yield item(f"Voices unavailable: {exc}", None, enabled=False)
                return
            group = None
            for voice in voices:
                if voice.group != group:
                    if group is not None:
                        yield pystray.Menu.SEPARATOR
                    yield item(voice.group, None, enabled=False)
                    group = voice.group
                yield item(
                    voice.label,
                    choose(self.set_voice, voice.id),
                    checked=is_value(lambda: self.config.voice_for(self.config.engine), voice.id),
                    radio=True,
                )

        def speed_menu():
            for speed in SPEED_PRESETS:
                label = f"{speed:g}×" if speed != 1.0 else "1× (normal)"
                yield item(
                    label,
                    choose(self.set_speed, speed),
                    checked=is_value(lambda: self.config.speed, speed),
                    radio=True,
                )

        def device_menu():
            yield item(self.status.get("phonon", "Phonon"), None, enabled=False)
            yield item(self.status.get("kokoro", "Kokoro"), None, enabled=False)
            yield item(self.status.get("kitten", "Kitten TTS 2 Mini"), None, enabled=False)
            if self.config.engine in OPTIONAL_ENGINES:
                yield item(self.status.get(self.config.engine, self.config.engine), None, enabled=False)
            yield item(
                f"Kokoro preference: {self.config.kokoro_provider}",
                None,
                enabled=False,
            )
            for name, label in (
                ("auto", "Kokoro device: auto"),
                ("directml", "Kokoro device: DirectML"),
                ("cpu", "Kokoro device: CPU"),
            ):
                yield item(
                    label,
                    choose(self._set_provider, name, async_name=f"readout-provider-{name}"),
                    checked=is_value(lambda: self.config.kokoro_provider, name),
                    radio=True,
                )

        def tools_menu():
            yield item(
                "Open last MP3 folder",
                lambda icon, _item: self._open_path(Path(self.config.convert_output_dir)),
                enabled=lambda _item: bool(self.config.convert_output_dir) and Path(self.config.convert_output_dir).is_dir(),
            )
            yield item(
                "Open exports folder",
                lambda icon, _item: self._open_path(self.exports_dir),
            )
            yield item(
                "Open config.json",
                lambda icon, _item: self._open_path(self.config_path),
            )
            yield item(
                "Open log file",
                lambda icon, _item: self._open_path(log_path() or (self.home / "readout.log")),
            )

        yield item(
            "Read clipboard",
            lambda icon, _item: self._menu_action("read", self.read_clipboard_aloud),
            default=True,
        )
        yield item(
            lambda _item: "Resume" if self.speaker.paused else "Pause",
            lambda icon, _item: self._menu_action("pause/resume", self.toggle_pause),
        )
        yield item(
            "Previous sentence",
            lambda icon, _item: self._menu_action("prev", self.prev_sentence),
            visible=lambda _item: self.speaker.active,
        )
        yield item(
            "Next sentence",
            lambda icon, _item: self._menu_action("next", self.next_sentence),
            visible=lambda _item: self.speaker.active,
        )
        yield item(
            "Stop",
            lambda icon, _item: self._menu_action("stop", self.stop),
        )
        yield item(
            "Repeat",
            lambda icon, _item: self.toggle_repeat(),
            checked=lambda _item: self.config.repeat,
        )
        yield item(
            "Export clipboard to WAV...",
            lambda icon, _item: self._async("readout-menu-export", self.export_clipboard_to_wav),
        )
        yield item(
            "Convert document to MP3...",
            lambda icon, _item: self._menu_action("convert", self.convert_documents),
        )
        yield item(
            lambda _item: self._convert_status or "Converting...",
            None,
            enabled=False,
            visible=lambda _item: self._converting,
        )
        yield item(
            "Cancel conversion",
            lambda icon, _item: self.cancel_conversion(),
            visible=lambda _item: self._converting,
        )
        yield item(
            "Merge chapters into one MP3",
            lambda icon, _item: self.toggle_merge_mp3(),
            checked=lambda _item: self.config.convert_merge_mp3,
        )
        yield pystray.Menu.SEPARATOR
        yield item("Engine", pystray.Menu(engine_menu))
        yield item("Voice", pystray.Menu(voice_menu))
        yield item("Speed", pystray.Menu(speed_menu))
        yield item(
            "Auto-read on copy",
            lambda icon, _item: self.toggle_auto(),
            checked=lambda _item: self.config.auto_read_on_copy,
        )
        yield item(
            "PDF / text cleanup",
            lambda icon, _item: self.toggle_clean_pdf(),
            checked=lambda _item: self.config.clean_pdf_text,
        )
        yield item(
            "Notifications on read",
            lambda icon, _item: self.toggle_notify(),
            checked=lambda _item: self.config.notify_on_read,
        )
        yield item(
            "Start with Windows",
            lambda icon, _item: self._async("readout-startup", self.toggle_startup),
            checked=lambda _item: self.startup_enabled(),
        )
        def _repair_current() -> None:
            from readout.models import engine_weights_ready

            current = self.config.engine
            if (
                current in OPTIONAL_ENGINES
                and not engine_weights_ready(self.home, current)
                and not self._confirm_optional_download(current)
            ):
                return
            self._download_models(True, engines=(current,))

        def models_menu():
            for line in self._model_lines:
                yield item(line, None, enabled=False)
            yield item(
                "Re-download / repair",
                lambda icon, _item: self._async("readout-models", _repair_current),
            )
            yield item(
                "Import model files from folder...",
                lambda icon, _item: self._async("readout-import", self._import_models),
            )
            yield item(
                "Open models folder",
                lambda icon, _item: self._open_path(self.home / "models"),
            )

        yield item("Models", pystray.Menu(models_menu))
        yield item("Device", pystray.Menu(device_menu))
        yield item("Files & logs", pystray.Menu(tools_menu))
        yield item(
            "Hotkeys: "
            + " · ".join(
                f"{spec or 'off'} {what}"
                for spec, what in (
                    (self.config.hotkey_read, "read"),
                    (self.config.hotkey_selection, "select"),
                    (self.config.hotkey_pause, "pause"),
                    (self.config.hotkey_stop, "stop"),
                )
            ),
            None,
            enabled=False,
        )
        yield pystray.Menu.SEPARATOR
        yield item("Quit", lambda icon, _item: self._async("readout-quit", lambda: self.quit(icon)))

    def _set_provider(self, name: str) -> None:
        self.config.kokoro_provider = name
        self._save()
        with self._lock:
            self._engines.pop("kokoro", None)
        gc.collect()
        self._update_menu()
        self._notify(f"Kokoro device preference: {name}. Applies on the next Kokoro load.")

    def quit(self, icon) -> None:
        self._quitting = True
        self._convert_cancel.set()
        self._model_cancel.set()
        self.speaker.stop()
        with self._convert_lock:
            convert_thread = self._convert_thread
        if convert_thread is not None and convert_thread.is_alive():
            convert_thread.join(timeout=5.0)
        if self._win is not None:
            self._win.close()
        # Leaving while a thread is inside ONNX Runtime can crash on exit.
        self.speaker.wait_for_synthesis(timeout=8.0)
        icon.stop()
        _release_mutex()

    def run(self) -> int:
        import pystray

        logger = get_logger()
        logger.info("ReadOut %s home=%s", __version__, self.home)
        self._icons = _make_icons()
        self._win = WinLoop(
            self.config.hotkey_read,
            self.config.hotkey_stop,
            on_read=self.read_clipboard_aloud,
            on_stop=self.stop,
            on_clipboard=self.on_clipboard,
            selection_hotkey=self.config.hotkey_selection,
            pause_hotkey=self.config.hotkey_pause,
            prev_hotkey=self.config.hotkey_prev,
            next_hotkey=self.config.hotkey_next,
            on_selection=self.read_selection_aloud,
            on_pause=self.toggle_pause,
            on_prev=self.prev_sentence,
            on_next=self.next_sentence,
            on_hotkey_failed=self._on_hotkey_failed,
            clipboard_wanted=lambda: self.config.auto_read_on_copy,
        )
        self._win.start()
        logged_thread(self._preload, name="readout-preload").start()
        icon = pystray.Icon(
            "ReadOut",
            self._icons["idle"],
            "ReadOut",
            menu=pystray.Menu(self._menu),
        )
        self._icon = icon
        icon.run()
        return 0


def run_gui(home: Path) -> int:
    if _already_running():
        _message_box("ReadOut is already running. Look for the tray icon.")
        return 0
    return App(home).run()
