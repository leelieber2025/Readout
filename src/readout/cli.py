"""Command line. The Windows tray starts when no synthesis flags are passed."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from readout import __version__
from readout.config import ENGINES, load_config
from readout.logutil import setup_logging
from readout.model_pins import OPTIONAL_ENGINES, format_engine_notice
from readout.paths import detect_home, enable_offline_runtime
from readout.player import make_player
from readout.runtime import open_engine
from readout.speaker import render_to_wav
import threading


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="readout",
        description="Read English clipboard text aloud. With no flags on Windows, start the tray app.",
    )
    parser.add_argument("--home", help="Portable folder (config and models). Defaults to the program folder.")
    parser.add_argument("--engine", choices=ENGINES)
    parser.add_argument("--voice")
    parser.add_argument("--speed", type=float)
    parser.add_argument("--provider", choices=("auto", "directml", "cpu"), help="Kokoro device preference")
    parser.add_argument("--text", help="Synthesize this text instead of starting the tray")
    parser.add_argument("--text-file", help="Read text from a UTF-8 file")
    parser.add_argument("--out", help="Write a WAV instead of playing")
    parser.add_argument("--raw", action="store_true", help="Disable PDF/citation text cleanup")
    parser.add_argument("--list-voices", action="store_true")
    parser.add_argument("--check", action="store_true", help="Load the engine and synthesize one short line")
    parser.add_argument("--version", action="store_true")
    return parser


def _text_from_args(args) -> str:
    if args.text_file:
        from readout.encoding import decode_text

        return decode_text(Path(args.text_file).read_bytes())
    return args.text or ""


def _start_drop_progress_icon():
    if sys.platform != "win32":
        return None
    try:
        import pystray
        from readout.app import _make_icons

        icons = _make_icons()
        icon = pystray.Icon("ReadOut", icons["speaking"], "ReadOut · Converting...")
        icon.run_detached()
        return icon
    except Exception:
        return None


def _show_drop_summary(written_count: int, parent: Path, errors: list[str]) -> None:
    if sys.platform != "win32":
        return
    from readout.app import _message_box

    if errors and written_count == 0:
        _message_box("Conversion failed:\n\n" + "\n".join(errors[:5]), "ReadOut")
    elif errors:
        _message_box(
            f"Converted {written_count} MP3 file(s) to:\n{parent}\n\n"
            f"Some files failed:\n" + "\n".join(errors[:5]),
            "ReadOut",
        )
    else:
        _message_box(f"Converted {written_count} MP3 file(s) to:\n{parent}", "ReadOut")


def _known_voice(home: Path, engine: str, wanted: str) -> str:
    """Match ``wanted`` to the engine's voices, ignoring case. ValueError when there is none."""
    from readout.engines.kitten import kitten_voice_catalog
    from readout.engines.kokoro_voices import kokoro_voice_catalog
    from readout.engines.phonon import phonon_voice_catalog
    from readout.paths import model_root

    if engine == "kokoro":
        voices = kokoro_voice_catalog()
    elif engine == "kitten":
        voices = kitten_voice_catalog()
    else:
        voices = phonon_voice_catalog(model_root(home) / "phonon" / "voices.en.jsonl")
    for info in voices:
        if info.id.casefold() == wanted.casefold():
            return info.id
    raise ValueError(f"unknown {engine} voice: {wanted} (see --list-voices --engine {engine})")


def _convert_cli(files: list[str], out: str | None, interactive: bool, options=None) -> int:
    from readout.config import save_config
    from readout.convert import (
        ConversionIncomplete,
        ConvertOptions,
        convert_document,
        default_output_parent,
        plan_output_dirs,
    )
    from readout.documents import NoExtractableText
    from readout.logutil import get_logger
    from readout.models import engine_ready, ensure_models

    home = detect_home(None)
    enable_offline_runtime(home)
    setup_logging(home)
    logger = get_logger()
    config = load_config(home / "config.json")
    options = options or ConvertOptions()
    # Flags apply to this run only. Nothing here is saved to config.json.
    engine_name = options.engine or config.engine
    speed = config.speed if options.speed is None else options.speed
    merge = config.convert_merge_mp3 if options.merge is None else options.merge
    sources = [Path(item) for item in files]
    if interactive:
        if sys.platform != "win32":
            print("Drop files on Windows, or pass: convert --out <folder> <files>", file=sys.stderr)
            return 2
        from readout.folderdialog import choose_output_folder

        initial = default_output_parent(config.convert_output_dir, sources)
        picked = choose_output_folder("Choose where to save the MP3 files", initial)
        if picked is None:
            logger.info("interactive conversion cancelled at folder picker")
            return 0
        parent = picked.resolve()
        config.convert_output_dir = str(parent)
        save_config(home / "config.json", config)
    elif out:
        parent = Path(out)
        parent.mkdir(parents=True, exist_ok=True)
    else:
        parent = default_output_parent(config.convert_output_dir, sources)
    progress_icon = _start_drop_progress_icon() if interactive else None
    total_written = 0
    errors: list[str] = []
    try:
        if engine_name in OPTIONAL_ENGINES and not engine_ready(home, engine_name):
            notice = format_engine_notice(engine_name)
            if notice:
                print(notice, file=sys.stderr)
        try:
            ensure_models(home, engines=(engine_name,))
        except Exception as exc:
            logger.warning("ensure_models during convert: %s", exc)
            print(exc, file=sys.stderr)
            if not engine_ready(home, engine_name):
                logger.error("engine %s is not ready for conversion", engine_name)
                errors.append(f"{engine_name} model is not ready: {exc}")
                return 0 if interactive else 1
        voice = config.voice_for(engine_name)
        if options.voice:
            try:
                voice = _known_voice(home, engine_name, options.voice)
            except ValueError as exc:
                print(exc, file=sys.stderr)
                return 2
        engine = open_engine(home, engine_name, config.kokoro_provider)
        output_dirs = plan_output_dirs(sources, parent)
        code = 0
        for path in sources:
            def _progress(filename: str, index: int, total: int, _title: str, icon=progress_icon) -> None:
                if icon is not None:
                    try:
                        icon.title = f"ReadOut · {filename} {index}/{total}"[:127]
                    except Exception:
                        pass

            try:
                written = convert_document(
                    path,
                    engine,
                    voice,
                    speed,
                    clean_pdf=config.clean_pdf_text,
                    progress=_progress if interactive else None,
                    output_parent=parent,
                    output_dir=output_dirs[path],
                    merge=merge,
                )
                total_written += len(written)
                for item in written:
                    print(item)
            except ConversionIncomplete as exc:
                total_written += len(exc.written)
                for item in exc.written:
                    print(item)
                logger.warning("%s: %s", path.name, exc)
                print(f"{path.name}: {exc}", file=sys.stderr)
                errors.append(f"{path.name}: {exc}")
                code = 1
            except NoExtractableText as exc:
                logger.warning("conversion skipped (%s): %s", path.name, exc)
                print(f"{path.name}: {exc}", file=sys.stderr)
                errors.append(f"{path.name}: {exc}")
                code = 1
            except Exception as exc:
                logger.exception("conversion failed for %s", path)
                print(f"{path.name}: {exc}", file=sys.stderr)
                errors.append(f"{path.name}: {exc}")
                code = 1
        # Interactive drag-and-drop already presents errors in _show_drop_summary;
        # return 0 so ReadOut.exe does not pop up a second failure dialog.
        return 0 if interactive else code
    finally:
        if progress_icon is not None:
            try:
                progress_icon.stop()
            except Exception:
                pass
        if interactive:
            _show_drop_summary(total_written, parent, errors)


def main(argv: list[str] | None = None) -> int:
    from readout.sslutil import configure_ssl

    configure_ssl()
    from readout.convert import parse_convert_invocation, split_convert_options

    incoming = list(sys.argv[1:] if argv is None else argv)
    try:
        incoming, options = split_convert_options(incoming)
        conversion = parse_convert_invocation(incoming)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    if conversion is not None:
        files, out, interactive = conversion
        if not files:
            print("No documents to convert.", file=sys.stderr)
            return 2
        return _convert_cli(files, out, interactive, options)
    args = _build_parser().parse_args(incoming)
    if args.version:
        print(__version__)
        return 0
    home = detect_home(args.home)
    enable_offline_runtime(home)
    setup_logging(home)
    synthesize = bool(args.text or args.text_file or args.out or args.list_voices or args.check)
    if not synthesize:
        if sys.platform != "win32":
            print(
                "The tray app runs on Windows. Synthesize here with "
                "--engine phonon --voice Easton --text \"Hello\" --out hello.wav",
                file=sys.stderr,
            )
            return 2
        from readout.app import run_gui

        return run_gui(home)

    config = load_config(home / "config.json")
    engine_name = args.engine or config.engine
    provider = args.provider or config.kokoro_provider
    voice = args.voice or config.voice_for(engine_name)
    speed = args.speed if args.speed is not None else config.speed
    engine = open_engine(home, engine_name, provider)
    if args.list_voices:
        print(engine.device_summary())
        for info in engine.voices():
            print(f"{info.group}\t{info.id}\t{info.label}")
        return 0
    text = _text_from_args(args)
    if args.check and not text:
        text = "Hello from ReadOut."
    if not text.strip():
        print("No text to read.", file=sys.stderr)
        return 1
    clean_pdf = False if args.raw else config.clean_pdf_text
    if args.out or args.check:
        destination = args.out
        if destination is None:
            destination = home / "cache" / "check.wav"
        seconds, level = render_to_wav(engine, text, voice, speed, destination, clean_pdf=clean_pdf)
        print(
            f"{engine.device_summary()}\n"
            f"voice={voice} {seconds:.2f}s rms={level:.4f} file={destination}"
        )
        if level < 0.005 or seconds < 0.2:
            print("audio looks empty", file=sys.stderr)
            return 1
        return 0
    if sys.platform != "win32":
        print("Pass --out to write a WAV on this platform.", file=sys.stderr)
        return 2
    from readout.speaker import Speaker

    done = threading.Event()

    class _Finish:
        def __init__(self) -> None:
            self._inner = make_player()

        @property
        def paused(self) -> bool:
            return self._inner.paused

        def write(self, samples, sample_rate: int) -> None:
            self._inner.write(samples, sample_rate)

        def pause(self) -> None:
            self._inner.pause()

        def resume(self) -> None:
            self._inner.resume()

        def stop(self) -> None:
            self._inner.stop()

        def close(self) -> None:
            try:
                self._inner.close()
            finally:
                done.set()

    def _on_state(state: str) -> None:
        if state == "idle":
            done.set()

    speaker = Speaker(player_factory=_Finish, on_state_change=_on_state)
    speaker.start(text, engine, voice, speed, clean_pdf=clean_pdf)
    done.wait()
    speaker.stop()
    if speaker.last_error:
        print(speaker.last_error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
