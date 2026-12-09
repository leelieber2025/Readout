"""Log to stderr and, when a home directory is known, to readout.log."""

from __future__ import annotations

import logging
import sys
import threading
import traceback
from pathlib import Path

LOG_NAME = "readout"
_log_path: Path | None = None
_fault_file = None


def log_path() -> Path | None:
    return _log_path


def append_log_text(text: str, home: Path | None = None) -> None:
    """Write traceback text even if the logging handlers are not up yet."""
    path = _log_path
    if path is None and home is not None:
        path = home / "readout.log"
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            if text and not text.endswith("\n"):
                text += "\n"
            handle.write(text)
    except OSError:
        return


def enable_faulthandler(home: Path | None = None) -> None:
    """Write hard crashes (access violations included) into readout.log."""
    import faulthandler

    global _fault_file
    path = _log_path
    if path is None and home is not None:
        path = home / "readout.log"
    if path is None or _fault_file is not None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    _fault_file = path.open("a", encoding="utf-8", buffering=1)
    faulthandler.enable(file=_fault_file, all_threads=True)


def logged_thread(target, *, name: str, args: tuple = ()) -> threading.Thread:
    """A daemon thread whose exceptions are written to readout.log."""

    def _run() -> None:
        try:
            target(*args)
        except Exception:
            text = traceback.format_exc()
            logging.getLogger(LOG_NAME).critical("thread %s failed\n%s", name, text)
            append_log_text(text)
            for handler in logging.getLogger(LOG_NAME).handlers:
                handler.flush()

    return threading.Thread(target=_run, name=name, args=(), daemon=True)


def install_excepthook() -> None:
    """Send uncaught main-thread and worker exceptions to readout.log."""

    def _record(exc_type, exc, tb) -> None:
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        logging.getLogger(LOG_NAME).critical("unhandled exception\n%s", text)
        append_log_text(text)
        for handler in logging.getLogger(LOG_NAME).handlers:
            handler.flush()

    def _hook(exc_type, exc, tb) -> None:
        _record(exc_type, exc, tb)
        sys.__excepthook__(exc_type, exc, tb)

    def _thread_hook(args) -> None:
        _record(args.exc_type, args.exc_value, args.exc_traceback)

    sys.excepthook = _hook
    threading.excepthook = _thread_hook


def setup_logging(home: Path | None = None, verbose: bool = False) -> logging.Logger:
    logger = logging.getLogger(LOG_NAME)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    if home is not None:
        global _log_path
        home.mkdir(parents=True, exist_ok=True)
        path = home / "readout.log"
        _log_path = path
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        install_excepthook()
        enable_faulthandler(home)
        logger.info("log file: %s", path)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(LOG_NAME)
