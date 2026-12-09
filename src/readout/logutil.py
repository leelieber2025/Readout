"""Log to stderr and, when a home directory is known, to readout.log."""

from __future__ import annotations

import logging
import sys
import threading
import traceback
from pathlib import Path

LOG_NAME = "readout"
MAX_LOG_BYTES = 5 * 1024 * 1024
_log_path: Path | None = None
_fault_file = None
_fault_path: Path | None = None


def log_path() -> Path | None:
    return _log_path


def append_log_text(text: str, home: Path | None = None) -> bool:
    """Write traceback text even if the logging handlers are not up yet."""
    path = _log_path
    if path is None and home is not None:
        path = home / "readout.log"
    if path is None:
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            if text and not text.endswith("\n"):
                text += "\n"
            handle.write(text)
        return True
    except OSError:
        return False


def _rotate_if_large(path: Path) -> None:
    try:
        if path.is_file() and path.stat().st_size > MAX_LOG_BYTES:
            backup = path.with_suffix(".log.1")
            path.replace(backup)
    except OSError:
        pass


def enable_faulthandler(home: Path | None = None) -> None:
    """Write hard crashes (access violations included) into readout.log."""
    import faulthandler

    global _fault_file, _fault_path
    path = (home / "readout.log") if home is not None else _log_path
    if path is None:
        return
    if _fault_file is not None and _fault_path == path:
        return
    if _fault_file is not None:
        try:
            faulthandler.disable()
        except Exception:
            pass
        try:
            _fault_file.close()
        except OSError:
            pass
        _fault_file = None
        _fault_path = None
    path.parent.mkdir(parents=True, exist_ok=True)
    _fault_file = path.open("a", encoding="utf-8", buffering=1)
    _fault_path = path
    faulthandler.enable(file=_fault_file, all_threads=True)


def _has_file_handler(logger: logging.Logger) -> bool:
    return any(isinstance(handler, logging.FileHandler) for handler in logger.handlers)


def logged_thread(target, *, name: str, args: tuple = ()) -> threading.Thread:
    """A daemon thread whose exceptions are written to readout.log."""

    def _run() -> None:
        try:
            target(*args)
        except Exception:
            text = traceback.format_exc()
            logger = logging.getLogger(LOG_NAME)
            logger.critical("thread %s failed\n%s", name, text)
            if not _has_file_handler(logger):
                append_log_text(text)
            for handler in logger.handlers:
                try:
                    handler.flush()
                except Exception:
                    pass

    return threading.Thread(target=_run, name=name, args=(), daemon=True)


def install_excepthook() -> None:
    """Send uncaught main-thread and worker exceptions to readout.log."""

    def _record(exc_type, exc, tb) -> None:
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        logger = logging.getLogger(LOG_NAME)
        logger.critical("unhandled exception\n%s", text)
        if not _has_file_handler(logger):
            append_log_text(text)
        for handler in logger.handlers:
            try:
                handler.flush()
            except Exception:
                pass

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
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    if sys.stderr is not None:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(formatter)
        logger.addHandler(stream)
    if home is not None:
        global _log_path
        home.mkdir(parents=True, exist_ok=True)
        path = home / "readout.log"
        _rotate_if_large(path)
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
