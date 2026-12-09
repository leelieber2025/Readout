"""Process entry. Crashes are appended to readout.log before we exit."""

from __future__ import annotations

import logging
import os
import sys
import traceback
from pathlib import Path


def _emergency_log(text: str) -> None:
    home = os.environ.get("READOUT_HOME") or os.environ.get("KOLOREAD_HOME")
    if not home:
        return
    path = Path(home) / "readout.log"
    try:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(text)
            if not text.endswith("\n"):
                handle.write("\n")
    except OSError:
        return


def _crash(text: str) -> None:
    wrote = False
    try:
        from readout.logutil import append_log_text

        env_home = os.environ.get("READOUT_HOME") or os.environ.get("KOLOREAD_HOME")
        wrote = bool(append_log_text(text, home=Path(env_home) if env_home else None))
    except Exception:
        wrote = False
    if not wrote:
        _emergency_log(text)
    logging.shutdown()


if __name__ == "__main__":
    try:
        from readout.sslutil import configure_ssl

        configure_ssl()
        from readout.logutil import enable_faulthandler

        home = os.environ.get("READOUT_HOME") or os.environ.get("KOLOREAD_HOME")
        if home:
            enable_faulthandler(Path(home))
        from readout.cli import main

        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        _crash(traceback.format_exc())
        raise SystemExit(1) from None
