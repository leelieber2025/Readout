"""Start with Windows via the current user's Run key. No admin, nothing in config.json."""

from __future__ import annotations

import os
import sys
from pathlib import Path

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE = "ReadOut"


def exe_path(home: Path) -> Path:
    return Path(home) / "ReadOut.exe"


def quote_exe(path: Path) -> str:
    return f'"{Path(path)}"'


def registered_path(value: str | None) -> str:
    """Path stored in the Run value, without quotes or trailing arguments."""
    if not value:
        return ""
    text = value.strip()
    if text.startswith('"'):
        end = text.find('"', 1)
        if end == 1:
            return ""
        if end > 1:
            return text[1:end]
        return text[1:].strip()
    return text.split()[0] if text else ""


def _norm_exe(path_text: str) -> str:
    normalized = path_text.replace("\\", "/")
    normalized = os.path.normpath(normalized).replace("\\", "/")
    return normalized.casefold()


def same_exe(registered: str | None, exe: Path) -> bool:
    current = registered_path(registered)
    if not current:
        return False
    return _norm_exe(current) == _norm_exe(str(exe))


def startup_state(registered: str | None, exe: Path) -> str:
    """``absent``, ``current``, or ``moved`` (value exists but points somewhere else)."""
    if not registered_path(registered):
        return "absent"
    if same_exe(registered, exe):
        return "current"
    return "moved"


def _read_value() -> str | None:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_QUERY_VALUE) as key:
            value, _kind = winreg.QueryValueEx(key, RUN_VALUE)
    except FileNotFoundError:
        return None
    except OSError:
        return None
    return str(value) if value else None


def _write_value(quoted: str) -> None:
    import winreg

    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, RUN_VALUE, 0, winreg.REG_SZ, quoted)


def _delete_value() -> None:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, RUN_VALUE)
    except FileNotFoundError:
        return


def is_enabled(home: Path) -> bool:
    if sys.platform != "win32":
        return False
    return startup_state(_read_value(), exe_path(home)) == "current"


def set_enabled(home: Path, enabled: bool) -> None:
    if sys.platform != "win32":
        return
    if enabled:
        exe = exe_path(home)
        if not exe.is_file():
            raise FileNotFoundError(f"ReadOut.exe not found in {home}")
        _write_value(quote_exe(exe))
    else:
        _delete_value()


def reconcile_moved_install(home: Path) -> str:
    """If ReadOut is set to start, point the Run value at this folder's exe.

    A missing value stays missing. Returns the state after the check.
    """
    if sys.platform != "win32":
        return "absent"
    exe = exe_path(home)
    state = startup_state(_read_value(), exe)
    if state == "moved" and exe.is_file():
        _write_value(quote_exe(exe))
        return "current"
    return state
