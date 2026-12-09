"""Folder picker for MP3 output. IFileDialog first, then the older browse dialog."""

from __future__ import annotations

import sys
from pathlib import Path

from readout.winapi import (
    BFFM_INITIALIZED,
    BFFM_SETSELECTIONW,
    BIF_NEWDIALOGSTYLE,
    BIF_RETURNONLYFSDIRS,
    CLSCTX_INPROC_SERVER,
    COINIT_APARTMENTTHREADED,
    FOS_FORCEFILESYSTEM,
    FOS_NOCHANGEDIR,
    FOS_PATHMUSTEXIST,
    FOS_PICKFOLDERS,
    HRESULT_CANCELLED,
)


def folder_dialog_options(existing: int) -> int:
    """Options passed to IFileDialog so it picks an existing filesystem folder."""
    return int(existing) | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST | FOS_NOCHANGEDIR


def is_cancel(hr: int) -> bool:
    return (int(hr) & 0xFFFFFFFF) == HRESULT_CANCELLED


def choose_output_folder(title: str, initial: Path | None = None) -> Path | None:
    """Ask where to save. None means the user cancelled or this is not Windows."""
    if sys.platform != "win32":
        return None
    from readout.logutil import get_logger
    from readout.winapi import bind, ole32

    bind()
    logger = get_logger()
    com_inited = _init_com()
    try:
        try:
            chosen = _file_dialog(title, initial)
        except Exception as exc:
            logger.warning("IFileDialog failed (%s); falling back to SHBrowseForFolderW", exc)
            chosen = None
            modern_failed = True
        else:
            modern_failed = False
        if chosen is not None or not modern_failed:
            return chosen
        return _browse_folder(title, initial)
    finally:
        if com_inited and ole32 is not None:
            ole32.CoUninitialize()


def _init_com() -> bool:
    from readout.winapi import ole32

    assert ole32 is not None
    # S_OK (0) and S_FALSE (1) both require a matching CoUninitialize().
    # RPC_E_CHANGED_MODE (< 0) means COM is already up in another apartment; do not uninitialize.
    hr = int(ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED))
    return hr >= 0


def _guid(text: str):
    import ctypes

    from readout.winapi import GUID

    parts = text.strip("{}").split("-")
    data4 = bytes.fromhex(parts[3] + parts[4])
    value = GUID()
    value.Data1 = int(parts[0], 16)
    value.Data2 = int(parts[1], 16)
    value.Data3 = int(parts[2], 16)
    value.Data4[:] = data4
    return value


def _call(iface, index: int, restype, argtypes: list, args: tuple):
    import ctypes

    pointer = iface if isinstance(iface, ctypes.c_void_p) else ctypes.c_void_p(iface)
    table = ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p))[0]
    slot = ctypes.cast(table, ctypes.POINTER(ctypes.c_void_p))[index]
    function_type = ctypes.WINFUNCTYPE if sys.platform == "win32" else ctypes.CFUNCTYPE
    function = function_type(restype, ctypes.c_void_p, *argtypes)(slot)
    return function(pointer, *args)


def _release(iface) -> None:
    import ctypes

    if not iface:
        return
    _call(iface, 2, ctypes.c_ulong, [], ())


def _file_dialog(title: str, initial: Path | None) -> Path | None:
    """Return the folder, None if the user cancelled, or raise OSError to fall back."""
    import ctypes

    from readout.winapi import ole32, shell32

    assert ole32 is not None and shell32 is not None
    clsid = _guid("DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7")
    iid_dialog = _guid("42f85136-db7e-439c-85f1-e4075d135fc8")
    iid_shell = _guid("43826d1e-e718-42ee-bc55-a1e261c37bfe")
    dialog = ctypes.c_void_p()
    hr = ole32.CoCreateInstance(
        ctypes.byref(clsid),
        None,
        CLSCTX_INPROC_SERVER,
        ctypes.byref(iid_dialog),
        ctypes.byref(dialog),
    )
    if hr < 0 or not dialog.value:
        raise OSError(f"IFileDialog unavailable ({hr & 0xFFFFFFFF:08X})")
    item = None
    try:
        options = ctypes.c_uint32()
        got = _call(dialog, 10, ctypes.c_long, [ctypes.POINTER(ctypes.c_uint32)], (ctypes.byref(options),))
        if got < 0:
            raise OSError(f"GetOptions failed ({got & 0xFFFFFFFF:08X})")
        merged = folder_dialog_options(options.value)
        set_hr = _call(dialog, 9, ctypes.c_long, [ctypes.c_uint32], (merged,))
        if set_hr < 0:
            raise OSError(f"SetOptions failed ({set_hr & 0xFFFFFFFF:08X})")
        _call(dialog, 17, ctypes.c_long, [ctypes.c_wchar_p], (title,))
        if initial is not None and Path(initial).is_dir():
            item = ctypes.c_void_p()
            made = shell32.SHCreateItemFromParsingName(
                str(initial), None, ctypes.byref(iid_shell), ctypes.byref(item)
            )
            if made >= 0 and item.value:
                _call(dialog, 12, ctypes.c_long, [ctypes.c_void_p], (item,))
        shown = _call(dialog, 3, ctypes.c_long, [ctypes.c_void_p], (None,))
        if is_cancel(shown):
            return None
        if shown < 0:
            raise OSError(f"IFileDialog failed ({shown & 0xFFFFFFFF:08X})")
        result = ctypes.c_void_p()
        got_result = _call(
            dialog, 20, ctypes.c_long, [ctypes.POINTER(ctypes.c_void_p)], (ctypes.byref(result),)
        )
        if got_result < 0 or not result.value:
            raise OSError(f"GetResult failed ({got_result & 0xFFFFFFFF:08X})")
        try:
            name = ctypes.c_wchar_p()
            named = _call(
                result,
                5,
                ctypes.c_long,
                [ctypes.c_uint32, ctypes.POINTER(ctypes.c_wchar_p)],
                (0x80058000, ctypes.byref(name)),
            )
            try:
                if named < 0 or not name.value:
                    raise OSError(f"GetDisplayName failed ({named & 0xFFFFFFFF:08X})")
                return Path(name.value)
            finally:
                if name.value is not None:
                    ole32.CoTaskMemFree(name)
        finally:
            _release(result)
    finally:
        _release(item)
        _release(dialog)


def _browse_folder(title: str, initial: Path | None) -> Path | None:
    import ctypes

    from readout.winapi import BROWSEINFOW, HWND, LPARAM, UINT, ole32, shell32, user32

    assert ole32 is not None and shell32 is not None and user32 is not None
    callback_type = ctypes.WINFUNCTYPE(ctypes.c_int, HWND, UINT, LPARAM, LPARAM)
    seed = str(initial) if initial is not None and Path(initial).is_dir() else ""
    held = ctypes.create_unicode_buffer(seed)

    @callback_type
    def callback(hwnd, msg, _lparam, data):
        if msg == BFFM_INITIALIZED and data:
            user32.SendMessageW(hwnd, BFFM_SETSELECTIONW, 1, data)
        return 0

    display = ctypes.create_unicode_buffer(260)
    info = BROWSEINFOW()
    info.pszDisplayName = ctypes.cast(display, ctypes.c_wchar_p)
    info.lpszTitle = title
    info.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE
    info.lpfn = ctypes.cast(callback, ctypes.c_void_p)
    info.lParam = ctypes.addressof(held) if seed else 0
    # The callback must stay alive until the dialog returns.
    info._callback = callback  # type: ignore[attr-defined]
    pidl = shell32.SHBrowseForFolderW(ctypes.byref(info))
    if not pidl:
        return None
    try:
        path_buf = ctypes.create_unicode_buffer(32768)
        if not shell32.SHGetPathFromIDListW(pidl, path_buf):
            return None
        return Path(path_buf.value)
    finally:
        ole32.CoTaskMemFree(pidl)
