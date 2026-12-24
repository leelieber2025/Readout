"""Global hotkeys, selection capture, clipboard listener, and Save dialog (Windows)."""

from __future__ import annotations

import ctypes
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable

from readout.hotkeys import parse_hotkey
from readout.logutil import get_logger, logged_thread
from readout.winapi import (
    INPUT,
    INPUT_KEYBOARD,
    KEYEVENTF_KEYUP,
    OFN_NOCHANGEDIR,
    OFN_OVERWRITEPROMPT,
    OFN_PATHMUSTEXIST,
    OPENFILENAMEW,
    WNDCLASSW,
    WM_CLIPBOARDUPDATE,
    WM_HOTKEY,
    WM_QUIT,
    bind,
    comdlg32,
    kernel32,
    user32,
)

# Re-exported message ids live in winapi; imported above after they exist.
SW_HIDE = 0
CF_UNICODETEXT = 13
CLIPBOARD_DEBOUNCE_SECONDS = 1.0
GMEM_MOVEABLE = 0x0002
# Password managers put one of these beside a secret to keep clipboard monitors away.
PRIVATE_CLIPBOARD_FORMATS = ("ExcludeClipboardContentFromMonitorProcessing", "Clipboard Viewer Ignore")
# What is saved and put back around a selection read: text, DIB, files, DIBV5, and the
# named formats. These are plain memory blocks; GDI handles such as CF_BITMAP are not.
_SAVED_FORMATS = (CF_UNICODETEXT, 8, 15, 17)
_SAVED_FORMAT_NAMES = (
    "HTML Format",
    "Rich Text Format",
    "PNG",
    "CanIncludeInClipboardHistory",
    "CanUploadToCloudClipboard",
    *PRIVATE_CLIPBOARD_FORMATS,
)
_SAVED_BYTES_MAX = 32 * 1024 * 1024

_VK_CONTROL = 0x11
_VK_LCONTROL = 0xA2
_VK_RCONTROL = 0xA3
_VK_MENU = 0x12
_VK_LMENU = 0xA4
_VK_RMENU = 0xA5
_VK_SHIFT = 0x10
_VK_LSHIFT = 0xA0
_VK_RSHIFT = 0xA1
_VK_LWIN = 0x5B
_VK_RWIN = 0x5C
_VK_C = 0x43


class ClipboardDebounce:
    """Drop a second identical clipboard snapshot that arrives inside the window.

    PowerShell Set-Clipboard (and some apps) post two WM_CLIPBOARDUPDATE
    messages for one copy.
    """

    def __init__(self, window: float = CLIPBOARD_DEBOUNCE_SECONDS) -> None:
        self.window = window
        self._lock = threading.Lock()
        self._text: str | None = None
        self._at = 0.0

    def accept(self, text: str, now: float) -> bool:
        normalized = text.strip()
        with self._lock:
            if self._text == normalized and (now - self._at) < self.window:
                return False
            self._text = normalized
            self._at = now
            return True

    def mark_seen(self, text: str, now: float) -> None:
        normalized = text.strip()
        with self._lock:
            self._text = normalized
            self._at = now


def read_clipboard(retries: int = 6, delay: float = 0.02) -> str:
    if sys.platform != "win32":
        return ""
    bind()
    assert user32 is not None and kernel32 is not None
    opened = False
    for attempt in range(max(1, retries)):
        if user32.OpenClipboard(None):
            opened = True
            break
        if attempt + 1 < retries:
            time.sleep(delay)
    if not opened:
        return ""
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return ""
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            return ""
        try:
            return ctypes.wstring_at(pointer).replace("\x00", "")
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def clipboard_is_private() -> bool:
    """True when the program that filled the clipboard asked monitors not to read it."""
    if sys.platform != "win32":
        return False
    bind()
    assert user32 is not None
    return any(
        user32.IsClipboardFormatAvailable(user32.RegisterClipboardFormatW(name))
        for name in PRIVATE_CLIPBOARD_FORMATS
    )


def _open_clipboard(hwnd, retries: int = 6, delay: float = 0.02) -> bool:
    assert user32 is not None
    for attempt in range(retries):
        if user32.OpenClipboard(hwnd):
            return True
        if attempt + 1 < retries:
            time.sleep(delay)
    return False


def save_clipboard(hwnd) -> list[tuple[int, bytes]] | None:
    """Copy the clipboard's common formats. None when it cannot be put back later."""
    assert user32 is not None and kernel32 is not None
    if not _open_clipboard(hwnd):
        return None
    try:
        if user32.CountClipboardFormats() == 0:
            return []
        formats = [*_SAVED_FORMATS, *(user32.RegisterClipboardFormatW(name) for name in _SAVED_FORMAT_NAMES)]
        saved: list[tuple[int, bytes]] = []
        total = 0
        for kind in formats:
            if not kind or not user32.IsClipboardFormatAvailable(kind):
                continue
            handle = user32.GetClipboardData(kind)
            size = int(kernel32.GlobalSize(handle)) if handle else 0
            if not size:
                continue
            total += size
            if total > _SAVED_BYTES_MAX:
                return None
            pointer = kernel32.GlobalLock(handle)
            if not pointer:
                continue
            try:
                saved.append((kind, ctypes.string_at(pointer, size)))
            finally:
                kernel32.GlobalUnlock(handle)
        return saved or None
    finally:
        user32.CloseClipboard()


def restore_clipboard(hwnd, saved: list[tuple[int, bytes]], sequence: int) -> bool:
    """Put ``saved`` back unless something was copied after ``sequence``."""
    assert user32 is not None and kernel32 is not None
    if not _open_clipboard(hwnd):
        return False
    try:
        if int(user32.GetClipboardSequenceNumber()) != sequence:
            return False
        # Allocate everything before emptying, so a failure leaves the clipboard alone.
        blocks: list[tuple[int, int]] = []
        for kind, data in saved:
            handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
            pointer = kernel32.GlobalLock(handle) if handle else None
            if not pointer:
                for _kind, block in blocks:
                    kernel32.GlobalFree(block)
                if handle:
                    kernel32.GlobalFree(handle)
                return False
            ctypes.memmove(pointer, data, len(data))
            kernel32.GlobalUnlock(handle)
            blocks.append((kind, handle))
        if not user32.EmptyClipboard():
            for _kind, block in blocks:
                kernel32.GlobalFree(block)
            return False
        for kind, handle in blocks:
            # On success the system owns the block.
            if not user32.SetClipboardData(kind, handle):
                kernel32.GlobalFree(handle)
        return True
    finally:
        user32.CloseClipboard()


def _wait_for_steady_clipboard(quiet: float = 0.04, limit: float = 0.2) -> int:
    """Some programs fill the clipboard in several steps. Return the last sequence number."""
    assert user32 is not None
    deadline = time.monotonic() + limit
    sequence = int(user32.GetClipboardSequenceNumber())
    steady_since = time.monotonic()
    while time.monotonic() < deadline and time.monotonic() - steady_since < quiet:
        time.sleep(0.01)
        latest = int(user32.GetClipboardSequenceNumber())
        if latest != sequence:
            sequence, steady_since = latest, time.monotonic()
    return sequence


def _key_event(vk: int, *, up: bool = False) -> INPUT:
    event = INPUT()
    event.type = INPUT_KEYBOARD
    event.u.ki.wVk = vk
    event.u.ki.dwFlags = KEYEVENTF_KEYUP if up else 0
    return event


def _send_keys(events: list[INPUT]) -> None:
    assert user32 is not None
    arr = (INPUT * len(events))(*events)
    user32.SendInput(len(events), arr, ctypes.sizeof(INPUT))


def copy_selection_to_clipboard(timeout: float = 0.45, *, hwnd=None) -> str:
    """Release held hotkey modifiers, send Ctrl+C, and return the copied text.

    With ``hwnd``, a window of this process, the earlier clipboard content is put back.
    """
    if sys.platform != "win32":
        return ""
    bind()
    assert user32 is not None
    saved = save_clipboard(hwnd) if hwnd else None
    seq_before = int(user32.GetClipboardSequenceNumber())

    # Wait briefly for the user to lift hotkey modifiers, then force-release any
    # still-held Alt/Shift/Win/Ctrl so the target window receives a clean Ctrl+C.
    deadline_mod = time.monotonic() + 0.18
    held_mods = (_VK_MENU, _VK_SHIFT, _VK_LWIN, _VK_RWIN)
    while time.monotonic() < deadline_mod:
        if not any(user32.GetAsyncKeyState(vk) & 0x8000 for vk in held_mods):
            break
        time.sleep(0.015)

    release_events = [
        _key_event(vk, up=True)
        for vk in (
            _VK_LMENU,
            _VK_RMENU,
            _VK_MENU,
            _VK_LSHIFT,
            _VK_RSHIFT,
            _VK_SHIFT,
            _VK_LWIN,
            _VK_RWIN,
            _VK_LCONTROL,
            _VK_RCONTROL,
            _VK_CONTROL,
        )
        if user32.GetAsyncKeyState(vk) & 0x8000
    ]
    if release_events:
        _send_keys(release_events)
        time.sleep(0.02)
    _send_keys(
        [
            _key_event(_VK_CONTROL, up=False),
            _key_event(_VK_C, up=False),
            _key_event(_VK_C, up=True),
            _key_event(_VK_CONTROL, up=True),
        ]
    )

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if int(user32.GetClipboardSequenceNumber()) != seq_before:
            sequence = _wait_for_steady_clipboard()
            text = read_clipboard()
            if saved is not None and not restore_clipboard(hwnd, saved, sequence):
                get_logger().info("clipboard content was not restored")
            return text
        time.sleep(0.02)
    return ""


def choose_save_wav_path(initial_dir: Path, default_name: str) -> Path | None:
    """Open the native Windows Save File dialog for WAV export."""
    if sys.platform != "win32":
        return None
    bind()
    assert comdlg32 is not None
    initial_dir.mkdir(parents=True, exist_ok=True)
    buf = ctypes.create_unicode_buffer(default_name, 1024)
    ofn = OPENFILENAMEW()
    ofn.lStructSize = ctypes.sizeof(OPENFILENAMEW)
    ofn.hwndOwner = None
    ofn.lpstrFilter = "WAV audio (*.wav)\0*.wav\0All files (*.*)\0*.*\0\0"
    ofn.nFilterIndex = 1
    ofn.lpstrFile = ctypes.addressof(buf)
    ofn.nMaxFile = len(buf)
    ofn.lpstrInitialDir = str(initial_dir)
    ofn.lpstrTitle = "Export clipboard audio (WAV)"
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR
    ofn.lpstrDefExt = "wav"
    if not comdlg32.GetSaveFileNameW(ctypes.byref(ofn)):
        return None
    chosen = Path(buf.value)
    if chosen.suffix.lower() != ".wav":
        chosen = chosen.with_name(chosen.name + ".wav")
    return chosen


def _split_multisz(buf) -> list[str]:
    raw = buf[:]
    head = raw.split("\x00\x00", 1)[0]
    parts = [part for part in head.split("\x00") if part]
    if not parts:
        return []
    if len(parts) == 1:
        return parts
    folder = Path(parts[0])
    return [str(folder / name) for name in parts[1:]]


def choose_open_documents() -> list[Path]:
    """Multi-select PDF, DOCX, TXT, and Markdown files."""
    if sys.platform != "win32":
        return []
    bind()
    assert comdlg32 is not None
    from readout.winapi import (
        COINIT_APARTMENTTHREADED,
        OFN_ALLOWMULTISELECT,
        OFN_EXPLORER,
        OFN_FILEMUSTEXIST,
        OFN_NOCHANGEDIR,
        OFN_PATHMUSTEXIST,
        OPENFILENAMEW,
        ole32,
    )

    com_inited = False
    if ole32 is not None:
        com_inited = int(ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED)) >= 0
    try:
        buf = ctypes.create_unicode_buffer(32768)
        ofn = OPENFILENAMEW()
        ofn.lStructSize = ctypes.sizeof(OPENFILENAMEW)
        ofn.lpstrFilter = (
            "Documents (*.pdf;*.docx;*.epub;*.txt;*.md)\0*.pdf;*.docx;*.epub;*.txt;*.md;*.markdown\0"
            "All files (*.*)\0*.*\0\0"
        )
        ofn.nFilterIndex = 1
        ofn.lpstrFile = ctypes.addressof(buf)
        ofn.nMaxFile = len(buf)
        ofn.lpstrTitle = "Convert documents to MP3"
        ofn.Flags = (
            OFN_EXPLORER | OFN_ALLOWMULTISELECT | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR
        )
        if not comdlg32.GetOpenFileNameW(ctypes.byref(ofn)):
            err = int(comdlg32.CommDlgExtendedError())
            if err != 0:
                get_logger().error("GetOpenFileNameW failed (CommDlgExtendedError=0x%04X)", err)
            return []
        return [Path(item) for item in _split_multisz(buf)]
    finally:
        if com_inited and ole32 is not None:
            ole32.CoUninitialize()


def choose_folder(title: str) -> Path | None:
    """Pick a folder (used to import model files on an offline machine)."""
    if sys.platform != "win32":
        return None
    bind()
    from readout.winapi import (
        BIF_NEWDIALOGSTYLE,
        BIF_RETURNONLYFSDIRS,
        BROWSEINFOW,
        COINIT_APARTMENTTHREADED,
        ole32,
        shell32,
    )

    assert ole32 is not None and shell32 is not None
    com_inited = int(ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED)) >= 0
    try:
        display = ctypes.create_unicode_buffer(260)
        info = BROWSEINFOW()
        info.pszDisplayName = ctypes.cast(display, ctypes.c_wchar_p)
        info.lpszTitle = title
        info.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE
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
    finally:
        if com_inited:
            ole32.CoUninitialize()


class WinLoop:
    """Hidden window that receives hotkeys and clipboard changes."""

    def __init__(
        self,
        read_hotkey: str,
        stop_hotkey: str,
        on_read: Callable[[], None],
        on_stop: Callable[[], None],
        on_clipboard: Callable[[str], None],
        *,
        selection_hotkey: str = "",
        pause_hotkey: str = "",
        prev_hotkey: str = "",
        next_hotkey: str = "",
        on_selection: Callable[[], None] | None = None,
        on_pause: Callable[[], None] | None = None,
        on_prev: Callable[[], None] | None = None,
        on_next: Callable[[], None] | None = None,
        on_hotkey_failed: Callable[[list[str]], None] | None = None,
        clipboard_wanted: Callable[[], bool] | None = None,
    ) -> None:
        self.read_hotkey = read_hotkey
        self.stop_hotkey = stop_hotkey
        self.selection_hotkey = selection_hotkey
        self.pause_hotkey = pause_hotkey
        self.prev_hotkey = prev_hotkey
        self.next_hotkey = next_hotkey
        self.on_read = on_read
        self.on_stop = on_stop
        self.on_selection = on_selection
        self.on_pause = on_pause
        self.on_prev = on_prev
        self.on_next = on_next
        self.on_clipboard = on_clipboard
        self.on_hotkey_failed = on_hotkey_failed
        self.clipboard_wanted = clipboard_wanted
        self._thread = None
        self._thread_id = 0
        self._hwnd = None
        self._wndproc = None
        self._ready = threading.Event()
        self._suppress_clipboard_until = 0.0
        self._clipboard = ClipboardDebounce()

    @property
    def hwnd(self):
        """The hidden window, or None before it exists."""
        return self._hwnd

    def mark_clipboard_seen(self, text: str) -> None:
        self._clipboard.mark_seen(text, time.monotonic())

    def suppress_clipboard(self, seconds: float = 0.8) -> None:
        self._suppress_clipboard_until = max(self._suppress_clipboard_until, time.monotonic() + seconds)

    def start(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("the hotkey loop requires Windows")
        self._ready.clear()
        self._thread = logged_thread(self._run, name="readout-win")
        self._thread.start()

    def close(self) -> None:
        if sys.platform != "win32":
            return
        self._ready.wait(timeout=2.0)
        bind()
        assert user32 is not None
        if self._hwnd:
            user32.PostMessageW(self._hwnd, 0x0010, 0, 0)  # WM_CLOSE
        elif self._thread_id:
            user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
        if self._thread is not None:
            self._thread.join(timeout=3)

    def _spawn(self, name: str, fn: Callable, *args) -> None:
        logged_thread(fn, name=name, args=args).start()

    def _dispatch(self, hwnd, msg, wparam, lparam):
        assert user32 is not None
        if msg == WM_HOTKEY:
            ident = int(wparam)
            if ident == 1:
                self._spawn("readout-hotkey-read", self.on_read)
            elif ident == 2:
                self._spawn("readout-hotkey-stop", self.on_stop)
            elif ident == 3 and self.on_selection is not None:
                self._spawn("readout-hotkey-selection", self.on_selection)
            elif ident == 4 and self.on_pause is not None:
                self._spawn("readout-hotkey-pause", self.on_pause)
            elif ident == 5 and self.on_prev is not None:
                self._spawn("readout-hotkey-prev", self.on_prev)
            elif ident == 6 and self.on_next is not None:
                self._spawn("readout-hotkey-next", self.on_next)
            return 0
        if msg == WM_CLIPBOARDUPDATE:
            if self.clipboard_wanted is not None and not self.clipboard_wanted():
                return 0
            now = time.monotonic()
            if now < self._suppress_clipboard_until:
                return 0
            if clipboard_is_private():
                get_logger().info("skipped clipboard content marked as private")
                return 0
            text = read_clipboard()
            if text and self._clipboard.accept(text, now):
                self._spawn("readout-clipboard", self.on_clipboard, text)
            elif text:
                get_logger().info("ignored duplicate clipboard update")
            return 0
        if msg == 0x0010:  # WM_CLOSE
            user32.DestroyWindow(hwnd)
            return 0
        if msg == 0x0002:  # WM_DESTROY
            user32.PostQuitMessage(0)
            return 0
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _run(self) -> None:
        logger = get_logger()
        try:
            self._run_loop()
        except Exception:
            logger.exception("hotkey thread failed")
            from readout.logutil import append_log_text

            append_log_text(traceback.format_exc())

    def _run_loop(self) -> None:
        from ctypes import wintypes

        logger = get_logger()
        bind()
        assert user32 is not None and kernel32 is not None
        self._thread_id = int(kernel32.GetCurrentThreadId())

        from readout.winapi import WNDPROC

        @WNDPROC
        def wndproc(hwnd, msg, wparam, lparam):
            try:
                return self._dispatch(hwnd, msg, wparam, lparam)
            except Exception:
                get_logger().exception("window procedure failed")
                from readout.logutil import append_log_text

                append_log_text(traceback.format_exc())
                return 0

        # Keep the callback alive for the life of the window.
        self._wndproc = wndproc
        instance = kernel32.GetModuleHandleW(None)
        class_name = "ReadOutHidden"
        window_class = WNDCLASSW()
        window_class.lpfnWndProc = wndproc
        window_class.hInstance = instance
        window_class.lpszClassName = class_name

        if not user32.RegisterClassW(ctypes.byref(window_class)):
            error = ctypes.get_last_error()
            # 1410: class already registered in this process.
            if error not in (1410,):
                logger.error("RegisterClassW failed: %s", error)
                self._ready.set()
                return
        hwnd = user32.CreateWindowExW(
            0,
            class_name,
            "ReadOut",
            0,
            0,
            0,
            0,
            0,
            None,
            None,
            instance,
            None,
        )
        if not hwnd:
            logger.error("CreateWindowExW failed: %s", ctypes.get_last_error())
            self._ready.set()
            return
        self._hwnd = hwnd
        self._ready.set()
        user32.ShowWindow(hwnd, SW_HIDE)
        if not user32.AddClipboardFormatListener(hwnd):
            logger.error("clipboard listener failed: %s", ctypes.get_last_error())
        registered: list[int] = []
        failed: list[str] = []
        for ident, spec in (
            (1, self.read_hotkey),
            (2, self.stop_hotkey),
            (3, self.selection_hotkey),
            (4, self.pause_hotkey),
            (5, self.prev_hotkey),
            (6, self.next_hotkey),
        ):
            if not spec:
                continue
            if self._register(ident, spec):
                registered.append(ident)
            else:
                failed.append(spec)
        if failed and self.on_hotkey_failed is not None:
            self._spawn("readout-hotkey-failed", self.on_hotkey_failed, list(failed))
        logger.info(
            "hotkeys armed read=%s selection=%s pause=%s stop=%s prev=%s next=%s",
            self.read_hotkey,
            self.selection_hotkey,
            self.pause_hotkey,
            self.stop_hotkey,
            self.prev_hotkey,
            self.next_hotkey,
        )
        message = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(message))
            user32.DispatchMessageW(ctypes.byref(message))
        for ident in registered:
            user32.UnregisterHotKey(hwnd, ident)
        user32.RemoveClipboardFormatListener(hwnd)
        user32.DestroyWindow(hwnd)
        self._hwnd = None
        user32.UnregisterClassW(class_name, instance)

    def _register(self, ident: int, spec: str) -> bool:
        logger = get_logger()
        assert user32 is not None
        try:
            mods, vk = parse_hotkey(spec)
        except ValueError as exc:
            logger.error("ignoring hotkey %s: %s", spec, exc)
            return False
        if not user32.RegisterHotKey(self._hwnd, ident, mods, vk):
            logger.error(
                "RegisterHotKey failed for %s (error %s). Another app may be using it. "
                "Edit config.json and restart.",
                spec,
                ctypes.get_last_error(),
            )
            return False
        return True

