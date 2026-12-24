"""64-bit Win32 prototypes.

ctypes defaults a missing restype to c_int. On x64 that truncates handles and
pointers to 32 bits, and the next call reads the truncated address. Every
function used by ReadOut is listed here and bound with explicit argtypes
and restype before it is called.
"""

from __future__ import annotations

import sys
from ctypes import wintypes

import ctypes

BOOL = wintypes.BOOL
INT = ctypes.c_int
UINT = wintypes.UINT
DWORD = wintypes.DWORD
WORD = wintypes.WORD
ATOM = wintypes.ATOM
LPCWSTR = wintypes.LPCWSTR
# Pointer-sized on purpose. Do not use c_int / c_long for these.
HANDLE = ctypes.c_void_p
HWND = ctypes.c_void_p
HGLOBAL = ctypes.c_void_p
HMODULE = ctypes.c_void_p
HINSTANCE = ctypes.c_void_p
HMENU = ctypes.c_void_p
HICON = ctypes.c_void_p
HCURSOR = ctypes.c_void_p
HBRUSH = ctypes.c_void_p
HWAVEOUT = ctypes.c_void_p
LRESULT = ctypes.c_ssize_t
WPARAM = ctypes.c_size_t
LPARAM = ctypes.c_ssize_t
LPVOID = ctypes.c_void_p

POINTER_SIZED = (ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_size_t)


class WAVEFORMATEX(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("wFormatTag", WORD),
        ("nChannels", WORD),
        ("nSamplesPerSec", DWORD),
        ("nAvgBytesPerSec", DWORD),
        ("nBlockAlign", WORD),
        ("wBitsPerSample", WORD),
        ("cbSize", WORD),
    ]


class WAVEHDR(ctypes.Structure):
    pass


WAVEHDR._fields_ = [
    ("lpData", ctypes.c_void_p),
    ("dwBufferLength", DWORD),
    ("dwBytesRecorded", DWORD),
    ("dwUser", ctypes.c_void_p),
    ("dwFlags", DWORD),
    ("dwLoops", DWORD),
    ("lpNext", ctypes.c_void_p),
    ("reserved", ctypes.c_void_p),
]

# WINFUNCTYPE exists only on Windows. Win64 uses the same calling convention
# as the C ABI; the Windows build still asks ctypes for the Win32 callback.
if sys.platform == "win32":
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, HWND, UINT, WPARAM, LPARAM)
else:
    WNDPROC = ctypes.CFUNCTYPE(LRESULT, HWND, UINT, WPARAM, LPARAM)


class WNDCLASSW(ctypes.Structure):
    _fields_ = [
        ("style", UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", HINSTANCE),
        ("hIcon", HICON),
        ("hCursor", HCURSOR),
        ("hbrBackground", HBRUSH),
        ("lpszMenuName", LPCWSTR),
        ("lpszClassName", LPCWSTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", WORD),
        ("wScan", WORD),
        ("dwFlags", DWORD),
        ("time", DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", DWORD),
        ("dwFlags", DWORD),
        ("time", DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", DWORD),
        ("wParamL", WORD),
        ("wParamH", WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("ki", KEYBDINPUT),
        ("mi", MOUSEINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", DWORD),
        ("u", _INPUT_UNION),
    ]


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class OPENFILENAMEW(ctypes.Structure):
    _fields_ = [
        ("lStructSize", DWORD),
        ("hwndOwner", HWND),
        ("hInstance", HINSTANCE),
        ("lpstrFilter", LPCWSTR),
        ("lpstrCustomFilter", ctypes.c_wchar_p),
        ("nMaxCustFilter", DWORD),
        ("nFilterIndex", DWORD),
        ("lpstrFile", ctypes.c_void_p),
        ("nMaxFile", DWORD),
        ("lpstrFileTitle", ctypes.c_void_p),
        ("nMaxFileTitle", DWORD),
        ("lpstrInitialDir", LPCWSTR),
        ("lpstrTitle", LPCWSTR),
        ("Flags", DWORD),
        ("nFileOffset", WORD),
        ("nFileExtension", WORD),
        ("lpstrDefExt", LPCWSTR),
        ("lCustData", LPARAM),
        ("lpfnHook", LPVOID),
        ("lpTemplateName", LPCWSTR),
        ("pvReserved", LPVOID),
        ("dwReserved", DWORD),
        ("FlagsEx", DWORD),
    ]


# (name, argtypes, restype). restype None means void; every pointer return
# uses c_void_p, never the default c_int.
USER32_PROTOTYPES: list[tuple[str, list, object]] = [
    ("OpenClipboard", [HWND], BOOL),
    ("CloseClipboard", [], BOOL),
    ("GetClipboardData", [UINT], HANDLE),
    ("SetClipboardData", [UINT, HANDLE], HANDLE),
    ("EmptyClipboard", [], BOOL),
    ("CountClipboardFormats", [], INT),
    ("IsClipboardFormatAvailable", [UINT], BOOL),
    ("RegisterClipboardFormatW", [LPCWSTR], UINT),
    ("GetClipboardSequenceNumber", [], DWORD),
    ("AddClipboardFormatListener", [HWND], BOOL),
    ("RemoveClipboardFormatListener", [HWND], BOOL),
    ("RegisterHotKey", [HWND, INT, UINT, UINT], BOOL),
    ("UnregisterHotKey", [HWND, INT], BOOL),
    ("RegisterClassW", [ctypes.POINTER(WNDCLASSW)], ATOM),
    ("UnregisterClassW", [LPCWSTR, HINSTANCE], BOOL),
    (
        "CreateWindowExW",
        [DWORD, LPCWSTR, LPCWSTR, DWORD, INT, INT, INT, INT, HWND, HMENU, HINSTANCE, LPVOID],
        HWND,
    ),
    ("DefWindowProcW", [HWND, UINT, WPARAM, LPARAM], LRESULT),
    ("ShowWindow", [HWND, INT], BOOL),
    ("GetMessageW", [ctypes.POINTER(wintypes.MSG), HWND, UINT, UINT], INT),
    ("TranslateMessage", [ctypes.POINTER(wintypes.MSG)], BOOL),
    ("DispatchMessageW", [ctypes.POINTER(wintypes.MSG)], LRESULT),
    ("SendMessageW", [HWND, UINT, WPARAM, LPARAM], LRESULT),
    ("PostMessageW", [HWND, UINT, WPARAM, LPARAM], BOOL),
    ("PostThreadMessageW", [DWORD, UINT, WPARAM, LPARAM], BOOL),
    ("PostQuitMessage", [INT], None),
    ("DestroyWindow", [HWND], BOOL),
    ("MessageBoxW", [HWND, LPCWSTR, LPCWSTR, UINT], INT),
    ("SendInput", [UINT, ctypes.POINTER(INPUT), INT], UINT),
    ("GetAsyncKeyState", [INT], ctypes.c_short),
]

KERNEL32_PROTOTYPES: list[tuple[str, list, object]] = [
    ("GlobalAlloc", [UINT, ctypes.c_size_t], HGLOBAL),
    ("GlobalFree", [HGLOBAL], HGLOBAL),
    ("GlobalSize", [HGLOBAL], ctypes.c_size_t),
    ("GlobalLock", [HGLOBAL], ctypes.c_void_p),
    ("GlobalUnlock", [HGLOBAL], BOOL),
    ("GetModuleHandleW", [LPCWSTR], HMODULE),
    ("GetCurrentThreadId", [], DWORD),
    ("GetLastError", [], DWORD),
    ("CreateMutexW", [LPVOID, BOOL, LPCWSTR], HANDLE),
    ("CloseHandle", [HANDLE], BOOL),
]

WINMM_PROTOTYPES: list[tuple[str, list, object]] = [
    (
        "waveOutOpen",
        [ctypes.POINTER(HWAVEOUT), UINT, ctypes.POINTER(WAVEFORMATEX), LPVOID, LPVOID, DWORD],
        UINT,
    ),
    ("waveOutPrepareHeader", [HWAVEOUT, ctypes.POINTER(WAVEHDR), UINT], UINT),
    ("waveOutUnprepareHeader", [HWAVEOUT, ctypes.POINTER(WAVEHDR), UINT], UINT),
    ("waveOutWrite", [HWAVEOUT, ctypes.POINTER(WAVEHDR), UINT], UINT),
    ("waveOutPause", [HWAVEOUT], UINT),
    ("waveOutRestart", [HWAVEOUT], UINT),
    ("waveOutReset", [HWAVEOUT], UINT),
    ("waveOutClose", [HWAVEOUT], UINT),
]

COMDLG32_PROTOTYPES: list[tuple[str, list, object]] = [
    ("GetSaveFileNameW", [ctypes.POINTER(OPENFILENAMEW)], BOOL),
    ("GetOpenFileNameW", [ctypes.POINTER(OPENFILENAMEW)], BOOL),
    ("CommDlgExtendedError", [], DWORD),
]

class BROWSEINFOW(ctypes.Structure):
    _fields_ = [
        ("hwndOwner", HWND),
        ("pidlRoot", ctypes.c_void_p),
        ("pszDisplayName", ctypes.c_wchar_p),
        ("lpszTitle", LPCWSTR),
        ("ulFlags", UINT),
        ("lpfn", ctypes.c_void_p),
        ("lParam", LPARAM),
        ("iImage", INT),
    ]

SHELL32_PROTOTYPES: list[tuple[str, list, object]] = [
    ("SHBrowseForFolderW", [ctypes.POINTER(BROWSEINFOW)], ctypes.c_void_p),
    ("SHGetPathFromIDListW", [ctypes.c_void_p, ctypes.c_wchar_p], BOOL),
    (
        "SHCreateItemFromParsingName",
        [LPCWSTR, LPVOID, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)],
        ctypes.c_long,
    ),
]

OLE32_PROTOTYPES: list[tuple[str, list, object]] = [
    ("CoInitializeEx", [LPVOID, DWORD], ctypes.c_long),
    ("CoUninitialize", [], None),
    (
        "CoCreateInstance",
        [ctypes.POINTER(GUID), LPVOID, DWORD, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)],
        ctypes.c_long,
    ),
    ("CoTaskMemFree", [LPVOID], None),
]

WM_HOTKEY = 0x0312
WM_CLIPBOARDUPDATE = 0x031D
WM_QUIT = 0x0012

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002

OFN_OVERWRITEPROMPT = 0x00000002
OFN_PATHMUSTEXIST = 0x00000800
OFN_FILEMUSTEXIST = 0x00001000
OFN_NOCHANGEDIR = 0x00000008
OFN_ALLOWMULTISELECT = 0x00000200
OFN_EXPLORER = 0x00080000
BIF_RETURNONLYFSDIRS = 0x00000001
BIF_NEWDIALOGSTYLE = 0x00000040
BFFM_INITIALIZED = 1
BFFM_SETSELECTIONW = 0x0467
FOS_PICKFOLDERS = 0x00000020
FOS_FORCEFILESYSTEM = 0x00000040
FOS_PATHMUSTEXIST = 0x00000800
FOS_NOCHANGEDIR = 0x00000008
CLSCTX_INPROC_SERVER = 1
COINIT_APARTMENTTHREADED = 2
HRESULT_CANCELLED = 0x800704C7

user32 = None
kernel32 = None
winmm = None
comdlg32 = None
shell32 = None
ole32 = None
_bound = False


def pointer_return(restype: object) -> bool:
    """True when a declared return is pointer-sized, not the ctypes c_int default."""
    return restype in POINTER_SIZED or restype is ctypes.c_void_p


def bind() -> None:
    """Apply prototypes. No-op off Windows and on later calls."""
    global user32, kernel32, winmm, comdlg32, shell32, ole32, _bound
    if _bound or sys.platform != "win32":
        return
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    winmm = ctypes.WinDLL("winmm", use_last_error=True)
    comdlg32 = ctypes.WinDLL("comdlg32", use_last_error=True)
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    ole32 = ctypes.WinDLL("ole32", use_last_error=True)
    ole32.CoInitialize.argtypes = [ctypes.c_void_p]
    ole32.CoInitialize.restype = ctypes.c_long
    for dll, prototypes in (
        (user32, USER32_PROTOTYPES),
        (kernel32, KERNEL32_PROTOTYPES),
        (winmm, WINMM_PROTOTYPES),
        (comdlg32, COMDLG32_PROTOTYPES),
        (shell32, SHELL32_PROTOTYPES),
        (ole32, OLE32_PROTOTYPES),
    ):
        for name, argtypes, restype in prototypes:
            function = getattr(dll, name)
            function.argtypes = list(argtypes)
            function.restype = restype
    _bound = True


# Bind at import so 'from readout.winapi import user32' never gets None.
bind()

