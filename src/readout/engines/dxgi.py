"""DirectML adapter index. The discrete GPU is the one with the most dedicated VRAM."""

from __future__ import annotations

import ctypes
import sys


def pick_device_id(adapters: list[dict]) -> int:
    """Choose a DXGI adapter index.

    ``adapters`` entries have ``index``, ``name``, ``dedicated`` (bytes), and
    ``software``. Hardware adapters win by dedicated video memory. If every
    adapter was skipped and more than one exists, use index 1. Otherwise 0.
    """
    if not adapters:
        return 0
    hardware = [
        item
        for item in adapters
        if not item.get("software") and "basic render" not in str(item.get("name") or "").lower()
    ]
    if hardware:
        return int(max(hardware, key=lambda item: int(item.get("dedicated") or 0))["index"])
    if len(adapters) > 1:
        return 1
    return 0


def choose_dml_device_id() -> int:
    """Adapter index to pass as DirectML ``device_id``. 0 when DXGI is unavailable."""
    if sys.platform != "win32":
        return 0
    try:
        return pick_device_id(_dxgi_adapters())
    except Exception:
        return 0


def dml_device_name(device_id: int) -> str:
    """Adapter name for ``device_id``, or an empty string when DXGI is unavailable."""
    if sys.platform != "win32":
        return ""
    try:
        for item in _dxgi_adapters():
            if item["index"] == device_id:
                return str(item["name"])
    except Exception:
        return ""
    return ""


def _dxgi_adapters() -> list[dict]:
    dxgi = ctypes.WinDLL("dxgi.dll")
    factory = _create_factory(dxgi)
    try:
        enum_adapters = _method(factory, 12, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
        found = []
        index = 0
        while True:
            adapter = ctypes.c_void_p()
            hr = enum_adapters(factory, index, ctypes.byref(adapter))
            if (hr & 0xFFFFFFFF) == 0x887A0002:  # DXGI_ERROR_NOT_FOUND
                break
            if hr < 0:
                break
            try:
                found.append(_describe(adapter, index))
            finally:
                _release(adapter)
            index += 1
        return found
    finally:
        _release(factory)


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", ctypes.c_ulong), ("HighPart", ctypes.c_long)]


class _DESC1(ctypes.Structure):
    _fields_ = [
        ("Description", ctypes.c_wchar * 128),
        ("VendorId", ctypes.c_uint),
        ("DeviceId", ctypes.c_uint),
        ("SubSysId", ctypes.c_uint),
        ("Revision", ctypes.c_uint),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", _LUID),
        ("Flags", ctypes.c_uint),
    ]


def _factory_guid():
    import uuid

    value = uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387")
    return _GUID(
        value.time_low,
        value.time_mid,
        value.time_hi_version,
        (ctypes.c_ubyte * 8).from_buffer_copy(value.bytes[8:]),
    )


def _create_factory(dxgi):
    create = dxgi.CreateDXGIFactory1
    create.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
    create.restype = ctypes.c_long
    factory = ctypes.c_void_p()
    hr = create(ctypes.byref(_factory_guid()), ctypes.byref(factory))
    if hr < 0 or not factory:
        raise OSError(f"CreateDXGIFactory1 failed: {hr:#x}")
    return factory


def _method(com, slot, *argtypes):
    vtable = ctypes.cast(ctypes.cast(com, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    prototype = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)
    return prototype(vtable[slot])


def _release(com) -> None:
    if com:
        _method(com, 2)(com)


def _describe(adapter, index: int) -> dict:
    desc = _DESC1()
    hr = _method(adapter, 10, ctypes.POINTER(_DESC1))(adapter, ctypes.byref(desc))
    if hr < 0:
        raise OSError(f"GetDesc1 failed: {hr:#x}")
    return {
        "index": index,
        "name": desc.Description,
        "dedicated": int(desc.DedicatedVideoMemory),
        "software": bool(desc.Flags & 2),
    }
