"""Parse hotkey strings such as ``ctrl+alt+r``. No Win32 calls here."""

from __future__ import annotations

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

_MODS = {
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "alt": MOD_ALT,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
    "super": MOD_WIN,
}


_NAMED_KEYS = {
    "space": 0x20,
    "pageup": 0x21,
    "pagedown": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
}


def parse_hotkey(spec: str) -> tuple[int, int]:
    """Return ``(modifiers, virtual_key)`` for RegisterHotKey.

    ``MOD_NOREPEAT`` is always set so holding the keys does not retrigger.
    """
    parts = [part.strip().lower() for part in spec.replace("-", "+").split("+")]
    parts = [part for part in parts if part]
    if not parts:
        raise ValueError(f"empty hotkey: {spec!r}")
    mods = 0
    key: str | None = None
    for part in parts:
        if part in _MODS:
            mods |= _MODS[part]
            continue
        if key is not None:
            raise ValueError(f"hotkey has two keys: {spec!r}")
        key = part
    if key is None:
        raise ValueError(f"hotkey has no key: {spec!r}")
    if len(key) == 1 and key.isascii() and key.isalnum():
        vk = ord(key.upper())
    elif key in _NAMED_KEYS:
        vk = _NAMED_KEYS[key]
    elif key.startswith("f") and key[1:].isascii() and key[1:].isdigit():
        number = int(key[1:])
        if not 1 <= number <= 24:
            raise ValueError(f"function key out of range: {spec!r}")
        vk = 0x70 + number - 1
    else:
        raise ValueError(f"unsupported hotkey key: {spec!r}")
    return mods | MOD_NOREPEAT, vk
