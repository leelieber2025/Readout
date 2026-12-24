"""JSON settings stored next to the executable. No registry and no AppData."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from readout.logutil import get_logger

CONFIG_VERSION = 1
DEFAULT_READ_HOTKEY = "ctrl+alt+r"
DEFAULT_SELECTION_HOTKEY = "ctrl+alt+x"
DEFAULT_PAUSE_HOTKEY = "ctrl+alt+p"
DEFAULT_STOP_HOTKEY = "ctrl+alt+s"
DEFAULT_PREV_HOTKEY = "ctrl+alt+left"
DEFAULT_NEXT_HOTKEY = "ctrl+alt+right"
ENGINES = ("phonon", "kokoro", "kitten", "phonon13", "phonon40")
DEFAULT_VOICES: dict[str, str] = {
    "phonon": "Easton",
    "kokoro": "af_heart",
    "kitten": "eleanor",
    "phonon13": "Easton",
    "phonon40": "Easton",
}
SPEED_PRESETS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5)
SPEED_MIN = 0.5
SPEED_MAX = 2.0
KOKORO_PROVIDERS = ("auto", "directml", "cpu")


@dataclass
class Config:
    version: int = CONFIG_VERSION
    engine: str = "phonon"
    voices: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_VOICES))
    speed: float = 1.0
    auto_read_on_copy: bool = False
    clean_pdf_text: bool = True
    notify_on_read: bool = False
    hotkey_read: str = DEFAULT_READ_HOTKEY
    hotkey_selection: str = DEFAULT_SELECTION_HOTKEY
    hotkey_pause: str = DEFAULT_PAUSE_HOTKEY
    hotkey_stop: str = DEFAULT_STOP_HOTKEY
    hotkey_prev: str = DEFAULT_PREV_HOTKEY
    hotkey_next: str = DEFAULT_NEXT_HOTKEY
    kokoro_provider: str = "auto"
    convert_output_dir: str = ""
    convert_merge_mp3: bool = False
    repeat: bool = False

    def voice_for(self, engine: str) -> str:
        return self.voices.get(engine) or DEFAULT_VOICES.get(engine, "Easton")

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "engine": self.engine,
            "voices": dict(self.voices),
            "speed": self.speed,
            "auto_read_on_copy": self.auto_read_on_copy,
            "clean_pdf_text": self.clean_pdf_text,
            "notify_on_read": self.notify_on_read,
            "hotkey_read": self.hotkey_read,
            "hotkey_selection": self.hotkey_selection,
            "hotkey_pause": self.hotkey_pause,
            "hotkey_stop": self.hotkey_stop,
            "hotkey_prev": self.hotkey_prev,
            "hotkey_next": self.hotkey_next,
            "kokoro_provider": self.kokoro_provider,
            "convert_output_dir": self.convert_output_dir,
            "convert_merge_mp3": self.convert_merge_mp3,
            "repeat": self.repeat,
        }


def _clamp_speed(value: object) -> float:
    try:
        speed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(speed) or speed < SPEED_MIN or speed > SPEED_MAX:
        return 1.0
    return speed


def _parse_bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off", ""}:
            return False
    return default


def _hotkey(data: dict, name: str, default: str) -> str:
    """An empty string turns the hotkey off. A missing or null entry uses the default."""
    value = data.get(name)
    if value is None:
        return default
    return str(value).strip().lower()


def config_from_dict(data: dict) -> Config:
    voices = data.get("voices") if isinstance(data.get("voices"), dict) else {}
    clean_voices = {
        name: str(voices.get(name) or default)
        for name, default in DEFAULT_VOICES.items()
    }
    engine = str(data.get("engine") or "phonon")
    if engine not in ENGINES:
        engine = "phonon"
    provider = str(data.get("kokoro_provider") or "auto").lower()
    if provider not in KOKORO_PROVIDERS:
        provider = "auto"
    read_key = _hotkey(data, "hotkey_read", DEFAULT_READ_HOTKEY)
    selection_key = _hotkey(data, "hotkey_selection", DEFAULT_SELECTION_HOTKEY)
    pause_key = _hotkey(data, "hotkey_pause", DEFAULT_PAUSE_HOTKEY)
    stop_key = _hotkey(data, "hotkey_stop", DEFAULT_STOP_HOTKEY)
    prev_key = _hotkey(data, "hotkey_prev", DEFAULT_PREV_HOTKEY)
    next_key = _hotkey(data, "hotkey_next", DEFAULT_NEXT_HOTKEY)
    output_dir = data.get("convert_output_dir") or ""
    if not isinstance(output_dir, str):
        output_dir = str(output_dir)
    return Config(
        version=CONFIG_VERSION,
        engine=engine,
        voices=clean_voices,
        speed=_clamp_speed(data.get("speed", 1.0)),
        auto_read_on_copy=_parse_bool(data.get("auto_read_on_copy", False), False),
        clean_pdf_text=_parse_bool(data.get("clean_pdf_text", True), True),
        notify_on_read=_parse_bool(data.get("notify_on_read", False), False),
        hotkey_read=read_key,
        hotkey_selection=selection_key,
        hotkey_pause=pause_key,
        hotkey_stop=stop_key,
        hotkey_prev=prev_key,
        hotkey_next=next_key,
        kokoro_provider=provider,
        convert_output_dir=output_dir.strip(),
        convert_merge_mp3=_parse_bool(data.get("convert_merge_mp3", False), False),
        repeat=_parse_bool(data.get("repeat", False), False),
    )


def load_config(path: Path) -> Config:
    logger = get_logger()
    if not path.exists():
        config = Config()
        save_config(path, config)
        logger.info("wrote default config %s", path)
        return config
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        backup = path.with_suffix(".json.bak")
        try:
            path.replace(backup)
            logger.error("config unreadable (%s); moved it to %s", exc, backup)
        except OSError:
            logger.error("config unreadable (%s)", exc)
        config = Config()
        save_config(path, config)
        return config
    if not isinstance(raw, dict):
        logger.error("config root is not an object; using defaults")
        return Config()
    return config_from_dict(raw)


def save_config(path: Path, config: Config) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(config.to_dict(), indent=2, ensure_ascii=False) + "\n"
    fd, raw_tmp = tempfile.mkstemp(dir=path.parent, prefix=".config.", suffix=".tmp")
    temporary = Path(raw_tmp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
