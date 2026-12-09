"""JSON settings stored next to the executable. No registry and no AppData."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from readout.logutil import get_logger

CONFIG_VERSION = 1
DEFAULT_READ_HOTKEY = "ctrl+alt+r"
DEFAULT_SELECTION_HOTKEY = "ctrl+alt+x"
DEFAULT_PAUSE_HOTKEY = "ctrl+alt+p"
DEFAULT_STOP_HOTKEY = "ctrl+alt+s"
ENGINES = ("phonon", "kokoro")
SPEED_PRESETS = (0.75, 0.9, 1.0, 1.15, 1.3, 1.5)
SPEED_MIN = 0.5
SPEED_MAX = 2.0
KOKORO_PROVIDERS = ("auto", "directml", "cpu")


@dataclass
class Config:
    version: int = CONFIG_VERSION
    engine: str = "phonon"
    voices: dict[str, str] = field(
        default_factory=lambda: {"phonon": "Easton", "kokoro": "af_heart"}
    )
    speed: float = 1.0
    auto_read_on_copy: bool = False
    clean_pdf_text: bool = True
    notify_on_read: bool = False
    hotkey_read: str = DEFAULT_READ_HOTKEY
    hotkey_selection: str = DEFAULT_SELECTION_HOTKEY
    hotkey_pause: str = DEFAULT_PAUSE_HOTKEY
    hotkey_stop: str = DEFAULT_STOP_HOTKEY
    kokoro_provider: str = "auto"
    convert_output_dir: str = ""

    def voice_for(self, engine: str) -> str:
        return self.voices.get(engine) or (
            "Easton" if engine == "phonon" else "af_heart"
        )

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
            "kokoro_provider": self.kokoro_provider,
            "convert_output_dir": self.convert_output_dir,
        }


def _clamp_speed(value: object) -> float:
    try:
        speed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 1.0
    if speed < SPEED_MIN or speed > SPEED_MAX:
        return 1.0
    return speed


def config_from_dict(data: dict) -> Config:
    voices = data.get("voices") if isinstance(data.get("voices"), dict) else {}
    clean_voices = {
        "phonon": str(voices.get("phonon") or "Easton"),
        "kokoro": str(voices.get("kokoro") or "af_heart"),
    }
    engine = str(data.get("engine") or "phonon")
    if engine not in ENGINES:
        engine = "phonon"
    provider = str(data.get("kokoro_provider") or "auto").lower()
    if provider not in KOKORO_PROVIDERS:
        provider = "auto"
    read_key = str(data.get("hotkey_read") or DEFAULT_READ_HOTKEY).strip().lower()
    selection_key = str(data.get("hotkey_selection") or DEFAULT_SELECTION_HOTKEY).strip().lower()
    pause_key = str(data.get("hotkey_pause") or DEFAULT_PAUSE_HOTKEY).strip().lower()
    stop_key = str(data.get("hotkey_stop") or DEFAULT_STOP_HOTKEY).strip().lower()
    output_dir = data.get("convert_output_dir") or ""
    if not isinstance(output_dir, str):
        output_dir = str(output_dir)
    return Config(
        version=CONFIG_VERSION,
        engine=engine,
        voices=clean_voices,
        speed=_clamp_speed(data.get("speed", 1.0)),
        auto_read_on_copy=bool(data.get("auto_read_on_copy", False)),
        clean_pdf_text=bool(data.get("clean_pdf_text", True)),
        notify_on_read=bool(data.get("notify_on_read", False)),
        hotkey_read=read_key or DEFAULT_READ_HOTKEY,
        hotkey_selection=selection_key or DEFAULT_SELECTION_HOTKEY,
        hotkey_pause=pause_key or DEFAULT_PAUSE_HOTKEY,
        hotkey_stop=stop_key or DEFAULT_STOP_HOTKEY,
        kokoro_provider=provider,
        convert_output_dir=output_dir.strip(),
    )


def load_config(path: Path) -> Config:
    logger = get_logger()
    if not path.exists():
        config = Config()
        save_config(path, config)
        logger.info("wrote default config %s", path)
        return config
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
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
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)
