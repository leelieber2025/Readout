"""English voices shipped with Kokoro-82M v1.0, highest grade first in each group.

Grades are the overall grades from hexgrad/Kokoro-82M VOICES.md.
"""

from __future__ import annotations

from readout.engines.base import VoiceInfo

# (id, group, short label, grade, locale)
_TABLE: tuple[tuple[str, str, str, str, str], ...] = (
    ("af_heart", "American female", "Heart", "A", "en-us"),
    ("af_bella", "American female", "Bella", "A-", "en-us"),
    ("af_nicole", "American female", "Nicole", "B-", "en-us"),
    ("af_aoede", "American female", "Aoede", "C+", "en-us"),
    ("af_kore", "American female", "Kore", "C+", "en-us"),
    ("af_sarah", "American female", "Sarah", "C+", "en-us"),
    ("af_alloy", "American female", "Alloy", "C", "en-us"),
    ("af_nova", "American female", "Nova", "C", "en-us"),
    ("af_sky", "American female", "Sky", "C-", "en-us"),
    ("af_jessica", "American female", "Jessica", "D", "en-us"),
    ("af_river", "American female", "River", "D", "en-us"),
    ("am_fenrir", "American male", "Fenrir", "C+", "en-us"),
    ("am_michael", "American male", "Michael", "C+", "en-us"),
    ("am_puck", "American male", "Puck", "C+", "en-us"),
    ("am_echo", "American male", "Echo", "D", "en-us"),
    ("am_eric", "American male", "Eric", "D", "en-us"),
    ("am_liam", "American male", "Liam", "D", "en-us"),
    ("am_onyx", "American male", "Onyx", "D", "en-us"),
    ("am_adam", "American male", "Adam", "F+", "en-us"),
    ("am_santa", "American male", "Santa", "D-", "en-us"),
    ("bf_emma", "British female", "Emma", "B-", "en-gb"),
    ("bf_isabella", "British female", "Isabella", "C", "en-gb"),
    ("bf_alice", "British female", "Alice", "D", "en-gb"),
    ("bf_lily", "British female", "Lily", "D", "en-gb"),
    ("bm_fable", "British male", "Fable", "C", "en-gb"),
    ("bm_george", "British male", "George", "C", "en-gb"),
    ("bm_lewis", "British male", "Lewis", "D+", "en-gb"),
    ("bm_daniel", "British male", "Daniel", "D", "en-gb"),
)

KOKORO_VOICE_IDS = tuple(row[0] for row in _TABLE)


def kokoro_voice_catalog(available: set[str] | None = None) -> list[VoiceInfo]:
    voices: list[VoiceInfo] = []
    seen: set[str] = set()
    for voice_id, group, name, grade, locale in _TABLE:
        if available is not None and voice_id not in available:
            continue
        seen.add(voice_id)
        voices.append(
            VoiceInfo(
                id=voice_id,
                label=f"{name} ({voice_id}) · {grade}",
                group=group,
                locale=locale,
            )
        )
    if available is not None:
        for voice_id in sorted(available - seen):
            if not voice_id.startswith(("af_", "am_", "bf_", "bm_")):
                continue
            group = {
                "af_": "American female",
                "am_": "American male",
                "bf_": "British female",
                "bm_": "British male",
            }[voice_id[:3]]
            voices.append(
                VoiceInfo(id=voice_id, label=voice_id, group=group, locale=kokoro_lang(voice_id))
            )
    return voices


def kokoro_lang(voice: str) -> str:
    if voice.startswith("b"):
        return "en-gb"
    return "en-us"
