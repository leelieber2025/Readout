"""Choose an ONNX Runtime execution provider. DirectML first, then CPU."""

from __future__ import annotations

CPU = "CPUExecutionProvider"
DIRECTML = "DmlExecutionProvider"


def choose_providers(available: list[str], preference: str = "auto") -> list[str]:
    """Return providers in the order ONNX Runtime should try them.

    ``preference`` is ``auto`` (DirectML when the installed runtime has it),
    ``directml``, or ``cpu``. CPU is always the last resort when it exists.
    """
    have = list(available)
    preference = (preference or "auto").lower()
    if preference == "cpu" or CPU not in have and DIRECTML not in have:
        return [CPU] if CPU in have or not have else [CPU]

    if preference in {"auto", "directml", "gpu"} and DIRECTML in have:
        chosen = [DIRECTML]
        if CPU in have:
            chosen.append(CPU)
        return chosen
    if CPU in have:
        return [CPU]
    return have[:1] or [CPU]


def provider_label(providers: list[str]) -> str:
    if providers and providers[0] == DIRECTML:
        return "DirectML"
    if providers and providers[0] == CPU:
        return "CPU"
    if not providers:
        return "CPU"
    return providers[0].removesuffix("ExecutionProvider")
