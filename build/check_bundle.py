#!/usr/bin/env python3
"""Fail the Windows build if a runtime import or declared dependency is missing."""

from __future__ import annotations

import email
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _dist_name(text: str) -> str:
    message = email.message_from_string(text)
    return (message.get("Name") or "").strip()


def _dist_version(text: str) -> str:
    message = email.message_from_string(text)
    return (message.get("Version") or "").strip()


def installed(site: Path) -> dict[str, str]:
    found = {}
    for metadata in site.glob("*.dist-info/METADATA"):
        text = metadata.read_text(encoding="utf-8", errors="replace")
        name = _dist_name(text)
        if name:
            found[_normalize(name)] = _dist_version(text) or name
    return found


def _applies(marker: str | None) -> bool:
    if not marker:
        return True
    from packaging.markers import Marker, default_environment

    environment = default_environment()
    environment.update(
        {
            "sys_platform": "win32",
            "platform_system": "Windows",
            "platform_machine": "AMD64",
            "os_name": "nt",
            "python_version": "3.12",
            "python_full_version": "3.12.10",
            "extra": "",
        }
    )
    return bool(Marker(marker).evaluate(environment))


def missing_requirements(site: Path) -> list[str]:
    from packaging.requirements import Requirement
    from packaging.version import InvalidVersion, Version

    have = installed(site)
    missing = []
    for metadata in sorted(site.glob("*.dist-info/METADATA")):
        text = metadata.read_text(encoding="utf-8", errors="replace")
        owner = _dist_name(text) or metadata.parent.name
        message = email.message_from_string(text)
        for raw in message.get_all("Requires-Dist") or []:
            requirement = Requirement(raw)
            if not _applies(str(requirement.marker) if requirement.marker else None):
                continue
            name = _normalize(requirement.name)
            matched_ver = have.get(name)
            if matched_ver is None and name == "onnxruntime":
                matched_ver = have.get("onnxruntime-directml")
            if matched_ver is None:
                missing.append(f"{owner} requires {raw}")
                continue
            if requirement.specifier:
                try:
                    ver = Version(matched_ver)
                except InvalidVersion:
                    continue
                if ver not in requirement.specifier:
                    missing.append(f"{owner} requires {raw} (installed {matched_ver})")
    return missing


def _native(path: Path) -> bool:
    return any(child.suffix.lower() in {".pyd", ".dll"} for child in path.rglob("*"))


def import_pure(site: Path) -> None:
    scratch = site.parent / "_pure_import_check"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir()
    try:
        for child in site.iterdir():
            if child.suffix == ".dist-info":
                continue
            if child.is_dir() and _native(child):
                continue
            if child.is_file() and child.suffix.lower() in {".pyd", ".dll"}:
                continue
            target = scratch / child.name
            if child.is_dir():
                shutil.copytree(child, target)
            else:
                shutil.copy2(child, target)
        script = r"""
import os, sys, types
import ctypes as real
missing = {"WinDLL": real.CDLL, "WINFUNCTYPE": real.CFUNCTYPE, "HRESULT": real.c_long}
class WinCtypes(types.ModuleType):
    def __getattr__(self, name):
        if name in missing:
            return missing[name]
        return getattr(real, name)
mod = WinCtypes("ctypes")
mod.__dict__.update(real.__dict__)
class Fn:
    def __call__(self, *a, **k):
        return 0
    def __getattr__(self, name):
        return self
class Dll:
    def __getattr__(self, name):
        return Fn()
class Loader:
    def __init__(self, dlltype):
        pass
    def __getattr__(self, name):
        return Dll()
mod.LibraryLoader = Loader
sys.modules["ctypes"] = mod
os.environ["PYSTRAY_BACKEND"] = "win32"
for name in ("six", "cloudpickle", "joblib", "phonemizer", "kitten_text_processing", "pystray"):
    __import__(name)
if "pystray._win32" not in sys.modules:
    raise SystemExit("pystray did not load its Win32 backend")
print("win32-imports-ok")
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = str(scratch)
        completed = subprocess.run(
            [sys.executable, "-S", "-c", script],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0 or "win32-imports-ok" not in completed.stdout:
            raise SystemExit("Windows-like imports failed:\n" + completed.stdout + completed.stderr)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def check_site(site: Path) -> None:
    missing = missing_requirements(site)
    if missing:
        raise SystemExit("missing Windows dependencies:\n- " + "\n- ".join(missing))
    required = [
        "six.py",
        "cloudpickle/__init__.py",
        "kokoro_onnx/__init__.py",
        "kitten_text_processing/__init__.py",
        "dlinfo/__init__.py",
        "onnxruntime/capi/onnxruntime.dll",
        "onnxruntime/capi/DirectML.dll",
        "truststore/__init__.py",
        "certifi/cacert.pem",
        "onnx/__init__.py",
        "ml_dtypes/__init__.py",
    ]
    absent = [item for item in required if not (site / item).is_file()]
    if not list(site.glob("ptts/_ptts*.pyd")):
        absent.append("ptts/_ptts*.pyd")
    if not list(site.glob("onnx/*.pyd")):
        absent.append("onnx pyd")
    if not list(site.glob("lameenc*.pyd")) and not (site / "lameenc" / "__init__.py").is_file():
        absent.append("lameenc")
    if not list(site.glob("pypdfium2/*.dll")) and not list(site.glob("pypdfium2*/**/*.dll")):
        if not any(site.glob("pypdfium2*/*.pyd")) and not (site / "pypdfium2").exists():
            absent.append("pypdfium2")
    if absent:
        raise SystemExit("missing files:\n- " + "\n- ".join(absent))
    import_pure(site)
    import_tls(site)
    print("runtime closure and Win32 imports ok")


def import_tls(site: Path) -> None:
    """truststore and certifi are pure Python and must import from the staged tree."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(site)
    script = r"""
import os, ssl
import truststore
import certifi
bundle = certifi.where()
if not os.path.isfile(bundle):
    raise SystemExit("certifi CA bundle missing: " + bundle)
context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
if context.verify_mode == ssl.CERT_NONE or not context.check_hostname:
    raise SystemExit("truststore context does not verify certificates")
print("tls-libs-ok")
"""
    completed = subprocess.run(
        [sys.executable, "-S", "-c", script],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or "tls-libs-ok" not in completed.stdout:
        raise SystemExit("truststore/certifi check failed:\n" + completed.stdout + completed.stderr)


if __name__ == "__main__":
    check_site(Path(sys.argv[1]))
