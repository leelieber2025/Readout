#!/usr/bin/env python3
"""Build ReadOut-1.5.0-win-x64.zip. Models are not included."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
WHEELHOUSE = CACHE / "wheelhouse-win"
WORK = CACHE / "win-stage"
DIST = ROOT / "dist"
ZIP_NAME = "ReadOut-1.5.0-win-x64.zip"

PACKAGES = [
    "numpy==2.5.5",
    "ptts==0.8.1",
    "kokoro-onnx==0.6.1",
    "kitten-text-processing==0.1.0",
    "pystray==0.19.5",
    "pillow==13.0.0",
    "onnxruntime-directml==1.24.4",
    "pypdfium2==5.15.2",
    "python-docx==1.2.0",
    "lameenc==1.9.0",
    "truststore==0.10.5",
    "certifi==2026.11.20",
    "onnx==1.23.2",
    "ml_dtypes==0.7.0",
]


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"keep {dest.name}")
        return
    print(f"get {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    request = urllib.request.Request(url, headers={"User-Agent": "ReadOut-build"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def embed_python() -> Path:
    version = "3.12.10"
    dest = CACHE / f"python-{version}-embed-amd64.zip"
    _download(
        f"https://www.python.org/ftp/python/{version}/python-{version}-embed-amd64.zip",
        dest,
    )
    return dest


def _packages_stamp() -> str:
    return hashlib.sha256("\n".join(PACKAGES).encode("utf-8")).hexdigest()


def _prune_wheels() -> None:
    for wheel in list(WHEELHOUSE.glob("*.whl")):
        lowered = wheel.name.lower()
        if lowered.startswith("onnxruntime-") and "directml" not in lowered:
            print("drop", wheel.name)
            wheel.unlink()
        elif lowered.startswith("python_xlib-"):
            print("drop", wheel.name)
            wheel.unlink()


def download_wheels() -> list[Path]:
    WHEELHOUSE.mkdir(parents=True, exist_ok=True)
    stamp_file = WHEELHOUSE / ".packages.sha256"
    expected_stamp = _packages_stamp()
    if stamp_file.is_file() and stamp_file.read_text(encoding="ascii").strip() == expected_stamp:
        _prune_wheels()
        wheels = sorted(WHEELHOUSE.glob("*.whl"))
        if wheels:
            print("reuse wheelhouse")
            return wheels
    for old in WHEELHOUSE.glob("*.whl"):
        old.unlink()
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--dest",
            str(WHEELHOUSE),
            "--platform",
            "win_amd64",
            "--python-version",
            "312",
            "--implementation",
            "cp",
            "--only-binary=:all:",
            *PACKAGES,
        ]
    )
    _prune_wheels()
    stamp_file.write_text(expected_stamp + "\n", encoding="ascii")
    wheels = sorted(WHEELHOUSE.glob("*.whl"))
    names = [wheel.name.lower() for wheel in wheels]
    for prefix in (
        "six-",
        "cloudpickle-",
        "lameenc-",
        "pypdfium2-",
        "python_docx-",
        "truststore-",
        "certifi-",
        "onnx-",
        "ml_dtypes-",
        "kitten_text_processing-",
    ):
        if not any(name.startswith(prefix) for name in names):
            raise SystemExit(f"missing wheel {prefix}* in {names}")
    return wheels


def install_wheel(wheel: Path, target: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        for info in archive.infolist():
            name = info.filename
            if name.endswith("/"):
                continue
            parts = Path(name).parts
            if len(parts) >= 2 and parts[0].endswith(".data"):
                if parts[1] not in {"purelib", "platlib"}:
                    continue
                relative = Path(*parts[2:])
            else:
                relative = Path(name)
            dest = target / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)


def _trim_site(site: Path) -> None:
    """Remove test suites, headers, and debug symbols from staged site-packages."""
    removed_bytes = 0
    for pkg in ("numpy", "onnx", "sympy", "lxml", "joblib", "docx"):
        pkg_dir = site / pkg
        if not pkg_dir.is_dir():
            continue
        for test_dir in list(pkg_dir.rglob("tests")) + list(pkg_dir.rglob("test")):
            if test_dir.is_dir():
                removed_bytes += sum(f.stat().st_size for f in test_dir.rglob("*") if f.is_file())
                shutil.rmtree(test_dir, ignore_errors=True)
    # Keep only English normalization data for kitten-text-processing (~0.8 MB vs ~15 MB).
    ktp_data = site / "kitten_text_processing" / "data"
    if ktp_data.is_dir():
        for lang_dir in list(ktp_data.iterdir()):
            if lang_dir.is_dir() and lang_dir.name != "en":
                removed_bytes += sum(f.stat().st_size for f in lang_dir.rglob("*") if f.is_file())
                shutil.rmtree(lang_dir, ignore_errors=True)
    for path in list(site.rglob("*")):
        if path.is_dir() and path.name == "__pycache__":
            shutil.rmtree(path, ignore_errors=True)
        elif path.is_file() and path.suffix.lower() in {".pdb", ".pyc", ".pyi", ".c", ".cpp", ".h", ".hpp"}:
            removed_bytes += path.stat().st_size
            path.unlink(missing_ok=True)
    print(f"trimmed {removed_bytes / (1024 * 1024):.1f} MiB from site-packages")


def stage(embed_zip: Path, wheels: list[Path]) -> None:
    if WORK.exists():
        shutil.rmtree(WORK)
    runtime = WORK / "runtime"
    runtime.mkdir(parents=True)
    with zipfile.ZipFile(embed_zip) as archive:
        archive.extractall(runtime)
    pth = next(runtime.glob("python*._pth"))
    pth.write_text(
        pth.name.replace("._pth", ".zip") + "\n.\nLib\\site-packages\n..\\app\nimport site\n",
        encoding="ascii",
    )
    site = runtime / "Lib" / "site-packages"
    for wheel in wheels:
        print("install", wheel.name)
        install_wheel(wheel, site)
    _trim_site(site)
    _run([sys.executable, str(ROOT / "build" / "check_bundle.py"), str(site)])
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "src" / "readout", WORK / "app" / "readout", ignore=ignore)
    compiler = shutil.which("x86_64-w64-mingw32-gcc")
    if not compiler:
        raise SystemExit("x86_64-w64-mingw32-gcc is required")
    _run(
        [
            compiler,
            "-O2",
            "-s",
            "-mwindows",
            "-o",
            str(WORK / "ReadOut.exe"),
            str(ROOT / "launcher" / "readout.c"),
        ]
    )
    for name in ("ReadOut.vbs", "ReadOut-debug.bat", "README.md", "THIRD_PARTY_NOTICES.md"):
        shutil.copy2(ROOT / name, WORK / name)
    license_path = ROOT / "LICENSE"
    if license_path.is_file():
        shutil.copy2(license_path, WORK / "LICENSE")
    # Do not stage config.json: load_config() generates it on first run so upgrades preserve user settings.
    banned = []
    for path in WORK.rglob("*"):
        relative = path.relative_to(WORK).as_posix()
        if relative.startswith("models/") or path.name in {"model.q8.gguf", "kokoro-v1.0.onnx", "voices-v1.0.bin", "kitten_tts_2_mini.onnx", "voices_en.npz"}:
            banned.append(relative)
        elif path.name.endswith(".safetensors"):
            banned.append(relative)
    if banned:
        raise SystemExit("model files must not be staged:\n" + "\n".join(banned))


def write_zip() -> Path:
    DIST.mkdir(parents=True, exist_ok=True)
    dest = DIST / ZIP_NAME
    if dest.exists():
        dest.unlink()
    stored = {".dll", ".pyd", ".zip"}
    with zipfile.ZipFile(dest, "w") as archive:
        for path in sorted(WORK.rglob("*")):
            if not path.is_file() or ".cache" in path.relative_to(WORK).parts:
                continue
            mode = zipfile.ZIP_STORED if path.suffix.lower() in stored else zipfile.ZIP_DEFLATED
            archive.write(path, path.relative_to(WORK).as_posix(), compress_type=mode)
    with zipfile.ZipFile(dest) as archive:
        names = set(archive.namelist())
    required = [
        "ReadOut.exe",
        "ReadOut.vbs",
        "ReadOut-debug.bat",
        "README.md",
        "app/readout/__main__.py",
        "app/readout/startup.py",
        "runtime/pythonw.exe",
        "runtime/Lib/site-packages/six.py",
        "runtime/Lib/site-packages/cloudpickle/__init__.py",
    ]
    missing = [item for item in required if item not in names]
    if "config.json" in names:
        missing.append("config.json must not be packaged (would overwrite user settings on upgrade)")
    if not any(name.startswith("runtime/Lib/site-packages/lameenc") and name.endswith(".pyd") for name in names):
        missing.append("lameenc pyd")
    if any(
        name.startswith("models/") or name.endswith((".gguf", ".safetensors")) or name.endswith(("kokoro-v1.0.onnx", "kitten_tts_2_mini.onnx"))
        for name in names
    ):
        missing.append("model weights were packaged")
    if missing:
        raise SystemExit("zip problem:\n- " + "\n- ".join(missing))
    if not (WORK / "ReadOut.exe").read_bytes().startswith(b"MZ"):
        raise SystemExit("ReadOut.exe is not a Windows executable")
    digest = _sha256(dest)
    print(f"ZIP {dest}")
    print(f"SIZE {dest.stat().st_size}")
    print(f"SHA256 {digest}")
    (DIST / (ZIP_NAME + ".sha256")).write_text(f"{digest}  {ZIP_NAME}\n", encoding="utf-8")
    dest.chmod(dest.stat().st_mode | stat.S_IREAD)
    return dest


def main() -> int:
    os.chdir(ROOT)
    CACHE.mkdir(parents=True, exist_ok=True)
    stage(embed_python(), download_wheels())
    write_zip()
    return 0


if __name__ == "__main__":
    sys.exit(main())
