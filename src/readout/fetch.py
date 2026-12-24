"""Resumable HTTP downloads. Uses the stdlib and the system proxy environment."""

from __future__ import annotations

import hashlib
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from readout import __version__
from readout.sslutil import configure_ssl, ssl_context

USER_AGENT = f"ReadOut/{__version__} (portable Windows TTS)"
Progress = Callable[[str, int, int], None]


class DownloadError(Exception):
    pass


class _CancelledError(DownloadError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _origin(url: str) -> tuple[str, str, int | None]:
    parsed = urllib.parse.urlsplit(url)
    return (parsed.scheme.lower(), (parsed.hostname or "").lower(), parsed.port)


class _StripAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Drop Authorization whenever a redirect crosses scheme, host, or port."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and _origin(req.full_url) != _origin(newurl):
            new_req.remove_header("Authorization")
            new_req.headers.pop("Authorization", None)
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


def _opener() -> urllib.request.OpenerDirector:
    # ProxyHandler() with no args reads http_proxy / https_proxy / no_proxy.
    # The context keeps verification on: truststore (OS store) or certifi.
    configure_ssl()
    proxies = urllib.request.getproxies()
    return urllib.request.build_opener(
        urllib.request.ProxyHandler(proxies),
        urllib.request.HTTPSHandler(context=ssl_context()),
        _StripAuthRedirectHandler(),
    )


def _sleep_cancelable(seconds: float, cancel) -> None:
    if cancel is not None:
        cancel.wait(seconds)
    else:
        time.sleep(seconds)


def _hf_token_for(url: str) -> str:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host != "huggingface.co" and not host.endswith(".huggingface.co"):
        return ""
    return (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()


def download_verified(
    url: str,
    dest: Path,
    expected_sha256: str,
    progress: Progress | None = None,
    cancel=None,
    retries: int = 4,
    *,
    expected_size: int | None = None,
    send_auth: bool = False,
) -> None:
    """Download ``url`` to ``dest``, resuming a ``.part`` file, then verify SHA-256 or size."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = expected_sha256.lower()
    if dest.is_file():
        size = dest.stat().st_size
        if expected and sha256_file(dest) == expected:
            if progress:
                progress(dest.name, size, size)
            return
        if not expected and expected_size is not None and size == expected_size:
            if progress:
                progress(dest.name, size, size)
            return
    part = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        if cancel is not None and cancel.is_set():
            raise _CancelledError(f"download cancelled: {dest.name}")
        try:
            _transfer(url, part, progress, cancel, send_auth=send_auth)
            if expected:
                digest = sha256_file(part)
                if digest != expected:
                    part.unlink(missing_ok=True)
                    raise DownloadError(
                        f"SHA-256 mismatch for {dest.name}: got {digest}, expected {expected_sha256}"
                    )
            elif expected_size is not None:
                got_size = part.stat().st_size
                if got_size != expected_size:
                    part.unlink(missing_ok=True)
                    raise DownloadError(
                        f"size mismatch for {dest.name}: got {got_size}, expected {expected_size}"
                    )
            os.replace(part, dest)
            return
        except _CancelledError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403}:
                raise DownloadError(
                    f"access denied (HTTP {exc.code}) for {dest.name}: "
                    "accept the model license on Hugging Face and set HF_TOKEN, "
                    "or import the downloaded files locally"
                ) from None
            last = exc
            if attempt < retries:
                _sleep_cancelable(min(8, 2 ** (attempt - 1)), cancel)
        except Exception as exc:
            last = exc
            if attempt < retries:
                _sleep_cancelable(min(8, 2 ** (attempt - 1)), cancel)
    raise DownloadError(f"download failed for {dest.name}: {last}")


def _transfer(
    url: str,
    part: Path,
    progress: Progress | None,
    cancel,
    *,
    send_auth: bool = False,
) -> None:
    existing = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": USER_AGENT}
    if send_auth:
        token = _hf_token_for(url)
        if token:
            headers["Authorization"] = f"Bearer {token}"
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        response = _opener().open(request, timeout=60)
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        if code == 416 and existing:
            return
        raise
    with response:
        status = getattr(response, "status", None) or response.getcode()
        if status == 206 and existing:
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {existing}-"):
                part.unlink(missing_ok=True)
                raise OSError(f"unexpected Content-Range {content_range!r} for offset {existing}")
            mode = "ab"
        else:
            existing = 0
            mode = "wb"
        total = _total_size(response, existing, status)
        done = existing
        with part.open(mode) as handle:
            while True:
                if cancel is not None and cancel.is_set():
                    raise _CancelledError(f"download cancelled: {part.name}")
                block = response.read(256 * 1024)
                if not block:
                    break
                handle.write(block)
                done += len(block)
                if progress:
                    progress(part.name.removesuffix(".part"), done, total)
        if total > 0 and done < total:
            raise OSError(f"incomplete download: got {done} of {total} bytes")


def _total_size(response, existing: int, status: int) -> int:
    if status == 206:
        content_range = response.headers.get("Content-Range", "")
        if "/" in content_range:
            total = content_range.rsplit("/", 1)[-1]
            if total.isdigit():
                return int(total)
    length = response.headers.get("Content-Length")
    if length and length.isdigit():
        return existing + int(length) if status == 206 else int(length)
    return 0
