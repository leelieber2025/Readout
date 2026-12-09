"""TLS for model downloads.

The Windows embeddable Python build verifies certificates with OpenSSL's own
store and does not fetch a missing intermediate the way Schannel does, so
``github.com`` fails with ``CERTIFICATE_VERIFY_FAILED`` while ``huggingface.co``
still verifies. ``truststore`` asks the operating system. ``certifi`` is the
fallback bundle. Verification stays on either way.
"""

from __future__ import annotations

import ssl
import threading

_injected = False
_lock = threading.Lock()


def configure_ssl() -> None:
    """Make the stdlib use the OS certificate store. Safe to call more than once."""
    global _injected
    with _lock:
        if _injected:
            return
        try:
            import truststore

            truststore.inject_into_ssl()
        except (ImportError, OSError, RuntimeError):
            return
        _injected = True


def ssl_context() -> ssl.SSLContext:
    """OS verifier when truststore is installed, otherwise certifi plus the default store."""
    context = _truststore_context()
    if context is None:
        context = _certifi_context()
    if context.verify_mode == ssl.CERT_NONE or not context.check_hostname:
        raise RuntimeError("TLS certificate verification must stay on")
    return context


def _truststore_context() -> ssl.SSLContext | None:
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except (ImportError, OSError, RuntimeError):
        return None


def _certifi_context() -> ssl.SSLContext:
    try:
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
        context.load_default_certs()
        return context
    except ImportError:
        return ssl.create_default_context()
