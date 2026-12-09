"""TLS for model downloads.

The Windows embeddable Python build verifies certificates with OpenSSL's own
store and does not fetch a missing intermediate the way Schannel does, so
``github.com`` fails with ``CERTIFICATE_VERIFY_FAILED`` while ``huggingface.co``
still verifies. ``truststore`` asks the operating system. ``certifi`` is the
fallback bundle. Verification stays on either way.
"""

from __future__ import annotations

import ssl

_injected = False


def configure_ssl() -> None:
    """Make the stdlib use the OS certificate store. Safe to call more than once."""
    global _injected
    if _injected:
        return
    _injected = True
    try:
        import truststore
    except ImportError:
        return
    truststore.inject_into_ssl()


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
    except ImportError:
        return None
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def _certifi_context() -> ssl.SSLContext:
    import certifi

    context = ssl.create_default_context(cafile=certifi.where())
    context.load_default_certs()
    return context
