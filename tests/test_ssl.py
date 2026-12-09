"""TLS context: OS trust store first, certifi fallback, verification left on."""

from __future__ import annotations

import ssl
import sys
import unittest
from unittest import mock

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from readout import sslutil  # noqa: E402


class _Context:
    def __init__(self) -> None:
        self.verify_mode = ssl.CERT_REQUIRED
        self.check_hostname = True


class SslContextTests(unittest.TestCase):
    def test_prefers_truststore(self) -> None:
        fake = mock.Mock()
        fake.SSLContext = mock.Mock(return_value=_Context())
        with mock.patch.dict(sys.modules, {"truststore": fake}):
            context = sslutil.ssl_context()
        fake.SSLContext.assert_called_once_with(ssl.PROTOCOL_TLS_CLIENT)
        self.assertIsInstance(context, _Context)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)

    def test_certifi_fallback_loads_default_certs_and_verifies(self) -> None:
        loaded: list[ssl.Purpose] = []
        real_create = ssl.create_default_context

        def create(*args, **kwargs):
            context = real_create(*args, **kwargs)
            original = context.load_default_certs

            def spy(purpose=ssl.Purpose.SERVER_AUTH):
                loaded.append(purpose)
                return original(purpose)

            context.load_default_certs = spy  # type: ignore[method-assign]
            return context

        with mock.patch.dict(sys.modules, {"truststore": None}):
            with mock.patch("ssl.create_default_context", side_effect=create) as created:
                context = sslutil.ssl_context()
        import certifi

        created.assert_called_once_with(cafile=certifi.where())
        self.assertEqual(loaded, [ssl.Purpose.SERVER_AUTH])
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)
        self.assertNotEqual(context.verify_mode, ssl.CERT_NONE)

    def test_refuses_a_context_that_does_not_verify(self) -> None:
        blind = _Context()
        blind.verify_mode = ssl.CERT_NONE
        fake = mock.Mock()
        fake.SSLContext = mock.Mock(return_value=blind)
        with mock.patch.dict(sys.modules, {"truststore": fake}):
            with self.assertRaises(RuntimeError):
                sslutil.ssl_context()

    def test_configure_ssl_injects_once(self) -> None:
        fake = mock.Mock()
        sslutil._injected = False
        try:
            with mock.patch.dict(sys.modules, {"truststore": fake}):
                sslutil.configure_ssl()
                sslutil.configure_ssl()
            fake.inject_into_ssl.assert_called_once_with()
        finally:
            sslutil._injected = False

    def test_installed_context_keeps_verification_on(self) -> None:
        context = sslutil.ssl_context()
        self.assertNotEqual(context.verify_mode, ssl.CERT_NONE)
        self.assertTrue(context.check_hostname)


if __name__ == "__main__":
    unittest.main()
