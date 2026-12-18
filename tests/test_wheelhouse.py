"""Offline tests for interrupted and untrusted wheel responses."""
from contextlib import redirect_stdout
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
import ssl
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from tools import wheelhouse


URL = "https://example.invalid/download?signature=PRIVATE"
DATA = b"abcdefghij"
SHA = hashlib.sha256(DATA).hexdigest()


class Response(BytesIO):
    def __init__(self, body, status=200, span=None, length=None, error=None):
        super().__init__(body)
        self.status = status
        self.headers = {}
        if span is not None:
            self.headers["Content-Range"] = span
        if length is not None:
            self.headers["Content-Length"] = str(length)
        self.error = error

    def read(self, amount):
        chunk = super().read(amount)
        if not chunk and self.error:
            raise self.error
        return chunk


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "test.whl"
        self.part = self.path.with_suffix(".whl.part")
        self.open = self.enterContext(patch.object(wheelhouse, "build_opener")).return_value.open
        self.sleep = self.enterContext(patch.object(wheelhouse.time, "sleep"))
        self.log = self.enterContext(redirect_stdout(StringIO()))

    def fetch(self, size=len(DATA), **kwargs):
        return wheelhouse.fetch(URL, self.path, SHA, size, **kwargs)

    def ranges(self):
        return [call.args[0].get_header("Range") for call in self.open.call_args_list]

    def test_ssl_bad_record_mac_resumes_next_attempt(self):
        interrupted = ssl.SSLError("[SSL: DECRYPTION_FAILED_OR_BAD_RECORD_MAC] bad record mac")
        self.open.side_effect = [
            Response(DATA[:4], length=10, error=interrupted),
            Response(DATA[4:], 206, "bytes 4-9/10", 6),
        ]
        self.assertEqual(self.fetch().read_bytes(), DATA)
        self.assertEqual(self.ranges(), [None, "bytes=4-"])
        self.sleep.assert_called_once_with(1)
        self.assertFalse(self.part.exists())

    def test_restart_after_premature_eof_preserves_progress_and_verified_cache(self):
        self.open.side_effect = [Response(DATA[:3]), Response(DATA[3:], 206, "bytes 3-9/10")]
        with self.assertRaisesRegex(RuntimeError, "重新运行安装"):
            self.fetch(attempts=1)
        self.assertEqual(self.part.read_bytes(), DATA[:3])
        self.assertFalse(self.path.exists())
        self.assertEqual(self.fetch(), self.path)
        self.assertEqual(self.fetch().read_bytes(), DATA)
        self.assertEqual(self.ranges(), [None, "bytes=3-"])

    def test_progress_on_large_model_renews_budget_but_stalls_are_bounded(self):
        self.open.side_effect = [
            Response(DATA[:3], length=10),
            Response(DATA[3:6], 206, "bytes 3-9/10", 7),
            Response(DATA[6:], 206, "bytes 6-9/10", 4),
        ]
        with patch.object(wheelhouse, "PROGRESS_STEP", 3):
            self.assertEqual(self.fetch(size=None, attempts=2).read_bytes(), DATA)
            self.assertEqual(self.ranges(), [None, "bytes=3-", "bytes=6-"])
            self.path.unlink()
            self.open.side_effect = [Response(DATA[:3], length=10), Response(DATA[:3], length=10)]
            with self.assertRaisesRegex(RuntimeError, "重新运行安装"):
                self.fetch(size=None, attempts=2)
        self.assertEqual(self.open.call_count, 5)

    def test_verified_complete_part_needs_no_network(self):
        self.part.write_bytes(DATA)
        self.assertEqual(self.fetch().read_bytes(), DATA)
        self.open.assert_not_called()
        self.assertFalse(self.part.exists())

    def test_range_ignored_overwrites_from_start(self):
        self.part.write_bytes(DATA[:2])
        self.open.side_effect = [Response(DATA)]
        self.assertEqual(self.fetch(size=None, attempts=1).read_bytes(), DATA)
        self.assertEqual(self.ranges(), ["bytes=2-"])

    def test_bad_ranges_are_never_appended(self):
        for invalid in (
            Response(DATA[2:], 206),
            Response(DATA[2:], 206, "bytes 1-9/10"),
            Response(DATA[2:], 206, "bytes 2-10/10"),
            Response(DATA[2:], 206, "bytes 2-9/12"),
            Response(DATA[2:], 206, "bytes 2-9/10", 9),
            HTTPError(URL, 416, "range", {}, None),
        ):
            with self.subTest(invalid=invalid):
                self.path.unlink(missing_ok=True)
                self.part.write_bytes(DATA[:2])
                self.open.reset_mock()
                self.open.side_effect = [invalid, Response(DATA)]
                self.assertEqual(self.fetch().read_bytes(), DATA)
                self.assertEqual(self.ranges(), ["bytes=2-", None])

    def test_corrupt_part_and_corrupt_response_are_replaced(self):
        self.part.write_bytes(b"X" * len(DATA))
        self.open.side_effect = [Response(b"Z" * len(DATA)), Response(DATA)]
        self.assertEqual(self.fetch().read_bytes(), DATA)
        self.assertEqual(self.ranges(), [None, None])

    def test_corrupt_prefix_discarded_after_failed_digest(self):
        self.part.write_bytes(b"XX")
        self.open.side_effect = [Response(DATA[2:], 206, "bytes 2-9/10"), Response(DATA)]
        self.assertEqual(self.fetch().read_bytes(), DATA)
        self.assertEqual(self.ranges(), ["bytes=2-", None])

    def test_finite_backoff_no_signed_urls_and_no_invalid_publish(self):
        self.open.side_effect = [
            TimeoutError(URL), HTTPError(URL, 503, URL, {}, None), Response(b"X" * len(DATA))
        ]
        with self.assertRaisesRegex(RuntimeError, "SHA-256") as caught:
            self.fetch(attempts=3)
        self.assertNotIn("PRIVATE", self.log.getvalue() + str(caught.exception))
        self.assertEqual([call.args[0] for call in self.sleep.call_args_list], [1, 2])
        self.assertFalse(self.path.exists())
        self.assertFalse(self.part.exists())

    def test_http_and_redirect_downgrade_refused(self):
        insecure = "http://example.invalid/wheel"
        with self.assertRaises(ValueError):
            wheelhouse.fetch(insecure, self.path, SHA)
        with self.assertRaises(ValueError):
            wheelhouse._HTTPSRedirect().redirect_request(Request(URL), None, 302, "", {}, insecure)
        self.open.assert_not_called()
