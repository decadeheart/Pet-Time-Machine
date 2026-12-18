"""Loopback regression tests. No CUDA, internet, visitor images or model files required."""
from http.client import HTTPConnection
from io import BytesIO
import json
import sys
from threading import Event, Thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from local_server import Cancelled, Inference, InputError, LocalServer, decode_photo


def jpeg(size=(240, 220)):
    buf = BytesIO()
    Image.new("RGB", size, "coral").save(buf, "JPEG", comment=b"private")
    return buf.getvalue()


class LocalTests(unittest.TestCase):
    def start(self, demo=True):
        self.server = LocalServer(0, demo)
        self.port = self.server.server_port
        self.origin = f"http://127.0.0.1:{self.port}"
        worker = Thread(target=self.server.serve_forever, args=(.03,), daemon=True)
        worker.start()
        self.addCleanup(worker.join, 4)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def send(self, path, *, body=None, headers=None, expected=200):
        client = HTTPConnection("127.0.0.1", self.port, timeout=4)
        try:
            client.request("GET" if body is None else "POST", path, body=body,
                           headers=headers or {})
            res = client.getresponse()
            data = res.read()
            self.assertEqual(res.status, expected, data[:150])
            return res.headers, data
        finally:
            client.close()

    def post(self, action, *, key="", video=False, pet="cat", month=2,
             body=b"", expected=200, headers=None):
        h = {"Origin": self.origin, "X-Pet-App": "1", "X-Pet": pet, "X-Month": str(month),
             "X-Job": key, "Content-Type": "image/jpeg"}
        return self.send("/api/" + ("video/" if video else "") + action,
                         headers=h | (headers or {}), body=body, expected=expected)

    def create(self, **kwargs):
        return json.loads(self.post("create", **kwargs)[1])["id"]

    def finish(self, key):
        end = time.monotonic() + 6
        while time.monotonic() < end:
            with self.server.lock:
                if self.server.jobs[key].finished:
                    return
            time.sleep(.02)
        self.fail("No result")

    def test_loopback_static_and_isolation(self):
        self.start()
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        h, data = self.send("/")
        self.assertIn("text/html", h["Content-Type"])
        self.assertIn("script-src 'self'", h["Content-Security-Policy"])
        self.assertEqual(h["Cache-Control"], "no-store")
        self.assertIn(b"app.js", data)
        h, _ = self.send("/LTX-Video-Open-Weights-License-0.X.txt")
        self.assertEqual(h["Content-Type"], "text/plain; charset=utf-8")
        for path in ("/local_server.py", "/../engine.py", "/%2e%2e/engine.py", "/.env", "/api/unknown"):
            self.send(path, expected=404)
        self.send("/api/status", headers={"Host": "outside.invalid"}, expected=403)
        for h in ({"Origin": "https://outside.invalid"}, {"Origin": "null"}, {"X-Pet-App": ""},
                  {"Sec-Fetch-Site": "cross-site"}, {"Host": "outside.invalid"}):
            self.post("create", headers=h, expected=403)
        self.assertFalse(self.server.jobs)

    def test_demo_assets_and_no_photo_input(self):
        self.start()
        self.assertTrue(json.loads(self.send("/api/status")[1])["demo"])
        self.post("create", body=jpeg(), expected=400)
        self.post("create", month=5, expected=400)
        self.post("create", pet="other", expected=400)
        outputs = set()
        for video in (False, True):
            for pet in ("cat", "dog"):
                key = self.create(video=video, pet=pet)
                self.finish(key)
                h, data = self.post("result", video=video, key=key)
                self.assertEqual(h["X-Demo"], "1")
                self.assertIn(b"AIGC", data)
                if video:
                    self.assertEqual(h["Content-Type"], "video/mp4")
                    self.assertEqual(data[4:8], b"ftyp")
                    self.assertIn(b"soun", data)
                else:
                    self.assertEqual(h["Content-Type"], "image/png")
                    with Image.open(BytesIO(data)) as img:
                        img.verify()
                outputs.add(data)
                self.post("cancel", video=video, key=key, expected=204)
        self.assertEqual(len(outputs), 4)
        self.assertFalse(self.server.jobs)

    def test_cancel_busy_isolation_and_retry(self):
        self.start()
        entered, stopped = Event(), Event()

        def block(*args, check, **kwargs):
            entered.set()
            try:
                while True:
                    check()
                    time.sleep(.01)
            finally:
                stopped.set()

        with patch.object(self.server.engine, "render", block):
            key = self.create(video=True)
            self.assertTrue(entered.wait(3))
            self.assertTrue(json.loads(self.send("/api/status")[1])["busy"])
            self.post("create", expected=409)
            self.post("result", key=key, expected=404)
            self.post("result", video=True, key=key, expected=202)
            self.post("cancel", video=True, key=key, expected=204)
            self.assertTrue(stopped.wait(3))
        self.post("result", video=True, key=key, expected=404)
        retry = self.create()
        self.finish(retry)
        self.post("result", key=retry)

    def test_real_request_contract_and_expiry_without_cuda(self):
        self.start(demo=False)
        self.assertFalse(json.loads(self.send("/api/video/status")[1])["demo"])
        self.post("create", expected=400)
        self.post("create", month=3, body=jpeg(), expected=400)
        self.post("create", body=jpeg(), headers={"Content-Type": "image/png"}, expected=400)
        raw = jpeg()
        with patch.object(self.server.engine, "render", return_value=b"test-only") as render:
            key = self.create(pet="dog", month=5, body=raw)
            self.finish(key)
            h, data = self.post("result", key=key)
            self.assertNotIn("X-Demo", h)
            self.assertEqual(data, b"test-only")
            self.assertEqual(render.call_args.args, (raw, "dog", 5))
            self.assertFalse(render.call_args.kwargs["video"])
        with self.server.lock:
            self.server.jobs[key].finished -= 601
        self.server.service_actions()
        self.post("result", key=key, expected=404)

    def test_duration_validation(self):
        self.start(demo=False)
        for value in ("", "0", "-2", "5.5", "301", "1e2", "9999999"):
            with self.subTest(value=value):
                self.post("create", video=True, headers={"X-Duration": value}, body=jpeg(), expected=400)
        self.post("create", headers={"X-Duration": "20"}, body=jpeg(), expected=400)
        self.assertFalse(self.server.jobs)

    def test_demo_keeps_fixed_duration(self):
        self.start()
        self.post("create", video=True, headers={"X-Duration": "20"}, expected=400)
        self.assertFalse(self.server.jobs)

    def test_video_duration_progress_and_legacy_default(self):
        self.start(demo=False)
        started, release = Event(), Event()

        def block(*args, seconds, progress, **kwargs):
            progress(seconds * 15)
            started.set()
            release.wait(3)
            return b"sample"

        with patch.object(self.server.engine, "render", side_effect=block) as render:
            key = self.create(video=True, body=jpeg(), headers={"X-Duration": "37"})
            try:
                self.assertTrue(started.wait(2))
                state = json.loads(self.post("result", video=True, key=key, expected=202)[1])
                self.assertEqual((state["completed"], state["total"]), (555, 1110))
            finally:
                release.set()
            self.finish(key)
            self.assertEqual(self.post("result", video=True, key=key)[0]["X-Duration"], "37")
            for requested in (None, 1, 300):
                headers = {} if requested is None else {"X-Duration": str(requested)}
                key = self.create(video=True, body=jpeg(), headers=headers)
                self.finish(key)
                self.assertEqual(render.call_args.kwargs["seconds"], requested or 5)

    def test_invalid_jpeg_and_metadata(self):
        self.start(demo=False)
        self.assertEqual(decode_photo(jpeg()).info, {})
        for data in (b"not an image", jpeg((127, 300)), jpeg((1081, 500))):
            with self.assertRaises(InputError):
                decode_photo(data)
            key = self.create(body=data)
            self.finish(key)
            _, response = self.post("result", key=key, expected=422)
            self.assertTrue(json.loads(response)["error"])

    def test_inference_checks_guards_and_releases_memory(self):
        # Exercise the actual engine switch and error paths without importing torch.
        gpu = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda **kw: True,
                              OutOfMemoryError=MemoryError)
        guard, photo, movie = Mock(), Mock(), Mock()
        photo.return_value.render.return_value = (b"png", {})
        movie.return_value.render.return_value = (b"mp4", {})
        libs = {"torch": SimpleNamespace(cuda=gpu), "cuda": SimpleNamespace(guard=guard),
                "cuda.klein": SimpleNamespace(available_gib=lambda: 16, Klein=photo),
                "cuda.pet_video": SimpleNamespace(VideoEngine=movie)}
        with patch.dict(sys.modules, libs):
            model = Inference()
            def render(video):
                return model.render(jpeg(), "cat", 1, video, lambda: None)

            for verdict in ("human", "multiple", "mismatch", "notpet", "error"):
                guard.check.return_value = verdict
                with self.assertRaises(InputError):
                    render(True)
            movie.assert_not_called()
            guard.check.return_value = "ok"
            self.assertEqual(render(False), b"png")
            photo.return_value.release.assert_called_once()
            self.assertEqual(render(True), b"mp4")
            movie.return_value.render.side_effect = Cancelled
            with self.assertRaises(Cancelled):
                render(True)
            movie.assert_called_once()
            self.assertEqual(movie.return_value.release.call_count, 2)


if __name__ == "__main__":
    unittest.main()
