"""Loopback-only Pet Time Machine. Run with --demo for the bundled sample files."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import threading
import time
from urllib.parse import urlsplit
import webbrowser

from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo
from cuda.video_timeline import DEFAULT_SECONDS, MAX_SECONDS, MAX_MP4_BYTES, frame_count

# Set before importing any ML module. Model installation is a separate step.
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                  TOKENIZERS_PARALLELISM="false")
WEB = Path(__file__).resolve().parent / "web"
MAX_BYTES = 4 * 1024**2
RESULT_LIFETIME = 600
CSP = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; "
       "font-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".html": "text/html; charset=utf-8", ".txt": "text/plain; charset=utf-8",
         ".jpg": "image/jpeg", ".png": "image/png", ".svg": "image/svg+xml",
         ".mp4": "video/mp4", ".woff2": "font/woff2", ".webp": "image/webp"}
VERDICTS = {
    "human": "照片中可能有人，请换一张只有宠物的照片。",
    "multiple": "请选一张只有一只猫或狗的照片。",
    "mismatch": "识别结果和选择的宠物种类不同，请检查猫狗选项。",
    "notpet": "没看清猫咪或狗狗，请换一张主体清晰的照片。",
    "error": "宠物检测失败，请检查检测模型是否已完整安装。",
}


class InputError(Exception):
    """A message safe for the browser. Never include source images or paths."""


class Cancelled(Exception):
    pass


def decode_photo(data):
    try:
        with Image.open(BytesIO(data), formats=["JPEG"]) as original:
            w, h = original.size
            if min(w, h) < 128 or max(w, h) > 1080 or max(w, h) > min(w, h) * 5:
                raise InputError("请使用清晰的非全景照片，短边至少 128 像素。")
            image = ImageOps.exif_transpose(original).convert("RGB")
            image.info.clear()
            return image
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InputError("照片读取失败，请重新选择。") from exc


class Inference:
    """One active engine in RAM. All calls are serialized by the local worker."""
    model = None
    video = None

    def render(self, jpeg, pet, month, video, check, seconds=DEFAULT_SECONDS, progress=None):
        image = decode_photo(jpeg)
        check()
        import torch
        from cuda import guard
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise InputError("需要支持 BF16 的 NVIDIA 显卡，请先检查 CUDA 和显卡驱动。")
        verdict = guard.check(image, pet)
        if verdict != "ok":
            raise InputError(VERDICTS.get(verdict, VERDICTS["error"]))
        check()
        from cuda.klein import available_gib, Klein
        if available_gib() < 4.9:
            raise InputError("可用显存不足，请先关闭其他占用显卡的程序。")
        try:
            if self.video != video or self.model is None:
                self.model = None
                gc.collect()
                if video:
                    from cuda.pet_video import VideoEngine
                    self.model = VideoEngine()
                else:
                    self.model = Klein()
                self.video = video
            check()
            if video:
                data, _ = self.model.render(image, pet, check, seconds=seconds, progress=progress)
            else:
                data, _ = self.model.render(image, pet, month, check=check)
            check()
            return data
        except torch.cuda.OutOfMemoryError as exc:
            raise InputError("显存不足，请关闭其他应用后重试。") from exc
        finally:
            if self.model is not None:
                self.model.release()


class Demo:
    """Never reads user photos. Return only the project-owned sample assets."""
    def render(self, jpeg, pet, month, video, check, seconds=DEFAULT_SECONDS, progress=None):
        if jpeg or seconds != DEFAULT_SECONDS or (not video and month != 2):
            raise InputError("演示模式仅提供内置示例。")
        # Give users a chance to try cancellation in demo mode.
        for _ in range(10):
            check()
            time.sleep(.08)
        if video:
            if pet == "dog":
                return (WEB / "demo-dog.mp4").read_bytes()
            script = (WEB / "dance-preview.js").read_text(encoding="utf-8")
            return base64.b64decode(re.search(r"atob\('([A-Za-z0-9+/=]+)'\)", script)[1], validate=True)
        with Image.open(WEB / f"{pet}.jpg") as pair:
            result = pair.crop((pair.width // 2, 0, pair.width, pair.height))
            result.info.clear()
            metadata = PngInfo()
            metadata.add_text("Description", "AI-generated demo sample. Not generated from a user photo.")
            name = f"demo-{pet}-2"
            metadata.add_text("AIGC", json.dumps({"AIGC": {
                "Label": "1", "ContentProducer": "PetTimeMachine-Local", "ProduceID": name,
                "ReservedCode1": "", "ContentPropagator": "PetTimeMachine-Local",
                "PropagateID": name, "ReservedCode2": ""}}))
            buf = BytesIO()
            result.save(buf, format="PNG", pnginfo=metadata)
            return buf.getvalue()


@dataclass
class Job:
    video: bool
    seconds: int = DEFAULT_SECONDS
    completed: int = 0
    stop: threading.Event = field(default_factory=threading.Event)
    created: float = field(default_factory=time.monotonic)
    finished: float = 0
    data: bytes = b""
    error: str = ""

    def check(self):
        if self.stop.is_set():
            raise Cancelled
        if time.monotonic() - self.created > max(1800, self.seconds * 120):
            raise InputError("本次任务用时过长，请检查显卡并重试。")

    def progress(self, completed):
        self.check()
        self.completed = completed


class LocalServer(ThreadingHTTPServer):
    def __init__(self, port=7860, demo=False):
        super().__init__(("127.0.0.1", port), Handler)
        self.demo = demo
        self.engine = Demo() if demo else Inference()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.lock = threading.Lock()
        self.jobs = {}

    def run_job(self, job, *args):
        error, data = "", b""
        try:
            job.check()
            data = self.engine.render(*args, video=job.video, check=job.check,
                                      seconds=job.seconds, progress=job.progress)
        except Cancelled:
            return
        except InputError as exc:
            error = str(exc)
        except (ImportError, FileNotFoundError):
            error = "缺少依赖或模型文件，请重新运行安装脚本。"
        except MemoryError:
            error = "可用内存或显存不足，请关闭其他应用后再试。"
        except Exception as exc:
            print("Generation failed:", type(exc).__name__, flush=True)
            error = "本机生成失败，请检查安装、模型文件和可用显存。"
        with self.lock:
            if not job.stop.is_set():
                # A tab normally cancels the job after reading it. Bound RAM
                # for abandoned, completed results even with long videos.
                retained = sum(len(other.data) for other in self.jobs.values())
                for key, other in list(self.jobs.items()):
                    if retained + len(data) <= 2 * MAX_MP4_BYTES:
                        break
                    if other.finished:
                        retained -= len(other.data)
                        del self.jobs[key]
                job.data, job.error, job.finished = data, error, time.monotonic()

    def service_actions(self):
        with self.lock:
            cutoff = time.monotonic() - RESULT_LIFETIME
            for key, job in list(self.jobs.items()):
                if job.finished and job.finished <= cutoff:
                    del self.jobs[key]

    def server_close(self):
        super().server_close()
        with self.lock:
            for job in self.jobs.values():
                job.stop.set()
            self.jobs.clear()
        self.executor.shutdown(cancel_futures=True)


class Handler(BaseHTTPRequestHandler):
    timeout = 12

    def log_message(self, *args):
        pass  # No request or photo logging.

    def reply(self, status, body=b"", mime=None, *, seconds=None):
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False).encode()
            mime = "application/json; charset=utf-8"
        self.send_response(status)
        if mime:
            self.send_header("Content-Type", mime)
        if seconds is not None:
            self.send_header("X-Duration", str(seconds))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "same-origin")
        if self.server.demo:
            self.send_header("X-Demo", "1")
        self.end_headers()
        if body and self.command != "HEAD":
            if len(body) > 3 * 1024**2:
                self.connection.settimeout(120)
            self.wfile.write(body)

    def allowed(self):
        # Reject external hostnames and cross-site requests, including DNS rebinding.
        return (self.headers.get_all("Host") == [f"127.0.0.1:{self.server.server_port}"]
                and self.headers.get("Sec-Fetch-Site") not in ("cross-site", "same-site"))

    def do_GET(self):
        if not self.allowed():
            return self.reply(403)
        path = urlsplit(self.path).path
        s = self.server
        if path in ("/api/status", "/api/video/status"):
            with s.lock:
                busy = any(not job.finished for job in s.jobs.values())
            return self.reply(200, {"online": True, "demo": s.demo, "busy": busy, "waiting": int(busy)})
        name = "index.html" if path == "/" else path[1:]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]+", name):
            return self.reply(404)
        file = WEB / name
        if file.suffix not in TYPES or file.is_symlink() or not file.is_file():
            return self.reply(404)
        self.reply(200, file.read_bytes(), TYPES[file.suffix])

    do_HEAD = do_GET

    def do_POST(self):
        s = self.server
        if (not self.allowed() or self.headers.get("X-Pet-App") != "1"
                or self.headers.get_all("Origin") != [f"http://127.0.0.1:{s.server_port}"]):
            return self.reply(403, {"error": "请从本机页面发起请求。"})
        route = re.fullmatch(r"/api/(video/)?(create|result|cancel)", self.path)
        if not route:
            return self.reply(404)
        video, action = bool(route[1]), route[2]
        if action == "create":
            return self.create(video)
        key = self.headers.get("X-Job", "")
        with s.lock:
            job = s.jobs.get(key)
            if job is not None and job.video != video:
                job = None
            if action == "cancel" and job:
                job.stop.set()
                del s.jobs[key]
        if action == "cancel":
            return self.reply(204)
        if not job:
            return self.reply(404, {"error": "任务已取消或过期，请重新生成。"})
        if not job.finished:
            state = {"state": "working", "ahead": 0}
            if video and not s.demo:
                state.update(completed=job.completed, total=frame_count(job.seconds))
            return self.reply(202, state)
        if job.error:
            return self.reply(422, {"error": job.error})
        return self.reply(200, job.data, "video/mp4" if video else "image/png",
                          seconds=job.seconds if video else None)

    def create(self, video):
        s = self.server
        durations = self.headers.get_all("X-Duration", [])
        seconds = DEFAULT_SECONDS
        if durations:
            if not video or len(durations) != 1 or not re.fullmatch(r"[1-9][0-9]{0,2}", durations[0]):
                return self.reply(400, {"error": "视频时长须为整数秒。"})
            seconds = int(durations[0])
            if seconds > MAX_SECONDS:
                return self.reply(400, {"error": f"视频时长请填写 1 到 {MAX_SECONDS} 秒。"})
            if s.demo and seconds != DEFAULT_SECONDS:
                return self.reply(400, {"error": "演示模式仅提供 5 秒样片。"})
        pet = self.headers.get("X-Pet")
        month = self.headers.get("X-Month", "2")
        if pet not in ("cat", "dog") or month not in ("1", "2", "5"):
            return self.reply(400, {"error": "请选择宠物和月龄。"})
        lengths = self.headers.get_all("Content-Length", ["0"])
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                or not re.fullmatch("[0-9]{1,8}", lengths[0]) or int(lengths[0]) > MAX_BYTES):
            return self.reply(413, {"error": "图片过大或格式不受支持。"})
        size = int(lengths[0])
        if s.demo:
            if size or (not video and month != "2"):
                return self.reply(400, {"error": "演示模式只展示内置样片。"})
        elif not size or self.headers.get_content_type() != "image/jpeg":
            return self.reply(400, {"error": "请选择一张照片。"})
        data = self.rfile.read(size)
        if len(data) != size:
            return self.reply(400, {"error": "未收到完整照片。"})
        with s.lock:
            busy = any(not job.finished for job in s.jobs.values())
            if not busy:
                # Bound retained results even if the browser stopped collecting them.
                if len(s.jobs) >= 8:
                    del s.jobs[next(iter(s.jobs))]
                key = secrets.token_urlsafe(32)
                job = s.jobs[key] = Job(video, seconds=seconds)
                s.executor.submit(s.run_job, job, data, pet, int(month))
        if busy:
            return self.reply(409, {"error": "本机已有任务正在处理，请稍后再试。"})
        return self.reply(200, {"id": key})


def open_browser(url):
    explorer = Path("/mnt/c/Windows/explorer.exe")
    try:
        if explorer.is_file():
            subprocess.Popen([str(explorer), url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            webbrowser.open(url)
    except OSError:
        print("请手动打开上方网址。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="只看内置样片，不使用模型或显卡")
    parser.add_argument("--open-browser", action="store_true", help="启动后打开浏览器")
    parser.add_argument("--port", type=int, default=7860, help="本机端口，默认 7860")
    args = parser.parse_args()
    try:
        server = LocalServer(args.port, args.demo)
    except (OverflowError, OSError) as exc:
        raise SystemExit("端口不可用，可用 --port 7861 更换端口。") from exc
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("演示模式，仅展示示例。" if args.demo else "本机生成模式，首次生成时加载模型。")
        print(f"{url}  按 Ctrl+C 可退出。", flush=True)
        if args.open_browser:
            open_browser(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n正在退出。")


if __name__ == "__main__":
    main()
