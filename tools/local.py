"""Prepare an isolated runtime and start the loopback app on Ubuntu 24.04."""
import argparse
import fcntl
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
# The WSL launcher uses -I, which excludes the script directory.
if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT))
from tools import lock_wheels
from tools.wheelhouse import fetch

HOME = Path(os.environ.get("PTM_HOME", "~/.local/share/pet-time-machine")).expanduser().resolve()
VENV = HOME / ".venv"
PY = VENV / "bin/python"
STAMP = HOME / "installed.json"
WHEELS = HOME / "wheels"
PIP_FILE = "pip-25.3-py3-none-any.whl"
PIP_URL = "https://files.pythonhosted.org/packages/44/3c/d717024885424591d5376220b5e836c2d5293ce2011523c9de23ff7bf068/" + PIP_FILE
PIP_HASH = "9655943313a94722b7774661c21049070f6bbb0a1516bf02f7c8d5d9201514cd"
GIB = 1024 ** 3


def say(*args):
    print(*args, flush=True)


def configure():
    os.umask(0o077)
    os.chdir(PROJECT)
    for key in ("PYTHONPATH", "PYTHONHOME", "PET_VIDEO_MODELS", "PET_GUARD_DIR", "DANCE_STAGE",
                "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(key, None)
    os.environ.update(
        PET_MODELS=str(HOME / "models"), HF_HOME=str(HOME / "hf"), HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DOWNLOAD_TIMEOUT="120", PYTHONUTF8="1",
        PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
        XDG_CACHE_HOME=str(HOME / "cache"), TMPDIR=str(HOME / "tmp"),
    )
    if sys.version_info[:2] != (3, 12) or platform.machine() != "x86_64":
        raise SystemExit("需要 x86-64 Ubuntu 24.04 自带的 Python 3.12。")
    if "microsoft" in platform.release().lower() and not Path("/proc/sys/fs/binfmt_misc/WSLInterop").exists():
        say("Windows 互操作可能未启用。如浏览器没有自动打开，请手动访问终端中的地址。")
    for relative in ("local_server.py", "web/index.html", "web/app.js", "web/demo-dog.mp4",
                     "web/dance-preview.js", "tools/models.json", "tools/wheels.json",
                     "requirements.txt", "requirements-demo.txt"):
        if not Path(relative).is_file():
            raise SystemExit("项目文件不完整，请先解压整个项目。缺少 " + relative)


def system_info():
    say("Python", platform.python_version(), "·", platform.release())
    say("独立运行目录", HOME)
    disk = next(p for p in (HOME, *HOME.parents) if p.exists())
    say(f"Linux 文件系统剩余 {shutil.disk_usage(disk).free / GIB:.1f} GiB，请同时检查 Windows 系统盘。")
    mem = {line.split(":")[0]: int(line.split()[1]) / 1024 ** 2
           for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith(("MemAvailable:", "SwapFree:"))}
    ram, swap = mem["MemAvailable"], mem["SwapFree"]
    say(f"Linux 可用内存 {ram:.1f} GiB，可用交换空间 {swap:.1f} GiB。")
    if ram + swap < 26:
        say("可用内存与交换空间合计不足 26 GiB，首次准备视频提示词可能失败。请先阅读安装与排错。")
    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    try:
        info = subprocess.check_output(
            [smi, "-i", "0", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv,noheader"],
            text=True, timeout=10, stderr=subprocess.STDOUT)
    except (OSError, subprocess.SubprocessError):
        say("未检测到 NVIDIA 显卡。请检查 WSL 2 和 Windows 显卡驱动。样片体验不需要显卡。")
        return False
    say("显卡、驱动版本、总显存、空闲显存", info.strip())
    return True


def run(*args):
    subprocess.run([str(PY), "-B", "-s", *args], check=True)


def pip(*args):
    run("-m", "pip", "--isolated", "--disable-pip-version-check", "--no-cache-dir", *args)


def create_env():
    # The base Ubuntu WSL image can have venv without ensurepip. Install only
    # the pinned pip wheel into a user venv, without sudo or system changes.
    if not PY.is_file():
        subprocess.run([sys.executable, "-I", "-B", "-m", "venv", "--without-pip", str(VENV)], check=True)
    if not (VENV / "pyvenv.cfg").is_file():
        raise SystemExit("运行目录中缺少虚拟环境配置。请另选一个空的 PTM_HOME 目录。")
    if subprocess.run([str(PY), "-I", "-B", "-c",
                       "import importlib.util as u,sys; sys.exit(u.find_spec('pip') is None)"]).returncode == 0:
        return
    wheel = fetch(PIP_URL, WHEELS / PIP_FILE, PIP_HASH)
    subprocess.run([str(PY), "-B", "-s", "-m", "pip", "--isolated", "--disable-pip-version-check",
                    "install", "--no-index", "--force-reinstall", str(wheel)],
                   env=dict(os.environ, PYTHONPATH=str(wheel)), check=True)


def normalized(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def prepare_wheels(lock):
    pins = lock_wheels.pins(lock)
    manifest = json.loads(lock_wheels.MANIFEST.read_text(encoding="utf-8"))
    site = VENV / "lib/python3.12/site-packages"
    packages = {(normalized(d.name), d.version) for d in metadata.distributions(path=[str(site)]) if d.name}
    missing = []
    for key, digest in pins.items():
        entry = manifest.get(key, {})
        url, size = entry.get("url"), entry.get("size")
        name = lock_wheels.filename(key, url, size)
        package, version = key.split("==")
        if (normalized(package), version) not in packages:
            missing.append((url, WHEELS / name, digest, size))
    say(f"共 {len(pins)} 个依赖，已有 {len(pins) - len(missing)} 个符合版本要求。")
    for index, (url, path, digest, size) in enumerate(missing, 1):
        say(f"[{index}/{len(missing)}] 下载或校验 {path.name}（{size / 1e6:.1f} MB）")
        fetch(url, path, digest, size)


def install_packages(lock):
    WHEELS.mkdir(mode=0o700, parents=True, exist_ok=True)
    create_env()
    prepare_wheels(lock)
    pip("install", "--no-index", "--find-links", str(WHEELS), "--require-hashes",
        "--only-binary=:all:", "-r", lock)
    pip("check")


def fingerprint():
    files = ["requirements.txt", "requirements-demo.txt", "tools/models.json", "engine.py",
             "cuda/guard_assets.py", "cuda/klein.py", "cuda/video_prompts.py", "cuda/video_pose_prompts.py"]
    return hashlib.sha256(b"\0".join(Path(f).read_bytes() for f in files)).hexdigest()


def installed():
    # Avoid hashing 30+ GB on every launch. 'verify' performs the full check.
    try:
        saved = json.loads(STAMP.read_text())
        return (PY.is_file() and saved["version"] == fingerprint() and bool(saved["files"]) and
                all((HOME / name).stat().st_size == size for name, size in saved["files"].items()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "install", "demo", "start", "verify"])
    parser.add_argument("--no-browser", action="store_true", help="只输出本机网址")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    configure()

    if args.mode == "check":
        system_info()
        say("完整版本已安装，可执行「完整校验」。" if installed() else "完整版本尚未就绪，请先运行「一键安装」。")
        return
    if args.mode in ("start", "verify") and not installed():
        raise SystemExit("缺少完整环境、文件不全或版本已变化。请先运行「一键安装」。")
    if args.mode == "install" and not system_info():
        raise SystemExit("请先让 nvidia-smi 在 Ubuntu 中正常工作，或选择「样片体验」。")

    HOME.mkdir(parents=True, exist_ok=True)
    (HOME / "tmp").mkdir(exist_ok=True)
    with (HOME / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("本机已有安装或运行中的任务，请先关闭旧窗口再试。")
        if args.mode == "demo":
            if not PY.is_file() or subprocess.run([str(PY), "-I", "-B", "-c", "from PIL import Image"],
                                                  stderr=subprocess.DEVNULL).returncode:
                say("首次样片体验仅联网安装图像读取依赖。不会下载 AI 模型。")
                install_packages("requirements-demo.txt")
        if args.mode in ("install", "verify"):
            if args.mode == "install":
                say("安装仅写入独立目录。初次下载模型和 Python 依赖共约 36 GB，请确认实际磁盘空间充足。")
                say("下载来源和模型使用条款见 docs/安装与排错.md。按 Ctrl+C 可停止，重新运行可续传。")
                install_packages("requirements.txt")
            else:
                pip("check")
            run("-m", "tools.models", args.mode)
            if args.mode == "install":
                # A custom PTM_HOME may itself live under ~/.cache. Only skip
                # the model downloader's internal cache, not the model tree.
                paths = [p for p in (HOME / "models").rglob("*") if p.is_file()
                         and ".cache" not in p.relative_to(HOME).parts and not p.name.endswith(".part")]
                if not paths:
                    raise SystemExit("模型目录为空，安装未完成。")
                data = {"version": fingerprint(), "files": {str(p.relative_to(HOME)): p.stat().st_size for p in paths}}
                pending = STAMP.with_suffix(".tmp")
                pending.write_text(json.dumps(data))
                pending.replace(STAMP)
                say("安装完成。双击「启动宠物时光机.bat」即可离线运行。")
            else:
                say("依赖、模型及提示词缓存校验完成。")
            return

        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        flags = ["--demo"] if args.mode == "demo" else []
        if not args.no_browser:
            flags.append("--open-browser")
        say("关闭服务请在本窗口按 Ctrl+C。")
        os.set_inheritable(lock.fileno(), True)
        os.execv(PY, [str(PY), "-B", "-s", "local_server.py", "--port", str(args.port), *flags])


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("已停止。")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"操作失败。请检查上方输出，修复后可再次运行。\n{error}")
