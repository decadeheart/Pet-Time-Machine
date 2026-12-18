"""Verified assets and prompt banks. Invoked by tools/local.py in the project venv."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen

from cuda import guard_assets
from cuda.paths import MODELS

MANIFEST = Path(__file__).with_name("models.json")
TORCH = "https://download.pytorch.org/models/"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(group, name, path, expected):
    repo = group["repository"]
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if repo == TORCH:
        with urlopen(TORCH + name, timeout=120) as response:
            data = response.read(48 * 1024 ** 2)
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError("下载文件校验失败 " + name)
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            new = Path(folder) / name
            new.write_bytes(data)
            new.replace(path)
    else:
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo, name, revision=group["revision"], local_dir=MODELS / group["folder"],
                        token=False, force_download=path.exists())


def prepare_assets(install):
    if install:
        guard_assets.ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in guard_assets.ASSETS:
        if install:
            guard_assets.install(name)
        guard_assets.verified(name)
        print("已校验", name, flush=True)

    for group in json.loads(MANIFEST.read_text()):
        for name, expected in group["files"].items():
            path = MODELS / group["folder"] / name
            print("检查", path.relative_to(MODELS), flush=True)
            if path.is_file() and digest(path) == expected:
                continue
            if not install:
                raise RuntimeError(f"缺少文件或校验失败 {path}")
            fetch(group, name, path, expected)
            if digest(path) != expected:
                raise RuntimeError(f"SHA-256 校验失败 {path}")


def preflight():
    import av
    import torch
    from cuda.video_export import badge

    badge()
    av.codec.Codec("libx264", "w")
    av.codec.Codec("aac", "w")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("PyTorch 无法使用支持 BF16 的 NVIDIA 显卡。请核对驱动、显卡和 WSL 版本。")
    print("CUDA 检查通过", torch.cuda.get_device_name(0), flush=True)


def prompt_bank(module, build, install):
    from safetensors import safe_open
    import torch

    def valid():
        if not module.CACHE.is_file():
            return False
        with safe_open(module.CACHE, framework="pt", device="cpu") as data:
            metadata = data.metadata() or {}
            if module.SIG != metadata.get("signature", metadata.get("prompt_signature")):
                return False
            if set(data.keys()) != set(module.PROMPTS):
                return False
            for key in data.keys():
                tensor = data.get_tensor(key)
                if tensor.ndim != 3 or tensor.shape[0] != 1 or not torch.isfinite(tensor).all():
                    return False
            return True

    if install and not module.CACHE.exists():
        print("首次生成提示词缓存", module.CACHE.name, flush=True)
        build()
    if not valid():
        raise RuntimeError(f"提示词缓存校验失败。请将此文件移出模型目录后重跑安装。\n{module.CACHE}")
    print("已校验", module.CACHE.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["install", "verify"])
    parser.add_argument("--stage", choices=["preflight", "portrait", "pose", "motion"])
    args = parser.parse_args()
    install = args.mode == "install"
    if not install or args.stage:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.stage == "preflight":
        preflight()
    elif args.stage == "portrait":
        from cuda import klein
        prompt_bank(klein, klein.compile_prompts, install)
    elif args.stage == "pose":
        from cuda import video_pose_prompts as pose
        prompt_bank(pose, pose.prepare, install)
    elif args.stage == "motion":
        from cuda import video_prompts as motion
        prompt_bank(motion, motion.prepare, install)
    else:
        # Exit each process before loading the next large text encoder.
        command = [sys.executable, "-B", "-s", "-m", "tools.models", args.mode, "--stage"]
        subprocess.run([*command, "preflight"], check=True)
        prepare_assets(install)
        for stage in ("portrait", "pose", "motion"):
            subprocess.run([*command, stage], check=True)


if __name__ == "__main__":
    main()
