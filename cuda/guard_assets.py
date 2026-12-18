"""Provision the CPU models with python -m cuda.guard_assets."""

import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen

from .paths import GUARD as ROOT
FACE = "face_detection_yunet_2023mar.onnx"
OBJECT = "object_detection_nanodet_2022nov.onnx"
CLASSIFIER = "mobilenet_v3_small-047dcff4.pth"
# SHA-256 values from the OpenCV organization's LFS file metadata on Hugging Face.
# Model licenses: https://github.com/opencv/opencv_zoo/tree/main/models/{directory}/LICENSE
ASSETS = {
    FACE: ("face_detection_yunet", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),  # MIT
    OBJECT: ("object_detection_nanodet", "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186"),  # Apache-2.0
    CLASSIFIER: ("pytorch", "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"),
}


def verified(name: str) -> Path:
    """Offline, including on a missing or corrupt asset."""
    path = ROOT / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != ASSETS[name][1]:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return path


def install(name: str) -> None:
    directory, expected = ASSETS[name]
    try:
        verified(name)
        return
    except (FileNotFoundError, ValueError):
        pass
    urls = (f"https://download.pytorch.org/models/{name}",) if name == CLASSIFIER else (
        f"https://huggingface.co/opencv/{directory}/resolve/main/{name}",
        f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/{directory}/{name}",
    )
    for url in urls:
        try:
            with urlopen(url, timeout=45) as response:
                data = response.read(16 * 1024 * 1024)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
        except (OSError, ValueError) as exc:
            last_error = exc
            continue
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            staging = Path(td) / name
            staging.write_bytes(data)
            staging.replace(ROOT / name)
        return
    raise RuntimeError(f"Could not download verified {name}") from last_error


if __name__ == "__main__":
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    for filename in ASSETS:
        install(filename)
        print("verified", verified(filename))
