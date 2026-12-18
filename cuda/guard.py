"""Offline CPU photo check. Run python -m cuda.guard_assets during setup."""

from functools import lru_cache
from threading import Lock

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import guard_assets as assets


# NanoDet uses contiguous 0-based COCO indices, unlike torchvision's category IDs.
PETS = {"cat": 15, "dog": 16}
PERSON = 0
SIDE = 416
_lock = Lock()  # Both OpenCV models mutate state during inference.


@lru_cache(maxsize=1)
def _models():
    backend, cpu = cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU
    face = cv2.FaceDetectorYN.create(str(assets.verified(assets.FACE)), "",
                                     (320, 320), 0.78, 0.3, 500, backend, cpu)
    objects = cv2.dnn.readNetFromONNX(str(assets.verified(assets.OBJECT)))
    objects.setPreferableBackend(backend)
    objects.setPreferableTarget(cpu)
    return face, objects


@lru_cache(maxsize=1)
def _classifier():
    import torch
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    net = mobilenet_v3_small(weights=None)
    weights = assets.verified(assets.CLASSIFIER)
    net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    return net.eval(), MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()


def _pet_face(patch, label):
    import torch
    net, transform = _classifier()
    with torch.inference_mode():
        probs = net(transform(Image.fromarray(patch)).unsqueeze(0))[0].softmax(0)
        # ImageNet-1K dog breeds and domestic cats, excluding wild species.
        selected = probs[151:269] if label == PETS["dog"] else probs[281:286]
        return selected.sum().item() >= 0.97


def _has_face(face, rgb, label):
    # YuNet detects a limited range of face sizes. Cover close-ups as well as
    # smaller faces behind the pet, without stretching the image.
    h, w = rgb.shape[:2]
    for side in (320, 800):
        scale = side / max(w, h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        frame = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
        face.setInputSize(size)
        _, faces = face.detect(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if faces is None:
            continue
        for hit in faces:
            # YuNet sometimes fires on a dog looking straight at the camera.
            # Only discount a weak hit when the *face itself*, not the rest
            # of the frame, classifies clearly as one pet without a person.
            x, y, fw, fh = hit[:4] / scale
            if label is None or hit[-1] >= 0.91 or min(fw, fh) < 68:
                return True
            patch = rgb[max(0,int(y)):min(h,int(y+fh)), max(0,int(x)):min(w,int(x+fw))]
            if not patch.size:
                return True
            if not _pet_face(patch, label):
                return True
    return False


def _detections(net, rgb):
    # OpenCV Zoo NanoDet Plus 416 expects a black-padded RGB square.
    height, width = rgb.shape[:2]
    scale = SIDE / max(height, width)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (SIDE - w) // 2, (SIDE - h) // 2
    frame = np.zeros((SIDE, SIDE, 3), dtype=np.float32)
    frame[y:y+h, x:x+w] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    frame -= (103.53, 116.28, 123.675)
    frame /= (57.375, 57.12, 58.395)
    net.setInput(cv2.dnn.blobFromImage(frame))
    # Different OpenCV releases order the six ONNX outputs differently.
    heads = {a.shape[-2:]: a.reshape(a.shape[-2:])
             for a in net.forward(net.getUnconnectedOutLayersNames())}
    boxes, scores, labels = [], [], []
    for stride in (8, 16, 32):
        grid = SIDE // stride
        probs = heads[(grid * grid, 80)]
        selected = np.flatnonzero(probs.max(axis=1) >= 0.28)
        if not len(selected):
            continue
        # Each anchor predicts four distributions of distance to each box edge.
        logits = heads[(grid * grid, 32)][selected].reshape(-1, 4, 8)
        dist = np.exp(logits - logits.max(axis=2, keepdims=True))
        offsets = (dist @ np.arange(8, dtype=np.float32)) / dist.sum(axis=2) * stride
        centers = np.column_stack((selected % grid, selected // grid)) * stride + (stride - 1) / 2
        start = np.maximum(centers - offsets[:, :2], 0)
        end = np.minimum(centers + offsets[:, 2:], SIDE)
        boxes.extend(np.column_stack((start, end - start)).tolist())
        scores.extend(probs[selected].max(axis=1).tolist())
        labels.extend(probs[selected].argmax(axis=1).tolist())

    # Suppress competing cat/dog boxes for the same animal, but keep people
    # separate so a person holding the pet cannot be hidden by a larger pet box.
    if any(label == PERSON and score >= 0.50 for label, score in zip(labels, scores)):
        return "human", []
    pet_indices = [i for i, label in enumerate(labels) if label in PETS.values()]
    if not pet_indices:
        return "notpet", []
    keep = cv2.dnn.NMSBoxes([boxes[i] for i in pet_indices],
                            [scores[i] for i in pet_indices], 0.32, 0.32)
    return None, [(labels[pet_indices[i]], scores[pet_indices[i]]) for i in np.ravel(keep)]


def check(image: Image.Image, species: str) -> str:
    """Return the pet-check verdict. Errors never grant permission to generate."""
    if not isinstance(image, Image.Image) or species not in ("cat", "dog"):
        return "error"
    try:
        with _lock:
            face, objects = _models()
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
            reason, pets = _detections(objects, rgb)
            if len(pets) > 1:
                return "multiple"
            if _has_face(face, rgb, pets[0][0] if pets else None):
                return "human"
        if reason:
            return reason
        if not pets or pets[0][1] < 0.37:
            return "notpet"
        return "ok" if pets[0][0] == PETS[species] else "mismatch"
    except Exception:
        return "error"
