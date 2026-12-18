"""User-owned model directories shared by setup and local inference."""
import os
from pathlib import Path

MODELS = Path(os.getenv("PET_MODELS", "~/.local/share/pet-time-machine/models")).expanduser()
KLEIN = MODELS / "klein"
VIDEO = Path(os.getenv("PET_VIDEO_MODELS", MODELS / "video")).expanduser()
GUARD = Path(os.getenv("PET_GUARD_DIR", MODELS / "guard")).expanduser()
