"""Plan bounded motion windows for the local video engine, without GPU imports."""
from dataclasses import dataclass

FPS = 30
DEFAULT_SECONDS = 5
MAX_SECONDS = 300
MAX_MP4_BYTES = 128 * 1024**2
DANCE_FRAMES = 97
CLOSE_FRAMES = 53


def frame_count(seconds):
    if type(seconds) is not int or not 1 <= seconds <= MAX_SECONDS:
        raise ValueError(f"视频时长请填写 1 到 {MAX_SECONDS} 之间的整数秒数。")
    return seconds * FPS


@dataclass(frozen=True)
class Shot:
    start: int
    length: int
    follow: bool = False
    close: bool = False


def timeline(seconds):
    """Keep the five-second cut. Short clips can skip the approach entirely."""
    total = frame_count(seconds)
    close = CLOSE_FRAMES if seconds >= 4 else 0
    dance = total - close
    # A continuation uses one decoded frame as the previous shot's anchor.
    # Share the remainder across windows to avoid a tiny final dance shot.
    capacity = DANCE_FRAMES - 1
    windows = 1 if dance <= DANCE_FRAMES else (dance + capacity - 1) // capacity
    start = 0
    for index in range(windows):
        end = round((index + 1) * dance / windows)
        # Re-anchor alternate pairs to the original pose to limit identity drift.
        yield Shot(start, end - start, follow=bool(index % 2))
        start = end
    if close:
        yield Shot(start, close, close=True)
