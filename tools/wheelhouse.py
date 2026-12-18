"""Resume HTTPS downloads and publish only files matching the pinned SHA-256."""
import hashlib
from http.client import HTTPException
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

# Large models can span many otherwise healthy connections. Give them a new
# retry budget only after advancing beyond the previous high-water mark.
PROGRESS_STEP = 64 * 1024 ** 2


def _https(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError("只支持不含登录信息的 HTTPS 下载地址。")


class _HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _Retry(Exception):
    def __init__(self, reason, *, reset=False):
        super().__init__(reason)
        self.reset = reset


def _verified(path, sha256, size):
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == sha256


def _bounds(response, offset, size):
    """Return write position, exclusive response end and expected whole size."""
    headers = response.headers
    if headers.get("Content-Encoding", "identity").lower() != "identity":
        raise _Retry("服务器返回了压缩数据")
    length = headers.get("Content-Length")
    if length is not None:
        if not re.fullmatch(r"[0-9]{1,20}", length):
            raise _Retry("响应长度无效", reset=True)
        length = int(length)

    span = headers.get("Content-Range")
    if response.status == 200 and span is None:
        # A server ignoring Range sends the whole body. Never append it.
        if size is not None and length is not None and size != length:
            raise _Retry("文件大小与清单不符", reset=True)
        total = length if size is None else size
        return 0, total, total

    match = re.fullmatch(r"bytes ([0-9]{1,20})-([0-9]{1,20})/([0-9]{1,20})", span or "")
    if response.status == 206 and offset and match:
        start, end, total = map(int, match.groups())
        if (offset == start <= end < total and (size is None or size == total)
                and (length is None or length == end - start + 1)):
            return start, end + 1, total
    raise _Retry("续传范围不匹配", reset=True)


def _download(opener, url, part, size, timeout):
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    try:
        response = opener.open(Request(url, headers=headers), timeout=timeout)
    except HTTPError as error:
        error.close()
        raise _Retry(f"HTTP {error.code}", reset=error.code == 416) from None
    except (OSError, HTTPException) as error:
        raise _Retry(f"连接失败（{type(error).__name__}）") from None

    with response:
        position, limit, total = _bounds(response, offset, size)
        last = time.monotonic()
        with part.open("ab" if position else "wb") as output:
            while limit is None or position < limit:
                try:
                    chunk = response.read(256 * 1024)
                except (OSError, HTTPException) as error:
                    raise _Retry(f"传输中断（{type(error).__name__}）") from None
                if not chunk:
                    break
                position += len(chunk)
                if limit is not None and position > limit:
                    raise _Retry("响应超过预期长度", reset=True)
                output.write(chunk)
                if time.monotonic() - last >= 10:
                    percent = f"（{position / total:.1%}）" if total else ""
                    print(f"{part.stem} 已下载 {position / 1024 ** 2:.1f} MiB{percent}", flush=True)
                    last = time.monotonic()
    if total is not None and position < total:
        raise _Retry("下载未完成")


def fetch(url, path, sha256, size=None, *, attempts=6, timeout=90) -> Path:
    """Fetch a pinned file, preserving partial progress across installer runs."""
    _https(url)
    if not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
        raise ValueError("请提供完整的 SHA-256 校验值。")
    if attempts < 1 or timeout <= 0 or (size is not None and size < 0):
        raise ValueError("下载次数、超时或文件大小无效。")
    sha256 = sha256.lower()
    path = Path(path)
    if _verified(path, sha256, size):
        return path
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    if part.is_symlink():
        raise OSError("下载临时文件不能是符号链接。")
    if _verified(part, sha256, size):
        return part.replace(path)
    if size is not None and part.exists() and part.stat().st_size >= size:
        part.unlink()

    opener = build_opener(_HTTPSRedirect())
    high_water = part.stat().st_size if part.exists() else 0
    attempt = 0
    while attempt < attempts:
        attempt += 1
        try:
            _download(opener, url, part, size, timeout)
            if not _verified(part, sha256, size):
                raise _Retry("SHA-256 校验失败", reset=True)
            return part.replace(path)
        except _Retry as error:
            if error.reset:
                part.unlink(missing_ok=True)
            reason = str(error)
        saved = part.stat().st_size if part.exists() else 0
        if attempts > 1 and saved >= high_water + PROGRESS_STEP:
            high_water = saved
            attempt = 1
        if attempt < attempts:
            delay = min(2 ** (attempt - 1), 8)
            print(f"{path.name} {reason}，已保存 {saved / 1024 ** 2:.1f} MiB，"
                  f"{delay} 秒后重试（{attempt + 1}/{attempts}）。", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"{path.name} 下载失败（{reason}）。请检查网络后重新运行安装，"
                       "已校验的文件会直接复用，未完成的文件会尝试续传。")
