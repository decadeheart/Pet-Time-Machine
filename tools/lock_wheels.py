"""Shared lock parser and developer CLI to refresh wheels.json from PyPI metadata.

Run python3 -B tools/lock_wheels.py after updating either requirements file.
The existing SHA-256 pins are authoritative; never select a wheel by name alone.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tools" / "wheels.json"


def pins(lock="requirements.txt"):
    result = {}
    if lock not in ("requirements-demo.txt", "requirements.txt"):
        raise ValueError("Unknown dependency lock")
    files = ["requirements-demo.txt"]
    if lock == "requirements.txt":
        files.append(lock)
    for file in files:
        for number, line in enumerate((ROOT / file).read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#") or line == "-r requirements-demo.txt":
                continue
            # The first pinned hash is the preferred build for our target.
            match = re.fullmatch(r"([\w.-]+==[\w.+-]+)\s+--hash=sha256:([0-9a-f]{64})"
                                 r"(?:\s+--hash=sha256:[0-9a-f]{64})*", line, re.ASCII)
            if not match:
                raise ValueError(f"Unsupported lock entry in {file}, line {number}")
            key, digest = match.groups()
            if key in result:
                raise ValueError(f"Duplicate pin: {key}")
            result[key] = digest
    if not result:
        raise ValueError("No wheel pins found")
    return result


def filename(key, url, size):
    if (not isinstance(url, str) or not re.fullmatch(
            r"https://files\.pythonhosted\.org/packages/[0-9a-f/]+/[\w.+-]+\.whl", url, re.ASCII)
            or type(size) is not int or size <= 0):
        raise ValueError(f"Unexpected PyPI file information for {key}")
    return url.rsplit("/", 1)[1]


def lookup(item):
    key, digest = item
    name, version = key.split("==")
    endpoint = f"https://pypi.org/pypi/{name}/{version}/json"
    for attempt in range(4):
        try:
            with urlopen(endpoint, timeout=20) as response:
                files = json.load(response)["urls"]
            break
        except (OSError, json.JSONDecodeError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    matches = [f for f in files if f["packagetype"] == "bdist_wheel"
               and f["digests"]["sha256"] == digest]
    if len(matches) != 1:
        raise ValueError(f"Expected one wheel matching the pinned SHA-256 for {key}")
    wheel = matches[0]
    url, size = wheel["url"], wheel["size"]
    if filename(key, url, size) != wheel["filename"]:
        raise ValueError(f"Unexpected PyPI file information for {key}")
    return key, {"url": url, "size": size}


def main():
    locked = pins()
    with ThreadPoolExecutor(max_workers=6) as pool:
        entries = dict(pool.map(lookup, locked.items()))
    MANIFEST.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Locked {len(entries)} wheels in {MANIFEST.name}")


if __name__ == "__main__":
    main()
