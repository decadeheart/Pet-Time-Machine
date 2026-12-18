#!/usr/bin/env bash
# Run from the unpacked project, even if its path contains spaces.
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if ! command -v python3 >/dev/null; then
    echo "需要 Python 3.12。请在 Ubuntu 24.04 运行 sudo apt update && sudo apt install python3"
    exit 1
fi
exec python3 -I -B -X utf8 tools/local.py "$@"
