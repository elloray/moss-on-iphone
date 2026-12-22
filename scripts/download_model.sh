#!/bin/bash
# Fetch only missing or changed files from the pinned Core AI bundle.
set -euo pipefail

DEST="${1:-./models/moss-transcribe-diarize-0.9b}"
HOST="${HF_ENDPOINT:-https://huggingface.co}"
REPO_ID="Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE"
REVISION="0f48f2e3206803bba8b43e1807e92e72e9ad2f75"
BASE="${HOST%/}/$REPO_ID/resolve/$REVISION/v2/moss-transcribe-diarize-0.9b"

python3 - "$DEST" "$BASE" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(sys.argv[1])
base = sys.argv[2]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(rel, expected):
    dest = root / rel
    if dest.is_file() and digest(dest) == expected:
        print(f"Verified existing {rel}", flush=True)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {rel}", flush=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        part = Path(tmp) / "download"
        subprocess.run(["curl", "-fL", "--retry", "3", "--progress-bar",
                        "-o", str(part), f"{base}/{rel}"], check=True)
        if digest(part) != expected:
            raise SystemExit(f"SHA-256 mismatch for {rel}. Check the download source.")
        part.replace(dest)
    return dest


# Authenticate the manifest before using any of its paths, including on mirrors.
manifest_path = fetch("echo-model.json", "384a0a15ba889addeddcebe8f57764282cdbb4b5450c4a2fba555e182605c7fb")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
fetch("LICENSE", "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e")
fetch("SOURCE.txt", "044838bcb39bfa695c92ea02ee4b3ba08fe26574ea8a7a8e98ef85b849fce7f2")
for entry in manifest["files"]:
    fetch(entry["path"], entry["sha256"])
print(f"Verified {len(manifest['files'])} model files. Bundle ready at {root}")
PY
