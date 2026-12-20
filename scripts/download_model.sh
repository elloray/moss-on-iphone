#!/bin/bash
# Download the pre-exported, iPhone ANE-verified MOSS-Transcribe-Diarize 0.9B Core AI bundle from Hugging Face.
set -euo pipefail

DEST="${1:-./models/moss-transcribe-diarize-0.9b}"
HOST="${HF_ENDPOINT:-https://huggingface.co}"
HOST="${HOST%/}"
REPO_ID="Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE"
BASE="$HOST/$REPO_ID/resolve/main/v1/moss-transcribe-diarize-0.9b"

mkdir -p "$DEST/audio_encoder.aimodel" "$DEST/decoder.aimodel" "$DEST/tokenizer"

FILES=(
    "metadata.json"
    "echo-model.json"
    "LICENSE"
    "SOURCE.txt"
    "embed_tokens.safetensors"
    "audio_encoder.aimodel/main.hash"
    "audio_encoder.aimodel/main.mlirb"
    "audio_encoder.aimodel/metadata.json"
    "decoder.aimodel/main.hash"
    "decoder.aimodel/main.mlirb"
    "decoder.aimodel/metadata.json"
    "tokenizer/tokenizer.json"
    "tokenizer/tokenizer_config.json"
)

echo "Downloading MOSS-Transcribe-Diarize 0.9B Core AI ANE bundle from $HOST/$REPO_ID ..."
for rel in "${FILES[@]}"; do
    echo "  -> $rel"
    curl -fL --progress-bar "$BASE/$rel" -o "$DEST/$rel"
done

# Verify SHA-256 checksums against the bundle manifest when python3 is available.
if command -v python3 >/dev/null 2>&1 && [ -f "$DEST/echo-model.json" ]; then
    python3 - "$DEST" << 'PY'
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1])
manifest = json.loads((root / "echo-model.json").read_text(encoding="utf-8"))
for entry in manifest["files"]:
    p = root / entry["path"]
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    got = h.hexdigest()
    if got != entry["sha256"]:
        raise SystemExit(f"SHA-256 mismatch for {entry['path']}: expected {entry['sha256']}, got {got}")
print(f"Verified {len(manifest['files'])} files (manifest sha256={manifest['sha256'][:16]}...).")
PY
fi

echo "Done! Bundle ready at: $DEST"
