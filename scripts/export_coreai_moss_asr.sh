#!/bin/bash
# End-to-end export script for OpenMOSS-Team/MOSS-Transcribe-Diarize (0.9B) -> Apple Core AI ANE v3 bundle.
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
apple_rev="f6657f71417cf52ed68e940e4a237beb56c20f09"
moss_rev="e6d68cdfcddbdad1a7e8454f0cb859cad76e2502"
model="moss-transcribe-diarize-0.9b"

out="${1:-$repo/build/models/$model}"
case "$out" in /*) ;; *) out="$PWD/$out" ;; esac
mkdir -p "$(dirname "$out")"

context="${MOSS_CONTEXT_LENGTH:-2048}"
if [ "$context" != 1024 ] && [ "$context" != 2048 ] && [ "$context" != 4096 ]; then
    echo "Use 1024, 2048 (default), or 4096 for MOSS_CONTEXT_LENGTH." >&2
    exit 2
fi

encoder_bits="${MOSS_ENCODER_BITS:-6}"
encoder_ffn_bits="${MOSS_ENCODER_FFN_BITS:-0}"
encoder_attention="${MOSS_ENCODER_ATTENTION:-key}"
encoder_head_group="${MOSS_ENCODER_HEAD_GROUP:-1}"
backbone_bits="${MOSS_BACKBONE_BITS:-6}"
ffn_bits="${MOSS_FFN_BITS:-4}"
lm_head_bits="${MOSS_LM_HEAD_BITS:-6}"
export_topk="${MOSS_EXPORT_TOPK:-3}"
prefill_max_q="${MOSS_PREFILL_MAX_Q:-128}"
workers="${MOSS_EXPORT_WORKERS:-4}"

apple="${COREAI_MODELS_DIR:-$repo/build/deps/coreai-models-$apple_rev}"
case "$apple" in /*) ;; *) apple="$PWD/$apple" ;; esac
if [ ! -e "$apple" ]; then
    echo "Cloning pinned apple/coreai-models ($apple_rev)..."
    git clone --filter=blob:none --no-checkout https://github.com/apple/coreai-models.git "$apple"
    git -C "$apple" checkout --detach "$apple_rev"
fi
test "$(git -C "$apple" rev-parse HEAD)" = "$apple_rev" || {
    echo "Expected apple/coreai-models at $apple_rev" >&2
    exit 1
}

hf_dir="${MOSS_HF_DIR:-$repo/build/deps/moss-transcribe-diarize-hf}"
case "$hf_dir" in /*) ;; *) hf_dir="$PWD/$hf_dir" ;; esac
if [ ! -f "$hf_dir/config.json" ]; then
    echo "Missing local HF snapshot at $hf_dir." >&2
    echo "Download OpenMOSS-Team/MOSS-Transcribe-Diarize (revision $moss_rev) first, e.g.:" >&2
    echo "  hf download OpenMOSS-Team/MOSS-Transcribe-Diarize --revision $moss_rev --local-dir \"$hf_dir\"" >&2
    exit 2
fi

(
    cd "$apple"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
    export TOKENIZERS_PARALLELISM=false
    export HF_HUB_DISABLE_TELEMETRY=1
    export PYTHONUNBUFFERED=1
    export HF_HUB_OFFLINE=1

    if [ -x "$apple/.venv/bin/python" ]; then
        PATH="$apple/.venv/bin:$PATH" "$apple/.venv/bin/python" -u \
            "$repo/scripts/export_coreai_moss_asr.py" \
            --model-id "$model" \
            --hf-dir "$hf_dir" \
            --coreai-models-dir "$apple" \
            --output-dir "$out" \
            --context "$context" \
            --encoder-bits "$encoder_bits" \
            --encoder-ffn-bits "$encoder_ffn_bits" \
            --encoder-attention "$encoder_attention" \
            --encoder-head-group "$encoder_head_group" \
            --backbone-bits "$backbone_bits" \
            --ffn-bits "$ffn_bits" \
            --lm-head-bits "$lm_head_bits" \
            --export-topk "$export_topk" \
            --prefill-max-q "$prefill_max_q" \
            --workers "$workers"
    else
        env -u VIRTUAL_ENV uv run --frozen --no-dev python -u \
            "$repo/scripts/export_coreai_moss_asr.py" \
            --model-id "$model" \
            --hf-dir "$hf_dir" \
            --coreai-models-dir "$apple" \
            --output-dir "$out" \
            --context "$context" \
            --encoder-bits "$encoder_bits" \
            --encoder-ffn-bits "$encoder_ffn_bits" \
            --encoder-attention "$encoder_attention" \
            --encoder-head-group "$encoder_head_group" \
            --backbone-bits "$backbone_bits" \
            --ffn-bits "$ffn_bits" \
            --lm-head-bits "$lm_head_bits" \
            --export-topk "$export_topk" \
            --prefill-max-q "$prefill_max_q" \
            --workers "$workers"
    fi
)

echo "MOSS Core AI ANE v3 bundle exported to: $out"
