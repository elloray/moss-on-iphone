<div align="center">

# MOSS on iPhone

**100%-ANE on-device speech transcription & multi-speaker diarization for iPhone and Apple silicon.**

Swift Package (`MossCoreAI`) · macOS CLI (`moss-cli`) · Reproducible Core AI Exporter

**English** · [简体中文](README_ZH.md)

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2563eb.svg" alt="License: Apache-2.0" height="20" /></a>
  <a href="Package.swift"><img src="https://img.shields.io/badge/Swift-6%20%7C%20iOS%2027%2B%20%7C%20macOS%2027%2B-ea580c.svg" alt="Swift 6 | iOS 27+ | macOS 27+" height="20" /></a>
  <a href="#model-bundle-architecture"><img src="https://img.shields.io/badge/Core%20AI-100%25%20ANE%20Fused-7c3aed.svg" alt="Core AI: 100% ANE Fused" height="20" /></a>
  <a href="https://huggingface.co/Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE"><img src="https://img.shields.io/badge/Bundle-769.3%20MiB%20(v3)-0284c7.svg" alt="Bundle: 769.3 MiB (v3)" height="20" /></a>
  <a href="#benchmarks--device-verification"><img src="https://img.shields.io/badge/iPhone%2018%20Pro-8.2%C3%97%20RT%20(RTF%200.122)-16a34a.svg" alt="iPhone 18 Pro: 8.2x RT" height="20" /></a>
</p>

[Why MOSS on iPhone](#why-moss-on-iphone) · [Benchmarks](#benchmarks--device-verification) · [Quick Start](#quick-start) · [Architecture](#model-bundle-architecture) · [Engineering Notes](#engineering-notes)

</div>

---

## Why MOSS on iPhone

Running end-to-end diarized speech recognition on mobile usually forces an awkward compromise: uploading private audio to cloud APIs, stitching together brittle multi-model pipelines (ASR + VAD + external clustering), or exporting naïve Core AI graphs that collapse under ANE FP16 arithmetic, stall during iOS background CPU/GPU throttling, and exceed background memory limits.

**MOSS on iPhone** packages [`OpenMOSS-Team/MOSS-Transcribe-Diarize` (0.9B)](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) into a **single `769.3 MiB` offline Core AI v3 bundle** (134 MiB smaller than v1 with 100% character-identical output), paired with a production Swift runtime (`MossCoreAI`), macOS CLI (`moss-cli`), and reproducible exporter engineered specifically for Apple Neural Engine execution.

- **Per-head `key` bidirectional encoder (`v3`, zero accuracy loss)** — Replaces the encoder's monolithic attention graph with per-head `K^T Q` bidirectional SDPA and a single shared `K` transpose (`scripts/echo_encoder_attention.py`). Cuts warm ANE encoder latency by **`-32.6%`** (`234.6 → 158.1 ms`), cuts iPhone `h19p` offline compilation time by **`-27.3%`** (`140.3 → 102.0 s`), and cuts 83-clip E2E latency by **`-6.35%`** vs `v2` with **`cos = 1.000000`** byte-identical encoder embeddings.
- **100%-ANE split-prefill + fused decode + native Top-K 3** — Splits backbone-only prefill (`prefill_2048_{8,16,64,128}`, skipping redundant 151k-vocab `lm_head` sweeps on non-final chunks) from single-call fused decode (`extend_2048_8`), fusing in-graph pure-FP16 `causal_mask`, 28-layer `SafeFTZMaxAbsRMSNorm`, stateful KV cache, active-slot selection, 6-bit single-row `lm_head`, two-stage pure-FP16 argmax (`1187 × 128`), and FP16-safe Top-3 acoustic alternatives (`next_token_topk`, 18 bytes) into one `mps.fullyPlacedOnANE` + `mps.noGPUActivity` region.
- **Selective mixed-precision compression (`-134 MiB` vs v1)** — Pairs a 6-bit (`g = 16`) Whisper-medium audio encoder (`229.1 MiB`, `-79.1 MiB`) with a selective mixed-precision decoder (`380.7 MiB`, `-54.8 MiB`: 6-bit attention, edge layers, and `lm_head` + 4-bit middle-layer FFNs), keeping 100% speaker-switch and transcript parity while shrinking both download and ANE memory bandwidth.
- **Apple ANE FP16 FTZ stability (`SafeFTZMaxAbsRMSNorm`)** — Resolves ANE subnormal flush-to-zero underflow on MOSS's `<|im_start|>` attention sink (`|x| = 34,479.5`), eliminating the zero-output / repetitive-digit collapse observed with stock `MaxAbsRMSNorm` on physical iPhones.
- **Staggered encoder/decoder loading (`--staggered`)** — `MossLoadOptions(staggeredComponents: true)` encodes all windows with only the `229.1 MiB` audio encoder resident, releases it, and loads only the `380.7 MiB` decoder. Cuts peak RAM by **`~350–450 MiB`** with zero accuracy loss for tight iOS background budgets.
- **Native cross-chunk speaker continuity (`MossSuffixAnchorBridge`)** — Appends short trailing speaker reference clips (`1.8s` lead silence + `≤2.5s` anchors) inside MOSS's single `2048`-token window so `[S01]` / `[S02]` IDs stay linked across consecutive chunks with zero timestamp shift, zero anchor-text leakage, and no external voiceprint model required.
- **Production Swift runtime & standalone frontend** — AMX `cblas_sgemm` + `vImage` FP16 80-mel frontend, bounded-RAM POSIX `pread` + `SIMD8` int8 embeddings (`~304 KiB` resident scales, zero per-token heap allocation), process-cached typed `Decodable` `MossTokenizer` (~2× faster cold parse) with O(1) incremental UTF-8 streaming decode, zero-regex streaming state-machine parser, token-cycle & incremental loop guards, quiet-boundary window splitting, and overlapping-speech preservation. Everything outside `MossCoreAIEngine` runs standalone on **iOS 17+ / macOS 14+** with no `CoreAI` dependency.

| | Cloud Diarized ASR | Naïve Core AI Export | **MOSS on iPhone (v3)** |
| :--- | :--- | :--- | :--- |
| **Privacy & Availability** | Audio uploaded; network dependent | Offline | **100% offline**, single `769.3 MiB` bundle |
| **ANE Execution & Background Speed** | Remote server | Decoupled `extend` + `lm_head` + 304 KB logits readback + CPU argmax (throttled in iOS BG) | **Per-head `key` encoder + Split-Prefill + 100%-ANE fused decode** + 18-byte Top-K 3 (`8.2×+` realtime on iPhone 18 Pro) |
| **FP16 Hardware Stability** | N/A | Collapses on `<\|im_start\|>` (`1/34480 < 2⁻¹⁴` FTZ) | **`SafeFTZMaxAbsRMSNorm`** across full FP16 range (`\|x\| ≤ 65,504`) |
| **Memory Budget (`2048` ctx)** | Remote | Encoder + decoder permanently co-resident | **Mixed 6/4-bit + Staggered (`--staggered`) + `pread` embeddings** (`~304 KiB` resident scales) |
| **Cross-Chunk Speaker IDs** | Whole-file job required | Window-local IDs swap every chunk | **Built-in `MossSuffixAnchorBridge`** links speakers natively with 0 timestamp shift |

---

## Benchmarks & Device Verification

Evaluated on a physical **iPhone 18 Pro (`h19p`, iOS 27.3)** across a 24-hour continuous sweep of **278 real-world Apple Watch recordings (110 minutes of audio)**, plus offline `coreai-build` ANE placement verification.

| Metric / Verification Item | Result |
| :--- | :--- |
| **End-to-End Live iPhone 18 Pro ANE Speed** | Avg **`RTF = 0.122` (~8.2× realtime)** · `p50 = 0.122` · `p90 = 0.192` · `p99 = 0.288` · `max = 0.309` |
| **Stability (278 Real Recordings / 110 min)** | **0 errors / crashes / OOM**, **0 digit-echo or repetition collapses** |
| **Warm ANE Cache Reload (`AIModelCache.default`)** | **`261–358 ms`** |
| **Memory Footprint (Standard / Staggered)** | Standard: `~1.16 GiB` warm resident · `1,881 MiB` active median · `2,333 MiB` peak (`mmap` embeddings `< 3 MiB`) · Staggered (`--staggered`): **`~350–450 MiB` lower peak RAM** |
| **`audio_encoder.aimodel` ANE vs CPU Parity** | `212–324 ms` per 30s chunk · **`cosine similarity = 0.9988`** |
| **`audio_encoder.h19p.aimodelc` (v3, `coreai-build`)** | **PASS** — `229.1 MiB` (`UInt6` `g = 16` + per-head `key` SDPA; compiled `256.3 MiB` in **`102.0 s`, `-27.3%` vs v2**; 100% ANE `mps.fullyPlacedOnANE` + `mps.noGPUActivity`, `0 metallib`) |
| **`decoder.h19p.aimodelc` (v3, `coreai-build`)** | **PASS** — `380.7 MiB` (mixed `UInt6` attn/edge + `UInt4` middle FFN; compiled `442.1 MiB` in `104.8 s`), **5/5 entrypoints 100% ANE** (`prefill_2048_{8,16,64,128}` + fused `extend_2048_8` with Top-K 3), `SafeFTZMaxAbsRMSNorm` |
| **v3 vs v2 Controlled ANE A/B (83 Clips + 50s Dialogues)** | Warm encoder **`158.1 ms` vs `234.6 ms` (`-32.6%`)** · 83-clip E2E **`-6.35%`** (`RTF 0.1216 → 0.1138`) · **`cos = 1.000000`** byte-identical encoder output · **83/83 exact text/speaker/timestamp parity** (`EN WER 2.59%`, `0.000 s` drift) |
| **Swift 80-Mel & Tokenizer Parity** | `maxAbsErr = 0.000381` (within Float16 ULP) · **`482/482`** exact prompt token match vs HF `MossTranscribeDiarizeProcessor` |

---

## Reference Integration (Echo)

`MossCoreAI` powers on-device transcription and speaker diarization inside Echo, supplying speaker-attributed segments and audio timestamps for synced waveform playback and grounded summaries (screenshots use synthetic demo data).

<table>
  <tr>
    <td align="center"><img src="docs/assets/echo-home.png" width="210" alt="Echo Rewind Dial and Daily Timeline"/><br/><sub><b>Rewind Dial & Timeline</b><br/>Watch buffer & daily feed</sub></td>
    <td align="center"><img src="docs/assets/echo-diarized-transcript.png" width="210" alt="Multi-Speaker Diarized Transcript"/><br/><sub><b>Diarized Transcript</b><br/>Speaker IDs & exact timestamps</sub></td>
    <td align="center"><img src="docs/assets/echo-synced-playback.png" width="210" alt="Synced Waveform Playback"/><br/><sub><b>Audio-Timed Playback</b><br/>Live waveform & synced highlight</sub></td>
    <td align="center"><img src="docs/assets/echo-summary.png" width="210" alt="Key Moments and Grounded Summary"/><br/><sub><b>Key Moments & Summary</b><br/>Timestamped jump links & quotes</sub></td>
  </tr>
</table>

---

## Model Bundle Architecture

Exported from [`OpenMOSS-Team/MOSS-Transcribe-Diarize`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) (`e6d68cdfcddbdad1a7e8454f0cb859cad76e2502`, Apache-2.0) using pinned [`apple/coreai-models`](https://github.com/apple/coreai-models) (`f6657f71417cf52ed68e940e4a237beb56c20f09`) and `coreai-torch 0.4.3`. The 10 v3 bundle files total **`769.3 MiB`** (`806,667,177` bytes; `v1/` and `v2/` remain preserved on Hugging Face for legacy installs) with **`2048`-token context** (~55–60s per window; exporter also supports `1024` / `4096`):

1. **`audio_encoder.aimodel` (`229.1 MiB`, 6-bit `g = 16` Grouped KMeans + Per-Head `key` Bidirectional SDPA)**
   - 24-layer Whisper-medium encoder (`d_model = 1024`, 16 heads) + 2-layer stride-2 Conv frontend + 4× temporal merge MLP adapter (`4096 → 2048 → 1024`), rewritten in ANE-native `BC1S` layout (`Conv2d` + `SafeMaxAbsLayerNorm` + per-head `key`-layout `BidirectionalSDPA` with single shared `K` transpose). Cuts warm ANE encoder latency **-32.6%** and `h19p` compile time **-27.3%** with `cos = 1.000000` byte-exact parity.
   - Fixed 30s chunk input (`mel_features: [1, 80, 1, 3000]` FP16 → `audio_embeds: [1, 375, 1, 1024]` FP16).
   - Standard **80-bin Whisper log-mel frontend** accelerated via AMX `cblas_sgemm` + `vImageConvert_PlanarFtoPlanar16F` (`16 kHz`, `n_fft = 400`, `hop_length = 160`, Slaney mel scale, periodic Hann window, reflect padding; right-pad PCM to `480,000` samples *before* STFT & log10 normalization). Valid tokens per chunk: `((num_samples - 1) // 1280) + 1`.
2. **`decoder.aimodel` (`380.7 MiB`, selective mixed 6-bit attn/edge + 4-bit middle FFN)**
   - 28-layer `Qwen3-0.6B` transformer backbone (`hidden = 1024`, GQA 16Q / 8KV, `ctx = 2048`) with `SafeFTZMaxAbsRMSNorm`; attention projections, edge layers `0, 1, 26, 27`, and `lm_head` stay at 6-bit while middle-layer FFNs (`2..25`) use 4-bit `g = 8` palettization.
   - **Split-Prefill + Fused 100%-ANE entrypoints (`prefill_2048_{8,16,64,128}` + `extend_2048_8`)**: non-final prompt chunks run backbone-only `prefill` (skipping redundant 151,936-vocab `lm_head` sweeps), while the final chunk and decode loop run fused `extend_2048_8` with in-graph pure-FP16 `causal_mask`, stateful `interleave=8` KV cache, active-slot selection, 6-bit single-row `lm_head`, exact two-stage pure-FP16 argmax (`1187 × 128`), and optional FP16-safe Top-3 acoustic candidates (`next_token_topk`, 18 bytes). Swift runtime auto-detects v2/v3 split-prefill/Top-K and remains 100% backward-compatible with v1 `extend_2048_{8,16,64}` and legacy decoupled bundles.
3. **`embed_tokens.safetensors` (`148.7 MiB`, per-row symmetric int8 + FP16 scale)**
   - Bounded-RAM row-wise POSIX `pread` + `SIMD8` lookup on CPU (`~304 KiB` resident scales, zero per-token heap allocation).
4. **`tokenizer/` (`10.9 MiB`)**
   - Embedded Hugging Face `tokenizer.json` + `tokenizer_config.json` with fast typed `Decodable` parsing for offline Byte-Level BPE (`<|audio_start|> = 151669`, `<|audio_end|> = 151670`, `<|audio_pad|> = 151671`).

---

## Prompt & Output Format

The upstream model supports 50+ languages, multi-speaker diarization (`[S01]`, `[S02]`, …), overlapping timestamps (crosstalk), and 5-second numeric time anchors (`12.5 tok/s`). Built-in instructions ([`MossTranscriptStreamParser.swift`](Sources/MossCoreAI/MossTranscriptStreamParser.swift)) are provided in Chinese (default) and English (`--en` / `MossTranscribeOptions(preferChinesePrompt: false)`). Switching the instruction language does not restrict spoken language or request translation.

### English prompt (`--en`)

```text
Transcribe the audio. For each segment, start with the timestamp and speaker ID ([S01], [S02], [S03], ...), then the spoken text, and end with the segment timestamp.
```

### Chinese prompt (default)

```text
请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。
```

### Raw output format

Each turn follows `[start][speaker]text[end]` (seconds, overlapping timestamps preserved). Speaker labels are local to a single window unless linked via `MossSuffixAnchorBridge` or external voiceprint clustering:

```text
[0.06][S01] Where should we meet on Saturday morning?[1.92][2.62][S02] Meet me at the lighthouse at six thirty. I will bring the camera.[6.36]
```

<details>
<summary>Cross-language prompt note (Chinese audio with <code>--en</code>)</summary>

On a synthetic Mandarin clip, both Chinese and English prompts emitted Chinese transcripts (`[0.00][S01]周六的拍摄，在哪里集合？[2.52][3.17][S02]早上六点半，在东塔下见，我会在赏象街。[7.11]`). Proper nouns and domain terms may still require downstream correction.

</details>

---

## Quick Start

### 1. Download verified weights

Inference requires Xcode with the Core AI SDK and either an iPhone running **iOS 27+** or an Apple silicon Mac running **macOS 27+**. Without weights, clone and run `swift test` to exercise the parser, 80-mel frontend, tokenizer, sanitizer, and suffix anchor bridge directly on **macOS 14+ / iOS 17+**.

```bash
git clone https://github.com/elloray/moss-on-iphone.git
cd moss-on-iphone
./scripts/download_model.sh
```

Downloads the pinned [v3 Per-Head Key Encoder + Split-Prefill + Top-K bundle on Hugging Face](https://huggingface.co/Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE/tree/107bdb2845d7c63a6210ad5f0f3601d7a57a0a3c/v3/moss-transcribe-diarize-0.9b) (`769.3 MiB`) and verifies SHA-256 checksums for both the manifest and every file (`HF_ENDPOINT=https://hf-mirror.com` is supported for China mirrors; `v1/` and `v2/` remain preserved on Hugging Face for older installs). To upgrade an existing bundle in place, update `MossCoreAI` first and run `./scripts/download_model.sh /path/to/existing/bundle` — unchanged files (`decoder.aimodel`, `embed_tokens.safetensors`, `tokenizer/` when upgrading from `v2 → v3`) are reused automatically.

### 2. Run on macOS CLI (`moss-cli`)

The first run compiles and caches the ANE bytecode (~2–3 minutes); subsequent runs hit `AIModelCache.default` in `261–358 ms`. The `[ready]` line confirms `fused=true`, `splitPrefill=true`, `topK=true`, and `staggered=true|false`:

```bash
# Standard mode (dual resident) with native ANE Top-K low-confidence candidates
swift run -c release moss-cli --model ./models/moss-transcribe-diarize-0.9b --topk dialogue.wav

# Low-memory staggered mode (~350–450 MiB lower peak RAM, zero accuracy loss)
swift run -c release moss-cli --model ./models/moss-transcribe-diarize-0.9b --staggered --en --raw dialogue.wav
```

Formatted output:

```text
[000.06-001.92][S01] Where should we meet on Saturday morning?
[002.62-006.36][S02] Meet me at the lighthouse at six thirty. I will bring the camera.
```

### 3. Integrate `MossCoreAI` into iOS 27+ / macOS 27+

<details>
<summary>Swift Package Manager / XcodeGen / Package.swift setup</summary>

- **Xcode**: **File → Add Package Dependencies…** → `https://github.com/elloray/moss-on-iphone.git` → add product `MossCoreAI` (compile Release/benchmarks with `-O`).
- **XcodeGen (`project.yml`)**:
  ```yaml
  packages:
    MossCoreAI:
      url: https://github.com/elloray/moss-on-iphone.git
      from: "1.0.0"
  targets:
    YourApp:
      dependencies:
        - package: MossCoreAI
          product: MossCoreAI
  ```
- **`Package.swift`**:
  ```swift
  dependencies: [
      .package(url: "https://github.com/elloray/moss-on-iphone.git", from: "1.0.0")
  ],
  targets: [
      .target(name: "YourTarget", dependencies: [
          .product(name: "MossCoreAI", package: "moss-on-iphone")
      ])
  ]
  ```

</details>

#### Recommended iOS Production Integration Pattern

1. Store verified weights under `URL.applicationSupportDirectory` (excluded from iCloud backups) or a shared App Group directory.
2. Reuse one `MossCoreAIEngine` instance for sequential transcription. In background tasks, pass `MossLoadOptions(allowCompile: false, staggeredComponents: true)` to skip cold compiles and cut peak RAM by `~350–450 MiB`, then release the engine when idle.
3. For multi-chunk conversations, pass short (`1.4–2.5s`) non-overlapping clips of earlier speakers via `MossTranscribeOptions(speakerAnchors:reservedSpeakerIDs:)` so MOSS keeps `[S01]` / `[S02]` consistent natively across chunks.

```swift
import Foundation
import MossCoreAI

#if canImport(CoreAI)
@available(iOS 27.0, macOS 27.0, *)
@MainActor
final class SpeechService {
    private var engine: MossCoreAIEngine?

    func transcribe(
        fileURL: URL,
        modelDir: URL,
        inBackground: Bool = false,
        priorAnchors: [MossSpeakerAnchor] = [],
        knownSpeakerIDs: Set<Int> = []
    ) async throws -> MossTranscriptionResult {
        if engine == nil {
            let loadOpts = MossLoadOptions(
                allowCompile: !inBackground,
                staggeredComponents: inBackground
            )
            engine = try await MossCoreAIEngine.load(from: modelDir, options: loadOpts) { stage in
                print("[MOSS] \(stage)") // Drive first-run specialization progress UI
            }
        }
        let opts = MossTranscribeOptions(
            speakerAnchors: priorAnchors,
            reservedSpeakerIDs: knownSpeakerIDs
        )
        return try await engine!.transcribe(audioFileURL: fileURL, options: opts)
    }

    /// Reclaims resident ANE memory; next reload hits AIModelCache.default in ~260–360 ms.
    func unloadWhenIdle() {
        engine = nil
    }
}
#endif
```

### 4. Standalone Parser, Suffix Anchor Bridge & Guardrails (iOS 17+ / macOS 14+)

`MossTranscriptStreamParser`, `MossTranscriptAdapter`, `MossSuffixAnchorBridge`, `MossWhisperMel`, `MossTokenizer`, and `MossTextSanitizer` have **no `CoreAI` dependency**:

```swift
import MossCoreAI

var parser = MossTranscriptStreamParser()
var loopGuard = MossTranscriptAdapter.StreamingLoopGuard()

for tokenDelta in stream {
    if loopGuard.feed(tokenDelta) {
        break // Early stop on repetition, numeric echo, or dense empty-tag loop
    }
    for segment in parser.feed(tokenDelta) {
        print("[\(segment.start)-\(segment.end)][\(segment.speaker)] \(segment.text)")
    }
}
let tail = parser.finish(fallbackEndTime: audioDuration)
```

---

## Engineering Notes

<details>
<summary><strong>1. Apple ANE FP16 FTZ Collapse &amp; <code>SafeFTZMaxAbsRMSNorm</code></strong></summary>

When converting `MOSS-Transcribe-Diarize` using stock `MaxAbsRMSNorm(floor="add")` from `apple/coreai-models`, the model passes PyTorch & CPU checks cleanly but **collapses into zeros or repetitive numeric strings (`"232223223"`, `"123456789312"`) on physical iPhone ANE**.

**Root Cause**
1. In MOSS 0.9B, the `<|im_start|>` attention-sink token reaches **`|x| = 34,479.5`** at Layer 2 (`> 16,384`).
2. Stock `MaxAbsRMSNorm` computes `m = amax(|x|) + 1e-4 ≈ 34,480` and divides via `rcp(m) = 2.90e-5`.
3. Because `2.90e-5` falls below FP16 min-normal (`2⁻¹⁴ = 6.1035e-5`), **Apple ANE flushes FP16 subnormals to zero (FTZ)**, turning `rcp(m)` into `0.0` and zeroing out `<|im_start|>` from Layer 3 through final norm.

**Fix (`SafeFTZMaxAbsRMSNorm` & `SafeMaxAbsLayerNorm`)**
Scale `amax(|x|)` by **`0.0625` (`1/16`)** with an additive floor (also avoiding `torch.clamp` which triggers iOS `h19p` `ANECCompileOffline` failures):

```python
scale = torch.tensor(0.0625, dtype=x.dtype, device=x.device)
m = x.abs().amax(dim=1, keepdim=True) * scale + eps  # m in [1e-4, 4094]
x_scaled = x / m                                     # 1/m >= 2.44e-4 (>= 4x above FP16 min-normal)
# |x_scaled| <= 16 -> x_scaled^2 <= 256 (each square fits in FP16)
```

This keeps `1/m` ≥ 4× above FP16 min-normal across the full FP16 dynamic range (`|x| ≤ 65,504`) while keeping `(x/m)² ≤ 256`.

</details>

<details>
<summary><strong>2. 100%-ANE Per-Head Encoder Attention, Split-Prefill, Fused Top-K Decode &amp; Selective 6/4-bit Compression</strong></summary>

- **Per-Head `key` Bidirectional Encoder (`v3`)**: Splitting the 16-head Whisper encoder attention into per-head `K^T Q` matmuls with a single shared `K` transpose (`scripts/echo_encoder_attention.py`) matches Apple ANE SRAM tiling much better than a monolithic reshaped SDPA — cutting warm ANE encoder runtime **-32.6%** (`234.6 → 158.1 ms`), offline `h19p` compile time **-27.3%** (`140.3 → 102.0 s`), and 83-clip E2E latency **-6.35%** vs `v2` with `cos = 1.000000` byte-identical outputs.
- **Why 100%-ANE Split-Prefill + Fused Top-K Decode Matters on iOS**: Decoupled Core AI LLM exports run `extend` on ANE, copy hidden states back, run a separate `lm_head` call, read back `304 KB` of FP16 logits (`151,936` vocab), and scan argmax on CPU. Under iOS background wakes or thermal throttling, CPU-side argmax and mask fills bottleneck decode. Splitting non-final prompt chunks into backbone-only `prefill_2048_{8,16,64,128}` entrypoints (skipping redundant 151k-vocab `lm_head` sweeps; `prefill_256` was benchmarked and rejected due to +105–133 ms slower 50s latency and +35.6% `h19p` compile time) while keeping the final chunk and decode loop inside a single `extend_2048_8` ANE region (`mps.fullyPlacedOnANE` + `mps.noGPUActivity`) returns a 4-byte `[best_block, best_inner]` argmax pair plus an 18-byte `next_token_topk` FP16 Top-3 candidate tensor with bit-exact 28-layer parity.
- **Why Selective Mixed Precision (6-bit attn/edge + 4-bit middle FFN) + Staggered Loading (`--staggered`) Beats Uniform 4-bit**:
  - In controlled Mac A/B tests, uniform 4-bit decoder KMeans palettization shrank `decoder.aimodel` to `326.5 MiB` (`100%-ANE PASS`), but **dropped speaker switch `[S02]`** on English multi-speaker dialogue; similarly, 4-bit encoder middle FFNs (`layers 2..21`, `-40 MiB`) softened speaker timbre cohesion (1/83 false split + over-segmentation on 50s English audio).
  - Keeping the Whisper encoder at **6-bit `g = 16`** (`229.1 MiB`) and all decoder attention projections, edge layers `0, 1, 26, 27`, and `lm_head` at **6-bit** while compressing only middle-layer decoder FFNs (`2..25`) to **4-bit `g = 8`** (`380.7 MiB`) cuts `134 MiB` total with **100% character-identical transcripts and speaker switches**. Combined with `MossLoadOptions(staggeredComponents: true)` (`--staggered`), peak RAM drops by another **`~350–450 MiB`**.

</details>

<details>
<summary><strong>3. Native Cross-Chunk Diarization: Suffix Audio Anchor Bridge (<code>MossSuffixAnchorBridge</code>)</strong></summary>

Because MOSS speaker labels (`[S01]`, `[S02]`, …) are local to each window, consecutive 30–45s chunks often swap speaker IDs when the second speaker opens the next chunk.

**How it works (`MossSuffixAnchorBridge`)**
1. Extract up to 3 clean, non-overlapping `1.4–2.5s` snippets of canonical speakers from prior chunks (`MossTranscriptAdapter.nonOverlappingSpeakerSpans(from:)`).
2. Append them **after** the new audio inside MOSS's single `2048`-token window (`≤ 58.0s` total) with a **`1.8s` lead silence** and **`1.0s` inter-anchor silence**:
   ```text
   [ new_audio (0 .. D) ] + [ 1.8s silence ] + [ Anchor S01 (≤2.5s) ] + [ 1.0s silence ] + [ Anchor S02 (≤2.5s) ]
   ```
   Anchors are gently RMS-matched to `new_audio` (with 10 ms fade-in/out) so Whisper's chunk-wide log-mel dynamic range never crushes quieter anchors.
3. After MOSS decodes the combined window, `MossSuffixAnchorBridge.resolve(...)` matches suffix segments to placed anchor intervals via exact 1-to-1 maximum-overlap bipartite assignment, strips all anchor segments, remaps matched content speakers directly to their canonical IDs, and assigns any brand-new speaker a fresh ID above `reservedSpeakerIDs`.

**Why Suffix beats Prefix**
- Prefix anchors with short gaps (`0.7s`) can merge into the start of `new_audio` when both belong to the same speaker, risking text loss or anchor-text leakage.
- Trailing suffix anchors with a `1.8s` lead gap keep `new_audio` timestamps (`0 .. D`) **100% unshifted** and cleanly separate even worst-case same-speaker boundaries. Built-in guards automatically fall back to an unanchored retry if any segment straddles the boundary or omits timestamps, prevent anchor text from leaking on silent input, and refuse to lock ambiguous labels if MOSS collapses two distinct anchors into one speaker.

</details>

<details>
<summary><strong>4. Prompt &amp; Hotword Advisory: Keep the Canonical Instruction Unmodified</strong></summary>

- Although the upstream model accepts prompt hotwords, appending custom hotword lists (e.g. `热词提示：...`) to the quantized 0.9B decoder can trigger fabricated sentences around those hotwords on low-SNR or background-noise clips.
- Keep the canonical instruction unmodified (`MossCoreAIEngine` default) and apply domain glossaries / proper-noun corrections in downstream post-processing or summarization.

</details>

<details>
<summary><strong>5. Runtime Safeguards &amp; Long-Audio Windowing</strong></summary>

- **Build with `-O` (`Release`)** for benchmarks and deployment (especially when evaluating legacy non-fused bundles that run CPU argmax over 151,936 logits).
- **First-Run Cold Specialization**: Core AI specializes `.aimodel` into hardware ANE bytecode once (~2–3 min; decoder is specialized before loading the encoder to minimize peak RAM on 8 GB devices) and persists it in `AIModelCache.default`. Subsequent reloads take `261–358 ms`.
- **Decode Guardrails**:
  - Duration-scaled token budget (`min(1152, max(128, ceil(seconds * 28)))` for `ctx = 2048`) caps runaway decoding on short noise clips.
  - `MossTextSanitizer.degenerateCycleTrimCount` catches repeating token cycles of period `1...24`.
  - `MossTranscriptAdapter.StreamingLoopGuard` stops repeated utterances (`≥ 4`), pure numeric anchor echoes (`≥ 3`), and dense empty-tag loops (`≥ 4` with `gap ≤ 1.0s`), while tolerating up to 7 sparse non-contiguous empty segments (e.g. coughs).
  - `MossTranscriptAdapter.sanitizeSegments` removes acoustic tags (`[笑声]`, `[Laughter]`, `[coughs]`, `(cough)`), punctuation-only fragments, embedded numeric echoes (`"2530"`), and rare refusal templates.
- **Long Audio (`> 60.5s`)**: Split at quiet boundaries (`56s–60.5s` for `ctx = 2048`) with disjoint per-window speaker labels (`S01/S02` in Window 1, `S03/S04` in Window 2) so unrelated speakers never blindly merge; consolidate across windows via `MossSuffixAnchorBridge` or external voiceprint clustering (e.g. CAM++ using `MossTranscriptAdapter.nonOverlappingSpeakerSpans(from:)`).

</details>

---

## Reproducing Weights from Scratch & Running Tests

Requires an Apple silicon Mac with the `hf` CLI, `uv` (or a prepared Python environment), `coreai-torch 0.4.3`, and pinned [`apple/coreai-models`](https://github.com/apple/coreai-models) commit `f6657f71417cf52ed68e940e4a237beb56c20f09`:

```bash
# 1. Download upstream OpenMOSS-Team/MOSS-Transcribe-Diarize snapshot
hf download OpenMOSS-Team/MOSS-Transcribe-Diarize \
  --revision e6d68cdfcddbdad1a7e8454f0cb859cad76e2502 \
  --local-dir ./build/deps/moss-transcribe-diarize-hf

# 2. Export v3 6-bit per-head key encoder + mixed 6/4-bit SafeFTZ split-prefill + Top-K 3 decoder + int8 embeddings + tokenizer
./scripts/export_coreai_moss_asr.sh ./build/models/moss-transcribe-diarize-0.9b

# 3. Run Swift unit tests (16 tests; no model weights required)
swift test
```

Set `MOSS_HF_DIR` and `COREAI_MODELS_DIR` to reuse an existing snapshot and Apple checkout. Supported exporter flags (`scripts/export_coreai_moss_asr.py`): `--context 1024|2048|4096`, `--encoder-bits 6|8`, `--encoder-attention key|original|query`, `--encoder-head-group 1`, `--backbone-bits 6`, `--ffn-bits 0|4`, `--lm-head-bits 6`, `--export-topk 0|3`, `--prefill-max-q 128|256`, `--no-split-prefill`, `--encoder-only`, `--decoder-only`.

---

## Repository Layout

```text
├── Package.swift
├── Sources/
│   ├── MossCoreAI/
│   │   ├── MossCoreAIEngine.swift           # Native Apple Core AI ANE actor (split-prefill + fused Top-K + staggered + anchor bridge)
│   │   ├── MossWhisperMel.swift             # AMX cblas_sgemm + vImage FP16 80-mel frontend + 30s packer + quiet splitter
│   │   ├── MossTokenizer.swift              # Process-cached typed Decodable BPE tokenizer + O(1) incremental UTF-8 + 5s anchors
│   │   ├── MossMappedEmbeddings.swift       # Bounded-RAM POSIX pread + SIMD8 symmetric int8 + FP16 embedding reader
│   │   ├── MossTranscriptStreamParser.swift # Zero-regex streaming parser, adapter, loop guard & MossSuffixAnchorBridge
│   │   ├── MossTextSanitizer.swift          # Acoustic tag, cycle, numeric anchor & refusal hygiene
│   │   └── MossError.swift
│   └── moss-cli/
│       └── main.swift                       # macOS 27+ command-line transcription, diarization & --topk inspection tool
├── Tests/MossCoreAITests/
│   └── MossCoreAITests.swift                # 16 unit tests (mel, typed/cached/incremental tokenizer, parser, pread SIMD8, anchor bridge)
├── docs/assets/                             # Reference integration screenshots (synthetic demo data)
├── scripts/
│   ├── echo_encoder_attention.py            # Per-head key bidirectional SDPA for Whisper encoder (-32.6% ANE latency)
│   ├── export_coreai_moss_asr.py            # PyTorch -> Core AI v3 exporter (SafeFTZ + per-head key + mixed 6/4-bit + split-prefill + Top-K 3)
│   ├── export_coreai_moss_asr.sh            # End-to-end export wrapper
│   └── download_model.sh                    # SHA-256 verified Hugging Face v3 bundle downloader & in-place upgrader
├── LICENSE                                  # Apache-2.0
└── NOTICE
```

---

## License & Citation

Released under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

- Upstream model: [`OpenMOSS-Team/MOSS-Transcribe-Diarize`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) by **OpenMOSS-Team / MOSI.AI** (Apache-2.0)
- Conversion toolchain: [`apple/coreai-models`](https://github.com/apple/coreai-models) (BSD-3-Clause)

```bibtex
@misc{moss_transcribe_diarize_2026,
  title={MOSS Transcribe Diarize Technical Report},
  author={{MOSI.AI}},
  year={2026},
  eprint={2601.01554},
  archivePrefix={arXiv},
  primaryClass={cs.SD},
  url={https://arxiv.org/abs/2601.01554}
}
```
