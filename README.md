# MOSS on iPhone

[中文文档](README_ZH.md) · [Quick start](#quick-start) · [English and Chinese prompts](#prompt--output-format) · [Model weights](https://huggingface.co/Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE)

I wanted to turn conversations recorded on my Apple Watch into a transcript that shows **who said what, and when**, without uploading the audio. So I ported [MOSS-Transcribe-Diarize 0.9B](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) to the Apple Neural Engine on my iPhone.

This is the production port I run in Echo, going well beyond a plain Core AI weight conversion. To make a 0.9B diarized speech model run reliably on an iPhone in both foreground and background, this repo adds several key engineering pieces: fixing Apple ANE's FP16 subnormal flush-to-zero collapse (`SafeFTZMaxAbsRMSNorm`), fusing `causal_mask` + 6-bit `lm_head` + two-stage FP16 argmax into a single 100%-ANE decode graph to avoid iOS background CPU/GPU throttling, staggered encoder/decoder loading (`--staggered`, cutting peak RAM by ~350–450 MiB with zero accuracy loss), a suffix audio anchor bridge (`MossSuffixAnchorBridge`) for native cross-chunk `[S01]` / `[S02]` speaker continuity without an external voiceprint model, plus a regex-free streaming parser, loop/hallucination guardrails, and a native 80-mel frontend.

The repository includes the `MossCoreAI` Swift library, a Mac command-line tool (`moss-cli`), and the reproducible exporter. Once you have the **903.2 MiB** model, Core AI runs completely offline on iPhone and Apple silicon Macs, keeping separate speaker labels and overlapping timestamps when people talk over each other.

---

## At a Glance

- **Upstream Model**: [`OpenMOSS-Team/MOSS-Transcribe-Diarize`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) (`e6d68cdfcddbdad1a7e8454f0cb859cad76e2502`, Apache-2.0)
- **Bundle Size**: 10 model files totaling **`903.2 MiB`** (`947,068,020` bytes)
- **Context Length**: **`2048` tokens** (about 55–60s per window, also exportable at `1024` / `4096`)
- **Target Hardware**: 8 GB+ iPhone (iOS 27+) or Apple silicon Mac (macOS 27+). The streaming parser, sanitizer, tokenizer, 80-mel frontend, and suffix anchor bridge work standalone on **iOS 17+ / macOS 14+**
- **100%-ANE Fused Decode**: In-graph FP16 `causal_mask` + 28-layer `SafeFTZMaxAbsRMSNorm` + 6-bit single-row `lm_head` + two-stage FP16 argmax (`1187 × 128`) in one `mps.fullyPlacedOnANE` + `mps.noGPUActivity` region — halves per-token ANE dispatches, eliminates 304 KB logits readback + CPU argmax, and avoids iOS background CPU/GPU throttling
- **Memory Footprint & Staggered Mode**: `~1.16 GiB` warm resident · `1,881 MiB` median active · `2,333 MiB` peak (`mmap` int8 embeddings `< 3 MiB` RAM). Enable **`staggeredComponents: true`** (`--staggered`) to keep only encoder or decoder loaded at a time, cutting peak RAM by **`~350–450 MiB`** with zero accuracy loss for iOS background execution
- **Native Cross-Chunk Diarization**: Built-in **`MossSuffixAnchorBridge`** appends short trailing speaker anchors (`1.8s` gap + `≤2.5s` clips) inside the same 2048-token window so MOSS links `[S01]` / `[S02]` across chunks with zero timestamp shift and no external voiceprint model required
- **Live iPhone 18 Pro ANE Speed**: **Avg `RTF = 0.122` (~8.2× realtime)** across 278 real recordings (110 min audio), **`261–358 ms`** warm cache reload
- **Speech**: 50+ languages in the upstream model, multi-speaker diarization (`[S01]`, `[S02]`, …), overlapping timestamps (crosstalk), and 5-second numeric time anchors (`12.5 tok/s`)

---

## How I use it in Echo

In Echo, I can tap a line in the transcript to play that part of the recording. The library supplies the text, speaker IDs and timestamps. Echo adds the names, playback controls and summaries shown below. These screenshots use fictional data.

<table>
  <tr>
    <td align="center"><img src="docs/assets/echo-home.png" width="210" alt="Echo Rewind Dial and Daily Timeline"/><br/><sub><b>Rewind Dial & Timeline</b><br/>Apple Watch buffer & daily feed</sub></td>
    <td align="center"><img src="docs/assets/echo-diarized-transcript.png" width="210" alt="Multi-Speaker Diarized Transcript"/><br/><sub><b>Diarized Transcript</b><br/>Per-speaker turns & exact timestamps</sub></td>
    <td align="center"><img src="docs/assets/echo-synced-playback.png" width="210" alt="Synced Waveform Playback"/><br/><sub><b>Audio-Timed Playback</b><br/>Live waveform & synced line highlight</sub></td>
    <td align="center"><img src="docs/assets/echo-summary.png" width="210" alt="Key Moments and Grounded Summary"/><br/><sub><b>Key Moments & Summary</b><br/>Timestamped jump links & quotes</sub></td>
  </tr>
</table>

---

## Model Bundle Architecture

Converted using Apple's pinned [`apple/coreai-models`](https://github.com/apple/coreai-models) (`f6657f71417cf52ed68e940e4a237beb56c20f09`) and `coreai-torch 0.4.3`:

1. **`audio_encoder.aimodel` (`308.2 MiB`, 8-bit Grouped KMeans Palettization)**:
   - 24-layer Whisper-medium audio encoder (`d_model = 1024`, 16 heads) + 2-layer stride-2 Conv frontend + 4× temporal merge MLP adapter (`4096 -> 2048 -> 1024`), rewritten into ANE-native `BC1S` layout (`Conv2d` + `SafeMaxAbsLayerNorm` + `BidirectionalSDPA`).
   - Fixed 30-second chunk input (`mel_features: [1, 80, 1, 3000]` FP16 → `audio_embeds: [1, 375, 1, 1024]` FP16).
   - Standard **80-bin Whisper log-mel frontend** (`16 kHz`, `n_fft = 400`, `hop_length = 160`, Slaney mel scale, periodic Hann window, reflect padding; right-pad raw PCM to `480,000` samples *before* STFT & Whisper log10 normalization). Valid output tokens per chunk: `((num_samples - 1) // 1280) + 1`.
2. **`decoder.aimodel` (`435.5 MiB`, 6-bit Grouped KMeans Palettization)**:
   - 28-layer `Qwen3-0.6B` transformer backbone (`hidden = 1024`, GQA 16Q / 8KV, `ctx = 2048`) with FP16-FTZ-safe `SafeFTZMaxAbsRMSNorm`.
   - **Fused single-call 100%-ANE decode (`extend_2048_8`, `extend_2048_16`, `extend_2048_64`)**: Fuses in-graph pure-FP16 `causal_mask`, 28-layer backbone + stateful `interleave=8` KV cache, active-slot selection, 6-bit single-row `lm_head` (`Conv2d 1024 -> 151936`), and exact pure-FP16 two-stage `amax + where + amin` argmax (`1187 × 128`) into one `mps.fullyPlacedOnANE` + `mps.noGPUActivity` ANE region returning a 4-byte `[best_block, best_inner]` FP16 pair (Swift runtime auto-detects and stays 100% backward-compatible with legacy decoupled `extend` + `lm_head` bundles).
3. **`embed_tokens.safetensors` (`148.7 MiB`, per-row symmetric int8 + FP16 scale)**:
   - Zero-copy `mmap` lookup on CPU (`< 3 MiB` resident RAM).
4. **`tokenizer/` (`10.9 MiB`)**:
   - Embedded Hugging Face `tokenizer.json` + `tokenizer_config.json` for 100% offline Byte-Level BPE tokenization (`<|audio_start|> = 151669`, `<|audio_end|> = 151670`, `<|audio_pad|> = 151671`).

---

## Prompt & Output Format

The [built-in instructions](Sources/MossCoreAI/MossTranscriptStreamParser.swift) are available in English and Chinese. Chinese is the default. Use `--en` for the English instruction. This only changes the prompt language. It does not select the spoken language or request a translation. MOSS inserts a numeric time marker every five seconds in the audio token sequence before the instruction.

### English prompt (`--en`)

```text
Transcribe the audio. For each segment, start with the timestamp and speaker ID ([S01], [S02], [S03], ...), then the spoken text, and end with the segment timestamp.
```

### Chinese prompt (default)

```text
请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。
```

In Swift, pass `MossTranscribeOptions(preferChinesePrompt: false)` for English. On the command line, add `--raw` to see the decoder output.

```bash
swift run -c release moss-cli --model ./models/moss-transcribe-diarize-0.9b --en --raw dialogue.wav
```

### Raw output

Each turn follows the pattern `[start][speaker]text[end]`. This is the actual output for a conversation between two synthetic English voices on a Mac.

```text
[0.06][S01] Where should we meet on Saturday morning?[1.92][2.62][S02] Meet me at the lighthouse at six thirty. I will bring the camera.[6.36]
```

Timestamps are in seconds and can overlap. Speaker labels such as `S01` and `S02` are anonymous and local to one window. In long recordings, the same person may get a new ID in the next window.

<details>
<summary>What happens with Chinese audio and the English prompt?</summary>

On a synthetic Mandarin clip, both prompts produced the same Chinese transcript. The first turn was correct, but the model misheard parts of the second, including `灯塔` (lighthouse) as `东塔`. Check names and places against the audio.

```text
[0.00][S01]周六的拍摄，在哪里集合？[2.52][3.17][S02]早上六点半，在东塔下见，我会在赏象街。[7.11]
```

</details>

---

## Quick Start

### 1. Get the code and model

Inference requires Xcode with the Core AI SDK and either an iPhone running iOS 27+ or an Apple silicon Mac running macOS 27+. The downloader uses Python 3 and curl. To try the parser and audio frontend without weights, clone the repo and run `swift test`.

```bash
git clone https://github.com/elloray/moss-on-iphone.git
cd moss-on-iphone
./scripts/download_model.sh
```

The script downloads the [fused decoder bundle on Hugging Face](https://huggingface.co/Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE/tree/56236d410689ee5c99243761c491810ddee2f0e9/v1/moss-transcribe-diarize-0.9b) and checks the SHA-256 of the manifest and each file. To use the China mirror, prefix the command with `HF_ENDPOINT=https://hf-mirror.com`.

To upgrade an existing bundle in place, update the Swift runtime first, then run `./scripts/download_model.sh /path/to/existing/bundle`. The script downloads only missing or changed files. When the CLI loads the fused decoder, its `[ready]` line shows `fused=true`. Pass `--staggered` (or `MossLoadOptions(staggeredComponents: true)` in Swift) for low-memory / iOS background execution — it encodes all windows with only the audio encoder resident, releases the encoder (`308 MiB`), and then loads only the decoder (`~350–450 MiB` lower peak RAM, zero accuracy loss).

### 2. Transcribe a recording on Mac

Replace `dialogue.wav` with a local audio file. The first run can take several minutes while Core AI compiles and caches the model.

```bash
swift run -c release moss-cli --model ./models/moss-transcribe-diarize-0.9b dialogue.wav
```

The formatted output for the same two synthetic speakers looks like this.

```text
[000.06-001.92][S01] Where should we meet on Saturday morning?
[002.62-006.36][S02] Meet me at the lighthouse at six thirty. I will bring the camera.
```

### 3. Integrate into an Existing iOS 27+ / macOS 27+ Project

#### Option A — Xcode (Swift Package Manager)
1. In Xcode, select **File → Add Package Dependencies…** and paste `https://github.com/elloray/moss-on-iphone.git`.
2. Add the **`MossCoreAI`** library product to your iOS App target (set target Deployment Target to **iOS 27.0+** for ANE inference, or keep a lower minimum with `#if canImport(CoreAI)` + `@available(iOS 27.0, *)`).
3. Make sure your release/test configuration compiles Swift with **`-O`** (`SWIFT_OPTIMIZATION_LEVEL = -O`).

#### Option B — `XcodeGen` (`project.yml`)
```yaml
packages:
  MossCoreAI:
    url: https://github.com/elloray/moss-on-iphone.git
    from: "1.0.0"
    # Or during local development:
    # path: ../moss-on-iphone

targets:
  YourApp:
    dependencies:
      - package: MossCoreAI
        product: MossCoreAI
```

#### Option C — `Package.swift`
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

#### Recommended iOS Production Integration Pattern
1. Reuse an existing verified model directory where possible. Apps with a shared App Group can share the same weights. For a single app, download the model on demand into `URL.applicationSupportDirectory` and exclude it from backups.
2. Keep one `MossCoreAIEngine` instance for sequential transcription. In iOS background tasks, pass `MossLoadOptions(allowCompile: false, staggeredComponents: true)` to avoid uncached compiles and drop peak RAM by `~350–450 MiB`, then release the engine when idle.
3. For multi-chunk conversations, pass short (`1.5–2.5s`) non-overlapping clips of earlier speakers via `MossTranscribeOptions(speakerAnchors:reservedSpeakerIDs:)` so MOSS maintains consistent `[S01]` / `[S02]` IDs across chunks automatically.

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

### 4. Use the Streaming Parser, Suffix Anchor Bridge & Guardrails Standalone (iOS 17+ / macOS 14+)

`MossTranscriptStreamParser`, `MossTranscriptAdapter`, `MossSuffixAnchorBridge`, `MossWhisperMel`, `MossTokenizer`, and `MossTextSanitizer` have **no `CoreAI` dependency** and work on iOS 17+ / macOS 14+:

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

## Quantization & Live iPhone ANE Verification Summary

| Verification Item | Result |
|---|---|
| Live iPhone 18 Pro (`h19p`, iOS 27.3) ANE 24h Sweep | **278 real Watch recordings (110 min audio)**, **0 errors / crashes / OOM**, **0 digit/loop collapses**, active avg **`RTF 0.122`** (**8.2× realtime**, `p50 = 0.122`, `p90 = 0.192`, `p99 = 0.288`, `max = 0.309`) |
| Warm ANE Cache Reload (`AIModelCache.default`) | **`261–358 ms`**, warm resident `~1.16 GiB`, active median `1,881 MiB` (peak `2,333 MiB`) |
| `audio_encoder.aimodel` on iPhone 18 Pro ANE vs CPU | `212–324 ms` / 30s chunk, **`cosine similarity = 0.9988`** |
| `audio_encoder.h19p.aimodelc` (`coreai-build`, iOS 27.3 ANE) | **PASS** — `148` `UInt8` LUT `conv2d` ops (`310.6M` weights) |
| `decoder.h19p.aimodelc` (`coreai-build`, iOS 27.3 ANE) | **PASS** — `591` `UInt6` LUT `conv2d` ops (`596.0M` weights), 3 fused 100%-ANE entrypoints (`mps.fullyPlacedOnANE` + `mps.noGPUActivity`), `SafeFTZMaxAbsRMSNorm` |
| Swift 80-mel frontend & tokenizer parity | `maxAbsErr = 0.000381` (within Float16 ULP), `482/482` exact prompt token match vs HF `MossTranscribeDiarizeProcessor` |

---

## Usage Notes & Key Engineering Findings

<details>
<summary><strong>1. Critical Engineering Finding: Apple ANE FP16 FTZ Collapse & <code>SafeFTZMaxAbsRMSNorm</code></strong></summary>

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

This keeps `1/m` ≥ 4× above FP16 min-normal across the full FP16 dynamic range (`|x| ≤ 65,504`) while keeping `(x/m)² ≤ 256`, avoiding the observed reciprocal underflow on iPhone.

</details>

<details>
<summary><strong>2. Prompt & Hotword Advisory: Keep the Canonical Instruction Unmodified</strong></summary>

- The [upstream model](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) supports hotwords. This port uses the built-in prompts for the quantized decoder.
- Appending custom hotword lists (e.g. `热词提示：...`) to the user prompt can cause the 0.9B decoder to hallucinate fabricated sentences/stories around those hotwords on low-SNR or background-noise clips.
- **Recommendation**: Always pass the canonical prompt unmodified (`MossCoreAIEngine` does this by default) and apply user glossaries/terminology corrections in downstream post-processing or an LLM recap stage instead.

</details>

<details>
<summary><strong>3. Deployment, Performance & Runtime Safeguards</strong></summary>

- **Build with `-O` (`Release`)** for benchmarks and deployment. The fused decoder runs argmax on the ANE. Legacy bundles still use a CPU loop over 151,936 logits, which runs much slower in Debug builds.
- **First-Run Cold ANE Specialization**: On the very first load on a device, Core AI compiles `.aimodel` into hardware-specific ANE bytecode (~2–3 minutes total; decoder is specialized first before loading the encoder to minimize peak RAM on 8 GB iPhones) and persists it in `AIModelCache.default`. Subsequent reloads take `261–358 ms`. For short background tasks, pass `MossLoadOptions(allowCompile: false)` so uncached compiles never exhaust background time.
- **Built-in Decode Guardrails**:
  - Duration-scaled token budget (`min(1024, max(128, ceil(seconds * 28)))`) prevents runaway decoding on short noise clips.
  - `MossTextSanitizer.degenerateCycleTrimCount` detects repeating token cycles of period `1...24`.
  - `MossTranscriptAdapter.StreamingLoopGuard` stops repeated utterances (`≥ 4`), pure numeric anchor echoes (`≥ 3`), and dense empty-tag timestamp loops (`≥ 4` with `gap ≤ 1.0s`), while tolerating up to 7 sparse non-contiguous empty segments (e.g. occasional coughs) so later speech is not truncated.
  - `MossTranscriptAdapter.sanitizeSegments` strips Chinese/English acoustic event markers (`[笑声]`, `[Laughter]`, `[clear throat]`, `[coughs]`, `(cough)`), punctuation-only fragments, embedded numeric anchor echoes (`"2530"`), and rare standalone LLM refusal strings.
- **Long Audio (`> 60.5s`) Cross-Window Speaker IDs**: Windows are split at quiet boundaries (`56s–60.5s` for `ctx = 2048`) with disjoint per-window speaker labels (`S01/S02` in Window 1, `S03/S04` in Window 2) so unrelated speakers never blindly merge. Use `MossSuffixAnchorBridge` (below) to link speakers natively across chunks, or `MossTranscriptAdapter.nonOverlappingSpeakerSpans(from:)` to feed clean single-speaker audio spans into an external voiceprint model (e.g. CAM++).

</details>

<details>
<summary><strong>4. 100%-ANE Fused Decode, Staggered Loading &amp; Why 6-bit Beats 4-bit</strong></summary>

- **Why 100%-ANE Fused Decode Matters on iOS**: Legacy Core AI LLM exports run `extend` on ANE, copy hidden states back, run a separate `lm_head` call, read back `304 KB` of FP16 logits (`151,936` vocab), and scan argmax on CPU. During iOS background wakes or thermal throttling, CPU-side argmax and mask fills become a bottleneck. Fusing in-graph pure-FP16 `causal_mask`, active-slot selection, 6-bit single-row `lm_head`, and two-stage pure-FP16 `amax + where + amin` argmax (`1187 × 128`) into each `extend_2048_{8,16,64}` entrypoint keeps 100% of every decode step inside one ANE region (`mps.fullyPlacedOnANE` + `mps.noGPUActivity`) returning just 4 bytes (`[best_block, best_inner]`) with bit-exact 28-layer parity.
- **Why Staggered Loading (`--staggered`) Beats 4-bit Quantization for Tight Background RAM**:
  - In controlled Mac A/B tests, 4-bit KMeans palettization shrank `decoder.aimodel` from `435.5 MiB` to `326.5 MiB` (`100%-ANE PASS`), but **dropped speaker switch `[S02]`** on English multi-speaker dialogue and misheard proper nouns (`Emil` → `Amiel`).
  - Instead of sacrificing diarization accuracy, `MossLoadOptions(staggeredComponents: true)` exploits MOSS's strictly two-phase pipeline: encode all audio windows with only `audio_encoder.aimodel` (`308.2 MiB`) resident, immediately release it, and then load only `decoder.aimodel` (`435.5 MiB`). Peak RAM drops by **`~350–450 MiB`** while preserving full 6-bit accuracy.

</details>

<details>
<summary><strong>5. Native Cross-Chunk Diarization: Suffix Audio Anchor Bridge (<code>MossSuffixAnchorBridge</code>)</strong></summary>

Because MOSS speaker labels (`[S01]`, `[S02]`, …) are local to each window, consecutive 30–45s chunks often swap speaker IDs when the second speaker opens the next chunk.

**How it works (`MossSuffixAnchorBridge`)**
1. Take up to 3 clean, non-overlapping `1.4–2.5s` snippets of canonical speakers from prior chunks (extractable via `MossTranscriptAdapter.nonOverlappingSpeakerSpans(from:)`).
2. Append them **after** the new audio inside MOSS's single `2048`-token window (`≤ 58.0s` total) with a **`1.8s` lead silence** and **`1.0s` inter-anchor silence**:
   ```text
   [ new_audio (0 .. D) ] + [ 1.8s silence ] + [ Anchor S01 (≤2.5s) ] + [ 1.0s silence ] + [ Anchor S02 (≤2.5s) ]
   ```
   Anchors are gently RMS-matched to `new_audio` (with 10 ms fade-in/out) so Whisper's chunk-wide log-mel dynamic range never crushes quieter anchors.
3. After MOSS decodes the combined window, `MossSuffixAnchorBridge.resolve(...)` matches suffix segments to placed anchor intervals via exact 1-to-1 maximum-overlap bipartite assignment, strips all anchor segments, remaps matched content speakers directly to their canonical IDs, and assigns any brand-new speaker a fresh ID above `reservedSpeakerIDs`.

**Why Suffix beats Prefix**
- Prefix anchors with short gaps (`0.7s`) can merge into the start of `new_audio` when both belong to the same speaker, risking text loss or anchor-text leakage.
- Trailing suffix anchors with a `1.8s` lead gap keep `new_audio` timestamps (`0 .. D`) **100% unshifted** and cleanly separate even worst-case same-speaker boundaries. Built-in guards automatically trigger a clean unanchored retry if any segment straddles the boundary or drops timestamps, and refuse to lock ambiguous labels if MOSS collapses two distinct anchors into one speaker.

</details>

---

## Reproducing Weights from Scratch & Running Tests

Requires an Apple silicon Mac with the `hf` CLI, `uv` (or a prepared Python environment in the Apple checkout), `coreai-torch 0.4.3`, and the pinned [`apple/coreai-models`](https://github.com/apple/coreai-models) commit `f6657f71417cf52ed68e940e4a237beb56c20f09`:

```bash
# 1. Download upstream OpenMOSS-Team/MOSS-Transcribe-Diarize snapshot
hf download OpenMOSS-Team/MOSS-Transcribe-Diarize \
  --revision e6d68cdfcddbdad1a7e8454f0cb859cad76e2502 \
  --local-dir ./build/deps/moss-transcribe-diarize-hf

# 2. Export 8-bit encoder + 6-bit SafeFTZ decoder + int8 mmap embeddings + tokenizer
./scripts/export_coreai_moss_asr.sh ./build/models/moss-transcribe-diarize-0.9b
```

Set `MOSS_HF_DIR` and `COREAI_MODELS_DIR` to reuse an existing snapshot and pinned Apple checkout.

Useful exporter flags (`scripts/export_coreai_moss_asr.py`): `--context 1024|2048|4096`, `--encoder-bits 8`, `--backbone-bits 6`, `--lm-head-bits 6`, `--encoder-only`, `--decoder-only`.

Run the Swift unit test suite:

```bash
swift test
```

---

## Repository Layout

```text
├── Package.swift
├── Sources/
│   ├── MossCoreAI/
│   │   ├── MossCoreAIEngine.swift           # Native Apple Core AI ANE actor + AVFoundation loader
│   │   ├── MossWhisperMel.swift             # Accelerate 80-mel frontend + 30s chunk packer + splitter
│   │   ├── MossTokenizer.swift              # Offline Byte-Level BPE tokenizer + 5s time-anchor prompts
│   │   ├── MossMappedEmbeddings.swift       # Zero-copy mmap symmetric int8 + FP16 embedding reader
│   │   ├── MossTranscriptStreamParser.swift # Zero-regex streaming parser, adapter & StreamingLoopGuard
│   │   ├── MossTextSanitizer.swift          # Acoustic tag, cycle, numeric anchor & refusal hygiene
│   │   └── MossError.swift
│   └── moss-cli/
│       └── main.swift                       # macOS 27+ command-line transcription & diarization tool
├── Tests/MossCoreAITests/
│   └── MossCoreAITests.swift
├── docs/assets/                             # Product demo screenshots (synthetic demo data)
├── scripts/
│   ├── export_coreai_moss_asr.py            # PyTorch -> Core AI exporter (SafeFTZMaxAbsRMSNorm)
│   ├── export_coreai_moss_asr.sh            # End-to-end export wrapper
│   └── download_model.sh                    # Verified Hugging Face bundle downloader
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
