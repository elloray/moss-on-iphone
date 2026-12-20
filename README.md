# MOSS-Transcribe-Diarize-CoreAI

**Native Apple Core AI (iOS 27+ / macOS 27+) ANE inference engine, reproducible model exporter, and zero-regex streaming transcript parser for [`OpenMOSS-Team/MOSS-Transcribe-Diarize`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) (0.9B).**

[中文文档](README_ZH.md) · [Pre-exported Weights on Hugging Face (`Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE`)](https://huggingface.co/Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE)

In a single on-device Apple Neural Engine (ANE) pass — with **zero third-party inference SDKs** — this package performs joint **speech recognition, multi-speaker diarization (`[S01]`, `[S02]`, …), utterance-level timestamps, and overlapping speech (crosstalk) handling** across **50+ languages**, outputting compact `[start][Sxx]text[end]` transcripts in just **`903.2 MiB`**.

---

## At a Glance

- **Upstream Model**: [`OpenMOSS-Team/MOSS-Transcribe-Diarize`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) (`e6d68cdfcddbdad1a7e8454f0cb859cad76e2502`, Apache-2.0)
- **Total Bundle Size**: **`903.2 MiB`** (`947,050,660` bytes)
- **Context Length**: **`2048` tokens** (~55–60s continuous multi-speaker audio per window with >1,100 output tokens headroom; exporter also supports `1024` / `4096`)
- **Target Hardware**: 8 GB+ iPhone (iPhone 15 Pro / 16 / 17 / 18 Pro, iOS 27+) & Apple Silicon Mac (macOS 27+); streaming parser, sanitizer, tokenizer, and 80-mel frontend work standalone on **iOS 17+ / macOS 14+**
- **Memory Footprint**: `~1.16 GiB` warm resident · `1.88 GiB` median active · `2.33 GiB` peak (`mmap` int8 embeddings `< 3 MiB` RAM)
- **Live iPhone 18 Pro ANE Speed**: **Avg `RTF = 0.122` (~8.2× realtime)** across 278 real recordings (110 min audio), **`261–358 ms`** warm cache reload
- **Native Capabilities**: Multi-speaker diarization (`[S01]`, `[S02]`, …), overlapping timestamps (crosstalk), and 5-second numeric time anchors (`12.5 tok/s`)

---

## In Action (Powered by `MossCoreAI`)

Built for and battle-tested in **Echo** (an on-device iOS & Apple Watch ambient voice recorder & timeline app; demo data shown below):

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
   - **Decoupled single-row `lm_head`**: 4 ANE entrypoints (`extend_2048_8`, `extend_2048_16`, `extend_2048_64`, plus single-token `lm_head: [1, 1024, 1, 1] -> [1, 151936, 1, 1]` 6-bit `Conv2d`), avoiding Core AI int8 tied-embedding compiler issues and keeping decode memory minimal.
3. **`embed_tokens.safetensors` (`148.7 MiB`, per-row symmetric int8 + FP16 scale)**:
   - Zero-copy `mmap` lookup on CPU (`< 3 MiB` resident RAM).
4. **`tokenizer/` (`10.9 MiB`)**:
   - Embedded Hugging Face `tokenizer.json` + `tokenizer_config.json` for 100% offline Byte-Level BPE tokenization (`<|audio_start|> = 151669`, `<|audio_end|> = 151670`, `<|audio_pad|> = 151671`).

---

## Prompt & Output Format

MOSS inserts periodic numeric time markers (every 5 seconds at `12.5 tok/s`) inside the `<|audio_pad|>` span, followed by the canonical instruction prompt:

```text
请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。
```

Canonical decoder output format:

```text
[0.48][S01]Welcome everyone[1.66][12.26][S02]The new transcription pipeline is ready for evaluation[13.81][14.36][S01]Great, include the diarization results in the report[18.76]
```

- `start` and `end` are utterance timestamps in seconds (overlapping intervals are preserved for crosstalk).
- `[S01]`, `[S02]`, … are anonymous per-window speaker labels.

---

## Quick Start

### 1. Download Verified Pre-Exported Weights (`903.2 MiB`)

```bash
./scripts/download_model.sh ./models/moss-transcribe-diarize-0.9b

# Optional China mirror:
HF_ENDPOINT=https://hf-mirror.com ./scripts/download_model.sh ./models/moss-transcribe-diarize-0.9b
```

Weights are hosted on Hugging Face at [`Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE`](https://huggingface.co/Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE) and automatically SHA-256 verified by `download_model.sh`.

### 2. Run the macOS 27+ CLI Tool

```bash
swift run -c release moss-cli \
  --model ./models/moss-transcribe-diarize-0.9b \
  /path/to/recording.m4a
```

Example output:

```text
[001.15-009.23][S01] 对我觉得是不是可以先找一部分人看大家的反馈，再咨询一下其他业务方。
[011.11-011.41][S02] 嗯。
```

### 3. Integrate into an Existing iOS 27+ / macOS 27+ Project

#### Option A — Xcode (Swift Package Manager)
1. In Xcode, select **File → Add Package Dependencies…** and paste this repository's URL.
2. Add the **`MossCoreAI`** library product to your iOS App target (set target Deployment Target to **iOS 27.0+** for ANE inference, or keep a lower minimum with `#if canImport(CoreAI)` + `@available(iOS 27.0, *)`).
3. Make sure your release/test configuration compiles Swift with **`-O`** (`SWIFT_OPTIMIZATION_LEVEL = -O`).

#### Option B — `XcodeGen` (`project.yml`)
```yaml
packages:
  MossCoreAI:
    url: https://github.com/elloray/moss-on-iphone.git
    from: "1.0.0"
    # Or during local development:
    # path: ../MOSS-Transcribe-Diarize-CoreAI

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
1. **Do not embed the 903 MiB model inside your `.app` bundle** — download the files on demand from Hugging Face into `URL.applicationSupportDirectory` (and set `resourceValues.isExcludedFromBackup = true` so iCloud backup does not bloat).
2. **Manage engine lifecycle explicitly** — hold a single `MossCoreAIEngine` instance while transcribing, pass `MossLoadOptions(allowCompile: false)` in background tasks, and set the reference to `nil` after an idle timeout (e.g. 60–90s) to release ~1.16 GiB RAM:

```swift
import MossCoreAI

@MainActor
final class SpeechService {
    private var engine: MossCoreAIEngine?

    func transcribe(fileURL: URL, modelDir: URL, inBackground: Bool = false) async throws -> MossTranscriptionResult {
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *) else {
            throw MossASRError.coreAIUnavailable
        }
        if engine == nil {
            let loadOpts = MossLoadOptions(allowCompile: !inBackground)
            engine = try await MossCoreAIEngine.load(from: modelDir, options: loadOpts) { stage in
                print("[MOSS] \(stage)") // Drive first-run specialization progress UI
            }
        }
        return try await engine!.transcribe(audioFileURL: fileURL)
        #else
        throw MossASRError.coreAIUnavailable // iOS Simulator fallback
        #endif
    }

    /// Reclaims ~1.16 GiB resident ANE memory; next reload hits AIModelCache.default in ~260–360 ms.
    func unloadWhenIdle() {
        engine = nil
    }
}
```

### 4. Use the Streaming Parser & Guardrails Standalone (iOS 17+ / macOS 14+)

`MossTranscriptStreamParser`, `MossTranscriptAdapter`, `MossWhisperMel`, `MossTokenizer`, and `MossTextSanitizer` have **no `CoreAI` dependency** and work on iOS 17+ / macOS 14+:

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
| `decoder.h19p.aimodelc` (`coreai-build`, iOS 27.3 ANE) | **PASS** — `589` `UInt6` LUT `conv2d` ops (`596.0M` weights), 4 entrypoints, `SafeFTZMaxAbsRMSNorm` |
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
# |x_scaled| <= 16 -> x_scaled^2 <= 256 (zero FP16 overflow in sum of squares)
```

This keeps `1/m` ≥ 4× above FP16 min-normal across the full FP16 dynamic range (`|x| ≤ 65,504`) while keeping `(x/m)² ≤ 256`, restoring exact FP16 parity on physical iPhone ANE.

</details>

<details>
<summary><strong>2. Prompt & Hotword Advisory: Keep the Canonical Instruction Unmodified</strong></summary>

- `MOSS-Transcribe-Diarize` was SFT-trained strictly on its canonical diarization instruction without hotword suffixes.
- Appending custom hotword lists (e.g. `热词提示：...`) to the user prompt can cause the 0.9B decoder to hallucinate fabricated sentences/stories around those hotwords on low-SNR or background-noise clips.
- **Recommendation**: Always pass the canonical prompt unmodified (`MossCoreAIEngine` does this by default) and apply user glossaries/terminology corrections in downstream post-processing or an LLM recap stage instead.

</details>

<details>
<summary><strong>3. Deployment, Performance & Runtime Safeguards</strong></summary>

- **Build with `-O` (`Release`)**: Running `MossCoreAIEngine` in unoptimized `-Onone` Debug makes the CPU-side `151,936`-vocab `Float16` argmax loop ~15× slower. Always evaluate speed and ship with `-O`.
- **First-Run Cold ANE Specialization**: On the very first load on a device, Core AI compiles `.aimodel` into hardware-specific ANE bytecode (~2–3 minutes total; decoder is specialized first before loading the encoder to minimize peak RAM on 8 GB iPhones) and persists it in `AIModelCache.default`. Subsequent reloads take `261–358 ms`. For short background tasks, pass `MossLoadOptions(allowCompile: false)` so uncached compiles never exhaust background time.
- **Built-in Decode Guardrails**:
  - Duration-scaled token budget (`min(1024, max(128, ceil(seconds * 28)))`) prevents runaway decoding on short noise clips.
  - `MossTextSanitizer.degenerateCycleTrimCount` detects repeating token cycles of period `1...24`.
  - `MossTranscriptAdapter.StreamingLoopGuard` stops repeated utterances (`≥ 4`), pure numeric anchor echoes (`≥ 3`), and dense empty-tag timestamp loops (`≥ 4` with `gap ≤ 1.0s`), while tolerating up to 7 sparse non-contiguous empty segments (e.g. occasional coughs) so later speech is not truncated.
  - `MossTranscriptAdapter.sanitizeSegments` strips Chinese/English acoustic event markers (`[笑声]`, `[Laughter]`, `[clear throat]`, `[coughs]`, `(cough)`), punctuation-only fragments, embedded numeric anchor echoes (`"2530"`), and rare standalone LLM refusal strings.
- **Long Audio (`> 60.5s`) Cross-Window Speaker IDs**: Windows are split at quiet boundaries (`56s–60.5s` for `ctx = 2048`) with disjoint per-window speaker labels (`S01/S02` in Window 1, `S03/S04` in Window 2) so unrelated speakers never blindly merge. Use `MossTranscriptAdapter.nonOverlappingSpeakerSpans(from:)` to extract clean single-speaker audio spans if you want to consolidate speakers across windows with an external voiceprint model (e.g. CAM++).

</details>

---

## Reproducing Weights from Scratch & Running Tests

Requires an Apple Silicon Mac with Python 3.11+ (`uv` or `.venv`), `coreai-torch 0.4.3`, and the pinned [`apple/coreai-models`](https://github.com/apple/coreai-models) commit `f6657f71417cf52ed68e940e4a237beb56c20f09`:

```bash
# 1. Download upstream OpenMOSS-Team/MOSS-Transcribe-Diarize snapshot
huggingface-cli download OpenMOSS-Team/MOSS-Transcribe-Diarize \
  --revision e6d68cdfcddbdad1a7e8454f0cb859cad76e2502 \
  --local-dir ./build/deps/moss-transcribe-diarize-hf

# 2. Export 8-bit encoder + 6-bit SafeFTZ decoder + int8 mmap embeddings + tokenizer
./scripts/export_coreai_moss_asr.sh ./build/models/moss-transcribe-diarize-0.9b
```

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
