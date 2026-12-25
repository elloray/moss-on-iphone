<div align="center">

# MOSS on iPhone

**面向 iPhone 与 Apple Silicon 的 100%-ANE 离线语音转写与多说话人分离引擎。**

Swift 包 (`MossCoreAI`) · macOS 命令行 (`moss-cli`) · 可复现 Core AI 导出工具链

[English](README.md) · **简体中文**

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2563eb.svg" alt="License: Apache-2.0" height="20" /></a>
  <a href="Package.swift"><img src="https://img.shields.io/badge/Swift-6%20%7C%20iOS%2027%2B%20%7C%20macOS%2027%2B-ea580c.svg" alt="Swift 6 | iOS 27+ | macOS 27+" height="20" /></a>
  <a href="#模型架构与组件构成"><img src="https://img.shields.io/badge/Core%20AI-100%25%20ANE%20Fused-7c3aed.svg" alt="Core AI: 100% ANE Fused" height="20" /></a>
  <a href="https://huggingface.co/Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE"><img src="https://img.shields.io/badge/Bundle-769.3%20MiB%20(v3)-0284c7.svg" alt="Bundle: 769.3 MiB (v3)" height="20" /></a>
  <a href="#量化与真机-ane-实测验证"><img src="https://img.shields.io/badge/iPhone%2018%20Pro-8.2%C3%97%20RT%20(RTF%200.122)-16a34a.svg" alt="iPhone 18 Pro: 8.2x RT" height="20" /></a>
</p>

[为什么选 MOSS on iPhone](#为什么选-moss-on-iphone) · [真机实测](#量化与真机-ane-实测验证) · [快速开始](#快速开始) · [模型架构](#模型架构与组件构成) · [工程笔记](#工程笔记与关键发现)

</div>

---

## 为什么选 MOSS on iPhone

在移动端落地端到端多说话人语音转写，通常面临三难选择：上传隐私录音依赖云端 API、拼装脆弱的多模型流水线（ASR + VAD + 外部声纹聚类），或使用朴素 Core AI 导出方案 —— 在 Apple ANE FP16 硬件上出现数值崩塌、在 iOS 后台 CPU/GPU 限频下卡顿，并轻易触碰后台内存红线。

**MOSS on iPhone** 将 [`OpenMOSS-Team/MOSS-Transcribe-Diarize`（0.9B）](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) 封装为单个 **`769.3 MiB`** 离线 Core AI v3 模型包（相比 v1 缩小 `134 MiB`，输出逐字完全一致），配套专为 Apple Neural Engine 约束打造的 Swift 推理库（`MossCoreAI`）、macOS 命令行工具（`moss-cli`）与完整可复现导出脚本。

- **按头 `key` 双向注意力编码器（`v3`，零精度损失）** —— 用单次共享 K 转置的按头 `K^T Q` 双向 SDPA 替换编码器原整块注意力图（`scripts/echo_encoder_attention.py`），ANE 编码耗时立降 **`-32.6%`**（`234.6 → 158.1 ms`）、iPhone `h19p` 离线编译提速 **`-27.3%`**（`140.3 → 102.0 s`）、83 条音频端到端提速 **`-6.35%`**，且编码向量与 `v2` **`cos = 1.000000`** 字节级完全一致。
- **100%-ANE 拆分预填充 + 融合解码 + 原生 Top-K 3** —— 将非末块主干预填充（`prefill_2048_{8,16,64,128}`，彻底跳过冗余 151k 词表 `lm_head` 计算）与单次融合解码（`extend_2048_8`）拆开，在单一 `mps.fullyPlacedOnANE` + `mps.noGPUActivity` ANE 区域内融合图内纯 FP16 `causal_mask`、28 层 `SafeFTZMaxAbsRMSNorm`、状态化 KV Cache、活跃槽位切片、6-bit 单行 `lm_head`、纯 FP16 两级 argmax（`1187 × 128`）与 FP16 安全 Top-3 声学候选（`next_token_topk`，18 字节）。
- **选择性混合精度压缩（较 v1 缩减 `134 MiB`）** —— 采用 6-bit（`g = 16`）Whisper-medium 音频编码器（`229.1 MiB`，`-79.1 MiB`）搭配选择性混合精度解码器（`380.7 MiB`，`-54.8 MiB`：注意力投影、首尾边界层与 `lm_head` 保持 6-bit，仅中间层 FFN 压至 4-bit），完整保留多说话人切换与逐字精度，同时降低下载体积与 ANE 访存带宽。
- **修复 Apple ANE FP16 FTZ 归零（`SafeFTZMaxAbsRMSNorm`）** —— 解决 MOSS `<|im_start|>` 注意力汇聚 token（`|x| = 34,479.5`）在 ANE 上触发 FP16 subnormal Flush-To-Zero 导致的输出归零与数字死循环问题。
- **编解码错峰加载（`--staggered`）** —— 开启 `MossLoadOptions(staggeredComponents: true)` 后，先仅驻留 `229.1 MiB` 编码器完成全部分窗编码、彻底释放后再仅加载 `380.7 MiB` 解码器；峰值内存立降 **`~350–450 MiB`** 且零精度损失。
- **原生跨段说话人连贯（`MossSuffixAnchorBridge`）** —— 在 MOSS 单个 2048-token 窗口末尾拼接短锚点人声（`1.8s` 前置静音 + `≤2.5s` 纯人声片段），由模型自身完成跨段 `[S01]` / `[S02]` 身份对齐；时间轴零偏移、无锚点文字泄漏、无需外部声纹模型。
- **生产级 Swift 运行时与独立前端** —— AMX `cblas_sgemm` + `vImage` FP16 80-mel 前端、有界内存 POSIX `pread` + `SIMD8` int8 词嵌入（常驻 scale 仅 `~304 KiB`、零逐 token 堆分配）、进程级缓存强类型 `Decodable` `MossTokenizer`（冷解析提速约 2×）与 O(1) 增量 UTF-8 流式解码、零正则流式状态机解析器、Token 周期与增量循环守卫、静默边界切窗及插话重叠时间戳保留。除 `MossCoreAIEngine` 外全部模块均无 `CoreAI` 依赖，可独立运行于 **iOS 17+ / macOS 14+**。

| | 云端多说话人 ASR | 朴素 Core AI 导出 | **MOSS on iPhone (v3)** |
| :--- | :--- | :--- | :--- |
| **隐私与离线能力** | 需上传音频、依赖网络 | 离线 | **100% 离线**，单包 `769.3 MiB` |
| **ANE 执行与后台速度** | 远端算力 | 解耦 `extend` + `lm_head` + 304 KB logits 回传 + CPU argmax（后台易受限频） | **按头 `key` 编码器 + Split-Prefill + 100%-ANE 融合解码** + 18 字节 Top-K 3（iPhone 18 Pro **8.2×+ 实时**） |
| **FP16 硬件数值稳定性** | 不适用 | `<\|im_start\|>` 处下溢归零（`1/34480 < 2⁻¹⁴` FTZ） | **`SafeFTZMaxAbsRMSNorm`**，覆盖 FP16 全动态范围（`\|x\| ≤ 65,504`） |
| **内存占用（`2048` 窗）** | 远端 | 编码器与解码器始终同时常驻 | **混合 6/4-bit + 错峰（`--staggered`）+ `pread` 词嵌入**（常驻 scale 仅 `~304 KiB`） |
| **跨段说话人一致性** | 需整场合并上传 | 单窗匿名编号跨段互换 | **内置 `MossSuffixAnchorBridge`** 原生跨段对齐，时间轴 0 偏移 |

---

## 量化与真机 ANE 实测验证

在 **iPhone 18 Pro（`h19p`，iOS 27.3）** 真机上完成了 **278 条真实 Apple Watch 录音（累计 110 分钟）** 24 小时连续压测，并同步通过 `coreai-build` 离线 ANE 算子放置校验。

| 验证项目 | 实测结果 |
| :--- | :--- |
| **iPhone 18 Pro ANE 端到端速度** | 活跃平均 **`RTF = 0.122`（~8.2× 实时）** · `p50 = 0.122` · `p90 = 0.192` · `p99 = 0.288` · `max = 0.309` |
| **长稳压测（278 条真实录音 / 110 分钟）** | **0 报错 / 崩溃 / OOM**，**0 数字乱码 / 死循环退化** |
| **缓存热加载（`AIModelCache.default`）** | **`261–358 ms`** |
| **内存占用（标准 / 错峰模式）** | 标准：常驻 `~1.16 GiB` · 活跃中位 `1,881 MiB` · 峰值 `2,333 MiB`（`mmap` 词嵌入 `< 3 MiB`）· 错峰（`--staggered`）：**峰值内存降 `~350–450 MiB`** |
| **`audio_encoder.aimodel` ANE vs CPU 对齐** | `212–324 ms` / 30s 块 · **余弦相似度 `0.9988`** |
| **`audio_encoder.h19p.aimodelc`（v3，`coreai-build`）** | **PASS** — `229.1 MiB`（`UInt6` `g = 16` + 按头 `key` SDPA；编译后 `256.3 MiB`，编译 **`102.0 s`，较 v2 快 `-27.3%`**；100% ANE `mps.fullyPlacedOnANE` + `mps.noGPUActivity`，`0 metallib`） |
| **`decoder.h19p.aimodelc`（v3，`coreai-build`）** | **PASS** — `380.7 MiB`（混合 `UInt6` 注意力/边界层 + `UInt4` 中间 FFN；编译后 `442.1 MiB`，`104.8 s`），**5/5 入口 100% ANE**（`prefill_2048_{8,16,64,128}` + 含 Top-K 3 的融合 `extend_2048_8`），含 `SafeFTZMaxAbsRMSNorm` |
| **v3 vs v2 受控 ANE A/B（83 条 + 50s 多人长对话）** | 编码器 **`158.1 ms` vs `234.6 ms`（`-32.6%`）** · 83 条端到端 **`-6.35%`**（`RTF 0.1216 → 0.1138`）· 编码向量 **`cos = 1.000000`** 字节级一致 · **83/83 文本 / 说话人 / 时间戳 100% 零差异**（`EN WER 2.59%`，偏移 `0.000 s`） |
| **Swift 80-mel 前端与分词器对齐** | `maxAbsErr = 0.000381`（Float16 ULP 以内）· Prompt 逐 token 与 HF `MossTranscribeDiarizeProcessor` **`482/482`** 完全一致 |

---

## 生产集成示例（Echo）

`MossCoreAI` 已作为端侧语音转写与说话人分离核心集成于 Echo，提供带说话人编号与音频时间戳的结构化输出，支撑波形同步高亮回放与基于原声引用的对话摘要（下方截图使用虚构演示数据）。

<table>
  <tr>
    <td align="center"><img src="docs/assets/echo-home.png" width="210" alt="Echo 回听表盘与时间线"/><br/><sub><b>回听表盘与时间线</b><br/>手表实时缓冲与每日对话流</sub></td>
    <td align="center"><img src="docs/assets/echo-diarized-transcript.png" width="210" alt="多说话人分离与句级时间戳"/><br/><sub><b>多说话人分离原文</b><br/>说话人标注与精准音频时间戳</sub></td>
    <td align="center"><img src="docs/assets/echo-synced-playback.png" width="210" alt="波形同步高亮回放"/><br/><sub><b>音文同步回放</b><br/>实时波形与逐句高亮定位</sub></td>
    <td align="center"><img src="docs/assets/echo-summary.png" width="210" alt="关键时刻与引用摘要"/><br/><sub><b>关键时刻与要点</b><br/>基于时间戳的原声跳转与引用</sub></td>
  </tr>
</table>

---

## 模型架构与组件构成

基于 [`OpenMOSS-Team/MOSS-Transcribe-Diarize`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)（`e6d68cdfcddbdad1a7e8454f0cb859cad76e2502`，Apache-2.0）、锁定版本的 [`apple/coreai-models`](https://github.com/apple/coreai-models)（`f6657f71417cf52ed68e940e4a237beb56c20f09`）与 `coreai-torch 0.4.3` 导出。全部 10 个 v3 文件合计 **`769.3 MiB`**（`806,667,177` 字节；Hugging Face 上的 `v1/`、`v2/` 目录继续完整保留以兼容旧版客户端），默认 **`2048` token 上下文**（每窗约 55–60 秒，导出脚本另支持 `1024` / `4096`）：

1. **`audio_encoder.aimodel`（`229.1 MiB`，6-bit `g = 16` 分组 KMeans + 按头 `key` 双向 SDPA）**
   - 24 层 Whisper-medium 音频编码器（`d_model = 1024`，16 头）+ 2 层步长 2 卷积前端 + 4× 时序合并 MLP 适配器（`4096 → 2048 → 1024`），重写为 ANE 原生 `BC1S` 布局（`Conv2d` + `SafeMaxAbsLayerNorm` + 单次共享 K 转置的按头 `key` `BidirectionalSDPA`）。ANE 编码提速 **-32.6%**、`h19p` 编译提速 **-27.3%**，输出与 `v2` `cos = 1.000000` 字节级零损。
   - 固定 30 秒分块输入（`mel_features: [1, 80, 1, 3000]` FP16 → `audio_embeds: [1, 375, 1, 1024]` FP16）。
   - 标准 **80-bin Whisper log-mel 前端**，经 AMX `cblas_sgemm` 与 `vImageConvert_PlanarFtoPlanar16F` 硬件加速（`16 kHz`、`n_fft = 400`、`hop_length = 160`、Slaney mel、周期 Hann 窗、镜像填充；需**先**把原始 PCM 右补零到 `480,000` 采样再算 STFT 与 log10 归一化）。每块有效 token 数为 `((num_samples - 1) // 1280) + 1`。
2. **`decoder.aimodel`（`380.7 MiB`，选择性混合 6-bit 注意力/边界层 + 4-bit 中间 FFN）**
   - 28 层 `Qwen3-0.6B` Transformer 主干（`hidden = 1024`，GQA 16Q / 8KV，`ctx = 2048`），内置 `SafeFTZMaxAbsRMSNorm`；注意力投影、边界层 `0, 1, 26, 27` 与 `lm_head` 保持 6-bit，仅中间层 FFN（`2..25`）使用 4-bit `g = 8` 调色板量化。
   - **拆分预填充 + 融合 100%-ANE 入口（`prefill_2048_{8,16,64,128}` + `extend_2048_8`）**：非末块 Prompt 走纯主干 `prefill`（彻底跳过 151,936 词表 `lm_head` 扫描），末块与自回归解码走融合 `extend_2048_8`，在同一 ANE 区域内完成纯 FP16 `causal_mask`、状态化 `interleave=8` KV Cache、活跃槽位切片、6-bit 单行 `lm_head`、纯 FP16 两级 `amax + where + amin` 精确 argmax（`1187 × 128`）以及 FP16 安全 Top-3 声学候选输出（`next_token_topk`，18 字节）。Swift 运行时自动探测 v2/v3 特性并 100% 向下兼容 v1 `extend_2048_{8,16,64}` 及早期解耦模型包。
3. **`embed_tokens.safetensors`（`148.7 MiB`，按行对称 int8 + FP16 scale）**
   - CPU 侧有界内存 POSIX `pread` + `SIMD8` 按需查表（常驻 scale 仅 `~304 KiB`，零逐 token 堆分配）。
4. **`tokenizer/`（`10.9 MiB`）**
   - 内嵌 Hugging Face `tokenizer.json` + `tokenizer_config.json`，强类型 `Decodable` 快速离线 Byte-Level BPE 分词（`<|audio_start|> = 151669`、`<|audio_end|> = 151670`、`<|audio_pad|> = 151671`）。

---

## Prompt 与输出格式

上游模型支持 50 多种语言、多说话人分离（`[S01]`、`[S02]`…）、插话重叠时间戳与每 5 秒数字时间锚点（`12.5 tok/s`）。内置转写指令（[`MossTranscriptStreamParser.swift`](Sources/MossCoreAI/MossTranscriptStreamParser.swift)）提供中文（默认）和英文（`--en` / `MossTranscribeOptions(preferChinesePrompt: false)`），切换指令语言不会限制输入语种或触发翻译。

### 中文指令（默认）

```text
请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。
```

### 英文指令（`--en`）

```text
Transcribe the audio. For each segment, start with the timestamp and speaker ID ([S01], [S02], [S03], ...), then the spoken text, and end with the segment timestamp.
```

### 原始输出格式

每段格式为 `[开始秒数][说话人编号]正文[结束秒数]`（保留插话重叠区间）。说话人编号默认在单窗内匿名局部有效，跨段连续对话可通过 `MossSuffixAnchorBridge` 或外部声纹模型对齐：

```text
[0.06][S01] Where should we meet on Saturday morning?[1.92][2.62][S02] Meet me at the lighthouse at six thirty. I will bring the camera.[6.36]
```

<details>
<summary>跨语种指令说明（使用 <code>--en</code> 转写中文音频）</summary>

在普通话合成对话上，中英文指令均输出中文原文（`[0.00][S01]周六的拍摄，在哪里集合？[2.52][3.17][S02]早上六点半，在东塔下见，我会在赏象街。[7.11]`）。专有名词与地名建议在下游结合术语表校正。

</details>

---

## 快速开始

### 1. 下载已校验模型包

ANE 推理需要含 Core AI SDK 的 Xcode，以及 **iOS 27+** 真机或 **macOS 27+** Apple Silicon Mac。若仅测试解析器、80-mel 前端、分词器、净化器与尾置锚点桥接，克隆后直接运行 `swift test` 即可（支持 **macOS 14+ / iOS 17+**，无需权重）。

```bash
git clone https://github.com/elloray/moss-on-iphone.git
cd moss-on-iphone
./scripts/download_model.sh
```

脚本从 [Hugging Face 固定修订（`v3`）](https://huggingface.co/Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE/tree/107bdb2845d7c63a6210ad5f0f3601d7a57a0a3c/v3/moss-transcribe-diarize-0.9b)拉取 v3 按头 `key` 编码器 + 拆分预填充 + Top-K 模型包（`769.3 MiB`），并对清单与全部文件执行 SHA-256 校验（国内网络可加前缀 `HF_ENDPOINT=https://hf-mirror.com`；`v1/` 与 `v2/` 目录保持不动以兼容旧版客户端）。原地升级旧版模型包时，先更新 `MossCoreAI`，再执行 `./scripts/download_model.sh /已有模型目录`，脚本会自动复用未变更文件（从 `v2 → v3` 仅增量拉取 `audio_encoder.aimodel`）。

### 2. 使用 macOS 命令行（`moss-cli`）

首次运行会触发 Core AI ANE 离线特化编译并持久化缓存（约 2–3 分钟），之后热加载仅需 `261–358 ms`。`[ready]` 行会打印 `fused=true`、`splitPrefill=true`、`topK=true` 与 `staggered=true|false`：

```bash
# 标准模式（编解码双驻留）并输出原生 ANE Top-K 低置信声学候选
swift run -c release moss-cli --model ./models/moss-transcribe-diarize-0.9b --topk dialogue.wav

# 低内存错峰模式（峰值内存降 ~350–450 MiB，零精度损失）
swift run -c release moss-cli --model ./models/moss-transcribe-diarize-0.9b --staggered --en --raw dialogue.wav
```

格式化输出示例：

```text
[000.06-001.92][S01] Where should we meet on Saturday morning?
[002.62-006.36][S02] Meet me at the lighthouse at six thirty. I will bring the camera.
```

### 3. 接入 iOS 27+ / macOS 27+ 工程

<details>
<summary>Swift Package Manager / XcodeGen / Package.swift 配置</summary>

- **Xcode**：**File → Add Package Dependencies…** → 填入 `https://github.com/elloray/moss-on-iphone.git` → 添加 `MossCoreAI` 产品（测速与发布请开启 `-O`）。
- **XcodeGen（`project.yml`）**：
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
- **`Package.swift`**：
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

#### iOS 工程落地推荐模式

1. 将校验后的权重存放在 `URL.applicationSupportDirectory`（排除 iCloud 备份）或共享 App Group 目录。
2. 串行转写复用同一个 `MossCoreAIEngine` 实例。iOS 后台任务传入 `MossLoadOptions(allowCompile: false, staggeredComponents: true)`，避免触发冷编译超时并压低 `~350–450 MiB` 峰值内存，闲置后及时释放引擎。
3. 多段连续对话通过 `MossTranscribeOptions(speakerAnchors:reservedSpeakerIDs:)` 传入前序片段中各说话人的 `1.4–2.5s` 纯人声片段，由 MOSS 原生维持跨段 `[S01]` / `[S02]` 一致性。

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
                print("[MOSS] \(stage)") // 驱动首次冷编译进度条
            }
        }
        let opts = MossTranscribeOptions(
            speakerAnchors: priorAnchors,
            reservedSpeakerIDs: knownSpeakerIDs
        )
        return try await engine!.transcribe(audioFileURL: fileURL, options: opts)
    }

    /// 闲置释放常驻 ANE 内存；下次加载命中系统缓存仅 ~260–360 ms
    func unloadWhenIdle() {
        engine = nil
    }
}
#endif
```

### 4. 独立使用流式解析器、尾置锚点桥接与防循环守卫（iOS 17+ / macOS 14+）

`MossTranscriptStreamParser`、`MossTranscriptAdapter`、`MossSuffixAnchorBridge`、`MossWhisperMel`、`MossTokenizer` 与 `MossTextSanitizer` 均**不依赖 `CoreAI`**：

```swift
import MossCoreAI

var parser = MossTranscriptStreamParser()
var loopGuard = MossTranscriptAdapter.StreamingLoopGuard()

for tokenDelta in stream {
    if loopGuard.feed(tokenDelta) { break }
    for seg in parser.feed(tokenDelta) {
        print("[\(seg.start)-\(seg.end)][\(seg.speaker)] \(seg.text)")
    }
}
let tail = parser.finish(fallbackEndTime: audioDuration)
```

---

## 工程笔记与关键发现

<details>
<summary><strong>1. Apple ANE FP16 FTZ 归零问题与 <code>SafeFTZMaxAbsRMSNorm</code> 修复</strong></summary>

使用 `apple/coreai-models` 默认的 `MaxAbsRMSNorm(floor="add")` 导出 MOSS 0.9B 时，PyTorch 与 CPU 端完全正常，但在真机 ANE 上会退化为全 0 或成串乱吐 `"232223223"`、`"123456789312"` 等数字。

**根因分析**
1. MOSS 0.9B 的 `<|im_start|>` 注意力汇聚 token 在第 2 层激活绝对值峰值达到 **`34,479.5`**（超过 `16,384`）。
2. 默认 `MaxAbsRMSNorm` 计算 `m = amax(|x|) + 1e-4 ≈ 34,480`，其倒数 `rcp(m) = 2.90e-5`。
3. 由于 `2.90e-5` 小于 FP16 最小规格化数（`2⁻¹⁴ = 6.1035e-5`），**Apple ANE 硬件会对 FP16 subnormal 直接 Flush-To-Zero（FTZ）**，导致 `rcp(m) = 0.0`，从第 3 层起 `<|im_start|>` 整条向量被清零。

**修复方案（`SafeFTZMaxAbsRMSNorm` & `SafeMaxAbsLayerNorm`）**
引入 `0.0625`（`1/16`）缩放并改用加法下界（同时规避 `torch.clamp` 在 iOS `h19p` 上触发 `ANECCompileOffline` 编译失败）：

```python
scale = torch.tensor(0.0625, dtype=x.dtype, device=x.device)
m = x.abs().amax(dim=1, keepdim=True) * scale + eps  # m ∈ [1e-4, 4094]
x_scaled = x / m                                     # 1/m >= 2.44e-4（高于 FP16 min-normal 4 倍以上）
# |x_scaled| <= 16 -> x_scaled^2 <= 256（单项平方在 FP16 范围内）
```

在 FP16 全动态范围（`|x| ≤ 65,504`）内彻底消除了真机 ANE 倒数下溢。

</details>

<details>
<summary><strong>2. 100%-ANE 按头编码器注意力、拆分预填充、融合 Top-K 解码与选择性 6/4-bit 混合压缩</strong></summary>

- **按头 `key` 双向注意力编码器（`v3`）**：将 16 头 Whisper 编码器注意力拆为按头 `K^T Q` 矩阵乘并复用单次 `K` 转置（`scripts/echo_encoder_attention.py`），比原整块重排 SDPA 更贴合 Apple ANE SRAM 分块 —— 实测编码耗时降 **-32.6%**（`234.6 → 158.1 ms`）、iPhone `h19p` 编译耗时降 **-27.3%**（`140.3 → 102.0 s`）、83 条音频端到端提速 **-6.35%**，且编码输出与 `v2` `cos = 1.000000` 字节级一致。
- **为什么 100%-ANE 拆分预填充 + 融合 Top-K 解码对 iOS 至关重要**：解耦版 Core AI LLM 导出每解码 1 个 token 需先在 ANE 跑完 `extend`，再额外提交一次 `lm_head`、将 `304 KB` 的 151,936 维 FP16 logits 拷贝回 CPU 做 argmax，并每步从 CPU 回写 `causal_mask`。将非末块 Prompt 拆到纯主干 `prefill_2048_{8,16,64,128}`（彻底省去冗余 151k 词表 `lm_head` 扫描；受控测试显示 `prefill_256` 会让 50s 音频反慢 +105~133 ms 且 `h19p` 编译慢 +35.6%，故保持 `prefill_max_q = 128`），末块与自回归解码保持在单一 `extend_2048_8` ANE 区域（`mps.fullyPlacedOnANE` + `mps.noGPUActivity`），仅回传 4 字节 `[best_block, best_inner]` 与 18 字节 `next_token_topk` FP16 Top-3 候选张量，28 层实权数值逐 token 一致。
- **为什么用「选择性混合精度（6-bit 注意力/边界层 + 4-bit 中间 FFN）+ 错峰加载」替代全 4-bit 量化**：
  - 在 Mac A/B 实测中，全 4-bit 解码器虽能压到 `326.5 MiB`（同样 100%-ANE PASS），但在英文多人对话上**丢失了 `[S02]` 说话人切换**；编码器中间层 FFN 4-bit（`layers 2..21`，省 40 MiB）也会轻微软化音色凝聚度（1/83 单人误分 + 50s 英文切段偏碎）。
  - 保持 Whisper 编码器为 **6-bit `g = 16`**（`229.1 MiB`）、解码器全部注意力投影 / 边界层 `0, 1, 26, 27` / `lm_head` 为 **6-bit**，仅把中间层 FFN（`2..25`）压到 **4-bit `g = 8`**（`380.7 MiB`），整包立减 `134 MiB` 且**中英文转写与说话人切换 100% 逐字一致**；再叠加 `MossLoadOptions(staggeredComponents: true)`（CLI `--staggered`），峰值内存进一步直降 **`~350–450 MiB`**。

</details>

<details>
<summary><strong>3. 跨段原生说话人连贯：尾置音频锚点桥接（<code>MossSuffixAnchorBridge</code>）</strong></summary>

MOSS 的 `[S01]`、`[S02]` 编号仅在单个 2048-token 窗口内有效；连续 30–45 秒分段转写时，只要下一段换了另一位说话人先开口，编号就会互换。

**工作机制（`MossSuffixAnchorBridge`）**
1. 从前序已转写片段中提取最多 3 位规范说话人的干净非重叠单人片段（各 `1.4–2.5s`，可用 `MossTranscriptAdapter.nonOverlappingSpeakerSpans(from:)` 提取）。
2. 在新音频**末尾**拼接 `1.8s` 前置静音 + 各锚点（锚点间 `1.0s` 静音），保证总长 `≤ 58.0s` 留在同一 2048-token 窗口内：
   ```text
   [ 新音频 (0 .. D) ] + [ 1.8s 静音 ] + [ 锚点 S01 (≤2.5s) ] + [ 1.0s 静音 ] + [ 锚点 S02 (≤2.5s) ]
   ```
   锚点会温和对齐到新音频的有效人声 RMS 并做 10 ms 淡入淡出，避免 Whisper 30s 窗内全局 log-mel 归一化把较轻锚点压扁。
3. MOSS 一次解码完成后，`MossSuffixAnchorBridge.resolve(...)` 对尾置锚点区间的输出做精确 1-to-1 最大重叠二分匹配，剥离全部锚点文字、把新音频里的局部编号直接重映射为规范编号，并为未匹配的新增说话人分配高于 `reservedSpeakerIDs` 的不冲突编号。

**为什么选「尾置」而非「前置」**
- 实测前置锚点（`0.7s` 间隔）在「锚点与新音频开头同属一人」的极端边界下会被 MOSS 合并成同一句，存在丢字或锚点文字泄漏风险。
- 尾置 `1.8s` 静音方案在同样最坏边界下仍能清晰切分，**新音频时间戳 `0 .. D` 保持 0 偏移**；并内置静音防泄漏（新音频无语音时返回空）、跨界/无标签自动无锚点重试，以及单局部编号覆盖双锚点时的坍缩保护（拒绝误锁）。

</details>

<details>
<summary><strong>4. 提示词与热词须知：保持官方纯净指令</strong></summary>

- 尽管上游模型支持热词提示，但在量化 0.9B 解码器 Prompt 末尾追加 `热词提示：...` 时，低信噪比或纯噪音片段易诱发围绕热词编造整段幻觉内容。
- 建议始终保持默认官方指令不变，把领域术语表与专名纠错放在下游后处理或摘要阶段完成。

</details>

<details>
<summary><strong>5. 运行时防护与长音频分窗策略</strong></summary>

- **测速与发布使用 `-O`（`Release`）构建**（尤其是兼容旧版非融合模型包时，Debug 下 CPU 扫描 151,936 logits 会显著变慢）。
- **首次冷编译与缓存策略**：设备首次加载 `.aimodel` 时 Core AI 会编译硬件专属 ANE 字节码（约 2–3 分钟；引擎先编译较重的 Decoder 再加载 Encoder 以压低 8 GB 机型峰值内存）并持久化到 `AIModelCache.default`，后续热加载仅 `261–358 ms`。
- **内置解码防护**：
  - 按音频时长动态缩放 Token 上限（`ctx = 2048` 时 `min(1152, max(128, ceil(秒数 * 28)))`），避免短噪音段空转；
  - `MossTextSanitizer.degenerateCycleTrimCount` 实时拦截周期 `1...24` 的 Token 死循环；
  - `MossTranscriptAdapter.StreamingLoopGuard` 拦截连续重复句（`≥ 4`）、纯数字锚点回声（`≥ 3`）与密集空标签循环（间隔 `≤ 1.0s` 连续 4 段即停），同时宽容稀疏咳嗽间隔（最多 7 段）；
  - `MossTranscriptAdapter.sanitizeSegments` 自动净化中英文拟声词（`[笑声]`、`[Laughter]`、`[coughs]`、`(cough)`）、纯标点碎片、内嵌数字回声（如 `"2530"`）与偶发拒答模板。
- **超长音频（`> 60.5s`）**：在静默边界切分为 56–60.5s 窗口并隔离各窗匿名编号（避免第 2 窗 `S01` 盲并入第 1 窗 `S01`）；跨窗合并可通过 `MossSuffixAnchorBridge` 原生桥接，或结合 `MossTranscriptAdapter.nonOverlappingSpeakerSpans(from:)` 送入外部声纹模型（如 CAM++）。

</details>

---

## 从头复现权重导出与运行测试

完整导出需要 Apple Silicon Mac、`hf` 命令行工具、`uv`（或已就绪的 Python 环境）、`coreai-torch 0.4.3` 以及锁定版本的 [`apple/coreai-models`](https://github.com/apple/coreai-models)（`f6657f71417cf52ed68e940e4a237beb56c20f09`）：

```bash
# 1. 拉取上游 OpenMOSS-Team/MOSS-Transcribe-Diarize 权重快照
hf download OpenMOSS-Team/MOSS-Transcribe-Diarize \
  --revision e6d68cdfcddbdad1a7e8454f0cb859cad76e2502 \
  --local-dir ./build/deps/moss-transcribe-diarize-hf

# 2. 导出 v3 6-bit 按头 key 编码器 + 混合 6/4-bit SafeFTZ 拆分预填充 + Top-K 3 解码器 + int8 词嵌入 + 分词器
./scripts/export_coreai_moss_asr.sh ./build/models/moss-transcribe-diarize-0.9b

# 3. 运行 Swift 单元测试（16 项测试，无需模型权重）
swift test
```

可设置 `MOSS_HF_DIR` 与 `COREAI_MODELS_DIR` 复用已有本地快照与工具链。导出脚本（`scripts/export_coreai_moss_asr.py`）支持参数：`--context 1024|2048|4096`、`--encoder-bits 6|8`、`--encoder-attention key|original|query`、`--encoder-head-group 1`、`--backbone-bits 6`、`--ffn-bits 0|4`、`--lm-head-bits 6`、`--export-topk 0|3`、`--prefill-max-q 128|256`、`--no-split-prefill`、`--encoder-only`、`--decoder-only`。

---

## 仓库目录结构

```text
├── Package.swift
├── Sources/
│   ├── MossCoreAI/
│   │   ├── MossCoreAIEngine.swift           # Core AI ANE 原生推理 Actor（拆分预填充 + 融合 Top-K + 错峰加载 + 锚点桥接）
│   │   ├── MossWhisperMel.swift             # AMX cblas_sgemm + vImage FP16 80-mel 前端 + 30s 打包器 + 静默切窗
│   │   ├── MossTokenizer.swift              # 进程级缓存强类型 Decodable BPE 分词器 + O(1) 增量 UTF-8 + 5s 时间锚点
│   │   ├── MossMappedEmbeddings.swift       # 有界内存 POSIX pread + SIMD8 对称 int8 + FP16 词嵌入读取器
│   │   ├── MossTranscriptStreamParser.swift # 零正则流式解析器、适配器、循环守卫与 MossSuffixAnchorBridge
│   │   ├── MossTextSanitizer.swift          # 拟声词、周期循环、数字回声与拒答净化
│   │   └── MossError.swift
│   └── moss-cli/
│       └── main.swift                       # macOS 27+ 命令行转写、说话人分离与 --topk 候选查看工具
├── Tests/MossCoreAITests/
│   └── MossCoreAITests.swift                # 16 项单元测试（Mel、强类型/缓存/增量分词、解析器、pread SIMD8、尾置锚点）
├── docs/assets/                             # 生产集成示例截图（虚构演示数据）
├── scripts/
│   ├── echo_encoder_attention.py            # Whisper 编码器按头 key 双向 SDPA（ANE 编码提速 32.6%）
│   ├── export_coreai_moss_asr.py            # PyTorch -> Core AI v3 导出器（SafeFTZ + 按头 key + 混合 6/4-bit + 拆分预填充 + Top-K 3）
│   ├── export_coreai_moss_asr.sh            # 一键导出封装脚本
│   └── download_model.sh                    # SHA-256 校验 Hugging Face v3 下载与原地增量升级脚本
├── LICENSE                                  # Apache-2.0
└── NOTICE
```

---

## 开源协议与引用

本项目基于 **Apache License 2.0** 开源，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。

- 上游模型：[`OpenMOSS-Team/MOSS-Transcribe-Diarize`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)（**OpenMOSS-Team / MOSI.AI**，Apache-2.0）
- 转换工具链：[`apple/coreai-models`](https://github.com/apple/coreai-models)（BSD-3-Clause）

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
