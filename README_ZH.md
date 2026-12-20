# MOSS on iPhone

[English](README.md) · [快速开始](#快速开始) · [中英文提示词](#prompt-与输出格式) · [预导出权重](https://huggingface.co/Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE)

我想直接在 iPhone 上把 Apple Watch 录下的对话整理成文字，能看出**谁在什么时候说了什么**，录音也不用上传。于是我把 [MOSS-Transcribe-Diarize 0.9B](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) 移植到了 Apple Neural Engine 上。

这是我在 Echo 里实际落地的端侧工程版，不只是简单把上游权重转成 Core AI 格式。为了让 0.9B 多人分离模型能在 iPhone 前后台长期稳定运行，这个仓库还做了几项关键的增量工程：修复 Apple ANE 的 FP16 下溢归零问题（`SafeFTZMaxAbsRMSNorm`）、将 `causal_mask` / 6-bit `lm_head` / 两级纯 FP16 argmax 全链路融进单一 100%-ANE 计算图以规避 iOS 后台限频、加入编解码错峰加载（`--staggered`，峰值内存立省约 350–450 MiB 且零精度损失）、实现尾置音频锚点桥接（`MossSuffixAnchorBridge`，无需外部声纹模型即可跨段保持 `[S01]` / `[S02]` 一致），并配套零正则流式解析、防幻觉死循环守卫与原生 80-mel 前端。

仓库提供 Swift 库 `MossCoreAI`、macOS 命令行工具 `moss-cli` 和完整导出脚本。下载一次 **903.2 MiB** 的模型后，iPhone 和 Apple 芯片 Mac 都能完全离线转写、区分说话人并保留插话时重叠的时间戳。

---

## 核心规格一览

- **上游模型**：[`OpenMOSS-Team/MOSS-Transcribe-Diarize`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)（`e6d68cdfcddbdad1a7e8454f0cb859cad76e2502`，Apache-2.0）
- **模型体积**：10 个模型文件合计 **`903.2 MiB`**（`947,068,020` 字节）
- **上下文窗口**：**`2048` tokens**（每窗约 55–60 秒，导出脚本另支持 `1024` / `4096`）
- **目标硬件**：8 GB+ iPhone（iPhone 15 Pro / 16 / 17 / 18 Pro，iOS 27+）与 Apple Silicon Mac（macOS 27+）。流式解析器、净化器、分词器、80-mel 前端与尾置锚点桥接器可独立运行于 **iOS 17+ / macOS 14+**
- **100%-ANE 单次融合解码**：图内纯 FP16 `causal_mask` + 28 层 `SafeFTZMaxAbsRMSNorm` + 6-bit 单行 `lm_head` + 纯 FP16 两级 argmax（`1187 × 128`）全融合在单一 `mps.fullyPlacedOnANE` + `mps.noGPUActivity` ANE 区域——每 token 提交减半，彻底消除 304 KB logits 回传与 CPU argmax，规避 iOS 后台 CPU/GPU 限频
- **内存占用与错峰加载**：常驻 `~1.16 GiB` · 活跃中位 `1,881 MiB` · 峰值 `2,333 MiB`（`mmap` int8 词嵌入常驻 `< 3 MiB`）。开启 **`staggeredComponents: true`**（`--staggered`）可让编码器与解码器互斥加载，峰值内存立省 **`~350–450 MiB`** 且零精度损失，适配 iOS 后台低内存预算
- **原生跨段说话人连贯**：内置 **`MossSuffixAnchorBridge`**，在 2048-token 单窗末尾追加短锚点人声（`1.8s` 静音 + `≤2.5s` 片段），由 MOSS 自身完成跨段 `[S01]` / `[S02]` 身份对齐，时间轴零偏移、无需外部声纹模型
- **iPhone 18 Pro ANE 实测速度**：278 条真实录音（110 分钟）**平均 `RTF = 0.122`（~8.2 倍实时）**，缓存热加载 **`261–358 ms`**
- **语音能力**：上游支持 50 多种语言，可进行多说话人分离（`[S01]`、`[S02]`…）、重叠时间戳（插话保留）与每 5 秒数字时间锚点（`12.5 tok/s`）

---

## 我在 Echo 里怎么用它

在 Echo（回声）里，点一下转写原文就能跳到对应的录音。这个库提供文字、说话人编号和时间戳。图中的人名、回放界面和摘要由 Echo 提供，截图使用虚构的演示数据。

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

基于锁定版本的 [`apple/coreai-models`](https://github.com/apple/coreai-models)（`f6657f71417cf52ed68e940e4a237beb56c20f09`）与 `coreai-torch 0.4.3` 导出：

1. **`audio_encoder.aimodel`（`308.2 MiB`，8-bit 分组 KMeans 调色板量化）**：
   - 24 层 Whisper-medium 音频编码器（`d_model = 1024`，16 头）+ 2 层步长 2 卷积前端 + 4× 时序合并 MLP 适配器（`4096 -> 2048 -> 1024`），重写为 ANE 原生 `BC1S` 布局（`Conv2d` + `SafeMaxAbsLayerNorm` + `BidirectionalSDPA`）。
   - 固定 30 秒分块输入（`mel_features: [1, 80, 1, 3000]` FP16 → `audio_embeds: [1, 375, 1, 1024]` FP16）。
   - 标准 **80-bin Whisper log-mel 前端**（`16 kHz`、`n_fft = 400`、`hop_length = 160`、Slaney mel、周期 Hann 窗、镜像填充；需**先**把原始 PCM 右补零到 `480,000` 采样再算 STFT 与 log10 归一化）。每块有效 token 数为 `((num_samples - 1) // 1280) + 1`。
2. **`decoder.aimodel`（`435.5 MiB`，6-bit 分组 KMeans 调色板量化）**：
   - 28 层 `Qwen3-0.6B` Transformer 主干（`hidden = 1024`，GQA 16Q / 8KV，`ctx = 2048`），内置抗 ANE FP16-FTZ 的 `SafeFTZMaxAbsRMSNorm`。
   - **单次 100%-ANE 融合解码（`extend_2048_8`、`extend_2048_16`、`extend_2048_64`）**：将图内纯 FP16 `causal_mask`、28 层 backbone + `interleave=8` KV Cache、活跃槽位切片、6-bit 单行 `lm_head`（`Conv2d 1024 -> 151936`）以及纯 FP16 两级 `amax + where + amin` 精确 argmax（`1187 × 128`）全部融进同一个 `mps.fullyPlacedOnANE` + `mps.noGPUActivity` ANE 区域，仅输出 4 字节 `[best_block, best_inner]` FP16 对——每 token ANE 提交次数直接减半，彻底消除外部 mask 写入、304 KB logits 回传与 CPU 15 万维 argmax（Swift 推理端自动识别，同时向下兼容旧版解耦 `extend + lm_head` 模型包）。
3. **`embed_tokens.safetensors`（`148.7 MiB`，按行对称 int8 + FP16 scale）**：
   - CPU 侧零拷贝 `mmap` 按需查表（常驻内存 `< 3 MiB`）。
4. **`tokenizer/`（`10.9 MiB`）**：
   - 内嵌 Hugging Face `tokenizer.json` + `tokenizer_config.json`，100% 离线 Byte-Level BPE 分词（`<|audio_start|> = 151669`、`<|audio_end|> = 151670`、`<|audio_pad|> = 151671`）。

---

## Prompt 与输出格式

[内置的转写指令](Sources/MossCoreAI/MossTranscriptStreamParser.swift)有中文和英文两种。默认使用中文，加 `--en` 可切换为英文。这个选项只切换指令语言，不指定录音语言，也不要求翻译。模型在音频 token 序列中每 5 秒插入一个数字时间锚点，然后接收指令。

### 中文指令（默认）

```text
请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。
```

### 英文指令（`--en`）

```text
Transcribe the audio. For each segment, start with the timestamp and speaker ID ([S01], [S02], [S03], ...), then the spoken text, and end with the segment timestamp.
```

Swift 调用时可传入 `MossTranscribeOptions(preferChinesePrompt: false)`。在命令行中，可以同时加上 `--raw` 查看解码器原始输出。

```bash
swift run -c release moss-cli --model ./models/moss-transcribe-diarize-0.9b --en --raw dialogue.wav
```

### 原始输出

下面是在 Mac 上用两种合成音色转写英文对话的实际输出。每段格式为 `[开始秒数][说话人编号]正文[结束秒数]`。

```text
[0.06][S01] Where should we meet on Saturday morning?[1.92][2.62][S02] Meet me at the lighthouse at six thirty. I will bring the camera.[6.36]
```

插话时两段时间可以重叠。`S01`、`S02` 是单个窗口内的匿名编号。长录音分窗后，同一个人可能在下一窗获得新的编号。

<details>
<summary>用英文指令转写中文录音，会发生什么？</summary>

在一段普通话合成对话上，两种指令都输出了相同的中文原文。第一句识别正确，第二句有误，例如把「灯塔」听成了「东塔」。人名、地名等关键信息建议回听核对。

```text
[0.00][S01]周六的拍摄，在哪里集合？[2.52][3.17][S02]早上六点半，在东塔下见，我会在赏象街。[7.11]
```

</details>

---

## 快速开始

### 1. 获取代码和模型

推理需要带 Core AI SDK 的 Xcode、iOS 27+ 真机或 macOS 27+ 的 Apple 芯片 Mac。下载脚本使用 Python 3 和 curl。只想测试流式解析、音频前端等组件，可以克隆仓库后直接运行 `swift test`，无需权重。

```bash
git clone https://github.com/elloray/moss-on-iphone.git
cd moss-on-iphone
./scripts/download_model.sh
```

脚本从 [Hugging Face](https://huggingface.co/Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE/tree/56236d410689ee5c99243761c491810ddee2f0e9/v1/moss-transcribe-diarize-0.9b) 下载固定版本的融合解码模型包，校验清单和每个文件的 SHA-256。使用国内镜像时，在命令前加 `HF_ENDPOINT=https://hf-mirror.com`。

原地升级旧版模型包时，先更新 Swift 推理库，再运行 `./scripts/download_model.sh /已有模型目录`。脚本只下载缺失或有变化的文件。命令行工具加载融合解码器后，`[ready]` 日志会显示 `fused=true`。低内存或 iOS 后台场景可传 `--staggered`（Swift 侧传 `MossLoadOptions(staggeredComponents: true)`）开启编解码错峰加载——先仅驻留编码器完成全部分窗编码、立即释放编码器（`308 MiB`）后再仅加载解码器，峰值内存可降约 `350–450 MiB` 且零精度损失。

### 2. 在 Mac 上转写一段录音

把 `dialogue.wav` 换成本地录音路径。首次加载可能需要几分钟，Core AI 会缓存编译结果。

```bash
swift run -c release moss-cli --model ./models/moss-transcribe-diarize-0.9b dialogue.wav
```

上面那段双人对话的格式化输出如下。

```text
[000.06-001.92][S01] Where should we meet on Saturday morning?
[002.62-006.36][S02] Meet me at the lighthouse at six thirty. I will bring the camera.
```

### 3. 接入现有 iOS 27+ / macOS 27+ 工程

#### 方式 A：Xcode 直接添加 Swift Package
1. 在 Xcode 菜单选择 **File → Add Package Dependencies…**，填入 `https://github.com/elloray/moss-on-iphone.git`。
2. 将 **`MossCoreAI`** 库添加到你的 iOS App Target（真机 ANE 推理需 iOS 27.0+；如需兼容模拟器或更低系统版本，用 `#if canImport(CoreAI)` + `@available(iOS 27.0, *)` 即可无痛编译）。
3. 真机测速与发版请确保开启 Swift 优化（`SWIFT_OPTIMIZATION_LEVEL = -O`）。

#### 方式 B：`XcodeGen`（`project.yml`）
```yaml
packages:
  MossCoreAI:
    url: https://github.com/elloray/moss-on-iphone.git
    from: "1.0.0"
    # 本地联调也可直接指向本地路径：
    # path: ../moss-on-iphone

targets:
  YourApp:
    dependencies:
      - package: MossCoreAI
        product: MossCoreAI
```

#### 方式 C：`Package.swift`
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

#### iOS 工程落地推荐模式
1. 优先复用已校验的相同模型。获得同一 App Group 授权的应用可以共用一份权重。单个应用可以按需下载到 `Application Support` 目录，并排除 iCloud 备份。
2. 串行转写时复用同一个 `MossCoreAIEngine` 实例。iOS 后台任务传入 `MossLoadOptions(allowCompile: false, staggeredComponents: true)`，既避免后台触发冷编译，又能把峰值内存压低 `~350–450 MiB`；闲置后释放引擎。
3. 多段连续对话中，可通过 `MossTranscribeOptions(speakerAnchors:reservedSpeakerIDs:)` 传入前序片段中各说话人的 `1.5–2.5s` 纯人声片段，由 MOSS 原生保持跨段 `[S01]` / `[S02]` 一致性。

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
                print("[MOSS] \(stage)") // 可用于驱动首次冷编译进度条
            }
        }
        let opts = MossTranscribeOptions(
            speakerAnchors: priorAnchors,
            reservedSpeakerIDs: knownSpeakerIDs
        )
        return try await engine!.transcribe(audioFileURL: fileURL, options: opts)
    }

    /// 闲置释放常驻内存；下次加载命中系统缓存仅 ~260–360 ms
    func unloadWhenIdle() {
        engine = nil
    }
}
#endif
```

### 4. 独立使用流式解析器、尾置锚点桥接与防循环守卫（iOS 17+ / macOS 14+）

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

## 量化与真机 ANE 实测验证汇总

| 验证项目 | 实测结果 |
|---|---|
| iPhone 18 Pro（`h19p`，iOS 27.3）ANE 24h 全量压测 | **278 条真实 Apple Watch 录音（110 分钟音频）**，**0 报错 / 崩溃 / OOM**，**0 数字乱码 / 死循环**，活跃平均 **`RTF 0.122`**（**8.2 倍实时**，`p50 = 0.122`，`p90 = 0.192`，`p99 = 0.288`，`max = 0.309`） |
| 缓存热加载（`AIModelCache.default`） | **`261–358 ms`**，常驻 `~1.16 GiB`，活跃中位 `1,881 MiB`（峰值 `2,333 MiB`） |
| `audio_encoder.aimodel`（iPhone 18 Pro ANE vs CPU） | `212–324 ms` / 30s 块，**余弦相似度 `0.9988`** |
| `audio_encoder.h19p.aimodelc`（`coreai-build` 离线校验） | **PASS** — `148` 个 `UInt8` LUT `conv2d` 算子（`310.6M` 权重） |
| `decoder.h19p.aimodelc`（`coreai-build` 离线校验） | **PASS** — `591` 个 `UInt6` LUT `conv2d` 算子（`596.0M` 权重），3 个 100%-ANE 融合入口（`mps.fullyPlacedOnANE` + `mps.noGPUActivity`），含 `SafeFTZMaxAbsRMSNorm` |
| Swift 80-mel 前端与分词器对齐 | `maxAbsErr = 0.000381`（Float16 ULP 以内），Prompt 逐 token 与 HF `MossTranscribeDiarizeProcessor` `482/482` 完全一致 |

---

## 使用须知与关键工程发现

<details>
<summary><strong>1. 关键工程发现：Apple ANE FP16 FTZ 归零问题与 <code>SafeFTZMaxAbsRMSNorm</code> 修复</strong></summary>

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

在 FP16 全动态范围（`|x| ≤ 65,504`）内避免了真机测试中观察到的倒数下溢问题。

</details>

<details>
<summary><strong>2. 提示词与热词须知：请勿在 MOSS Prompt 末尾拼接热词列表</strong></summary>

- [上游模型](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)支持热词提示。本项目的量化解码器默认使用内置转写指令。
- 若在 Prompt 末尾追加 `热词提示：...`，在低信噪比或纯噪音片段上容易诱发 0.9B 解码器围绕热词脑补整段虚构内容。
- **建议**：始终保持官方纯净指令（`MossCoreAIEngine` 已默认如此），把领域术语表与专名纠错放在下游后处理或总结模型阶段完成。

</details>

<details>
<summary><strong>3. 部署、性能与运行时保护须知</strong></summary>

- **测速和发布时使用 `-O`（`Release`）构建**。融合解码器在 ANE 上执行 argmax。旧版模型包仍由 CPU 遍历 151,936 个候选值，Debug 构建下这一步会明显变慢。
- **首次冷编译耗时与缓存策略**：设备首次加载 `.aimodel` 时，Core AI 会将其编译为硬件专属 ANE 字节码（约 2–3 分钟；引擎会先编译较重的 Decoder 再加载 Encoder 以压低 8 GB 机型峰值内存），并持久化写入 `AIModelCache.default`，之后每次热加载仅需 `261–358 ms`。后台短任务请传 `MossLoadOptions(allowCompile: false)` 避免后台触发冷编译超时。
- **内置解码防护**：
  - 按音频时长动态缩放 Token 上限（`min(1024, max(128, ceil(秒数 * 28)))`），避免短噪音段空转；
  - `MossTextSanitizer.degenerateCycleTrimCount` 实时拦截周期 `1...24` 的 Token 死循环；
  - `MossTranscriptAdapter.StreamingLoopGuard` 拦截连续重复句（`≥ 4`）、纯数字锚点回声（`≥ 3`）及密集空标签时间循环（间隔 `≤ 1.0s` 连续 4 段即停），同时宽容稀疏咳嗽间隔（最多 7 段）不误截后续语音；
  - `MossTranscriptAdapter.sanitizeSegments` 自动净化中英文拟声词（`[笑声]`、`[Laughter]`、`[clear throat]`、`[coughs]`、`(cough)`）、纯标点碎片、内嵌数字回声（如 `"2530"`）与偶发拒答模板。
- **超长音频（`> 60.5s`）跨窗说话人编号**：长音频会在静默边界切分为多个 56–60.5s 窗口，并自动隔离各窗匿名标签（避免第 2 窗的 `S01` 盲目并入第 1 窗的 `S01`）；跨段连续对话可直接用内置 `MossSuffixAnchorBridge`（见下文）做原生桥接，也可配合 `MossTranscriptAdapter.nonOverlappingSpeakerSpans(from:)` 提取干净的非重叠单人区间送入外部声纹模型（如 CAM++）。

</details>

<details>
<summary><strong>4. 100%-ANE 融合解码、错峰加载与为何坚持 6-bit 而非 4-bit</strong></summary>

- **为什么 100%-ANE 融合解码对 iOS 至关重要**：旧版 Core AI 导出方案每解码 1 个 token 需先在 ANE 跑完 `extend`，再额外提交一次 `lm_head`、将 `304 KB` 的 151,936 维 FP16 logits 拷贝回 CPU 做 argmax，并每步从 CPU 回写 `causal_mask`。在 iOS 后台唤醒或机身温控限频时，CPU/GPU 侧开销会明显拖慢速度。本项目将图内纯 FP16 `causal_mask`、活跃槽位切片、6-bit 单行 `lm_head` 与纯 FP16 两级 `amax + where + amin` argmax（`1187 × 128`）全部融进 `extend_2048_{8,16,64}` 单一 ANE 区域（`mps.fullyPlacedOnANE` + `mps.noGPUActivity`），每步仅回传 4 字节 `[best_block, best_inner]`，28 层实权数值逐 token 一致。
- **为什么用「6-bit + 错峰加载」替代 4-bit 量化**：
  - 在 Mac A/B 实测中，4-bit KMeans 调色板量化虽能把 `decoder.aimodel` 从 `435.5 MiB` 压到 `326.5 MiB`（同样 100%-ANE PASS），但在英文多人对话上**丢失了 `[S02]` 说话人切换**，且专有名词识别退化（如 `Emil` → `Amiel`）。
  - 相比牺牲说话人分离精度，`MossLoadOptions(staggeredComponents: true)`（CLI `--staggered`）利用 MOSS 天然的两阶段特性：先仅加载 `audio_encoder.aimodel`（`308.2 MiB`）编码全部窗口，立即彻底释放编码器后再仅加载 `decoder.aimodel`（`435.5 MiB`）。峰值内存直降 **`~350–450 MiB`**，同时 100% 保留 6-bit 精度。

</details>

<details>
<summary><strong>5. 跨段原生说话人连贯：尾置音频锚点桥接（<code>MossSuffixAnchorBridge</code>）</strong></summary>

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

---

## 从头复现权重导出与运行测试

完整导出需要 Apple 芯片 Mac、`hf` 命令行工具和 `uv`。如果已有上游快照或指定版本的 Apple 工具链，可设置 `MOSS_HF_DIR` 和 `COREAI_MODELS_DIR` 复用。

```bash
# 1. 拉取上游 OpenMOSS-Team/MOSS-Transcribe-Diarize 权重快照
hf download OpenMOSS-Team/MOSS-Transcribe-Diarize \
  --revision e6d68cdfcddbdad1a7e8454f0cb859cad76e2502 \
  --local-dir ./build/deps/moss-transcribe-diarize-hf

# 2. 导出 8-bit 编码器 + 6-bit SafeFTZ 解码器 + int8 mmap 词嵌入 + 分词器
./scripts/export_coreai_moss_asr.sh ./build/models/moss-transcribe-diarize-0.9b

# 3. 运行 Swift 单元测试
swift test
```

---

## 开源协议与引用

本项目基于 **Apache License 2.0** 开源，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。

- 上游模型：[`OpenMOSS-Team/MOSS-Transcribe-Diarize`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)（Apache-2.0）
- 转换工具链：[`apple/coreai-models`](https://github.com/apple/coreai-models)（BSD-3-Clause）
