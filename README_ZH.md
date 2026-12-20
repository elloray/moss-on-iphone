# MOSS-Transcribe-Diarize-CoreAI

**[`OpenMOSS-Team/MOSS-Transcribe-Diarize`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) (0.9B) 的苹果原生 Core AI（iOS 27+ / macOS 27+）ANE 推理引擎、可复现模型导出脚本与无正则流式解析库。**

[English README](README.md) · [Hugging Face 预导出权重（`Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE`）](https://huggingface.co/Ray00000/MOSS-Transcribe-Diarize-0.9B-CoreAI-ANE)

零第三方推理框架，纯原生 Swift + Apple Neural Engine 单次完成**50+ 语种语音转写 + 多说话人分离（`[S01]`、`[S02]`…）+ 句级时间戳 + 重叠插话（crosstalk）保留**，输出紧凑的 `[start][Sxx]text[end]` 格式，整包仅 **`903.2 MiB`**。

---

## 核心规格一览

- **上游模型**：[`OpenMOSS-Team/MOSS-Transcribe-Diarize`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)（`e6d68cdfcddbdad1a7e8454f0cb859cad76e2502`，Apache-2.0）
- **整包体积**：**`903.2 MiB`**（`947,050,660` 字节）
- **上下文窗口**：**`2048` tokens**（单窗容纳 ~55–60 秒连续多人音频并保留 >1,100 输出 token 余量；导出脚本另支持 `1024` / `4096`）
- **目标硬件**：8 GB+ iPhone（iPhone 15 Pro / 16 / 17 / 18 Pro，iOS 27+）与 Apple Silicon Mac（macOS 27+）；流式解析器、净化器、分词器与 80-mel 前端可独立运行于 **iOS 17+ / macOS 14+**
- **内存占用**：常驻 `~1.16 GiB` · 活跃中位 `1.88 GiB` · 峰值 `2.33 GiB`（`mmap` int8 词嵌入常驻 `< 3 MiB`）
- **iPhone 18 Pro ANE 实测速度**：278 条真实录音（110 分钟）**平均 `RTF = 0.122`（~8.2 倍实时）**，缓存热加载 **`261–358 ms`**
- **原生能力**：多说话人分离（`[S01]`、`[S02]`…）、重叠时间戳（插话保留）与每 5 秒数字时间锚点（`12.5 tok/s`）

---

## 产品落地展示（基于 `MossCoreAI`）

本引擎提取自并长期实测于 **Echo（回声）**——一款端侧优先的 iOS / Apple Watch 全天候录音与对话回顾产品（以下为虚构演示数据）：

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
   - **解耦单行 `lm_head`**：4 个 ANE 入口（`extend_2048_8`、`extend_2048_16`、`extend_2048_64` 与单 token `lm_head: [1, 1024, 1, 1] -> [1, 151936, 1, 1]` 6-bit `Conv2d`），避开 Core AI int8 绑定词表编译器限制并降低解码显存开销。
3. **`embed_tokens.safetensors`（`148.7 MiB`，按行对称 int8 + FP16 scale）**：
   - CPU 侧零拷贝 `mmap` 按需查表（常驻内存 `< 3 MiB`）。
4. **`tokenizer/`（`10.9 MiB`）**：
   - 内嵌 Hugging Face `tokenizer.json` + `tokenizer_config.json`，100% 离线 Byte-Level BPE 分词（`<|audio_start|> = 151669`、`<|audio_end|> = 151670`、`<|audio_pad|> = 151671`）。

---

## Prompt 与输出格式

MOSS 会在 `<|audio_pad|>` 序列内每隔 5 秒（按 `12.5 tok/s`）插入数字时间锚点，随后附加标准转写指令：

```text
请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。
```

标准输出格式：

```text
[0.48][S01]Welcome everyone[1.66][12.26][S02]The new transcription pipeline is ready for evaluation[13.81][14.36][S01]Great, include the diarization results in the report[18.76]
```

- `start` 与 `end` 为秒级时间戳（完整保留插话重叠区间）；
- `[S01]`、`[S02]`… 为窗口内匿名说话人编号。

---

## 快速开始

### 1. 下载已验证的预导出权重（`903.2 MiB`）

```bash
# 官方 Hugging Face
./scripts/download_model.sh ./models/moss-transcribe-diarize-0.9b

# 国内镜像加速
HF_ENDPOINT=https://hf-mirror.com ./scripts/download_model.sh ./models/moss-transcribe-diarize-0.9b
```

脚本会自动校验全部文件的 SHA-256 完整性。

### 2. macOS 27+ 命令行直接转写

```bash
swift run -c release moss-cli \
  --model ./models/moss-transcribe-diarize-0.9b \
  /path/to/recording.m4a
```

### 3. 接入现有 iOS 27+ / macOS 27+ 工程

#### 方式 A：Xcode 直接添加 Swift Package
1. 在 Xcode 菜单选择 **File → Add Package Dependencies…**，填入本仓库 GitHub 地址。
2. 将 **`MossCoreAI`** 库添加到你的 iOS App Target（真机 ANE 推理需 iOS 27.0+；如需兼容模拟器或更低系统版本，用 `#if canImport(CoreAI)` + `@available(iOS 27.0, *)` 即可无痛编译）。
3. 真机测速与发版请确保开启 Swift 优化（`SWIFT_OPTIMIZATION_LEVEL = -O`）。

#### 方式 B：`XcodeGen`（`project.yml`）
```yaml
packages:
  MossCoreAI:
    url: https://github.com/elloray/moss-on-iphone.git
    from: "1.0.0"
    # 本地联调也可直接指向本地路径：
    # path: ../MOSS-Transcribe-Diarize-CoreAI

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
1. **模型不要打进 `.app` 安装包**：903 MiB 权重应在 App 内按需从 Hugging Face / 国内镜像下载到 `Application Support` 目录，并标记 `isExcludedFromBackup = true`（避免占满用户 iCloud 备份空间）。
2. **显式管理引擎生命周期**：复用同一个 `MossCoreAIEngine` 实例做串行转写；后台任务传入 `MossLoadOptions(allowCompile: false)`；闲置 60–90 秒后将引用置 `nil` 即可释放 ~1.16 GiB 内存（下次加载命中 `AIModelCache.default` 仅 ~300 ms）：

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
                print("[MOSS] \(stage)") // 可用于驱动首次冷编译进度条
            }
        }
        return try await engine!.transcribe(audioFileURL: fileURL)
        #else
        throw MossASRError.coreAIUnavailable // iOS 模拟器占位降级
        #endif
    }

    /// 闲置释放 ~1.16 GiB 常驻内存；下次加载命中系统缓存仅 ~260–360 ms
    func unloadWhenIdle() {
        engine = nil
    }
}
```

### 4. 独立使用流式解析器与防循环守卫（iOS 17+ / macOS 14+）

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
| `decoder.h19p.aimodelc`（`coreai-build` 离线校验） | **PASS** — `589` 个 `UInt6` LUT `conv2d` 算子（`596.0M` 权重），4 入口，含 `SafeFTZMaxAbsRMSNorm` |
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
# |x_scaled| <= 16 -> x_scaled^2 <= 256（平方和绝不发生 FP16 溢出）
```

在 FP16 全动态范围（`|x| ≤ 65,504`）内彻底根治 ANE FTZ 清零，零精度损失恢复真机效果。

</details>

<details>
<summary><strong>2. 提示词与热词须知：请勿在 MOSS Prompt 末尾拼接热词列表</strong></summary>

- `MOSS-Transcribe-Diarize` 仅在官方标准转写指令上做过 SFT 微调，未针对热词后缀做过训练。
- 若在 Prompt 末尾追加 `热词提示：...`，在低信噪比或纯噪音片段上容易诱发 0.9B 解码器围绕热词脑补整段虚构内容。
- **建议**：始终保持官方纯净指令（`MossCoreAIEngine` 已默认如此），把领域术语表与专名纠错放在下游后处理或总结模型阶段完成。

</details>

<details>
<summary><strong>3. 部署、性能与运行时保护须知</strong></summary>

- **务必使用 `-O`（`Release`）构建测速与发布**：未优化的 `-Onone` Debug 构建会让 CPU 侧 `151,936` 词表的 `Float16` argmax 循环慢约 15 倍。
- **首次冷编译耗时与缓存策略**：设备首次加载 `.aimodel` 时，Core AI 会将其编译为硬件专属 ANE 字节码（约 2–3 分钟；引擎会先编译较重的 Decoder 再加载 Encoder 以压低 8 GB 机型峰值内存），并持久化写入 `AIModelCache.default`，之后每次热加载仅需 `261–358 ms`。后台短任务请传 `MossLoadOptions(allowCompile: false)` 避免后台触发冷编译超时。
- **内置解码防护**：
  - 按音频时长动态缩放 Token 上限（`min(1024, max(128, ceil(秒数 * 28)))`），避免短噪音段空转；
  - `MossTextSanitizer.degenerateCycleTrimCount` 实时拦截周期 `1...24` 的 Token 死循环；
  - `MossTranscriptAdapter.StreamingLoopGuard` 拦截连续重复句（`≥ 4`）、纯数字锚点回声（`≥ 3`）及密集空标签时间循环（间隔 `≤ 1.0s` 连续 4 段即停），同时宽容稀疏咳嗽间隔（最多 7 段）不误截后续语音；
  - `MossTranscriptAdapter.sanitizeSegments` 自动净化中英文拟声词（`[笑声]`、`[Laughter]`、`[clear throat]`、`[coughs]`、`(cough)`）、纯标点碎片、内嵌数字回声（如 `"2530"`）与偶发拒答模板。
- **超长音频（`> 60.5s`）跨窗说话人编号**：长音频会在静默边界切分为多个 56–60.5s 窗口，并自动隔离各窗匿名标签（避免第 2 窗的 `S01` 盲目并入第 1 窗的 `S01`）；如需跨窗合并同一说话人，可用 `MossTranscriptAdapter.nonOverlappingSpeakerSpans(from:)` 提取干净的非重叠单人区间送入外部声纹模型（如 CAM++）。

</details>

---

## 从头复现权重导出与运行测试

```bash
# 1. 拉取上游 OpenMOSS-Team/MOSS-Transcribe-Diarize 权重快照
huggingface-cli download OpenMOSS-Team/MOSS-Transcribe-Diarize \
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
