import AVFoundation
import Darwin
import Foundation
#if canImport(CoreAI)
import CoreAI
#endif

/// Loads and resamples any AVFoundation-supported audio file (`.wav`, `.m4a`, `.caf`, `.mp3`, `.aac`)
/// into 16 kHz mono Float32 PCM in `[-1, 1]` ready for `MossCoreAIEngine`.
public enum MossAudioLoader {
    public static func loadPCM16kMono(from url: URL) throws -> [Float] {
        let file: AVAudioFile
        do {
            file = try AVAudioFile(forReading: url)
        } catch {
            throw MossASRError.audioLoadFailed("Cannot open \(url.lastPathComponent): \(error.localizedDescription)")
        }

        let sourceFormat = file.processingFormat
        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(MossWhisperMel.sampleRate),
            channels: 1,
            interleaved: false
        ) else {
            throw MossASRError.audioLoadFailed("Failed to construct 16 kHz mono Float32 format.")
        }

        let frameCount = AVAudioFrameCount(file.length)
        guard frameCount > 0 else { return [] }

        // Fast path: already 16 kHz mono Float32
        if sourceFormat.sampleRate == targetFormat.sampleRate,
           sourceFormat.channelCount == 1,
           sourceFormat.commonFormat == .pcmFormatFloat32,
           !sourceFormat.isInterleaved {
            guard let buf = AVAudioPCMBuffer(pcmFormat: sourceFormat, frameCapacity: frameCount) else {
                throw MossASRError.audioLoadFailed("Failed to allocate PCM buffer.")
            }
            try file.read(into: buf)
            guard let ch = buf.floatChannelData?[0] else { return [] }
            return Array(UnsafeBufferPointer(start: ch, count: Int(buf.frameLength)))
        }

        guard let converter = AVAudioConverter(from: sourceFormat, to: targetFormat) else {
            throw MossASRError.audioLoadFailed("Cannot create AVAudioConverter to 16 kHz mono Float32.")
        }

        let estimatedOutFrames = AVAudioFrameCount(
            ceil(Double(frameCount) * (targetFormat.sampleRate / max(1.0, sourceFormat.sampleRate))) + 1024
        )
        var output = [Float]()
        output.reserveCapacity(Int(estimatedOutFrames))

        let ioChunk: AVAudioFrameCount = 32_768
        guard let inBuf = AVAudioPCMBuffer(pcmFormat: sourceFormat, frameCapacity: ioChunk),
              let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: ioChunk) else {
            throw MossASRError.audioLoadFailed("Failed to allocate resampling buffers.")
        }

        var reachedEOF = false
        while true {
            var convertError: NSError?
            let status = converter.convert(to: outBuf, error: &convertError) { _, outStatus in
                if reachedEOF {
                    outStatus.pointee = .endOfStream
                    return nil
                }
                do {
                    inBuf.frameLength = 0
                    try file.read(into: inBuf)
                    if inBuf.frameLength == 0 {
                        reachedEOF = true
                        outStatus.pointee = .endOfStream
                        return nil
                    }
                    outStatus.pointee = .haveData
                    return inBuf
                } catch {
                    reachedEOF = true
                    outStatus.pointee = .endOfStream
                    return nil
                }
            }
            if let convertError {
                throw MossASRError.audioLoadFailed(convertError.localizedDescription)
            }
            if outBuf.frameLength > 0, let ch = outBuf.floatChannelData?[0] {
                output.append(contentsOf: UnsafeBufferPointer(start: ch, count: Int(outBuf.frameLength)))
            }
            if status == .endOfStream || status == .error {
                break
            }
        }
        return output
    }
}

/// Configuration for loading a MOSS-Transcribe-Diarize Core AI bundle.
public struct MossLoadOptions: Sendable {
    /// When `false`, only hits pre-existing `AIModelCache.default` specializations (safe for short background tasks).
    public var allowCompile: Bool
    /// Set `true` if loading precompiled `.aimodelc` artifacts directly instead of portable `.aimodel`.
    public var precompiled: Bool
    /// When `true`, loads the audio encoder and decoder strictly one at a time (encode all windows -> release
    /// encoder -> load decoder -> decode), cutting peak RAM by ~350–450 MiB with zero accuracy loss.
    public var staggeredComponents: Bool

    public static let `default` = MossLoadOptions()

    public init(allowCompile: Bool = true, precompiled: Bool = false, staggeredComponents: Bool = false) {
        self.allowCompile = allowCompile
        self.precompiled = precompiled
        self.staggeredComponents = staggeredComponents
    }
}

/// Per-call decoding and post-processing options for MOSS-Transcribe-Diarize.
public struct MossTranscribeOptions: Sendable {
    public var preferChinesePrompt: Bool
    public var includeTimestamps: Bool
    public var convertTraditionalToSimplified: Bool
    public var recoverTruncatedTail: Bool
    public var enableLoopGuard: Bool
    public var sanitizeOutput: Bool
    public var windowTargetSeconds: Double?
    public var windowMaxSeconds: Double?
    /// Optional trailing single-speaker reference snippets (1.2–2.5 s each) from earlier chunks of the same
    /// conversation. When provided and total duration fits within MOSS's single 2048-token window (<= 58.0 s),
    /// MOSS natively bridges cross-chunk speaker IDs via `MossSuffixAnchorBridge` with zero timestamp shift.
    public var speakerAnchors: [MossSpeakerAnchor]
    /// Canonical speaker IDs already assigned in earlier chunks of the conversation so newly discovered
    /// unanchored speakers allocate fresh non-colliding IDs above `reservedSpeakerIDs`.
    public var reservedSpeakerIDs: Set<Int>

    public static let `default` = MossTranscribeOptions()

    public init(
        preferChinesePrompt: Bool = true,
        includeTimestamps: Bool = true,
        convertTraditionalToSimplified: Bool = MossTranscriptAdapter.prefersSimplifiedChinese,
        recoverTruncatedTail: Bool = true,
        enableLoopGuard: Bool = true,
        sanitizeOutput: Bool = true,
        windowTargetSeconds: Double? = nil,
        windowMaxSeconds: Double? = nil,
        speakerAnchors: [MossSpeakerAnchor] = [],
        reservedSpeakerIDs: Set<Int> = []
    ) {
        self.preferChinesePrompt = preferChinesePrompt
        self.includeTimestamps = includeTimestamps
        self.convertTraditionalToSimplified = convertTraditionalToSimplified
        self.recoverTruncatedTail = recoverTruncatedTail
        self.enableLoopGuard = enableLoopGuard
        self.sanitizeOutput = sanitizeOutput
        self.windowTargetSeconds = windowTargetSeconds
        self.windowMaxSeconds = windowMaxSeconds
        self.speakerAnchors = speakerAnchors
        self.reservedSpeakerIDs = reservedSpeakerIDs
    }
}

/// An alternative token candidate emitted by a v2 ANE Top-K decoder at an uncertain decode position.
public struct MossTokenAlternative: Equatable, Sendable {
    public let text: String
    public let probability: Float

    public init(text: String, probability: Float) {
        self.text = text
        self.probability = probability
    }
}

/// A sparse low-confidence acoustic token/subword span with surrounding spoken context,
/// suitable for downstream phonetic or LLM glossary rescoring without full-vocab logits readback.
public struct MossTokenCandidate: Equatable, Sendable {
    public let tokenText: String
    public let probability: Float
    public let alternatives: [MossTokenAlternative]
    public let contextSnippet: String?

    public init(
        tokenText: String,
        probability: Float,
        alternatives: [MossTokenAlternative],
        contextSnippet: String? = nil
    ) {
        self.tokenText = tokenText
        self.probability = probability
        self.alternatives = alternatives
        self.contextSnippet = contextSnippet
    }
}

/// Structured output returned by `MossCoreAIEngine.transcribe`.
public struct MossTranscriptionResult: Equatable, Sendable {
    /// Diarized, audio-timed utterance segments (`[start][Sxx]text[end]`).
    public let segments: [MossTranscriptSegment]
    /// Concatenated plain transcript text across all segments.
    public let plainText: String
    /// Raw untrimmed model output across windows (useful for diagnostics or custom parsing).
    public let rawOutput: String
    /// True if structured timestamp tags were absent and speaker-only or plain-text fallback was used.
    public let usedFallback: Bool
    /// End-to-end wall-clock latency in milliseconds.
    public let latencyMs: Int
    /// Total generated decoder tokens across all windows.
    public let tokenCount: Int
    /// Total input audio duration in seconds.
    public let audioSeconds: Double
    /// Canonical session speaker IDs confirmed natively via `MossSuffixAnchorBridge`.
    public let anchorMappedSpeakerIDs: Set<Int>
    /// True when `MossSuffixAnchorBridge` resolved canonical/session speaker numbering.
    public let didApplyAnchorBridge: Bool
    /// Sparse low-confidence acoustic alternatives when the loaded decoder exports `next_token_topk` (v2 bundles).
    public let lowConfidenceHints: [MossTokenCandidate]

    /// Real-time factor (`inferenceSeconds / audioSeconds`); lower is faster (`0.12` = 8.3x realtime).
    public var rtf: Double {
        audioSeconds > 0 ? (Double(latencyMs) / 1000.0) / audioSeconds : 0
    }

    public init(
        segments: [MossTranscriptSegment],
        plainText: String,
        rawOutput: String,
        usedFallback: Bool,
        latencyMs: Int,
        tokenCount: Int,
        audioSeconds: Double,
        anchorMappedSpeakerIDs: Set<Int> = [],
        didApplyAnchorBridge: Bool = false,
        lowConfidenceHints: [MossTokenCandidate] = []
    ) {
        self.segments = segments
        self.plainText = plainText
        self.rawOutput = rawOutput
        self.usedFallback = usedFallback
        self.latencyMs = latencyMs
        self.tokenCount = tokenCount
        self.audioSeconds = audioSeconds
        self.anchorMappedSpeakerIDs = anchorMappedSpeakerIDs
        self.didApplyAnchorBridge = didApplyAnchorBridge
        self.lowConfidenceHints = lowConfidenceHints
    }
}

/// Parsed bundle `metadata.json` schema exported by `scripts/export_coreai_moss_asr.py`.
public struct MossBundleMetadata: Decodable, Sendable {
    public struct Language: Decodable, Sendable {
        public let max_context_length: Int
        public let vocab_size: Int?
        public let hidden_size: Int?
        public let eos_token_ids: [Int32]?
        public let argmax_block_size: Int?
        public let split_prefill: Bool?
        public let topk: Int?
    }

    public struct ASRConfig: Decodable, Sendable {
        public let audio_pad_token_id: Int32?
        public let audio_tokens_per_second: Double?
        public let time_marker_every_seconds: Int?
        public let enable_time_marker: Bool?
    }

    public let asr_family: String?
    public let asr: ASRConfig?
    public let assets: [String: String]
    public let auxiliary_assets: [String: String]
    public let language: Language
}

#if canImport(CoreAI)
/// Native Apple Core AI (iOS 27+ / macOS 27+) ANE inference actor for **MOSS-Transcribe-Diarize 0.9B**.
///
/// Runs the 8-bit Whisper-medium BC1S audio encoder, 6-bit Qwen3-0.6B decoder (with `SafeFTZMaxAbsRMSNorm`,
/// 64/16/8 chunked KV-cache prefill, 8-token aligned decode window, and decoupled single-row `lm_head`),
/// and zero-copy `mmap` int8 token embeddings with zero third-party inference SDKs.
@available(iOS 27.0, macOS 27.0, *)
public actor MossCoreAIEngine {
    private final class EncoderSlot {
        let model: AIModel
        let fn: InferenceFunction
        var melBuf: NDArray

        init(model: AIModel, fn: InferenceFunction, melBuf: NDArray) {
            self.model = model
            self.fn = fn
            self.melBuf = melBuf
        }
    }

    private final class DecoderSlot {
        struct PrefillBuffers {
            var x: NDArray
            var pos: NDArray
            var step: NDArray
            var targetPos: NDArray?
            var mask: NDArray?
        }

        let model: AIModel
        /// Optional v2 backbone-only prefill functions (`prefill_{ctx}_{8,16,64,128,256}`) that skip `lm_head` & argmax.
        let prefillFns: [Int: InferenceFunction]
        let prefillSortedQ: [Int]
        var prefillBufs: [Int: PrefillBuffers]
        let extendFns: [Int: InferenceFunction]
        var extendBufs: [Int: PrefillBuffers]
        let lmHeadFn: InferenceFunction?
        let isFusedDecode: Bool
        let exportsTopK: Bool
        var kCache: NDArray
        var vCache: NDArray
        let kBytes: Int
        let vBytes: Int
        var decX: NDArray
        var decPos: NDArray
        var decStep: NDArray
        var decTargetPos: NDArray?
        var decMask: NDArray?
        var lmIn: NDArray?

        init(
            model: AIModel,
            prefillFns: [Int: InferenceFunction],
            prefillBufs: [Int: PrefillBuffers],
            extendFns: [Int: InferenceFunction],
            extendBufs: [Int: PrefillBuffers],
            lmHeadFn: InferenceFunction?,
            isFusedDecode: Bool,
            exportsTopK: Bool,
            kCache: NDArray,
            vCache: NDArray,
            kBytes: Int,
            vBytes: Int,
            decX: NDArray,
            decPos: NDArray,
            decStep: NDArray,
            decTargetPos: NDArray?,
            decMask: NDArray?,
            lmIn: NDArray?
        ) {
            self.model = model
            self.prefillFns = prefillFns
            self.prefillSortedQ = prefillFns.keys.sorted(by: >)
            self.prefillBufs = prefillBufs
            self.extendFns = extendFns
            self.extendBufs = extendBufs
            self.lmHeadFn = lmHeadFn
            self.isFusedDecode = isFusedDecode
            self.exportsTopK = exportsTopK
            self.kCache = kCache
            self.vCache = vCache
            self.kBytes = kBytes
            self.vBytes = vBytes
            self.decX = decX
            self.decPos = decPos
            self.decStep = decStep
            self.decTargetPos = decTargetPos
            self.decMask = decMask
            self.lmIn = lmIn
        }
    }

    /// True when both encoder and decoder loaded directly from pre-specialized ANE cache (`~260–360 ms`).
    public nonisolated let cacheHit: Bool
    /// Decoder context window length (`2048` by default, holding ~56–60s continuous audio per pass).
    public nonisolated let contextLength: Int
    /// True when the loaded decoder fuses in-graph `causal_mask`, `lm_head`, and two-stage ANE FP16 argmax.
    public nonisolated let isFusedDecode: Bool
    /// True when the loaded v2 decoder provides backbone-only `prefill_{ctx}_{8,16,64,128}` entrypoints.
    public nonisolated let isSplitPrefill: Bool
    /// True when the loaded v2 decoder exports native ANE `next_token_topk` acoustic alternatives.
    public nonisolated let exportsTopK: Bool
    /// True when encoder and decoder are loaded strictly one at a time to lower peak memory.
    public nonisolated let isStaggeredComponents: Bool

    private let encoderURL: URL
    private let decoderURL: URL
    private let reloadOptions: MossLoadOptions
    private var encoderSlot: EncoderSlot?
    private var decoderSlot: DecoderSlot?
    private let argmaxBlockSize: Int
    private let embedder: MossMappedEmbeddings
    private let tokenizer: MossTokenizer
    private let hiddenSize: Int
    private let vocabSize: Int
    private let eosTokenIDs: Set<Int32>

    private let audioPadID: Int32
    private let tokensPerSecond: Double
    private let markerEverySeconds: Int
    private let enableTimeMarker: Bool

    private static let aneOptions = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)

    /// Loads and (on first run) persistently specializes a MOSS Core AI model bundle onto the Apple Neural Engine.
    public static func load(
        from bundleURL: URL,
        options: MossLoadOptions = .default,
        progress: (@Sendable (String) async throws -> Void)? = nil
    ) async throws -> MossCoreAIEngine {
        let metaURL = bundleURL.appending(path: "metadata.json")
        let metaData: Data
        do {
            metaData = try Data(contentsOf: metaURL)
        } catch {
            throw MossASRError.invalidBundleMetadata("Cannot read metadata.json: \(error.localizedDescription)")
        }
        let meta = try JSONDecoder().decode(MossBundleMetadata.self, from: metaData)
        guard let encName = meta.assets["audio_encoder"],
              let decName = meta.assets["decoder"],
              let embName = meta.auxiliary_assets["embed_tokens"] else {
            throw MossASRError.invalidBundleMetadata("Missing audio_encoder, decoder, or embed_tokens entry.")
        }

        let encURL = bundleURL.appending(path: encName, directoryHint: .isDirectory)
        let decURL = bundleURL.appending(path: decName, directoryHint: .isDirectory)
        let embURL = bundleURL.appending(path: embName)
        let tokURL = bundleURL.appending(path: "tokenizer/tokenizer.json")
        let contextLength = meta.language.max_context_length

        try await progress?("Loading tokenizer and mmap int8 embeddings")
        let tokenizer = try MossTokenizer.cached(tokenizerJSONURL: tokURL)
        let embedder = try MossMappedEmbeddings(url: embURL)
        try Task.checkCancellation()

        // Specialize/verify the heavier decoder first while the encoder is not yet resident.
        // In staggered mode, release decoder immediately after verification so encoder and decoder
        // never coexist in RAM simultaneously.
        try await progress?("Loading MOSS decoder (ANE)")
        let decHit: Bool
        let isFused: Bool
        let isSplitPrefill: Bool
        let exportsTopK: Bool
        let initialDecoderSlot: DecoderSlot?
        do {
            let (decModel, hit) = try await loadComponent(at: decURL, options: options, component: "decoder")
            decHit = hit
            let slot = try makeDecoderSlot(model: decModel, contextLength: contextLength)
            isFused = slot.isFusedDecode
            isSplitPrefill = !slot.prefillFns.isEmpty
            exportsTopK = slot.exportsTopK
            initialDecoderSlot = options.staggeredComponents ? nil : slot
        }
        try Task.checkCancellation()

        try await progress?("Loading MOSS audio encoder (ANE)")
        let (encModel, encHit) = try await loadComponent(at: encURL, options: options, component: "audio_encoder")
        let initialEncoderSlot = try makeEncoderSlot(model: encModel)
        try Task.checkCancellation()

        try await progress?("Initializing Core AI inference entrypoints")
        let isPrecompiled = options.precompiled || encURL.pathExtension.lowercased() == "aimodelc" || decURL.pathExtension.lowercased() == "aimodelc"
        return MossCoreAIEngine(
            encoderURL: encURL,
            decoderURL: decURL,
            reloadOptions: MossLoadOptions(allowCompile: false, precompiled: isPrecompiled, staggeredComponents: options.staggeredComponents),
            initialEncoderSlot: initialEncoderSlot,
            initialDecoderSlot: initialDecoderSlot,
            isFusedDecode: isFused,
            isSplitPrefill: isSplitPrefill,
            exportsTopK: exportsTopK,
            cacheHit: isPrecompiled ? true : (encHit && decHit),
            embedder: embedder,
            tokenizer: tokenizer,
            metadata: meta
        )
    }

    private static func loadComponent(
        at url: URL,
        options: MossLoadOptions,
        component: String
    ) async throws -> (AIModel, Bool) {
        if options.precompiled || url.pathExtension.lowercased() == "aimodelc" {
            do {
                let model = try await AIModel(contentsOf: url, options: aneOptions)
                return (model, true)
            } catch {
                try Task.checkCancellation()
                throw MossASRError.modelLoadFailed(component: component, underlying: error.localizedDescription)
            }
        }
        let cache = AIModelCache.default
        do {
            if let cached = try cache.model(for: url, options: aneOptions) {
                return (cached, true)
            }
        } catch {
            try Task.checkCancellation()
            throw MossASRError.modelLoadFailed(component: "\(component) (cache)", underlying: error.localizedDescription)
        }
        guard options.allowCompile else {
            throw MossASRError.compilationRequired(component: component)
        }
        try Task.checkCancellation()
        do {
            let model = try await AIModel.specialize(contentsOf: url, options: aneOptions, cache: cache, cachePolicy: .persistent)
            return (model, false)
        } catch {
            try Task.checkCancellation()
            if error is CancellationError { throw error }
            throw MossASRError.modelLoadFailed(component: "\(component) (specialize)", underlying: error.localizedDescription)
        }
    }

    private static func makeEncoderSlot(model: AIModel) throws -> EncoderSlot {
        let enc: InferenceFunction
        do {
            guard let loaded = try model.loadFunction(named: "main") else {
                throw MossASRError.missingEntrypoint("audio_encoder.main returned nil.")
            }
            enc = loaded
        } catch let err as MossASRError {
            throw err
        } catch {
            throw MossASRError.missingEntrypoint("audio_encoder.main: \(error.localizedDescription)")
        }
        guard case .ndArray(let melDesc) = enc.descriptor.inputDescriptor(of: "mel_features") else {
            throw MossASRError.missingEntrypoint("audio_encoder.main missing mel_features descriptor.")
        }
        return EncoderSlot(model: model, fn: enc, melBuf: NDArray(descriptor: melDesc))
    }

    private static func makeDecoderSlot(model: AIModel, contextLength: Int) throws -> DecoderSlot {
        var prefillFns = [Int: InferenceFunction]()
        var prefillBufs = [Int: DecoderSlot.PrefillBuffers]()
        for q in [8, 16, 64, 128, 256] {
            if let fn = try? model.loadFunction(named: "prefill_\(contextLength)_\(q)"),
               case .ndArray(let xD) = fn.descriptor.inputDescriptor(of: "transformer_input"),
               case .ndArray(let pD) = fn.descriptor.inputDescriptor(of: "position_ids"),
               case .ndArray(let sD) = fn.descriptor.inputDescriptor(of: "in_step") {
                let tD: NDArrayDescriptor? = {
                    if case .ndArray(let d) = fn.descriptor.inputDescriptor(of: "target_pos_f16") { return d }
                    return nil
                }()
                let mD: NDArrayDescriptor? = {
                    if case .ndArray(let d) = fn.descriptor.inputDescriptor(of: "causal_mask") { return d }
                    return nil
                }()
                prefillFns[q] = fn
                prefillBufs[q] = DecoderSlot.PrefillBuffers(
                    x: NDArray(descriptor: xD),
                    pos: NDArray(descriptor: pD),
                    step: NDArray(descriptor: sD),
                    targetPos: tD.map { NDArray(descriptor: $0) },
                    mask: mD.map { NDArray(descriptor: $0) }
                )
            }
        }

        var exts = [Int: InferenceFunction]()
        var extBufs = [Int: DecoderSlot.PrefillBuffers]()
        for q in [8, 16, 64] {
            if let fn = try? model.loadFunction(named: "extend_\(contextLength)_\(q)") {
                exts[q] = fn
                if case .ndArray(let xD) = fn.descriptor.inputDescriptor(of: "transformer_input"),
                   case .ndArray(let pD) = fn.descriptor.inputDescriptor(of: "position_ids"),
                   case .ndArray(let sD) = fn.descriptor.inputDescriptor(of: "in_step") {
                    let tD: NDArrayDescriptor? = {
                        if case .ndArray(let d) = fn.descriptor.inputDescriptor(of: "target_pos_f16") { return d }
                        return nil
                    }()
                    let mD: NDArrayDescriptor? = {
                        if case .ndArray(let d) = fn.descriptor.inputDescriptor(of: "causal_mask") { return d }
                        return nil
                    }()
                    extBufs[q] = DecoderSlot.PrefillBuffers(
                        x: NDArray(descriptor: xD),
                        pos: NDArray(descriptor: pD),
                        step: NDArray(descriptor: sD),
                        targetPos: tD.map { NDArray(descriptor: $0) },
                        mask: mD.map { NDArray(descriptor: $0) }
                    )
                }
            }
        }
        guard let ext8 = exts[8],
              case .ndArray(let kDesc) = ext8.descriptor.stateDescriptor(of: "key_cache"),
              case .ndArray(let vDesc) = ext8.descriptor.stateDescriptor(of: "value_cache"),
              case .ndArray(let xDesc8) = ext8.descriptor.inputDescriptor(of: "transformer_input"),
              case .ndArray(let posDesc8) = ext8.descriptor.inputDescriptor(of: "position_ids"),
              case .ndArray(let stepDesc8) = ext8.descriptor.inputDescriptor(of: "in_step") else {
            throw MossASRError.missingEntrypoint("Incomplete decoder tensor descriptors.")
        }

        let isFused: Bool
        let exportsTopK: Bool
        let lmHeadFn: InferenceFunction?
        let decTargetPos: NDArray?
        let decMask: NDArray?
        let lmIn: NDArray?
        if case .ndArray(let targetPosDesc8) = ext8.descriptor.inputDescriptor(of: "target_pos_f16"),
           ext8.descriptor.outputDescriptor(of: "next_token_pair") != nil {
            isFused = true
            exportsTopK = ext8.descriptor.outputDescriptor(of: "next_token_topk") != nil
            lmHeadFn = nil
            decTargetPos = NDArray(descriptor: targetPosDesc8)
            decMask = nil
            lmIn = nil
        } else {
            let lmHead: InferenceFunction
            do {
                guard let loaded = try model.loadFunction(named: "lm_head") else {
                    throw MossASRError.missingEntrypoint("decoder.lm_head returned nil.")
                }
                lmHead = loaded
            } catch let err as MossASRError {
                throw err
            } catch {
                throw MossASRError.missingEntrypoint("decoder.lm_head: \(error.localizedDescription)")
            }
            guard case .ndArray(let maskDesc8) = ext8.descriptor.inputDescriptor(of: "causal_mask"),
                  case .ndArray(let lmInDesc) = lmHead.descriptor.inputDescriptor(of: "hidden_state") else {
                throw MossASRError.missingEntrypoint("Incomplete legacy decoder causal_mask/lm_head descriptors.")
            }
            isFused = false
            exportsTopK = false
            lmHeadFn = lmHead
            decTargetPos = nil
            decMask = NDArray(descriptor: maskDesc8)
            lmIn = NDArray(descriptor: lmInDesc)
        }

        return DecoderSlot(
            model: model,
            prefillFns: prefillFns,
            prefillBufs: prefillBufs,
            extendFns: exts,
            extendBufs: extBufs,
            lmHeadFn: lmHeadFn,
            isFusedDecode: isFused,
            exportsTopK: exportsTopK,
            kCache: NDArray(descriptor: kDesc),
            vCache: NDArray(descriptor: vDesc),
            kBytes: kDesc.minimumByteCount,
            vBytes: vDesc.minimumByteCount,
            decX: NDArray(descriptor: xDesc8),
            decPos: NDArray(descriptor: posDesc8),
            decStep: NDArray(descriptor: stepDesc8),
            decTargetPos: decTargetPos,
            decMask: decMask,
            lmIn: lmIn
        )
    }

    private init(
        encoderURL: URL,
        decoderURL: URL,
        reloadOptions: MossLoadOptions,
        initialEncoderSlot: EncoderSlot,
        initialDecoderSlot: DecoderSlot?,
        isFusedDecode: Bool,
        isSplitPrefill: Bool,
        exportsTopK: Bool,
        cacheHit: Bool,
        embedder: MossMappedEmbeddings,
        tokenizer: MossTokenizer,
        metadata: MossBundleMetadata
    ) {
        self.encoderURL = encoderURL
        self.decoderURL = decoderURL
        self.reloadOptions = reloadOptions
        self.isStaggeredComponents = reloadOptions.staggeredComponents
        self.encoderSlot = initialEncoderSlot
        self.decoderSlot = initialDecoderSlot
        self.isFusedDecode = isFusedDecode
        self.isSplitPrefill = isSplitPrefill
        self.exportsTopK = exportsTopK
        self.cacheHit = cacheHit
        self.embedder = embedder
        self.tokenizer = tokenizer
        self.contextLength = metadata.language.max_context_length
        self.hiddenSize = embedder.hiddenSize
        self.vocabSize = embedder.vocabSize
        self.eosTokenIDs = Set(metadata.language.eos_token_ids ?? [tokenizer.endOfTextID, tokenizer.imEndID])
        self.audioPadID = metadata.asr?.audio_pad_token_id ?? tokenizer.audioPadID
        self.tokensPerSecond = metadata.asr?.audio_tokens_per_second ?? 12.5
        self.markerEverySeconds = metadata.asr?.time_marker_every_seconds ?? 5
        self.enableTimeMarker = metadata.asr?.enable_time_marker ?? true
        self.argmaxBlockSize = max(1, metadata.language.argmax_block_size ?? 128)
    }

    private func ensureEncoderSlot() async throws -> EncoderSlot {
        if let existing = encoderSlot { return existing }
        if isStaggeredComponents { decoderSlot = nil }
        let (model, _) = try await Self.loadComponent(at: encoderURL, options: reloadOptions, component: "audio_encoder")
        let slot = try Self.makeEncoderSlot(model: model)
        encoderSlot = slot
        return slot
    }

    private func ensureDecoderSlot() async throws -> DecoderSlot {
        if let existing = decoderSlot { return existing }
        if isStaggeredComponents { encoderSlot = nil }
        let (model, _) = try await Self.loadComponent(at: decoderURL, options: reloadOptions, component: "decoder")
        let slot = try Self.makeDecoderSlot(model: model, contextLength: contextLength)
        decoderSlot = slot
        return slot
    }

    /// Convenience entrypoint: loads & resamples an audio file to 16 kHz mono Float32 PCM, then transcribes.
    public func transcribe(
        audioFileURL: URL,
        options: MossTranscribeOptions = .default
    ) async throws -> MossTranscriptionResult {
        let pcm = try MossAudioLoader.loadPCM16kMono(from: audioFileURL)
        return try await transcribe(pcm16k: pcm, options: options)
    }

    /// Transcribes and diarizes 16 kHz mono Float32 PCM in `[-1, 1]` on the Apple Neural Engine.
    public func transcribe(
        pcm16k: [Float],
        options: MossTranscribeOptions = .default
    ) async throws -> MossTranscriptionResult {
        let start = ContinuousClock.now
        let totalAudioSec = Double(pcm16k.count) / Double(MossWhisperMel.sampleRate)
        guard !pcm16k.isEmpty else {
            return MossTranscriptionResult(
                segments: [],
                plainText: "",
                rawOutput: "",
                usedFallback: false,
                latencyMs: 1,
                tokenCount: 0,
                audioSeconds: 0
            )
        }

        // Suffix Audio Anchor Bridge: when prior session speakers are supplied and `new_audio` + suffix fits
        // inside MOSS's single ctx=2048 window (<= 58.0 s), link cross-chunk speaker IDs natively with 0 timestamp shift.
        if contextLength >= 2048,
           !options.speakerAnchors.isEmpty,
           let bridge = MossSuffixAnchorBridge.prepare(newAudioPCM: pcm16k, anchors: options.speakerAnchors) {
            let encSlot = try await ensureEncoderSlot()
            let encoded = try await encodeWindow(pcm16k: bridge.combinedPCM, options: options, encoder: encSlot)
            if isStaggeredComponents { encoderSlot = nil }

            var rawText = ""
            var totalTokens = 0
            var lowConfidenceHints = [MossTokenCandidate]()
            if let encoded {
                let decSlot = try await ensureDecoderSlot()
                let decoded = try await runDecoder(
                    decoder: decSlot,
                    promptIDs: encoded.promptIDs,
                    audioEmbeds: encoded.audioEmbeds,
                    totalAudioTokens: encoded.totalAudioTokens,
                    maxNewTokensCap: encoded.tokenBudget,
                    enableLoopGuard: options.enableLoopGuard
                )
                rawText = tokenizer.decode(decoded.tokens, skipSpecialTokens: true)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                totalTokens = decoded.tokens.count
                lowConfidenceHints = decoded.lowConfidence
            }

            let combinedDuration = Double(bridge.combinedPCM.count) / Double(MossWhisperMel.sampleRate)
            let adapted = MossTranscriptAdapter.adapt(
                rawOutput: rawText,
                duration: combinedDuration,
                timeOffset: 0,
                convertTraditionalToSimplified: options.convertTraditionalToSimplified,
                recoverTruncatedTail: options.recoverTruncatedTail,
                compactSpeakers: false,
                sanitize: options.sanitizeOutput
            )

            if !adapted.segments.isEmpty {
                let resolved = MossSuffixAnchorBridge.resolve(
                    segments: adapted.segments,
                    bridge: bridge,
                    reservedSpeakerIDs: options.reservedSpeakerIDs
                )
                if !resolved.straddledAnchorBoundary {
                    let finalSegments = resolved.didApplyBridge
                        ? resolved.contentSegments
                        : MossTranscriptAdapter.compactSpeakerIDs(resolved.contentSegments, maxDistinctSpeakers: 12)
                    let plainText = MossTranscriptAdapter.plainTranscript(from: finalSegments)
                    let elapsed = start.duration(to: .now)
                    let ms = max(1, Int(elapsed.components.seconds * 1000) + Int(elapsed.components.attoseconds / 1_000_000_000_000_000))
                    return MossTranscriptionResult(
                        segments: finalSegments,
                        plainText: plainText,
                        rawOutput: rawText,
                        usedFallback: false,
                        latencyMs: ms,
                        tokenCount: totalTokens,
                        audioSeconds: totalAudioSec,
                        anchorMappedSpeakerIDs: resolved.anchorMappedSpeakerIDs,
                        didApplyAnchorBridge: resolved.didApplyBridge,
                        lowConfidenceHints: lowConfidenceHints
                    )
                }
            }
            // Fall through to unanchored decode on straddled/untagged output so anchor text never leaks.
        }

        let targetSec = options.windowTargetSeconds ?? (contextLength >= 2048 ? 56.0 : 26.0)
        let maxSec = options.windowMaxSeconds ?? (contextLength >= 2048 ? 60.5 : 29.5)
        let windows = MossWhisperMel.splitLongAudio(
            pcm16k: pcm16k,
            targetSeconds: targetSec,
            maxSeconds: maxSec,
            searchWindowSeconds: 4.0
        )

        struct EncodedWindow {
            let promptIDs: [Int32]
            let audioEmbeds: [Float16]
            let totalAudioTokens: Int
            let windowOffset: Double
            let windowDuration: Double
            let tokenBudget: Int
        }

        // Phase 1: Encode ALL windows with ONLY the audio encoder active in RAM (in staggered mode).
        var encodedWindows = [EncodedWindow]()
        encodedWindows.reserveCapacity(windows.count)
        var sampleCursor = 0
        let encSlot = try await ensureEncoderSlot()
        for seg in windows {
            try Task.checkCancellation()
            let windowOffset = Double(sampleCursor) / Double(MossWhisperMel.sampleRate)
            let windowDuration = Double(seg.count) / Double(MossWhisperMel.sampleRate)
            sampleCursor += seg.count
            if let encoded = try await encodeWindow(pcm16k: seg, options: options, encoder: encSlot) {
                encodedWindows.append(EncodedWindow(
                    promptIDs: encoded.promptIDs,
                    audioEmbeds: encoded.audioEmbeds,
                    totalAudioTokens: encoded.totalAudioTokens,
                    windowOffset: windowOffset,
                    windowDuration: windowDuration,
                    tokenBudget: encoded.tokenBudget
                ))
            }
        }
        if isStaggeredComponents { encoderSlot = nil }

        // Phase 2: Decode ALL pre-encoded windows with ONLY the decoder active in RAM (in staggered mode).
        var allSegments = [MossTranscriptSegment]()
        var rawOutputs = [String]()
        var totalTokens = 0
        var lowConfidenceHints = [MossTokenCandidate]()
        var windowSpeakerOffset = 0
        var anyFallback = false

        if !encodedWindows.isEmpty {
            let decSlot = try await ensureDecoderSlot()
            for encoded in encodedWindows {
                try Task.checkCancellation()
                let decoded = try await runDecoder(
                    decoder: decSlot,
                    promptIDs: encoded.promptIDs,
                    audioEmbeds: encoded.audioEmbeds,
                    totalAudioTokens: encoded.totalAudioTokens,
                    maxNewTokensCap: encoded.tokenBudget,
                    enableLoopGuard: options.enableLoopGuard
                )
                let genTokens = decoded.tokens
                if !decoded.lowConfidence.isEmpty && lowConfidenceHints.count < 16 {
                    lowConfidenceHints.append(contentsOf: decoded.lowConfidence.prefix(16 - lowConfidenceHints.count))
                }
                let rawText = tokenizer.decode(genTokens, skipSpecialTokens: true)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                totalTokens += genTokens.count
                if !rawText.isEmpty {
                    rawOutputs.append(rawText)
                }

                let adapted = MossTranscriptAdapter.adapt(
                    rawOutput: rawText,
                    duration: encoded.windowDuration,
                    timeOffset: encoded.windowOffset,
                    convertTraditionalToSimplified: options.convertTraditionalToSimplified,
                    recoverTruncatedTail: options.recoverTruncatedTail,
                    compactSpeakers: false,
                    sanitize: options.sanitizeOutput
                )
                if adapted.usedFallback { anyFallback = true }

                if windows.count > 1 {
                    // Isolate per-window anonymous `[S01]/[S02]` IDs so Window 2's `S01` does not
                    // blindly merge with Window 1's `S01`; callers may consolidate via external voiceprints.
                    var localMap: [Int: Int] = [:]
                    var nextLocal = 1
                    for item in adapted.segments {
                        var copy = item
                        if let rawNum = item.speakerNumber, rawNum > 0 {
                            let dense: Int
                            if let existing = localMap[rawNum] {
                                dense = existing
                            } else {
                                dense = nextLocal
                                localMap[rawNum] = dense
                                nextLocal += 1
                            }
                            copy.speaker = String(format: "S%02d", windowSpeakerOffset + dense)
                        }
                        allSegments.append(copy)
                    }
                    windowSpeakerOffset += localMap.count
                } else {
                    allSegments.append(contentsOf: adapted.segments)
                }
            }
        }

        let compactSegments = MossTranscriptAdapter.compactSpeakerIDs(
            allSegments,
            maxDistinctSpeakers: windows.count > 1 ? 24 : 12
        )
        let plainText = MossTranscriptAdapter.plainTranscript(from: compactSegments)
        let elapsed = start.duration(to: .now)
        let ms = max(1, Int(elapsed.components.seconds * 1000) + Int(elapsed.components.attoseconds / 1_000_000_000_000_000))

        return MossTranscriptionResult(
            segments: compactSegments,
            plainText: plainText,
            rawOutput: rawOutputs.joined(separator: "\n"),
            usedFallback: anyFallback && compactSegments.allSatisfy(\.speaker.isEmpty),
            latencyMs: ms,
            tokenCount: totalTokens,
            audioSeconds: totalAudioSec,
            lowConfidenceHints: lowConfidenceHints
        )
    }

    private func encodeWindow(
        pcm16k: [Float],
        options: MossTranscribeOptions,
        encoder: EncoderSlot
    ) async throws -> (promptIDs: [Int32], audioEmbeds: [Float16], totalAudioTokens: Int, tokenBudget: Int)? {
        let chunks = MossWhisperMel.packChunks(pcm16k: pcm16k)
        guard !chunks.isEmpty else { return nil }

        let totalAudioTokens = chunks.reduce(0) { $0 + $1.validTokens }
        var audioEmbeds = [Float16]()
        audioEmbeds.reserveCapacity(totalAudioTokens * hiddenSize)

        // 1. Run 30-second Whisper-medium BC1S audio encoder on ANE
        for chunk in chunks {
            try Task.checkCancellation()
            Self.fillEncoderInput(mel: &encoder.melBuf, features: chunk.melFeatures)
            var outs = try await encoder.fn.run(inputs: ["mel_features": encoder.melBuf])
            guard let emb = outs.remove("audio_embeds")?.ndArray else {
                throw MossASRError.inferenceFailed("Encoder did not return audio_embeds tensor.")
            }
            appendAudioEmbeddings(from: emb, validTokens: chunk.validTokens, into: &audioEmbeds)
        }

        // 2. Build canonical MOSS prompt with 5-second numeric time anchors
        let promptIDs = tokenizer.buildPromptTokenIDs(
            audioTokenCount: totalAudioTokens,
            audioPadID: audioPadID,
            tokensPerSecond: tokensPerSecond,
            markerEverySeconds: markerEverySeconds,
            enableTimeMarker: enableTimeMarker,
            includeTimestamps: options.includeTimestamps,
            preferChinese: options.preferChinesePrompt
        )

        let segmentSeconds = Double(pcm16k.count) / Double(MossWhisperMel.sampleRate)
        let cap = contextLength >= 2048 ? 1152 : 1024
        let tokenBudget = min(cap, max(128, Int((segmentSeconds * 28.0).rounded(.up))))
        return (promptIDs, audioEmbeds, totalAudioTokens, tokenBudget)
    }

    private func runDecoder(
        decoder: DecoderSlot,
        promptIDs: [Int32],
        audioEmbeds: [Float16],
        totalAudioTokens: Int,
        maxNewTokensCap: Int,
        enableLoopGuard: Bool
    ) async throws -> (tokens: [Int32], lowConfidence: [MossTokenCandidate]) {
        let L = promptIDs.count
        guard L < contextLength - 8 else {
            throw MossASRError.contextLengthExceeded(promptTokens: L, contextLength: contextLength)
        }

        var promptEmbeds = [Float16](repeating: 0, count: L * hiddenSize)
        promptEmbeds.withUnsafeMutableBufferPointer { dstBuf in
            let dstBase = dstBuf.baseAddress!
            audioEmbeds.withUnsafeBufferPointer { audBuf in
                let audBase = audBuf.baseAddress!
                var audIdx = 0
                for pos in 0..<L {
                    let tok = promptIDs[pos]
                    if tok == audioPadID, audIdx < totalAudioTokens {
                        (dstBase + pos * hiddenSize).update(from: audBase + audIdx * hiddenSize, count: hiddenSize)
                        audIdx += 1
                    } else {
                        embedder.writeEmbedding(tokenId: tok, to: dstBase + pos * hiddenSize)
                    }
                }
            }
        }

        // 3. Reset KV cache and prefill:
        //    - v2 split-prefill bundles run all non-final aligned chunks via backbone-only `prefill_{ctx}_{128,64,16,8}`
        //      (skipping redundant 151k-vocab `lm_head` + argmax), leaving the final `1...8` tokens for fused `extend_{ctx}_8`.
        //    - v1 bundles seamlessly fall back to `extend_{ctx}_{64,16,8}` with pre-allocated reusable buffers.
        zeroStates(decoder)
        var offset = 0
        var lastHidden: NDArray?
        var lastRow = 0
        var firstFusedTok: Int32?
        var rawTopKEvents = [RawTopKEvent]()
        rawTopKEvents.reserveCapacity(32)

        func writePrefillInputs(
            into bufs: inout DecoderSlot.PrefillBuffers,
            q: Int,
            take: Int,
            at stepOffset: Int
        ) {
            bufs.x.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, strides in
                let rS = strides[1], cS = strides[3]
                promptEmbeds.withUnsafeBufferPointer { srcBuf in
                    let srcBase = srcBuf.baseAddress!
                    for r in 0..<q {
                        let rowPtr = dst + r &* rS
                        if r < take {
                            let s = srcBase + (stepOffset + r) * hiddenSize
                            if cS == 1 { rowPtr.update(from: s, count: hiddenSize) }
                            else { for d in 0..<hiddenSize { rowPtr[d &* cS] = s[d] } }
                        } else {
                            if cS == 1 { memset(rowPtr, 0, hiddenSize * 2) }
                            else { for d in 0..<hiddenSize { rowPtr[d &* cS] = 0 } }
                        }
                    }
                }
            }
            bufs.pos.mutableView(as: UInt16.self).withUnsafeMutablePointer { dst, _, _ in
                for r in 0..<q { dst[r] = UInt16(min(stepOffset + r, contextLength - 1)) }
            }
            bufs.step.mutableView(as: Int32.self).withUnsafeMutablePointer { dst, _, _ in
                dst[0] = Int32(stepOffset)
            }
            if var targetPos = bufs.targetPos {
                targetPos.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, _ in
                    dst[0] = Float16(stepOffset + take - 1)
                }
                bufs.targetPos = targetPos
            }
        }

        if decoder.isFusedDecode && !decoder.prefillFns.isEmpty {
            while L - offset > 8 {
                try Task.checkCancellation()
                let rem = L - offset
                guard let q = decoder.prefillSortedQ.first(where: { rem > $0 }),
                      let fn = decoder.prefillFns[q],
                      var bufs = decoder.prefillBufs[q] else {
                    break
                }
                writePrefillInputs(into: &bufs, q: q, take: q, at: offset)
                decoder.prefillBufs[q] = bufs

                var states = InferenceFunction.MutableViews()
                states.insert(&decoder.kCache, for: "key_cache")
                states.insert(&decoder.vCache, for: "value_cache")

                var inputs: [String: NDArray] = [
                    "transformer_input": bufs.x,
                    "position_ids": bufs.pos,
                    "in_step": bufs.step,
                ]
                if let targetPos = bufs.targetPos {
                    inputs["target_pos_f16"] = targetPos
                } else if var maskArr = bufs.mask {
                    fillMask(&maskArr, alignedStep: offset, validQ: q)
                    bufs.mask = maskArr
                    decoder.prefillBufs[q] = bufs
                    inputs["causal_mask"] = maskArr
                }
                _ = try await fn.run(inputs: inputs, states: consume states)
                offset += q
            }
        }

        while offset < L {
            try Task.checkCancellation()
            let rem = L - offset
            let q: Int
            if rem >= 64, decoder.extendFns[64] != nil { q = 64 }
            else if rem >= 16, decoder.extendFns[16] != nil { q = 16 }
            else { q = 8 }
            let take = min(rem, q)
            let fn = decoder.extendFns[q]!

            guard var bufs = decoder.extendBufs[q] else {
                throw MossASRError.missingEntrypoint("Invalid extend_\(contextLength)_\(q) descriptors.")
            }
            writePrefillInputs(into: &bufs, q: q, take: take, at: offset)
            decoder.extendBufs[q] = bufs

            var states = InferenceFunction.MutableViews()
            states.insert(&decoder.kCache, for: "key_cache")
            states.insert(&decoder.vCache, for: "value_cache")

            if decoder.isFusedDecode {
                guard let targetPosArr = bufs.targetPos else {
                    throw MossASRError.missingEntrypoint("Missing target_pos_f16 descriptor on extend_\(contextLength)_\(q).")
                }
                var outs = try await fn.run(
                    inputs: [
                        "transformer_input": bufs.x,
                        "position_ids": bufs.pos,
                        "in_step": bufs.step,
                        "target_pos_f16": targetPosArr,
                    ],
                    states: consume states
                )
                offset += take
                if offset == L {
                    guard let pair = outs.remove("next_token_pair")?.ndArray else {
                        throw MossASRError.inferenceFailed("Fused decoder did not return next_token_pair.")
                    }
                    firstFusedTok = decodeTokenPair(pair)
                    if decoder.exportsTopK, let topkArr = outs.remove("next_token_topk")?.ndArray {
                        collectRawTopKIfUncertain(topkArr, tokenOffset: 0, into: &rawTopKEvents)
                    }
                }
            } else {
                guard var maskArr = bufs.mask else {
                    throw MossASRError.missingEntrypoint("Invalid extend_\(contextLength)_\(q) causal_mask descriptor.")
                }
                fillMask(&maskArr, alignedStep: offset, validQ: take)
                bufs.mask = maskArr
                decoder.extendBufs[q] = bufs
                var outs = try await fn.run(
                    inputs: [
                        "transformer_input": bufs.x,
                        "position_ids": bufs.pos,
                        "in_step": bufs.step,
                        "causal_mask": maskArr,
                    ],
                    states: consume states
                )
                offset += take
                if offset == L {
                    lastHidden = outs.remove("hidden_states")?.ndArray
                    lastRow = take - 1
                }
            }
        }

        var nextTok: Int32
        if decoder.isFusedDecode {
            guard let tok = firstFusedTok else { return ([], []) }
            nextTok = tok
        } else {
            guard let firstHidden = lastHidden else { return ([], []) }
            nextTok = try await runLMHead(decoder: decoder, from: firstHidden, rowIndex: lastRow)
        }

        // Seed the 8-token aligned decode window with any partial tail from prompt prefill.
        var decCacheWindow = [Float16](repeating: 0, count: 8 * hiddenSize)
        var decWindowAlignedStart = (L / 8) * 8
        let tailInWin = L - decWindowAlignedStart
        if tailInWin > 0 {
            promptEmbeds.withUnsafeBufferPointer { srcBuf in
                decCacheWindow.withUnsafeMutableBufferPointer { winBuf in
                    winBuf.baseAddress!.update(
                        from: srcBuf.baseAddress! + decWindowAlignedStart * hiddenSize,
                        count: tailInWin * hiddenSize
                    )
                }
            }
        }

        // 4. Autoregressive greedy decode on ANE
        let ext8 = decoder.extendFns[8]!
        let maxNewTokens = min(maxNewTokensCap, max(32, contextLength - L - 2))
        var genTokens = [Int32]()
        genTokens.reserveCapacity(min(256, maxNewTokens))
        var curPos = L
        var decMaskAligned = -1
        var decMaskValidQ = 0
        var streamLoopGuard = MossTranscriptAdapter.StreamingLoopGuard()
        var loopPendingUTF8 = [UInt8]()
        var loopFedIndex = 0

        while !eosTokenIDs.contains(nextTok) && genTokens.count < maxNewTokens && curPos < contextLength - 1 {
            try Task.checkCancellation()
            genTokens.append(nextTok)

            if let keep = MossTextSanitizer.degenerateCycleTrimCount(genTokens) {
                genTokens.removeSubrange(keep...)
                break
            }

            if enableLoopGuard && genTokens.count - loopFedIndex >= 8 {
                let delta = tokenizer.decodeIncremental(
                    genTokens[loopFedIndex..<genTokens.count],
                    pendingBytes: &loopPendingUTF8,
                    skipSpecialTokens: true
                )
                loopFedIndex = genTokens.count
                if !delta.isEmpty && streamLoopGuard.feed(delta) {
                    break
                }
            }

            let aligned = (curPos / 8) * 8
            let slot = curPos - aligned
            if aligned != decWindowAlignedStart {
                decWindowAlignedStart = aligned
                _ = decCacheWindow.withUnsafeMutableBufferPointer { buf in
                    memset(buf.baseAddress!, 0, 8 * hiddenSize * 2)
                }
            }
            decCacheWindow.withUnsafeMutableBufferPointer { buf in
                embedder.writeEmbedding(tokenId: nextTok, to: buf.baseAddress! + slot * hiddenSize)
            }

            let validQ = slot + 1
            Self.fillDecodeInputs(
                x: &decoder.decX, pos: &decoder.decPos, step: &decoder.decStep,
                window: decCacheWindow, validQ: validQ,
                aligned: aligned, hiddenSize: hiddenSize, contextLength: contextLength
            )

            var states = InferenceFunction.MutableViews()
            states.insert(&decoder.kCache, for: "key_cache")
            states.insert(&decoder.vCache, for: "value_cache")

            if decoder.isFusedDecode, var targetPosBuf = decoder.decTargetPos {
                targetPosBuf.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, _ in
                    dst[0] = Float16(curPos)
                }
                decoder.decTargetPos = targetPosBuf
                var outs = try await ext8.run(
                    inputs: [
                        "transformer_input": decoder.decX,
                        "position_ids": decoder.decPos,
                        "in_step": decoder.decStep,
                        "target_pos_f16": targetPosBuf,
                    ],
                    states: consume states
                )
                guard let pair = outs.remove("next_token_pair")?.ndArray else {
                    throw MossASRError.inferenceFailed("Fused decoder did not return next_token_pair.")
                }
                nextTok = decodeTokenPair(pair)
                if decoder.exportsTopK, let topkArr = outs.remove("next_token_topk")?.ndArray {
                    collectRawTopKIfUncertain(topkArr, tokenOffset: genTokens.count, into: &rawTopKEvents)
                }
            } else if var maskBuf = decoder.decMask {
                if decMaskAligned == aligned && decMaskValidQ == slot {
                    unmaskDecodeColumn(&maskBuf, query: slot, alignedStep: aligned)
                } else {
                    fillMask(&maskBuf, alignedStep: aligned, validQ: validQ)
                }
                decoder.decMask = maskBuf
                decMaskAligned = aligned
                decMaskValidQ = validQ
                var outs = try await ext8.run(
                    inputs: [
                        "transformer_input": decoder.decX,
                        "position_ids": decoder.decPos,
                        "in_step": decoder.decStep,
                        "causal_mask": maskBuf,
                    ],
                    states: consume states
                )
                guard let hOut = outs.remove("hidden_states")?.ndArray else {
                    throw MossASRError.inferenceFailed("Decoder did not return hidden_states.")
                }
                nextTok = try await runLMHead(decoder: decoder, from: hOut, rowIndex: slot)
            } else {
                throw MossASRError.inferenceFailed("Decoder buffer state is invalid.")
            }
            curPos += 1
        }

        let lowConfidenceOut = buildContextAwareTopKHints(
            genTokens: genTokens,
            rawEvents: rawTopKEvents
        )
        return (genTokens, lowConfidenceOut)
    }

    // MARK: - Tensor Helpers

    private func appendAudioEmbeddings(from emb: NDArray, validTokens: Int, into audioEmbeds: inout [Float16]) {
        emb.view(as: Float16.self).withUnsafePointer { src, _, strides in
            let rS = strides[1]
            let cS = strides[3]
            if rS == hiddenSize && cS == 1 {
                audioEmbeds.append(contentsOf: UnsafeBufferPointer(start: src, count: validTokens * hiddenSize))
            } else {
                for t in 0..<validTokens {
                    let row = src + t &* rS
                    if cS == 1 {
                        audioEmbeds.append(contentsOf: UnsafeBufferPointer(start: row, count: hiddenSize))
                    } else {
                        for d in 0..<hiddenSize {
                            audioEmbeds.append(row[d &* cS])
                        }
                    }
                }
            }
        }
    }

    private func zeroStates(_ decoder: DecoderSlot) {
        Self.zeroFill(&decoder.kCache, bytes: decoder.kBytes)
        Self.zeroFill(&decoder.vCache, bytes: decoder.vBytes)
    }

    private static func zeroFill(_ array: inout NDArray, bytes: Int) {
        _ = array.mutableRawView().withUnsafeMutableBytes { ptr, _, _ in memset(ptr, 0, bytes) }
    }

    private static func fillEncoderInput(mel: inout NDArray, features: [Float16]) {
        let nMels = MossWhisperMel.nMels
        let nFrames = MossWhisperMel.chunkFrames
        precondition(features.count == nMels * nFrames)
        mel.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, strides in
            let mStride = strides[1]
            let tStride = strides[3]
            features.withUnsafeBufferPointer { srcBuf in
                let srcBase = srcBuf.baseAddress!
                if mStride == nFrames && tStride == 1 {
                    dst.update(from: srcBase, count: features.count)
                } else {
                    for m in 0..<nMels {
                        let dstRow = dst + m &* mStride
                        let srcRow = srcBase + m * nFrames
                        if tStride == 1 {
                            dstRow.update(from: srcRow, count: nFrames)
                        } else {
                            for t in 0..<nFrames {
                                dstRow[t &* tStride] = srcRow[t]
                            }
                        }
                    }
                }
            }
        }
    }

    private static func fillDecodeInputs(
        x: inout NDArray,
        pos: inout NDArray,
        step: inout NDArray,
        window: [Float16],
        validQ: Int,
        aligned: Int,
        hiddenSize: Int,
        contextLength: Int
    ) {
        x.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, strides in
            let rS = strides[1], cS = strides[3]
            window.withUnsafeBufferPointer { winBuf in
                let wBase = winBuf.baseAddress!
                for r in 0..<8 {
                    let rowPtr = dst + r &* rS
                    if r < validQ {
                        let s = wBase + r * hiddenSize
                        if cS == 1 { rowPtr.update(from: s, count: hiddenSize) }
                        else { for d in 0..<hiddenSize { rowPtr[d &* cS] = s[d] } }
                    } else {
                        if cS == 1 { memset(rowPtr, 0, hiddenSize * 2) }
                        else { for d in 0..<hiddenSize { rowPtr[d &* cS] = 0 } }
                    }
                }
            }
        }
        pos.mutableView(as: UInt16.self).withUnsafeMutablePointer { dst, _, _ in
            for r in 0..<8 { dst[r] = UInt16(min(aligned + r, contextLength - 1)) }
        }
        step.mutableView(as: Int32.self).withUnsafeMutablePointer { dst, _, _ in
            dst[0] = Int32(aligned)
        }
    }

    private static func copyHiddenRow(from hiddenOut: NDArray, rowIndex: Int, to dstArray: inout NDArray, hiddenSize: Int) {
        hiddenOut.view(as: Float16.self).withUnsafePointer { src, _, srcStrides in
            let rowBase = src + rowIndex &* srcStrides[1]
            let colS = srcStrides[3]
            dstArray.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, dstStrides in
                let dstS = dstStrides[1]
                if colS == 1 && dstS == 1 {
                    dst.update(from: rowBase, count: hiddenSize)
                } else {
                    for d in 0..<hiddenSize {
                        dst[d &* dstS] = rowBase[d &* colS]
                    }
                }
            }
        }
    }

    private func fillMask(_ mask: inout NDArray, alignedStep: Int, validQ: Int) {
        mask.mutableView(as: Float16.self).withUnsafeMutablePointer { ptr, shape, strides in
            let neg = Float16(-40000.0)
            let zero = Float16(0.0)
            let s1 = strides[1]
            let s3 = strides[3]
            for k in 0..<shape[1] {
                let base = k &* s1
                for query in 0..<shape[3] {
                    ptr[base &+ query &* s3] = neg
                }
            }
            for query in 0..<validQ {
                let upper = min(alignedStep + query, shape[1] - 1)
                let qOff = query &* s3
                for k in 0...upper {
                    ptr[k &* s1 &+ qOff] = zero
                }
            }
        }
    }

    private func unmaskDecodeColumn(_ mask: inout NDArray, query: Int, alignedStep: Int) {
        mask.mutableView(as: Float16.self).withUnsafeMutablePointer { ptr, shape, strides in
            let zero = Float16(0.0)
            let s1 = strides[1]
            let qOff = query &* strides[3]
            let upper = min(alignedStep + query, shape[1] - 1)
            for k in 0...upper {
                ptr[k &* s1 &+ qOff] = zero
            }
        }
    }

    private func decodeTokenPair(_ pair: NDArray) -> Int32 {
        var block = 0
        var inner = 0
        pair.view(as: Float16.self).withUnsafePointer { ptr, _, strides in
            let s1 = strides.count > 1 ? strides[1] : 1
            block = Int(Float(ptr[0]).rounded())
            inner = Int(Float(ptr[s1]).rounded())
        }
        let maxBlocks = (vocabSize + argmaxBlockSize - 1) / argmaxBlockSize
        guard block >= 0, block < maxBlocks, inner >= 0, inner < argmaxBlockSize else { return 0 }
        let idx = block * argmaxBlockSize + inner
        return idx < vocabSize ? Int32(idx) : 0
    }

    private func decodeTokenTopK(_ topk: NDArray) -> [(id: Int32, prob: Float)] {
        var out = [(id: Int32, prob: Float)]()
        let maxBlocks = (vocabSize + argmaxBlockSize - 1) / argmaxBlockSize
        topk.view(as: Float16.self).withUnsafePointer { ptr, shape, strides in
            let channels = shape.count > 1 ? shape[1] : (shape.count > 0 ? shape[0] : 0)
            let k = channels / 3
            guard k > 0 else { return }
            let s1 = strides.count > 1 ? strides[1] : 1
            out.reserveCapacity(k)
            for rank in 0..<k {
                let base = rank * 3
                let block = Int(Float(ptr[base &* s1]).rounded())
                let inner = Int(Float(ptr[(base + 1) &* s1]).rounded())
                let prob = Float(ptr[(base + 2) &* s1])
                guard block >= 0, block < maxBlocks, inner >= 0, inner < argmaxBlockSize, prob.isFinite else { continue }
                let idx = block * argmaxBlockSize + inner
                guard idx >= 0, idx < vocabSize else { continue }
                out.append((Int32(idx), max(0, min(1, prob))))
            }
        }
        return out
    }

    private struct RawTopKEvent {
        let tokenOffset: Int
        let chosenID: Int32
        let prob: Float
        let alternatives: [(id: Int32, prob: Float)]
    }

    private func collectRawTopKIfUncertain(
        _ topkArr: NDArray,
        tokenOffset: Int,
        into events: inout [RawTopKEvent]
    ) {
        guard events.count < 48 else { return }
        let entries = decodeTokenTopK(topkArr)
        guard let first = entries.first, first.prob < 0.75, !eosTokenIDs.contains(first.id) else { return }
        let alts = entries.dropFirst().filter { $0.prob >= 0.08 && !eosTokenIDs.contains($0.id) }
        guard !alts.isEmpty else { return }
        events.append(RawTopKEvent(tokenOffset: tokenOffset, chosenID: first.id, prob: first.prob, alternatives: alts))
    }

    /// Merges adjacent uncertain BPE subwords, excludes MOSS `[timestamp]`/`[Sxx]` metadata tags,
    /// and attaches a brief surrounding spoken context window for downstream rescoring.
    private func buildContextAwareTopKHints(
        genTokens: [Int32],
        rawEvents: [RawTopKEvent]
    ) -> [MossTokenCandidate] {
        guard !rawEvents.isEmpty, !genTokens.isEmpty else { return [] }

        var insideBracket = [Bool](repeating: false, count: genTokens.count)
        var inTag = false
        for i in 0..<genTokens.count {
            let piece = tokenizer.decode([genTokens[i]], skipSpecialTokens: true)
            if piece.contains("[") { inTag = true }
            insideBracket[i] = inTag
            if piece.contains("]") { inTag = false }
        }

        let validEvents = rawEvents.filter { ev in
            ev.tokenOffset >= 0 && ev.tokenOffset < genTokens.count && !insideBracket[ev.tokenOffset]
        }
        guard !validEvents.isEmpty else { return [] }

        var groups: [[RawTopKEvent]] = []
        for ev in validEvents {
            if var last = groups.last, let prev = last.last, ev.tokenOffset - prev.tokenOffset <= 1 {
                last.append(ev)
                groups[groups.count - 1] = last
            } else {
                groups.append([ev])
            }
        }

        var hints: [MossTokenCandidate] = []
        hints.reserveCapacity(min(12, groups.count))

        for group in groups {
            guard hints.count < 12,
                  let firstEv = group.first,
                  let lastEv = group.last else { break }

            let spanStart = firstEv.tokenOffset
            let spanEnd = min(genTokens.count - 1, lastEv.tokenOffset)
            let spanIDs = Array(genTokens[spanStart...spanEnd])
            let chosenText = tokenizer.decode(spanIDs, skipSpecialTokens: true)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !chosenText.isEmpty,
                  chosenText.contains(where: { $0.isLetter || $0.isNumber }),
                  !chosenText.contains("\u{FFFD}") else { continue }

            let anchor = group.min(by: { $0.prob < $1.prob }) ?? firstEv
            let anchorLocalIdx = anchor.tokenOffset - spanStart
            var altCandidates: [MossTokenAlternative] = []
            var seenAlts = Set<String>([chosenText.lowercased()])
            for alt in anchor.alternatives {
                var altSpan = spanIDs
                if anchorLocalIdx >= 0 && anchorLocalIdx < altSpan.count {
                    altSpan[anchorLocalIdx] = alt.id
                }
                let altText = tokenizer.decode(altSpan, skipSpecialTokens: true)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                guard !altText.isEmpty,
                      !altText.contains("\u{FFFD}"),
                      seenAlts.insert(altText.lowercased()).inserted else { continue }
                altCandidates.append(MossTokenAlternative(text: altText, probability: alt.prob))
                if altCandidates.count >= 3 { break }
            }
            guard !altCandidates.isEmpty else { continue }

            var leftStart = max(0, spanStart - 4)
            while leftStart < spanStart && insideBracket[leftStart] { leftStart += 1 }
            var rightEnd = min(genTokens.count - 1, spanEnd + 4)
            while rightEnd > spanEnd && insideBracket[rightEnd] { rightEnd -= 1 }

            let leftText = leftStart < spanStart
                ? tokenizer.decode(Array(genTokens[leftStart..<spanStart]), skipSpecialTokens: true)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                : ""
            let rightText = spanEnd < rightEnd
                ? tokenizer.decode(Array(genTokens[(spanEnd + 1)...rightEnd]), skipSpecialTokens: true)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                : ""
            let cleanLeft = String(leftText.suffix(6))
            let cleanRight = String(rightText.prefix(6))
            let snippet: String? = (cleanLeft.isEmpty && cleanRight.isEmpty)
                ? nil
                : "\(cleanLeft)\(chosenText)\(cleanRight)"

            hints.append(MossTokenCandidate(
                tokenText: chosenText,
                probability: anchor.prob,
                alternatives: altCandidates,
                contextSnippet: snippet
            ))
        }
        return hints
    }

    private func runLMHead(decoder: DecoderSlot, from hiddenOut: NDArray, rowIndex: Int) async throws -> Int32 {
        guard let lmHeadFn = decoder.lmHeadFn, var lmInBuf = decoder.lmIn else {
            throw MossASRError.missingEntrypoint("Decoder lm_head entrypoint is unavailable.")
        }
        Self.copyHiddenRow(from: hiddenOut, rowIndex: rowIndex, to: &lmInBuf, hiddenSize: hiddenSize)
        decoder.lmIn = lmInBuf
        var outs = try await lmHeadFn.run(inputs: ["hidden_state": lmInBuf])
        guard let logits = outs.remove("logits")?.ndArray else {
            throw MossASRError.inferenceFailed("Decoder lm_head did not return logits.")
        }
        var bestIdx: Int32 = 0
        logits.view(as: Float16.self).withUnsafePointer { ptr, _, strides in
            let s = strides[1]
            if s == 1 && vocabSize >= 8 {
                let vecCount = vocabSize & ~7
                let raw = UnsafeRawPointer(ptr)
                var bestVec = SIMD8<Float16>(repeating: -.infinity)
                var i = 0
                while i < vecCount {
                    let v = raw.loadUnaligned(fromByteOffset: i &* 2, as: SIMD8<Float16>.self)
                    bestVec.replace(with: v, where: v .> bestVec)
                    i &+= 8
                }
                var bestVal = bestVec.max()
                while i < vocabSize {
                    let v = ptr[i]
                    if v > bestVal { bestVal = v }
                    i &+= 1
                }
                guard bestVal > -.infinity else { return }
                let target = SIMD8<Float16>(repeating: bestVal)
                var j = 0
                while j < vecCount {
                    let v = raw.loadUnaligned(fromByteOffset: j &* 2, as: SIMD8<Float16>.self)
                    if any(v .== target) {
                        for lane in 0..<8 where v[lane] == bestVal {
                            bestIdx = Int32(j &+ lane)
                            return
                        }
                    }
                    j &+= 8
                }
                while j < vocabSize {
                    if ptr[j] == bestVal {
                        bestIdx = Int32(j)
                        return
                    }
                    j &+= 1
                }
            } else {
                var bestVal: Float16 = -.infinity
                for i in 0..<vocabSize {
                    let v = ptr[i &* s]
                    if v > bestVal { bestVal = v; bestIdx = Int32(i) }
                }
            }
        }
        return bestIdx
    }
}
#endif
