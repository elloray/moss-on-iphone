import Foundation
import XCTest
@testable import MossCoreAI

final class MossCoreAITests: XCTestCase {
    // MARK: - 1. Whisper 80-mel Frontend

    func testOutputTokenCountMatchesMOSSFormula() {
        XCTAssertEqual(MossWhisperMel.outputTokenCount(forSamples: 0), 0)
        XCTAssertEqual(MossWhisperMel.outputTokenCount(forSamples: 1), 1)
        XCTAssertEqual(MossWhisperMel.outputTokenCount(forSamples: 1_280), 1)
        XCTAssertEqual(MossWhisperMel.outputTokenCount(forSamples: 1_281), 2)
        XCTAssertEqual(MossWhisperMel.outputTokenCount(forSamples: 16_000), 13) // 1s -> ceil(16000/1280) = 13
        XCTAssertEqual(MossWhisperMel.outputTokenCount(forSamples: 480_000), 375) // 30s -> 375
    }

    func testPackChunksShapeAndValues() {
        // 35 seconds of 440 Hz sine wave -> 2 chunks (30s = 375 tokens, 5s = 63 tokens)
        let totalSamples = 35 * MossWhisperMel.sampleRate
        var pcm = [Float](repeating: 0, count: totalSamples)
        for i in 0..<totalSamples {
            pcm[i] = 0.25 * sin(2.0 * .pi * 440.0 * Float(i) / Float(MossWhisperMel.sampleRate))
        }
        let chunks = MossWhisperMel.packChunks(pcm16k: pcm)
        XCTAssertEqual(chunks.count, 2)
        XCTAssertEqual(chunks[0].validTokens, 375)
        XCTAssertEqual(chunks[1].validTokens, 63)
        XCTAssertEqual(chunks[0].melFeatures.count, 80 * 3_000)
        XCTAssertEqual(chunks[1].melFeatures.count, 80 * 3_000)
        XCTAssertTrue(chunks[0].melFeatures.allSatisfy(\.isFinite))
        // Whisper normalized log-mel lies in [-1.0, 2.0] for normal audio
        let minVal = chunks[0].melFeatures.map(Float.init).min() ?? 0
        let maxVal = chunks[0].melFeatures.map(Float.init).max() ?? 0
        XCTAssertGreaterThan(maxVal, minVal)
        XCTAssertGreaterThanOrEqual(minVal, -2.0)
        XCTAssertLessThanOrEqual(maxVal, 2.5)
    }

    func testSplitLongAudioCutsAtQuietBoundary() {
        // 70s audio with a quiet gap at 55.0s..56.0s
        let sr = MossWhisperMel.sampleRate
        var pcm = [Float](repeating: 0.4, count: 70 * sr)
        for i in (55 * sr)..<(56 * sr) { pcm[i] = 0.0 }

        let windows = MossWhisperMel.splitLongAudio(pcm16k: pcm, targetSeconds: 56.0, maxSeconds: 60.5, searchWindowSeconds: 4.0)
        XCTAssertEqual(windows.count, 2)
        let cutSec = Double(windows[0].count) / Double(sr)
        XCTAssertGreaterThanOrEqual(cutSec, 54.9)
        XCTAssertLessThanOrEqual(cutSec, 56.1)
        XCTAssertEqual(windows[0].count + windows[1].count, pcm.count)
    }

    // MARK: - 2. Streaming Parser & Adapter

    func testStreamingParserMatchesOneShotAcrossArbitraryChunkSizes() {
        let raw = "[0.48][S01]Welcome everyone[1.66][1.50][S02]Hi![2.10][12.26][S02]Let's check [2.00][笑声] details.[15.80]"
        let expected = MossTranscriptStreamParser.parse(raw)
        XCTAssertEqual(expected.count, 3)
        XCTAssertEqual(expected[0], MossTranscriptSegment(start: 0.48, end: 1.66, speaker: "S01", text: "Welcome everyone"))
        XCTAssertEqual(expected[1], MossTranscriptSegment(start: 1.50, end: 2.10, speaker: "S02", text: "Hi!"))
        XCTAssertEqual(expected[2], MossTranscriptSegment(start: 12.26, end: 15.80, speaker: "S02", text: "Let's check [2.00][笑声] details."))

        // Feed 1 character at a time to validate full state-machine lookahead & rollback parity
        var streamed = [MossTranscriptSegment]()
        var parser = MossTranscriptStreamParser()
        for ch in raw {
            streamed.append(contentsOf: parser.feed(String(ch)))
        }
        streamed.append(contentsOf: parser.finish())
        XCTAssertEqual(streamed, expected)
    }

    func testParserHandlesJitterMMSSLowercaseAndTruncatedTail() {
        let jittered = "[12.50][S01]嗯。[12.48][13.00][s02]好的。[14.00]"
        let jitterSegs = MossTranscriptStreamParser.parse(jittered)
        XCTAssertEqual(jitterSegs.count, 2)
        XCTAssertEqual(jitterSegs[0].text, "嗯。")
        XCTAssertEqual(jitterSegs[1].speaker, "S02")
        XCTAssertEqual(jitterSegs[1].text, "好的。")

        let mmss = "[01:02.5][s01]你好世界。[01:05.0]"
        let mmssSegs = MossTranscriptStreamParser.parse(mmss)
        XCTAssertEqual(mmssSegs.count, 1)
        XCTAssertEqual(mmssSegs[0].start, 62.5, accuracy: 1e-6)
        XCTAssertEqual(mmssSegs[0].speaker, "S01")

        let truncated = "[0.50][S01]正在说话被截断了"
        let recovered = MossTranscriptStreamParser.parse(truncated, fallbackEndTime: 6.0)
        XCTAssertEqual(recovered.count, 1)
        XCTAssertEqual(recovered[0].end, 6.0, accuracy: 1e-6)
        XCTAssertEqual(recovered[0].text, "正在说话被截断了")
    }

    func testAdapterFallbacksAndNonOverlappingSpans() {
        let speakerOnly = MossTranscriptAdapter.adapt(rawOutput: "[S01]我们先定方案。[S02]同意。", duration: 4.0)
        XCTAssertTrue(speakerOnly.usedFallback)
        XCTAssertEqual(speakerOnly.segments.map(\.speaker), ["S01", "S02"])
        XCTAssertEqual(speakerOnly.plainTranscript, "我们先定方案。同意。")

        let overlapping = [
            MossTranscriptSegment(start: 0.0, end: 5.0, speaker: "S01", text: "Hello there"),
            MossTranscriptSegment(start: 2.0, end: 3.0, speaker: "S02", text: "Yeah"),
        ]
        let spans = MossTranscriptAdapter.nonOverlappingSpeakerSpans(from: overlapping, minDuration: 0.8)
        XCTAssertEqual(spans[1]?.count, 2) // [0.0..2.0] and [3.0..5.0]
        XCTAssertEqual(spans[1]?[0].start ?? -1, 0.0, accuracy: 1e-6)
        XCTAssertEqual(spans[1]?[0].end ?? -1, 2.0, accuracy: 1e-6)
        XCTAssertEqual(spans[1]?[1].start ?? -1, 3.0, accuracy: 1e-6)
        XCTAssertEqual(spans[1]?[1].end ?? -1, 5.0, accuracy: 1e-6)
        XCTAssertNil(spans[2]) // completely overlapped by S01
    }

    // MARK: - 3. Streaming Loop Guard & Text Sanitizer

    func testStreamingLoopGuard() {
        let repeatLoop = "[1.0][S01]谢谢。[1.8][2.0][S01]谢谢。[2.8][3.0][S01]谢谢。[3.8][4.0][S01]谢谢。[4.8]"
        XCTAssertTrue(MossTranscriptAdapter.hasHallucinationLoop(in: repeatLoop))

        let numericLoop = "[1.0][S01]510[1.5][2.0][S01]1015[2.5][3.0][S01]1520[3.5]"
        XCTAssertTrue(MossTranscriptAdapter.hasHallucinationLoop(in: numericLoop))

        let denseEmptyLoop = "[1.23][S01][1.46][1.46][S01][1.69][1.69][S01][1.82][1.82][S01][1.95]"
        XCTAssertTrue(MossTranscriptAdapter.hasHallucinationLoop(in: denseEmptyLoop))

        let sparseCoughs = "[4.51][S01][5.51][10.11][S01][11.11][13.54][S01][14.54][16.98][S01][17.48]"
        XCTAssertFalse(MossTranscriptAdapter.hasHallucinationLoop(in: sparseCoughs))

        let normalDialogue = "[1.0][S01]好的。[1.8][2.0][S02]知道了。[2.9][3.2][S01]那出发吧。[4.5]"
        XCTAssertFalse(MossTranscriptAdapter.hasHallucinationLoop(in: normalDialogue))
    }

    func testSanitizerCleansNoiseRefusalsAnchorsAndLoops() {
        let rawSegments = [
            MossTranscriptSegment(start: 0.5, end: 2.0, speaker: "S01", text: "大家好[Laughter]今天开会。"),
            MossTranscriptSegment(start: 2.5, end: 3.0, speaker: "S01", text: "2530"),
            MossTranscriptSegment(start: 3.1, end: 3.4, speaker: "S01", text: "[clear throat]"),
            MossTranscriptSegment(start: 3.4, end: 3.6, speaker: "S01", text: "[coughs]"),
            MossTranscriptSegment(start: 3.6, end: 3.8, speaker: "S01", text: "..."),
            MossTranscriptSegment(start: 3.8, end: 3.9, speaker: "S01", text: "I'm sorry, I can't assist with that request."),
            MossTranscriptSegment(start: 4.0, end: 4.5, speaker: "S01", text: "谢谢。"),
            MossTranscriptSegment(start: 4.6, end: 5.0, speaker: "S01", text: "谢谢。"),
            MossTranscriptSegment(start: 5.1, end: 5.5, speaker: "S01", text: "谢谢。"),
        ]
        let sanitized = MossTranscriptAdapter.sanitizeSegments(rawSegments)
        XCTAssertEqual(sanitized.map(\.text), ["大家好今天开会。", "谢谢。"])

        // Token cycle trim detection
        let tokens: [Int32] = [10, 20, 30, 40, 30, 40, 30, 40, 30, 40, 30, 40]
        XCTAssertEqual(MossTextSanitizer.degenerateCycleTrimCount(tokens), 4)
    }

    // MARK: - 4. Tokenizer & 5-Second Time Anchors

    func testAudioSpanTimeMarkersMatchProcessor() {
        let digits: [Character: Int32] = [
            "0": 15, "1": 16, "2": 17, "3": 18, "4": 19,
            "5": 20, "6": 21, "7": 22, "8": 23, "9": 24,
        ]
        // 12 seconds -> 150 audio tokens -> markers at 5s (after 62 pads) and 10s (after 124 pads)
        let span = MossTranscriptAdapter.buildAudioSpanTokenIDs(
            audioTokenCount: 150,
            audioPadID: 151671,
            digitTokenIDs: digits,
            tokensPerSecond: 12.5,
            markerEverySeconds: 5,
            enableTimeMarker: true
        )
        XCTAssertEqual(span.filter { $0 == 151671 }.count, 150)
        // "5" (1 token) + "10" (2 tokens) = 3 marker tokens inserted -> 153 total
        XCTAssertEqual(span.count, 153)
        XCTAssertEqual(span[62], 20)      // "5"
        XCTAssertEqual(span[125], 16)     // "1"
        XCTAssertEqual(span[126], 15)     // "0"
    }

    func testDropTrailingIncompleteUTF8() {
        var bytes = Array("你好".utf8)
        bytes.removeLast() // Truncate the 3-byte UTF-8 sequence of "好"
        MossTokenizer.dropTrailingIncompleteUTF8(&bytes)
        XCTAssertEqual(String(decoding: bytes, as: UTF8.self), "你")
    }

    // MARK: - 5. Zero-Copy Mmap Int8 Embedding Reader

    func testMappedInt8EmbeddingsRoundTrip() throws {
        let vocab = 4
        let hidden = 8
        var weights = [Int8](repeating: 0, count: vocab * hidden)
        var scales = [Float16](repeating: 0, count: vocab)
        for v in 0..<vocab {
            scales[v] = Float16(0.25 * Float(v + 1))
            for h in 0..<hidden {
                weights[v * hidden + h] = Int8((v + 1) * (h - 3))
            }
        }

        let wBytes = vocab * hidden
        let sBytes = vocab * 2
        let header: [String: Any] = [
            "weight": ["dtype": "I8", "shape": [vocab, hidden], "data_offsets": [0, wBytes]],
            "scale": ["dtype": "F16", "shape": [vocab], "data_offsets": [wBytes, wBytes + sBytes]],
        ]
        let headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var fileData = Data()
        var hLen = UInt64(headerData.count).littleEndian
        withUnsafeBytes(of: &hLen) { fileData.append(contentsOf: $0) }
        fileData.append(headerData)
        weights.withUnsafeBytes { fileData.append(contentsOf: $0) }
        scales.withUnsafeBytes { fileData.append(contentsOf: $0) }

        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("moss-emb-test-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try fileData.write(to: tmp)

        let reader = try MossMappedEmbeddings(url: tmp)
        XCTAssertEqual(reader.vocabSize, vocab)
        XCTAssertEqual(reader.hiddenSize, hidden)

        var row = [Float16](repeating: 0, count: hidden)
        row.withUnsafeMutableBufferPointer { buf in
            reader.writeEmbedding(tokenId: 2, to: buf.baseAddress!)
        }
        // Row 2: scale = 0.75, weights = [3*(-3), 3*(-2), ..., 3*4]
        for h in 0..<hidden {
            let expected = Float16(Float(Int8(3 * (h - 3))) * Float(Float16(0.75)))
            XCTAssertEqual(row[h], expected)
        }
    }

    // MARK: - 6. Suffix Audio Anchor Bridge (Cross-Chunk Native Diarization)

    func testSuffixAnchorBridgeReversesAndPreservesTimestamps() {
        let sr = MossSuffixAnchorBridge.sampleRate
        let newAudio = (0..<(10 * sr)).map { i in Float(sin(Double(i) * 0.05)) * 0.08 }
        let anc1 = (0..<(25 * sr / 10)).map { i in Float(sin(Double(i) * 0.09)) * 0.02 }
        let anc2 = (0..<(25 * sr / 10)).map { i in Float(sin(Double(i) * 0.13)) * 0.09 }

        let bridge = MossSuffixAnchorBridge.prepare(
            newAudioPCM: newAudio,
            anchors: [
                MossSpeakerAnchor(canonicalSpeakerID: 1, pcm16k: anc1),
                MossSpeakerAnchor(canonicalSpeakerID: 2, pcm16k: anc2),
            ]
        )
        XCTAssertNotNil(bridge)
        guard let bridge else { return }
        XCTAssertEqual(bridge.contentDuration, 10.0, accuracy: 0.01)
        XCTAssertEqual(bridge.anchors.count, 2)
        XCTAssertEqual(bridge.anchors[0].startSeconds, 11.8, accuracy: 0.02)
        XCTAssertEqual(bridge.anchors[1].startSeconds, 15.3, accuracy: 0.02)

        // Worst-case same-speaker boundary: new_audio ends with S02 and Anchor 1 is also S02.
        let decoded: [MossTranscriptSegment] = [
            .init(start: 0.0, end: 5.5, speaker: "S01", text: "Speaker two opens."),
            .init(start: 6.0, end: 9.9, speaker: "S02", text: "Speaker one replies."),
            .init(start: 11.85, end: 14.25, speaker: "S02", text: "Anchor one."),
            .init(start: 15.35, end: 17.75, speaker: "S01", text: "Anchor two."),
        ]
        let resolved = MossSuffixAnchorBridge.resolve(segments: decoded, bridge: bridge, reservedSpeakerIDs: [1, 2])
        XCTAssertTrue(resolved.didApplyBridge)
        XCTAssertFalse(resolved.straddledAnchorBoundary)
        XCTAssertEqual(resolved.anchorMappedSpeakerIDs, [1, 2])
        XCTAssertEqual(resolved.contentSegments.count, 2)
        XCTAssertEqual(resolved.contentSegments[0].speaker, "S02")
        XCTAssertEqual(resolved.contentSegments[1].speaker, "S01")
        XCTAssertEqual(resolved.contentSegments[0].start, 0.0, accuracy: 0.01)
        XCTAssertEqual(resolved.contentSegments[1].end, 9.9, accuracy: 0.01)

        // New brand-new speaker stays distinct above reservedSpeakerIDs.
        let newSpk: [MossTranscriptSegment] = [
            .init(start: 0.2, end: 8.5, speaker: "S01", text: "Newcomer."),
            .init(start: 11.85, end: 14.20, speaker: "S02", text: "Anchor one."),
            .init(start: 15.35, end: 17.70, speaker: "S03", text: "Anchor two."),
        ]
        let resolvedNew = MossSuffixAnchorBridge.resolve(segments: newSpk, bridge: bridge, reservedSpeakerIDs: [1, 2, 3])
        XCTAssertTrue(resolvedNew.didApplyBridge)
        XCTAssertTrue(resolvedNew.anchorMappedSpeakerIDs.isEmpty)
        XCTAssertEqual(resolvedNew.contentSegments.first?.speaker, "S04")

        // Silent content never leaks anchor transcripts.
        let silentOnly: [MossTranscriptSegment] = [
            .init(start: 11.85, end: 14.20, speaker: "S01", text: "Anchor one."),
        ]
        let resolvedSilent = MossSuffixAnchorBridge.resolve(segments: silentOnly, bridge: bridge)
        XCTAssertTrue(resolvedSilent.contentSegments.isEmpty)

        // Straddled boundary flags retry; collapsed anchors refuse to lock; 56s clips skip bridge.
        let straddled = MossSuffixAnchorBridge.resolve(
            segments: [.init(start: 7.5, end: 13.8, speaker: "S01", text: "Straddled.")],
            bridge: bridge
        )
        XCTAssertTrue(straddled.straddledAnchorBoundary)
        XCTAssertFalse(straddled.didApplyBridge)

        let collapsed = MossSuffixAnchorBridge.resolve(
            segments: [
                .init(start: 0.5, end: 8.0, speaker: "S01", text: "Body."),
                .init(start: 11.85, end: 14.25, speaker: "S01", text: "A1."),
                .init(start: 15.35, end: 17.75, speaker: "S01", text: "A2."),
            ],
            bridge: bridge
        )
        XCTAssertFalse(collapsed.didApplyBridge)
        XCTAssertTrue(collapsed.anchorMappedSpeakerIDs.isEmpty)

        let tooLong = [Float](repeating: 0.05, count: 56 * sr)
        XCTAssertNil(MossSuffixAnchorBridge.prepare(newAudioPCM: tooLong, anchors: [MossSpeakerAnchor(canonicalSpeakerID: 1, pcm16k: anc1)]))
    }

    // MARK: - 7. v2 Runtime Additions (Incremental Decode, Cache, SIMD8 Tail, Top-K Models)

    func testTokenizerCachedAndIncrementalUTF8Decode() throws {
        // Minimal GPT-2 byte-level BPE tokenizer covering ASCII + raw UTF-8 bytes of "你好"
        // (你 = 0xE4 0xBD 0xA0, 好 = 0xE5 0xA5 0xBD) split across token boundaries.
        // GPT-2 byte->unicode: 0xE4 -> U+00E4, 0xBD -> U+00BD, 0xA0 -> U+0142 ('ł'),
        // 0xE5 -> U+00E5, 0xA5 -> U+00A5.
        let json: [String: Any] = [
            "model": [
                "vocab": [
                    "h": 0, "i": 1,
                    "\u{00E4}": 2, "\u{00BD}": 3, "\u{0142}": 4,
                    "\u{00E5}": 5, "\u{00A5}": 6,
                ],
                "merges": [] as [String],
            ],
            "added_tokens": [
                ["id": 151643, "content": "<|endoftext|>", "special": true],
                ["id": 151644, "content": "<|im_start|>", "special": true],
                ["id": 151645, "content": "<|im_end|>", "special": true],
                ["id": 151669, "content": "<|audio_start|>", "special": true],
                ["id": 151670, "content": "<|audio_end|>", "special": true],
                ["id": 151671, "content": "<|audio_pad|>", "special": true],
            ],
        ]
        let data = try JSONSerialization.data(withJSONObject: json)
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("moss-tok-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try data.write(to: tmp)

        let tok1 = try MossTokenizer.cached(tokenizerJSONURL: tmp)
        let tok2 = try MossTokenizer.cached(tokenizerJSONURL: tmp)
        XCTAssertTrue(tok1 === tok2)

        // Feed split 3-byte UTF-8 tokens one chunk at a time: [0,1,2] -> "hi" (0xE4 pending), [3,4,5] -> "你" (0xE5 pending), [6,3] -> "好"
        let tokens: [Int32] = [0, 1, 2, 3, 4, 5, 6, 3]
        var pending = [UInt8]()
        let p1 = tok1.decodeIncremental(tokens[0..<3], pendingBytes: &pending)
        let p2 = tok1.decodeIncremental(tokens[3..<6], pendingBytes: &pending)
        let p3 = tok1.decodeIncremental(tokens[6..<8], pendingBytes: &pending)
        XCTAssertEqual(p1, "hi")
        XCTAssertEqual(p2, "你")
        XCTAssertEqual(p3, "好")
        XCTAssertTrue(pending.isEmpty)
        XCTAssertEqual(p1 + p2 + p3, tok1.decode(tokens))
    }

    func testMappedInt8EmbeddingsSIMD8AndScalarTail() throws {
        // Hidden size 11 exercises 1 full SIMD8<Float> vector (8 lanes) + 3 scalar tail elements.
        let vocab = 2
        let hidden = 11
        var weights = [Int8](repeating: 0, count: vocab * hidden)
        var scales = [Float16](repeating: 0, count: vocab)
        for v in 0..<vocab {
            scales[v] = Float16(0.125 * Float(v + 1))
            for h in 0..<hidden {
                weights[v * hidden + h] = Int8((h - 5) * (v + 2))
            }
        }
        let wBytes = vocab * hidden
        let sBytes = vocab * 2
        let header: [String: Any] = [
            "weight": ["dtype": "I8", "shape": [vocab, hidden], "data_offsets": [0, wBytes]],
            "scale": ["dtype": "F16", "shape": [vocab], "data_offsets": [wBytes, wBytes + sBytes]],
        ]
        let headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var fileData = Data()
        var hLen = UInt64(headerData.count).littleEndian
        withUnsafeBytes(of: &hLen) { fileData.append(contentsOf: $0) }
        fileData.append(headerData)
        weights.withUnsafeBytes { fileData.append(contentsOf: $0) }
        scales.withUnsafeBytes { fileData.append(contentsOf: $0) }

        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("moss-emb-tail-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try fileData.write(to: tmp)

        let reader = try MossMappedEmbeddings(url: tmp)
        var row = [Float16](repeating: 0, count: hidden)
        row.withUnsafeMutableBufferPointer { buf in
            reader.writeEmbedding(tokenId: 1, to: buf.baseAddress!)
        }
        for h in 0..<hidden {
            let expected = Float16(Float(Int8((h - 5) * 3)) * Float(Float16(0.25)))
            XCTAssertEqual(row[h], expected)
        }
    }

    func testTopKCandidateModelDefaultsAndEquality() {
        let cand = MossTokenCandidate(
            tokenText: "向",
            probability: 0.37,
            alternatives: [MossTokenAlternative(text: "象", probability: 0.29)],
            contextSnippet: "在赏向街"
        )
        let res = MossTranscriptionResult(
            segments: [],
            plainText: "",
            rawOutput: "",
            usedFallback: false,
            latencyMs: 100,
            tokenCount: 10,
            audioSeconds: 2.0,
            lowConfidenceHints: [cand]
        )
        XCTAssertEqual(res.lowConfidenceHints.count, 1)
        XCTAssertEqual(res.lowConfidenceHints.first?.alternatives.first?.text, "象")
        XCTAssertEqual(res.lowConfidenceHints.first?.contextSnippet, "在赏向街")
    }

    func testTokenizerParsesTypedPairMergesAndLegacyStringMerges() throws {
        let pairJSON = """
        {
          "added_tokens": [
            {"id": 151643, "content": "<|endoftext|>", "special": true},
            {"id": 151644, "content": "<|im_start|>", "special": true},
            {"id": 151645, "content": "<|im_end|>", "special": true},
            {"id": 151669, "content": "<|audio_start|>", "special": true},
            {"id": 151670, "content": "<|audio_end|>", "special": true},
            {"id": 151671, "content": "<|audio_pad|>", "special": true}
          ],
          "model": {
            "vocab": {"a": 1, "b": 2, "ab": 3},
            "merges": [["a", "b"]]
          }
        }
        """
        let legacyJSON = pairJSON.replacingOccurrences(of: #"["a", "b"]"#, with: #""a b""#)

        let typedTok = try MossTokenizer(tokenizerJSONData: Data(pairJSON.utf8))
        let legacyTok = try MossTokenizer(tokenizerJSONData: Data(legacyJSON.utf8))
        XCTAssertEqual(typedTok.encode("ab"), [3])
        XCTAssertEqual(legacyTok.encode("ab"), [3])
        XCTAssertEqual(typedTok.decode([3]), "ab")
        XCTAssertEqual(legacyTok.decode([3]), "ab")
        XCTAssertEqual(typedTok.audioPadID, 151671)
        _ = MossTokenizer.releaseCachedTokenizers()
    }
}
