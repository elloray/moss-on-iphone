import Foundation
import os

/// Pure-Swift, 100% offline Byte-Level BPE tokenizer reading HuggingFace `tokenizer.json`
/// for MOSS-Transcribe-Diarize (Qwen3 vocab + merges + added_tokens + NFC + GPT-2 regex).
/// Runs identically on iOS Device, iOS Simulator, and macOS with zero third-party dependencies.
public final class MossTokenizer: @unchecked Sendable {
    private struct CacheKey: Hashable {
        let path: String
        let size: Int64
        let mtime: TimeInterval
    }
    private static let cacheLock = OSAllocatedUnfairLock(initialState: [CacheKey: MossTokenizer]())

    /// Drops cached tokenizers on memory warnings without invalidating any active engine reference.
    @discardableResult
    public static func releaseCachedTokenizers() -> Int {
        let held = cacheLock.withLock { store -> [CacheKey: MossTokenizer] in
            let old = store
            store = [:]
            return old
        }
        return held.count
    }

    /// Returns a process-cached tokenizer for `tokenizerJSONURL`, avoiding re-parsing the ~11 MB
    /// `tokenizer.json` (151k vocab + 151k BPE merges + regex) across repeated engine loads.
    public static func cached(tokenizerJSONURL: URL) throws -> MossTokenizer {
        let standardized = tokenizerJSONURL.standardizedFileURL
        let attrs = try? FileManager.default.attributesOfItem(atPath: standardized.path)
        let size = (attrs?[.size] as? NSNumber)?.int64Value ?? -1
        let mtime = (attrs?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        let key = CacheKey(path: standardized.path, size: size, mtime: mtime)
        if let hit = cacheLock.withLock({ $0[key] }) {
            return hit
        }
        let created = try MossTokenizer(tokenizerJSONURL: standardized)
        cacheLock.withLock { store in
            if store.count >= 2 {
                store.removeAll(keepingCapacity: true)
            }
            store[key] = created
        }
        return created
    }
    private let vocab: [String: Int32]
    private let idToToken: [Int32: String]
    private let mergeRanks: [String: Int]
    private let addedTokens: [String: Int32]
    private let specialTokenIDs: Set<Int32>
    private let splitRegex: NSRegularExpression
    private let addedRegex: NSRegularExpression?
    private let byteToUnicode: [String]
    private let unicodeToByte: [UnicodeScalar: UInt8]

    /// Canonical MOSS-Transcribe-Diarize special token IDs.
    public let endOfTextID: Int32
    public let imStartID: Int32
    public let imEndID: Int32
    public let audioStartID: Int32
    public let audioEndID: Int32
    public let audioPadID: Int32

    private static let qwenSplitPattern =
        #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

    private typealias Tables = (
        vocab: [String: Int32],
        reverse: [Int32: String],
        added: [String: Int32],
        special: Set<Int32>,
        ranks: [String: Int]
    )

    /// Fast typed decoder for standard Hugging Face `tokenizer.json` (two-string merge pairs).
    /// Avoids building an intermediate Objective-C `JSONSerialization` tree (~2x faster cold parse).
    private struct TypedTables: Decodable {
        private enum Key: String, CodingKey { case model, vocab, merges, added_tokens }
        private struct AddedToken: Decodable {
            let id: Int32
            let content: String
            let special: Bool
        }

        let value: Tables

        init(from decoder: Decoder) throws {
            let root = try decoder.container(keyedBy: Key.self)
            let model = try root.nestedContainer(keyedBy: Key.self, forKey: .model)
            var vocab = try model.decode([String: Int32].self, forKey: .vocab)
            let tokens = (try root.decodeIfPresent([AddedToken].self, forKey: .added_tokens)) ?? []
            var reverse = [Int32: String]()
            reverse.reserveCapacity(vocab.count + tokens.count)
            for (text, id) in vocab {
                guard reverse.updateValue(text, forKey: id) == nil else {
                    throw MossASRError.invalidTokenizer("Duplicate token ID in tokenizer.json.")
                }
            }
            var added = [String: Int32]()
            added.reserveCapacity(tokens.count)
            var special = Set<Int32>()
            for token in tokens {
                vocab[token.content] = token.id
                added[token.content] = token.id
                reverse[token.id] = token.content
                if token.special { special.insert(token.id) }
            }
            var merges = try model.nestedUnkeyedContainer(forKey: .merges)
            var ranks = [String: Int]()
            ranks.reserveCapacity(merges.count ?? 0)
            while !merges.isAtEnd {
                let index = merges.currentIndex
                var pair = try merges.nestedUnkeyedContainer()
                let left = try pair.decode(String.self)
                let right = try pair.decode(String.self)
                guard pair.isAtEnd else {
                    throw MossASRError.invalidTokenizer("Invalid merge pair in tokenizer.json.")
                }
                ranks[left + " " + right] = index
            }
            value = (vocab, reverse, added, special, ranks)
        }
    }

    private static func fallbackTables(_ data: Data) throws -> Tables {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let rawVocab = model["vocab"] as? [String: Any],
              let rawMerges = model["merges"] as? [Any] else {
            throw MossASRError.invalidTokenizer("Missing model.vocab or model.merges in tokenizer.json.")
        }

        var vocabMap = [String: Int32]()
        vocabMap.reserveCapacity(rawVocab.count + 64)
        var revMap = [Int32: String]()
        revMap.reserveCapacity(rawVocab.count + 64)

        for (token, value) in rawVocab {
            guard let idNum = value as? NSNumber else { continue }
            let id = idNum.int32Value
            vocabMap[token] = id
            revMap[id] = token
        }

        var addedMap = [String: Int32]()
        var specialSet = Set<Int32>()
        if let rawAdded = root["added_tokens"] as? [[String: Any]] {
            for entry in rawAdded {
                guard let content = entry["content"] as? String,
                      let idNum = entry["id"] as? NSNumber else { continue }
                let id = idNum.int32Value
                addedMap[content] = id
                vocabMap[content] = id
                revMap[id] = content
                if (entry["special"] as? Bool) == true {
                    specialSet.insert(id)
                }
            }
        }

        var ranks = [String: Int]()
        ranks.reserveCapacity(rawMerges.count)
        for (idx, item) in rawMerges.enumerated() {
            if let pair = item as? [String], pair.count == 2 {
                ranks[pair[0] + " " + pair[1]] = idx
            } else if let line = item as? String {
                ranks[line] = idx
            }
        }
        return (vocabMap, revMap, addedMap, specialSet, ranks)
    }

    public convenience init(tokenizerJSONURL: URL) throws {
        let data = try Data(contentsOf: tokenizerJSONURL)
        try self.init(tokenizerJSONData: data)
    }

    public init(tokenizerJSONData data: Data) throws {
        let tables: Tables
        if let typed = try? JSONDecoder().decode(TypedTables.self, from: data) {
            tables = typed.value
        } else {
            tables = try Self.fallbackTables(data)
        }
        let vocabMap = tables.vocab
        let revMap = tables.reverse
        let addedMap = tables.added
        let specialSet = tables.special
        let ranks = tables.ranks

        // Build GPT-2 reversible byte <-> unicode tables
        var bs = [Int]()
        bs.append(contentsOf: 33...126)
        bs.append(contentsOf: 161...172)
        bs.append(contentsOf: 174...255)
        var cs = bs
        var extra = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
        }
        var b2u = [String](repeating: "", count: 256)
        var u2b = [UnicodeScalar: UInt8]()
        u2b.reserveCapacity(256)
        for i in 0..<bs.count {
            let scalar = UnicodeScalar(cs[i])!
            b2u[bs[i]] = String(scalar)
            u2b[scalar] = UInt8(bs[i])
        }

        self.vocab = vocabMap
        self.idToToken = revMap
        self.mergeRanks = ranks
        self.addedTokens = addedMap
        self.specialTokenIDs = specialSet
        self.byteToUnicode = b2u
        self.unicodeToByte = u2b
        self.splitRegex = try NSRegularExpression(pattern: Self.qwenSplitPattern, options: [])

        if !addedMap.isEmpty {
            let escaped = addedMap.keys
                .sorted { $0.count > $1.count }
                .map(NSRegularExpression.escapedPattern(for:))
                .joined(separator: "|")
            self.addedRegex = try? NSRegularExpression(pattern: escaped, options: [])
        } else {
            self.addedRegex = nil
        }

        self.endOfTextID = vocabMap["<|endoftext|>"] ?? 151643
        self.imStartID = vocabMap["<|im_start|>"] ?? 151644
        self.imEndID = vocabMap["<|im_end|>"] ?? 151645
        self.audioStartID = vocabMap["<|audio_start|>"] ?? 151669
        self.audioEndID = vocabMap["<|audio_end|>"] ?? 151670
        self.audioPadID = vocabMap["<|audio_pad|>"] ?? 151671
    }

    public func encode(_ text: String) -> [Int32] {
        guard !text.isEmpty else { return [] }
        if let addedRegex {
            let ns = text as NSString
            let matches = addedRegex.matches(in: text, range: NSRange(location: 0, length: ns.length))
            if !matches.isEmpty {
                var out = [Int32]()
                var cursor = 0
                for match in matches {
                    if match.range.location > cursor {
                        let plain = ns.substring(with: NSRange(location: cursor, length: match.range.location - cursor))
                        encodePlain(plain, into: &out)
                    }
                    let tok = ns.substring(with: match.range)
                    if let id = addedTokens[tok] {
                        out.append(id)
                    } else {
                        encodePlain(tok, into: &out)
                    }
                    cursor = match.range.location + match.range.length
                }
                if cursor < ns.length {
                    encodePlain(ns.substring(from: cursor), into: &out)
                }
                return out
            }
        }
        var out = [Int32]()
        encodePlain(text, into: &out)
        return out
    }

    private func encodePlain(_ text: String, into out: inout [Int32]) {
        guard !text.isEmpty else { return }
        let normalized = text.precomposedStringWithCanonicalMapping
        let ns = normalized as NSString
        let matches = splitRegex.matches(in: normalized, range: NSRange(location: 0, length: ns.length))
        for match in matches {
            let piece = ns.substring(with: match.range)
            var symbols = [String]()
            let utf8 = Array(piece.utf8)
            symbols.reserveCapacity(utf8.count)
            for b in utf8 {
                symbols.append(byteToUnicode[Int(b)])
            }
            let merged = applyBPE(symbols)
            for token in merged {
                if let id = vocab[token] {
                    out.append(id)
                }
            }
        }
    }

    private func applyBPE(_ initial: [String]) -> [String] {
        var word = initial
        guard word.count > 1 else { return word }
        while word.count > 1 {
            var bestRank = Int.max
            var bestPairLeft = ""
            var bestPairRight = ""
            for i in 0..<(word.count - 1) {
                let key = word[i] + " " + word[i + 1]
                if let rank = mergeRanks[key], rank < bestRank {
                    bestRank = rank
                    bestPairLeft = word[i]
                    bestPairRight = word[i + 1]
                }
            }
            if bestRank == Int.max { break }
            var next = [String]()
            next.reserveCapacity(word.count)
            var i = 0
            while i < word.count {
                if i + 1 < word.count && word[i] == bestPairLeft && word[i + 1] == bestPairRight {
                    next.append(bestPairLeft + bestPairRight)
                    i += 2
                } else {
                    next.append(word[i])
                    i += 1
                }
            }
            word = next
        }
        return word
    }

    /// Drops any truncated multi-byte UTF-8 sequence at the tail of `bytes` so hitting
    /// `maxNewTokens` or loop truncation never emits a trailing U+FFFD.
    public static func dropTrailingIncompleteUTF8(_ bytes: inout [UInt8]) {
        guard !bytes.isEmpty else { return }
        var idx = bytes.count - 1
        var contCount = 0
        while idx >= 0, (bytes[idx] & 0xC0) == 0x80, contCount < 3 {
            contCount += 1
            idx -= 1
        }
        guard idx >= 0 else {
            bytes.removeLast(contCount)
            return
        }
        let lead = bytes[idx]
        let expected: Int
        switch lead {
        case 0x00...0x7F: expected = 1
        case 0xC2...0xDF: expected = 2
        case 0xE0...0xEF: expected = 3
        case 0xF0...0xF4: expected = 4
        default:
            bytes.removeSubrange(idx...)
            return
        }
        if bytes.count - idx < expected {
            bytes.removeSubrange(idx...)
        }
    }

    public func decode(_ ids: [Int32], skipSpecialTokens: Bool = true) -> String {
        var bytes = [UInt8]()
        bytes.reserveCapacity(ids.count * 3)
        var result = ""
        func flushBytes() {
            Self.dropTrailingIncompleteUTF8(&bytes)
            guard !bytes.isEmpty else { return }
            result += String(decoding: bytes, as: UTF8.self)
            bytes.removeAll(keepingCapacity: true)
        }
        for id in ids {
            if skipSpecialTokens && specialTokenIDs.contains(id) {
                continue
            }
            guard let tok = idToToken[id] else { continue }
            if addedTokens[tok] != nil {
                flushBytes()
                result += tok
                continue
            }
            for scalar in tok.unicodeScalars {
                if let b = unicodeToByte[scalar] {
                    bytes.append(b)
                } else {
                    flushBytes()
                    result.unicodeScalars.append(scalar)
                }
            }
        }
        flushBytes()
        return result
    }

    /// Streaming incremental decoder that preserves incomplete trailing UTF-8 bytes in `pendingBytes`
    /// across calls so decode-time loop guards run in O(1) per token instead of O(N^2) prefix re-decoding.
    public func decodeIncremental(
        _ ids: ArraySlice<Int32>,
        pendingBytes: inout [UInt8],
        skipSpecialTokens: Bool = true
    ) -> String {
        guard !ids.isEmpty else { return "" }
        var result = ""
        func flushCompleteUTF8() {
            guard !pendingBytes.isEmpty else { return }
            let tailStart = incompleteUTF8TailStart(in: pendingBytes)
            if tailStart > 0 {
                result += String(decoding: pendingBytes[..<tailStart], as: UTF8.self)
                pendingBytes.removeFirst(tailStart)
            }
        }
        for id in ids {
            if skipSpecialTokens && specialTokenIDs.contains(id) { continue }
            guard let tok = idToToken[id] else { continue }
            if addedTokens[tok] != nil {
                flushCompleteUTF8()
                pendingBytes.removeAll(keepingCapacity: true)
                result += tok
                continue
            }
            for scalar in tok.unicodeScalars {
                if let b = unicodeToByte[scalar] {
                    pendingBytes.append(b)
                } else {
                    flushCompleteUTF8()
                    pendingBytes.removeAll(keepingCapacity: true)
                    result.unicodeScalars.append(scalar)
                }
            }
        }
        flushCompleteUTF8()
        return result
    }

    private func incompleteUTF8TailStart(in bytes: [UInt8]) -> Int {
        guard !bytes.isEmpty else { return 0 }
        var idx = bytes.count - 1
        var contCount = 0
        while idx >= 0, (bytes[idx] & 0xC0) == 0x80, contCount < 3 {
            contCount += 1
            idx -= 1
        }
        guard idx >= 0 else { return 0 }
        let lead = bytes[idx]
        let expected: Int
        switch lead {
        case 0x00...0x7F: expected = 1
        case 0xC2...0xDF: expected = 2
        case 0xE0...0xEF: expected = 3
        case 0xF0...0xF4: expected = 4
        default: return bytes.count
        }
        return (bytes.count - idx < expected) ? idx : bytes.count
    }

    /// Builds exact MOSS-Transcribe-Diarize prompt token IDs, expanding `<|audio_pad|>` with
    /// periodic numeric time anchors (default every 5s at `12.5 tok/s`), matching HuggingFace
    /// `MossTranscribeDiarizeProcessor` token-for-token.
    public func buildPromptTokenIDs(
        audioTokenCount: Int,
        audioPadID overrideAudioPadID: Int32? = nil,
        tokensPerSecond: Double = 12.5,
        markerEverySeconds: Int = 5,
        enableTimeMarker: Bool = true,
        includeTimestamps: Bool = true,
        preferChinese: Bool = true
    ) -> [Int32] {
        var digitIDs: [Character: Int32] = [:]
        for d in "0123456789" {
            let enc = encode(String(d))
            if enc.count == 1 {
                digitIDs[d] = enc[0]
            }
        }
        let padID = overrideAudioPadID ?? audioPadID
        let audioSpan = MossTranscriptAdapter.buildAudioSpanTokenIDs(
            audioTokenCount: audioTokenCount,
            audioPadID: padID,
            digitTokenIDs: digitIDs,
            tokensPerSecond: tokensPerSecond,
            markerEverySeconds: markerEverySeconds,
            enableTimeMarker: enableTimeMarker
        )
        let instruction = MossTranscriptAdapter.buildPrompt(
            includeTimestamps: includeTimestamps,
            preferChinese: preferChinese
        )

        var ids = [Int32]()
        ids.reserveCapacity(audioSpan.count + 128)
        ids.append(imStartID)
        ids.append(contentsOf: encode("system\nYou are a helpful assistant."))
        ids.append(imEndID)
        ids.append(contentsOf: encode("\n"))
        ids.append(imStartID)
        ids.append(contentsOf: encode("user\n"))
        ids.append(audioStartID)
        ids.append(contentsOf: audioSpan)
        ids.append(audioEndID)
        ids.append(contentsOf: encode("\n"))
        ids.append(contentsOf: encode(instruction))
        ids.append(imEndID)
        ids.append(contentsOf: encode("\n"))
        ids.append(imStartID)
        ids.append(contentsOf: encode("assistant\n"))
        return ids
    }
}
