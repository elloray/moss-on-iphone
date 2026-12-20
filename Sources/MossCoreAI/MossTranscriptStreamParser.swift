import Foundation

/// Single speaker-attributed, audio-timed utterance parsed from MOSS-Transcribe-Diarize output:
/// `[start][Sxx]text[end]`
public struct MossTranscriptSegment: Codable, Equatable, Sendable {
    public var start: TimeInterval
    public var end: TimeInterval
    /// Canonical speaker label (e.g. `"S01"`, `"S02"`), or empty string when untagged fallback was used.
    public var speaker: String
    public var text: String

    public init(start: TimeInterval, end: TimeInterval, speaker: String, text: String) {
        self.start = start
        self.end = end
        self.speaker = speaker
        self.text = text
    }

    /// 1-based numeric speaker index parsed from labels like `"S01"` -> `1`, `"s12"` -> `12`.
    public var speakerNumber: Int? {
        guard speaker.count >= 2, let first = speaker.first, first == "S" || first == "s" else { return nil }
        let digits = speaker.dropFirst()
        guard digits.allSatisfy({ $0 >= "0" && $0 <= "9" }) else { return nil }
        return Int(digits)
    }
}

/// Streaming single-pass state-machine parser for compact MOSS-Transcribe-Diarize transcripts.
///
/// Faithfully mirrors OpenMOSS's reference `TranscriptStreamParser`, hardened for quantized on-device output:
/// - Expected segment format: `[start][Sxx]text[end]` (also accepts `MM:SS(.xx)`, `[s01]`, and minor bracket whitespace).
/// - Zero regexes; tolerates literal brackets inside spoken text (e.g. `[笑声]`, `[1]`, `[2.00][笑声]`, invalid timestamps)
///   and looks ahead past `[end]` until confirming a valid `[nextStart][Sxx]` or `finish()`.
/// - Tolerates minor quantization jitter where `[end]` trails `[start]` by `<= 0.25s` instead of swallowing the next turn.
/// - Optionally recovers a truncated final segment when decoding hits `maxNewTokens` before closing `[end]`.
/// - Preserves overlapping timestamps (crosstalk / backchannels) without dropping turns.
public struct MossTranscriptStreamParser: Sendable {
    private enum State: Sendable {
        case seekStart
        case readStart
        case expectSpeakerOpen
        case readSpeaker
        case readText
        case readEnd
        case afterEnd
        case afterEndReadNextStart
        case afterEndExpectNextSpeakerOpen
        case afterEndReadNextSpeaker
    }

    public let stripText: Bool
    public let skipEmpty: Bool

    private var state: State = .seekStart
    private var token = ""
    private var text = ""
    private var pendingAfterEnd = ""
    private var startTime: TimeInterval?
    private var endTime: TimeInterval?
    private var endToken = ""
    private var speaker: String?

    private var nextToken = ""
    private var nextStartTime: TimeInterval?
    private var nextStartRaw = ""
    private var nextPendingBeforeSpeaker = ""

    private static let endJitterTolerance: TimeInterval = 0.25

    public init(stripText: Bool = true, skipEmpty: Bool = true) {
        self.stripText = stripText
        self.skipEmpty = skipEmpty
    }

    public mutating func reset() {
        state = .seekStart
        token.removeAll(keepingCapacity: true)
        text.removeAll(keepingCapacity: true)
        pendingAfterEnd.removeAll(keepingCapacity: true)
        startTime = nil
        endTime = nil
        endToken.removeAll(keepingCapacity: true)
        speaker = nil
        clearLookahead()
    }

    private mutating func clearLookahead() {
        nextToken.removeAll(keepingCapacity: true)
        nextStartTime = nil
        nextStartRaw.removeAll(keepingCapacity: true)
        nextPendingBeforeSpeaker.removeAll(keepingCapacity: true)
    }

    /// Consumes a streamed text chunk and returns newly completed segments.
    public mutating func feed(_ chunk: String) -> [MossTranscriptSegment] {
        var out: [MossTranscriptSegment] = []
        feed(chunk) { out.append($0) }
        return out
    }

    /// Consumes a streamed text chunk and emits newly completed segments via `emit`.
    public mutating func feed(_ chunk: String, emit: (MossTranscriptSegment) -> Void) {
        for ch in chunk {
            switch state {
            case .seekStart:
                handleSeekStart(ch)
            case .readStart:
                handleReadStart(ch)
            case .expectSpeakerOpen:
                handleExpectSpeakerOpen(ch)
            case .readSpeaker:
                handleReadSpeaker(ch)
            case .readText:
                handleReadText(ch)
            case .readEnd:
                handleReadEnd(ch)
            case .afterEnd:
                handleAfterEnd(ch)
            case .afterEndReadNextStart:
                handleAfterEndReadNextStart(ch)
            case .afterEndExpectNextSpeakerOpen:
                handleAfterEndExpectNextSpeakerOpen(ch)
            case .afterEndReadNextSpeaker:
                handleAfterEndReadNextSpeaker(ch, emit: emit)
            }
        }
    }

    /// Finalizes the stream and returns any last completed segment (and optionally recovers a truncated tail
    /// when `fallbackEndTime` is supplied).
    public mutating func finish(fallbackEndTime: TimeInterval? = nil) -> [MossTranscriptSegment] {
        var out: [MossTranscriptSegment] = []
        finish(fallbackEndTime: fallbackEndTime) { out.append($0) }
        return out
    }

    /// Finalizes the stream and emits any last completed segment via `emit`.
    public mutating func finish(fallbackEndTime: TimeInterval? = nil, emit: (MossTranscriptSegment) -> Void) {
        switch state {
        case .afterEnd, .afterEndReadNextStart, .afterEndExpectNextSpeakerOpen, .afterEndReadNextSpeaker:
            emitCurrentSegment(emit: emit)
        case .readText, .readEnd:
            if let fallbackEnd = fallbackEndTime,
               fallbackEnd.isFinite,
               let start = startTime,
               speaker != nil {
                endTime = max(start, fallbackEnd)
                emitCurrentSegment(emit: emit)
            } else {
                reset()
            }
        case .seekStart, .readStart, .expectSpeakerOpen, .readSpeaker:
            reset()
        }
    }

    /// Convenience one-shot parser for complete transcript strings.
    public static func parse(
        _ raw: String,
        stripText: Bool = true,
        skipEmpty: Bool = true,
        fallbackEndTime: TimeInterval? = nil
    ) -> [MossTranscriptSegment] {
        var parser = MossTranscriptStreamParser(stripText: stripText, skipEmpty: skipEmpty)
        var segments = parser.feed(raw)
        segments.append(contentsOf: parser.finish(fallbackEndTime: fallbackEndTime))
        return segments
    }

    // MARK: - State Handlers

    private mutating func handleSeekStart(_ ch: Character) {
        if ch == "[" {
            token.removeAll(keepingCapacity: true)
            state = .readStart
        }
    }

    private mutating func handleReadStart(_ ch: Character) {
        if ch == "]" {
            if let parsed = Self.parseTimestamp(token) {
                startTime = parsed
                token.removeAll(keepingCapacity: true)
                state = .expectSpeakerOpen
            } else {
                reset()
            }
            return
        }
        if Self.isTimestampChar(ch) {
            token.append(ch)
            if token.count <= 32 { return }
        }
        reset()
        if ch == "[" {
            state = .readStart
        }
    }

    private mutating func handleExpectSpeakerOpen(_ ch: Character) {
        if ch == "[" {
            token.removeAll(keepingCapacity: true)
            state = .readSpeaker
        } else if !ch.isWhitespace {
            reset()
        }
    }

    private mutating func handleReadSpeaker(_ ch: Character) {
        if ch == "]" {
            if let parsed = Self.parseSpeaker(token) {
                speaker = parsed
                text.removeAll(keepingCapacity: true)
                token.removeAll(keepingCapacity: true)
                state = .readText
            } else {
                reset()
            }
            return
        }
        if Self.isSpeakerChar(ch) {
            token.append(ch)
            if token.count <= 16 { return }
        }
        reset()
        if ch == "[" {
            state = .readStart
        }
    }

    private mutating func handleReadText(_ ch: Character) {
        if ch == "[" {
            token.removeAll(keepingCapacity: true)
            state = .readEnd
        } else {
            text.append(ch)
        }
    }

    private mutating func handleReadEnd(_ ch: Character) {
        if ch == "]" {
            if let parsed = Self.parseTimestamp(token),
               let start = startTime,
               parsed + Self.endJitterTolerance >= start {
                endTime = max(start, parsed)
                endToken = token
                pendingAfterEnd.removeAll(keepingCapacity: true)
                clearLookahead()
                state = .afterEnd
            } else {
                text.append("[")
                text.append(token)
                text.append("]")
                state = .readText
            }
            token.removeAll(keepingCapacity: true)
            return
        }
        if ch == "[" {
            text.append("[")
            text.append(token)
            token.removeAll(keepingCapacity: true)
            return
        }
        if Self.isTimestampChar(ch) {
            token.append(ch)
            if token.count <= 32 { return }
        }
        text.append("[")
        text.append(token)
        text.append(ch)
        token.removeAll(keepingCapacity: true)
        state = .readText
    }

    private mutating func handleAfterEnd(_ ch: Character) {
        if ch == "[" {
            nextToken.removeAll(keepingCapacity: true)
            state = .afterEndReadNextStart
            return
        }
        if ch.isWhitespace {
            pendingAfterEnd.append(ch)
            return
        }
        rollbackEndToText(trailing: String(ch))
    }

    private mutating func handleAfterEndReadNextStart(_ ch: Character) {
        if ch == "]" {
            if let parsed = Self.parseTimestamp(nextToken) {
                nextStartTime = parsed
                nextStartRaw = nextToken
                nextToken.removeAll(keepingCapacity: true)
                nextPendingBeforeSpeaker.removeAll(keepingCapacity: true)
                state = .afterEndExpectNextSpeakerOpen
            } else {
                rollbackEndToText(trailing: "[\(nextToken)]")
            }
            return
        }
        if Self.isTimestampChar(ch) {
            nextToken.append(ch)
            if nextToken.count <= 32 { return }
        }
        let prefix = "[\(nextToken)"
        if ch == "[" {
            rollbackEndToText(trailing: prefix, enterReadEnd: true)
        } else {
            rollbackEndToText(trailing: prefix + String(ch))
        }
    }

    private mutating func handleAfterEndExpectNextSpeakerOpen(_ ch: Character) {
        if ch == "[" {
            nextToken.removeAll(keepingCapacity: true)
            state = .afterEndReadNextSpeaker
            return
        }
        if ch.isWhitespace {
            nextPendingBeforeSpeaker.append(ch)
            return
        }
        let suffix = "[\(nextStartRaw)]\(nextPendingBeforeSpeaker)\(ch)"
        rollbackEndToText(trailing: suffix)
    }

    private mutating func handleAfterEndReadNextSpeaker(_ ch: Character, emit: (MossTranscriptSegment) -> Void) {
        if ch == "]" {
            if let parsedSpeaker = Self.parseSpeaker(nextToken), let confirmedNextStart = nextStartTime {
                emitCurrentSegment(emit: emit)
                startTime = confirmedNextStart
                speaker = parsedSpeaker
                state = .readText
            } else {
                let suffix = "[\(nextStartRaw)]\(nextPendingBeforeSpeaker)[\(nextToken)]"
                rollbackEndToText(trailing: suffix)
            }
            return
        }
        if Self.isSpeakerChar(ch) {
            nextToken.append(ch)
            if nextToken.count <= 16 { return }
        }
        let suffix = "[\(nextStartRaw)]\(nextPendingBeforeSpeaker)[\(nextToken)"
        if ch == "[" {
            rollbackEndToText(trailing: suffix, enterReadEnd: true)
        } else {
            rollbackEndToText(trailing: suffix + String(ch))
        }
    }

    private mutating func rollbackEndToText(trailing: String, enterReadEnd: Bool = false) {
        text.append("[")
        text.append(endToken)
        text.append("]")
        text.append(pendingAfterEnd)
        text.append(trailing)
        pendingAfterEnd.removeAll(keepingCapacity: true)
        endTime = nil
        endToken.removeAll(keepingCapacity: true)
        clearLookahead()
        token.removeAll(keepingCapacity: true)
        state = enterReadEnd ? .readEnd : .readText
    }

    private mutating func emitCurrentSegment(emit: (MossTranscriptSegment) -> Void) {
        guard let start = startTime, let end = endTime, let spk = speaker else {
            reset()
            return
        }
        let body = stripText ? text.trimmingCharacters(in: .whitespacesAndNewlines) : text
        if !body.isEmpty || !skipEmpty {
            emit(MossTranscriptSegment(start: start, end: end, speaker: spk, text: body))
        }
        reset()
    }

    // MARK: - Token Validators

    private static func isTimestampChar(_ ch: Character) -> Bool {
        (ch >= "0" && ch <= "9") || ch == "." || ch == ":" || ch == " "
    }

    private static func isSpeakerChar(_ ch: Character) -> Bool {
        ch == "S" || ch == "s" || (ch >= "0" && ch <= "9") || ch == " "
    }

    public static func parseTimestamp(_ raw: String) -> TimeInterval? {
        let trimmed = raw.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return nil }
        if trimmed.contains(":") {
            let parts = trimmed.split(separator: ":", omittingEmptySubsequences: false)
            guard parts.count == 2 || parts.count == 3 else { return nil }
            let secPart = String(parts[parts.count - 1])
            guard let seconds = parseDecimalSeconds(secPart), seconds < 60.0 else { return nil }
            var total = seconds
            if parts.count == 2 {
                guard let mins = parseStrictInteger(String(parts[0])) else { return nil }
                total += Double(mins) * 60.0
            } else {
                guard let hours = parseStrictInteger(String(parts[0])),
                      let mins = parseStrictInteger(String(parts[1])), mins < 60 else { return nil }
                total += Double(hours) * 3600.0 + Double(mins) * 60.0
            }
            return total.isFinite ? total : nil
        }
        return parseDecimalSeconds(trimmed)
    }

    private static func parseStrictInteger(_ raw: String) -> Int? {
        guard !raw.isEmpty, raw.allSatisfy({ $0 >= "0" && $0 <= "9" }) else { return nil }
        return Int(raw)
    }

    private static func parseDecimalSeconds(_ raw: String) -> TimeInterval? {
        guard !raw.isEmpty else { return nil }
        var dotCount = 0
        var digitCount = 0
        for ch in raw {
            if ch >= "0" && ch <= "9" {
                digitCount += 1
            } else if ch == "." {
                dotCount += 1
                if dotCount > 1 { return nil }
            } else {
                return nil
            }
        }
        guard digitCount > 0, let value = Double(raw), value.isFinite, value >= 0 else { return nil }
        return value
    }

    public static func parseSpeaker(_ raw: String) -> String? {
        let trimmed = raw.trimmingCharacters(in: .whitespaces)
        guard trimmed.count >= 2, let first = trimmed.first, first == "S" || first == "s" else { return nil }
        let digits = trimmed.dropFirst()
        guard digits.allSatisfy({ $0 >= "0" && $0 <= "9" }) else { return nil }
        return "S" + digits
    }
}

/// High-level prompt builder, streaming loop guard, fallback parser, and segment normalizer
/// for MOSS-Transcribe-Diarize output.
public enum MossTranscriptAdapter {
    public static let defaultChinesePrompt =
        "请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。"

    public static let defaultEnglishPrompt =
        "Transcribe the audio. For each segment, start with the timestamp and speaker ID ([S01], [S02], [S03], ...), then the spoken text, and end with the segment timestamp."

    public static let speakerOnlyChinesePrompt =
        "转录为文本，使用 [S01] [S02] [S03]等说话人标签。"

    public static let speakerOnlyEnglishPrompt =
        "Transcribe the audio as text using speaker labels such as [S01], [S02], and [S03]."

    /// Builds the canonical MOSS instruction prompt.
    /// Note: Keep `hotwords` empty for production ANE decoding — MOSS-Transcribe-Diarize was SFT-trained
    /// strictly on the canonical prompt, and appending out-of-distribution hotword lists can cause
    /// hallucinations on low-SNR / noise audio.
    public static func buildPrompt(
        includeTimestamps: Bool = true,
        preferChinese: Bool = true
    ) -> String {
        if includeTimestamps {
            return preferChinese ? defaultChinesePrompt : defaultEnglishPrompt
        }
        return preferChinese ? speakerOnlyChinesePrompt : speakerOnlyEnglishPrompt
    }

    /// Expands `<|audio_pad|>` token slots with periodic numeric time anchors matching
    /// `MossTranscribeDiarizeProcessor._audio_span_ids` (`audio_tokens_per_second = 12.5`,
    /// `time_marker_every_seconds = 5` by default).
    public static func buildAudioSpanTokenIDs(
        audioTokenCount: Int,
        audioPadID: Int32,
        digitTokenIDs: [Character: Int32],
        tokensPerSecond: Double = 12.5,
        markerEverySeconds: Int = 5,
        enableTimeMarker: Bool = true
    ) -> [Int32] {
        guard audioTokenCount > 0 else { return [] }
        let tokensPerMarker = Int(tokensPerSecond * Double(markerEverySeconds))
        guard enableTimeMarker, markerEverySeconds > 0, tokensPerMarker > 0, digitTokenIDs.count == 10 else {
            return Array(repeating: audioPadID, count: audioTokenCount)
        }

        let duration = Double(audioTokenCount) / tokensPerSecond
        let maxSec = Int(duration)
        var out: [Int32] = []
        out.reserveCapacity(audioTokenCount + 32)
        var consumed = 0

        if maxSec >= markerEverySeconds {
            var sec = markerEverySeconds
            while sec <= maxSec {
                let pos = (sec / markerEverySeconds) * tokensPerMarker
                let segLen = pos - consumed
                if segLen > 0 {
                    out.append(contentsOf: repeatElement(audioPadID, count: segLen))
                    consumed += segLen
                }
                for digit in String(sec) {
                    if let id = digitTokenIDs[digit] {
                        out.append(id)
                    }
                }
                sec += markerEverySeconds
            }
        }
        let remainder = audioTokenCount - consumed
        if remainder > 0 {
            out.append(contentsOf: repeatElement(audioPadID, count: remainder))
        }
        return out
    }

    public struct AdaptedResult: Equatable, Sendable {
        public let segments: [MossTranscriptSegment]
        public let plainTranscript: String
        public let usedFallback: Bool

        public init(segments: [MossTranscriptSegment], plainTranscript: String, usedFallback: Bool) {
            self.segments = segments
            self.plainTranscript = plainTranscript
            self.usedFallback = usedFallback
        }
    }

    /// True when the system's primary preferred language is Simplified Chinese (`zh-Hans`).
    public static var prefersSimplifiedChinese: Bool {
        guard let first = Locale.preferredLanguages.first?.lowercased() else { return true }
        if first.hasPrefix("zh-hant") || first.hasPrefix("zh-tw") || first.hasPrefix("zh-hk") || first.hasPrefix("zh-mo") {
            return false
        }
        return first.hasPrefix("zh")
    }

    /// Parses and normalizes raw MOSS decoder text into clamped, sorted, sanitized `[MossTranscriptSegment]`
    /// with speaker-only and untagged plain-text fallbacks.
    public static func adapt(
        rawOutput: String,
        duration: TimeInterval,
        timeOffset: TimeInterval = 0,
        convertTraditionalToSimplified: Bool = false,
        recoverTruncatedTail: Bool = true,
        compactSpeakers: Bool = true,
        maxDistinctSpeakers: Int = 12,
        sanitize: Bool = true
    ) -> AdaptedResult {
        let cleanedRaw = rawOutput
            .replacingOccurrences(of: "<|im_end|>", with: "")
            .replacingOccurrences(of: "<|endoftext|>", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        let safeDuration = duration.isFinite && duration > 0 ? duration : 0
        let parsed = MossTranscriptStreamParser.parse(
            cleanedRaw,
            stripText: true,
            skipEmpty: true,
            fallbackEndTime: (recoverTruncatedTail && safeDuration > 0) ? safeDuration : nil
        )

        if !parsed.isEmpty {
            var normalized: [MossTranscriptSegment] = []
            normalized.reserveCapacity(parsed.count)

            for seg in parsed {
                let text = normalizeText(seg.text, toSimplified: convertTraditionalToSimplified)
                guard !text.isEmpty else { continue }

                let rawStart = max(0, seg.start)
                let rawEnd = max(rawStart, seg.end)
                let clampedStart = safeDuration > 0 ? min(rawStart, safeDuration) : rawStart
                var clampedEnd = safeDuration > 0 ? min(rawEnd, safeDuration) : rawEnd
                if clampedEnd <= clampedStart {
                    clampedEnd = safeDuration > 0 ? min(safeDuration, clampedStart + 0.05) : clampedStart + 0.05
                }

                normalized.append(MossTranscriptSegment(
                    start: timeOffset + clampedStart,
                    end: timeOffset + clampedEnd,
                    speaker: seg.speaker,
                    text: text
                ))
            }

            let sanitized = sanitize ? sanitizeSegments(normalized) : normalized
            let ordered = sanitized.enumerated().sorted { lhs, rhs in
                if lhs.element.start != rhs.element.start {
                    return lhs.element.start < rhs.element.start
                }
                return lhs.offset < rhs.offset
            }.map(\.element)

            let finalSegments = compactSpeakers
                ? compactSpeakerIDs(ordered, maxDistinctSpeakers: maxDistinctSpeakers)
                : ordered

            return AdaptedResult(
                segments: finalSegments,
                plainTranscript: plainTranscript(from: finalSegments),
                usedFallback: false
            )
        }

        // Speaker-only fallback when timestamps drifted away (`[S01]正文[S02]正文`).
        let speakerOnlyPieces = parseSpeakerOnlyFallback(cleanedRaw)
        if !speakerOnlyPieces.isEmpty {
            let cleanedPieces: [(speakerNumber: Int, text: String)] = speakerOnlyPieces.compactMap { piece in
                let text = normalizeText(stripResidualBracketTags(from: piece.text), toSimplified: convertTraditionalToSimplified)
                guard !text.isEmpty else { return nil }
                return (piece.speakerNumber, text)
            }
            if !cleanedPieces.isEmpty {
                let totalChars = max(1, cleanedPieces.reduce(0) { $0 + max(1, $1.text.count) })
                let spanDuration = max(0.1, safeDuration)
                var cursor = 0
                var rawSegments: [MossTranscriptSegment] = []
                rawSegments.reserveCapacity(cleanedPieces.count)
                for piece in cleanedPieces {
                    let startLocal = spanDuration * Double(cursor) / Double(totalChars)
                    cursor += max(1, piece.text.count)
                    let endLocal = max(startLocal + 0.05, spanDuration * Double(cursor) / Double(totalChars))
                    rawSegments.append(MossTranscriptSegment(
                        start: timeOffset + startLocal,
                        end: timeOffset + endLocal,
                        speaker: String(format: "S%02d", piece.speakerNumber),
                        text: piece.text
                    ))
                }
                let sanitized = sanitize ? sanitizeSegments(rawSegments) : rawSegments
                let finalSegments = compactSpeakers
                    ? compactSpeakerIDs(sanitized, maxDistinctSpeakers: maxDistinctSpeakers)
                    : sanitized
                return AdaptedResult(
                    segments: finalSegments,
                    plainTranscript: plainTranscript(from: finalSegments),
                    usedFallback: true
                )
            }
        }

        // Fallback when the model emitted untagged plain text.
        let strippedFallback = normalizeText(
            stripResidualBracketTags(from: cleanedRaw),
            toSimplified: convertTraditionalToSimplified
        )
        let cleanedFallback = sanitize ? MossTextSanitizer.clean(strippedFallback) : strippedFallback
        let substantiveCount = cleanedFallback.unicodeScalars.filter {
            CharacterSet.alphanumerics.contains($0) || ($0.value >= 0x4E00 && $0.value <= 0x9FFF)
        }.count

        guard substantiveCount >= 2,
              !MossTextSanitizer.isLikelyNumericTimeMarkerHallucination(cleanedFallback),
              !MossTextSanitizer.isLikelyAssistantRefusalHallucination(cleanedFallback) else {
            return AdaptedResult(segments: [], plainTranscript: "", usedFallback: true)
        }

        let fallbackSegment = MossTranscriptSegment(
            start: timeOffset,
            end: timeOffset + max(0.1, safeDuration),
            speaker: "",
            text: cleanedFallback
        )
        return AdaptedResult(
            segments: [fallbackSegment],
            plainTranscript: cleanedFallback,
            usedFallback: true
        )
    }

    /// Sanitizes parsed MOSS segments: strips acoustic events, drops punctuation-only turns, embedded
    /// numeric anchor echoes (`"2530"`), and LLM refusal boilerplate, then collapses `>= 3` consecutive
    /// identical hallucinated turns down to 1 occurrence.
    public static func sanitizeSegments(_ segments: [MossTranscriptSegment]) -> [MossTranscriptSegment] {
        var cleaned: [MossTranscriptSegment] = []
        cleaned.reserveCapacity(segments.count)
        for seg in segments {
            let text = MossTextSanitizer.clean(seg.text)
            guard !text.isEmpty, text.contains(where: { $0.isLetter || $0.isNumber }) else { continue }
            if MossTextSanitizer.isLikelyEmbeddedNumericAnchorEcho(text)
                || MossTextSanitizer.isLikelyAssistantRefusalHallucination(text) {
                continue
            }
            var copy = seg
            copy.text = text
            cleaned.append(copy)
        }
        return collapseRepeatedSegments(cleaned)
    }

    /// Collapses runs of `>= 3` consecutive segments with identical normalized text down to 1 occurrence
    /// while preserving natural 2-turn back-to-back confirmations (e.g. two `"对。"` turns).
    public static func collapseRepeatedSegments(_ segments: [MossTranscriptSegment]) -> [MossTranscriptSegment] {
        guard segments.count >= 3 else { return segments }
        func key(for text: String) -> String {
            text.folding(options: [.widthInsensitive], locale: nil)
                .lowercased()
                .filter { $0.isLetter || $0.isNumber }
        }
        var output: [MossTranscriptSegment] = []
        output.reserveCapacity(segments.count)
        var runStart = 0
        while runStart < segments.count {
            let k = key(for: segments[runStart].text)
            var runEnd = runStart + 1
            if !k.isEmpty {
                while runEnd < segments.count && key(for: segments[runEnd].text) == k {
                    runEnd += 1
                }
            }
            let runLen = runEnd - runStart
            if runLen >= 3 {
                output.append(segments[runStart])
            } else {
                output.append(contentsOf: segments[runStart..<runEnd])
            }
            runStart = runEnd
        }
        return output
    }

    /// Re-indexes sparse anonymous speaker labels (e.g. `S03`, `S07`) into dense 1-based labels
    /// (`S01`, `S02`, ...) in order of first appearance, capped at `maxDistinctSpeakers`.
    public static func compactSpeakerIDs(
        _ segments: [MossTranscriptSegment],
        maxDistinctSpeakers: Int = 12
    ) -> [MossTranscriptSegment] {
        guard maxDistinctSpeakers > 0 else { return segments }
        var map: [Int: Int] = [:]
        var nextID = 1
        return segments.map { seg in
            var copy = seg
            guard let rawNum = seg.speakerNumber, rawNum > 0 else { return copy }
            let dense: Int
            if let existing = map[rawNum] {
                dense = existing
            } else {
                dense = min(nextID, maxDistinctSpeakers)
                map[rawNum] = dense
                if nextID < maxDistinctSpeakers { nextID += 1 }
            }
            copy.speaker = String(format: "S%02d", dense)
            return copy
        }
    }

    /// Joins segments into a clean plain-text transcript (inserting spaces between Latin boundaries).
    public static func plainTranscript(from segments: [MossTranscriptSegment]) -> String {
        var out = ""
        for seg in segments {
            let piece = seg.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !piece.isEmpty else { continue }
            if !out.isEmpty,
               let prev = out.last, let next = piece.first,
               prev.isASCII && (prev.isLetter || prev.isNumber),
               next.isASCII && (next.isLetter || next.isNumber) {
                out.append(" ")
            }
            out.append(piece)
        }
        return out
    }

    /// Extracts non-overlapping single-speaker spans per numeric speaker ID (`1`, `2`, ...) for clean
    /// external voiceprint / speaker-embedding extraction across multi-window recordings.
    public static func nonOverlappingSpeakerSpans(
        from segments: [MossTranscriptSegment],
        minDuration: TimeInterval = 0.8
    ) -> [Int: [(start: TimeInterval, end: TimeInterval)]] {
        let valid = segments.filter { $0.speakerNumber != nil && $0.end > $0.start }
        guard !valid.isEmpty else { return [:] }

        var result: [Int: [(start: TimeInterval, end: TimeInterval)]] = [:]
        for (idx, seg) in valid.enumerated() {
            guard let spk = seg.speakerNumber else { continue }
            var pieces: [(TimeInterval, TimeInterval)] = [(seg.start, seg.end)]
            for (otherIdx, other) in valid.enumerated() where otherIdx != idx && other.speakerNumber != spk {
                let oStart = other.start
                let oEnd = other.end
                var nextPieces: [(TimeInterval, TimeInterval)] = []
                for (pStart, pEnd) in pieces {
                    if oEnd <= pStart || oStart >= pEnd {
                        nextPieces.append((pStart, pEnd))
                    } else {
                        if oStart > pStart { nextPieces.append((pStart, oStart)) }
                        if oEnd < pEnd { nextPieces.append((oEnd, pEnd)) }
                    }
                }
                pieces = nextPieces
                if pieces.isEmpty { break }
            }
            for (pStart, pEnd) in pieces where (pEnd - pStart) >= minDuration {
                result[spk, default: []].append((start: pStart, end: pEnd))
            }
        }
        for key in result.keys {
            result[key]?.sort { $0.start < $1.start }
        }
        return result
    }

    /// One-shot check over the currently decoded MOSS prefix used periodically during ANE autoregressive
    /// decoding to stop hallucination loops before burning the full token budget.
    public static func hasHallucinationLoop(in decodedPrefix: String) -> Bool {
        var guardState = StreamingLoopGuard()
        return guardState.feed(decodedPrefix) || guardState.flush()
    }

    /// Streaming decode-time loop detector for MOSS: returns `true` when timestamped segments:
    /// - repeat the exact same normalized utterance `>= 4` consecutive times,
    /// - emit `>= 3` pure numeric anchor echoes,
    /// - emit `>= 4` densely packed empty/punctuation-only timestamp tags (`gap <= 1.0s`, e.g. `[1.23][S01][1.46]...`), or
    /// - emit `>= 8` consecutive empty tags across wider gaps (preventing premature truncation on sparse coughs).
    public struct StreamingLoopGuard: Sendable {
        private var parser = MossTranscriptStreamParser(stripText: true, skipEmpty: false)
        private var lastNormalizedKey = ""
        private var consecutiveRepeatCount = 0
        private var consecutiveNumericCount = 0
        private var consecutiveEmptyCount = 0
        private var denseEmptyRunCount = 0
        private var lastEmptyEnd: TimeInterval?
        public private(set) var completedSegmentCount = 0

        public init() {}

        public mutating func feed(_ delta: String) -> Bool {
            var tripped = false
            for seg in parser.feed(delta) {
                if record(seg) { tripped = true }
            }
            return tripped
        }

        public mutating func flush() -> Bool {
            var tripped = false
            for seg in parser.finish() {
                if record(seg) { tripped = true }
            }
            return tripped
        }

        private mutating func record(_ seg: MossTranscriptSegment) -> Bool {
            completedSegmentCount += 1
            let cleaned = MossTextSanitizer.clean(seg.text)
            if MossTextSanitizer.isLikelyNumericTimeMarkerHallucination(cleaned) {
                consecutiveNumericCount += 1
                consecutiveEmptyCount = 0
                denseEmptyRunCount = 0
                lastEmptyEnd = nil
                return consecutiveNumericCount >= 3
            }
            consecutiveNumericCount = 0
            let norm = cleaned
                .folding(options: [.widthInsensitive], locale: nil)
                .lowercased()
                .filter { $0.isLetter || $0.isNumber }
            if norm.isEmpty {
                consecutiveEmptyCount += 1
                if let prevEnd = lastEmptyEnd, (seg.start - prevEnd) <= 1.0 {
                    denseEmptyRunCount += 1
                } else {
                    denseEmptyRunCount = 1
                }
                lastEmptyEnd = seg.end
                return denseEmptyRunCount >= 4 || consecutiveEmptyCount >= 8
            }
            consecutiveEmptyCount = 0
            denseEmptyRunCount = 0
            lastEmptyEnd = nil
            if norm == lastNormalizedKey {
                consecutiveRepeatCount += 1
                return consecutiveRepeatCount >= 4
            } else {
                lastNormalizedKey = norm
                consecutiveRepeatCount = 1
                return false
            }
        }
    }

    // MARK: - Helpers

    private static func normalizeText(_ raw: String, toSimplified: Bool) -> String {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return "" }
        if toSimplified {
            let mutable = NSMutableString(string: text)
            if CFStringTransform(mutable, nil, "Traditional-Simplified" as CFString, false) {
                text = mutable as String
            }
        }
        return text
    }

    private static func parseSpeakerOnlyFallback(_ raw: String) -> [(speakerNumber: Int, text: String)] {
        guard raw.contains("[") else { return [] }
        var pieces: [(speakerNumber: Int, text: String)] = []
        var currentSpeaker: Int?
        var currentText = ""
        var i = raw.startIndex
        while i < raw.endIndex {
            if raw[i] == "[",
               let close = raw[raw.index(after: i)...].firstIndex(of: "]") {
                let inner = String(raw[raw.index(after: i)..<close])
                if let parsed = MossTranscriptStreamParser.parseSpeaker(inner),
                   let num = Int(parsed.dropFirst()), num > 0 {
                    if let spk = currentSpeaker {
                        let trimmed = currentText.trimmingCharacters(in: .whitespacesAndNewlines)
                        if !trimmed.isEmpty {
                            pieces.append((spk, trimmed))
                        }
                    }
                    currentSpeaker = num
                    currentText.removeAll(keepingCapacity: true)
                    i = raw.index(after: close)
                    continue
                }
            }
            if currentSpeaker != nil {
                currentText.append(raw[i])
            }
            i = raw.index(after: i)
        }
        if let spk = currentSpeaker {
            let trimmed = currentText.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                pieces.append((spk, trimmed))
            }
        }
        return pieces
    }

    private static func stripResidualBracketTags(from raw: String) -> String {
        guard raw.contains("[") else { return raw }
        var out = ""
        out.reserveCapacity(raw.count)
        var i = raw.startIndex
        while i < raw.endIndex {
            if raw[i] == "[",
               let close = raw[raw.index(after: i)...].firstIndex(of: "]") {
                let inner = String(raw[raw.index(after: i)..<close])
                let isTimeOrSpeaker = MossTranscriptStreamParser.parseTimestamp(inner) != nil
                    || MossTranscriptStreamParser.parseSpeaker(inner) != nil
                if isTimeOrSpeaker {
                    i = raw.index(after: close)
                    continue
                }
            }
            out.append(raw[i])
            i = raw.index(after: i)
        }
        return out
    }
}

/// Clean single-speaker PCM snippet (16 kHz mono Float32) from an earlier chunk of the same conversation,
/// appended as a trailing suffix anchor so MOSS-Transcribe-Diarize links cross-chunk speaker IDs natively.
public struct MossSpeakerAnchor: Sendable, Equatable {
    public let canonicalSpeakerID: Int
    public let pcm16k: [Float]

    public init(canonicalSpeakerID: Int, pcm16k: [Float]) {
        self.canonicalSpeakerID = canonicalSpeakerID
        self.pcm16k = pcm16k
    }
}

/// Pure, deterministic helper for MOSS-Transcribe-Diarize Suffix Audio Anchor Bridging:
/// appends `[1.8s silence] + [Anchor 1 (<=2.5s)] + [1.0s silence] + [Anchor 2 (<=2.5s)] ...`
/// after new audio inside MOSS's single 2048-token window so content timestamps stay unshifted,
/// resolves a 1-to-1 `localSpeaker -> canonicalSpeaker` mapping via exact max-overlap bipartite matching,
/// strips all anchor segments, and flags straddling/collapsed edge cases cleanly.
public enum MossSuffixAnchorBridge {
    public static let sampleRate = 16_000
    public static let leadSilenceSeconds: Double = 1.80
    public static let interAnchorSilenceSeconds: Double = 1.00
    public static let maxCombinedSeconds: Double = 58.0
    public static let maxAnchors: Int = 3
    public static let minAnchorSeconds: Double = 1.20
    public static let idealAnchorSeconds: Double = 2.50
    public static let compactAnchorSeconds: Double = 2.20
    public static let minOverlapSeconds: Double = 0.35
    public static let minAnchorDominanceRatio: Double = 0.55

    public struct PlacedAnchor: Sendable, Equatable {
        public let canonicalSpeakerID: Int
        public let startSeconds: Double
        public let endSeconds: Double

        public var duration: Double { max(0, endSeconds - startSeconds) }

        public init(canonicalSpeakerID: Int, startSeconds: Double, endSeconds: Double) {
            self.canonicalSpeakerID = canonicalSpeakerID
            self.startSeconds = startSeconds
            self.endSeconds = endSeconds
        }
    }

    public struct PreparedBridge: Sendable {
        public let combinedPCM: [Float]
        public let contentDuration: Double
        public let anchors: [PlacedAnchor]
    }

    public struct Resolution: Sendable, Equatable {
        public let contentSegments: [MossTranscriptSegment]
        /// Canonical speaker IDs that appeared in `contentSegments` AND matched a suffix anchor.
        public let anchorMappedSpeakerIDs: Set<Int>
        /// True when at least one suffix anchor matched cleanly so speaker IDs are already in canonical space.
        public let didApplyBridge: Bool
        /// True when a segment crossed from `new_audio` deep into the suffix anchor region (caller should retry unanchored).
        public let straddledAnchorBoundary: Bool
    }

    /// Assembles `[new_audio] + [1.8s silence] + [Anchor 1] + [1.0s silence] + ...` when total duration stays <= 58.0s.
    /// Returns `nil` if `anchors` is empty or `new_audio` leaves insufficient headroom inside MOSS's single window.
    public static func prepare(
        newAudioPCM: [Float],
        anchors: [MossSpeakerAnchor],
        maxCombinedSeconds: Double = maxCombinedSeconds
    ) -> PreparedBridge? {
        guard !newAudioPCM.isEmpty, !anchors.isEmpty else { return nil }
        let sr = Double(sampleRate)
        let contentDuration = Double(newAudioPCM.count) / sr
        let remainingBudget = maxCombinedSeconds - contentDuration - leadSilenceSeconds
        guard remainingBudget >= minAnchorSeconds else { return nil }

        let minSamples = Int((minAnchorSeconds * sr).rounded())
        var uniqueAnchors: [MossSpeakerAnchor] = []
        var seenIDs = Set<Int>()
        for anchor in anchors {
            guard anchor.canonicalSpeakerID > 0,
                  anchor.pcm16k.count >= minSamples,
                  seenIDs.insert(anchor.canonicalSpeakerID).inserted else { continue }
            uniqueAnchors.append(anchor)
            if uniqueAnchors.count >= maxAnchors { break }
        }
        guard !uniqueAnchors.isEmpty else { return nil }

        var chosen: [(id: Int, pcm: [Float])] = []
        let targetRMS = activeSpeechRMS(of: newAudioPCM)
        var usedSuffix = 0.0
        for anchor in uniqueAnchors {
            let gap = chosen.isEmpty ? 0.0 : interAnchorSilenceSeconds
            let availableForThis = remainingBudget - usedSuffix - gap
            guard availableForThis >= minAnchorSeconds else { break }
            let preferredMax = remainingBudget >= 9.5 ? idealAnchorSeconds : compactAnchorSeconds
            let clipSec = min(preferredMax, availableForThis, Double(anchor.pcm16k.count) / sr)
            let clipSamples = Int((clipSec * sr).rounded())
            guard clipSamples >= minSamples else { break }
            let normalized = matchLevelAndFade(Array(anchor.pcm16k.prefix(clipSamples)), targetRMS: targetRMS)
            chosen.append((anchor.canonicalSpeakerID, normalized))
            usedSuffix += gap + Double(normalized.count) / sr
        }
        guard !chosen.isEmpty else { return nil }

        let leadSilenceCount = Int((leadSilenceSeconds * sr).rounded())
        let interSilenceCount = Int((interAnchorSilenceSeconds * sr).rounded())
        let totalSamples = newAudioPCM.count
            + leadSilenceCount
            + chosen.reduce(0) { $0 + $1.pcm.count }
            + max(0, chosen.count - 1) * interSilenceCount

        var combined = [Float]()
        combined.reserveCapacity(totalSamples)
        combined.append(contentsOf: newAudioPCM)
        combined.append(contentsOf: repeatElement(Float(0), count: leadSilenceCount))

        var placed: [PlacedAnchor] = []
        for (idx, item) in chosen.enumerated() {
            if idx > 0 {
                combined.append(contentsOf: repeatElement(Float(0), count: interSilenceCount))
            }
            let startSec = Double(combined.count) / sr
            combined.append(contentsOf: item.pcm)
            let endSec = Double(combined.count) / sr
            placed.append(PlacedAnchor(canonicalSpeakerID: item.id, startSeconds: startSec, endSeconds: endSec))
        }

        return PreparedBridge(combinedPCM: combined, contentDuration: contentDuration, anchors: placed)
    }

    /// Resolves local MOSS speaker labels against placed suffix anchors via exact 1-to-1 maximum-overlap
    /// bipartite assignment, strips all suffix anchor segments, and remaps content segments into canonical space.
    public static func resolve(
        segments: [MossTranscriptSegment],
        bridge: PreparedBridge,
        reservedSpeakerIDs: Set<Int> = []
    ) -> Resolution {
        let contentDuration = bridge.contentDuration
        let contentCutoffStart = contentDuration + 0.35
        let contentCutoffMid = contentDuration + 0.15
        let straddleThreshold = contentDuration + 1.30

        var rawContent: [MossTranscriptSegment] = []
        var anchorSegs: [MossTranscriptSegment] = []
        var straddled = false

        for seg in segments {
            let s = max(0, seg.start)
            let e = max(s, seg.end)
            let mid = (s + e) * 0.5
            if s < contentDuration - 0.15 && e > straddleThreshold {
                straddled = true
            }
            if s < contentCutoffStart && mid <= contentCutoffMid {
                var clamped = seg
                clamped.start = min(s, contentDuration)
                clamped.end = max(clamped.start, min(e, contentDuration))
                rawContent.append(clamped)
            } else {
                anchorSegs.append(seg)
            }
        }

        if straddled {
            return Resolution(
                contentSegments: rawContent,
                anchorMappedSpeakerIDs: [],
                didApplyBridge: false,
                straddledAnchorBoundary: true
            )
        }

        var overlapByLocal: [Int: [Int: Double]] = [:]
        var totalOverlapByAnchor: [Int: Double] = [:]
        for seg in anchorSegs {
            guard let localNum = seg.speakerNumber, localNum > 0 else { continue }
            let s = seg.start
            let e = max(s, seg.end)
            for anchor in bridge.anchors {
                let winStart = max(contentDuration + 0.35, anchor.startSeconds - 0.35)
                let winEnd = anchor.endSeconds + 0.45
                let ov = max(0.0, min(e, winEnd) - max(s, winStart))
                if ov > 0 {
                    overlapByLocal[localNum, default: [:]][anchor.canonicalSpeakerID, default: 0] += ov
                    totalOverlapByAnchor[anchor.canonicalSpeakerID, default: 0] += ov
                }
            }
        }

        var collapsedLocals = Set<Int>()
        for (localNum, perAnchor) in overlapByLocal {
            var strongHits = 0
            for anchor in bridge.anchors {
                let ov = perAnchor[anchor.canonicalSpeakerID] ?? 0
                if ov >= max(0.60, anchor.duration * 0.40) {
                    strongHits += 1
                }
            }
            if strongHits >= 2 {
                collapsedLocals.insert(localNum)
            }
        }

        let candidateLocals = overlapByLocal.keys.filter { !collapsedLocals.contains($0) }.sorted()
        let anchorList = bridge.anchors
        var weights = Array(repeating: Array(repeating: -1.0, count: anchorList.count), count: candidateLocals.count)
        for (li, localNum) in candidateLocals.enumerated() {
            let perAnchor = overlapByLocal[localNum] ?? [:]
            for (ai, anchor) in anchorList.enumerated() {
                let ov = perAnchor[anchor.canonicalSpeakerID] ?? 0
                let minReq = min(minOverlapSeconds, anchor.duration * 0.25)
                let anchorTotal = totalOverlapByAnchor[anchor.canonicalSpeakerID] ?? 0
                guard ov >= minReq, anchorTotal > 0, (ov / anchorTotal) >= minAnchorDominanceRatio else { continue }
                weights[li][ai] = ov
            }
        }

        var bestSum = 0.0
        var bestAssign: [Int: Int] = [:]
        var curAssign: [Int: Int] = [:]
        var usedAnchors = [Bool](repeating: false, count: anchorList.count)

        func dfs(_ idx: Int, _ sum: Double) {
            if idx == candidateLocals.count {
                if sum > bestSum {
                    bestSum = sum
                    bestAssign = curAssign
                }
                return
            }
            dfs(idx + 1, sum)
            for ai in 0..<anchorList.count where !usedAnchors[ai] && weights[idx][ai] > 0 {
                usedAnchors[ai] = true
                curAssign[candidateLocals[idx]] = anchorList[ai].canonicalSpeakerID
                dfs(idx + 1, sum + weights[idx][ai])
                curAssign.removeValue(forKey: candidateLocals[idx])
                usedAnchors[ai] = false
            }
        }
        dfs(0, 0.0)

        guard !bestAssign.isEmpty else {
            return Resolution(
                contentSegments: rawContent,
                anchorMappedSpeakerIDs: [],
                didApplyBridge: false,
                straddledAnchorBoundary: false
            )
        }

        var nextFresh = max(
            reservedSpeakerIDs.max() ?? 0,
            anchorList.map(\.canonicalSpeakerID).max() ?? 0
        ) + 1
        var unmatchedRemap: [Int: Int] = [:]
        var contentMappedCanonicals = Set<Int>()
        var remappedContent: [MossTranscriptSegment] = []
        remappedContent.reserveCapacity(rawContent.count)

        for seg in rawContent {
            var copy = seg
            if let localNum = seg.speakerNumber, localNum > 0 {
                if let canonical = bestAssign[localNum] {
                    copy.speaker = String(format: "S%02d", canonical)
                    contentMappedCanonicals.insert(canonical)
                } else {
                    let fresh: Int
                    if let existing = unmatchedRemap[localNum] {
                        fresh = existing
                    } else {
                        fresh = nextFresh
                        unmatchedRemap[localNum] = fresh
                        nextFresh += 1
                    }
                    copy.speaker = String(format: "S%02d", fresh)
                }
            }
            remappedContent.append(copy)
        }

        return Resolution(
            contentSegments: remappedContent,
            anchorMappedSpeakerIDs: contentMappedCanonicals,
            didApplyBridge: true,
            straddledAnchorBoundary: false
        )
    }

    private static func activeSpeechRMS(of pcm: [Float]) -> Float {
        let frameLen = 320 // 20 ms @ 16 kHz
        guard pcm.count >= frameLen else { return 0.07 }
        var frameRMS: [Float] = []
        frameRMS.reserveCapacity(pcm.count / frameLen)
        var pos = 0
        while pos + frameLen <= pcm.count {
            var sumSq: Float = 0
            for i in pos..<(pos + frameLen) {
                let s = pcm[i]
                sumSq += s * s
            }
            frameRMS.append(sqrt(sumSq / Float(frameLen)))
            pos += frameLen
        }
        guard !frameRMS.isEmpty else { return 0.07 }
        let sorted = frameRMS.sorted()
        let p90 = sorted[min(sorted.count - 1, Int(Double(sorted.count) * 0.90))]
        return max(0.04, min(0.12, p90 > 0.005 ? p90 : 0.07))
    }

    private static func matchLevelAndFade(_ pcm: [Float], targetRMS: Float) -> [Float] {
        guard !pcm.isEmpty else { return pcm }
        let anchorRMS = activeSpeechRMS(of: pcm)
        let rawGain = anchorRMS > 0.002 ? (targetRMS / anchorRMS) : 1.0
        let gain = max(0.35, min(6.0, rawGain))

        var out = [Float](repeating: 0, count: pcm.count)
        var peak: Float = 0
        for i in 0..<pcm.count {
            let v = pcm[i] * gain
            let a = abs(v)
            if a > peak { peak = a }
            out[i] = v
        }
        if peak > 0.85 {
            let scale = 0.85 / peak
            for i in 0..<out.count { out[i] *= scale }
        }

        let fadeSamples = min(160, out.count / 4)
        if fadeSamples > 1 {
            for i in 0..<fadeSamples {
                let w = 0.5 * (1.0 - cos(Float.pi * Float(i) / Float(fadeSamples)))
                out[i] *= w
                out[out.count - 1 - i] *= w
            }
        }
        return out
    }
}
