import Foundation

/// Decode-time and post-processing hygiene utilities for on-device MOSS-Transcribe-Diarize output:
/// strips acoustic event tags, trims degenerate token repetition cycles, filters numeric time-anchor
/// echoes and standalone LLM safety-refusal boilerplate, and collapses repeated sentences.
public enum MossTextSanitizer {
    /// Returns the prefix length (including the first complete cycle) if `tokens` ends in a degenerate
    /// repeating cycle of period `1...24`. Designed to be called once per decoded token.
    public static func degenerateCycleTrimCount(_ tokens: [Int32]) -> Int? {
        let n = tokens.count
        guard n >= 8 else { return nil }
        for period in 1...24 {
            let repeats = period == 1 ? 8 : (period <= 4 ? 5 : 3)
            guard n >= period * repeats, tokens[n - 1] == tokens[n - 1 - period] else { continue }
            var start = n - period
            let last = tokens[start..<n]
            while start >= period && tokens[(start - period)..<start].elementsEqual(last) {
                start -= period
            }
            if n - start >= period * repeats { return start + period }
        }
        return nil
    }

    /// Rejects pure ASCII digit/punctuation strings (e.g. `"232"`, `"123456789312"`) emitted when
    /// MOSS echoes its numeric `<|audio_pad|>` time anchors on silence or noise.
    public static func isLikelyNumericTimeMarkerHallucination(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        var digitCount = 0
        for scalar in trimmed.unicodeScalars {
            if CharacterSet.whitespacesAndNewlines.contains(scalar)
                || CharacterSet.punctuationCharacters.contains(scalar)
                || CharacterSet.symbols.contains(scalar) {
                continue
            }
            if scalar.value >= 0x30 && scalar.value <= 0x39 {
                digitCount += 1
            } else {
                return false
            }
        }
        return digitCount > 0
    }

    /// Detects concatenated 5-second MOSS time-anchor sequences (e.g. `"510"`, `"1520"`, `"2530"`,
    /// `"5101520"`) or long pure-digit noise bursts inside an otherwise real multi-segment transcript.
    public static func isLikelyEmbeddedNumericAnchorEcho(_ text: String) -> Bool {
        guard isLikelyNumericTimeMarkerHallucination(text) else { return false }
        let digits = text.filter { $0 >= "0" && $0 <= "9" }
        if digits.count >= 5 { return true }
        if digits.count >= 3 {
            var anchor = 5
            while anchor <= 60 {
                var seq = String(anchor)
                var next = anchor + 5
                while next <= 65 && seq.count < digits.count {
                    seq += String(next)
                    if seq == digits { return true }
                    next += 5
                }
                anchor += 5
            }
        }
        return false
    }

    /// Rejects standalone LLM safety-refusal boilerplate (e.g. `"I'm sorry, I can't assist with that request."`)
    /// occasionally emitted on trailing silence/noise by Qwen-based ASR decoders.
    public static func isLikelyAssistantRefusalHallucination(_ text: String) -> Bool {
        let lower = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !lower.isEmpty, lower.count <= 96 else { return false }
        let normalized = lower
            .replacingOccurrences(of: "’", with: "'")
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
        let prefixes = [
            "i'm sorry, i can't assist",
            "i'm sorry, i cannot assist",
            "i'm sorry, i can't help",
            "i'm sorry, i cannot help",
            "sorry, i can't assist",
            "sorry, i cannot assist",
            "i cannot assist with that",
            "i can't assist with that",
            "as an ai language model",
            "as an ai assistant",
        ]
        return prefixes.contains { normalized.hasPrefix($0) }
    }

    /// Strips Chinese and English non-speech acoustic event annotations such as `[笑声]`, `(cough)`,
    /// `[coughs]`, `[clear throat]`, `[Laughter]`, and `<|music|>`.
    public static func strippingAcousticEvents(_ text: String) -> String {
        let zhStripped = text.replacingOccurrences(
            of: #"[【\[](?:(?:婴儿哭声|哭声|笑声|掌声|音乐|歌声|咳嗽|叹气|打喷嚏|噪声|噪音|静音|背景音|欢呼|尖叫|拍手|狗叫|猫叫|汽车鸣笛|警报声)[^\]】\n]*|[^\]】\n]{1,8}声)[\]】]"#,
            with: "",
            options: .regularExpression
        )
        return zhStripped.replacingOccurrences(
            of: #"(?i)(?:[\[\(]\s*(?:laughter|laughing|laughs|chuckle|music|singing|applause|clapping|cough|coughs|coughing|clear throat|clears throat|clearing throat|throat clearing|sigh|sighs|sneeze|sneezes|snore|snoring|yawn|yawning|sniff|sniffs|sniffing|sniffling|gasp|gasps|breathing|footsteps|noise|background noise|inaudible|unintelligible|silence|crosstalk|cheering|screaming|crying|barking)\s*[\]\)]|<\|(?:laughter|music|applause|cough|sigh|noise|silence)\|>)"#,
            with: "",
            options: .regularExpression
        )
    }

    /// Cleans a decoded segment: strips acoustic event markers and U+FFFD, then collapses `>= 3`
    /// consecutive identical sentences down to 1 occurrence.
    public static func clean(_ text: String) -> String {
        let stripped = strippingAcousticEvents(text).replacingOccurrences(of: "\u{FFFD}", with: "")
        return collapseRepeatedSentences(stripped)
    }

    /// Collapses runs of `>= 3` consecutive identical sentences while keeping natural 2x confirmations.
    public static func collapseRepeatedSentences(_ text: String) -> String {
        let delimiters = Set("。！？!?\n")
        var output = ""
        var key = ""
        var first = ""
        var second = ""
        var count = 0

        func normalizedKey(_ value: String) -> String {
            value.folding(options: [.widthInsensitive], locale: nil)
                .lowercased()
                .filter { $0.isLetter || $0.isNumber }
        }

        func flush() {
            output += first
            if count == 2 { output += second }
        }

        func add(_ sentence: Substring) {
            let current = normalizedKey(String(sentence))
            if !current.isEmpty && current == key {
                count += 1
                if count == 2 { second = String(sentence) }
            } else {
                flush()
                key = current
                first = String(sentence)
                count = 1
            }
        }

        var start = text.startIndex
        while let end = text[start...].firstIndex(where: { delimiters.contains($0) }) {
            var next = text.index(after: end)
            while next < text.endIndex && delimiters.contains(text[next]) { next = text.index(after: next) }
            add(text[start..<next])
            start = next
        }
        if start < text.endIndex { add(text[start...]) }
        flush()
        return output.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
