import Foundation

/// Errors thrown by the MOSS-Transcribe-Diarize Core AI runtime, tokenizer, and audio frontend.
public enum MossASRError: Error, LocalizedError, Sendable {
    case invalidBundleMetadata(String)
    case invalidTokenizer(String)
    case invalidEmbeddings(String)
    case missingEntrypoint(String)
    case modelLoadFailed(component: String, underlying: String)
    case compilationRequired(component: String)
    case contextLengthExceeded(promptTokens: Int, contextLength: Int)
    case inferenceFailed(String)
    case audioLoadFailed(String)
    case coreAIUnavailable

    public var errorDescription: String? {
        switch self {
        case .invalidBundleMetadata(let detail):
            return "Invalid MOSS bundle metadata: \(detail)"
        case .invalidTokenizer(let detail):
            return "Invalid MOSS tokenizer: \(detail)"
        case .invalidEmbeddings(let detail):
            return "Invalid MOSS int8 embedding table: \(detail)"
        case .missingEntrypoint(let detail):
            return "Missing Core AI entrypoint or tensor descriptor: \(detail)"
        case .modelLoadFailed(let component, let underlying):
            return "Failed to load MOSS \(component): \(underlying)"
        case .compilationRequired(let component):
            return "ANE specialization required for MOSS \(component), but allowCompile is false."
        case .contextLengthExceeded(let promptTokens, let contextLength):
            return "Audio prompt (\(promptTokens) tokens) exceeds model context length (\(contextLength))."
        case .inferenceFailed(let detail):
            return "MOSS inference failed: \(detail)"
        case .audioLoadFailed(let detail):
            return "Failed to load/resample audio: \(detail)"
        case .coreAIUnavailable:
            return "Apple Core AI is unavailable in this environment (requires iOS 27+ device or macOS 27+ Apple Silicon)."
        }
    }
}
