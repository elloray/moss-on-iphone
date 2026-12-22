import Foundation
import MossCoreAI

@main
struct MossCLI {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        var modelPath: String?
        var audioPaths = [String]()
        var englishPrompt = false
        var rawOutput = false
        var staggered = false
        var showTopK = false

        var i = 0
        while i < args.count {
            switch args[i] {
            case "--model", "-m":
                i += 1
                if i < args.count { modelPath = args[i] }
            case "--en":
                englishPrompt = true
            case "--raw":
                rawOutput = true
            case "--staggered":
                staggered = true
            case "--topk":
                showTopK = true
            case "--help", "-h":
                printUsage()
                return
            default:
                audioPaths.append(args[i])
            }
            i += 1
        }

        guard let modelPath, !audioPaths.isEmpty else {
            printUsage()
            exit(2)
        }

        #if canImport(CoreAI)
        guard #available(macOS 27.0, iOS 27.0, *) else {
            fputs("Error: Apple Core AI requires macOS 27+ or iOS 27+.\n", stderr)
            exit(1)
        }
        do {
            let modelURL = URL(fileURLWithPath: modelPath, isDirectory: true)
            let loadT0 = ContinuousClock.now
            let loadOptions = MossLoadOptions(staggeredComponents: staggered)
            let engine = try await MossCoreAIEngine.load(from: modelURL, options: loadOptions) { stage in
                fputs("[load] \(stage)\n", stderr)
            }
            let loadDur = loadT0.duration(to: .now)
            let loadMs = Int(loadDur.components.seconds * 1000) + Int(loadDur.components.attoseconds / 1_000_000_000_000_000)
            fputs("[ready] cacheHit=\(engine.cacheHit) fused=\(engine.isFusedDecode) splitPrefill=\(engine.isSplitPrefill) topK=\(engine.exportsTopK) staggered=\(engine.isStaggeredComponents) loadMs=\(loadMs) ctx=\(engine.contextLength)\n", stderr)

            let options = MossTranscribeOptions(preferChinesePrompt: !englishPrompt)
            for path in audioPaths {
                let url = URL(fileURLWithPath: path)
                let result = try await engine.transcribe(audioFileURL: url, options: options)
                fputs(
                    String(
                        format: "[done] %@ dur=%.1fs ms=%d rtf=%.3f toks=%d segments=%d\n",
                        url.lastPathComponent, result.audioSeconds, result.latencyMs, result.rtf,
                        result.tokenCount, result.segments.count
                    ),
                    stderr
                )
                if rawOutput {
                    print(result.rawOutput)
                } else {
                    for seg in result.segments {
                        let spk = seg.speaker.isEmpty ? "S00" : seg.speaker
                        print(String(format: "[%06.2f-%06.2f][%@] %@", seg.start, seg.end, spk, seg.text))
                    }
                }
                if showTopK && !result.lowConfidenceHints.isEmpty {
                    fputs("[topk] \(result.lowConfidenceHints.count) low-confidence acoustic candidates:\n", stderr)
                    for hint in result.lowConfidenceHints {
                        let alts = hint.alternatives
                            .map { String(format: "%@(%.2f)", $0.text, $0.probability) }
                            .joined(separator: ", ")
                        let ctx = hint.contextSnippet.map { " | context=\"\($0)\"" } ?? ""
                        fputs(String(format: "  - \"%@\" (p=%.2f) -> %@%@\n", hint.tokenText, hint.probability, alts, ctx), stderr)
                    }
                }
            }
        } catch {
            fputs("Error: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
        #else
        fputs("Error: CoreAI framework is unavailable on this SDK/platform.\n", stderr)
        exit(1)
        #endif
    }

    private static func printUsage() {
        fputs(
            """
            Usage: moss-cli --model <moss-bundle-dir> [--en] [--raw] [--staggered] [--topk] <audio1.wav|m4a|caf> [...]

            Options:
              -m, --model <dir>   Path to exported/downloaded MOSS-Transcribe-Diarize Core AI bundle
              --en                Use canonical English instruction prompt (default: Chinese)
              --raw               Print raw [start][Sxx]text[end] decoder output
              --staggered         Load encoder & decoder one at a time (~350-450 MiB lower peak RAM)
              --topk              Print low-confidence ANE Top-K acoustic alternatives (v2 bundles)
              -h, --help          Show this help

            """,
            stderr
        )
    }
}
