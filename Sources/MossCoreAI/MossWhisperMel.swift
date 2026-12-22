import Accelerate
import Foundation

/// Exact HuggingFace `WhisperFeatureExtractor` 80-bin log-mel frontend for MOSS-Transcribe-Diarize 0.9B
/// (`16 kHz`, `n_fft = 400`, `hop_length = 160`, periodic Hann window, reflect padding, Slaney mel scale)
/// with 30-second chunk packing (`[1, 80, 1, 3000]` Float16, `375` tokens/chunk at `12.5 tok/s`).
public enum MossWhisperMel {
    public static let sampleRate: Int = 16_000
    public static let nFFT: Int = 400
    public static let hopLength: Int = 160
    public static let nMels: Int = 80
    public static let nFreqs: Int = nFFT / 2 + 1 // 201

    /// MOSS-Transcribe-Diarize 30-second chunk constants (`12.5 tok/s` -> `375` tokens per 30s chunk).
    public static let chunkSamples: Int = 480_000
    public static let chunkFrames: Int = 3_000
    public static let chunkTokens: Int = 375
    public static let audioMergeSize: Int = 4
    public static let tokenStrideSamples: Int = hopLength * 2 * audioMergeSize // 1280

    /// Cached read-only DFT + Slaney 80-mel bases initialized once per process (~260 KB).
    private struct Basis: Sendable {
        let window: [Float]       // [400] periodic Hann window
        let cosT: [Float]         // [400, 201] row-major
        let sinT: [Float]         // [400, 201] row-major
        let filterbank80: [Float] // [80, 201] row-major Slaney mel filterbank

        static let shared = Basis()

        private static func makeSlaneyFilterbank(nMels nm: Int, nFreqs nf: Int, sampleRate: Int) -> [Float] {
            let fMin = 0.0
            let fMax = Double(sampleRate) / 2.0 // 8000.0
            let fSp = 200.0 / 3.0
            let minLogHz = 1000.0
            let minLogMel = minLogHz / fSp // 15.0
            let logStep = log(6.4) / 27.0

            func hzToMel(_ hz: Double) -> Double {
                hz < minLogHz ? (hz / fSp) : (minLogMel + log(hz / minLogHz) / logStep)
            }
            func melToHz(_ mel: Double) -> Double {
                mel < minLogMel ? (mel * fSp) : (minLogHz * exp((mel - minLogMel) * logStep))
            }

            let melMin = hzToMel(fMin)
            let melMax = hzToMel(fMax)
            var melFreqs = [Double](repeating: 0, count: nm + 2)
            for i in 0..<(nm + 2) {
                let m = melMin + (melMax - melMin) * Double(i) / Double(nm + 1)
                melFreqs[i] = melToHz(m)
            }

            var fftFreqs = [Double](repeating: 0, count: nf)
            for k in 0..<nf {
                fftFreqs[k] = fMax * Double(k) / Double(nf - 1)
            }

            var fb = [Float](repeating: 0, count: nm * nf)
            for m in 0..<nm {
                let fLeft = melFreqs[m]
                let fCenter = melFreqs[m + 1]
                let fRight = melFreqs[m + 2]
                let lowerDenom = max(1e-12, fCenter - fLeft)
                let upperDenom = max(1e-12, fRight - fCenter)
                let enorm = 2.0 / max(1e-12, fRight - fLeft)
                let rowBase = m * nf
                for k in 0..<nf {
                    let f = fftFreqs[k]
                    let lower = (f - fLeft) / lowerDenom
                    let upper = (fRight - f) / upperDenom
                    let w = max(0.0, min(lower, upper)) * enorm
                    fb[rowBase + k] = Float(w)
                }
            }
            return fb
        }

        private init() {
            let n = MossWhisperMel.nFFT
            let nf = MossWhisperMel.nFreqs

            // Periodic Hann window matching torch.hann_window(400)
            var win = [Float](repeating: 0, count: n)
            let twoPiOverN = 2.0 * Double.pi / Double(n)
            for i in 0..<n {
                win[i] = Float(0.5 * (1.0 - cos(twoPiOverN * Double(i))))
            }
            self.window = win

            // Exact 400-point real DFT basis matrices (400 x 201, row-major)
            var cT = [Float](repeating: 0, count: n * nf)
            var sT = [Float](repeating: 0, count: n * nf)
            for j in 0..<n {
                let rowBase = j * nf
                for k in 0..<nf {
                    let angle = twoPiOverN * Double(j * k)
                    cT[rowBase + k] = Float(cos(angle))
                    sT[rowBase + k] = Float(-sin(angle))
                }
            }
            self.cosT = cT
            self.sinT = sT
            self.filterbank80 = Self.makeSlaneyFilterbank(
                nMels: MossWhisperMel.nMels,
                nFreqs: nf,
                sampleRate: MossWhisperMel.sampleRate
            )
        }
    }

    /// Exact integer output token count emitted by MOSS-Transcribe-Diarize for a single <= 30s audio chunk.
    /// Mirrors `processing_moss_transcribe_diarize._compute_audio_token_length`.
    public static func outputTokenCount(forSamples numSamples: Int) -> Int {
        guard numSamples > 0 else { return 0 }
        return min(chunkTokens, (numSamples - 1) / tokenStrideSamples + 1)
    }

    /// Computes `[80, frameCount]` row-major Whisper log-mel spectrogram matching HF `WhisperFeatureExtractor`.
    public static func computeLogMel(pcm16k: [Float]) -> (mel: [Float], frameCount: Int) {
        let n = pcm16k.count
        let frameCount = n / hopLength // Matches HF WhisperFeatureExtractor (drops trailing +1 STFT frame)
        guard frameCount > 0 else { return ([], 0) }

        let pad = nFFT / 2 // 200
        var reflected = [Float](repeating: 0, count: n + 2 * pad)
        // Left reflect padding: audio[pad], audio[pad-1], ..., audio[1]
        for i in 0..<pad {
            let srcIdx = pad - i
            reflected[i] = srcIdx < n ? pcm16k[srcIdx] : 0
        }
        pcm16k.withUnsafeBufferPointer { src in
            reflected.withUnsafeMutableBufferPointer { dst in
                (dst.baseAddress! + pad).update(from: src.baseAddress!, count: n)
            }
        }
        // Right reflect padding: audio[n-2], audio[n-3], ...
        for i in 0..<pad {
            let srcIdx = n - 2 - i
            reflected[pad + n + i] = srcIdx >= 0 ? pcm16k[srcIdx] : 0
        }

        let basis = Basis.shared
        var frames = [Float](repeating: 0, count: frameCount * nFFT)
        reflected.withUnsafeBufferPointer { sigBuf in
            basis.window.withUnsafeBufferPointer { winBuf in
                frames.withUnsafeMutableBufferPointer { dstBuf in
                    let sig = sigBuf.baseAddress!
                    let win = winBuf.baseAddress!
                    let dst = dstBuf.baseAddress!
                    for t in 0..<frameCount {
                        vDSP_vmul(sig + t * hopLength, 1, win, 1, dst + t * nFFT, 1, vDSP_Length(nFFT))
                    }
                }
            }
        }

        let specCount = frameCount * nFreqs
        var realSpec = [Float](repeating: 0, count: specCount)
        var imagSpec = [Float](repeating: 0, count: specCount)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(frameCount), Int32(nFreqs), Int32(nFFT),
            1.0,
            frames, Int32(nFFT),
            basis.cosT, Int32(nFreqs),
            0.0,
            &realSpec, Int32(nFreqs)
        )
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(frameCount), Int32(nFreqs), Int32(nFFT),
            1.0,
            frames, Int32(nFFT),
            basis.sinT, Int32(nFreqs),
            0.0,
            &imagSpec, Int32(nFreqs)
        )

        // Compute power spectrogram [frameCount, 201] in-place inside realSpec (no transpose allocation).
        vDSP_vsq(realSpec, 1, &realSpec, 1, vDSP_Length(specCount))
        vDSP_vsq(imagSpec, 1, &imagSpec, 1, vDSP_Length(specCount))
        vDSP_vadd(realSpec, 1, imagSpec, 1, &realSpec, 1, vDSP_Length(specCount))

        let melCount = nMels * frameCount
        var mel = [Float](repeating: 0, count: melCount)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            Int32(nMels), Int32(frameCount), Int32(nFreqs),
            1.0,
            basis.filterbank80, Int32(nFreqs),
            realSpec, Int32(nFreqs),
            0.0,
            &mel, Int32(frameCount)
        )

        // Whisper log10 normalization: clamp(>= 1e-10) -> log10 -> max(x, maxVal - 8) -> (x + 4) / 4
        var floorVal: Float = 1e-10
        vDSP_vthr(mel, 1, &floorVal, &mel, 1, vDSP_Length(melCount))
        var count32 = Int32(melCount)
        vvlog10f(&mel, mel, &count32)

        var maxVal: Float = -.greatestFiniteMagnitude
        vDSP_maxv(mel, 1, &maxVal, vDSP_Length(melCount))
        var clipMin = maxVal - 8.0
        vDSP_vthr(mel, 1, &clipMin, &mel, 1, vDSP_Length(melCount))

        var addFour: Float = 4.0
        var scaleQuarter: Float = 0.25
        vDSP_vsadd(mel, 1, &addFour, &mel, 1, vDSP_Length(melCount))
        vDSP_vsmul(mel, 1, &scaleQuarter, &mel, 1, vDSP_Length(melCount))

        return (mel, frameCount)
    }

    public struct EncodedChunk: Sendable {
        /// Packed Float16 tensor in `[1, 80, 1, 3000]` contiguous row-major layout (`240_000` Float16 values).
        public let melFeatures: [Float16]
        /// Number of valid output audio tokens in `1...375` for this 30-second chunk.
        public let validTokens: Int
    }

    /// Splits 16 kHz mono PCM into non-overlapping 30-second chunks, zero-padding each chunk to `480_000`
    /// samples BEFORE computing Whisper 80-bin log-mel normalization (exact parity with HF
    /// `MossTranscribeDiarizeProcessor`, `maxAbsErr <= 0.000381` within Float16 ULP).
    public static func packChunks(pcm16k: [Float]) -> [EncodedChunk] {
        guard !pcm16k.isEmpty else { return [] }
        var chunks = [EncodedChunk]()
        var start = 0
        while start < pcm16k.count {
            let end = min(start + chunkSamples, pcm16k.count)
            let count = end - start
            let validTok = outputTokenCount(forSamples: count)
            var padded = [Float](repeating: 0, count: chunkSamples)
            pcm16k.withUnsafeBufferPointer { src in
                padded.withUnsafeMutableBufferPointer { dst in
                    dst.baseAddress!.update(from: src.baseAddress! + start, count: count)
                }
            }
            let (mel, frameCount) = computeLogMel(pcm16k: padded)
            precondition(frameCount == chunkFrames && mel.count == nMels * chunkFrames)
            var packed = [Float16](repeating: 0, count: mel.count)
            Self.convertFloat32ToFloat16(mel, into: &packed)
            chunks.append(EncodedChunk(melFeatures: packed, validTokens: validTok))
            start += chunkSamples
        }
        return chunks
    }

    /// Splits long 16 kHz mono PCM into non-overlapping windows (`<= maxSeconds`) cut at the lowest-energy
    /// boundary inside `[targetSeconds - searchWindowSeconds, targetSeconds + searchWindowSeconds]`, keeping
    /// each window comfortably inside MOSS's context window (default `56s–60.5s` for `ctx = 2048`).
    public static func splitLongAudio(
        pcm16k: [Float],
        targetSeconds: Double = 56.0,
        maxSeconds: Double = 60.5,
        searchWindowSeconds: Double = 4.0
    ) -> [[Float]] {
        let maxSamples = Int(maxSeconds * Double(sampleRate))
        guard pcm16k.count > maxSamples else { return [pcm16k] }

        let targetSamples = Int(targetSeconds * Double(sampleRate))
        let searchRadius = Int(searchWindowSeconds * Double(sampleRate))
        let minSegmentSamples = Int(8.0 * Double(sampleRate))
        let rmsWindow = sampleRate / 5 // 200 ms energy window
        let rmsStep = sampleRate / 20  // 50 ms stride

        var chunks = [[Float]]()
        var cursor = 0
        let total = pcm16k.count

        while cursor < total {
            let remaining = total - cursor
            if remaining <= maxSamples {
                chunks.append(Array(pcm16k[cursor..<total]))
                break
            }
            let ideal = cursor + targetSamples
            let lo = max(cursor + minSegmentSamples, ideal - searchRadius)
            let hi = min(total - rmsWindow, min(cursor + maxSamples, ideal + searchRadius))
            var bestCut = min(cursor + maxSamples, total)
            if hi > lo {
                var bestEnergy = Float.greatestFiniteMagnitude
                pcm16k.withUnsafeBufferPointer { buf in
                    let base = buf.baseAddress!
                    var pos = lo
                    while pos <= hi {
                        var sumSq: Float = 0
                        vDSP_svesq(base + pos, 1, &sumSq, vDSP_Length(rmsWindow))
                        if sumSq < bestEnergy {
                            bestEnergy = sumSq
                            bestCut = pos + rmsWindow / 2
                        }
                        pos += rmsStep
                    }
                }
            }
            chunks.append(Array(pcm16k[cursor..<bestCut]))
            cursor = bestCut
        }
        return chunks
    }

    /// Hardware-vectorized Float32 -> Float16 conversion via Accelerate `vImageConvert_PlanarFtoPlanar16F`.
    private static func convertFloat32ToFloat16(_ src: [Float], into dst: inout [Float16]) {
        guard !src.isEmpty else { return }
        src.withUnsafeBufferPointer { sBuf in
            dst.withUnsafeMutableBufferPointer { dBuf in
                guard let sBase = sBuf.baseAddress, let dBase = dBuf.baseAddress else { return }
                let count = min(sBuf.count, dBuf.count)
                var srcImg = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: sBase),
                    height: 1,
                    width: vImagePixelCount(count),
                    rowBytes: count * MemoryLayout<Float>.stride
                )
                var dstImg = vImage_Buffer(
                    data: UnsafeMutableRawPointer(dBase),
                    height: 1,
                    width: vImagePixelCount(count),
                    rowBytes: count * MemoryLayout<Float16>.stride
                )
                let err = vImageConvert_PlanarFtoPlanar16F(&srcImg, &dstImg, 0)
                if err != kvImageNoError {
                    for i in 0..<count { dBase[i] = Float16(sBase[i]) }
                }
            }
        }
    }
}
