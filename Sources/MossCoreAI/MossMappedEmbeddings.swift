import Darwin
import Foundation

/// Bounded-RAM row-wise `pread` + SIMD8 reader for per-row symmetric int8 + FP16 scale
/// `embed_tokens.safetensors` (~148.7 MiB on disk, ~304 KiB resident FP16 scales in RAM,
/// zero per-token heap allocation). Avoids `Data(mappedIfSafe)` heuristics that can fall back
/// to copying the full 149 MiB file into dirty memory under tight iOS background budgets.
public final class MossMappedEmbeddings: Sendable {
    private let fd: Int32
    private let scales: Data
    private let weightOffset: Int
    public let vocabSize: Int
    public let hiddenSize: Int

    private static func preadExact(fd: Int32, into dst: UnsafeMutableRawPointer, offset: Int, count: Int) throws {
        var completed = 0
        while completed < count {
            let n = Darwin.pread(fd, dst.advanced(by: completed), count - completed, off_t(offset + completed))
            if n < 0 && errno == EINTR { continue }
            guard n > 0 else {
                throw MossASRError.invalidEmbeddings("Short read while reading embedding bytes.")
            }
            completed += n
        }
    }

    private static func readData(fd: Int32, offset: Int, count: Int) throws -> Data {
        var buffer = Data(count: count)
        try buffer.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else {
                throw MossASRError.invalidEmbeddings("Failed to allocate embedding buffer.")
            }
            try preadExact(fd: fd, into: base, offset: offset, count: count)
        }
        return buffer
    }

    public init(url: URL) throws {
        let opened = open(url.path, O_RDONLY | O_CLOEXEC)
        guard opened >= 0 else {
            throw MossASRError.invalidEmbeddings("Cannot open \(url.lastPathComponent).")
        }
        var didInit = false
        defer { if !didInit { close(opened) } }

        var st = stat()
        guard fstat(opened, &st) == 0, st.st_size > 8 else {
            throw MossASRError.invalidEmbeddings("File is truncated (< 8 bytes).")
        }
        let length = UInt64(st.st_size)
        guard length <= UInt64(Int.max) else {
            throw MossASRError.invalidEmbeddings("Embedding file exceeds supported size.")
        }

        let headerPrefix = try Self.readData(fd: opened, offset: 0, count: 8)
        let rawLen = headerPrefix.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard rawLen > 0, rawLen <= length - 8, rawLen <= 1_048_576 else {
            throw MossASRError.invalidEmbeddings("Invalid safetensors header length.")
        }
        let headerLen = Int(rawLen)
        let dataBase = 8 + headerLen
        let headerData = try Self.readData(fd: opened, offset: 8, count: headerLen)
        guard let json = try JSONSerialization.jsonObject(with: headerData) as? [String: Any],
              let wInfo = json["weight"] as? [String: Any],
              let sInfo = json["scale"] as? [String: Any],
              let wShape = wInfo["shape"] as? [Int], wShape.count == 2,
              let sShape = sInfo["shape"] as? [Int], sShape.count == 1,
              let wOff = wInfo["data_offsets"] as? [Int], wOff.count == 2,
              let sOff = sInfo["data_offsets"] as? [Int], sOff.count == 2,
              (wInfo["dtype"] as? String) == "I8",
              (sInfo["dtype"] as? String) == "F16",
              wShape[0] == sShape[0], wShape[0] > 0, wShape[1] > 0 else {
            throw MossASRError.invalidEmbeddings("Expected I8 `weight [V, H]` and F16 `scale [V]`.")
        }
        let v = wShape[0]
        let h = wShape[1]
        let remaining = Int(length) - dataBase
        guard wOff[0] >= 0, sOff[0] >= 0, wOff[1] >= 0, sOff[1] >= 0,
              wOff[1] <= remaining, sOff[1] <= remaining,
              v <= remaining / h, v <= remaining / 2,
              wOff[1] - wOff[0] == v * h,
              sOff[1] - sOff[0] == v * 2,
              wOff[1] <= sOff[0] || sOff[1] <= wOff[0] else {
            throw MossASRError.invalidEmbeddings("Tensor byte offsets exceed file bounds.")
        }
        self.scales = try Self.readData(fd: opened, offset: dataBase + sOff[0], count: v * 2)
        self.fd = opened
        self.weightOffset = dataBase + wOff[0]
        self.vocabSize = v
        self.hiddenSize = h
        didInit = true
    }

    deinit {
        close(fd)
    }

    /// Dequantizes row `tokenId` directly into `dst` (`hiddenSize` contiguous `Float16` elements).
    public func writeEmbedding(tokenId: Int32, to dst: UnsafeMutablePointer<Float16>) {
        let tid = max(0, min(vocabSize - 1, Int(tokenId)))
        let h = hiddenSize
        let scale = Float(scales.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: tid * 2, as: Float16.self) })
        let rowOffset = weightOffset + tid * h
        let ok: Bool = withUnsafeTemporaryAllocation(of: Int8.self, capacity: h) { rowBuf in
            guard let wPtr = rowBuf.baseAddress else { return false }
            do {
                try Self.preadExact(fd: fd, into: UnsafeMutableRawPointer(wPtr), offset: rowOffset, count: h)
            } catch {
                return false
            }
            let vecCount = h & ~7
            let scaleVec = SIMD8<Float>(repeating: scale)
            var i = 0
            while i < vecCount {
                let raw8 = SIMD8<Int8>(
                    wPtr[i], wPtr[i &+ 1], wPtr[i &+ 2], wPtr[i &+ 3],
                    wPtr[i &+ 4], wPtr[i &+ 5], wPtr[i &+ 6], wPtr[i &+ 7]
                )
                let scaled = SIMD8<Float>(raw8) * scaleVec
                dst[i] = Float16(scaled[0])
                dst[i &+ 1] = Float16(scaled[1])
                dst[i &+ 2] = Float16(scaled[2])
                dst[i &+ 3] = Float16(scaled[3])
                dst[i &+ 4] = Float16(scaled[4])
                dst[i &+ 5] = Float16(scaled[5])
                dst[i &+ 6] = Float16(scaled[6])
                dst[i &+ 7] = Float16(scaled[7])
                i &+= 8
            }
            while i < h {
                dst[i] = Float16(Float(wPtr[i]) * scale)
                i &+= 1
            }
            return true
        }
        if !ok {
            for i in 0..<h { dst[i] = 0 }
        }
    }
}
