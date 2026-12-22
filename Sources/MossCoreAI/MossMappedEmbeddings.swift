import Foundation

/// Zero-copy `mmap` reader for per-row symmetric int8 + FP16 scale `embed_tokens.safetensors`
/// (~148.7 MiB on disk, < 3 MiB resident RAM during active decoding).
public final class MossMappedEmbeddings: Sendable {
    private let data: Data
    private let weightOffset: Int
    private let scaleOffset: Int
    public let vocabSize: Int
    public let hiddenSize: Int

    public init(url: URL) throws {
        let mapped = try Data(contentsOf: url, options: .mappedIfSafe)
        guard mapped.count > 8 else {
            throw MossASRError.invalidEmbeddings("File is truncated (< 8 bytes).")
        }
        let headerLen = mapped.withUnsafeBytes { raw -> Int in
            let rawLen = UInt64(littleEndian: raw.load(as: UInt64.self))
            return rawLen > UInt64(mapped.count) ? -1 : Int(rawLen)
        }
        let dataBase = 8 + headerLen
        guard headerLen > 0, dataBase <= mapped.count else {
            throw MossASRError.invalidEmbeddings("Invalid safetensors header length.")
        }
        let headerData = mapped.subdata(in: 8..<dataBase)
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
        guard wOff[0] >= 0, sOff[0] >= 0,
              wOff[1] - wOff[0] == v * h,
              sOff[1] - sOff[0] == v * 2,
              dataBase + wOff[1] <= mapped.count,
              dataBase + sOff[1] <= mapped.count else {
            throw MossASRError.invalidEmbeddings("Tensor byte offsets exceed file bounds.")
        }
        self.data = mapped
        self.weightOffset = dataBase + wOff[0]
        self.scaleOffset = dataBase + sOff[0]
        self.vocabSize = v
        self.hiddenSize = h
    }

    /// Dequantizes row `tokenId` directly into `dst` (`hiddenSize` contiguous `Float16` elements).
    public func writeEmbedding(tokenId: Int32, to dst: UnsafeMutablePointer<Float16>) {
        let tid = max(0, min(vocabSize - 1, Int(tokenId)))
        let h = hiddenSize
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let sPtr = base.advanced(by: scaleOffset + tid * 2).assumingMemoryBound(to: Float16.self)
            let scale = Float(sPtr.pointee)
            let wPtr = base.advanced(by: weightOffset + tid * h).assumingMemoryBound(to: Int8.self)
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
        }
    }
}
