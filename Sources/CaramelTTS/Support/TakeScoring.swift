//
//  TakeScoring.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  Picks the cleanest of several takes, by the reference's own rule: one
//  clear voice (harmonic-to-noise ratio from the autocorrelation in the
//  80–3,400 Hz band), little creaky vocal fry, no murmur in the pauses,
//  latents close to the voice's own average, a length near the others', and
//  a take that ended on its own stop signal.
//

import Foundation
import MLX

/// One take to score.
struct Take {
    /// The latent frames, `[frames, 64]` row-major.
    let latents: [Float]
    let width: Int
    let samples: [Float]
    let stopped: Bool
}

enum TakeScoring {

    /// scipy.signal.butter(3, [80, 3400], "bandpass", fs=48000), as sections.
    static let voiceBand: [SignalMath.Section] = [
        [0.006943801821902068, 0.013887603643804137, 0.006943801821902068, 1, -1.5005972555873819, 0.6588804861803759],
        [1, 0, -1, 1, -1.6344202901568865, 0.6382977865575413],
        [1, -2, 1, 1, -1.9897271723243035, 0.9898386792150385],
    ]

    /// The same, 150–3,400 Hz.
    static let midBand: [SignalMath.Section] = [
        [0.0065619867731327676, 0.013123973546265535, 0.0065619867731327676, 1, -1.5134523924469516, 0.6702929876557594],
        [1, 0, -1, 1, -1.6374732201197375, 0.6447648420403876],
        [1, -2, 1, 1, -1.9810974239501877, 0.9814944027499259],
    ]

    /// The index of the take to keep. The filters are designed for 48 kHz.
    static func best(_ takes: [Take], voiceVector: [Float], rate: Int = 48_000) -> Int {
        guard takes.count > 1 else { return 0 }
        let referenceNorm = Double(norm(voiceVector)) + 1e-8
        let reference = voiceVector.map { Double($0) / referenceNorm }

        let window = Int(0.030 * Double(rate)), hop = Int(0.010 * Double(rate))
        let clean = takes.filter(\.stopped)
        let durations = (clean.isEmpty ? takes : clean).map { Double($0.samples.count) / Double(rate) }
        let medianDuration = SignalMath.percentile(durations, 50)

        var (bestIndex, bestScore) = (0, -1e9)
        for (index, take) in takes.enumerated() {
            guard take.samples.count >= window * 4 else { continue }
            let duration = Double(take.samples.count) / Double(rate)
            let samples = take.samples.map(Double.init)

            let band = SignalMath.filter(samples, sections: voiceBand).map(Float.init)
            let frameCount = (band.count - window) / hop + 1
            let frames = (0 ..< frameCount).map { Array(band[($0 * hop) ..< ($0 * hop + window)]) }
            let levels = frames.map(rms)
            let p90 = SignalMath.percentile(levels, 90) + 1e-8
            let voiced = zip(frames, levels).filter { $0.1 > max(0.012, 0.25 * p90) }.map(\.0)
            let (clarity, fry) = voiced.count >= 4 ? harmonicity(voiced, rate: rate) : (0, 1)

            let mid = SignalMath.filter(samples, sections: midBand).map(Float.init)
            let midLevels = (0 ..< frameCount).map { rms(Array(mid[($0 * hop) ..< ($0 * hop + window)])) }
            let inner = midLevels.count > 40 ? Array(midLevels[15 ..< (midLevels.count - 15)]) : midLevels
            let mp90 = SignalMath.percentile(inner, 90) + 1e-8
            let quietLine = SignalMath.percentile(inner, 35)
            let quiet = inner.filter { $0 <= quietLine }
            let bleed = quiet.isEmpty ? 0 : SignalMath.percentile(quiet, 75) / mp90
            let bleedPenalty = max(0, bleed - 0.03)

            let similarity = closeness(take, to: reference)
            let deviation = abs(duration - medianDuration) / max(medianDuration, 1)
            let stopPenalty = take.stopped ? 0 : 3.5

            let score = 2.6 * clarity - 2.2 * fry - 3.5 * bleedPenalty + 1.6 * similarity - 2.2 * deviation - stopPenalty
            if score > bestScore { (bestIndex, bestScore) = (index, score) }
        }
        return bestIndex
    }

    private static func rms(_ x: [Float]) -> Double {
        (x.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(max(1, x.count))).squareRoot()
    }

    private static func norm(_ x: [Float]) -> Float { x.reduce(0) { $0 + $1 * $1 }.squareRoot() }

    /// Median autocorrelation peak between 65 and 400 Hz, and the share of
    /// frames whose peak sits below 79 Hz (vocal fry).
    private static func harmonicity(_ frames: [[Float]], rate: Int) -> (Double, Double) {
        let width = frames[0].count
        let low = rate / 400, high = rate / 65, fryLag = rate / 79
        let centred = frames.flatMap { frame -> [Float] in
            let mean = frame.reduce(0, +) / Float(width)
            return frame.map { $0 - mean }
        }
        let v = MLXArray(centred, [frames.count, width])
        let spectrum = rfft(v, n: 4096, axis: 1)
        let power = spectrum.realPart() * spectrum.realPart() + spectrum.imaginaryPart() * spectrum.imaginaryPart()
        let correlation = irfft(power, n: 4096, axis: 1)
        let normalised = correlation[0..., low ..< high] / (correlation[0..., 0 ..< 1] + 1e-8)
        let peaks = normalised.max(axis: 1).asArray(Float.self).map(Double.init)
        let lags = (normalised.argMax(axis: 1) + Int32(low)).asArray(Int32.self)
        let fry = Double(lags.filter { Int($0) > fryLag }.count) / Double(lags.count)
        return (SignalMath.percentile(peaks, 50), fry)
    }

    /// Cosine of the take's average loud latent with the voice's vector.
    private static func closeness(_ take: Take, to reference: [Double]) -> Double {
        let rows = take.latents.count / take.width
        let vectors = (0 ..< rows).map { Array(take.latents[($0 * take.width) ..< (($0 + 1) * take.width)]) }
        let norms = vectors.map { Double(norm($0)) }
        let line = SignalMath.percentile(norms, 25)
        let active = rows > 4 ? zip(vectors, norms).filter { $0.1 >= line }.map(\.0) : vectors
        guard !active.isEmpty else { return 0 }
        var mean = [Double](repeating: 0, count: take.width)
        for vector in active { for i in vector.indices { mean[i] += Double(vector[i]) } }
        mean = mean.map { $0 / Double(active.count) }
        let dot = zip(mean, reference).reduce(0) { $0 + $1.0 * $1.1 }
        let length = mean.reduce(0) { $0 + $1 * $1 }.squareRoot()
        return dot / (length + 1e-8)
    }
}
