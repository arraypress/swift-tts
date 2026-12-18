//
//  VoiceMastering.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  The reference's finishing chain for the kept take: a 72 Hz high-pass, a
//  +1 dB presence lift at 2.7 kHz, one gain to −16 LUFS, and a smoothed
//  limiter that holds true peaks under −1.35 dBFS.
//
//  Left out on purpose: the reference's "voice conditioning" pipes the audio
//  through ffmpeg as 48 kbit/s Opus and back when ffmpeg is installed (and
//  skips it when it is not). This port needs no ffmpeg, so it always takes
//  the reference's own no-ffmpeg path.
//

import AudioMastering
import Foundation

enum VoiceMastering {

    static let targetLUFS = -16.0
    static let ceiling = Foundation.pow(10, -1.35 / 20)

    /// The reference's high-pass: scipy.signal.butter(2, 72, "highpass", fs=48000), as sections.
    static let highPass: [SignalMath.Section] = [
        [0.9933578327104298, -1.9867156654208595, 0.9933578327104298, 1, -1.9866715465479383, 0.9867597842937811],
    ]

    /// +1 dB at 2.7 kHz, Q 0.8, at `rate`.
    static func presence(rate: Double) -> SignalMath.Section {
        let w = 2 * Double.pi * 2700 / rate
        let a = Foundation.pow(10, 1.0 / 40)
        let alpha = Foundation.sin(w) / 1.6
        let mid = -2 * Foundation.cos(w)
        let a0 = 1 + alpha / a
        return [(1 + alpha * a) / a0, mid / a0, (1 - alpha * a) / a0, 1, mid / a0, (1 - alpha / a) / a0]
    }

    /// Integrated loudness of `x` padded with silence to 0.4 s; nil when every block is gated out.
    static func loudness(_ x: [Double], rate: Double) -> Double? {
        var samples = x.map(Float.init)
        let minimum = Int((rate * 0.4).rounded())
        if samples.count < minimum { samples += [Float](repeating: 0, count: minimum - samples.count) }
        var meter = LoudnessMeter(sampleRate: rate, channels: 1)
        meter.add([samples])
        guard let value = meter.integrated, value.isFinite else { return nil }
        return value
    }

    /// The finished take.
    static func master(_ audio: [Float], rate: Double) -> [Float] {
        let x = audio.map(Double.init)
        guard (x.map(abs).max() ?? 0) >= 0.001 else { return audio }
        let y = SignalMath.filter(SignalMath.filter(x, sections: highPass), sections: [presence(rate: rate)])

        let before = loudness(y, rate: rate)
        var gain = before.map { $0 > -55 ? min(24, targetLUFS - $0) : 0 } ?? 0
        let size = Int(rate) / 1000
        let peaks = stride(from: 0, to: y.count, by: size).map { start in
            y[start ..< min(y.count, start + size)].map(abs).max() ?? 0
        }
        var out = y
        for _ in 0 ..< 3 {
            let factor = Foundation.pow(10, gain / 20)
            let trim = peaks.map { min(0, 20 * Foundation.log10(ceiling / max($0 * factor, 1e-9))) }
            if (trim.min() ?? 0) < 0 {
                let held = SignalMath.minimum(trim, before: 32, after: 12)
                let smooth = SignalMath.gaussian(held, sigma: 4, truncate: 2.5)
                let envelope = SignalMath.stretch(smooth, count: y.count, step: Double(size))
                out = zip(y, envelope).map { $0 * Foundation.pow(10, (gain + $1) / 20) }
            } else {
                out = y.map { $0 * factor }
            }
            guard let measuredBefore = before, let after = loudness(out, rate: rate), measuredBefore > -55, gain < 24,
                  targetLUFS - after >= 0.06 else { break }
            gain = min(24, gain + targetLUFS - after)
        }
        let peak = out.map(abs).max() ?? 0
        if peak > ceiling { out = out.map { $0 * ceiling / peak } }
        return out.map(Float.init)
    }
}
