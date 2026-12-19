//
//  EdgeSilence.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  The model's own near-silence trimmed from the ends of a part, so a written
//  pause is the silence that was asked for and not that plus the model's.
//  Measured on 19 mastered lines: the model's silence sits at −60 to −80 dB
//  (10 ms frames), breaths and soft onsets at −43 to −50 dB, speech at −10 to
//  −30 dB; −55 dB with 30 ms kept either side trims the first and keeps the
//  second.
//

import Foundation

enum EdgeSilence {

    /// The level, in dB over 10 ms, below which a frame counts as silence.
    static let threshold = -55.0

    /// Seconds kept beyond the first and last sound.
    static let margin = 0.03

    static func trimmed(_ samples: [Float], rate: Double, leading: Bool, trailing: Bool) -> [Float] {
        let hop = max(1, Int(rate / 100))
        let frames = samples.count / hop
        let floor = pow(10, threshold / 10)
        let sounds = { (frame: Int) -> Bool in
            var power = 0.0
            for sample in samples[frame * hop ..< (frame + 1) * hop] { power += Double(sample * sample) }
            return power / Double(hop) > floor
        }
        guard let first = (0 ..< frames).first(where: sounds),
              let last = (0 ..< frames).last(where: sounds) else { return samples }
        let keep = Int(margin * rate)
        let start = leading ? max(0, first * hop - keep) : 0
        let end = trailing ? min(samples.count, (last + 1) * hop + keep) : samples.count
        return Array(samples[start ..< end])
    }
}
