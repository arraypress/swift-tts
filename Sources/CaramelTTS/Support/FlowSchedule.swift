//
//  FlowSchedule.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  The flow decoder's time steps and guidance weights, and its time
//  embedding — pure numbers, as the reference computes them in numpy.
//

import Foundation

enum FlowSchedule {

    /// Times from 1 to 0 (`steps + 1` of them, bent toward the start), the
    /// guidance weight for each step, and how many opening steps are skipped.
    static func make(steps: Int, schedule: CaramelSchedule = .cosine125to180)
        -> (times: [Float], weights: [Float], skipped: Int) {
        let (shape, low, high) = schedule.ramp
        let times = (0 ... steps).map { i -> Float in
            let t = Float(1 + Double(i) * (-1 / Double(steps)))   // np.linspace(1, 0, steps + 1)
            return t + (Foundation.cos(Float.pi / 2 * t) - 1 + t)
        }
        let skipped = max(1, Int(Double(steps + 1) * 0.04))
        var weights = [Float](repeating: 0, count: skipped)
        let span = steps - skipped
        for i in 0 ..< span {
            var u = Float(i) / Float(max(1, span - 1))
            switch shape {
            case .cosine: u = (1 - Foundation.cos(Float.pi * u)) / 2
            case .flat: u = 0
            case .linear: break
            }
            weights.append(low + (high - low) * u)
        }
        return (times, weights, skipped)
    }

    /// The sinusoidal time embedding, `[sin…, cos…]` of `width` values.
    static func sinusoid(_ value: Float, width: Int) -> [Float] {
        let half = width / 2
        let step = Float(-(Foundation.log(10_000.0) / Double(half - 1)))
        let angles = (0 ..< half).map { 1000 * value * Foundation.exp(Float($0) * step) }
        return angles.map { Foundation.sin($0) } + angles.map { Foundation.cos($0) }
    }
}
