//
//  SignalMath.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  The handful of scipy/numpy routines the reference's scoring and mastering
//  use, matched to their definitions: second-order-section filtering,
//  percentiles with linear interpolation, scipy.ndimage's minimum and
//  Gaussian filters ("nearest" edges), and np.interp.
//

import Foundation

enum SignalMath {

    /// One biquad, `b0 b1 b2 a0 a1 a2` with `a0` = 1.
    typealias Section = [Double]

    /// scipy.signal.sosfilt from rest (direct form II transposed, in Double).
    static func filter(_ x: [Double], sections: [Section]) -> [Double] {
        var y = x
        for s in sections {
            var (z1, z2) = (0.0, 0.0)
            for i in y.indices {
                let input = y[i]
                let output = s[0] * input + z1
                z1 = s[1] * input - s[4] * output + z2
                z2 = s[2] * input - s[5] * output
                y[i] = output
            }
        }
        return y
    }

    /// numpy.percentile (linear), `q` in 0…100. Zero for no values.
    static func percentile(_ values: [Double], _ q: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let position = q / 100 * Double(sorted.count - 1)
        let low = Int(position.rounded(.down))
        let high = min(low + 1, sorted.count - 1)
        return sorted[low] + (sorted[high] - sorted[low]) * (position - Double(low))
    }

    /// scipy.ndimage.minimum_filter1d with "nearest" edges: output `i` is the
    /// least of inputs `i - before … i + after`. The reference's size 45,
    /// origin 10 is before 32, after 12 (measured with an impulse).
    static func minimum(_ x: [Double], before: Int, after: Int) -> [Double] {
        guard !x.isEmpty else { return x }
        let last = x.count - 1
        return x.indices.map { i in
            var least = Double.infinity
            for j in (i - before) ... (i + after) { least = Swift.min(least, x[Swift.max(0, Swift.min(last, j))]) }
            return least
        }
    }

    /// scipy.ndimage.gaussian_filter1d with "nearest" edges.
    static func gaussian(_ x: [Double], sigma: Double, truncate: Double) -> [Double] {
        guard !x.isEmpty else { return x }
        let radius = Int(truncate * sigma + 0.5)
        var kernel = (-radius ... radius).map { Foundation.exp(-0.5 * Double($0 * $0) / (sigma * sigma)) }
        let total = kernel.reduce(0, +)
        kernel = kernel.map { $0 / total }
        let last = x.count - 1
        return x.indices.map { i in
            var sum = 0.0
            for (k, weight) in kernel.enumerated() {
                sum += weight * x[Swift.max(0, Swift.min(last, i + k - radius))]
            }
            return sum
        }
    }

    /// numpy.interp at `count` points `0, 1/step, 2/step…` over values at `0, 1, 2…`.
    static func stretch(_ values: [Double], count: Int, step: Double) -> [Double] {
        guard let lastValue = values.last else { return [Double](repeating: 0, count: count) }
        return (0 ..< count).map { n in
            let position = Double(n) / step
            let low = Int(position.rounded(.down))
            if low >= values.count - 1 { return lastValue }
            return values[low] + (values[low + 1] - values[low]) * (position - Double(low))
        }
    }
}
