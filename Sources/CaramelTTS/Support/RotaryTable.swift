//
//  RotaryTable.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  Rotary position tables, precomputed once as the reference does (LongRoPE
//  factors and an attention scale; with max_pos equal to the original
//  length, the short factors apply and the scale is 1).
//

import Foundation
import MLX

/// Cosine and sine tables for positions `0..<length`, `[length, headDim]` float32.
final class RotaryTable: @unchecked Sendable {

    let cos: MLXArray
    let sin: MLXArray

    init(headDim: Int, theta: Float, maxPosition: Int, originalMaxPosition: Int,
         shortFactor: [Float], longFactor: [Float], length: Int) {
        let (cosines, sines) = Self.angles(headDim: headDim, theta: theta, maxPosition: maxPosition,
                                           originalMaxPosition: originalMaxPosition, shortFactor: shortFactor,
                                           longFactor: longFactor, length: length)
        cos = MLXArray(cosines, [length, headDim])
        sin = MLXArray(sines, [length, headDim])
    }

    /// The tables' values, row-major. Pure, for tests.
    static func angles(headDim: Int, theta: Float, maxPosition: Int, originalMaxPosition: Int,
                       shortFactor: [Float], longFactor: [Float], length: Int) -> ([Float], [Float]) {
        let scale = Double(maxPosition) / Double(originalMaxPosition)
        let factor = Float((1 + Foundation.log(scale) / Foundation.log(Double(originalMaxPosition))).squareRoot())
        let half = headDim / 2
        let extension_ = maxPosition > originalMaxPosition ? longFactor : shortFactor
        let inverse = (0..<half).map { 1 / Foundation.pow(theta, Float(2 * $0) / Float(headDim)) }
        var cosines = [Float](repeating: 0, count: length * headDim)
        var sines = cosines
        for position in 0..<length {
            for i in 0..<half {
                let angle = Float(position) * (1 / extension_[i]) * inverse[i]
                let (c, s) = (Foundation.cos(angle) * factor, Foundation.sin(angle) * factor)
                cosines[position * headDim + i] = c
                cosines[position * headDim + half + i] = c
                sines[position * headDim + i] = s
                sines[position * headDim + half + i] = s
            }
        }
        return (cosines, sines)
    }

    /// Rows `offset..<offset + length`.
    func slice(_ length: Int, offset: Int = 0) -> (MLXArray, MLXArray) {
        (cos[offset ..< offset + length], sin[offset ..< offset + length])
    }

    /// The row at a position held in a scalar array, shaped `[1, 1, 1, headDim]`.
    func at(_ position: MLXArray) -> (MLXArray, MLXArray) {
        let width = cos.dim(1)
        return (cos.take(position, axis: 0).reshaped(1, 1, 1, width),
                sin.take(position, axis: 0).reshaped(1, 1, 1, width))
    }
}

/// Rotates queries and keys in float32, as the reference does, and casts back.
func applyRotary(_ q: MLXArray, _ k: MLXArray, _ rope: (MLXArray, MLXArray)) -> (MLXArray, MLXArray) {
    func rotateHalf(_ x: MLXArray) -> MLXArray {
        let half = x.dim(-1) / 2
        return concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
    }
    let dtype = q.dtype
    let (qf, kf) = (q.asType(.float32), k.asType(.float32))
    return (((qf * rope.0) + rotateHalf(qf) * rope.1).asType(dtype),
            ((kf * rope.0) + rotateHalf(kf) * rope.1).asType(dtype))
}
