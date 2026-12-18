//
//  CaramelVocoder.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  Latent frames (64 channels, 25 per second) to 48 kHz audio: a causal
//  convolutional decoder with snake activations and six transposed-convolution
//  upsamplers (8 · 6 · 5 · 2 · 2 · 2 = 1,920 samples a frame), in float32.
//  Decodes a whole take at once, or patch by patch carrying each causal
//  convolution's left context and each upsampler's overlap in a
//  ``VocoderState``, so streamed audio is the same as decoding it whole.
//

import Foundation
import MLX

/// Convolution history carried between streamed pieces.
final class VocoderState {
    var history: [String: MLXArray] = [:]
    var arrays: [MLXArray] { Array(history.values) }
}

final class CaramelVocoder {

    private struct Residual {
        let alpha0: MLXArray, weight1: MLXArray, bias1: MLXArray, groups: Int, dilation: Int, padding: Int
        let alpha2: MLXArray, weight3: MLXArray, bias3: MLXArray
    }

    private struct Block {
        let scale: MLXArray, shift: MLXArray, alpha: MLXArray, weight: MLXArray, bias: MLXArray
        let stride: Int, trim: Int
        let residuals: [Residual]
    }

    private let inWeight: MLXArray, inBias: MLXArray, inGroups: Int
    private let in1Weight: MLXArray, in1Bias: MLXArray
    private let blocks: [Block]
    private let outAlpha: MLXArray, outWeight: MLXArray, outBias: MLXArray

    /// Audio samples per latent frame.
    let hop: Int

    init(url: URL, rates: [Int]) throws(CaramelError) {
        let raw: [String: MLXArray]
        do { raw = try loadArrays(url: url) } catch {
            throw .modelMissing("\(url.lastPathComponent) is unreadable: \(error)")
        }
        func w(_ key: String) throws(CaramelError) -> MLXArray {
            guard let value = raw[key] else { throw .unsupportedModel("vocoder has no \(key)") }
            return value.asType(.float32)
        }
        inWeight = try w("in0.w"); inBias = try w("in0.b"); inGroups = inWeight.dim(0)
        in1Weight = try w("in1.w"); in1Bias = try w("in1.b")
        var blocks: [Block] = []
        for (index, stride) in rates.enumerated() {
            let p = "b\(index)"
            var residuals: [Residual] = []
            for (r, dilation) in [1, 3, 9].enumerated() {
                let q = "\(p).r\(r)"
                let weight1 = try w("\(q).w1")
                residuals.append(Residual(alpha0: try w("\(q).a0"), weight1: weight1, bias1: try w("\(q).b1"),
                                          groups: weight1.dim(0), dilation: dilation, padding: 6 * dilation,
                                          alpha2: try w("\(q).a2"), weight3: try w("\(q).w3"), bias3: try w("\(q).b3")))
            }
            let pad = (stride + 1) / 2
            blocks.append(Block(scale: try w("\(p).sr_scale"), shift: try w("\(p).sr_bias"), alpha: try w("\(p).up_a"),
                                weight: try w("\(p).up_w"), bias: try w("\(p).up_b"), stride: stride,
                                trim: pad * 2 - stride % 2, residuals: residuals))
        }
        self.blocks = blocks
        outAlpha = try w("out.a"); outWeight = try w("out.w"); outBias = try w("out.b")
        hop = rates.reduce(1, *)
        eval(Array(raw.values))
    }

    private static func snake(_ x: MLXArray, _ alpha: MLXArray) -> MLXArray {
        let s = MLX.sin(alpha * x)
        return x + (1 / (alpha + 1e-9)) * (s * s)
    }

    private static func conv(_ x: MLXArray, _ weight: MLXArray, _ bias: MLXArray, padding: Int, dilation: Int = 1,
                             groups: Int = 1) -> MLXArray {
        let x = padding > 0 ? padded(x, widths: [0, .init((padding, 0)), 0]) : x
        return conv1d(x, weight, stride: 1, padding: 0, dilation: dilation, groups: groups) + bias
    }

    /// Latents `[1, frames, 64]` to samples. With a state, decodes the next
    /// piece of a stream; without, a whole take.
    func decode(_ latents: MLXArray, state: VocoderState? = nil) -> [Float] {
        func causal(_ key: String, _ x: MLXArray, _ weight: MLXArray, _ bias: MLXArray, padding: Int,
                    groups: Int = 1, dilation: Int = 1) -> MLXArray {
            guard let state else { return Self.conv(x, weight, bias, padding: padding, dilation: dilation, groups: groups) }
            let joined = state.history[key].map { concatenated([$0, x], axis: 1) }
                ?? padded(x, widths: [0, .init((padding, 0)), 0])
            state.history[key] = joined[0..., (joined.dim(1) - padding)..., 0...]
            return Self.conv(joined, weight, bias, padding: 0, dilation: dilation, groups: groups)
        }

        var x = causal("in", latents.asType(.float32), inWeight, inBias, padding: 6, groups: inGroups)
        x = Self.conv(x, in1Weight, in1Bias, padding: 0)
        for (i, block) in blocks.enumerated() {
            x = Self.snake(x * block.scale + block.shift, block.alpha)
            x = convTransposed1d(x, block.weight, stride: block.stride, padding: 0)
            if let state, block.trim > 0 {
                // The transposed convolution overlaps the next piece by one
                // stride: carry that tail and add it before the bias.
                let length = x.dim(1)
                let tail = x[0..., (length - block.trim)..., 0...]
                x = x[0..., ..<(length - block.trim), 0...]
                if let previous = state.history["up\(i)"] {
                    x = concatenated([x[0..., ..<block.trim, 0...] + previous, x[0..., block.trim..., 0...]], axis: 1)
                }
                state.history["up\(i)"] = tail
            } else if block.trim > 0 {
                x = x[0..., ..<(x.dim(1) - block.trim), 0...]
            }
            x = x + block.bias
            for (j, r) in block.residuals.enumerated() {
                let y = causal("r\(i).\(j)", Self.snake(x, r.alpha0), r.weight1, r.bias1, padding: r.padding,
                               groups: r.groups, dilation: r.dilation)
                x = x + Self.conv(Self.snake(y, r.alpha2), r.weight3, r.bias3, padding: 0)
            }
            if state == nil { eval(x) }
        }
        x = tanh(causal("out", Self.snake(x, outAlpha), outWeight, outBias, padding: 6))
        eval([x] + (state?.arrays ?? []))
        return x[0, 0..., 0].asArray(Float.self)
    }
}
