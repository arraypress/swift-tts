//
//  WeightFusion.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  model.safetensors as the network wants it: the flow decoder's keys moved
//  out from under `feat_decoder.`, everything bfloat16, and each attention's
//  q/k/v and each feed-forward's gate/up joined into one matrix — one matrix
//  multiply where there were three, as the reference does on load.
//

import Foundation
import MLX

enum WeightFusion {

    /// The renamed key: `feat_decoder.estimator.x` becomes `estimator.x`.
    static func rename(_ key: String) -> String {
        key.hasPrefix("feat_decoder.estimator.") ? String(key.dropFirst("feat_decoder.".count)) : key
    }

    /// The fused weights.
    static func fuse(_ raw: [String: MLXArray]) throws(CaramelError) -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        for (key, value) in raw { weights[rename(key)] = value.asType(.bfloat16) }
        var fused: [String: MLXArray] = [:]
        for (key, value) in weights {
            if key.hasSuffix(".self_attn.q_proj.weight") {
                let prefix = String(key.dropLast("q_proj.weight".count))
                guard let k = weights[prefix + "k_proj.weight"], let v = weights[prefix + "v_proj.weight"] else {
                    throw .unsupportedModel("\(prefix) has no k_proj/v_proj")
                }
                fused[prefix + "qkv_proj.weight"] = concatenated([value, k, v], axis: 0)
            } else if key.hasSuffix(".mlp.gate_proj.weight") {
                let prefix = String(key.dropLast("gate_proj.weight".count))
                guard let up = weights[prefix + "up_proj.weight"] else { throw .unsupportedModel("\(prefix) has no up_proj") }
                fused[prefix + "gate_up_proj.weight"] = concatenated([value, up], axis: 0)
            } else if !key.hasSuffix(".self_attn.k_proj.weight") && !key.hasSuffix(".self_attn.v_proj.weight")
                        && !key.hasSuffix(".mlp.up_proj.weight") {
                fused[key] = value
            }
        }
        return fused
    }
}
