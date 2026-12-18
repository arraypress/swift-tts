//
//  CaramelAttention.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  Grouped-query attention with fused q/k/v and gate/up projections (fused
//  on load, as the reference does for Apple Silicon), and the transformer
//  block and stack built from it. Two call shapes: a whole sequence (prefill,
//  and the bidirectional patch encoder and flow decoder) and one step into a
//  fixed-size key/value cache written at a position.
//

import MLX
import MLXNN

final class CaramelAttention: Module {

    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "qkv_proj") var qkvProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(hidden: Int, heads: Int, kvHeads: Int, headDim: Int) {
        self.heads = heads
        self.kvHeads = kvHeads
        self.headDim = headDim
        scale = 1 / Float(headDim).squareRoot()
        _qkvProj.wrappedValue = Linear(hidden, (heads + 2 * kvHeads) * headDim, bias: false)
        _oProj.wrappedValue = Linear(heads * headDim, hidden, bias: false)
        super.init()
    }

    private func project(_ x: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let (B, L) = (x.dim(0), x.dim(1))
        let parts = qkvProj(x).split(indices: [heads * headDim, (heads + kvHeads) * headDim], axis: -1)
        return (parts[0].reshaped(B, L, heads, headDim).transposed(0, 2, 1, 3),
                parts[1].reshaped(B, L, kvHeads, headDim).transposed(0, 2, 1, 3),
                parts[2].reshaped(B, L, kvHeads, headDim).transposed(0, 2, 1, 3))
    }

    private func output(_ attended: MLXArray) -> MLXArray {
        let (B, L) = (attended.dim(0), attended.dim(2))
        return oProj(attended.transposed(0, 2, 1, 3).reshaped(B, L, heads * headDim))
    }

    /// A whole sequence, after `past` keys and values when given; returns the
    /// output and every key and value (past included).
    func callAsFunction(_ x: MLXArray, rope: (MLXArray, MLXArray)?, causal: Bool,
                        past: (MLXArray, MLXArray)?) -> (MLXArray, (MLXArray, MLXArray)) {
        var (q, k, v) = project(x)
        if let rope { (q, k) = applyRotary(q, k, rope) }
        if let past {
            k = concatenated([past.0, k], axis: 2)
            v = concatenated([past.1, v], axis: 2)
        }
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = causal && (x.dim(1) > 1 || past != nil) ? .causal : .none
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: mask)
        return (output(attended), (k, v))
    }

    /// One position: writes its key and value into the caches at `position`
    /// and attends under `mask` (0 up to the position, −1e9 after).
    func step(_ x: MLXArray, rope: (MLXArray, MLXArray)?, keys: MLXArray, values: MLXArray,
              position: MLXArray, mask: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        var (q, k, v) = project(x)
        if let rope { (q, k) = applyRotary(q, k, rope) }
        let slot = MLXArray(0 ..< Int32(keys.dim(2))).reshaped(1, 1, -1, 1) .== position
        let newKeys = which(slot, k, keys)
        let newValues = which(slot, v, values)
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: newKeys, values: newValues, scale: scale,
                                                         mask: .array(mask))
        return (output(attended), newKeys, newValues)
    }
}

final class CaramelFeedForward: Module, UnaryLayer {

    let intermediate: Int

    @ModuleInfo(key: "gate_up_proj") var gateUpProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(hidden: Int, intermediate: Int) {
        self.intermediate = intermediate
        _gateUpProj.wrappedValue = Linear(hidden, 2 * intermediate, bias: false)
        _downProj.wrappedValue = Linear(intermediate, hidden, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let parts = gateUpProj(x).split(indices: [intermediate], axis: -1)
        return downProj(silu(parts[0]) * parts[1])
    }
}

final class CaramelBlock: Module {

    @ModuleInfo(key: "self_attn") var attention: CaramelAttention
    @ModuleInfo(key: "mlp") var mlp: CaramelFeedForward
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm

    init(hidden: Int, intermediate: Int, heads: Int, kvHeads: Int, headDim: Int, eps: Float) {
        _attention.wrappedValue = CaramelAttention(hidden: hidden, heads: heads, kvHeads: kvHeads, headDim: headDim)
        _mlp.wrappedValue = CaramelFeedForward(hidden: hidden, intermediate: intermediate)
        _inputNorm.wrappedValue = RMSNorm(dimensions: hidden, eps: eps)
        _postNorm.wrappedValue = RMSNorm(dimensions: hidden, eps: eps)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, rope: (MLXArray, MLXArray)?, causal: Bool,
                        past: (MLXArray, MLXArray)?) -> (MLXArray, (MLXArray, MLXArray)) {
        let (h, kv) = attention(inputNorm(x), rope: rope, causal: causal, past: past)
        let x = x + h
        return (x + mlp(postNorm(x)), kv)
    }

    func step(_ x: MLXArray, rope: (MLXArray, MLXArray)?, keys: MLXArray, values: MLXArray,
              position: MLXArray, mask: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let (h, k, v) = attention.step(inputNorm(x), rope: rope, keys: keys, values: values, position: position,
                                       mask: mask)
        let x = x + h
        return (x + mlp(postNorm(x)), k, v)
    }
}

final class CaramelStack: Module {

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding?
    @ModuleInfo(key: "layers") var layers: [CaramelBlock]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    let rope: RotaryTable?

    init(hidden: Int, intermediate: Int, layers count: Int, heads: Int, kvHeads: Int, headDim: Int, eps: Float,
         vocabularySize: Int = 0, rope: RotaryTable?) {
        if vocabularySize > 0 { _embedTokens.wrappedValue = Embedding(embeddingCount: vocabularySize, dimensions: hidden) }
        _layers.wrappedValue = (0 ..< count).map { _ in
            CaramelBlock(hidden: hidden, intermediate: intermediate, heads: heads, kvHeads: kvHeads, headDim: headDim,
                         eps: eps)
        }
        _norm.wrappedValue = RMSNorm(dimensions: hidden, eps: eps)
        self.rope = rope
        super.init()
    }

    /// A whole sequence. `past` holds one key and one value array per layer.
    func callAsFunction(_ x: MLXArray, causal: Bool = true, past: ([MLXArray], [MLXArray])? = nil,
                        offset: Int = 0) -> (MLXArray, [(MLXArray, MLXArray)]) {
        let table = rope?.slice(x.dim(1), offset: offset)
        var x = x
        var kvs: [(MLXArray, MLXArray)] = []
        for (i, layer) in layers.enumerated() {
            let kv: (MLXArray, MLXArray)
            (x, kv) = layer(x, rope: table, causal: causal, past: past.map { ($0.0[i], $0.1[i]) })
            kvs.append(kv)
        }
        return (norm(x), kvs)
    }

    /// One position through every layer's fixed cache.
    func step(_ x: MLXArray, keys: [MLXArray], values: [MLXArray], position: MLXArray,
              mask: MLXArray) -> (MLXArray, [MLXArray], [MLXArray]) {
        let table = rope?.at(position)
        var x = x
        var newKeys: [MLXArray] = []
        var newValues: [MLXArray] = []
        for (i, layer) in layers.enumerated() {
            let (k, v): (MLXArray, MLXArray)
            (x, k, v) = layer.step(x, rope: table, keys: keys[i], values: values[i], position: position, mask: mask)
            newKeys.append(k)
            newValues.append(v)
        }
        return (norm(x), newKeys, newValues)
    }
}
