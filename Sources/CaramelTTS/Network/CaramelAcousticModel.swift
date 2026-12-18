//
//  CaramelAcousticModel.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  Caramel-2's acoustic model (distilled from VoxCPM2): a 14-layer language
//  model over text and audio patches, a 4-layer residual model beside it, a
//  12-layer patch encoder that turns each generated patch back into the next
//  input, and a 12-layer flow-matching decoder that turns the two models'
//  state into the next patch of 4 × 64 latent frames.
//

import MLX
import MLXNN

/// Rounds a projection to a fixed grid (finite scalar quantisation).
final class BottleneckQuantizer: Module, UnaryLayer {

    let scale: Float

    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(dimensions: Int, latent: Int, scale: Int) {
        self.scale = Float(scale)
        _inProj.wrappedValue = Linear(dimensions, latent, bias: true)
        _outProj.wrappedValue = Linear(latent, dimensions, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = tanh(inProj(x))
        return outProj(MLX.round(h * scale) / scale)
    }
}

/// Encodes a patch `[B, T, P, feat]` to one vector per patch through a class token.
final class PatchEncoder: Module {

    @ParameterInfo(key: "special_token") var specialToken: MLXArray
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "encoder") var encoder: CaramelStack

    init(_ shape: CaramelConfiguration.Stack, kvHeads: Int, eps: Float, rope: RotaryTable, featureWidth: Int) {
        _specialToken.wrappedValue = MLXArray.zeros([1, 1, 1, shape.hiddenSize], dtype: .bfloat16)
        _inProj.wrappedValue = Linear(featureWidth, shape.hiddenSize, bias: true)
        _encoder.wrappedValue = CaramelStack(hidden: shape.hiddenSize, intermediate: shape.intermediateSize,
                                             layers: shape.numLayers, heads: shape.numHeads, kvHeads: kvHeads,
                                             headDim: shape.headDim, eps: eps, rope: rope)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (B, T, P) = (x.dim(0), x.dim(1), x.dim(2))
        let h = inProj(x)
        let width = h.dim(-1)
        let token = broadcast(specialToken.asType(h.dtype), to: [B, T, 1, width])
        let (out, _) = encoder(concatenated([token, h], axis: 2).reshaped(B * T, P + 1, width), causal: false)
        return out[0..., 0, 0...].reshaped(B, T, -1)
    }
}

/// Two linear layers with a SiLU between.
final class TimeMLP: Module, UnaryLayer {

    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear

    init(_ width: Int) {
        _linear1.wrappedValue = Linear(width, width, bias: true)
        _linear2.wrappedValue = Linear(width, width, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { linear2(silu(linear1(x))) }
}

/// The flow-matching decoder: predicts a velocity for the noisy patch from
/// the language models' state and the previous patch.
final class FlowEstimator: Module {

    let hidden: Int

    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "cond_proj") var condProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear
    @ModuleInfo(key: "time_mlp") var timeMLP: TimeMLP
    @ModuleInfo(key: "delta_time_mlp") var deltaTimeMLP: TimeMLP
    @ModuleInfo(key: "decoder") var decoder: CaramelStack

    init(_ shape: CaramelConfiguration.Stack, kvHeads: Int, eps: Float, rope: RotaryTable, featureWidth: Int) {
        hidden = shape.hiddenSize
        _inProj.wrappedValue = Linear(featureWidth, hidden, bias: true)
        _condProj.wrappedValue = Linear(featureWidth, hidden, bias: true)
        _outProj.wrappedValue = Linear(hidden, featureWidth, bias: true)
        _timeMLP.wrappedValue = TimeMLP(hidden)
        _deltaTimeMLP.wrappedValue = TimeMLP(hidden)
        _decoder.wrappedValue = CaramelStack(hidden: hidden, intermediate: shape.intermediateSize,
                                             layers: shape.numLayers, heads: shape.numHeads, kvHeads: kvHeads,
                                             headDim: shape.headDim, eps: eps, rope: rope)
        super.init()
    }

    /// The sinusoidal embedding of a time, `[1, hidden]` bfloat16.
    func sinusoid(_ value: Float) -> MLXArray {
        MLXArray(FlowSchedule.sinusoid(value, width: hidden), [1, hidden]).asType(.bfloat16)
    }

    /// One embedding per step, `[steps, 1, 1, hidden]`.
    func timeTable(_ times: [Float]) -> MLXArray {
        let delta = deltaTimeMLP(sinusoid(0))
        let rows = times.dropLast().map { timeMLP(sinusoid($0)) + delta }
        let table = stacked(rows, axis: 0).expandedDimensions(axis: 2)
        eval(table)
        return table
    }

    /// The velocity for `x` (`[B, P, feat]`), conditioned and unconditioned
    /// halves stacked on the batch axis.
    func velocity(_ x: MLXArray, mu: MLXArray, time: MLXArray, condition: MLXArray) -> MLXArray {
        let projected = inProj(x)
        let sequence = concatenated([mu, broadcast(time, to: [mu.dim(0), 1, hidden]), condition,
                                     concatenated([projected, projected], axis: 0)], axis: 1)
        let (out, _) = decoder(sequence, causal: false)
        return outProj(out[0..., (condition.dim(1) + mu.dim(1) + 1)..., 0...])
    }
}

/// The whole acoustic model, keyed as model.safetensors is (after fusing).
final class CaramelAcousticModel: Module {

    @ModuleInfo(key: "base_lm") var baseLM: CaramelStack
    @ModuleInfo(key: "residual_lm") var residualLM: CaramelStack
    @ModuleInfo(key: "feat_encoder") var featureEncoder: PatchEncoder
    @ModuleInfo(key: "estimator") var estimator: FlowEstimator
    @ModuleInfo(key: "fsq_layer") var quantizer: BottleneckQuantizer
    @ModuleInfo(key: "enc_to_lm_proj") var encoderToLM: Linear
    @ModuleInfo(key: "lm_to_dit_proj") var lmToFlow: Linear
    @ModuleInfo(key: "res_to_dit_proj") var residualToFlow: Linear
    @ModuleInfo(key: "fusion_concat_proj") var fusion: Linear
    @ModuleInfo(key: "stop_proj") var stopProj: Linear
    @ModuleInfo(key: "stop_head") var stopHead: Linear

    init(_ config: CaramelConfiguration) {
        let b = config.backbone
        let lmRope = RotaryTable(headDim: b.headDim, theta: b.ropeTheta, maxPosition: b.maxPos,
                                 originalMaxPosition: b.ropeOrigMaxPos, shortFactor: b.ropeShortFactor,
                                 longFactor: b.ropeLongFactor, length: config.maxLength)
        let localRope = RotaryTable(headDim: config.flow.headDim, theta: b.ropeTheta, maxPosition: b.maxPos,
                                    originalMaxPosition: b.ropeOrigMaxPos, shortFactor: b.ropeShortFactor,
                                    longFactor: b.ropeLongFactor, length: 64)
        _baseLM.wrappedValue = CaramelStack(hidden: b.hiddenSize, intermediate: b.intermediateSize,
                                            layers: b.numLayers, heads: b.numHeads, kvHeads: b.numKvHeads,
                                            headDim: b.headDim, eps: b.rmsEps, vocabularySize: b.vocabSize,
                                            rope: lmRope)
        _residualLM.wrappedValue = CaramelStack(hidden: b.hiddenSize, intermediate: b.intermediateSize,
                                                layers: b.residualLayers, heads: b.numHeads, kvHeads: b.numKvHeads,
                                                headDim: b.headDim, eps: b.rmsEps,
                                                rope: b.residualNoRope ? nil : lmRope)
        _featureEncoder.wrappedValue = PatchEncoder(config.encoder, kvHeads: b.numKvHeads, eps: b.rmsEps,
                                                    rope: localRope, featureWidth: config.featDim)
        _estimator.wrappedValue = FlowEstimator(config.flow, kvHeads: b.numKvHeads, eps: b.rmsEps, rope: localRope,
                                                featureWidth: config.featDim)
        _quantizer.wrappedValue = BottleneckQuantizer(dimensions: b.hiddenSize, latent: config.fsqDim,
                                                      scale: config.fsqScale)
        _encoderToLM.wrappedValue = Linear(config.encoder.hiddenSize, b.hiddenSize, bias: true)
        _lmToFlow.wrappedValue = Linear(b.hiddenSize, config.flow.hiddenSize, bias: true)
        _residualToFlow.wrappedValue = Linear(b.hiddenSize, config.flow.hiddenSize, bias: true)
        _fusion.wrappedValue = Linear(b.hiddenSize * 2, b.hiddenSize, bias: true)
        _stopProj.wrappedValue = Linear(b.hiddenSize, b.hiddenSize, bias: true)
        _stopHead.wrappedValue = Linear(b.hiddenSize, 2, bias: false)
        super.init()
    }
}
