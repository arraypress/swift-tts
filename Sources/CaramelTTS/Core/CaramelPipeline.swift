//
//  CaramelPipeline.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  Generation, step for step as the reference's CaramelEngine does it:
//
//  1. Prefill: the voice's stored attention state, then the tone and the
//     text, through the language model and the residual model.
//  2. Each 160 ms patch: the flow decoder runs from noise over the schedule
//     with guidance (conditioned and unconditioned halves in one batch);
//     the patch goes back through the patch encoder into both models, one
//     position at a time into fixed-size caches; the stop head decides
//     whether to go on.
//  3. Several takes run side by side, each from its own seed; once half have
//     stopped, the rest get 35 % more than their median length. The vocoder
//     turns each into audio and the cleanest is kept and mastered.
//

import Foundation
import MLX
import MLXNN
import SpeechSynthesizer
import Tokenizers

/// A voice's stored prompt state: one key and value array per layer.
struct VoicePrompt {
    let baseKeys: [MLXArray], baseValues: [MLXArray]
    let residualKeys: [MLXArray], residualValues: [MLXArray]
    /// The voice's average latent, for take scoring.
    let vector: [Float]
    var length: Int { baseKeys[0].dim(2) }
}

/// Unchecked: one pipeline lives inside one ``CaramelEngine`` actor, which
/// is the only caller; MLX's `compile` asks for a sendable closure.
final class CaramelPipeline: @unchecked Sendable {

    let configuration: CaramelConfiguration
    let model: CaramelAcousticModel
    let vocoder: CaramelVocoder
    let tokenizer: any Tokenizer
    let voices: [CaramelVoice: VoicePrompt]

    var schedules: [String: (steps: [MLXArray], weights: [MLXArray], times: [MLXArray], skipped: Int)] = [:]

    var sampleRate: Double { Double(configuration.sampleRate) }

    // MARK: - Loading

    init(folder: URL) throws {
        let configuration = try CaramelConfiguration.load(from: folder)
        self.configuration = configuration
        tokenizer = try CaramelText.tokenizer(in: folder)

        let model = CaramelAcousticModel(configuration)
        let raw: [String: MLXArray]
        do { raw = try loadArrays(url: folder.appendingPathComponent("model.safetensors")) } catch {
            throw CaramelError.modelMissing("model.safetensors is unreadable: \(error)")
        }
        do {
            try model.update(parameters: ModuleParameters.unflattened(try WeightFusion.fuse(raw)), verify: .all)
        } catch let error as CaramelError {
            throw error
        } catch {
            throw CaramelError.unsupportedModel("the weights do not fit the network: \(error)")
        }
        eval(model.parameters())
        self.model = model

        vocoder = try CaramelVocoder(url: folder.appendingPathComponent("vocoder.safetensors"),
                                     rates: configuration.vocoderRates)
        voices = try Self.loadVoices(folder.appendingPathComponent("voices.safetensors"))
    }

    private static func loadVoices(_ url: URL) throws(CaramelError) -> [CaramelVoice: VoicePrompt] {
        let raw: [String: MLXArray]
        do { raw = try loadArrays(url: url) } catch { throw .modelMissing("voices.safetensors is unreadable: \(error)") }
        var voices: [CaramelVoice: VoicePrompt] = [:]
        for voice in CaramelVoice.allCases {
            let id = voice.rawValue
            guard let bk = raw["\(id).bk"], let bv = raw["\(id).bv"], let rk = raw["\(id).rk"], let rv = raw["\(id).rv"],
                  let vector = raw["\(id).vec"] else { continue }
            func layers(_ x: MLXArray) -> [MLXArray] { (0 ..< x.dim(0)).map { x[$0].asType(.bfloat16) } }
            voices[voice] = VoicePrompt(baseKeys: layers(bk), baseValues: layers(bv), residualKeys: layers(rk),
                                        residualValues: layers(rv), vector: vector.asType(.float32).asArray(Float.self))
        }
        guard voices.count == CaramelVoice.allCases.count else { throw .unsupportedModel("voices.safetensors lacks a voice") }
        return voices
    }

    func schedule(_ steps: Int, _ shape: CaramelSchedule = .cosine125to180)
        -> (steps: [MLXArray], weights: [MLXArray], times: [MLXArray], skipped: Int) {
        let key = "\(steps) \(shape.rawValue)"
        if let cached = schedules[key] { return cached }
        let (times, weights, skipped) = FlowSchedule.make(steps: steps, schedule: shape)
        let deltas = (0 ..< steps).map { MLXArray(times[$0] - times[$0 + 1]) }
        let table = model.estimator.timeTable(times)
        let entry = (deltas, weights.map { MLXArray($0) }, (0 ..< steps).map { table[$0] }, skipped)
        schedules[key] = entry
        return entry
    }

    // MARK: - Prefill

    struct Prefix {
        var lmHidden: MLXArray
        var residualHidden: MLXArray
        var caches: [MLXArray]
        let length: Int
        let cap: Int
        let cacheLength: Int
    }

    /// The token ids for a line: tone, text, then the start-of-audio id.
    func ids(_ text: String, tone: CaramelTone, normalizes: Bool = false) throws(CaramelError) -> [Int] {
        let line = normalizes ? CaramelText.normalize(text) : text
        return try CaramelText.encode(CaramelText.prompt(line, tone: tone), with: tokenizer) + [CaramelText.audioStartID]
    }

    func prefill(_ ids: [Int], voice: VoicePrompt) -> Prefix {
        let prefixLength = voice.length + ids.count
        var cap = min(4096, 6 * (ids.count - 1) + 10)
        var cacheLength = 512
        while cacheLength < prefixLength + cap + 4 { cacheLength *= 2 }
        cacheLength = min(cacheLength, configuration.maxLength)
        cap = min(cap, max(1, cacheLength - prefixLength - 1))

        let tokens = MLXArray(ids.map(Int32.init)).reshaped(1, -1)
        let embedded = model.baseLM.embedTokens!(tokens)
        let (encoded, baseKVs) = model.baseLM(embedded, causal: true, past: (voice.baseKeys, voice.baseValues),
                                              offset: voice.length)
        let residualIn = model.fusion(concatenated([encoded, zeros(like: encoded)], axis: -1))
        let (residual, residualKVs) = model.residualLM(residualIn, causal: true,
                                                        past: (voice.residualKeys, voice.residualValues),
                                                        offset: voice.length)
        let pad = cacheLength - prefixLength
        func grow(_ x: MLXArray) -> MLXArray { padded(x, widths: [0, 0, .init((0, pad)), 0]) }
        let caches = baseKVs.map { grow($0.0) } + baseKVs.map { grow($0.1) }
            + residualKVs.map { grow($0.0) } + residualKVs.map { grow($0.1) }
        return Prefix(lmHidden: encoded[0..., -1, 0...], residualHidden: residual[0..., -1, 0...], caches: caches,
                      length: prefixLength, cap: cap, cacheLength: cacheLength)
    }

    // MARK: - Steps

    /// One flow step with guidance.
    private func flowStep(_ x: MLXArray, mu: MLXArray, time: MLXArray, condition: MLXArray, weight: MLXArray,
                          delta: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let velocity = model.estimator.velocity(x, mu: mu, time: time, condition: condition)
        let positive = velocity[..<b], negative = velocity[b...]
        let pf = positive.asType(.float32).reshaped(b, -1), nf = negative.asType(.float32).reshaped(b, -1)
        let projection = (pf * nf).sum(axis: 1, keepDims: true) / ((nf * nf).sum(axis: 1, keepDims: true) + 1e-8)
        let base = negative * projection.reshaped(b, 1, 1).asType(positive.dtype)
        let guided = base + (weight * (positive - base).asType(.float32)).asType(positive.dtype)
        return x - delta.asType(x.dtype) * guided
    }

    /// One autoregressive step over `[lmHidden, patch, position] + caches`:
    /// the stop decision for the state so far, then the patch fed back through
    /// both models. Returns `[stop, lmHidden, residualHidden] + caches`.
    private func autoregressiveStep(_ inputs: [MLXArray]) -> [MLXArray] {
        let (lmHidden, patch, position) = (inputs[0], inputs[1], inputs[2])
        let c = Array(inputs[3...])
        let layers = model.baseLM.layers.count, residualLayers = model.residualLM.layers.count
        let stop = argMax(model.stopHead(silu(model.stopProj(lmHidden))), axis: -1)
        let embedded = model.encoderToLM(model.featureEncoder(patch.expandedDimensions(axis: 1)))
        let index = MLXArray(0 ..< Int32(c[0].dim(2)))
        let mask = which(index .<= position, MLXArray(Float(0)).asType(.bfloat16),
                         MLXArray(Float(-1e9)).asType(.bfloat16)).reshaped(1, 1, 1, -1)
        let (lm, bk, bv) = model.baseLM.step(embedded, keys: Array(c[0 ..< layers]),
                                             values: Array(c[layers ..< 2 * layers]), position: position, mask: mask)
        let quantized = model.quantizer(lm)
        let residualIn = model.fusion(concatenated([quantized, embedded], axis: -1))
        let r0 = 2 * layers
        let (residual, rk, rv) = model.residualLM.step(
            residualIn, keys: Array(c[r0 ..< r0 + residualLayers]),
            values: Array(c[(r0 + residualLayers) ..< (r0 + 2 * residualLayers)]), position: position, mask: mask)
        return [stop, quantized[0..., 0, 0...], residual[0..., 0, 0...]] + bk + bv + rk + rv
    }

    /// The two steps, compiled as the reference compiles them: fused kernels
    /// keep elementwise chains in float32 between bfloat16 loads and stores,
    /// which is both faster and closer to its numbers. MLX retraces on a new
    /// shape (another take count or cache length) by itself.
    private lazy var compiledFlowStep: ([MLXArray]) -> [MLXArray] = compile { [unowned self] a in
        [self.flowStep(a[0], mu: a[1], time: a[2], condition: a[3], weight: a[4], delta: a[5])]
    }

    private lazy var compiledAutoregressiveStep: ([MLXArray]) -> [MLXArray] = compile { [unowned self] a in
        self.autoregressiveStep(a)
    }

    /// Generates `takes` side by side, calling `patchReady` with each step's
    /// patches `[takes, P, feat]`; returns each take's patches and whether it stopped.
    func generate(_ text: String, settings: CaramelSettings, noise injected: MLXArray? = nil,
                  isCancelled: () -> Bool = { false },
                  patchReady: (MLXArray) throws -> Void = { _ in }) throws -> [(patches: MLXArray, stopped: Bool)] {
        guard settings.steps >= 2 else { throw CaramelError.invalidSettings("steps must be at least 2") }
        guard let voice = voices[settings.voice] else { throw CaramelError.unsupportedModel("no voice \(settings.voice)") }
        let b = settings.takes
        let ids = try ids(text, tone: settings.tone, normalizes: settings.normalizesText)
        var prefix = prefill(ids, voice: voice)
        guard prefix.length + 4 < configuration.maxLength else {
            throw CaramelError.invalidText("the line is too long for one pass; split it into sentences")
        }
        if b > 1 {
            prefix.lmHidden = repeated(prefix.lmHidden, count: b, axis: 0)
            prefix.residualHidden = repeated(prefix.residualHidden, count: b, axis: 0)
            prefix.caches = prefix.caches.map { repeated($0, count: b, axis: 0) }
        }
        let (patch, width) = (configuration.patchSize, configuration.featDim)
        var condition = MLXArray.zeros([b, patch, width], dtype: .bfloat16)
        let noise = injected ?? concatenated((0 ..< b).map { k in
            MLXRandom.seed(TakeSeeds.seed(settings.seed, take: k))
            return MLXRandom.normal([prefix.cap, 1, patch, width], dtype: .bfloat16)
        }, axis: 1)
        let schedule = schedule(settings.steps, settings.schedule)
        eval([prefix.lmHidden, prefix.residualHidden, condition, noise] + prefix.caches)

        var sequences = [[MLXArray]](repeating: [], count: b)
        var done = [Bool](repeating: false, count: b)
        var finished: [Int] = []
        var runawayCap = prefix.cap
        for i in 0 ..< prefix.cap {
            if isCancelled() { throw CancellationError() }
            let mu = concatenated([model.lmToFlow(prefix.lmHidden), model.residualToFlow(prefix.residualHidden)],
                                  axis: -1).reshaped(b, 2, -1)
            let bothMu = concatenated([mu, zeros(like: mu)], axis: 0)
            let projected = model.estimator.condProj(condition)
            let bothCondition = concatenated([projected, projected], axis: 0)
            var x = noise[i]
            for j in schedule.skipped ..< settings.steps {
                x = compiledFlowStep([x, bothMu, schedule.times[j], bothCondition, schedule.weights[j],
                                      schedule.steps[j]])[0]
            }
            let out = compiledAutoregressiveStep([prefix.lmHidden, x, MLXArray(Int32(prefix.length + i))]
                                                 + prefix.caches)
            let stop = out[0]
            prefix.lmHidden = out[1]
            prefix.residualHidden = out[2]
            prefix.caches = Array(out[3...])
            condition = x
            eval([stop, x, prefix.lmHidden, prefix.residualHidden] + prefix.caches)
            try patchReady(x)

            let stops = stop.asArray(Int32.self)
            for k in 0 ..< b where !done[k] {
                sequences[k].append(x[k ..< k + 1])
                if i > 2 && stops[k] == 1 {
                    done[k] = true
                    finished.append(i + 1)
                }
            }
            if done.allSatisfy({ $0 }) { break }
            if finished.count >= (b + 1) / 2 {
                runawayCap = min(prefix.cap, Int(SignalMath.percentile(finished.map(Double.init), 50) * 1.35) + 4)
            }
            if i + 1 >= runawayCap { break }
        }
        return (0 ..< b).map { (concatenated(sequences[$0], axis: 1), done[$0]) }
    }

    // MARK: - Whole lines

    /// Spoken text, part by part: every take decoded, the cleanest kept and
    /// mastered, parts joined with the silence written between them (the
    /// model's own near-silence at each join trimmed first).
    func speak(_ text: String, settings: CaramelSettings, noise: MLXArray? = nil,
               isCancelled: () -> Bool = { false }) throws -> (SpokenAudio, CaramelReport) {
        let parts = CaramelText.parts(text, normalizes: settings.normalizesText)
        guard parts.contains(where: { !$0.text.isEmpty }) else { throw CaramelError.invalidText("there is no text") }
        var piece = settings
        piece.normalizesText = false
        var samples: [Float] = []
        var chosen: [Int] = []
        var (stopped, patches) = (true, 0)
        for (index, part) in parts.enumerated() {
            if !part.text.isEmpty {
                let (audio, take, didStop, count) = try speakPiece(part.text, settings: piece, noise: noise,
                                                                   isCancelled: isCancelled)
                samples += EdgeSilence.trimmed(audio.samples, rate: audio.sampleRate, leading: index > 0,
                                               trailing: part.silenceAfter > 0)
                chosen.append(take)
                stopped = stopped && didStop
                patches += count
            }
            samples += [Float](repeating: 0, count: Int(part.silenceAfter * sampleRate))
        }
        return (SpokenAudio(samples: samples, sampleRate: sampleRate),
                CaramelReport(takes: settings.takes, pieces: chosen.count, chosenTakes: chosen, stopped: stopped,
                              patches: patches))
    }

    func speakPiece(_ text: String, settings: CaramelSettings, noise: MLXArray?,
                            isCancelled: () -> Bool) throws -> (SpokenAudio, Int, Bool, Int) {
        let takes = try generate(text, settings: settings, noise: noise, isCancelled: isCancelled)
        let decoded = takes.map { take in
            Take(latents: take.patches.asType(.float32).asArray(Float.self), width: configuration.featDim,
                 samples: vocoder.decode(take.patches), stopped: take.stopped)
        }
        let best = TakeScoring.best(decoded, voiceVector: voices[settings.voice]?.vector ?? [],
                                    rate: configuration.sampleRate)
        var audio = SpokenAudio(samples: VoiceMastering.master(decoded[best].samples, rate: sampleRate),
                                sampleRate: sampleRate)
        if settings.rate != 1 {
            guard let stretched = audio.timeStretched(rate: settings.rate) else {
                throw CaramelError.invalidSettings("the audio could not be stretched to rate \(settings.rate)")
            }
            audio = stretched
        }
        Memory.clearCache()
        return (audio, best, takes[best].stopped, takes[best].patches.dim(1) / configuration.patchSize)
    }

    /// One take per part, decoded every two patches (320 ms) as it is
    /// generated, with the written silence between parts. Unmastered —
    /// mastering needs the whole part — untrimmed, and at the model's own speed.
    func stream(_ text: String, settings: CaramelSettings, isCancelled: () -> Bool,
                emit: ([Float]) throws -> Void) throws -> CaramelReport {
        let parts = CaramelText.parts(text, normalizes: settings.normalizesText)
        guard parts.contains(where: { !$0.text.isEmpty }) else { throw CaramelError.invalidText("there is no text") }
        var single = settings
        single.takes = 1
        single.normalizesText = false
        var (stopped, patches, spoken) = (true, 0, 0)
        for part in parts {
            if !part.text.isEmpty {
                spoken += 1
                let state = VocoderState()
                var pending: [MLXArray] = []
                let takes = try generate(part.text, settings: single, isCancelled: isCancelled) { patch in
                    pending.append(patch)
                    if pending.count == 2 {
                        try emit(vocoder.decode(concatenated(pending, axis: 1), state: state))
                        pending.removeAll()
                    }
                }
                if !pending.isEmpty { try emit(vocoder.decode(concatenated(pending, axis: 1), state: state)) }
                stopped = stopped && takes[0].stopped
                patches += takes[0].patches.dim(1) / configuration.patchSize
                Memory.clearCache()
            }
            if part.silenceAfter > 0 { try emit([Float](repeating: 0, count: Int(part.silenceAfter * sampleRate))) }
        }
        return CaramelReport(takes: 1, pieces: spoken, chosenTakes: [Int](repeating: 0, count: spoken),
                             stopped: stopped, patches: patches)
    }
}
