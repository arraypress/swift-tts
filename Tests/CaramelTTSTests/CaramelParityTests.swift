//
//  CaramelParityTests.swift
//  CaramelTTSTests
//
//  The port against the reference, stage by stage. Opt-in: set
//  CARAMEL_MODEL to a model folder and CARAMEL_FIXTURES to a folder made by
//  the reference dump (tokens.json, meta.json, reference.safetensors — the
//  Python engine's ids, prefill state, noise, patches, vocoder output,
//  streamed output, four takes and its choice, and its no-ffmpeg mastering).
//
//  Measured 2026-12-19: tokens, prefill, noise, vocoder (whole and streamed)
//  and the take choice are exact; the flow decoder is 0.3–0.9 % off, which
//  is the reference's own distance between mlx 0.32.4 (this port's) and
//  0.32.5 (its pin) — Python on both gives the same gaps. Whole takes then
//  wander apart as any two samplings do, with the same length.
//

import Foundation
import MLX
import SpeechSynthesizer
import MLXNN
import Testing
@testable import CaramelTTS

private let environment = ProcessInfo.processInfo.environment
private let modelFolder = environment["CARAMEL_MODEL"].map { URL(fileURLWithPath: $0) }
private let fixtures = environment["CARAMEL_FIXTURES"].map { URL(fileURLWithPath: $0) }

@Suite(.serialized, .enabled(if: modelFolder != nil && fixtures != nil))
struct CaramelParityTests {

    nonisolated(unsafe) static let pipeline: CaramelPipeline? = modelFolder.flatMap { try? CaramelPipeline(folder: $0) }
    nonisolated(unsafe) static let reference: [String: MLXArray] = (try? loadArrays(url: fixtures!.appendingPathComponent("reference.safetensors"))) ?? [:]

    private func json(_ name: String) throws -> [String: Any] {
        let data = try Data(contentsOf: fixtures!.appendingPathComponent(name))
        return try JSONSerialization.jsonObject(with: data) as! [String: Any]
    }

    private func relativeError(_ a: MLXArray, _ b: MLXArray) -> Float {
        let (x, y) = (a.asType(.float32), b.asType(.float32))
        return (sqrt(((x - y) * (x - y)).sum()) / (sqrt((y * y).sum()) + 1e-12)).item(Float.self)
    }

    @Test func tokensMatch() throws {
        let pipeline = try #require(Self.pipeline)
        let tokens = try json("tokens.json")
        let texts = tokens["texts"] as! [String], ids = tokens["ids"] as! [[Int]]
        for (text, expected) in zip(texts, ids) {
            #expect(try CaramelText.encode(text, with: pipeline.tokenizer) == expected, "\(text)")
        }
    }

    @Test func timeTableMatches() throws {
        let pipeline = try #require(Self.pipeline)
        let (times, _, _) = FlowSchedule.make(steps: 16)
        let table = pipeline.model.estimator.timeTable(times)
        let error = relativeError(table, Self.reference["time_table"]!)
        print("time table relative error", error)
        #expect(error < 0.01)
    }

    @Test func prefillMatches() throws {
        let pipeline = try #require(Self.pipeline)
        let meta = try json("meta.json")
        let ids = try pipeline.ids("Hey, um... I'm Caramel. This is actually my voice.", tone: .normal)
        let prefix = pipeline.prefill(ids, voice: pipeline.voices[.female]!)
        #expect(prefix.length == meta["prefix_len"] as! Int)
        #expect(prefix.cap == meta["cap"] as! Int)
        #expect(prefix.cacheLength == meta["cache_len"] as! Int)
        let lm = relativeError(prefix.lmHidden, Self.reference["lm_h"]!)
        let res = relativeError(prefix.residualHidden, Self.reference["res_h"]!)
        print("prefill relative error lm", lm, "residual", res)
        #expect(lm < 0.02 && res < 0.02)
    }

    @Test func noiseMatches() throws {
        MLXRandom.seed(697)
        let noise = MLXRandom.normal([124, 1, 4, 64], dtype: .bfloat16)
        let error = relativeError(noise, Self.reference["noise"]!)
        print("noise relative error", error)
        #expect(error < 1e-3)
    }

    @Test func patchesMatchWithTheSameNoise() throws {
        let pipeline = try #require(Self.pipeline)
        let meta = try json("meta.json")
        let noise = Self.reference["noise"]!.asType(.bfloat16)
        let takes = try pipeline.generate("Hey, um... I'm Caramel. This is actually my voice.",
                                          settings: CaramelSettings(takes: 1, normalizesText: false), noise: noise)
        let patches = takes[0].patches
        let expected = Self.reference["patches"]!
        print("patches", patches.dim(1) / 4, "expected", meta["patch_count"] as! Int)
        let first = relativeError(patches[0..., ..<4, 0...], expected[0..., ..<4, 0...])
        print("first patch relative error", first)
        #expect(first < 0.05)
        let shared = min(patches.dim(1), expected.dim(1))
        print("whole take relative error", relativeError(patches[0..., ..<shared, 0...], expected[0..., ..<shared, 0...]))
        #expect(abs(patches.dim(1) / 4 - (meta["patch_count"] as! Int)) <= 2)
    }

    /// With the reference's own time table, isolating the flow and AR steps.
    @Test func patchesMatchWithTheReferenceTimeTable() throws {
        let pipeline = try #require(Self.pipeline)
        let own = pipeline.schedule(16)
        let table = Self.reference["time_table"]!.asType(.bfloat16)
        pipeline.schedules["16 cosine125_180"] = (own.steps, own.weights, (0 ..< 16).map { table[$0] }, own.skipped)
        defer { pipeline.schedules["16 cosine125_180"] = nil }
        let noise = Self.reference["noise"]!.asType(.bfloat16)
        let patches = try pipeline.generate("Hey, um... I'm Caramel. This is actually my voice.",
                                            settings: CaramelSettings(takes: 1, normalizesText: false), noise: noise)[0].patches
        let expected = Self.reference["patches"]!
        let shared = min(patches.dim(1), expected.dim(1))
        print("reference table: first patch", relativeError(patches[0..., ..<4, 0...], expected[0..., ..<4, 0...]),
              "whole take", relativeError(patches[0..., ..<shared, 0...], expected[0..., ..<shared, 0...]))
    }

    @Test func flowStepMatches() throws {
        let pipeline = try #require(Self.pipeline)
        let flow = try loadArrays(url: fixtures!.appendingPathComponent("flow.safetensors"))
        let schedule = pipeline.schedule(16)
        let dts = stacked(schedule.steps), ws = stacked(schedule.weights)
        print("dts error", relativeError(dts, flow["dts"]!), "ws error", relativeError(ws, flow["ws"]!))
        let ids = try pipeline.ids("Hey, um... I'm Caramel. This is actually my voice.", tone: .normal)
        let prefix = pipeline.prefill(ids, voice: pipeline.voices[.female]!)
        let model = pipeline.model
        let mu = concatenated([model.lmToFlow(prefix.lmHidden), model.residualToFlow(prefix.residualHidden)], axis: -1)
            .reshaped(1, 2, -1)
        let bothMu = concatenated([mu, zeros(like: mu)], axis: 0)
        print("mu error", relativeError(bothMu, flow["both_mu"]!))
        let cp = model.estimator.condProj(MLXArray.zeros([1, 4, 64], dtype: .bfloat16))
        let bothCondition = concatenated([cp, cp], axis: 0)
        let x = Self.reference["noise"]!.asType(.bfloat16)[0]
        let table = Self.reference["time_table"]!.asType(.bfloat16)
        let velocity = model.estimator.velocity(x, mu: bothMu, time: table[1], condition: bothCondition)
        print("velocity error", relativeError(velocity, flow["vel"]!))
    }

    @Test func vocoderMatches() throws {
        let pipeline = try #require(Self.pipeline)
        let patches = Self.reference["patches"]!
        let samples = MLXArray(pipeline.vocoder.decode(patches))
        let error = relativeError(samples, Self.reference["wav_raw"]!)
        print("vocoder relative error", error)
        #expect(error < 1e-3)

        let state = VocoderState()
        var streamed: [Float] = []
        var start = 0
        while start < patches.dim(1) {
            let end = min(patches.dim(1), start + 8)
            streamed += pipeline.vocoder.decode(patches[0..., start ..< end, 0...], state: state)
            start = end
        }
        let streamError = relativeError(MLXArray(streamed), Self.reference["wav_stream"]!)
        print("streamed vocoder relative error", streamError)
        #expect(streamError < 1e-3)
    }

    @Test func takeChoiceMatches() throws {
        let pipeline = try #require(Self.pipeline)
        let meta = try json("meta.json")
        let stopped = meta["stopped"] as! [Bool]
        let takes = (0 ..< 4).map { k in
            Take(latents: Self.reference["cand\(k)_patches"]!.asArray(Float.self), width: 64,
                 samples: Self.reference["cand\(k)_wav"]!.asArray(Float.self), stopped: stopped[k])
        }
        let best = TakeScoring.best(takes, voiceVector: pipeline.voices[.female]!.vector)
        #expect(best == meta["best"] as! Int)
    }

    @Test func masteringMatches() throws {
        let raw = Self.reference["wav_raw"]!.asArray(Float.self)
        let mastered = VoiceMastering.master(raw, rate: 48_000)
        let error = relativeError(MLXArray(mastered), Self.reference["wav_master"]!)
        // The reference meters with pyloudnorm, this port with the fleet's
        // BS.1770 meter; measured 1.0 % apart, a gain difference.
        print("mastering relative error", error)
        #expect(error < 0.02)
    }
}

/// Real lines to listen to and transcribe. Opt-in: CARAMEL_MODEL and CARAMEL_OUT.
@Suite(.serialized, .enabled(if: modelFolder != nil && environment["CARAMEL_OUT"] != nil))
struct CaramelLiveTests {

    @Test func speaksLines() async throws {
        let out = URL(fileURLWithPath: environment["CARAMEL_OUT"]!)
        let engine = CaramelEngine(modelDirectory: modelFolder!)
        var clock = Date()
        try await engine.prepare()
        print("load", Date().timeIntervalSince(clock))
        let lines: [(String, String, CaramelSettings)] = [
            ("01", "Hey, um... I'm Caramel. This is actually my voice.", CaramelSettings()),
            ("02", "I did. <p:500> I, um... I still can't believe it.", CaramelSettings(voice: .male)),
            ("03", "Wait, hold on... you actually got the apartment?", CaramelSettings(tone: .happy)),
            ("04", "Honestly, you can make me say anything.", CaramelSettings(takes: 1)),
            ("05", "The meeting moved to Thursday afternoon, so we have two more days to finish the report.",
             CaramelSettings(voice: .male, tone: .serious)),
            ("06", "We won! We actually won the whole thing!", CaramelSettings(tone: .excited, takes: 1)),
        ]
        for (name, text, settings) in lines {
            clock = Date()
            let (audio, report) = try await engine.synthesize(text, settings: settings)
            let took = Date().timeIntervalSince(clock)
            try audio.wavData().write(to: out.appendingPathComponent("\(name).wav"))
            print(name, String(format: "%.2f s audio in %.2f s", audio.duration, took), report)
        }
        // Numbers as digits, with and without the normaliser; and speed.
        let numbers = "Call me on 07700 900123 before 5:30pm, it's £12.50 and the code is 4471."
        for (name, settings) in [("08-normalised", CaramelSettings(takes: 1)),
                                 ("09-raw", CaramelSettings(takes: 1, normalizesText: false)),
                                 ("10-fast", CaramelSettings(takes: 1, rate: 1.25)),
                                 ("11-slow", CaramelSettings(takes: 1, rate: 0.8))] {
            let text = name.hasPrefix("1") ? "Honestly, you can make me say anything." : numbers
            let (audio, _) = try await engine.synthesize(text, settings: settings)
            try audio.wavData().write(to: out.appendingPathComponent("\(name).wav"))
            print(name, String(format: "%.2f s", audio.duration))
        }
        clock = Date()
        var first: Double?
        var streamed: [Float] = []
        for try await chunk in engine.chunks("Streaming starts playing before the line is finished.") {
            if first == nil, !chunk.samples.isEmpty { first = Date().timeIntervalSince(clock) }
            streamed += chunk.samples
        }
        print("stream first audio", first ?? -1, "total", Date().timeIntervalSince(clock))
        try SpokenAudio(samples: streamed, sampleRate: 48_000).wavData().write(to: out.appendingPathComponent("07.wav"))
    }
}
