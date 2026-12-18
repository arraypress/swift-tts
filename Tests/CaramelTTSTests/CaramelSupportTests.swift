//
//  CaramelSupportTests.swift
//  CaramelTTSTests
//
//  The pure parts against values from the reference (caramel.py, numpy,
//  scipy), no model needed.
//

import Foundation
import MLX
import Testing
@testable import CaramelTTS

struct CaramelSupportTests {

    @Test func scheduleMatchesTheReference() {
        let (times, weights, skipped) = FlowSchedule.make(steps: 16)
        #expect(skipped == 1)
        #expect(times.count == 17 && weights.count == 16)
        #expect(times.first == 1 && abs(times.last!) < 1e-6)
        // _guidance_schedule(16): w[0] = 0, then 1.25 … 1.80 on a cosine ramp.
        #expect(weights[0] == 0)
        #expect(abs(weights[1] - 1.25) < 1e-6 && abs(weights[15] - 1.80) < 1e-6)
        #expect(abs(times[1] - 0.97301716) < 1e-6)   // the reference's t[1]
    }

    @Test func pauseMarkersAreCutOut() {
        #expect(CaramelText.pieces("I did. <p:500> I, um...") == ["I did. ", "<p:500>", " I, um..."])
        #expect(CaramelText.pieces("a<p:900>") == ["a", "<p:900>", ""])
        #expect(CaramelText.pieces("<p:200><p:200>x") == ["", "<p:200>", "", "<p:200>", "x"])
        #expect(CaramelText.collapse("  a \n\t b  ") == "a b")
    }

    @Test func toneGoesFirstInBrackets() {
        #expect(CaramelText.prompt("Wait.", tone: .happy) == "(warm, smiling, cheerful tone)Wait.")
        #expect(CaramelText.prompt("Wait.", tone: .normal) == "Wait.")
    }

    @Test func normalisingKeepsPausesAndHesitations() {
        let out = CaramelText.normalize("I paid $12.50 <p:500> um... on 3 May.")
        #expect(out.contains("<p:500>"))
        #expect(!out.contains("12") && out.contains("twelve"))
        #expect(out.contains("um..."))
    }

    @Test func schedulesFollowTheirRamps() {
        #expect(FlowSchedule.make(steps: 16, schedule: .flat125).weights.dropFirst().allSatisfy { $0 == 1.25 })
        let linear = FlowSchedule.make(steps: 16, schedule: .linear120to185).weights
        #expect(abs(linear[1] - 1.20) < 1e-6 && abs(linear[15] - 1.85) < 1e-6)
        #expect(abs(linear[8] - (1.20 + 0.65 * 7 / 14)) < 1e-5)
    }

    @Test func longTextIsCutAtSentences() {
        let long = String(repeating: "This is one sentence of a longer reply. ", count: 30)
        let pieces = CaramelText.pieces(long, normalizes: false)
        #expect(pieces.count > 1 && pieces.allSatisfy { $0.count <= CaramelText.pieceCharacters })
        #expect(pieces.allSatisfy { $0.hasSuffix(".") })
        let short = CaramelText.pieces("Short. <p:500> Line.", normalizes: true)
        #expect(short == ["Short. <p:500> Line."])
    }

    @Test func voicesByShortName() {
        #expect(CaramelVoice(named: "Male") == .male)
        #expect(CaramelVoice(named: "caramel-2-female") == .female)
        #expect(CaramelVoice(named: "alto") == nil)
    }

    @Test func weightsAreFused() throws {
        let fused = try WeightFusion.fuse([
            "feat_decoder.estimator.decoder.layers.0.self_attn.q_proj.weight": .init([1, 2] as [Float], [1, 2]),
            "feat_decoder.estimator.decoder.layers.0.self_attn.k_proj.weight": .init([3, 4] as [Float], [1, 2]),
            "feat_decoder.estimator.decoder.layers.0.self_attn.v_proj.weight": .init([5, 6] as [Float], [1, 2]),
            "base_lm.layers.0.mlp.gate_proj.weight": .init([1] as [Float], [1, 1]),
            "base_lm.layers.0.mlp.up_proj.weight": .init([2] as [Float], [1, 1]),
            "stop_head.weight": .init([7] as [Float], [1, 1]),
        ])
        #expect(Set(fused.keys) == ["estimator.decoder.layers.0.self_attn.qkv_proj.weight",
                                    "base_lm.layers.0.mlp.gate_up_proj.weight", "stop_head.weight"])
        #expect(fused["estimator.decoder.layers.0.self_attn.qkv_proj.weight"]!.shape == [3, 2])
    }

    @Test func percentileIsNumpyLinear() {
        #expect(SignalMath.percentile([1, 2, 3, 4], 50) == 2.5)
        #expect(abs(SignalMath.percentile([5, 1, 3], 90) - 4.6) < 1e-12)
    }

    @Test func minimumFilterWindowMatchesScipy() {
        // minimum_filter1d(impulse at 50, 45, origin=10): outputs 38…82 see it.
        var x = [Double](repeating: 0, count: 100)
        x[50] = -1
        let out = SignalMath.minimum(x, before: 32, after: 12)
        let hit = out.indices.filter { out[$0] == -1 }
        #expect(hit.first == 38 && hit.last == 82)
    }

    @Test func gaussianFilterKeepsAConstant() {
        let out = SignalMath.gaussian([Double](repeating: 2, count: 30), sigma: 4, truncate: 2.5)
        #expect(out.allSatisfy { abs($0 - 2) < 1e-12 })
    }

    @Test func masteringReachesItsTarget() {
        // Two seconds of a 220 Hz tone at −30 dBFS come out near −16 LUFS, under the ceiling.
        let tone = (0 ..< 96_000).map { Float(0.0316 * sin(2 * Double.pi * 220 * Double($0) / 48_000)) }
        let out = VoiceMastering.master(tone, rate: 48_000)
        let loudness = VoiceMastering.loudness(out.map(Double.init), rate: 48_000)!
        #expect(abs(loudness - VoiceMastering.targetLUFS) < 0.1)
        #expect(out.map(abs).max()! <= Float(VoiceMastering.ceiling) + 1e-6)
    }
}
