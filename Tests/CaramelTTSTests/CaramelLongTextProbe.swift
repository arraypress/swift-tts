//
//  CaramelLongTextProbe.swift
//  CaramelTTSTests
//
//  A paragraph spoken whole and in pieces, for transcribing. Opt-in:
//  CARAMEL_MODEL and CARAMEL_LONG_OUT.
//

import Foundation
import SpeechSynthesizer
import Testing
@testable import CaramelTTS

private let env = ProcessInfo.processInfo.environment

@Suite(.enabled(if: env["CARAMEL_MODEL"] != nil && env["CARAMEL_LONG_OUT"] != nil))
struct CaramelLongTextProbe {

    static let paragraph = """
        The old lighthouse stood at the end of the harbour for nearly two hundred years. Every night the keeper \
        climbed the narrow stairs, trimmed the wick, and watched the beam sweep across the water. Fishing boats \
        came home by that light, and children in the village learned to count by its flashes. When the new \
        automatic lamp arrived, the keeper stayed on anyway, because he said a machine could shine but it could \
        never worry. Nobody argued with him, and on stormy nights the whole village was glad he was there.
        """

    @Test func wholeAndInPieces() throws {
        let out = URL(fileURLWithPath: env["CARAMEL_LONG_OUT"]!)
        let pipeline = try CaramelPipeline(folder: URL(fileURLWithPath: env["CARAMEL_MODEL"]!))
        for voice in CaramelVoice.allCases {
            for seed in [UInt64(1), 2] {
                let settings = CaramelSettings(voice: voice, seed: seed, takes: 1)
                let whole = try pipeline.speakPiece(Self.paragraph, settings: settings, noise: nil, isCancelled: { false })
                try whole.0.wavData().write(to: out.appendingPathComponent("whole-\(voice.shortName)-\(seed).wav"))
                let (pieces, report) = try pipeline.speak(Self.paragraph, settings: settings)
                try pieces.wavData().write(to: out.appendingPathComponent("pieces-\(voice.shortName)-\(seed).wav"))
                print(voice, seed, "whole", whole.0.duration, "stopped", whole.2, "pieces", report.pieces, pieces.duration)
            }
        }
    }
}
