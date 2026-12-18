//
//  CaramelVoice.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  Caramel-2's two English voices. Each is stored as the language model's
//  attention state after a reference prompt (voices.safetensors), so a voice
//  costs nothing to switch and cannot be cloned from a new clip.
//

import Foundation
import SpeechSynthesizer

/// One of the two built-in voices.
public enum CaramelVoice: String, CaseIterable, Sendable, Codable {
    case female = "caramel-2-female"
    case male = "caramel-2-male"

    /// The voice used when none is named.
    public static let standard: CaramelVoice = .female

    /// A voice by its id (`caramel-2-male`) or short name (`male`), any case.
    public init?(named name: String) {
        let key = name.lowercased()
        guard let found = Self.allCases.first(where: { $0.rawValue == key || $0.shortName == key }) else { return nil }
        self = found
    }

    /// `female` or `male`.
    public var shortName: String { rawValue.replacingOccurrences(of: "caramel-2-", with: "") }

    /// The voice as the shared ``TTSVoice`` type.
    public var ttsVoice: TTSVoice {
        TTSVoice(id: rawValue, name: shortName.capitalized, language: "en-US", model: .caramel)
    }
}
