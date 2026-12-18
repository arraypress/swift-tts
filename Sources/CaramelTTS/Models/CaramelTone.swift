//
//  CaramelTone.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  The six delivery tones Caramel-2 was trained with. Each is a fixed
//  description the model reads in brackets before the text; free-form
//  descriptions are not part of its training, so only these are offered.
//

import Foundation

/// How a line is delivered.
public enum CaramelTone: String, CaseIterable, Sendable, Codable {
    case normal
    case thinking
    case happy
    case excited
    case serious
    case shout

    /// The description put in front of the text, as the reference writes it.
    /// Empty for ``normal``, which adds nothing.
    public var prompt: String {
        switch self {
        case .normal: ""
        case .thinking: "thoughtful and warm, speaking clearly with little pauses"
        case .happy: "warm, smiling, cheerful tone"
        case .excited: "joyful, warm and animated, speaking clearly at an easy pace"
        case .serious: "serious, lower pitched, slow and restrained"
        case .shout: "shouting loudly, projecting the voice over a long distance"
        }
    }
}
