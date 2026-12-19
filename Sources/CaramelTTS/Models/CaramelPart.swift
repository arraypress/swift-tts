//
//  CaramelPart.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// One stretch of a line the model speaks on its own, and the silence
/// written after it. A part with no text is silence alone (a line that
/// starts with a pause).
struct CaramelPart: Equatable, Sendable {

    /// What the model says; empty for silence alone.
    var text: String

    /// Seconds of silence after it.
    var silenceAfter: Double
}
