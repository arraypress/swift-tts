//
//  CaramelError.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// Caramel-2's failures.
public enum CaramelError: Error, Sendable, Equatable, LocalizedError {

    /// A model file is missing from the folder.
    case modelMissing(String)

    /// The folder holds something this port does not understand.
    case unsupportedModel(String)

    /// The text cannot be spoken (empty, or too long for one pass).
    case invalidText(String)

    /// A setting is out of range.
    case invalidSettings(String)

    public var errorDescription: String? {
        switch self {
        case .modelMissing(let detail): "Caramel-2's model is incomplete: \(detail)"
        case .unsupportedModel(let detail): "Caramel-2 cannot load this model: \(detail)"
        case .invalidText(let detail): "Caramel-2 cannot speak this text: \(detail)"
        case .invalidSettings(let detail): "Caramel-2: \(detail)"
        }
    }
}
