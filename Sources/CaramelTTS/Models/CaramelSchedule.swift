//
//  CaramelSchedule.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  The reference's four guidance schedules: how hard the flow decoder is
//  pushed toward the text and voice over its steps. Higher guidance holds the
//  words and voice tighter; lower is looser and more varied.
//

import Foundation

/// A guidance schedule, named as the reference names it.
public enum CaramelSchedule: String, CaseIterable, Sendable, Codable {
    /// 1.25 rising to 1.80 on a cosine ramp. The default.
    case cosine125to180 = "cosine125_180"
    /// 1.30 rising to 1.85 on a cosine ramp.
    case cosine130to185 = "cosine130_185"
    /// 1.20 rising to 1.85 in a straight line.
    case linear120to185 = "linear120_185"
    /// 1.25 throughout.
    case flat125

    /// The ramp's shape and its two ends.
    var ramp: (shape: Shape, low: Float, high: Float) {
        switch self {
        case .cosine125to180: (.cosine, 1.25, 1.80)
        case .cosine130to185: (.cosine, 1.30, 1.85)
        case .linear120to185: (.linear, 1.20, 1.85)
        case .flat125: (.flat, 1.25, 1.25)
        }
    }

    enum Shape { case cosine, linear, flat }
}
