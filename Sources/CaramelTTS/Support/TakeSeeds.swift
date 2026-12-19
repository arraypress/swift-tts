//
//  TakeSeeds.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  The seed of each take. The reference seeds take k with seed + k, so
//  neighbouring seeds share most of their takes: with four takes, seeds 1, 2
//  and 3 drew from 1–4, 2–5 and 3–6 and often kept the same one (measured:
//  byte-identical audio for different seeds). The first take keeps the seed
//  itself, so one take still matches the reference; the others are mixed
//  from the seed and the take (SplitMix64), so no two seeds share them.
//

import Foundation

enum TakeSeeds {

    static func seed(_ seed: UInt64, take: Int) -> UInt64 {
        guard take > 0 else { return seed }
        var z = seed &+ UInt64(take) &* 0x9E37_79B9_7F4A_7C15
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
