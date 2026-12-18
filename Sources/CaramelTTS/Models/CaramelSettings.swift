//
//  CaramelSettings.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// How one line is generated.
public struct CaramelSettings: Sendable, Equatable {

    /// The speaker.
    public var voice: CaramelVoice

    /// The delivery.
    public var tone: CaramelTone

    /// The take: the same seed and text give the same audio. Takes after the
    /// first use `seed + 1`, `seed + 2`… as the reference does.
    public var seed: UInt64

    /// Takes generated side by side, of which the cleanest is kept (1–4).
    /// One take is about twice as fast as four.
    public var takes: Int

    /// Flow-matching steps per patch (2 or more; 16 by default, 10 is faster).
    public var steps: Int

    /// The guidance schedule.
    public var schedule: CaramelSchedule

    /// Speed: 2 is twice as fast, at the same pitch (0.25–4). The model has
    /// no speed control of its own; this stretches the finished audio.
    public var rate: Double

    /// Whether numbers, dates, money and abbreviations are written out as
    /// words first (``SpokenText``). The reference asks for numbers as words:
    /// read as digits it gets about one in ten wrong. Pause markers are kept.
    public var normalizesText: Bool

    /// The reference's default seed.
    public static let standardSeed: UInt64 = 697

    public init(voice: CaramelVoice = .standard, tone: CaramelTone = .normal, seed: UInt64 = standardSeed,
                takes: Int = 4, steps: Int = 16, schedule: CaramelSchedule = .cosine125to180, rate: Double = 1,
                normalizesText: Bool = true) {
        self.voice = voice
        self.tone = tone
        self.seed = seed
        self.takes = min(4, max(1, takes))
        self.steps = steps
        self.schedule = schedule
        self.rate = min(4, max(0.25, rate))
        self.normalizesText = normalizesText
    }
}

/// What a generation cost and chose.
public struct CaramelReport: Sendable, Equatable {

    /// Takes generated for each piece.
    public let takes: Int

    /// The pieces the text was spoken in: long text is cut at sentence ends,
    /// since the model makes most of its mistakes on long replies.
    public let pieces: Int

    /// The take kept for each piece, counted from 0 (its seed is `seed + index`).
    public let chosenTakes: [Int]

    /// Whether every kept take ended on the model's own stop signal rather
    /// than the length cap.
    public let stopped: Bool

    /// Patches (160 ms each) generated for the kept takes.
    public let patches: Int
}
