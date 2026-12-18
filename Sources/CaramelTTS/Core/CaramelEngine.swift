//
//  CaramelEngine.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  Caramel-2 (Cloudy; Apache-2.0, distilled from OpenBMB's VoxCPM2) — two
//  English voices that hesitate, laugh and breathe like people, six tones,
//  and pause markers, at 48 kHz on MLX. A native port of the reference's
//  caramel.py: no Python, no ffmpeg. 1.1 B parameters, a 2.2 GB folder.
//
//  Derived from caramel.py, Copyright 2026 Cloudy Softwares Inc., under the
//  Apache License 2.0 (LICENSES/CARAMEL-2-APACHE-2.0-LICENSE.txt and
//  CARAMEL-2-NOTICE.txt). Changed here: rewritten in Swift on mlx-swift;
//  mastering without the ffmpeg Opus round trip and metered by
//  swift-audio-mastering; numbers normalised to words, long text cut at
//  sentence ends, a speed stretch, and streaming per piece added.
//

import Foundation
import MLX
import SpeechSynthesizer

/// Caramel-2 text-to-speech on the GPU.
///
/// ```swift
/// let engine = CaramelEngine(modelDirectory: folder)
/// try await engine.prepare()
/// let (audio, _) = try await engine.synthesize("I did. <p:500> I, um... I still can't believe it.",
///                                              settings: CaramelSettings(voice: .male, tone: .happy))
/// ```
public actor CaramelEngine: TTSEngine {

    /// Always ``TTSModel/caramel``.
    public nonisolated let model: TTSModel = .caramel

    /// The folder holding the files in ``files``.
    public nonisolated let modelDirectory: URL

    /// MLX's buffer cache is held to this many bytes once the model loads.
    public nonisolated let bufferCacheLimit: Int?

    /// The Hugging Face repository the model comes from.
    public static let repository = "naklecha/caramel-2"

    /// The files the engine reads.
    public static let files = ["config.json", "tokenizer.json", "model.safetensors", "vocoder.safetensors",
                               "voices.safetensors"]

    /// The licence and notice that travel with the weights (Apache-2.0 §4).
    public static let licenceFiles = ["LICENSE", "NOTICE"]

    /// Attribution the NOTICE asks for.
    public static let credit = "Caramel-2 by Cloudy (https://cloudy.so), Apache-2.0; distilled from VoxCPM2 by OpenBMB"

    /// Output sample rate.
    public static let sampleRate = 48_000.0

    /// The settings ``synthesize(_:options:)`` starts from: its options then
    /// set the voice, the tone (``SynthesisOptions/instruction``) and the rate.
    public nonisolated let defaults: CaramelSettings

    private var pipeline: CaramelPipeline?

    /// - Parameters:
    ///   - modelDirectory: The folder holding ``files``.
    ///   - defaults: Seed, takes, steps, schedule and the rest, for calls
    ///     through ``TTSEngine/synthesize(_:options:)``.
    ///   - bufferCacheLimit: A cap on MLX's cache of freed GPU buffers, applied
    ///     on ``prepare(onProgress:)`` (the reference uses 256 MB); nil leaves MLX's own.
    public init(modelDirectory: URL, defaults: CaramelSettings = CaramelSettings(),
                bufferCacheLimit: Int? = 256 << 20) {
        self.modelDirectory = modelDirectory
        self.defaults = defaults
        self.bufferCacheLimit = bufferCacheLimit
    }

    /// Whether every model file is in `folder`.
    public static func isComplete(_ folder: URL) -> Bool {
        files.allSatisfy { FileManager.default.fileExists(atPath: folder.appendingPathComponent($0).path) }
    }

    public var isReady: Bool { pipeline != nil }

    public var isDownloaded: Bool { Self.isComplete(modelDirectory) }

    /// Loads the model (about 2.4 GB into memory). Nothing is downloaded here.
    public func prepare(onProgress: (@Sendable (Double) -> Void)?) async throws {
        guard pipeline == nil else { return }
        guard Self.isComplete(modelDirectory) else {
            let missing = Self.files.filter {
                !FileManager.default.fileExists(atPath: modelDirectory.appendingPathComponent($0).path)
            }
            throw CaramelError.modelMissing("\(missing.joined(separator: ", ")) not in \(modelDirectory.path)")
        }
        if let bufferCacheLimit { Memory.cacheLimit = bufferCacheLimit }
        pipeline = try CaramelPipeline(folder: modelDirectory)
        onProgress?(1)
    }

    public func availableVoices() async throws -> [TTSVoice] { CaramelVoice.allCases.map(\.ttsVoice) }

    /// Speaks `text` from ``defaults``, with the voice in `options` (by id or
    /// `female`/`male`), its rate, and, when ``SynthesisOptions/instruction``
    /// names one, a ``CaramelTone``.
    public func synthesize(_ text: String, options: SynthesisOptions) async throws -> SpokenAudio {
        var settings = defaults
        settings.rate = options.rate
        if let id = options.voice?.id {
            guard let voice = CaramelVoice(named: id) else { throw TTSError.unsupportedVoice(id) }
            settings.voice = voice
        }
        if let instruction = options.instruction {
            guard let tone = CaramelTone(rawValue: instruction.lowercased()) else {
                throw CaramelError.invalidSettings("no tone '\(instruction)'; one of "
                                                   + CaramelTone.allCases.map(\.rawValue).joined(separator: ", "))
            }
            settings.tone = tone
        }
        return try synthesize(text, settings: settings).audio
    }

    /// Speaks `text`, keeping the cleanest of ``CaramelSettings/takes`` takes.
    /// Long text is spoken in pieces of one to three sentences.
    public func synthesize(_ text: String, settings: CaramelSettings) throws -> (audio: SpokenAudio,
                                                                                 report: CaramelReport) {
        guard let pipeline else { throw TTSError.notPrepared }
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw TTSError.emptyText }
        return try pipeline.speak(text, settings: settings, isCancelled: { Task.isCancelled })
    }

    /// Speaks `text` as one take in pieces of about 320 ms, each yielded as
    /// soon as it is decoded, for playback while the rest is generated. The
    /// stream is not mastered (that needs the whole line), so it is quieter
    /// than ``synthesize(_:settings:)``, and ``CaramelSettings/rate`` and
    /// ``CaramelSettings/takes`` do not apply. Cancelling the consumer stops generation.
    public nonisolated func chunks(_ text: String, settings: CaramelSettings = CaramelSettings())
        -> AsyncThrowingStream<CaramelChunk, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let report = try await self.stream(text, settings: settings) { continuation.yield($0) }
                    continuation.yield(CaramelChunk(samples: [], report: report))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func stream(_ text: String, settings: CaramelSettings,
                        emit: (CaramelChunk) -> Void) throws -> CaramelReport {
        guard let pipeline else { throw TTSError.notPrepared }
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw TTSError.emptyText }
        return try pipeline.stream(text, settings: settings, isCancelled: { Task.isCancelled }) {
            emit(CaramelChunk(samples: $0, report: nil))
        }
    }
}

/// A piece of streamed speech. The last is empty and carries the report.
public struct CaramelChunk: Sendable {
    public let samples: [Float]
    public var sampleRate: Double { CaramelEngine.sampleRate }
    /// Set on the final, empty piece.
    public let report: CaramelReport?
    public var isFinal: Bool { report != nil }
}
