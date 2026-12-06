//
//  SynthesisOptions.swift
//  SpeechSynthesizer
//
//  Per-request configuration for a synthesis call.
//

import Foundation

/// Options for a single ``TTSEngine/synthesize(_:options:)`` call.
public struct SynthesisOptions: Sendable {

    /// The voice to speak in. `nil` uses the engine's default voice.
    public var voice: TTSVoice?

    /// The BCP-47 language tag (used when `voice` is `nil` or multilingual).
    public var language: String

    /// Speaking rate multiplier — `1.0` is normal. Clamped to `0.25...4.0`.
    public var rate: Double

    /// The desired output sample rate in hertz.
    public var sampleRate: Double

    /// Reference audio to clone, for zero-shot cloning models (Chatterbox,
    /// Qwen3 CustomVoice, PocketTTS). Ignored by models with built-in voices.
    public var referenceAudio: SpokenAudio?

    /// What is said in ``referenceAudio``, word for word — Drama 3 clones from
    /// a clip *and* its transcript. Ignored by the other models.
    public var referenceTranscript: String?

    /// A spoken instruction for models that take one (Qwen3-TTS): how to
    /// deliver the line with a preset voice ("calm and warm"), or — for the
    /// VoiceDesign checkpoint — a description of the voice to invent ("a deep
    /// male voice with a slight British accent"). Ignored by the other models.
    public var instruction: String?

    /// Create synthesis options.
    ///
    /// - Parameters:
    ///   - voice: The voice, or `nil` for the engine default.
    ///   - language: BCP-47 language tag. Default `en-US`.
    ///   - rate: Speaking-rate multiplier (`1.0` = normal). Clamped `0.25...4.0`.
    ///   - sampleRate: Output sample rate in hertz. Default `24000`.
    ///   - referenceAudio: Voice to clone, for cloning models.
    ///   - referenceTranscript: The reference clip's transcript (Drama 3).
    public init(
        voice: TTSVoice? = nil,
        language: String = "en-US",
        rate: Double = 1.0,
        sampleRate: Double = 24_000,
        referenceAudio: SpokenAudio? = nil,
        referenceTranscript: String? = nil,
        instruction: String? = nil
    ) {
        self.voice = voice
        self.language = language
        self.rate = min(4.0, max(0.25, rate))
        self.sampleRate = sampleRate
        self.referenceAudio = referenceAudio
        self.referenceTranscript = referenceTranscript
        self.instruction = instruction
    }
}
