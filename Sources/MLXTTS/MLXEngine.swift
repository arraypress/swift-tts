//
//  MLXEngine.swift
//  MLXTTS
//
//  MLX/GPU text-to-speech via mlx-audio-swift — the Mac-class tier. One engine
//  serves Chatterbox (MIT) and Qwen3-TTS (Apache-2.0), since mlx-audio-swift
//  exposes them behind a common `SpeechGenerationModel` protocol loaded by
//  `TTS.loadModel(modelRepo:)`.
//
//  4.1.0 added Zonos 3 Mini (Apache-2.0): 27 preset voices, cloning without
//  a transcript, and by far the fastest of the three (6–12× real time on an
//  M-series Mac in the 2026-12 bake-off).
//
//  4.0.0 moved both to their newest checkpoints: Qwen3-TTS 1.7B in its three
//  flavours (preset voices, voice design, cloning) and Chatterbox Turbo.
//

import Foundation
import HuggingFace
import SpeechSynthesizer
import StdoutSilencer
import MLX
import MLXAudioTTS

// mlx-audio-swift also defines TTS-related error types; ours is what we throw.
private typealias TTSError = SpeechSynthesizer.TTSError

/// Which Qwen3-TTS checkpoint to run. All 1.7B, 8-bit, Apache-2.0.
public enum Qwen3Variant: String, Sendable, CaseIterable {
    /// Nine preset speakers, each steerable with an instruction ("whispering").
    case customVoice
    /// No preset voices: the instruction describes the voice to invent.
    case voiceDesign
    /// Clones the voice in a reference clip (best with its transcript).
    case base

    /// The MLX conversion on Hugging Face.
    public var repoID: String {
        switch self {
        case .customVoice: "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
        case .voiceDesign: "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit"
        case .base: "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
        }
    }
}

/// MLX/GPU text-to-speech (Chatterbox, Qwen3-TTS, …) via mlx-audio-swift.
///
/// A `final class` (not an actor) because mlx-audio-swift's `SpeechGenerationModel`
/// is a non-Sendable class existential; `@unchecked Sendable` documents that
/// callers prepare-then-synthesize rather than racing the two.
public final class MLXEngine: TTSEngine, @unchecked Sendable {

    public let model: TTSModel

    /// The Hugging Face repo id for the MLX-converted weights.
    public let repoID: String

    /// For Qwen3: which checkpoint `repoID` is. `nil` for other models.
    public let qwen3Variant: Qwen3Variant?

    private var backend: SpeechGenerationModel?

    /// Create an MLX engine for a model at `repoID`.
    public init(model: TTSModel, repoID: String, qwen3Variant: Qwen3Variant? = nil) {
        self.model = model
        self.repoID = repoID
        self.qwen3Variant = qwen3Variant
    }

    /// Kokoro-82M (Apache-2.0) via MLX/GPU — built-in voices, text-only, and
    /// Kokoro's reference Misaki G2P.
    public static func kokoro(repoID: String = "mlx-community/Kokoro-82M-bf16") -> MLXEngine {
        MLXEngine(model: .kokoro, repoID: repoID)
    }

    /// Chatterbox Turbo (MIT; GPT-2 Medium, English) — expressive, fast.
    /// **Requires reference audio** (a zero-shot cloning model, no built-in
    /// voice) — pass one via ``SynthesisOptions/referenceAudio``.
    public static func chatterbox(repoID: String = "mlx-community/chatterbox-turbo-fp16") -> MLXEngine {
        MLXEngine(model: .chatterbox, repoID: repoID)
    }

    /// Qwen3-TTS 1.7B (Apache-2.0) — ten languages; preset voices by default.
    public static func qwen3(_ variant: Qwen3Variant = .customVoice) -> MLXEngine {
        MLXEngine(model: .qwen3, repoID: variant.repoID, qwen3Variant: variant)
    }

    /// Zonos 3 Mini (Zyphra, Apache-2.0) — 27 preset voices, cloning from a
    /// clip without its transcript, 44.1 kHz output.
    public static func zonos3(repoID: String = "mlx-community/ZONOS3-Mini") -> MLXEngine {
        MLXEngine(model: .zonos3, repoID: repoID)
    }

    /// Zonos 3's preset voices: the id it takes, and its language and character
    /// from the checkpoint's voice manifest.
    public static let zonos3Voices: [(id: String, language: String, note: String)] = [
        ("jett", "en-US", "English, energetic, male"), ("savannah", "en-US", "American English, female"),
        ("wyatt", "en-US", "American English, male"), ("imogen", "en-GB", "British English, female"),
        ("rupert", "en-GB", "British English, male"), ("cillian", "en-IE", "Irish English, male"),
        ("thaddeus", "en-US", "English, announcer, male"), ("morgana", "en-US", "English, witch, female"),
        ("sakura", "en-US", "English, anime, female"), ("willow", "en-US", "English, ASMR, female"),
        ("gaspard", "fr-FR", "French, male"), ("liesel", "de-DE", "German, female"),
        ("wolfgang", "de-DE", "German, male"), ("ginevra", "it-IT", "Italian, female"),
        ("lorenzo", "it-IT", "Italian, male"), ("ximena", "es-ES", "Spanish, female"),
        ("rodrigo", "es-ES", "Spanish, male"), ("leonor", "pt-PT", "Portuguese, female"),
        ("thiago", "pt-PT", "Portuguese, male"), ("meilin", "zh-CN", "Chinese, energetic, female"),
        ("haoran", "zh-CN", "Chinese, energetic, male"), ("seoyeon", "ko-KR", "Korean, female"),
        ("minjun", "ko-KR", "Korean, male"), ("ananya", "hi-IN", "Hindi, female"),
        ("arjun", "hi-IN", "Hindi, male"), ("sravya", "te-IN", "Telugu, female"),
        ("chaitanya", "te-IN", "Telugu, male"),
    ]

    /// The CustomVoice checkpoint's speakers, as Qwen names them. Each speaks
    /// every supported language; the note is its native one.
    public static let qwen3Speakers: [(id: String, note: String)] = [
        ("Vivian", "Chinese, female"), ("Serena", "Chinese, female"), ("Uncle_Fu", "Chinese, male"),
        ("Dylan", "Beijing dialect, male"), ("Eric", "Sichuan dialect, male"),
        ("Ryan", "English, male"), ("Aiden", "English, male"),
        ("Ono_Anna", "Japanese, female"), ("Sohee", "Korean, female"),
    ]

    public var isReady: Bool { backend != nil }

    /// Where mlx-audio keeps this repo: `<HF cache>/mlx-audio/<owner>_<name>`.
    public var modelFolder: URL {
        HubCache.default.cacheDirectory
            .appendingPathComponent("mlx-audio", isDirectory: true)
            .appendingPathComponent(repoID.replacingOccurrences(of: "/", with: "_"), isDirectory: true)
    }

    /// True when the weights are on disk — a config and a non-empty
    /// safetensors file, mlx-audio's own test — so the model loads offline.
    public var isDownloaded: Bool {
        get async {
            if backend != nil { return true }
            let folder = modelFolder
            guard FileManager.default.fileExists(atPath: folder.appendingPathComponent("config.json").path),
                  let files = try? FileManager.default.contentsOfDirectory(
                      at: folder, includingPropertiesForKeys: [.fileSizeKey]) else { return false }
            return files.contains {
                $0.pathExtension == "safetensors"
                    && ((try? $0.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0) > 0
            }
        }
    }

    public func prepare(onProgress: (@Sendable (Double) -> Void)?) async throws {
        do {
            // mlx-audio prints download progress and load notes on stdout,
            // which is the caller's (a CLI's JSON or piped WAV). Kept off it.
            let repo = repoID
            backend = try await StandardOutput.silenced { try await TTS.loadModel(modelRepo: repo) }
        } catch {
            throw TTSError.modelDownloadFailed(String(describing: error))
        }
        onProgress?(1.0)
    }

    public func availableVoices() async throws -> [TTSVoice] {
        if qwen3Variant == .customVoice {
            return Self.qwen3Speakers.map {
                TTSVoice(id: $0.id, name: $0.id.replacingOccurrences(of: "_", with: " "),
                         language: "multi", model: model)
            }
        }
        if model == .zonos3 {
            return Self.zonos3Voices.map {
                TTSVoice(id: $0.id, name: $0.id.capitalized, language: $0.language, model: model)
            }
        }
        return [TTSVoice(id: "default", name: "Default", language: "en-US", model: model)]
    }

    public func synthesize(_ text: String, options: SynthesisOptions) async throws -> SpokenAudio {
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw TTSError.emptyText }
        guard let backend else { throw TTSError.notPrepared }
        let voice = try Self.voiceArgument(variant: qwen3Variant, options: options)
        if model == .zonos3, let id = voice, options.referenceAudio == nil,
           !Self.zonos3Voices.contains(where: { $0.id == id.lowercased() }) {
            throw TTSError.synthesisFailed(
                "Zonos 3 has no voice '\(id)'. One of: " + Self.zonos3Voices.map(\.id).joined(separator: ", "))
        }
        if model == .chatterbox, options.referenceAudio == nil {
            throw TTSError.synthesisFailed("Chatterbox has no built-in voice: give it a clip to clone.")
        }
        do {
            // Each model expects its clip at its own rate (Zonos 3: 44.1 kHz).
            let refAudio = try options.referenceAudio.map { clip -> MaterializedArray in
                let rate = Double(backend.sampleRate)
                guard let audio = clip.sampleRate == rate ? clip : clip.resampled(to: rate) else {
                    throw TTSError.synthesisFailed("Could not resample the reference clip to \(Int(rate)) Hz.")
                }
                return MLXArray(audio.samples).materialized()
            }
            let language = switch model {
            case .qwen3: Self.qwen3Language(options.language)
            case .zonos3: Self.primaryLanguage(options.language)
            default: options.language
            }
            let audio = try await StandardOutput.silenced {
                try await backend.generate(
                    text: text,
                    voice: voice,
                    refAudio: refAudio,
                    refText: options.referenceTranscript,
                    language: language,
                    generationParameters: backend.defaultGenerationParameters
                )
            }
            let samples = audio.asArray(Float.self)
            return SpokenAudio(samples: samples, sampleRate: Double(backend.sampleRate))
        } catch let error as TTSError {
            throw error
        } catch {
            throw TTSError.synthesisFailed(String(describing: error))
        }
    }

    /// What mlx-audio's `voice` argument carries for each checkpoint:
    /// CustomVoice takes "Speaker, instruction"; VoiceDesign the description
    /// alone; Base nothing (it clones). Other models take the voice id.
    static func voiceArgument(variant: Qwen3Variant?, options: SynthesisOptions) throws -> String? {
        let instruction = options.instruction?.trimmingCharacters(in: .whitespacesAndNewlines)
            .nilIfEmpty
        switch variant {
        case .customVoice:
            let speaker = options.voice?.id ?? "Ryan"
            guard qwen3Speakers.contains(where: { $0.id.caseInsensitiveCompare(speaker) == .orderedSame }) else {
                throw TTSError.synthesisFailed(
                    "Qwen3 has no voice '\(speaker)'. One of: " + qwen3Speakers.map(\.id).joined(separator: ", "))
            }
            return instruction.map { "\(speaker), \($0)" } ?? speaker
        case .voiceDesign:
            guard let instruction else {
                throw TTSError.synthesisFailed(
                    "Qwen3 voice design needs a description of the voice, e.g. \"a warm, low male voice\".")
            }
            return instruction
        case .base:
            guard options.referenceAudio != nil else {
                throw TTSError.synthesisFailed("Qwen3 cloning needs a clip of the voice to clone.")
            }
            return nil
        case nil:
            return options.voice?.id
        }
    }

    /// "en-GB" → "en": Zonos 3 takes the bare code for its number reading.
    static func primaryLanguage(_ tag: String) -> String {
        tag.split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map { $0.lowercased() } ?? "en"
    }

    /// Qwen3 names languages in English ("English", "Japanese"); anything it
    /// doesn't know is left to its own detection ("auto").
    static func qwen3Language(_ tag: String) -> String {
        let names = ["zh": "Chinese", "en": "English", "ja": "Japanese", "ko": "Korean", "de": "German",
                     "fr": "French", "ru": "Russian", "pt": "Portuguese", "es": "Spanish", "it": "Italian"]
        let code = tag.split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map { $0.lowercased() } ?? ""
        return names[code] ?? "auto"
    }
}

private extension String {
    var nilIfEmpty: String? { isEmpty ? nil : self }
}
