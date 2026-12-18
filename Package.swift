// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "SpeechSynthesizer",
    platforms: [
        .macOS(.v14),
        .iOS(.v17)
    ],
    products: [
        // Core: engine protocol + shared types + Apple's built-in engine. Zero
        // external dependencies.
        .library(name: "SpeechSynthesizer", targets: ["SpeechSynthesizer"]),
        // Kokoro-82M (Apache-2.0) — CoreML/ANE, mobile. FluidAudio-backed.
        .library(name: "KokoroTTS", targets: ["KokoroTTS"]),
        // PocketTTS (weights CC BY 4.0, credit Kyutai; code MIT) — CoreML, mobile,
        // voice cloning. FluidAudio-backed. Voices cosette and jean are CC BY-NC.
        .library(name: "PocketTTS", targets: ["PocketTTS"]),
        // Chatterbox Turbo (MIT) + Qwen3-TTS 1.7B (Apache) — MLX/GPU, Mac-class. mlx-audio-swift.
        .library(name: "MLXTTS", targets: ["MLXTTS"]),
        // Fish Audio Drama 3 (Fish Audio Community License, NOT commercial-safe) —
        // MLX/GPU, expressive inline cues, 36 GB Macs. Opt-in: the engine refuses
        // to start until its licence version is named.
        .library(name: "DramaTTS", targets: ["DramaTTS"]),
        // OmniVoice (k2-fsa; CC BY-NC weights + the Boson Higgs Audio 2
        // Community License on its audio tokenizer, NOT commercial-safe) —
        // MLX/GPU, 600+ languages, voice design from a fixed vocabulary,
        // cloning. Opt-in: the engine refuses to start until its licence
        // version is named.
        .library(name: "OmniVoiceTTS", targets: ["OmniVoiceTTS"]),
        // Caramel-2 (Cloudy; Apache-2.0) — MLX/GPU, two English voices that
        // hesitate and laugh, six tones, pause markers, 48 kHz. A native port:
        // no Python, no ffmpeg.
        .library(name: "CaramelTTS", targets: ["CaramelTTS"]),
    ],
    dependencies: [
        .package(url: "https://github.com/FluidInference/FluidAudio.git", exact: "0.15.2"),
        // Pinned to a tag rather than a branch. SwiftPM refuses to let a
        // stable-versioned package depend on an unstable one, so a branch
        // requirement here makes this package impossible to release —
        // consumers cannot depend on it by version at all.
        .package(url: "https://github.com/Blaizzy/mlx-audio-swift.git", from: "0.2.1"),
        // 0.32: Drama 3 matches the mlx 0.32 reference layer for layer; 0.31.6 drifted from layer 0.
        .package(url: "https://github.com/ml-explore/mlx-swift.git", .upToNextMajor(from: "0.32.3")),
        // Drama 3 reuses the gated-delta kernel and switch (expert) layers.
        .package(url: "https://github.com/ml-explore/mlx-swift-lm.git", .upToNextMajor(from: "3.32.3")),
        .package(url: "https://github.com/huggingface/swift-transformers.git", .upToNextMajor(from: "1.1.6")),
        // OmniVoice loads through mlx-audio-swift's Hugging Face cache layout.
        .package(url: "https://github.com/huggingface/swift-huggingface.git", .upToNextMajor(from: "1.0.1")),
        // The OmniVoice port prints to stdout while it loads, where speak writes WAV bytes.
        .package(url: "https://github.com/arraypress/swift-stdout-silencer.git", from: "0.1.0"),
        // Caramel-2's mastering gains to −16 LUFS with the fleet's BS.1770 meter.
        .package(url: "https://github.com/arraypress/swift-audio-mastering.git", from: "0.1.0"),
    ],
    targets: [
        .target(
            name: "SpeechSynthesizer",
            dependencies: []
        ),
        .target(
            name: "KokoroTTS",
            dependencies: [
                "SpeechSynthesizer",
                .product(name: "FluidAudio", package: "FluidAudio"),
            ]
        ),
        .target(
            name: "PocketTTS",
            dependencies: [
                "SpeechSynthesizer",
                .product(name: "FluidAudio", package: "FluidAudio"),
            ]
        ),
        .target(
            name: "MLXTTS",
            dependencies: [
                "SpeechSynthesizer",
                .product(name: "MLXAudioTTS", package: "mlx-audio-swift"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "StdoutSilencer", package: "swift-stdout-silencer"),
            ]
        ),
        .target(
            name: "DramaTTS",
            dependencies: [
                "SpeechSynthesizer",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXAudioCodecs", package: "mlx-audio-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .target(
            name: "OmniVoiceTTS",
            dependencies: [
                "SpeechSynthesizer",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXAudioTTS", package: "mlx-audio-swift"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "StdoutSilencer", package: "swift-stdout-silencer"),
            ]
        ),
        .target(
            name: "CaramelTTS",
            dependencies: [
                "SpeechSynthesizer",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "AudioMastering", package: "swift-audio-mastering"),
            ]
        ),
        .testTarget(
            name: "CaramelTTSTests",
            dependencies: [
                "CaramelTTS", "SpeechSynthesizer",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "OmniVoiceTTSTests",
            dependencies: ["OmniVoiceTTS", "SpeechSynthesizer"]
        ),
        .testTarget(
            name: "DramaTTSTests",
            dependencies: [
                "DramaTTS", "SpeechSynthesizer",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXAudioCodecs", package: "mlx-audio-swift"),
            ],
            resources: [.copy("Fixtures")]
        ),
        .testTarget(
            name: "PocketTTSTests",
            dependencies: ["PocketTTS", "SpeechSynthesizer"]
        ),
        .testTarget(
            name: "KokoroTTSTests",
            dependencies: ["KokoroTTS"]
        ),
        .testTarget(
            name: "SpeechSynthesizerTests",
            dependencies: ["SpeechSynthesizer"]
        ),
    ]
)

// Swift 7's import rule, today: a file must import every module whose members
// it uses, rather than leaning on another file's imports.
for target in package.targets where target.type != .system && target.type != .binary && target.type != .plugin {
    target.swiftSettings = (target.swiftSettings ?? []) + [.enableUpcomingFeature("MemberImportVisibility")]
}
