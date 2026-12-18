//
//  KokoroText.swift
//  KokoroTTS
//
//  Created by David Sherlock on 2026.
//
//  Cutting long text into pieces Kokoro can say in one pass.
//
//  The converted model takes at most 510 phonemes (ALBERT's 512-token window
//  less BOS and EOS) and 2,000 acoustic frames, and FluidAudio refuses
//  anything longer — `phonemeSequenceTooLong(745)` for a 144-word paragraph.
//  Its G2P makes about one phoneme per character of English prose (measured:
//  775 characters, 745 phonemes), so pieces are cut by characters well under
//  the limit, at sentence ends first, then at clause marks, then between
//  words. A piece that still overflows — digits, initials, a slow --rate —
//  is halved and tried again by the engine.
//

import Foundation
import SpeechSynthesizer

enum KokoroText {

    /// Characters per piece: about 300 phonemes, 20 seconds of speech at
    /// normal rate — headroom under 510 phonemes and 2,000 frames (50 s).
    static let pieceCharacters = 300

    /// Silence between pieces, in seconds. FluidAudio's G2P drops
    /// punctuation, so Kokoro leaves no gap where one sentence meets the
    /// next; the cut is always at a sentence or clause end, where a reader
    /// would pause anyway.
    static let pieceGap = 0.25

    /// ``pieceGap`` of silence at `sampleRate`.
    static func gap(sampleRate: Double) -> [Float] {
        [Float](repeating: 0, count: Int(pieceGap * sampleRate))
    }

    /// `text` as pieces of at most `limit` characters (``TextPieces``).
    static func pieces(_ text: String, limit: Int = pieceCharacters) -> [String] {
        TextPieces.pieces(text, limit: limit)
    }

    /// Two pieces from one that overflowed (``TextPieces/halves(_:)``).
    static func halves(_ text: String) -> (String, String)? { TextPieces.halves(text) }

    /// One line of single-spaced text.
    static func collapse(_ text: String) -> String { TextPieces.collapse(text) }
}
