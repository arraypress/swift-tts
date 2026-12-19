//
//  CaramelText.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  Text to token ids as the reference does it: whitespace collapsed, the
//  tone's description in brackets first, `<p:200>`/`<p:500>`/`<p:900>`
//  pause tokens cut out and given their own ids, everything else through
//  the BPE tokenizer without special tokens, after a beginning-of-text id.
//

import Foundation
import Hub
import SpeechSynthesizer
import Tokenizers

enum CaramelText {

    static let beginningID = 1

    /// Characters per piece of a long text, about 35 s of speech. The
    /// reference blames long replies for most of its mistakes, but measured
    /// here a 490-character paragraph spoken whole scored the same as in
    /// 220-character pieces (1.1–2.2 % WER against 1.1–3.3 %, two voices,
    /// two seeds) and flows better, so only longer text is cut.
    static let pieceCharacters = 600

    /// Silence between pieces, in seconds.
    static let pieceGap = 0.3

    /// The line as the parts the model speaks on its own, with the silence
    /// after each: numbers as words first when asked, then cut at every pause
    /// marker, and a long stretch cut again at sentence ends (``pieceGap``
    /// between those).
    ///
    /// The markers are not given to the model. Measured: it treats them as
    /// faint hints — the reference's own gaps for 200/500/900 came out 330,
    /// 220 and 450 ms, and its README counts 23 of 145 within 0.1 s — so a
    /// written pause is made here as that much silence.
    static func parts(_ text: String, normalizes: Bool) -> [CaramelPart] {
        var parts: [CaramelPart] = []
        for piece in pieces(normalizes ? normalize(text) : collapse(text)) {
            if let seconds = pauseSeconds[piece] {
                if parts.isEmpty { parts.append(CaramelPart(text: "", silenceAfter: 0)) }
                parts[parts.count - 1].silenceAfter += seconds
                continue
            }
            let said = collapse(piece)
            guard !said.isEmpty else { continue }
            let cut = TextPieces.pieces(said, limit: pieceCharacters)
            for (index, line) in cut.enumerated() {
                parts.append(CaramelPart(text: line, silenceAfter: index < cut.count - 1 ? pieceGap : 0))
            }
        }
        return parts
    }
    static let audioStartID = 101

    /// The pause markers and their ids.
    static let pauses: [String: Int] = ["<p:200>": 73_442, "<p:500>": 73_443, "<p:900>": 73_444]

    /// The pause markers' lengths, in seconds.
    static let pauseSeconds: [String: Double] = ["<p:200>": 0.2, "<p:500>": 0.5, "<p:900>": 0.9]

    /// The text the model reads: the tone's description in brackets, then the line.
    static func prompt(_ text: String, tone: CaramelTone) -> String {
        tone.prompt.isEmpty ? text : "(\(tone.prompt))\(text)"
    }

    /// Whitespace runs as one space, trimmed.
    static func collapse(_ text: String) -> String {
        text.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    }

    /// The text cut at pause markers, markers kept as their own pieces.
    static func pieces(_ text: String) -> [String] {
        var pieces: [String] = []
        var rest = Substring(text)
        while let marker = pauses.keys.compactMap({ key in rest.range(of: key).map { (key, $0) } })
            .min(by: { $0.1.lowerBound < $1.1.lowerBound }) {
            pieces.append(String(rest[..<marker.1.lowerBound]))
            pieces.append(marker.0)
            rest = rest[marker.1.upperBound...]
        }
        pieces.append(String(rest))
        return pieces
    }

    /// Numbers, dates, money and abbreviations as words (``SpokenText``),
    /// between the pause markers, which are kept as they are.
    static func normalize(_ text: String) -> String {
        // The normaliser trims; spaces around markers are put back so a
        // sentence end before a pause can still be cut at.
        collapse(pieces(text).map { pauses[$0] == nil ? SpokenText.normalize($0) : " \($0) " }.joined(separator: " "))
    }

    /// The ids for `text`, starting with the beginning-of-text id.
    static func encode(_ text: String, with tokenizer: any Tokenizer) throws(CaramelError) -> [Int] {
        let text = collapse(text)
        guard !text.isEmpty else { throw .invalidText("there is no text") }
        var ids = [beginningID]
        for piece in pieces(text) {
            if let pause = pauses[piece] {
                ids.append(pause)
            } else {
                let trimmed = piece.trimmingCharacters(in: .whitespaces)
                if !trimmed.isEmpty { ids += tokenizer.encode(text: trimmed, addSpecialTokens: false) }
            }
        }
        return ids
    }

    /// The BPE tokenizer from tokenizer.json (there is no tokenizer_config.json).
    static func tokenizer(in folder: URL) throws(CaramelError) -> any Tokenizer {
        let url = folder.appendingPathComponent("tokenizer.json")
        guard let data = FileManager.default.contents(atPath: url.path) else {
            throw .modelMissing("no tokenizer.json in \(folder.path)")
        }
        do {
            guard let json = try JSONSerialization.jsonObject(with: data) as? [NSString: Any] else {
                throw CaramelError.unsupportedModel("tokenizer.json is not an object")
            }
            return try AutoTokenizer.from(tokenizerConfig: Config(["tokenizer_class": "LlamaTokenizer"] as [NSString: Any]),
                                          tokenizerData: Config(json))
        } catch let error as CaramelError {
            throw error
        } catch {
            throw .unsupportedModel("tokenizer.json: \(error)")
        }
    }
}
