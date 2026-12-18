//
//  TextPieces.swift
//  SpeechSynthesizer
//
//  Created by David Sherlock on 2026.
//
//  Long text cut into pieces a model can speak in one pass: at sentence
//  ends, then clause marks, then spaces, consecutive short sentences sharing
//  a piece. Moved here from KokoroText (3.0.1) when Caramel-2 needed the
//  same cut; Kokoro keeps its own limit and gap.
//

import Foundation

/// Cutting text at the places a reader would pause.
public enum TextPieces {

    /// `text` as pieces of at most `limit` characters, cut at sentence ends,
    /// then clause marks, then spaces; consecutive short sentences share a
    /// piece. Text that already fits comes back whole.
    public static func pieces(_ text: String, limit: Int) -> [String] {
        let trimmed = collapse(text)
        guard !trimmed.isEmpty else { return [] }
        guard trimmed.count > limit else { return [trimmed] }
        let units = sentences(trimmed).flatMap { sentence -> [String] in
            guard sentence.count > limit else { return [sentence] }
            return clauses(sentence).flatMap { clause in
                clause.count > limit ? wordRuns(clause, limit: limit) : [clause]
            }
        }
        return pack(units, limit: limit)
    }

    /// Two pieces from one that overflowed: cut at the clause or sentence end
    /// nearest the middle, else at the space nearest the middle. `nil` for a
    /// single word, which cannot be cut.
    public static func halves(_ text: String) -> (String, String)? {
        let words = text.split(separator: " ", omittingEmptySubsequences: true).map(String.init)
        guard words.count > 1 else { return nil }
        let middle = words.count / 2
        let marks = Set<Character>(".!?…;:,—–")
        // The word ending in a mark that is closest to the middle.
        let cut = (1..<words.count).filter { index in
            words[index - 1].trimmingCharacters(in: closers).last.map(marks.contains) ?? false
        }.min { abs($0 - middle) < abs($1 - middle) } ?? middle
        return (words[..<cut].joined(separator: " "), words[cut...].joined(separator: " "))
    }

    // MARK: - Steps

    /// Closing quotes and brackets that may follow a full stop.
    public static let closers = CharacterSet(charactersIn: "\"'”’)]»")

    /// One line of single-spaced text.
    public static func collapse(_ text: String) -> String {
        text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    public static func sentences(_ text: String) -> [String] {
        split(text, after: #"[.!?…]["'”’)\]»]*"#)
    }

    public static func clauses(_ text: String) -> [String] {
        split(text, after: #"[,;:—–]["'”’)\]»]*|\s[-–—]"#)
    }

    /// `text` cut after each match of `pattern` that a space follows.
    public static func split(_ text: String, after pattern: String) -> [String] {
        text.replacingOccurrences(of: "(\(pattern))\\s+", with: "$1\u{1F}", options: .regularExpression)
            .components(separatedBy: "\u{1F}")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
    }

    /// Words packed into runs of at most `limit` characters. One word longer
    /// than `limit` is a run of its own.
    public static func wordRuns(_ text: String, limit: Int) -> [String] {
        pack(text.split(separator: " ").map(String.init), limit: limit)
    }

    /// Consecutive units joined with spaces while they fit in `limit`.
    public static func pack(_ units: [String], limit: Int) -> [String] {
        var pieces: [String] = []
        var current = ""
        for unit in units {
            if current.isEmpty {
                current = unit
            } else if current.count + 1 + unit.count <= limit {
                current += " " + unit
            } else {
                pieces.append(current)
                current = unit
            }
        }
        if !current.isEmpty { pieces.append(current) }
        return pieces
    }
}
