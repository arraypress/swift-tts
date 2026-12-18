//
//  CaramelConfiguration.swift
//  CaramelTTS
//
//  Created by David Sherlock on 2026.
//
//  The model's config.json: a 2048-wide language model over text and audio
//  patches, a 1024-wide patch encoder and flow decoder, and the vocoder's
//  upsampling rates.
//

import Foundation

/// config.json, decoded with snake_case keys.
struct CaramelConfiguration: Decodable, Sendable {

    /// The language model's shape.
    struct Backbone: Decodable, Sendable {
        let vocabSize: Int
        let hiddenSize: Int
        let intermediateSize: Int
        let numLayers: Int
        let numHeads: Int
        let numKvHeads: Int
        let headDim: Int
        let rmsEps: Float
        let ropeTheta: Float
        let maxPos: Int
        let ropeOrigMaxPos: Int
        let ropeShortFactor: [Float]
        let ropeLongFactor: [Float]
        let residualLayers: Int
        let residualNoRope: Bool
    }

    /// The patch encoder's or the flow decoder's shape.
    struct Stack: Decodable, Sendable {
        let hiddenSize: Int
        let intermediateSize: Int
        let numLayers: Int
        let numHeads: Int
        let headDim: Int
    }

    let sampleRate: Int
    /// Latent frames per patch (4: 160 ms of audio).
    let patchSize: Int
    /// Channels per latent frame (64).
    let featDim: Int
    /// The longest sequence, prompt and audio together.
    let maxLength: Int
    let fsqDim: Int
    let fsqScale: Int
    let backbone: Backbone
    let encoder: Stack
    let flow: Stack
    /// The vocoder's upsampling strides, one per block.
    let vocoderRates: [Int]

    /// Reads config.json from a model folder.
    static func load(from folder: URL) throws(CaramelError) -> CaramelConfiguration {
        let url = folder.appendingPathComponent("config.json")
        guard let data = FileManager.default.contents(atPath: url.path) else {
            throw .modelMissing("no config.json in \(folder.path)")
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        do { return try decoder.decode(CaramelConfiguration.self, from: data) } catch {
            throw .unsupportedModel("config.json: \(error)")
        }
    }
}
