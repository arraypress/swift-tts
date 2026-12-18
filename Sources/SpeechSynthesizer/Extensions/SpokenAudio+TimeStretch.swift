//
//  SpokenAudio+TimeStretch.swift
//  SpeechSynthesizer
//
//  Faster or slower speech at the same pitch, for engines whose model has
//  no speed control of its own: Apple's time-pitch unit (AVAudioUnitTimePitch)
//  rendered offline, so it runs headless and faster than real time.
//

import AVFoundation
import Foundation

public extension SpokenAudio {

    /// The same speech `rate` times as fast (2 halves its length) at the same
    /// pitch. `rate` is clamped to `0.25…4`; 1 returns the audio unchanged.
    /// Returns nil when the audio engine cannot be set up.
    func timeStretched(rate: Double) -> SpokenAudio? {
        let rate = min(4, max(0.25, rate))
        guard abs(rate - 1) > 1e-6, !samples.isEmpty else { return self }
        guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 1,
                                         interleaved: false),
              let source = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count))
        else { return nil }
        source.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { source.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }

        let engine = AVAudioEngine()
        let player = AVAudioPlayerNode()
        let stretch = AVAudioUnitTimePitch()
        stretch.rate = Float(rate)
        engine.attach(player)
        engine.attach(stretch)
        engine.connect(player, to: stretch, format: format)
        engine.connect(stretch, to: engine.mainMixerNode, format: format)
        let block: AVAudioFrameCount = 4096
        do {
            try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: block)
            try engine.start()
        } catch {
            return nil
        }
        defer { engine.stop() }
        player.scheduleBuffer(source, at: nil)
        player.play()

        guard let chunk = AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: block) else { return nil }
        // The unit's latency is rendered past the end and trimmed back off the
        // front, so the stretched speech keeps its first syllable and its length.
        let latency = Int((stretch.latency + engine.outputNode.presentationLatency) * sampleRate)
        let wanted = Int((Double(samples.count) / rate).rounded())
        var output: [Float] = []
        output.reserveCapacity(wanted + latency + Int(block))
        while output.count < wanted + latency {
            let frames = min(block, AVAudioFrameCount(wanted + latency - output.count))
            guard (try? engine.renderOffline(frames, to: chunk)) == .success else { break }
            output += UnsafeBufferPointer(start: chunk.floatChannelData![0], count: Int(chunk.frameLength))
        }
        let trimmed = Array(output.dropFirst(min(latency, output.count)).prefix(wanted))
        return SpokenAudio(samples: trimmed, sampleRate: sampleRate)
    }
}
