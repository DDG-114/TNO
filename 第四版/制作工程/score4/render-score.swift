import AVFoundation
import AudioToolbox
import Foundation

struct Instrument: Decodable {
    let name: String
    let program: UInt8
    let gain: Float
    let pan: Float
    let percussion: Bool?
}
struct Event: Decodable {
    let time: Double
    let track: Int
    let key: UInt8
    let velocity: UInt8
}
struct Score: Decodable {
    let instruments: [Instrument]
    let events: [Event]
    let duration: Double
}

let scorePath = URL(fileURLWithPath: CommandLine.arguments[1])
let outputPath = URL(fileURLWithPath: CommandLine.arguments[2])
let score = try JSONDecoder().decode(Score.self, from: Data(contentsOf: scorePath))
let sampleBank = URL(fileURLWithPath: "/System/Library/Components/CoreAudio.component/Contents/Resources/gs_instruments.dls")
let sampleRate = 48_000.0
let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 2)!
let engine = AVAudioEngine()
let sessionMixer = AVAudioMixerNode()
let room = AVAudioUnitReverb()
room.loadFactoryPreset(.mediumHall)
room.wetDryMix = 17
engine.attach(sessionMixer)
engine.attach(room)
engine.connect(sessionMixer, to: room, format: format)
engine.connect(room, to: engine.mainMixerNode, format: format)
var samplers = [AVAudioUnitSampler]()
for instrument in score.instruments {
    let sampler = AVAudioUnitSampler()
    let bus = AVAudioMixerNode()
    engine.attach(sampler)
    engine.attach(bus)
    engine.connect(sampler, to: bus, format: format)
    engine.connect(bus, to: sessionMixer, format: format)
    bus.pan = instrument.pan
    bus.outputVolume = instrument.gain
    let bank = instrument.percussion == true ? kAUSampler_DefaultPercussionBankMSB : kAUSampler_DefaultMelodicBankMSB
    try sampler.loadSoundBankInstrument(
        at: sampleBank, program: instrument.program,
        bankMSB: UInt8(bank), bankLSB: UInt8(kAUSampler_DefaultBankLSB)
    )
    samplers.append(sampler)
}
let capacity: AVAudioFrameCount = 2048
try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: capacity)
let buffer = AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: capacity)!
let file = try AVAudioFile(forWriting: outputPath, settings: format.settings)
engine.prepare()
try engine.start()

func frame(for time: Double) -> AVAudioFramePosition {
    return AVAudioFramePosition((time * sampleRate).rounded())
}
var next = 0
let end = frame(for: score.duration)
while engine.manualRenderingSampleTime < end {
    let cursor = engine.manualRenderingSampleTime
    while next < score.events.count && frame(for: score.events[next].time) <= cursor {
        let event = score.events[next]
        let sampler = samplers[event.track]
        if event.velocity > 0 {
            sampler.startNote(event.key, withVelocity: event.velocity, onChannel: 0)
        } else {
            sampler.stopNote(event.key, onChannel: 0)
        }
        next += 1
    }
    let nextTime = next < score.events.count ? frame(for: score.events[next].time) : end
    let count = AVAudioFrameCount(min(AVAudioFramePosition(capacity), min(nextTime, end) - cursor))
    let status = try engine.renderOffline(count, to: buffer)
    switch status {
    case .success:
        try file.write(from: buffer)
    case .insufficientDataFromInputNode, .cannotDoInCurrentContext:
        continue
    case .error:
        fatalError("Offline rendering error at frame \(cursor)")
    @unknown default:
        fatalError("Unexpected rendering status")
    }
}
engine.stop()
print("Rendered \(end) frames and \(next) MIDI events")
