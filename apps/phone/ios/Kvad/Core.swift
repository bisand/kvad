// The Rust core (apps/phone/core): connecting, pairing, the chat, Speak's
// takes, the Keychain and the Network test. Four C functions: one JSON
// object a message each way, every command and event of them in
// apps/phone/messages.json, and the microphone's samples (Microphone.swift).

import Foundation

enum Core {
    /// Where events go, on the main actor. The C callback cannot carry a
    /// Swift closure, so it finds this one here.
    @MainActor private static var handler: ((Event) -> Void)?

    /// Starts the core, once. Its first event is `ready`.
    @MainActor static func start(_ handle: @escaping (Event) -> Void) {
        handler = handle
        kvad_core_start(nil, coreEvent)
    }

    @MainActor fileprivate static func deliver(_ data: Data) {
        if let event = try? JSONDecoder().decode(Event.self, from: data) {
            handler?(event)
        }
    }

    /// One command: `send("chat", ["model": id, "text": "Hi"])`.
    static func send(_ name: String, _ args: [String: Any] = [:]) {
        guard let data = try? JSONSerialization.data(withJSONObject: [name: args]),
              let text = String(data: data, encoding: .utf8) else { return }
        text.withCString { kvad_core_send($0) }
    }

    static var version: String { String(cString: kvad_core_version()) }
}

/// The core's callback, on whichever of its threads has the event. Not in
/// `start`, which is on the main actor: a closure written there would be
/// too, and Swift checks that on entry and traps on the core's thread.
private func coreEvent(_ context: UnsafeMutableRawPointer?, _ json: UnsafePointer<CChar>?) {
    // The core frees the text when this returns: copy it first.
    guard let json else { return }
    let data = Data(bytes: json, count: strlen(json))
    DispatchQueue.main.async {
        MainActor.assumeIsolated { Core.deliver(data) }
    }
}

struct ModelInfo: Decodable, Identifiable, Hashable {
    let id: String
    let kind: String
    let resident: Bool

    /// The model's name without its owner: `SmolLM2-135M-Instruct`.
    var name: String { id.split(separator: "/", maxSplits: 1).last.map(String.init) ?? id }
    var owner: String { id.contains("/") ? String(id.split(separator: "/", maxSplits: 1)[0]) : "" }
}

struct Connected: Decodable {
    let name: String
    let label: String
    let paired: Bool
    let version: String
    let who: String
    let role: String
    let path: String
    let models: [ModelInfo]
    let `default`: String
}

struct ProbeRow: Decodable, Hashable {
    let path: String
    let pings: Int
    let median: String
    let p90: String
    let max: String
}

/// The probe's table so far, with the last ping; or, at the end, its status.
struct ProbeTable: Decodable {
    var rows: [ProbeRow]?
    var totals: String?
    var last: String?
    var elapsed: Double?
    var status: String?
    var line: String?
}

/// A take on this phone: its audio and what was said in it.
struct Take: Decodable, Identifiable, Hashable {
    /// The millisecond it began, which also names its files.
    let id: String
    let started: Int
    let seconds: Double
    let model: String
    let language: String
    var text: String
    /// `live`, `file`, or empty when nothing has transcribed it yet.
    var how: String
    let server: String
    /// Its recording's file, for one fetched from the server that is not a
    /// WAV of the phone's own; nil for `<id>.wav`.
    var file: String?

    var date: Date { Date(timeIntervalSince1970: TimeInterval(started)) }
    var transcribed: Bool { !how.isEmpty }
}

/// A conversation kept on this phone, as its list shows it.
struct ChatInfo: Decodable, Identifiable, Hashable {
    let id: String
    let started: Int
    let updated: Int
    let model: String
    let title: String

    var date: Date { Date(timeIntervalSince1970: TimeInterval(updated)) }
}

struct ChatTurn: Decodable {
    let role: String
    let content: String
}

/// An image the server made and keeps, as its gallery lists it.
struct GalleryImage: Decodable, Identifiable, Hashable {
    let id: Int
    let model: String
    let prompt: String
    let width: Int
    let height: Int
    let steps: Int
    let seed: UInt64
    let secs: Double

    var modelName: String { ModelInfo(id: model, kind: "", resident: false).name }
}

/// A video the server made or is making, from OpenAI's video object and
/// kvad's fields beside it (crates/serve/src/videos.rs).
struct GalleryVideo: Decodable, Identifiable, Hashable {
    let id: Int
    let model: String
    let prompt: String
    /// `queued`, `in_progress`, `completed` or `failed`.
    let status: String
    /// 0 to 100.
    let progress: Int
    /// What the server is doing, while it is made: `denoising`, …
    let phase: String
    /// `4.04`, once the model has chosen the length.
    let seconds: String?
    let width: Int
    let height: Int
    let fps: Int
    let seed: UInt64
    let error: String?

    var modelName: String { ModelInfo(id: model, kind: "", resident: false).name }
    var live: Bool { status == "queued" || status == "in_progress" }
    var done: Bool { status == "completed" }

    private enum Keys: String, CodingKey { case model, prompt, status, progress, seconds, error, kvad }
    private enum KvadKeys: String, CodingKey { case id, width, height, fps, seed, phase }
    private struct Failure: Decodable { let message: String }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: Keys.self)
        let k = try c.nestedContainer(keyedBy: KvadKeys.self, forKey: .kvad)
        id = try k.decode(Int.self, forKey: .id)
        model = try c.decode(String.self, forKey: .model)
        prompt = try c.decode(String.self, forKey: .prompt)
        status = try c.decode(String.self, forKey: .status)
        progress = try c.decodeIfPresent(Int.self, forKey: .progress) ?? 0
        seconds = try c.decodeIfPresent(String.self, forKey: .seconds)
        error = try c.decodeIfPresent(Failure.self, forKey: .error)?.message
        width = try k.decodeIfPresent(Int.self, forKey: .width) ?? 0
        height = try k.decodeIfPresent(Int.self, forKey: .height) ?? 0
        fps = try k.decodeIfPresent(Int.self, forKey: .fps) ?? 0
        seed = try k.decodeIfPresent(UInt64.self, forKey: .seed) ?? 0
        phase = try k.decodeIfPresent(String.self, forKey: .phase) ?? ""
    }
}

/// One event from the core, by the name that is its only key.
enum Event: Decodable {
    case ready(server: String, core: String)
    case connected(Connected)
    case connectFailed(String)
    case path(String)
    case models([ModelInfo])
    case modelsFailed(String)
    case piece(String)
    case replyDone
    case chatFailed(error: String, nothing: Bool)
    case chatSaved(ChatInfo)
    case chats([ChatInfo])
    case chatOpened(id: String, model: String, turns: [ChatTurn])
    case chatDeleted(String)
    case chatsFailed(String)
    case disconnected
    case unpaired
    case unpairFailed(String)
    case link(server: String, notice: String)
    case linkRefused(String)
    case probeID(String)
    case probeStarted(secs: Int, status: String)
    case probeStatus(String)
    case probePath(String)
    case probeLine(String)
    case probePing(ProbeTable)
    case probeDone(ProbeTable)
    case probeFailed(String)
    case speakStarted(String)
    case speakSettled(text: String, lag: Double)
    case speakPartial(text: String, lag: Double)
    case speakLabelled(text: String, lag: Double)
    case speakLink(state: String, why: String)
    case speakDone(Take)
    case speakFailed(error: String, kept: Bool)
    case speakCancelled(String)
    case takes([Take])
    case takeDeleted(String)
    case retranscribePiece(id: String, text: String)
    case retranscribeDone(Take)
    case retranscribeFailed(id: String, error: String)
    case images([GalleryImage])
    case imagesFailed(String)
    case imageFetched(Int)
    case imageFetchFailed(id: Int, error: String)
    case imageStep(step: Int, total: Int)
    case imagePreview(String)
    case imageDone(Int)
    case imageStopped
    case imageFailed(String)
    case imageDeleted(Int)
    case videos([GalleryVideo])
    case videosFailed(String)
    case videoCreated(GalleryVideo)
    case videoFailed(String)
    case videoUpdated(GalleryVideo)
    case videoPreview(Int)
    case videoLost(id: Int, error: String)
    case videoFetched(id: Int, poster: Bool)
    case videoFetchFailed(id: Int, poster: Bool, error: String)
    case videoDeleted(Int)
    case error(String)
    /// A name this app does not know: a newer core.
    case unknown(String)

    private struct Name: CodingKey {
        var stringValue: String
        init(stringValue: String) { self.stringValue = stringValue }
        var intValue: Int? { nil }
        init?(intValue: Int) { nil }
    }
    private struct Text: Decodable { let text: String }
    private struct Failure: Decodable { let error: String }
    private struct Ready: Decodable { let server: String; let core: String }
    private struct Now: Decodable { let now: String }
    private struct Models: Decodable { let models: [ModelInfo] }
    private struct ChatFailure: Decodable { let error: String; let nothing: Bool }
    private struct Link: Decodable { let server: String; let notice: String }
    private struct ID: Decodable { let id: String }
    private struct Started: Decodable { let secs: Int; let status: String }
    private struct Heard: Decodable { let text: String; let lag: Double }
    private struct SpeakLink: Decodable { let state: String; let why: String? }
    private struct OfTake: Decodable { let take: Take }
    private struct SpeakFailure: Decodable { let error: String; let kept: Bool }
    private struct Takes: Decodable { let takes: [Take] }
    private struct Piece: Decodable { let id: String; let text: String }
    private struct TakeFailure: Decodable { let id: String; let error: String }
    private struct OfChat: Decodable { let chat: ChatInfo }
    private struct Chats: Decodable { let chats: [ChatInfo] }
    private struct Opened: Decodable { let id: String; let model: String; let turns: [ChatTurn] }
    private struct Images: Decodable { let images: [GalleryImage] }
    private struct ImageID: Decodable { let id: Int }
    private struct ImageFailure: Decodable { let id: Int; let error: String }
    private struct Step: Decodable { let step: Int; let total: Int }
    private struct Preview: Decodable { let png: String }
    private struct Videos: Decodable { let videos: [GalleryVideo] }
    private struct OfVideo: Decodable { let video: GalleryVideo }
    private struct VideoFile: Decodable { let id: Int; let poster: Bool; let error: String? }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: Name.self)
        guard let key = c.allKeys.first else {
            throw DecodingError.dataCorrupted(.init(codingPath: [], debugDescription: "an event with no name"))
        }
        func body<T: Decodable>(_: T.Type) throws -> T { try c.decode(T.self, forKey: key) }
        switch key.stringValue {
        case "ready": let r = try body(Ready.self); self = .ready(server: r.server, core: r.core)
        case "connected": self = .connected(try body(Connected.self))
        case "connect_failed": self = .connectFailed(try body(Failure.self).error)
        case "path": self = .path(try body(Now.self).now)
        case "models": self = .models(try body(Models.self).models)
        case "models_failed": self = .modelsFailed(try body(Failure.self).error)
        case "piece": self = .piece(try body(Text.self).text)
        case "reply_done": self = .replyDone
        case "chat_failed": let f = try body(ChatFailure.self); self = .chatFailed(error: f.error, nothing: f.nothing)
        case "chat_saved": self = .chatSaved(try body(OfChat.self).chat)
        case "chats": self = .chats(try body(Chats.self).chats)
        case "chat_opened": let o = try body(Opened.self); self = .chatOpened(id: o.id, model: o.model, turns: o.turns)
        case "chat_deleted": self = .chatDeleted(try body(ID.self).id)
        case "chats_failed": self = .chatsFailed(try body(Failure.self).error)
        case "disconnected": self = .disconnected
        case "unpaired": self = .unpaired
        case "unpair_failed": self = .unpairFailed(try body(Failure.self).error)
        case "link": let l = try body(Link.self); self = .link(server: l.server, notice: l.notice)
        case "link_refused": self = .linkRefused(try body(Failure.self).error)
        case "probe_id": self = .probeID(try body(ID.self).id)
        case "probe_started": let s = try body(Started.self); self = .probeStarted(secs: s.secs, status: s.status)
        case "probe_status": self = .probeStatus(try body(Text.self).text)
        case "probe_path": self = .probePath(try body(Text.self).text)
        case "probe_line": self = .probeLine(try body(Text.self).text)
        case "probe_ping": self = .probePing(try body(ProbeTable.self))
        case "probe_done": self = .probeDone(try body(ProbeTable.self))
        case "probe_failed": self = .probeFailed(try body(Failure.self).error)
        case "speak_started": self = .speakStarted(try body(ID.self).id)
        case "speak_settled": let h = try body(Heard.self); self = .speakSettled(text: h.text, lag: h.lag)
        case "speak_partial": let h = try body(Heard.self); self = .speakPartial(text: h.text, lag: h.lag)
        case "speak_labelled": let h = try body(Heard.self); self = .speakLabelled(text: h.text, lag: h.lag)
        case "speak_link": let l = try body(SpeakLink.self); self = .speakLink(state: l.state, why: l.why ?? "")
        case "speak_done": self = .speakDone(try body(OfTake.self).take)
        case "speak_failed": let f = try body(SpeakFailure.self); self = .speakFailed(error: f.error, kept: f.kept)
        case "speak_cancelled": self = .speakCancelled(try body(ID.self).id)
        case "takes": self = .takes(try body(Takes.self).takes)
        case "take_deleted": self = .takeDeleted(try body(ID.self).id)
        case "retranscribe_piece": let p = try body(Piece.self); self = .retranscribePiece(id: p.id, text: p.text)
        case "retranscribe_done": self = .retranscribeDone(try body(OfTake.self).take)
        case "retranscribe_failed": let f = try body(TakeFailure.self); self = .retranscribeFailed(id: f.id, error: f.error)
        case "images": self = .images(try body(Images.self).images)
        case "images_failed": self = .imagesFailed(try body(Failure.self).error)
        case "image_fetched": self = .imageFetched(try body(ImageID.self).id)
        case "image_fetch_failed": let f = try body(ImageFailure.self); self = .imageFetchFailed(id: f.id, error: f.error)
        case "image_step": let s = try body(Step.self); self = .imageStep(step: s.step, total: s.total)
        case "image_preview": self = .imagePreview(try body(Preview.self).png)
        case "image_done": self = .imageDone(try body(ImageID.self).id)
        case "image_stopped": self = .imageStopped
        case "image_failed": self = .imageFailed(try body(Failure.self).error)
        case "image_deleted": self = .imageDeleted(try body(ImageID.self).id)
        case "videos": self = .videos(try body(Videos.self).videos)
        case "videos_failed": self = .videosFailed(try body(Failure.self).error)
        case "video_created": self = .videoCreated(try body(OfVideo.self).video)
        case "video_failed": self = .videoFailed(try body(Failure.self).error)
        case "video_updated": self = .videoUpdated(try body(OfVideo.self).video)
        case "video_preview": self = .videoPreview(try body(ImageID.self).id)
        case "video_lost": let f = try body(ImageFailure.self); self = .videoLost(id: f.id, error: f.error)
        case "video_fetched": let f = try body(VideoFile.self); self = .videoFetched(id: f.id, poster: f.poster)
        case "video_fetch_failed": let f = try body(VideoFile.self); self = .videoFetchFailed(id: f.id, poster: f.poster, error: f.error ?? "")
        case "video_deleted": self = .videoDeleted(try body(ImageID.self).id)
        case "error": self = .error(try body(Failure.self).error)
        default: self = .unknown(key.stringValue)
        }
    }
}
