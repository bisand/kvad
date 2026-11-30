// Create: images and videos made on the Mac and kept there. The model is the
// title, as in Chat; the prompt box rides on the keyboard with the shape
// beside it. The picture being drawn shows its rough preview step by step at
// the top of the gallery, which is the server's own, newest first. A video
// takes minutes and is the Mac's job: it is a tile in the gallery from the
// moment it is asked for, sharpening as it is made, whether or not the app
// is open to watch.

import AVKit
import ImageIO
import SwiftUI

/// A video by its id: what is shown of it changes as it is made, so its
/// page looks it up rather than keep a copy.
private struct VideoRef: Hashable { let id: Int }

struct CreateView: View {
    @Environment(AppModel.self) private var model
    @State private var choosing = false
    private let columns = [GridItem(.adaptive(minimum: 110), spacing: 2)]

    var body: some View {
        @Bindable var model = model
        NavigationStack {
            ScrollView {
                VStack(spacing: 12) {
                    if model.createKind == .image && model.painting { Painting() }
                    if !model.createError.isEmpty {
                        Text(model.createError)
                            .font(.subheadline)
                            .foregroundStyle(.red)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 16)
                    }
                    LazyVGrid(columns: columns, spacing: 2) {
                        if model.createKind == .image {
                            ForEach(model.images) { image in
                                NavigationLink(value: image) { ImageTile(image: image) }
                                    .buttonStyle(.plain)
                            }
                        } else {
                            ForEach(model.videos) { video in
                                NavigationLink(value: VideoRef(id: video.id)) { VideoTile(video: video) }
                                    .buttonStyle(.plain)
                            }
                        }
                    }
                    // A grid of its own for each: images and videos share
                    // ids, and one grid showed the other's tiles by them.
                    .id(model.createKind)
                }
                .padding(.top, 8)
            }
            .overlay {
                if model.createKind == .image && model.images.isEmpty && !model.painting {
                    ContentUnavailableView {
                        Label(model.imageModels.isEmpty ? "No image models" : "Make an image", systemImage: "sparkles")
                    } description: {
                        Text(model.imageModels.isEmpty
                            ? "Pull one on the Mac, like kvad pull stabilityai/sdxl-turbo."
                            : "Describe it below. It is drawn on your Mac, and kept there.")
                    }
                } else if model.createKind == .video && model.videos.isEmpty {
                    ContentUnavailableView {
                        Label(model.videoModels.isEmpty ? "No video models" : "Make a video", systemImage: "film")
                    } description: {
                        Text(model.videoModels.isEmpty
                            ? "Pull one on the Mac, like kvad pull Lightricks/LTX-2.5."
                            : "Describe it below. Your Mac makes it in a few minutes, and goes on if you leave.")
                    }
                }
            }
            .scrollDismissesKeyboard(.interactively)
            .refreshable {
                if model.createKind == .image { model.loadImages() } else { model.resumeVideos(); model.loadVideos() }
                await model.refreshModels()
            }
            .safeAreaInset(edge: .top, spacing: 0) {
                Picker("Make", selection: $model.createKind) {
                    Text("Images").tag(CreateKind.image)
                    Text("Videos").tag(CreateKind.video)
                }
                .pickerStyle(.segmented)
                .padding(.horizontal, 16)
                .padding(.bottom, 8)
                .background(.bar)
            }
            .safeAreaInset(edge: .bottom) { PromptBar() }
            .navigationBarTitleDisplayMode(.inline)
            .navigationDestination(for: GalleryImage.self) { ImageDetail(image: $0) }
            .navigationDestination(for: VideoRef.self) { VideoDetail(id: $0.id) }
            .toolbar {
                ToolbarItem(placement: .principal) {
                    Button { choosing = true } label: {
                        HStack(spacing: 4) {
                            Text(model.createKind == .image ? model.imageModelName : model.videoModelName).font(.headline).lineLimit(1)
                            Image(systemName: "chevron.down").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                        }
                        .foregroundStyle(.primary)
                    }
                }
            }
            .sheet(isPresented: $choosing) {
                if model.createKind == .image {
                    ModelSheet(title: "Image models", models: model.imageModels, chosen: $model.imageModel)
                } else {
                    ModelSheet(title: "Video models", models: model.videoModels, chosen: $model.videoModel)
                }
            }
        }
    }
}

/// The image being drawn: its preview as it sharpens, how far it is, and
/// what was asked for.
private struct Painting: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Color(.secondarySystemBackground)
                .aspectRatio(model.paintShape.ratio, contentMode: .fit)
                // A width, not a height: a scroll view leaves height open.
                .frame(maxWidth: 360 * model.paintShape.ratio)
                .overlay {
                    if let preview = model.paintPreview {
                        Image(uiImage: preview).resizable().interpolation(.medium).scaledToFill()
                    } else {
                        ProgressView()
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                .frame(maxWidth: .infinity)
            ProgressView(value: Double(model.paintStep), total: Double(max(model.paintTotal, 1)))
            HStack {
                // After the last step the Mac still decodes the picture: 13 s
                // for sdxl-turbo at 832x1216, where its one step takes 2.
                Text(model.paintTotal == 0 ? "Waiting for the Mac…"
                    : model.paintStep >= model.paintTotal ? "Finishing…"
                    : "Step \(model.paintStep) of \(model.paintTotal)")
                Spacer()
                Text(model.imageModelName)
            }
            .font(.footnote)
            .foregroundStyle(.secondary)
            .monospacedDigit()
            Text(model.paintPrompt).font(.subheadline).lineLimit(2)
        }
        .padding(.horizontal, 16)
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Making \(model.paintPrompt)")
    }
}

/// The prompt, the shape, and the create or stop button.
private struct PromptBar: View {
    @Environment(AppModel.self) private var model

    private var video: Bool { model.createKind == .video }
    private var prompt: String { video ? model.videoPrompt : model.imagePrompt }

    var body: some View {
        @Bindable var model = model
        HStack(alignment: .bottom, spacing: 8) {
            Menu {
                Picker("Shape", selection: $model.imageShape) {
                    ForEach(ImageShape.allCases, id: \.self) { Label($0.name, systemImage: $0.symbol) }
                }
            } label: {
                Image(systemName: model.imageShape.symbol)
                    .font(.system(size: 16, weight: .semibold))
                    .frame(width: 34, height: 34)
                    .background(.fill.secondary, in: Circle())
                    .foregroundStyle(.primary)
            }
            .accessibilityLabel("Shape, \(model.imageShape.name)")
            TextField(video ? "Describe a video" : "Describe an image", text: video ? $model.videoPrompt : $model.imagePrompt, axis: .vertical)
                .lineLimit(1...5)
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 19, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 19, style: .continuous).stroke(Color(.separator), lineWidth: 0.5))
            if !video && model.painting {
                Button { model.stopImage() } label: {
                    Image(systemName: "stop.fill")
                        .font(.system(size: 14, weight: .bold))
                        .frame(width: 34, height: 34)
                        .background(.fill.secondary, in: Circle())
                }
                .foregroundStyle(.primary)
                .accessibilityLabel("Stop")
            } else {
                Button { video ? model.createVideo() : model.createImage() } label: {
                    Group {
                        if video && model.asking { ProgressView().tint(Color("Ink")) } else { Image(systemName: "sparkles") }
                    }
                    .font(.system(size: 16, weight: .bold))
                    .frame(width: 34, height: 34)
                    .background(Color.accentColor, in: Circle())
                }
                .foregroundStyle(Color("Ink"))
                .disabled(prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || (video ? model.videoModel.isEmpty || model.asking : model.imageModel.isEmpty))
                .accessibilityLabel("Create")
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(.bar)
    }
}

/// One image in the gallery, square, fetched onto the phone the first time
/// it is shown.
private struct ImageTile: View {
    let image: GalleryImage
    @Environment(AppModel.self) private var model
    @State private var thumb: UIImage?

    var body: some View {
        Color(.secondarySystemBackground)
            .aspectRatio(1, contentMode: .fit)
            .overlay {
                if let thumb { Image(uiImage: thumb).resizable().scaledToFill() }
            }
            .clipped()
            .contentShape(Rectangle())
            .task(id: model.imagesHere.contains(image.id)) {
                if model.imagesHere.contains(image.id) {
                    thumb = await picture(model.imageFile(image.id), side: 330)
                } else {
                    model.fetchImage(image.id)
                }
            }
            .accessibilityLabel(image.prompt)
    }
}

/// One image, with how it was made, to share, save, make again or delete.
private struct ImageDetail: View {
    let image: GalleryImage
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @State private var picture: UIImage?
    @State private var deleting = false

    var body: some View {
        List {
            Section {
                Color(.secondarySystemBackground)
                    .aspectRatio(CGFloat(image.width) / CGFloat(max(image.height, 1)), contentMode: .fit)
                    .overlay {
                        if let picture { Image(uiImage: picture).resizable().scaledToFit() } else { ProgressView() }
                    }
                    .listRowInsets(EdgeInsets())
                    .accessibilityLabel(image.prompt)
            }
            Section("Prompt") {
                Text(image.prompt).textSelection(.enabled)
            }
            Section {
                LabeledContent("Model", value: image.modelName)
                LabeledContent("Size", value: "\(image.width) × \(image.height)")
                LabeledContent("Steps", value: "\(image.steps)")
                LabeledContent("Seed", value: "\(image.seed)")
                LabeledContent("Made in", value: image.secs.formatted(.number.precision(.fractionLength(1))) + " s")
            }
            Section {
                Button("Use this prompt", systemImage: "text.cursor") {
                    model.imagePrompt = image.prompt
                    dismiss()
                }
                Button("Make another", systemImage: "sparkles") {
                    model.imagePrompt = image.prompt
                    if model.imageModels.contains(where: { $0.id == image.model }) { model.imageModel = image.model }
                    model.createImage()
                    dismiss()
                }
                .disabled(model.painting)
                Button("Delete", systemImage: "trash", role: .destructive) { deleting = true }
                    .confirmationDialog("Delete this image from your Mac?", isPresented: $deleting, titleVisibility: .visible) {
                        Button("Delete", role: .destructive) {
                            model.deleteImage(image)
                            dismiss()
                        }
                    } message: {
                        Text("The Mac keeps the only copy. It cannot be made back.")
                    }
            }
        }
        .navigationTitle(image.modelName)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                ShareLink(item: model.imageFile(image.id), preview: SharePreview(image.prompt, image: Image(uiImage: picture ?? UIImage())))
                    .disabled(picture == nil)
            }
        }
        .task(id: model.imagesHere.contains(image.id)) {
            if model.imagesHere.contains(image.id) {
                picture = await Kvad.picture(model.imageFile(image.id), side: 2048)
            } else {
                model.fetchImage(image.id)
            }
        }
    }
}

/// One video in the gallery, square: its poster frame once it is made, and
/// while it is made the latest step's rough look under how far along it is.
private struct VideoTile: View {
    let video: GalleryVideo
    @Environment(AppModel.self) private var model
    @State private var thumb: UIImage?

    var body: some View {
        Color(.secondarySystemBackground)
            .aspectRatio(1, contentMode: .fit)
            .overlay {
                if let thumb, video.done {
                    Image(uiImage: thumb).resizable().scaledToFill()
                } else if let preview = model.videoPreviews[video.id] {
                    Image(uiImage: preview).resizable().interpolation(.medium).scaledToFill().opacity(0.6)
                }
            }
            .clipped()
            .overlay {
                if video.live {
                    VStack(spacing: 6) {
                        Ring(progress: Double(video.progress) / 100).frame(width: 34, height: 34)
                        Text(video.status == "queued" ? "Waiting" : "\(video.progress)%")
                            .font(.caption.weight(.semibold)).monospacedDigit()
                    }
                } else if !video.done {
                    Image(systemName: "exclamationmark.triangle.fill").font(.title2).foregroundStyle(.secondary)
                }
            }
            .overlay(alignment: .bottomLeading) {
                if video.done {
                    Label(video.seconds.map { "\($0) s" } ?? "", systemImage: "play.fill")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.white)
                        .shadow(radius: 2)
                        .padding(6)
                }
            }
            .contentShape(Rectangle())
            .task(id: "\(video.done) \(model.postersHere.contains(video.id))") {
                guard video.done else { return }
                if model.postersHere.contains(video.id) {
                    thumb = await picture(model.posterFile(video.id), side: 330)
                } else {
                    model.fetchVideo(video.id, poster: true)
                }
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(video.prompt)
            .accessibilityValue(video.live ? "Being made, \(video.progress) percent" : video.done ? "Video" : "Failed")
    }
}

/// How far along a video is, as a ring.
private struct Ring: View {
    let progress: Double

    var body: some View {
        ZStack {
            Circle().stroke(.white.opacity(0.25), lineWidth: 4)
            Circle().trim(from: 0, to: max(progress, 0.02))
                .stroke(Color.accentColor, style: StrokeStyle(lineWidth: 4, lineCap: .round))
                .rotationEffect(.degrees(-90))
                .animation(.easeOut, value: progress)
        }
    }
}

/// One video: playing once it is made, how far along while it is, and how
/// it was made, to share, make again or delete.
private struct VideoDetail: View {
    let id: Int
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @State private var player: AVPlayer?
    @State private var poster: UIImage?
    @State private var deleting = false

    var body: some View {
        if let video = model.videos.first(where: { $0.id == id }) {
            page(video)
        } else {
            ContentUnavailableView("Deleted", systemImage: "trash", description: Text("This video is no longer on your Mac."))
        }
    }

    private func page(_ video: GalleryVideo) -> some View {
        List {
            Section {
                Color.black
                    .aspectRatio(CGFloat(max(video.width, 1)) / CGFloat(max(video.height, 1)), contentMode: .fit)
                    .overlay {
                        if let player {
                            VideoPlayer(player: player)
                        } else if video.done {
                            if let poster { Image(uiImage: poster).resizable().scaledToFit() }
                            ProgressView().tint(.white)
                        } else if video.live {
                            if let preview = model.videoPreviews[video.id] {
                                Image(uiImage: preview).resizable().interpolation(.medium).scaledToFit().opacity(0.6)
                            }
                            Ring(progress: Double(video.progress) / 100).frame(width: 44, height: 44)
                        } else {
                            Image(systemName: "exclamationmark.triangle.fill").font(.largeTitle).foregroundStyle(.secondary)
                        }
                    }
                    .listRowInsets(EdgeInsets())
                    .accessibilityLabel(video.prompt)
            } footer: {
                if video.live {
                    Text(video.status == "queued"
                        ? "Waiting for the Mac. It goes on with it if you leave, and the video will be here."
                        : "\(video.phase.isEmpty ? "Making it" : video.phase.capitalized), \(video.progress)%. The Mac goes on with it if you leave.")
                } else if let error = video.error {
                    Text(error).foregroundStyle(.red)
                }
            }
            Section("Prompt") {
                Text(video.prompt).textSelection(.enabled)
            }
            Section {
                LabeledContent("Model", value: video.modelName)
                LabeledContent("Size", value: "\(video.width) × \(video.height)")
                LabeledContent("Length", value: video.seconds.map { "\($0) s at \(video.fps) fps" } ?? "Chosen from the prompt")
                if video.done { LabeledContent("Seed", value: "\(video.seed)") }
            }
            Section {
                Button("Use this prompt", systemImage: "text.cursor") {
                    model.videoPrompt = video.prompt
                    dismiss()
                }
                Button("Make another", systemImage: "sparkles") {
                    model.videoPrompt = video.prompt
                    if model.videoModels.contains(where: { $0.id == video.model }) { model.videoModel = video.model }
                    model.createVideo()
                    dismiss()
                }
                .disabled(model.asking)
                Button(video.live ? "Stop and delete" : "Delete", systemImage: "trash", role: .destructive) { deleting = true }
                    .confirmationDialog(video.live ? "Stop this video and delete it?" : "Delete this video from your Mac?", isPresented: $deleting, titleVisibility: .visible) {
                        Button(video.live ? "Stop and delete" : "Delete", role: .destructive) {
                            model.deleteVideo(video)
                            dismiss()
                        }
                    } message: {
                        Text(video.live ? "The Mac stops making it." : "The Mac keeps the only copy. It cannot be made back.")
                    }
            }
        }
        .navigationTitle(video.modelName)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                ShareLink(item: model.clipFile(video.id), preview: SharePreview(video.prompt, image: Image(uiImage: poster ?? UIImage())))
                    .disabled(player == nil)
            }
        }
        .task(id: "\(video.done) \(model.clipsHere.contains(id)) \(model.postersHere.contains(id))") {
            guard video.done else { return }
            if model.postersHere.contains(id) {
                if poster == nil { poster = await picture(model.posterFile(id), side: 1024) }
            } else {
                model.fetchVideo(id, poster: true)
            }
            if model.clipsHere.contains(id) {
                if player == nil {
                    player = AVPlayer(url: model.clipFile(id))
                    player?.play()
                }
            } else {
                model.fetchVideo(id, poster: false)
            }
        }
        .onDisappear { player?.pause() }
    }
}

/// The PNG at `file`, at most `side` pixels on its longer side, decoded off
/// the main thread: a 1024-pixel image is 4 MB decoded, too much for a grid.
func picture(_ file: URL, side: Int) async -> UIImage? {
    let image = await Task.detached(priority: .userInitiated) { () -> CGImage? in
        guard let source = CGImageSourceCreateWithURL(file as CFURL, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: side,
            kCGImageSourceCreateThumbnailWithTransform: true,
        ]
        return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
    }.value
    return image.map(UIImage.init(cgImage:))
}
