// Create: images made on the Mac and kept there. The model is the title, as
// in Chat; the prompt box rides on the keyboard with the shape beside it;
// the picture being drawn shows its rough preview step by step at the top
// of the gallery, which is the server's own, newest first.

import ImageIO
import SwiftUI

struct CreateView: View {
    @Environment(AppModel.self) private var model
    @State private var choosing = false
    private let columns = [GridItem(.adaptive(minimum: 110), spacing: 2)]

    var body: some View {
        @Bindable var model = model
        NavigationStack {
            ScrollView {
                VStack(spacing: 12) {
                    if model.painting { Painting() }
                    if !model.createError.isEmpty {
                        Text(model.createError)
                            .font(.subheadline)
                            .foregroundStyle(.red)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 16)
                    }
                    LazyVGrid(columns: columns, spacing: 2) {
                        ForEach(model.images) { image in
                            NavigationLink(value: image) { ImageTile(image: image) }
                                .buttonStyle(.plain)
                        }
                    }
                }
                .padding(.top, 8)
            }
            .overlay {
                if model.images.isEmpty && !model.painting {
                    ContentUnavailableView {
                        Label(model.imageModels.isEmpty ? "No image models" : "Make an image", systemImage: "sparkles")
                    } description: {
                        Text(model.imageModels.isEmpty
                            ? "Pull one on the Mac, like kvad pull stabilityai/sdxl-turbo."
                            : "Describe it below. It is drawn on your Mac, and kept there.")
                    }
                }
            }
            .scrollDismissesKeyboard(.interactively)
            .refreshable {
                model.loadImages()
                await model.refreshModels()
            }
            .safeAreaInset(edge: .bottom) { PromptBar() }
            .navigationBarTitleDisplayMode(.inline)
            .navigationDestination(for: GalleryImage.self) { ImageDetail(image: $0) }
            .toolbar {
                ToolbarItem(placement: .principal) {
                    Button { choosing = true } label: {
                        HStack(spacing: 4) {
                            Text(model.imageModelName).font(.headline).lineLimit(1)
                            Image(systemName: "chevron.down").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                        }
                        .foregroundStyle(.primary)
                    }
                }
            }
            .sheet(isPresented: $choosing) { ModelSheet(title: "Image models", models: model.imageModels, chosen: $model.imageModel) }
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
            TextField("Describe an image", text: $model.imagePrompt, axis: .vertical)
                .lineLimit(1...5)
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 19, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 19, style: .continuous).stroke(Color(.separator), lineWidth: 0.5))
            if model.painting {
                Button { model.stopImage() } label: {
                    Image(systemName: "stop.fill")
                        .font(.system(size: 14, weight: .bold))
                        .frame(width: 34, height: 34)
                        .background(.fill.secondary, in: Circle())
                }
                .foregroundStyle(.primary)
                .accessibilityLabel("Stop")
            } else {
                Button { model.createImage() } label: {
                    Image(systemName: "sparkles")
                        .font(.system(size: 16, weight: .bold))
                        .frame(width: 34, height: 34)
                        .background(Color.accentColor, in: Circle())
                }
                .foregroundStyle(Color("Ink"))
                .disabled(model.imagePrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || model.imageModel.isEmpty)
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
