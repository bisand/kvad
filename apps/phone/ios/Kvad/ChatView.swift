// The chat: the model is the title, and tapping it chooses; the reply
// streams in word by word; the composer rides on the keyboard. The
// conversations are kept on this phone, and listed from the top left.

import SwiftUI
import UIKit

struct ChatView: View {
    @Environment(AppModel.self) private var model
    @State private var choosing = false
    @State private var listing = false
    /// Whether the newest words are in view. While they are, the chat stays
    /// with them as they arrive; scrolled up to read, it stays put.
    @State private var atEnd = true

    var body: some View {
        NavigationStack {
            ScrollViewReader { scroller in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 12) {
                        ForEach(model.bubbles) { BubbleView(bubble: $0) }
                        if !model.chatError.isEmpty {
                            Text(model.chatError)
                                .font(.subheadline)
                                .foregroundStyle(.red)
                                .padding(.horizontal, 16)
                        }
                        Color.clear.frame(height: 1).id("end")
                    }
                    .padding(.vertical, 8)
                }
                .scrollDismissesKeyboard(.interactively)
                .defaultScrollAnchor(.bottom)
                .onScrollGeometryChange(for: Bool.self) { g in
                    g.contentOffset.y + g.containerSize.height >= g.contentSize.height - 40
                } action: { _, now in
                    atEnd = now
                }
                .onChange(of: model.bubbles.last?.text) {
                    if atEnd { scroller.scrollTo("end", anchor: .bottom) }
                }
                .onChange(of: model.bubbles.count) {
                    withAnimation { scroller.scrollTo("end", anchor: .bottom) }
                }
                .overlay {
                    if model.bubbles.isEmpty {
                        ContentUnavailableView {
                            Label("Ask anything", systemImage: "bubble.left.and.bubble.right")
                        } description: {
                            Text(model.model.isEmpty ? "Choose a model at the top to begin." : "It runs on your Mac. Nothing you write leaves the machines you own.")
                        }
                    }
                }
                .safeAreaInset(edge: .bottom) { Composer() }
            }
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .principal) {
                    Button { choosing = true } label: {
                        HStack(spacing: 4) {
                            Text(model.modelName).font(.headline).lineLimit(1)
                            Image(systemName: "chevron.down").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                        }
                        .foregroundStyle(.primary)
                    }
                }
                ToolbarItem(placement: .topBarLeading) {
                    Button { listing = true } label: { Image(systemName: "list.bullet") }
                        .accessibilityLabel("Conversations")
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button { model.newChat() } label: { Image(systemName: "square.and.pencil") }
                        .disabled(model.replying || model.bubbles.isEmpty)
                        .accessibilityLabel("New chat")
                }
            }
            .sheet(isPresented: $choosing) { ModelSheet(title: "Chat models", models: model.chatModels, chosen: Bindable(model).model) }
            .sheet(isPresented: $listing) { ConversationsSheet() }
        }
    }
}

struct BubbleView: View {
    let bubble: Bubble

    var body: some View {
        if bubble.mine {
            Text(bubble.text)
                .foregroundStyle(Color("Ink"))
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
                .background(Color.accentColor, in: RoundedRectangle(cornerRadius: 19, style: .continuous))
                .frame(maxWidth: .infinity, alignment: .trailing)
                .padding(.leading, 56)
                .padding(.trailing, 16)
                .textSelection(.enabled)
        } else {
            // Kvad's side has no bubble: a reply is read, not glanced at,
            // and gets the width of the screen.
            HStack(alignment: .top, spacing: 10) {
                MarkTile(size: 28).clipShape(Circle())
                Group {
                    if bubble.text.isEmpty && bubble.streaming {
                        Text("…")
                    } else {
                        MarkdownText(source: bubble.text + (bubble.streaming ? " ●" : ""))
                    }
                }
                .padding(.top, 3)
                .frame(maxWidth: .infinity, alignment: .leading)
                .textSelection(.enabled)
            }
            .padding(.horizontal, 16)
        }
    }
}

/// A reply's markdown: SwiftUI's parser does the inline marks (bold, italic,
/// code, links, strikethrough); headings, lists, quotes, rules, tables and
/// code fences are taken by line.
struct MarkdownText: View {
    let source: String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(Self.blocks(source).enumerated()), id: \.offset) { _, block in
                switch block {
                case .code(let lang, let code):
                    CodeBlock(lang: lang, code: code)
                case .table(let align, let rows):
                    ScrollView(.horizontal, showsIndicators: false) {
                        Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 6) {
                            ForEach(Array(rows.enumerated()), id: \.offset) { n, row in
                                GridRow {
                                    ForEach(Array(row.enumerated()), id: \.offset) { k, cell in
                                        Text(Self.inline(cell)).fontWeight(n == 0 ? .semibold : nil)
                                            .gridColumnAlignment(k < align.count ? align[k] : .leading)
                                    }
                                }
                                if n == 0 { Divider() }
                            }
                        }
                        .padding(.vertical, 2)
                    }
                case .rule:
                    Divider().padding(.vertical, 4)
                case .heading(let level, let text):
                    Text(Self.inline(text)).font(level == 1 ? .title2.bold() : level == 2 ? .title3.bold() : .headline)
                case .item(let marker, let text):
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(marker).monospacedDigit()
                        Text(Self.inline(text))
                    }
                case .quote(let text):
                    Text(Self.inline(text)).foregroundStyle(.secondary)
                        .padding(.leading, 10)
                        .overlay(alignment: .leading) { Rectangle().fill(.secondary.opacity(0.4)).frame(width: 3) }
                case .paragraph(let text):
                    Text(Self.inline(text))
                }
            }
        }
    }

    enum Block {
        case code(String, String), heading(Int, String), item(String, String), quote(String), paragraph(String)
        case table([HorizontalAlignment], [[String]]), rule
    }

    /// `| a | b |` into its cells, outer pipes dropped.
    static func cells(_ t: String) -> [String] {
        var t = Substring(t)
        if t.hasPrefix("|") { t = t.dropFirst() }
        if t.hasSuffix("|") { t = t.dropLast() }
        return t.split(separator: "|", omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
    }

    static func inline(_ s: String) -> AttributedString {
        (try? AttributedString(markdown: s, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(s)
    }

    static func blocks(_ s: String) -> [Block] {
        var out: [Block] = []
        var para: [String] = []
        var code: [String]? = nil  // non-nil inside a fence; an unclosed one (still streaming) shows as code
        var lang = ""
        func flush() { if !para.isEmpty { out.append(.paragraph(para.joined(separator: "\n"))); para = [] } }
        let lines = s.components(separatedBy: "\n")
        var n = 0
        while n < lines.count {
            let line = lines[n]
            n += 1
            let t = line.trimmingCharacters(in: .whitespaces)
            if code != nil {
                if t.hasPrefix("```") { out.append(.code(lang, code!.joined(separator: "\n"))); code = nil } else { code!.append(line) }
                continue
            }
            if t.hasPrefix("```") { flush(); code = []; lang = t.dropFirst(3).trimmingCharacters(in: .whitespaces); continue }
            if t.isEmpty { flush(); continue }
            if let h = t.firstIndex(where: { $0 != "#" }), (1...6).contains(t.distance(from: t.startIndex, to: h)), t[h] == " " {
                flush(); out.append(.heading(t.distance(from: t.startIndex, to: h), String(t[h...]).trimmingCharacters(in: .whitespaces))); continue
            }
            if t.hasPrefix("> ") { flush(); out.append(.quote(String(t.dropFirst(2)))); continue }
            // A table is a | row, then a |---|:-:| row, then | rows; without the second it is text.
            if t.hasPrefix("|"), n < lines.count {
                let sep = lines[n].trimmingCharacters(in: .whitespaces)
                if sep.hasPrefix("|"), sep.contains("-"), sep.allSatisfy({ "|-: ".contains($0) }) {
                    flush()
                    let align: [HorizontalAlignment] = cells(sep).map {
                        $0.hasPrefix(":") && $0.hasSuffix(":") ? .center : $0.hasSuffix(":") ? .trailing : .leading
                    }
                    var rows = [cells(t)]
                    n += 1
                    while n < lines.count, lines[n].trimmingCharacters(in: .whitespaces).hasPrefix("|") {
                        rows.append(cells(lines[n].trimmingCharacters(in: .whitespaces))); n += 1
                    }
                    out.append(.table(align, rows)); continue
                }
            }
            if t.count >= 3, let f = t.first, "-*_".contains(f), t.allSatisfy({ $0 == f || $0 == " " }) {
                flush(); out.append(.rule); continue
            }
            let indent = String(repeating: "  ", count: (line.count - line.drop(while: { $0 == " " }).count) / 2)
            if t.hasPrefix("- ") || t.hasPrefix("* ") || t.hasPrefix("+ ") {
                var text = String(t.dropFirst(2)), marker = "•"
                if text.hasPrefix("[ ] ") { marker = "☐"; text.removeFirst(4) }
                else if text.hasPrefix("[x] ") || text.hasPrefix("[X] ") { marker = "☑"; text.removeFirst(4) }
                flush(); out.append(.item(indent + marker, text)); continue
            }
            if let dot = t.firstIndex(where: { !$0.isNumber }), dot > t.startIndex,
               t[dot] == "." || t[dot] == ")", t[t.index(after: dot)...].hasPrefix(" ") {
                flush(); out.append(.item(indent + t[...dot], String(t[t.index(dot, offsetBy: 2)...]))); continue
            }
            para.append(line)
        }
        if let code { out.append(.code(lang, code.joined(separator: "\n"))) }
        flush()
        return out
    }
}

/// A fenced block: its language and a Copy button above, the code coloured
/// and scrolling sideways below.
struct CodeBlock: View {
    let lang: String
    let code: String
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(lang.split(separator: " ").first.map { $0.lowercased() } ?? "text")
                Spacer()
                Button(copied ? "Copied" : "Copy") {
                    UIPasteboard.general.string = code
                    copied = true
                    Task { try? await Task.sleep(for: .seconds(1.5)); copied = false }
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .padding(.horizontal, 10)
            .padding(.top, 6)
            ScrollView(.horizontal, showsIndicators: false) {
                Text(Highlight.attributed(code, lang: lang)).font(.system(.callout, design: .monospaced)).padding(10)
            }
        }
        .background(Color.secondary.opacity(0.12), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
    }
}

/// The message box, as tall as its lines up to five, and the send or stop
/// button beside it.
struct Composer: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        HStack(alignment: .bottom, spacing: 8) {
            TextField("Message", text: $model.draft, axis: .vertical)
                .lineLimit(1...5)
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 19, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 19, style: .continuous).stroke(Color(.separator), lineWidth: 0.5))
            if model.replying {
                Button { model.stop() } label: {
                    Image(systemName: "stop.fill")
                        .font(.system(size: 14, weight: .bold))
                        .frame(width: 34, height: 34)
                        .background(.fill.secondary, in: Circle())
                }
                .foregroundStyle(.primary)
                .accessibilityLabel("Stop")
            } else {
                Button { model.send() } label: {
                    Image(systemName: "arrow.up")
                        .font(.system(size: 16, weight: .bold))
                        .frame(width: 34, height: 34)
                        .background(Color.accentColor, in: Circle())
                }
                .foregroundStyle(Color("Ink"))
                .disabled(model.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || model.model.isEmpty)
                .accessibilityLabel("Send")
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(.bar)
    }
}

/// Models of one kind, to choose the one a screen asks.
struct ModelSheet: View {
    let title: String
    let models: [ModelInfo]
    @Binding var chosen: String
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List(models) { m in
                Button {
                    chosen = m.id
                    dismiss()
                } label: {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(m.name).foregroundStyle(.primary)
                            Text(m.resident ? "\(m.owner) · in memory" : m.owner)
                                .font(.subheadline)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        if m.id == chosen {
                            Image(systemName: "checkmark").fontWeight(.semibold)
                        }
                    }
                }
            }
            .overlay {
                if models.isEmpty {
                    ContentUnavailableView("No \(title.lowercased())", systemImage: "square.stack.3d.up", description: Text("Pull one on the Mac with kvad pull."))
                }
            }
            .navigationTitle(title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .refreshable { await model.refreshModels() }
        }
        .presentationDetents([.medium, .large])
    }
}

/// The conversations on this phone, the latest first: one to go on with, or
/// a new one.
struct ConversationsSheet: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                ForEach(model.conversations) { chat in
                    Button {
                        model.openChat(chat)
                        dismiss()
                    } label: {
                        HStack {
                            VStack(alignment: .leading, spacing: 3) {
                                Text(chat.title.isEmpty ? "Untitled" : chat.title).foregroundStyle(.primary).lineLimit(2)
                                Text("\(chat.date.formatted(.relative(presentation: .named))) · \(ModelInfo(id: chat.model, kind: "", resident: false).name)")
                                    .font(.subheadline)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                            Spacer()
                            if chat.id == model.chatID {
                                Image(systemName: "checkmark").fontWeight(.semibold).foregroundStyle(.tint)
                            }
                        }
                        .contentShape(Rectangle())
                    }
                    // A row reads as text, not as a gold button.
                    .buttonStyle(.plain)
                    .disabled(model.replying)
                    .swipeActions {
                        Button("Delete", role: .destructive) { model.deleteChat(chat) }
                    }
                }
            }
            .overlay {
                if model.conversations.isEmpty {
                    ContentUnavailableView("No conversations yet", systemImage: "bubble.left.and.bubble.right", description: Text("They are kept on this phone, and nowhere else."))
                }
            }
            .navigationTitle("Conversations")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        model.newChat()
                        dismiss()
                    } label: { Label("New chat", systemImage: "square.and.pencil") }
                    .disabled(model.replying)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .onAppear { model.loadChats() }
        }
        .presentationDetents([.medium, .large])
    }
}
