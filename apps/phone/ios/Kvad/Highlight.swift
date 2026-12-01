import SwiftUI
import UIKit

/// Colours a fenced code block by a small hand-written scan: comments,
/// strings, numbers, keywords, type names and keys. Not a parser, so it is
/// wrong only at the edges (string interpolation, nested comments, heredocs),
/// which is fine for reading a reply.
enum Highlight {
    enum Kind { case plain, keyword, type, literal, string, comment, key, added, removed, meta }

    struct Language {
        var keywords: Set<String> = []
        var builtins: Set<String> = []   // coloured as types: int, u8, string
        var literals: Set<String> = []
        var line: [String] = []          // line comment openers
        var block: (String, String)? = nil
        var quotes: Set<Character> = ["\"", "'"]
        var triple = false               // """ and ''' strings
        var caseless = false             // SQL, Dockerfile
        var types = true                 // a Capitalised word is a type
        var keyMarks: Set<Character> = [] // `name:` or `name =` is a key (data formats)
        var dashes = false               // - inside words (CSS, YAML, HTML)
        var tags = false                 // <name and </name; quotes only inside a tag
        var variables = false            // $name, ${name}
        var directives = false           // #include, #if at a line's start
        var shortChars = false           // ' only around one character (Rust lifetimes)
    }

    static func attributed(_ code: String, lang: String) -> AttributedString {
        var out = AttributedString()
        for (text, kind) in tokens(code, lang: lang) {
            var a = AttributedString(text)
            if let c = color(kind) { a.foregroundColor = c }
            out += a
        }
        return out
    }

    /// The code cut into coloured runs; joined, they are the code unchanged.
    static func tokens(_ code: String, lang: String) -> [(String, Kind)] {
        let name = String(lang.lowercased().prefix { $0.isLetter || $0.isNumber || $0 == "+" || $0 == "#" })
        if name == "diff" || name == "patch" { return diff(code) }
        guard let l = languages[aliases[name] ?? name] else { return [(code, .plain)] }
        let c = Array(code)
        var out: [(String, Kind)] = []
        var plain = ""
        func emit(_ s: ArraySlice<Character>, _ k: Kind) {
            if k == .plain { plain += String(s); return }
            if !plain.isEmpty { out.append((plain, .plain)); plain = "" }
            out.append((String(s), k))
        }
        func at(_ s: String, _ i: Int) -> Bool {
            let s = Array(s)
            return i + s.count <= c.count && Array(c[i..<i + s.count]) == s
        }
        func find(_ s: String, from: Int) -> Int? {
            var j = from
            while j < c.count { if at(s, j) { return j + s.count }; j += 1 }
            return nil
        }
        func lineStart(_ i: Int) -> Bool {
            var j = i - 1
            while j >= 0, c[j] == " " || c[j] == "\t" { j -= 1 }
            return j < 0 || c[j] == "\n"
        }
        func nextMark(_ j: Int) -> Character? {
            var j = j
            while j < c.count, c[j] == " " || c[j] == "\t" { j += 1 }
            return j < c.count ? c[j] : nil
        }
        func wordChar(_ ch: Character) -> Bool { ch.isLetter || ch.isNumber || ch == "_" || (l.dashes && ch == "-") }

        var inTag = false
        var i = 0
        while i < c.count {
            let ch = c[i]
            if let b = l.block, at(b.0, i) {
                let end = find(b.1, from: i + b.0.count) ?? c.count
                emit(c[i..<end], .comment); i = end; continue
            }
            if l.directives, ch == "#", lineStart(i) {
                var j = i + 1
                while j < c.count, c[j].isLetter { j += 1 }
                emit(c[i..<j], .keyword); i = j; continue
            }
            // A # comment needs a space before it, so bash's $# and CSS colours stay code.
            if l.line.contains(where: { at($0, i) && ($0 != "#" || i == 0 || c[i - 1].isWhitespace) }) {
                var j = i
                while j < c.count, c[j] != "\n" { j += 1 }
                emit(c[i..<j], .comment); i = j; continue
            }
            if l.quotes.contains(ch), !l.tags || inTag {
                var end: Int
                if l.triple, at(String(repeating: ch, count: 3), i) {
                    end = find(String(repeating: ch, count: 3), from: i + 3) ?? c.count
                } else {
                    var j = i + 1
                    while j < c.count, c[j] != ch {
                        if c[j] == "\\" { j += 1 } else if c[j] == "\n" && ch != "`" { break }
                        j += 1
                    }
                    end = min(j + 1, c.count)
                }
                if l.shortChars, ch == "'", end - i != 3, i + 1 < c.count, c[i + 1] != "\\" {
                    emit(c[i...i], .plain); i += 1; continue
                }
                let key = nextMark(end).map(l.keyMarks.contains) ?? false
                emit(c[i..<end], key ? .key : .string); i = end; continue
            }
            if ch.isASCII, ch.isNumber {
                var j = i + 1
                while j < c.count, c[j].isLetter || c[j].isNumber || c[j] == "_"
                        || (c[j] == "." && j + 1 < c.count && c[j + 1].isNumber) { j += 1 }
                emit(c[i..<j], .literal); i = j; continue
            }
            if l.variables, ch == "$", i + 1 < c.count {
                var j = i + 1
                if c[j] == "{" { j = find("}", from: j) ?? c.count } else { while j < c.count, wordChar(c[j]) && c[j] != "-" { j += 1 } }
                if j > i + 1 { emit(c[i..<j], .key); i = j; continue }
            }
            if ch.isLetter || ch == "_" {
                var j = i + 1
                while j < c.count, wordChar(c[j]) { j += 1 }
                let word = String(c[i..<j])
                let w = l.caseless ? word.lowercased() : word
                let kind: Kind
                if l.tags, i > 0, c[i - 1] == "<" || (c[i - 1] == "/" && i > 1 && c[i - 2] == "<") { kind = .keyword }
                else if let m = nextMark(j), l.keyMarks.contains(m), m != ":" || nextMark(j + 1) != ":" { kind = .key }
                else if l.keywords.contains(w) { kind = .keyword }
                else if l.literals.contains(w) { kind = .literal }
                else if l.builtins.contains(w) || (l.types && ch.isUppercase) { kind = .type }
                else { kind = .plain }
                emit(c[i..<j], kind); i = j; continue
            }
            if l.tags { if ch == "<" { inTag = true } else if ch == ">" { inTag = false } }
            emit(c[i...i], .plain); i += 1
        }
        if !plain.isEmpty { out.append((plain, .plain)) }
        return out
    }

    static func diff(_ code: String) -> [(String, Kind)] {
        code.split(separator: "\n", omittingEmptySubsequences: false).enumerated().map { n, line in
            let kind: Kind = line.hasPrefix("+++") || line.hasPrefix("---") ? .comment
                : line.hasPrefix("@@") ? .meta : line.hasPrefix("+") ? .added : line.hasPrefix("-") ? .removed : .plain
            return ((n == 0 ? "" : "\n") + line, kind)
        }
    }

    static func color(_ k: Kind) -> Color? {
        switch k {
        case .plain: nil
        case .keyword: tint(0x9B2393, 0xFC5FA3)
        case .type: tint(0x0B4F79, 0x5DD8FF)
        case .literal, .meta: tint(0x1C00CF, 0xD0BF69)
        case .string: tint(0xC41A16, 0xFC6A5D)
        case .comment: tint(0x5D6C79, 0x7F8C98)
        case .key: tint(0x326D74, 0x67B7A4)
        case .added: tint(0x2E7D32, 0x81C784)
        case .removed: tint(0xC62828, 0xEF9A9A)
        }
    }

    static func tint(_ light: UInt32, _ dark: UInt32) -> Color {
        func rgb(_ v: UInt32) -> UIColor {
            UIColor(red: CGFloat(v >> 16 & 0xFF) / 255, green: CGFloat(v >> 8 & 0xFF) / 255, blue: CGFloat(v & 0xFF) / 255, alpha: 1)
        }
        return Color(uiColor: UIColor { $0.userInterfaceStyle == .dark ? rgb(dark) : rgb(light) })
    }

    // What models write after the fence, mapped to a language below.
    static let aliases: [String: String] = [
        "rs": "rust", "py": "python", "python3": "python", "js": "javascript", "jsx": "javascript", "mjs": "javascript",
        "node": "javascript", "ts": "typescript", "tsx": "typescript", "golang": "go", "h": "c", "c++": "cpp", "cc": "cpp",
        "cxx": "cpp", "hpp": "cpp", "kt": "kotlin", "kts": "kotlin", "cs": "csharp", "c#": "csharp", "rb": "ruby",
        "sh": "bash", "shell": "bash", "zsh": "bash", "console": "bash", "shellscript": "bash", "jsonc": "json", "json5": "json",
        "yml": "yaml", "ini": "toml", "cfg": "toml", "conf": "toml", "html": "xml", "svg": "xml", "plist": "xml", "xhtml": "xml",
        "vue": "xml", "svelte": "xml", "scss": "css", "less": "css", "docker": "dockerfile", "objc": "c", "objective": "c",
    ]

    static func words(_ s: String) -> Set<String> { Set(s.split(separator: " ").map(String.init)) }

    static let languages: [String: Language] = {
        let cLine = ["//"], cBlock = ("/*", "*/")
        var l: [String: Language] = [:]
        l["swift"] = Language(
            keywords: words("actor any as associatedtype async await break case catch class continue default defer deinit do else enum extension fallthrough fileprivate final for func guard if import in init inout internal is let mutating nonisolated open operator override private protocol public repeat rethrows return self Self some static struct subscript super switch throw throws try typealias var weak where while"),
            literals: words("true false nil"), line: cLine, block: cBlock, quotes: ["\""], triple: true)
        l["rust"] = Language(
            keywords: words("as async await break const continue crate dyn else enum extern fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait type unsafe use where while"),
            builtins: words("i8 i16 i32 i64 i128 isize u8 u16 u32 u64 u128 usize f32 f64 bool char str"),
            literals: words("true false"), line: cLine, block: cBlock, shortChars: true)
        l["python"] = Language(
            keywords: words("and as assert async await break case class continue def del elif else except finally for from global if import in is lambda match nonlocal not or pass raise return self try while with yield"),
            builtins: words("int float str bool list dict set tuple bytes object"),
            literals: words("True False None"), line: ["#"], triple: true)
        let js = "async await break case catch class const continue debugger default delete do else export extends finally for from function get if import in instanceof let new of return set static super switch this throw try typeof var void while with yield"
        let jsLiterals = words("true false null undefined NaN Infinity")
        l["javascript"] = Language(keywords: words(js), literals: jsLiterals, line: cLine, block: cBlock, quotes: ["\"", "'", "`"])
        l["typescript"] = Language(
            keywords: words(js + " abstract as declare enum implements interface keyof namespace private protected public readonly type"),
            builtins: words("string number boolean any unknown never void object bigint symbol"),
            literals: jsLiterals, line: cLine, block: cBlock, quotes: ["\"", "'", "`"])
        l["go"] = Language(
            keywords: words("break case chan const continue default defer else fallthrough for func go goto if import interface map package range return select struct switch type var"),
            builtins: words("bool byte complex64 complex128 error float32 float64 int int8 int16 int32 int64 rune string uint uint8 uint16 uint32 uint64 uintptr any"),
            literals: words("true false nil iota"), line: cLine, block: cBlock, quotes: ["\"", "'", "`"], types: false)
        let c = "auto break case const continue default do else enum extern for goto if inline register restrict return sizeof static struct switch typedef union volatile while"
        let cTypes = "void char short int long float double signed unsigned bool size_t ssize_t int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t FILE"
        l["c"] = Language(keywords: words(c), builtins: words(cTypes), literals: words("true false NULL"),
                          line: cLine, block: cBlock, types: false, directives: true)
        l["cpp"] = Language(
            keywords: words(c + " class namespace template typename public private protected virtual override new delete this using try catch throw constexpr operator friend explicit noexcept final mutable static_cast dynamic_cast reinterpret_cast const_cast co_await co_return"),
            builtins: words(cTypes + " auto"), literals: words("true false nullptr NULL"), line: cLine, block: cBlock, directives: true)
        l["java"] = Language(
            keywords: words("abstract assert break case catch class continue default do else enum extends final finally for if implements import instanceof interface native new package private protected public record return static super switch synchronized this throw throws try var void volatile while yield"),
            builtins: words("boolean byte char double float int long short"),
            literals: words("true false null"), line: cLine, block: cBlock, quotes: ["\"", "'"], triple: true)
        l["kotlin"] = Language(
            keywords: words("as break by class companion continue data do else enum for fun if import in init interface internal is lateinit object open override package private protected public return sealed super suspend this throw try typealias val var when while"),
            literals: words("true false null"), line: cLine, block: cBlock, triple: true)
        l["csharp"] = Language(
            keywords: words("abstract as async await base break case catch class const continue default delegate do else enum event explicit extern finally fixed for foreach get if implicit in init interface internal is lock namespace new operator out override params private protected public readonly record ref return sealed set static struct switch this throw try typeof using var virtual void volatile when where while yield"),
            builtins: words("bool byte char decimal double float int long object sbyte short string uint ulong ushort nint nuint"),
            literals: words("true false null"), line: cLine, block: cBlock, directives: true)
        l["ruby"] = Language(
            keywords: words("alias and begin break case class def do else elsif end ensure for if in module next not or redo require rescue retry return self super then undef unless until when while yield attr_accessor attr_reader puts"),
            literals: words("true false nil"), line: ["#"])
        l["php"] = Language(
            keywords: words("abstract and array as break case catch class clone const continue declare default do echo else elseif empty extends final finally fn for foreach function global if implements include instanceof interface isset list match namespace new or print private protected public readonly require require_once return static switch throw trait try unset use var while yield"),
            literals: words("true false null"), line: ["//", "#"], block: cBlock, variables: true)
        l["bash"] = Language(
            keywords: words("if then else elif fi case esac for select while until do done in function return local export readonly declare unset shift break continue exit source alias echo cd set sudo"),
            literals: words("true false"), line: ["#"], types: false, variables: true)
        l["sql"] = Language(
            keywords: words("select from where and or not insert into values update set delete create table index view drop alter add column primary key foreign references join inner left right outer full cross on as group by order having limit offset union all distinct case when then else end is like ilike in between exists default unique constraint check begin commit rollback transaction with returning asc desc if replace trigger"),
            builtins: words("int integer bigint smallint text varchar char boolean real double float numeric decimal date time timestamp timestamptz json jsonb blob uuid serial"),
            literals: words("true false null"), line: ["--"], block: cBlock, caseless: true, types: false)
        l["json"] = Language(literals: words("true false null"), line: cLine, block: cBlock, quotes: ["\""], types: false, keyMarks: [":"])
        l["yaml"] = Language(literals: words("true false null yes no"), line: ["#"], types: false, keyMarks: [":"], dashes: true)
        l["toml"] = Language(literals: words("true false"), line: ["#", ";"], triple: true, types: false, keyMarks: ["="], dashes: true)
        l["xml"] = Language(block: ("<!--", "-->"), types: false, dashes: true, tags: true)
        l["css"] = Language(keywords: words("important"), block: cBlock, types: false, keyMarks: [":"], dashes: true)
        l["dockerfile"] = Language(
            keywords: words("from run cmd label expose env add copy entrypoint volume user workdir arg onbuild stopsignal healthcheck shell as"),
            line: ["#"], caseless: true, types: false, variables: true)
        return l
    }()
}
