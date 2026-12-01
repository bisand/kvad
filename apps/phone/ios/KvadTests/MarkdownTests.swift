// A reply's markdown splits into the blocks MarkdownText draws.

import XCTest
@testable import Kvad

final class MarkdownTests: XCTestCase {
    func testTablesRulesTasks() {
        let blocks = MarkdownText.blocks("| a | b | c |\n|---|:-:|--:|\n| 1 | **2** | 3 |\nafter\n---\n- [ ] todo\n- [x] done\n| not | a table |")
        var shown: [String] = []
        for b in blocks {
            switch b {
            case .table(let a, let rows): shown.append("table \(a.map { $0 == .center ? "c" : $0 == .trailing ? "r" : "l" }.joined()) \(rows)")
            case .rule: shown.append("rule")
            case .item(let m, let t): shown.append("[\(m)] \(t)")
            case .paragraph(let t): shown.append("p \(t)")
            default: shown.append("?")
            }
        }
        XCTAssertEqual(shown, ["table lcr [[\"a\", \"b\", \"c\"], [\"1\", \"**2**\", \"3\"]]", "p after", "rule", "[☐] todo", "[☑] done", "p | not | a table |"])
    }

    func testBlocks() {
        let blocks = MarkdownText.blocks("### **Fun Facts**\n- **one**: a\n  * two\n3. three\n> said\n\npara\nline\n```swift\nlet x = 1\n```\n```\nopen")
        let shown = blocks.map { b -> String in
            switch b {
            case .heading(let l, let t): return "h\(l) \(t)"
            case .item(let m, let t): return "[\(m)] \(t)"
            case .quote(let t): return "> \(t)"
            case .paragraph(let t): return "p \(t)"
            case .code(let l, let c): return "code[\(l)] \(c)"
            case .table(let a, let rows): return "table \(a.map { $0 == .center ? "c" : $0 == .trailing ? "r" : "l" }.joined()) \(rows)"
            case .rule: return "rule"
            }
        }
        XCTAssertEqual(shown, ["h3 **Fun Facts**", "[•] **one**: a", "[  •] two", "[3.] three", "> said", "p para\nline", "code[swift] let x = 1", "code[] open"])
    }

    /// The runs that aren't plain, as "kind:text".
    func marked(_ code: String, _ lang: String) -> [String] {
        let tokens = Highlight.tokens(code, lang: lang)
        XCTAssertEqual(tokens.map(\.0).joined(), code, "tokens must join back into the code")
        return tokens.filter { $0.1 != .plain }.map { "\($0.1):\($0.0)" }
    }

    func testHighlight() {
        XCTAssertEqual(marked("fn f<'a>(s: &'a str) -> u8 { let c = 'x'; 0x1F } // end", "rust"),
                       ["keyword:fn", "type:str", "type:u8", "keyword:let", "string:'x'", "literal:0x1F", "comment:// end"])
        XCTAssertEqual(marked("def f():\n    \"\"\"doc\n    more\"\"\"\n    return None  # no", "py"),
                       ["keyword:def", "string:\"\"\"doc\n    more\"\"\"", "keyword:return", "literal:None", "comment:# no"])
        XCTAssertEqual(marked("{\"name\": \"kvad\", \"n\": 3, \"ok\": true}", "json"),
                       ["key:\"name\"", "string:\"kvad\"", "key:\"n\"", "literal:3", "key:\"ok\"", "literal:true"])
        XCTAssertEqual(marked("echo $# \"$HOME\" ${X} # hi", "sh"),
                       ["keyword:echo", "string:\"$HOME\"", "key:${X}", "comment:# hi"])
        XCTAssertEqual(marked("SELECT id FROM t WHERE x IS NULL -- q", "sql"),
                       ["keyword:SELECT", "keyword:FROM", "keyword:WHERE", "keyword:IS", "literal:NULL", "comment:-- q"])
        XCTAssertEqual(marked("<a href=\"x\">it's</a>", "html"), ["keyword:a", "string:\"x\"", "keyword:a"])
        XCTAssertEqual(marked("@@ -1 +1 @@\n-old\n+new\n same", "diff"), ["meta:@@ -1 +1 @@", "removed:\n-old", "added:\n+new"])
        XCTAssertEqual(marked("anything", "brainfuck"), [])
    }
}
