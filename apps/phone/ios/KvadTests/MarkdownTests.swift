// A reply's markdown splits into the blocks MarkdownText draws.

import XCTest
@testable import Kvad

final class MarkdownTests: XCTestCase {
    func testBlocks() {
        let blocks = MarkdownText.blocks("### **Fun Facts**\n- **one**: a\n  * two\n3. three\n> said\n\npara\nline\n```swift\nlet x = 1\n```\n```\nopen")
        let shown = blocks.map { b -> String in
            switch b {
            case .heading(let l, let t): return "h\(l) \(t)"
            case .item(let m, let t): return "[\(m)] \(t)"
            case .quote(let t): return "> \(t)"
            case .paragraph(let t): return "p \(t)"
            case .code(let c): return "code \(c)"
            }
        }
        XCTAssertEqual(shown, ["h3 **Fun Facts**", "[•] **one**: a", "[  •] two", "[3.] three", "> said", "p para\nline", "code let x = 1", "code open"])
    }
}
