#!/usr/bin/env python3
"""What transformers renders from Qwen4's own chat template, for kvad's
renderer to be compared with, byte for byte.

`crates/llm/tests/qwen4/chat_template.jinja` is `tokenizer-compat/
chat_template.jinja` from Qwen/Qwen4-35B-A3B (Apache 2.0), unchanged.

    /tmp/qwen4-venv/bin/python scripts/qwen4-chat-fixtures.py
"""
import json
import os

from transformers.utils.chat_template_utils import render_jinja_template

HERE = os.path.join(os.path.dirname(__file__), "../crates/llm/tests/qwen4")

TOOL = {"type": "function", "function": {
    "name": "edit", "description": "Change a file, if it's there & a < b",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "array"}}}}}


def call(id, arguments):
    return {"id": id, "type": "function", "function": {"name": "edit", "arguments": arguments}}


CASES = [
    {"messages": [{"role": "user", "content": "Hei på deg"}], "tools": []},
    {"messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Fix it"},
        {"role": "assistant", "content": "On it.", "tool_calls": [
            call("a", {"path": "x's.rs", "lines": [1, {"k": "<v>"}]}), call("b", {"path": "y.rs"})]},
        # Out of order: the template sorts results by the calls they answer.
        {"role": "tool", "content": "second", "tool_call_id": "b"},
        {"role": "tool", "content": "first", "tool_call_id": "a"},
        {"role": "user", "content": "And?"}], "tools": [TOOL]},
]

template = open(os.path.join(HERE, "chat_template.jinja")).read()
for case in CASES:
    out, _ = render_jinja_template([case["messages"]], tools=case["tools"] or None, chat_template=template,
                                   add_generation_prompt=True)
    case["prompt"] = out[0]
with open(os.path.join(HERE, "prompts.json"), "w") as f:
    json.dump(CASES, f, ensure_ascii=False, indent=1)
    f.write("\n")
