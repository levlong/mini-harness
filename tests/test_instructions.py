"""Instruction files and skills: what ends up in the prompt, and when."""

import json
from types import SimpleNamespace as NS

from agent import run_agent
from context import compact
from instructions import BASE_PROMPT, load_instructions
from tools import default_registry

SKILL = "---\nname: notes\ndescription: How to write release notes\n---\nSECRET-BODY: use three bullets.\n"


def add_skill(ws, text=SKILL, folder="notes"):
    p = ws / ".harness" / "skills" / folder / "SKILL.md"
    p.parent.mkdir(parents=True)
    p.write_text(text, encoding="utf-8")


def call(id_, name, args):
    return NS(content=None, tool_calls=[NS(id=id_, function=NS(name=name, arguments=json.dumps(args)))])


class FakeLLM:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def chat(self, messages, tools=None):
        self.calls.append(([dict(m) for m in messages], [t["function"]["name"] for t in tools or []]))
        return self.script.pop(0)


def test_parent_rules_come_before_workspace_rules(tmp_path):
    ws = tmp_path / "project"
    ws.mkdir()
    (tmp_path / "RULES-t.md").write_text("outer rule")
    (ws / "RULES-t.md").write_text("inner rule")
    ins = load_instructions(ws, "RULES-t.md")
    assert ins.prompt.startswith(BASE_PROMPT)
    assert ins.prompt.index("outer rule") < ins.prompt.index("inner rule")
    assert str(tmp_path) not in ins.prompt  # no absolute paths sent to the provider


def test_nothing_to_load_gives_the_base_prompt(tmp_path):
    (tmp_path / "RULES-t.md").write_text("ignored")
    assert load_instructions(tmp_path, "").prompt == BASE_PROMPT
    assert "load_skill" not in default_registry(tmp_path, instructions=load_instructions(tmp_path, "")).tools


def test_skill_body_is_loaded_on_demand(tmp_path):
    add_skill(tmp_path)
    ins = load_instructions(tmp_path, "")
    assert "notes: How to write release notes" in ins.prompt and "SECRET-BODY" not in ins.prompt
    reg = default_registry(tmp_path, instructions=ins)
    assert reg.run("load_skill", '{"name": "notes"}') == "SECRET-BODY: use three bullets."
    assert reg.run("load_skill", '{"name": "nope"}') == "ERROR: unknown skill 'nope'. Available: notes"


def test_skill_without_frontmatter_uses_folder_name(tmp_path):
    add_skill(tmp_path, "just a body", folder="plain")
    assert load_instructions(tmp_path, "").skills["plain"].body == "just a body"


def test_loaded_skill_is_never_truncated():
    def pair(id_, name):
        return [
            {"role": "assistant", "content": "", "tool_calls": [{"id": id_, "function": {"name": name}}]},
            {"role": "tool", "tool_call_id": id_, "content": "x" * 1000},
        ]

    sent, truncated, _ = compact(pair("s", "load_skill") + pair("a", "read_file") + pair("b", "read_file"), 1)
    assert truncated == ["a"] and len(sent[1]["content"]) == 1000


def test_subagent_gets_instructions_and_skills(tmp_path):
    (tmp_path / "RULES-t.md").write_text("house rule")
    add_skill(tmp_path)
    ins = load_instructions(tmp_path, "RULES-t.md")
    llm = FakeLLM([call("p", "spawn_agent", {"task": "t"}), NS(content="sub", tool_calls=None), NS(content="ok", tool_calls=None)])
    run_agent("go", llm, default_registry(tmp_path, llm=llm, instructions=ins), system_prompt=ins.prompt)
    child_messages, child_tools = llm.calls[1]
    assert "house rule" in child_messages[0]["content"] and "load_skill" in child_tools
