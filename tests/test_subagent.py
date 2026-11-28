"""spawn_agent: child runs in its own context; parent only sees the summary."""

import json
from types import SimpleNamespace as NS

from agent import run_agent
from tools import default_registry


def call(id_, name, args):
    return NS(content=None, tool_calls=[NS(id=id_, function=NS(name=name, arguments=json.dumps(args)))])


class FakeLLM:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def chat(self, messages, tools=None):
        self.calls.append(([dict(m) for m in messages], [t["function"]["name"] for t in tools or []]))
        return self.script.pop(0)


def test_parent_sees_only_child_summary(tmp_path):
    (tmp_path / "secret_notes.txt").write_text("BIG FILE CONTENT " * 50)
    llm = FakeLLM(
        [
            call("p1", "spawn_agent", {"task": "read secret_notes.txt and summarize"}),  # parent
            call("s1", "read_file", {"path": "secret_notes.txt"}),  # child
            NS(content="It repeats BIG FILE CONTENT.", tool_calls=None),  # child answer
            NS(content="Done: it repeats a phrase.", tool_calls=None),  # parent answer
        ]
    )
    events = []
    reg = default_registry(tmp_path, llm=llm, on_event=lambda k, d: events.append((k, d)))
    answer = run_agent("summarize secret_notes.txt", llm, reg, on_event=lambda k, d: events.append((k, d)))

    assert answer == "Done: it repeats a phrase."
    child_msgs, child_tools = llm.calls[1]
    assert child_msgs[1]["content"] == "read secret_notes.txt and summarize"  # fresh context
    assert "spawn_agent" not in child_tools  # depth capped at 1
    parent_msgs = llm.calls[3][0]
    assert parent_msgs[-1]["content"] == "Subagent result:\nIt repeats BIG FILE CONTENT."
    assert not any("BIG FILE CONTENT BIG" in (m.get("content") or "") for m in parent_msgs)
    assert any(k == "tool_call" and d.get("agent") == "sub" for k, d in events)


def test_no_llm_means_no_spawn_agent(tmp_path):
    assert "spawn_agent" not in default_registry(tmp_path).tools
