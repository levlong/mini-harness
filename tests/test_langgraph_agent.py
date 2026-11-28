"""LangGraph version of the loop, same fake LLM as the hand-written tests.

Skipped unless installed: uv run --group langgraph pytest
"""

import json
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("langgraph")

from langgraph_agent import run_langgraph_agent  # noqa: E402
from tools import default_registry  # noqa: E402


def call(id_, name, args):
    return NS(content=None, tool_calls=[NS(id=id_, function=NS(name=name, arguments=json.dumps(args)))])


class FakeLLM:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def chat(self, messages, tools=None):
        self.calls.append(list(messages))
        return self.script.pop(0)


def test_same_behavior_as_hand_written_loop(tmp_path):
    (tmp_path / "README.md").write_text("hello harness")
    llm = FakeLLM([call("c1", "read_file", {"path": "README.md"}), NS(content="says hello", tool_calls=None)])
    updates = []
    answer = run_langgraph_agent("summarize", llm, default_registry(tmp_path), on_update=updates.append)

    assert answer == "says hello"
    assert llm.calls[1][-1] == {"role": "tool", "tool_call_id": "c1", "content": "hello harness"}
    assert [next(iter(u)) for u in updates] == ["model", "tools", "model"]  # the graph's path


def test_recursion_limit_acts_as_max_steps(tmp_path):
    loop = [call(f"c{i}", "list_dir", {"path": "."}) for i in range(10)]
    answer = run_langgraph_agent("loop", FakeLLM(loop), default_registry(tmp_path), max_steps=3)
    assert answer.startswith("Stopped after 3 steps")
