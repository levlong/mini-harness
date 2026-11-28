"""Context compaction: old tool results shrink in what's sent, history stays intact."""

import json
from types import SimpleNamespace as NS

from agent import run_agent
from context import TRUNCATE_TO, compact
from tools import default_registry


def tool_msg(i, size):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": "x" * size}


def test_compact_keeps_recent_and_truncates_old():
    msgs = [{"role": "user", "content": "u" * 5000}] + [tool_msg(i, 1000) for i in range(5)]
    sent, truncated, saved = compact(msgs, keep_recent=2)

    assert truncated == ["c0", "c1", "c2"]
    assert sent[0]["content"] == "u" * 5000  # only tool results are touched
    assert sent[1]["content"].startswith("x" * TRUNCATE_TO) and "truncated, was 1000 chars" in sent[1]["content"]
    assert sent[4]["content"] == "x" * 1000 and sent[5]["content"] == "x" * 1000
    assert saved > 0 and msgs[1]["content"] == "x" * 1000  # original not mutated


def test_short_results_are_left_alone():
    sent, truncated, saved = compact([tool_msg(0, 50), tool_msg(1, 50)], keep_recent=0)
    assert truncated == [] and saved == 0


def test_rereading_a_truncated_result_is_not_a_loop(tmp_path):
    (tmp_path / "big.txt").write_text("y" * 2000)
    read = lambda i: NS(content=None, tool_calls=[NS(id=f"r{i}", function=NS(name="read_file", arguments=json.dumps({"path": "big.txt"})))])
    ls = lambda i: NS(content=None, tool_calls=[NS(id=f"l{i}", function=NS(name="list_dir", arguments=json.dumps({"path": "."})))])
    # read, then 2 other calls push it out of the "recent" window, then read again twice
    script = [read(0), ls(0), ls(1), read(1), read(2), NS(content="done", tool_calls=None)]

    class Fake:
        def __init__(self):
            self.sent = []

        def chat(self, messages, tools=None):
            self.sent.append(messages)
            return script.pop(0)

    llm, events = Fake(), []
    answer = run_agent(
        "read big.txt", llm, default_registry(tmp_path),
        on_event=lambda k, d: events.append(k), loop_limit=3, keep_tool_results=1,
    )
    assert answer == "done"  # read #3 would be a loop without the "forgotten" adjustment
    assert "compacted" in events
    assert "truncated" in llm.sent[3][3]["content"]  # first read_file result was cut
