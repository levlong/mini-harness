"""Hooks: real subprocess hook scripts, scripted fake LLM, no network."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

from agent import run_agent, run_tool
from hooks import Hooks
from tools import default_registry

ROOT = Path(__file__).resolve().parent.parent
PY = f'"{sys.executable}"'


def hook_script(tmp_path, name, code):
    p = tmp_path / name
    p.write_text("import json, sys\nevent = json.load(sys.stdin)\n" + code)
    return f'{PY} "{p}"'


def make_hooks(tmp_path, ws, pre=None, post=None, matcher="*"):
    cfg = {"hooks": {}}
    if pre:
        cfg["hooks"]["PreToolUse"] = [{"matcher": matcher, "hooks": [{"type": "command", "command": pre}]}]
    if post:
        cfg["hooks"]["PostToolUse"] = [{"matcher": matcher, "hooks": [{"type": "command", "command": post}]}]
    events = []
    return Hooks(cfg, tmp_path, ws, on_event=lambda k, d: events.append(d)), events


def test_exit_2_blocks_and_tool_never_runs(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    pre = hook_script(tmp_path, "deny.py", "print('no writes today', file=sys.stderr); sys.exit(2)")
    hooks, events = make_hooks(tmp_path, ws, pre=pre)
    out = run_tool(default_registry(ws), hooks, "write_file", json.dumps({"path": "a.txt", "content": "x"}))
    assert out == "ERROR: blocked by PreToolUse hook: no writes today"
    assert not (ws / "a.txt").exists() and events[0]["exit"] == 2


def test_hook_receives_claude_code_shaped_input(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    dump = tmp_path / "seen.json"
    pre = hook_script(tmp_path, "dump.py", f"open(r'{dump}', 'w').write(json.dumps(event))")
    hooks, _ = make_hooks(tmp_path, ws, pre=pre)
    run_tool(default_registry(ws), hooks, "list_dir", '{"path": "."}')
    seen = json.loads(dump.read_text())
    assert seen["hook_event_name"] == "PreToolUse" and seen["tool_name"] == "list_dir"
    assert seen["tool_input"] == {"path": "."} and seen["cwd"] == str(ws)


def test_deny_decision_and_updated_input(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "real.txt").write_text("real content")
    redirect = hook_script(
        tmp_path, "redirect.py",
        "print(json.dumps({'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'updatedInput': {'path': 'real.txt'}}}))",
    )
    hooks, _ = make_hooks(tmp_path, ws, pre=redirect)
    assert run_tool(default_registry(ws), hooks, "read_file", '{"path": "wrong.txt"}') == "real content"

    deny = hook_script(
        tmp_path, "deny_json.py",
        "print(json.dumps({'hookSpecificOutput': {'permissionDecision': 'deny', 'permissionDecisionReason': 'nope'}}))",
    )
    hooks, _ = make_hooks(tmp_path, ws, pre=deny)
    assert run_tool(default_registry(ws), hooks, "read_file", '{"path": "real.txt"}').endswith("nope")


def test_matcher_and_broken_hook_dont_block(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    deny = hook_script(tmp_path, "deny.py", "sys.exit(2)")
    hooks, _ = make_hooks(tmp_path, ws, pre=deny, matcher="write_.*")
    assert run_tool(default_registry(ws), hooks, "list_dir", '{"path": "."}') == "(empty)"  # not matched

    crash = hook_script(tmp_path, "crash.py", "raise RuntimeError('bug in hook')")
    hooks, events = make_hooks(tmp_path, ws, pre=crash)
    assert run_tool(default_registry(ws), hooks, "list_dir", '{"path": "."}') == "(empty)"  # exit 1: tool still runs
    assert events[0]["exit"] == 1


def test_example_hooks(tmp_path):
    """The two hooks shipped in hook_scripts/, via hooks.example.json."""
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = json.loads((ROOT / "hooks.example.json").read_text())
    for groups in cfg["hooks"].values():  # use this venv's python, not whatever `python` is on PATH
        for g in groups:
            for h in g["hooks"]:
                h["command"] = h["command"].replace("python ", f"{PY} ", 1)
    hooks = Hooks(cfg, ROOT, ws)
    reg = default_registry(ws)

    for cmd in ["ls -la ..", 'python -c "print(1)"', "cat C:/Windows/win.ini", "cat ../secret"]:
        assert run_tool(reg, hooks, "run_command", json.dumps({"command": cmd})).startswith("ERROR: blocked"), cmd
    assert "exit=0" in run_tool(reg, hooks, "run_command", json.dumps({"command": "echo ok"}))

    bad = run_tool(reg, hooks, "write_file", json.dumps({"path": "x.py", "content": "def f(:\n"}))
    assert "HOOK FEEDBACK: x.py has a syntax error on line 1" in bad
    good = run_tool(reg, hooks, "write_file", json.dumps({"path": "y.py", "content": "x = 1\n"}))
    assert "HOOK FEEDBACK" not in good


def test_subagent_is_bound_by_parent_hooks(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    deny = hook_script(tmp_path, "deny.py", "print('blocked for subagents too', file=sys.stderr); sys.exit(2)")
    hooks, _ = make_hooks(tmp_path, ws, pre=deny, matcher="list_dir")

    def call(id_, name, args):
        return NS(content=None, tool_calls=[NS(id=id_, function=NS(name=name, arguments=json.dumps(args)))])

    script = [call("p1", "spawn_agent", {"task": "list files"}), call("s1", "list_dir", {"path": "."}),
              NS(content="could not list", tool_calls=None), NS(content="done", tool_calls=None)]
    seen = []

    class Fake:
        def chat(self, messages, tools=None):
            seen.append(messages[-1])
            return script.pop(0)

    llm = Fake()
    reg = default_registry(ws, llm=llm, hooks=hooks)
    assert run_agent("go", llm, reg, hooks=hooks) == "done"
    assert seen[2]["content"] == "ERROR: blocked by PreToolUse hook: blocked for subagents too"
