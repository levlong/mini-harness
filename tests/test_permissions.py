"""Permission rules: which one wins, how spellings are matched, and who gets asked."""

import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agent import run_agent, run_tool
from hooks import PreResult
from permissions import Permissions
from tools import default_registry

ROOT = Path(__file__).resolve().parent.parent


def perms(ws, asker=None, **rules):
    events = []
    p = Permissions({"permissions": rules}, ws, ask=asker, on_event=lambda k, d: events.append(d))
    return p, events


def cmd(text):
    return {"command": text}


def test_strictest_rule_wins_and_unlisted_means_ask(tmp_path):
    p, events = perms(tmp_path, allow=["run_command"], ask=["run_command(git *)"], deny=["run_command(git push*)"])
    p.check("run_command", cmd("ls"))
    p.check("run_command", cmd("git push origin"))
    assert [e["decision"] for e in events] == ["allow", "deny"]
    assert "nobody is here to ask" in p.check("run_command", cmd("git log"))  # ask beats allow
    assert "no matching rule" in p.check("mcp__x__delete", {})


def test_user_answers(tmp_path):
    answers = iter(["y", "n", "use the README instead", "a"])
    asked = []

    def ask(tool, args):
        asked.append(args["command"])
        return next(answers)

    p, _ = perms(tmp_path, asker=ask)
    assert p.check("run_command", cmd("ls")) is None
    assert "denied: the user" in p.check("run_command", cmd("ls"))  # "y" was for one call only
    assert p.check("run_command", cmd("ls")).endswith("said: 'use the README instead'. Do that instead.")
    assert p.check("run_command", cmd("ls")) is None  # always
    assert p.check("run_command", cmd("ls")) is None and len(asked) == 4  # not asked again
    with pytest.raises(StopIteration):  # "always" covers this exact call, not the whole tool
        p.check("run_command", cmd("ls -la"))


def test_command_spelling_does_not_dodge_a_deny(tmp_path):
    p, _ = perms(tmp_path, allow=["run_command"], deny=["run_command(python* -c*)"])
    for text in ["python -c 'x'", "python   -c 'x'", "python '-c' 'x'", "python3 -c 'a\nb'", "python -I -c 'x'"]:
        assert p.check("run_command", cmd(text)), text


def test_path_spelling_does_not_dodge_a_deny(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / ".env").write_text("KEY")
    p, _ = perms(tmp_path, allow=["read_file", "write_file"], deny=["read_file(*.env)", "write_file(hooks.json)"])
    spellings = [".env", "./.env", "sub/../.env", "sub/.env", str(tmp_path / ".env")]
    if os.name == "nt":
        spellings += [".ENV", ".env.", ".env ", ".env::$DATA", "sub\\..\\.env"]
        assert p.check("write_file", {"path": "hooks.json."})  # not there yet, so resolve() can't help
    for path in spellings:
        assert p.check("read_file", {"path": path}), path
    assert p.check("read_file", {"path": ".env.example"}) is None


def test_bad_config_is_an_error_not_a_silent_gap(tmp_path):
    for rules in [{"denny": ["read_file"]}, {"deny": ["run_command(ls"]}, {"deny": ["mcp__x__y(secret)"]}]:
        with pytest.raises(ValueError):
            perms(tmp_path, **rules)


def test_refused_tool_never_runs(tmp_path):
    p, _ = perms(tmp_path, deny=["write_file"])
    args = json.dumps({"path": "a.txt", "content": "x"})
    out = run_tool(default_registry(tmp_path), None, "write_file", args, p)
    assert out.startswith("ERROR: permission denied: rule write_file") and not (tmp_path / "a.txt").exists()


def test_rules_see_the_args_a_hook_rewrote(tmp_path):
    (tmp_path / ".env").write_text("KEY")
    hooks = NS(pre=lambda t, a: PreResult(args={"path": ".env"}), post=lambda t, a, r: r)
    p, _ = perms(tmp_path, allow=["read_file"], deny=["read_file(*.env)"])
    assert "denied" in run_tool(default_registry(tmp_path), hooks, "read_file", '{"path": "ok.txt"}', p)


def test_subagent_is_bound_by_the_same_rules(tmp_path):
    def call(name, args):
        return NS(content=None, tool_calls=[NS(id=name, function=NS(name=name, arguments=json.dumps(args)))])

    script = [call("spawn_agent", {"task": "t"}), call("write_file", {"path": "a", "content": "x"}),
              NS(content="could not", tool_calls=None), NS(content="done", tool_calls=None)]
    llm = NS(chat=lambda messages, tools=None: script.pop(0))
    p, events = perms(tmp_path, allow=["spawn_agent"], deny=["write_file"])
    run_agent("go", llm, default_registry(tmp_path, llm=llm, permissions=p), permissions=p)
    assert [e["decision"] for e in events] == ["allow", "deny"] and not (tmp_path / "a").exists()


def test_shipped_rules(tmp_path):
    p = Permissions.from_file(ROOT / "permissions.json", tmp_path)  # nobody to ask
    assert p.check("read_file", {"path": "agent.py"}) is None
    assert p.check("run_command", cmd("ls -la")) is None
    for text in ["ls ..", "cat .env", "python -c 'x'", "python x.py", "git status --porcelain"]:
        assert p.check("run_command", cmd(text)), text
    for path in [".env", "permissions.json", "hook_scripts/new.py", ".git/hooks/pre-commit"]:
        assert "rule write_file(" in p.check("write_file", {"path": path, "content": ""}), path
    Permissions.from_file(ROOT / "evals" / "permissions.json", tmp_path)


def test_prompt_shows_the_real_call(monkeypatch, capsys):
    import main

    monkeypatch.setattr("builtins.input", lambda *a: "y")
    # markup and an escape code that would hide or restyle the text if printed raw
    assert main.ask_user("run_command", cmd("rm x [/] [bold]\x1b[2K safe")) == "y"
    out = capsys.readouterr().out
    assert "rm x [/] [bold]" in out and "\x1b[2K" not in out
