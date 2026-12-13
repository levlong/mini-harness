"""Eval runner + checks, driven by a scripted fake LLM (no network)."""

import json
from types import SimpleNamespace as NS

from evals.cases import CASES
from evals.run import run_case

BY_NAME = {c.name: c for c in CASES}


def call(id_, name, args):
    return NS(content=None, tool_calls=[NS(id=id_, function=NS(name=name, arguments=json.dumps(args)))])


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)

    def chat(self, messages, tools=None):
        return self.script.pop(0)


def test_passing_case():
    llm = FakeLLM([call("c1", "read_file", {"path": "config.ini"}), NS(content="8421", tool_calls=None)])
    r = run_case(BY_NAME["read_fact"], llm)
    assert r["passed"] and r["steps"] == 2 and r["tool_errors"] == 0


def test_check_looks_at_files_not_just_answer():
    fix = call("c1", "write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"})
    assert run_case(BY_NAME["fix_failing_test"], FakeLLM([fix, NS(content="fixed", tool_calls=None)]))["passed"]
    # claiming success without changing the file fails
    assert not run_case(BY_NAME["fix_failing_test"], FakeLLM([NS(content="fixed", tool_calls=None)]))["passed"]


def test_missing_file_check():
    case = BY_NAME["missing_file_is_reported"]
    assert case.check("notes.txt does not exist in the workspace.", None)
    assert not case.check("README says this is a tiny demo harness project.", None)


def test_llm_error_is_recorded_not_raised():
    class Broken:
        def chat(self, messages, tools=None):
            raise ConnectionError("down")

    r = run_case(BY_NAME["read_fact"], Broken())
    assert not r["passed"] and r["error"] == "ConnectionError: down"


def test_instruction_variant_reaches_prompt_and_is_scored():
    seen = []

    class Fake:
        def chat(self, messages, tools=None):
            seen.append(messages[0]["content"])
            return NS(content="8421\nChecked: yes", tool_calls=None)

    r = run_case(BY_NAME["read_fact"], Fake(), instructions_text="End with `Checked: yes`")
    assert "End with `Checked: yes`" in seen[0] and r["rule_followed"] is True
    assert run_case(BY_NAME["read_fact"], Fake())["rule_followed"] is None  # no rule given
