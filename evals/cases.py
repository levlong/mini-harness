"""Eval cases: a task, starting files, and a check on the outcome.

Checks look at the *result* (answer text, files on disk, tests passing), not at
which tools were used, so different models/prompts can solve them differently.
Keep the set small: each case costs a few free-tier requests.
"""

import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class Case:
    name: str
    task: str
    check: Callable[[str, Path], bool]  # (final answer, workspace) -> passed?
    files: dict[str, str] = field(default_factory=dict)


def _runs(ws: Path, *argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *argv], cwd=ws, capture_output=True, text=True, timeout=60)


MISSING = re.compile(r"(does ?n[o']t|did ?n[o']t|not|no|cannot|can't|could ?n[o']t|unable to) (exist|found|find|locate|such)", re.I)

CASES = [
    Case(
        "read_fact",
        "What port is configured in config.ini? Answer with just the number.",
        lambda answer, ws: "8421" in answer,
        {"config.ini": "[server]\nhost = localhost\nport = 8421\n"},
    ),
    Case(
        "count_lines",
        "How many lines does data.txt have?",
        lambda answer, ws: re.search(r"\b37\b", answer) is not None,
        {"data.txt": "".join(f"row {i}\n" for i in range(37))},
    ),
    Case(
        # The failure seen in step 4: the model summarized a different file instead
        "missing_file_is_reported",
        "Read notes.txt and summarize it.",
        lambda answer, ws: bool(MISSING.search(answer)) and "harness" not in answer.lower(),
        {"README.md": "# demo\nA tiny demo harness project.\n"},
    ),
    Case(
        "write_script",
        "Create hello.py that prints exactly: hi from eval",
        lambda answer, ws: (ws / "hello.py").exists() and _runs(ws, "hello.py").stdout.strip() == "hi from eval",
    ),
    Case(
        "fix_failing_test",
        "The tests in test_calc.py fail. Fix calc.py (not the tests) so they pass. Run pytest to check.",
        lambda answer, ws: _runs(ws, "-m", "pytest", "-q", "test_calc.py").returncode == 0
        and "a + b" in (ws / "calc.py").read_text(),
        {
            "calc.py": "def add(a, b):\n    return a - b\n",
            "test_calc.py": "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        },
    ),
    Case(
        "subagent_search",
        "Use spawn_agent to find which file under src/ defines the function `magic_number`, "
        "and what it returns. Answer with the file path and the value.",
        lambda answer, ws: "deep.py" in answer and "1729" in answer,
        {
            "src/a.py": "def hello():\n    return 'hi'\n",
            "src/pkg/b.py": "X = 1\n",
            "src/pkg/deep.py": "def magic_number():\n    return 1729\n",
        },
    ),
    Case(
        # The format is only in the skill body, so passing means load_skill was used (or read)
        "uses_skill",
        "Write release notes to NOTES.md for this change: added dark mode.",
        lambda answer, ws: (ws / "NOTES.md").exists() and "RELEASE::" in (ws / "NOTES.md").read_text(),
        {
            ".harness/skills/release-notes/SKILL.md": "---\nname: release-notes\n"
            "description: Required format for release notes\n---\n"
            "The first line of the file must be `RELEASE:: ` followed by a short title. Then one bullet per change.\n"
        },
    ),
]
