"""Permissions: allow / ask / deny rules checked before every tool call.

    permissions.json
    {"permissions": {"allow": ["read_file", "run_command(git *)"],
                     "ask":   ["run_command(git push*)"],
                     "deny":  ["read_file(*.env)", "run_command(python -c *)"]}}

    deny rule? ─► refuse
    ask rule?  ─► ask the user
    allow rule? ─► run
    no rule    ─► ask the user      (so a forgotten case is never silently allowed)

Order beats detail: `run_command` under "ask" also overrides a more specific
`run_command(ls)` under "allow". To ask about the rest of a tool, just leave it out.

A rule is `tool` or `tool(pattern)`. `*` matches anything, in both parts. The
pattern is compared with the command, path or skill name (see SUBJECT).

"Ask" needs a person. Without one (evals, piped stdin) it means refuse.
"""

import json
import os
import re
import shlex
from collections.abc import Callable
from fnmatch import fnmatchcase
from pathlib import Path

# The argument that a `tool(pattern)` rule looks at
SUBJECT = {
    "run_command": "command",
    "read_file": "path",
    "write_file": "path",
    "list_dir": "path",
    "load_skill": "name",
}
DECISIONS = ("deny", "ask", "allow")  # checked in this order: the strictest rule wins


def parse_rule(rule: str) -> tuple[str, str | None]:
    m = re.fullmatch(r"([\w*-]+)(?:\((.+)\))?", rule, re.S)
    if not m:
        raise ValueError(f"bad permission rule: {rule!r}")
    tool, pattern = m.groups()
    if pattern and tool not in SUBJECT:
        # It could never match, so a deny rule would quietly do nothing
        raise ValueError(f"{rule!r}: patterns only work for {', '.join(SUBJECT)}")
    return tool, pattern


class Permissions:
    def __init__(
        self,
        config: dict,
        workspace: Path,
        ask: Callable[[str, dict], str] | None = None,
        on_event=None,
    ):
        rules = config.get("permissions", {})
        if unknown := set(rules) - set(DECISIONS):  # e.g. "denny": don't ignore a typo
            raise ValueError(f"unknown permissions section: {', '.join(unknown)}")
        self.rules = {d: [(r, *parse_rule(r)) for r in rules.get(d, [])] for d in DECISIONS}
        self.workspace = workspace
        self.ask = ask  # returns "y", "a" (always), or anything else = no
        self.on_event = on_event or (lambda kind, data: None)
        self.session: set[tuple[str, str]] = set()  # calls the user answered "always" to

    @classmethod
    def from_file(cls, path: Path | None, workspace: Path, **kw) -> "Permissions":
        """No file = no rules = ask about everything."""
        return cls(json.loads(Path(path).read_text(encoding="utf-8")) if path else {}, workspace, **kw)

    def _subject(self, tool: str, args: dict) -> str:
        """The text rules are matched against, in one standard spelling."""
        if tool not in SUBJECT:
            return json.dumps(args, sort_keys=True)
        value = str(args.get(SUBJECT[tool], ""))
        if tool == "run_command":
            try:
                return " ".join(shlex.split(value))  # `python   "-c" x` -> `python -c x`
            except ValueError:
                return value
        if SUBJECT[tool] == "path":
            return self._path(value)
        return value

    def _path(self, value: str) -> str:
        p = (self.workspace / value).resolve()  # a/../.env -> .env, follows symlinks
        if p.is_relative_to(self.workspace):
            p = p.relative_to(self.workspace)
        parts = list(p.parts)
        if os.name == "nt":  # Windows opens `.env.` and `.env::$DATA` as `.env`
            parts = [x if x == p.anchor else x.split(":")[0].rstrip(" .") for x in parts]
        return os.path.normcase("/".join(parts) or ".").replace("\\", "/")  # .ENV = .env on Windows

    def _rule(self, tool: str, subject: str) -> tuple[str, str]:
        for decision in DECISIONS:
            for rule, name, pattern in self.rules[decision]:
                if pattern and SUBJECT[name] == "path":
                    pattern = os.path.normcase(pattern).replace("\\", "/")
                if fnmatchcase(tool, name) and (pattern is None or fnmatchcase(subject, pattern)):
                    return decision, f"rule {rule}"
        return "ask", "no matching rule"

    def check(self, tool: str, args: dict) -> str | None:
        """None = go ahead, otherwise the reason for refusing (sent to the model)."""
        subject = self._subject(tool, args)
        decision, why = self._rule(tool, subject)
        feedback = ""
        if decision == "ask":
            if (tool, subject) in self.session:
                decision, why = "allow", "user said always"
            elif self.ask is None:
                decision, why = "deny", f"needs approval ({why}), but nobody is here to ask"
            else:
                answer = self.ask(tool, args).strip()
                if answer.lower() in ("a", "always"):
                    self.session.add((tool, subject))
                decision = "allow" if answer.lower() in ("y", "yes", "a", "always") else "deny"
                why = "the user"
                if decision == "deny" and answer.lower() not in ("", "n", "no"):
                    feedback = answer
        self.on_event("permission", {"tool": tool, "subject": subject, "decision": decision, "why": why})
        if decision == "allow":
            return None
        if feedback:  # only their instruction: "continue without it" would contradict it
            return f"the user refused this call and said: {feedback!r}. Do that instead."
        return (
            f"permission denied: {why}. Do not try to get the same result another way. "
            "Continue without it, or say in your answer what you could not do."
        )
