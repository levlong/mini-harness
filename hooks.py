"""Hooks: user-configured shell commands that run before/after each tool call.

Unlike `on_event` (which only watches), a hook can change what happens.
Modeled on Claude Code hooks, so the same mental model works there:

    hooks.json
    {"hooks": {"PreToolUse":  [{"matcher": "run_command", "hooks": [{"type": "command", "command": "..."}]}],
               "PostToolUse": [{"matcher": "write_file",  "hooks": [{"type": "command", "command": "..."}]}]}}

    model asks for tool ──► PreToolUse hooks ──► tool runs ──► PostToolUse hooks ──► result to model
                               │ exit 2 / deny: blocked,          │ exit 2 / "block":
                               │ reason goes to the model         │ reason added to the result
                               └ updatedInput: args replaced      └ additionalContext: added too

The hook gets one JSON object on stdin:
    {"hook_event_name", "tool_name", "tool_input", "tool_response" (Post only), "cwd", "session_id"}

It answers with its exit code (and optionally JSON on stdout):
    0          ok; stdout may be JSON with a decision (see _decide below)
    2          block; stderr is the reason, sent to the model
    other      the hook itself failed: reported, but the tool call goes on
"""

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PreResult:
    blocked: bool = False
    reason: str = ""
    args: dict | None = None  # replacement args from `updatedInput`


class Hooks:
    def __init__(self, config: dict, cwd: Path, workspace: Path, session_id: str = "", on_event=None):
        self.config = config.get("hooks", {})
        self.cwd = cwd  # where hook commands run (relative script paths resolve here)
        self.workspace = workspace  # what the hook sees as "cwd": tool paths are relative to it
        self.session_id = session_id
        self.on_event = on_event or (lambda kind, data: None)

    @classmethod
    def from_file(cls, path: Path, workspace: Path, **kw) -> "Hooks":
        path = Path(path).resolve()
        return cls(json.loads(path.read_text(encoding="utf-8")), path.parent, workspace, **kw)

    def _commands(self, event: str, tool: str) -> list[str]:
        cmds = []
        for group in self.config.get(event, []):
            matcher = group.get("matcher", "")
            # "" or "*" = every tool; otherwise a regex that must match the whole name
            if matcher in ("", "*") or re.fullmatch(matcher, tool):
                cmds += [h["command"] for h in group.get("hooks", []) if h.get("type", "command") == "command"]
        return cmds

    def _run(self, event: str, tool: str, command: str, payload: dict) -> tuple[int, str, str]:
        try:
            # shell=True is fine here: the command comes from the user's config file,
            # not from the model (model commands go through the shell tool's allowlist)
            r = subprocess.run(
                command, shell=True, cwd=self.cwd, input=json.dumps(payload),
                capture_output=True, text=True, encoding="utf-8", timeout=60,
            )
            code, out, err = r.returncode, r.stdout.strip(), r.stderr.strip()
        except subprocess.TimeoutExpired:
            code, out, err = -1, "", "hook timed out after 60s"
        self.on_event("hook", {"event": event, "tool": tool, "command": command, "exit": code, "stdout": out[:500], "stderr": err[:500]})
        return code, out, err

    def _payload(self, event: str, tool: str, args: dict, **extra) -> dict:
        return {
            "session_id": self.session_id,
            "hook_event_name": event,
            "tool_name": tool,
            "tool_input": args,
            "cwd": str(self.workspace),
            **extra,
        }

    def pre(self, tool: str, args: dict) -> PreResult:
        res = PreResult()
        for cmd in self._commands("PreToolUse", tool):
            code, out, err = self._run("PreToolUse", tool, cmd, self._payload("PreToolUse", tool, res.args or args))
            if code == 2:
                return PreResult(blocked=True, reason=err or "blocked by hook")
            if code != 0:
                continue  # broken hook: don't let it silently block every tool call
            spec = _json(out).get("hookSpecificOutput", {})
            if spec.get("permissionDecision") == "deny":
                return PreResult(blocked=True, reason=spec.get("permissionDecisionReason", "denied by hook"))
            if isinstance(spec.get("updatedInput"), dict):
                res.args = spec["updatedInput"]  # later hooks see the updated args
        return res

    def post(self, tool: str, args: dict, result: str) -> str:
        notes = []
        for cmd in self._commands("PostToolUse", tool):
            code, out, err = self._run("PostToolUse", tool, cmd, self._payload("PostToolUse", tool, args, tool_response=result))
            if code == 2:
                notes.append(err)
            elif code == 0:
                data = _json(out)
                if data.get("decision") == "block":
                    notes.append(data.get("reason", ""))
                if ctx := data.get("hookSpecificOutput", {}).get("additionalContext"):
                    notes.append(ctx)
        # The tool already ran, so a Post hook can't undo it; it can only tell the model
        notes = [n for n in notes if n]
        return result + "".join(f"\n\nHOOK FEEDBACK: {n}" for n in notes)


def _json(text: str) -> dict:
    try:
        data = json.loads(text) if text else {}
    except json.JSONDecodeError:
        return {}  # plain text on stdout is allowed and ignored
    return data if isinstance(data, dict) else {}
