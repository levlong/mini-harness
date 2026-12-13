"""Run the eval set against the configured model and print a scorecard.

    uv run python -m evals.run                 # all cases
    uv run python -m evals.run count_lines     # only some cases
    MODEL=other-model uv run python -m evals.run   # compare a model
    uv run python -m evals.run --instructions evals/instructions/short.md   # compare instructions

Each case runs in a fresh temp workspace. Results also go to runs/eval-*.jsonl
so two runs (two models, two prompts) can be compared later.
"""

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from agent import run_agent
from evals.cases import CASES, Case
from instructions import load_instructions
from permissions import Permissions
from tools import default_registry

PERMISSIONS = Path(__file__).with_name("permissions.json")
RULE = "Checked: yes"  # in both evals/instructions/*.md files: was it followed?


def run_case(case: Case, llm, max_steps: int = 15, instructions_text: str = "") -> dict:
    events: list[tuple[str, dict]] = []
    on_event = lambda kind, data: events.append((kind, data))
    with tempfile.TemporaryDirectory() as tmp:
        # The instruction file goes in the parent folder: loaded, but not visible to list_dir
        ws = Path(tmp).resolve() / "ws"
        ws.mkdir()
        (ws.parent / "EVAL.md").write_text(instructions_text, encoding="utf-8")
        for rel, content in case.files.items():
            (ws / rel).parent.mkdir(parents=True, exist_ok=True)
            (ws / rel).write_text(content, encoding="utf-8")
        ins = load_instructions(ws, "EVAL.md" if instructions_text else "")
        # no `ask`: anything the rules don't allow is refused, so evals never wait for a person
        perms = Permissions.from_file(PERMISSIONS, ws, on_event=on_event)
        registry = default_registry(ws, llm=llm, on_event=on_event, instructions=ins, permissions=perms)
        t0 = time.perf_counter()
        try:
            answer = run_agent(case.task, llm, registry, max_steps, on_event, system_prompt=ins.prompt, permissions=perms)
            error = None
        except Exception as e:  # e.g. 429 after all retries: record it, keep going
            answer, error = "", f"{type(e).__name__}: {e}"
        seconds = time.perf_counter() - t0
        try:
            passed = error is None and bool(case.check(answer, ws))
        except Exception as e:
            passed, error = False, f"check crashed: {type(e).__name__}: {e}"

    calls = [d for k, d in events if k == "llm_call"]
    tool_results = [d for k, d in events if k == "tool_result"]
    return {
        "case": case.name,
        "passed": passed,
        "rule_followed": RULE in answer if RULE in instructions_text and error is None else None,
        "prompt_chars": len(ins.prompt),
        "steps": sum(1 for d in calls if d.get("agent") != "sub"),
        "llm_calls": len(calls),  # includes subagent calls
        "tool_errors": sum(d["error"] for d in tool_results),
        "denied": [f"{d['tool']} {d['subject']}" for k, d in events if k == "permission" and d["decision"] == "deny"],
        "tokens": sum((d.get("usage") or {}).get("total_tokens") or 0 for d in calls),
        "seconds": round(seconds, 1),
        "stopped_by": next((k for k, d in events if k in ("loop_detected", "max_steps") and d.get("agent") != "sub"), None),
        "answer": answer,
        "error": error,
        # what it actually did, for debugging failures: "sub:" marks subagent calls
        "trace": [
            f"{'sub:' if d.get('agent') == 'sub' else ''}{d['name']} {d['args']}"
            for k, d in events
            if k == "tool_call"
        ],
    }


def main():
    from config import build_llm, load_settings

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="*", help="case names (default: all)")
    ap.add_argument("--instructions", type=Path, help="instruction file to add to the system prompt")
    opts = ap.parse_args()
    text = opts.instructions.read_text(encoding="utf-8") if opts.instructions else ""
    variant = opts.instructions.stem if opts.instructions else "none"
    s = load_settings()
    llm = build_llm(s)
    only = set(opts.cases)
    cases = [c for c in CASES if not only or c.name in only]

    console = Console()
    results = []
    for case in cases:
        console.print(f"[dim]running {case.name}...[/]")
        results.append(run_case(case, llm, s.max_steps, text))

    table = Table(title=f"evals: {s.model}, instructions: {variant}")
    for col in ("case", "pass", "rule", "steps", "llm calls", "tool errors", "denied", "tokens", "sec", "note"):
        table.add_column(col)
    for r in results:
        note = r["error"] or r["stopped_by"] or ("" if r["passed"] else r["answer"][:60].replace("\n", " "))
        table.add_row(
            r["case"], "[green]PASS[/]" if r["passed"] else "[red]FAIL[/]",
            {True: "yes", False: "[red]no[/]", None: "-"}[r["rule_followed"]], str(r["steps"]),
            str(r["llm_calls"]), str(r["tool_errors"]), str(len(r["denied"])), str(r["tokens"]), str(r["seconds"]), note,
        )
    console.print(table)
    passed = sum(r["passed"] for r in results)
    console.print(f"[bold]{passed}/{len(results)} passed[/], {sum(r['tokens'] for r in results)} tokens")

    out = Path("runs") / f"eval-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({"model": s.model, "instructions": variant, **r}, ensure_ascii=False) + "\n")
    console.print(f"[dim]results: {out}[/]")


if __name__ == "__main__":
    main()
