import sys

from rich.console import Console
from rich.panel import Panel

from agent import run_agent
from config import build_llm, load_settings
from hooks import Hooks
from instructions import load_instructions
from mcp_client import load_mcp
from runlog import RunLog
from tools import default_registry

console = Console()


def show(kind: str, data: dict):
    who = "[magenta]  sub[/] " if data.get("agent") == "sub" else ""  # subagent events are indented
    if kind == "tool_call":
        console.print(f"{who}[cyan]step {data['step']}[/] → [bold]{data['name']}[/] {data['args']}")
    elif kind == "tool_result":
        preview = data["result"][:300] + ("…" if len(data["result"]) > 300 else "")
        style = "red" if data["result"].startswith("ERROR") else "dim"
        console.print(f"{who}   [{style}]{preview}[/]")
    elif kind == "hook" and (data["exit"] != 0 or data["stdout"]):  # quiet when a hook just says ok
        style = "red" if data["exit"] == 2 else "yellow"
        console.print(f"{who}   [{style}]hook {data['event']} {data['tool']}: exit {data['exit']} {data['stderr'] or data['stdout']}[/]")
    elif kind == "instructions":
        files, skills = ", ".join(data["files"]) or "none", ", ".join(data["skills"]) or "none"
        console.print(f"[dim]instructions: {files} | skills: {skills} | prompt: {data['prompt_chars']} chars[/]")
    elif kind == "compacted":
        console.print(f"{who}[dim]context: truncated {data['truncated']} old tool results (-{data['chars_saved']} chars)[/]")
    elif kind == "loop_warning":
        console.print(f"{who}[yellow]Warned model: {data['name']} repeated x{data['count']}[/]")
    elif kind == "loop_detected":
        console.print(f"{who}[yellow]Loop detected: {data['name']} x{data['count']}[/]")
    elif kind == "max_steps":
        console.print(f"{who}[yellow]Hit MAX_STEPS[/]")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows cp1252 console chokes on "→"
    task = " ".join(sys.argv[1:]) or console.input("[bold]Task:[/] ")
    s = load_settings()
    llm = build_llm(s)
    log = RunLog(meta={"providers": [f"{p.name}:{p.model}" for p in s.providers], "task": task})

    def on_event(kind: str, data: dict):
        log(kind, data)
        show(kind, data)

    hooks = (
        Hooks.from_file(s.hooks_config, s.workspace, session_id=log.path.stem, on_event=on_event)
        if s.hooks_config
        else None
    )
    instructions = load_instructions(s.workspace, s.instructions_file)
    on_event(
        "instructions",
        {
            "files": [str(f) for f in instructions.files],
            "skills": list(instructions.skills),
            "prompt_chars": len(instructions.prompt),  # the prompt itself is in the "start" event
        },
    )
    registry = default_registry(s.workspace, llm=llm, on_event=on_event, hooks=hooks, instructions=instructions)
    mcp_clients = load_mcp(registry, s.mcp_config) if s.mcp_config else []
    if hooks:
        console.print(f"[dim]hooks: {s.hooks_config}[/]")
    if mcp_clients:
        console.print(f"[dim]MCP: {', '.join(n for n in registry.tools if n.startswith('mcp__'))}[/]")

    try:
        answer = run_agent(
            task, llm, registry, s.max_steps, on_event, s.loop_limit, s.keep_tool_results,
            system_prompt=instructions.prompt,
            hooks=hooks,
        )
    except Exception as e:  # e.g. retries exhausted on 429: keep the evidence
        log("error", {"type": type(e).__name__, "message": str(e)})
        raise
    finally:
        for c in mcp_clients:
            c.close()
        console.print(f"[dim]log: {log.path}  tokens: {log.totals['total_tokens']}[/]")
    console.print(Panel(answer, title="Answer", border_style="green"))


if __name__ == "__main__":
    main()
