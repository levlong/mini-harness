"""The same agent rebuilt as a LangGraph graph, to compare with agent.py.

    uv run --group langgraph python langgraph_agent.py "list the files here"

It reuses our LLM client, tools and message format on purpose, so the only
thing that changes is who owns the loop:

    START -> model --(tool_calls?)--> tools --> model ...
                   \\--(no)---------> END

How the pieces map:

    agent.py (hand-written)            LangGraph
    ---------------------------------  -----------------------------------------
    `for step in range(max_steps)`     graph edges + `recursion_limit`
    `messages.append(...)`             state reducer: Annotated[list, operator.add]
    `if not tool_calls: return`        conditional edge `route` -> END
    on_event callbacks                 graph.stream(...) yields each node's update
    run log / resume: write it         checkpointer (e.g. MemorySaver) built in
    loop detection, compaction,        not built in: you'd add them as extra
      warnings                           nodes or inside these nodes

What LangGraph adds: a declared graph you can draw, streaming, checkpoints
(pause/resume, human-in-the-loop via interrupt_before), and parallel branches.
What it costs: another layer between you and the API calls, and an extra
mental model (state + reducers) for what is a `for` loop in agent.py.
"""

import operator
import sys
from typing import Annotated, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from agent import SYSTEM_PROMPT, assistant_to_dict


class State(TypedDict):
    # operator.add = "append": each node returns *new* messages, LangGraph concatenates
    messages: Annotated[list[dict], operator.add]


def build_graph(llm, registry):
    tools = registry.schemas()

    def model(state: State) -> dict:
        msg = llm.chat(state["messages"], tools)
        return {"messages": [assistant_to_dict(msg)]}

    def run_tools(state: State) -> dict:
        calls = state["messages"][-1].get("tool_calls", [])
        return {
            "messages": [
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": registry.run(tc["function"]["name"], tc["function"]["arguments"]),
                }
                for tc in calls
            ]
        }

    def route(state: State) -> str:
        return "tools" if state["messages"][-1].get("tool_calls") else END

    g = StateGraph(State)
    g.add_node("model", model)
    g.add_node("tools", run_tools)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", route, ["tools", END])
    g.add_edge("tools", "model")
    return g.compile()


def run_langgraph_agent(task: str, llm, registry, max_steps: int = 15, on_update=None) -> str:
    graph = build_graph(llm, registry)
    start = {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task}]}
    # One "step" in agent.py = model node + tools node = 2 graph steps
    config = {"recursion_limit": 2 * max_steps}
    last = None
    try:
        # stream_mode="updates": one item per node run, e.g. {"tools": {"messages": [...]}}
        for update in graph.stream(start, config, stream_mode="updates"):
            if on_update:
                on_update(update)
            last = update
    except GraphRecursionError:
        return f"Stopped after {max_steps} steps without a final answer."
    return last["model"]["messages"][-1]["content"]


if __name__ == "__main__":
    from rich.console import Console

    from config import build_llm, load_settings
    from tools import default_registry

    sys.stdout.reconfigure(encoding="utf-8")
    console = Console()
    s = load_settings()

    def show(update: dict):
        for node, data in update.items():
            for m in data["messages"]:
                if node == "model":
                    for tc in m.get("tool_calls", []):
                        console.print(f"[cyan]model[/] → [bold]{tc['function']['name']}[/] {tc['function']['arguments']}")
                else:
                    console.print(f"   [dim]{m['content'][:300]}[/]")

    task = " ".join(sys.argv[1:]) or console.input("[bold]Task:[/] ")
    answer = run_langgraph_agent(task, build_llm(s), default_registry(s.workspace), s.max_steps, show)
    console.print(f"[green]{answer}[/]")
