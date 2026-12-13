"""spawn_agent: run a subagent with a fresh context and return only its summary.

Same idea as Claude Code's subagents: the child does the noisy exploring (file
dumps, failed attempts) in its own message list, and the parent's context only
grows by one short answer. The child can't see the parent's conversation, so
the task has to be self-contained.
"""

from pydantic import BaseModel, Field

SUBAGENT_RULES = """
You are a subagent working for another agent. It cannot see your tool calls,
only your final answer. Make that answer a complete, concise summary of what
you found or did, including file names and key facts."""


class SpawnArgs(BaseModel):
    task: str = Field(
        description="Self-contained task for the subagent. It cannot see this "
        "conversation, so include every detail it needs."
    )


def register(reg, workspace, llm, on_event=None, max_steps: int = 10, hooks=None, instructions=None, permissions=None):
    @reg.register(
        "spawn_agent",
        "Delegate a self-contained subtask (e.g. searching many files) to a subagent "
        "with a fresh context. Returns only its final summary.",
        SpawnArgs,
    )
    def spawn_agent(task: str) -> str:
        from agent import SYSTEM_PROMPT, run_agent
        from tools import default_registry

        def child_event(kind, data):  # tag child events so logs/CLI can tell them apart
            if on_event:
                on_event(kind, {**data, "agent": "sub"})

        # No llm passed -> the child gets no spawn_agent: depth is capped at 1
        answer = run_agent(
            task,
            llm,
            default_registry(workspace, instructions=instructions),
            max_steps=max_steps,
            on_event=child_event,
            # project rules and skills bind the child too, like hooks do
            system_prompt=(instructions.prompt if instructions else SYSTEM_PROMPT) + "\n" + SUBAGENT_RULES,
            hooks=hooks,
            permissions=permissions,
        )
        return f"Subagent result:\n{answer}"
