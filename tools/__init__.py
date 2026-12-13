"""Tool registry: name -> (function, args schema, description).

Local tools describe their args with a pydantic model (validated here).
MCP tools arrive with a plain JSON schema (validated by their server).
"""

import json
from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, ValidationError


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., str]
    args_model: type[BaseModel] | None = None
    json_schema: dict | None = None

    def parameters(self) -> dict:
        if self.args_model is not None:
            params = self.args_model.model_json_schema()
            params.pop("title", None)
            return params
        # "$schema" is valid JSON Schema but some providers reject it in tool params
        params = {k: v for k, v in (self.json_schema or {}).items() if k != "$schema"}
        return {"type": "object", "properties": {}, **params}

    def usage(self) -> str:
        """One-line reminder of the expected args, appended to argument errors."""
        params = self.parameters()
        required = set(params.get("required", []))
        parts = [
            f'"{k}": {v.get("type", "any")}{" (required)" if k in required else ""}'
            for k, v in params.get("properties", {}).items()
        ]
        return f"Expected JSON object: {{{', '.join(parts)}}}"

    def schema(self) -> dict:
        """OpenAI-style function schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters(),
            },
        }


class Registry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def register(self, name: str, description: str, args_model: type[BaseModel]):
        def deco(fn):
            self.tools[name] = Tool(name, description, fn, args_model=args_model)
            return fn

        return deco

    def register_raw(self, name: str, description: str, json_schema: dict, fn: Callable[..., str]):
        """Register a tool described by a JSON schema instead of a pydantic model (MCP)."""
        self.tools[name] = Tool(name, description, fn, json_schema=json_schema)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def run(self, name: str, raw_args: str) -> str:
        """Run a tool. Errors are returned as text so the model can self-correct."""
        tool = self.tools.get(name)
        if tool is None:
            return f"ERROR: unknown tool '{name}'. Available: {', '.join(self.tools)}"
        try:
            parsed = json.loads(raw_args or "{}")
        except json.JSONDecodeError as e:
            return f"ERROR: arguments for {name} are not valid JSON ({e}). {tool.usage()}"
        if not isinstance(parsed, dict):  # e.g. ["README.md"] or null
            return (
                f"ERROR: arguments for {name} must be a JSON object, "
                f"got {type(parsed).__name__}. {tool.usage()}"
            )
        known = tool.parameters().get("properties", {})
        problems = [f"unknown argument '{k}'" for k in parsed if k not in known]
        args = parsed
        if tool.args_model is not None:
            try:
                args = tool.args_model(**parsed).model_dump()
            except ValidationError as e:
                # Short "field: message" lines; pydantic's full text has URLs and class names
                problems += [f"'{'.'.join(map(str, err['loc']))}': {err['msg']}" for err in e.errors()]
        if problems:
            return f"ERROR: invalid arguments for {name}: {'; '.join(problems)}. {tool.usage()}"
        try:
            return str(tool.fn(**args))
        except Exception as e:  # tool failures go back to the model, not crash the loop
            return f"ERROR: {type(e).__name__}: {e}"


def default_registry(workspace, llm=None, on_event=None, subagent_steps: int = 10, hooks=None, instructions=None, permissions=None) -> Registry:
    """Local tools. Pass `llm` to also get spawn_agent (subagents get no spawn_agent)."""
    from tools import files, shell

    reg = Registry()
    files.register(reg, workspace)
    shell.register(reg, workspace)
    if instructions is not None and instructions.skills:
        from tools import skills

        skills.register(reg, instructions.skills)
    if llm is not None:
        from tools import agents

        agents.register(reg, workspace, llm, on_event, subagent_steps, hooks, instructions, permissions)
    return reg
