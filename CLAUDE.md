# mini-harness

A minimal AI agent harness written from scratch, for learning. The goal is to
understand what tools like Claude Code do under the hood (agent loop, tools,
retries, context, subagents), not to replace them.

## Background (from the planning chat)

- Owner: Long. Company uses Claude Code; this project is for learning harness
  engineering so he can use Claude Code better (CLAUDE.md, subagents, skills,
  hooks) and debug it when it misbehaves.
- Model: Google Gemini **Flash** on the free tier, called through Gemini's
  OpenAI-compatible endpoint. Key from https://aistudio.google.com/apikey.
  Copy the exact model ID from https://ai.google.dev/gemini-api/docs/models
  (prefer stable over preview models; preview models have tighter limits).
- Free-tier facts to respect: limits are per project (not per key), daily
  quota resets at midnight Pacific time, overruns return `429
  RESOURCE_EXHAUSTED`, and free-tier data may be used by Google to improve
  products — **never send company or client data** (SAP, etc.).
- Later options already discussed: OpenRouter `:free` models or Groq as a
  fallback provider; local models via Ollama (raise context: Ollama's default
  is tiny); 9router as a gateway once the hand-written failover is understood.

## Decisions

- **No agent framework at first** (no LangChain/LangGraph). The loop in
  `agent.py` is the thing being learned. Compare with LangGraph later.
- Use the `openai` SDK everywhere so switching provider = changing
  `BASE_URL` + `MODEL` in `.env`.
- Write retry/backoff by hand in `llm.py` (no tenacity).
- Tools are plain functions with a pydantic args model, registered in
  `tools/__init__.py`.

## Stack

Python 3.12+, uv, openai, pydantic, python-dotenv, rich, pytest.

```bash
uv sync                      # install
cp .env.example .env         # then fill GEMINI_API_KEY and MODEL
uv run python main.py "list the files here and summarize README.md"
uv run pytest                # tests use a fake LLM, no network
uv run python -m evals.run   # eval set against the real model (uses quota)
uv run python -m evals.run --instructions evals/instructions/short.md   # compare instruction files
uv run --group langgraph python langgraph_agent.py "task"   # LangGraph version
uv run --group langgraph pytest                              # incl. LangGraph tests
```

## Layout

- `config.py` — settings from `.env`; `build_llm()` returns one `LLM` or a `FailoverLLM`
- `llm.py` — thin client: chat call + retry with exponential backoff on 429 / connection errors; `FailoverLLM` moves to the next provider (and stays) once one is exhausted
- `tools/` — registry (pydantic or raw JSON-schema tools) + `files.py` (read/write/list, sandboxed to WORKSPACE), `shell.py` (whitelisted commands, no shell=True), `agents.py` (`spawn_agent`: subagent with fresh context, depth 1)
- `context.py` — `compact()`: truncates all but the newest `KEEP_TOOL_RESULTS` tool results in what's sent (history and log stay full)
- `mcp_client.py` — hand-written stdio MCP client; tools registered as `mcp__<server>__<tool>`; config in `mcp.json` (see `mcp.example.json`; not `.mcp.json`, which Claude Code itself would load)
- `agent.py` — the loop: call model → run tool calls → append results → repeat until no tool calls, `MAX_STEPS`, or a loop (same tool+args+result `LOOP_LIMIT` times)
- `hooks.py` — PreToolUse/PostToolUse shell-command hooks, Claude Code-shaped (JSON on stdin; exit 2 = block; `permissionDecision`, `updatedInput`, `decision: block`, `additionalContext`); `agent.run_tool()` wraps every tool call with them, subagents included. Config in `hooks.json` (see `hooks.example.json`), scripts in `hook_scripts/`
- `permissions.py` — allow/ask/deny rules (`tool` or `tool(pattern)`) from `permissions.json`; deny > ask > allow, unlisted = ask. Checked in `agent.run_tool()` after PreToolUse hooks, subagents included. y/a/n prompt in `main.py`; no terminal = ask becomes refuse. Evals use `evals/permissions.json`
- `instructions.py` — builds the system prompt: `prompts/system.md` + `HARNESS.md` from parent dirs and WORKSPACE (outermost first) + one line per skill. Skill bodies (`.harness/skills/<name>/SKILL.md`) load on demand via `load_skill` (`tools/skills.py`), and `compact()` never truncates them. Not named CLAUDE.md, so a parent folder's CLAUDE.md is never sent to the provider
- `runlog.py` — `on_event` sink that appends every event to `runs/<timestamp>.jsonl` (messages, tool calls, latency, tokens)
- `main.py` — CLI with rich output; prints the log path + total tokens at the end
- `evals/` — `cases.py` (task + files + outcome check) and `run.py` (scorecard, results to `runs/eval-*.jsonl` with a tool trace)
- `langgraph_agent.py` — same agent as a LangGraph graph, for comparison (optional `langgraph` dependency group)
- `tests/` — loop tests with a scripted fake LLM; `fake_mcp_server.py` for MCP tests

## Roadmap (do in order)

1. [x] Get a real run working against Gemini Flash.
2. [x] Log every turn to `runs/*.jsonl` (messages, tool calls, latency, tokens).
3. [x] Loop detection: stop if the same tool+args repeats N times.
4. [x] Feed tool/JSON errors back to the model so it self-corrects.
5. [x] Provider failover (Gemini → OpenRouter/Groq) on repeated 429.
6. [x] Context management: truncate/summarize old tool results.
7. [x] `spawn_agent` tool = subagent with a fresh context, returns a summary only.
8. [x] MCP client support.
9. [x] Small eval set (tasks + expected outcomes) to compare models/prompts.
10. [x] Rebuild the same agent in LangGraph and compare.
11. [x] Hooks: `PreToolUse` / `PostToolUse` callbacks that can *block* a tool call
    (reason goes back to the model) or *modify* its args/result, not just observe
    like `on_event`. Configure as shell commands in a JSON file, receiving the
    event as JSON on stdin (same shape as Claude Code hooks).
12. [x] Instruction loading: build the system prompt from files instead of the
    hard-coded `SYSTEM_PROMPT`: a `CLAUDE.md`-style file from the workspace (and
    parent dirs), plus optional skills loaded on demand. Log the final prompt and
    measure with evals how instruction length/wording changes results.
13. [x] Permissions: per-tool allow / ask / deny rules (e.g. allow `read_file`,
    ask for `write_file` and `run_command`, deny `run_command(python -c *)`), with
    a y/n prompt in the CLI and a non-interactive mode for evals. Closes the
    "shell reaches outside WORKSPACE" gap below.

## Known gaps

- No real sandbox. Permissions put a person in front of unlisted shell commands
  and refuse them when nobody is there, but an *approved* command can still reach
  anything the user can: `pytest` or `python x.py` runs whatever code the model
  wrote. Pattern rules are text matching, not containment, and hooks fail *open*
  (a crashing hook doesn't block). Isolation needs a container/OS sandbox.
- File contents read by tools go to the provider. `read_file(*.env)` is denied,
  but an approved `grep -r` could still print `.env`.
- Loop detection only catches *identical* calls; a model varying its search
  args can still burn all MAX_STEPS (the system prompt now covers the known case).
- `HARNESS.md` and skills are trusted as-is: running in a cloned repo means
  following whatever its files say (prompt injection).
- `langgraph_agent.py` has only the base prompt: no hooks, permissions, HARNESS.md
  or skills. It runs tools unchecked.
- Failover is tested with fakes only until a FALLBACK_* key is set.

## Conventions

- Keep files small and readable; this is a learning codebase.
- Every new tool gets a test.
- Explanations to Long: practical and builder-oriented; diagrams welcome.
