# mini-harness

A from-scratch agent harness on Gemini Flash, for learning how tools like
Claude Code work: agent loop, tools, retry/failover, loop detection, context
compaction, subagents, MCP, run logs and evals. See `CLAUDE.md` for context,
decisions and roadmap.

```bash
uv sync
cp .env.example .env    # fill GEMINI_API_KEY and MODEL
uv run python main.py "list the files here and summarize README.md"
uv run pytest
uv run python -m evals.run   # eval set against the real model (uses quota)
```

## How one task flows

Real call order from `uv run python main.py "how many lines does README.md have? use wc"`
(2 model calls, 1 tool call). Small helpers are left out.

```
main.py  main()                                      ── 1. SETUP (once) ─────────────
│
├─ config.py  load_settings()                        read .env → Settings
├─ config.py  build_llm(s)                           one provider → LLM
│    └─ llm.py  LLM.__init__()                       (FailoverLLM if FALLBACK_* is set)
├─ runlog.py  RunLog.__init__()                      create runs/<timestamp>.jsonl
│    └─ RunLog.__call__('meta')                      first log line: providers, task
├─ instructions.py  load_instructions()              system.md + HARNESS.md files + skill list
├─ tools/__init__.py  default_registry()             build the toolbox
│    ├─ tools/files.py   register()                 + list_dir, read_file, write_file
│    ├─ tools/shell.py   register()                 + run_command
│    └─ tools/agents.py  register()                 + spawn_agent (because llm was passed)
│
└─ agent.py  run_agent(task, llm, registry, ...)     ── 2. THE LOOP (repeats) ───────
   │
   ├─ Registry.schemas()                             tools → JSON schemas for the model
   ├─ on_event('start')  ──► RunLog + show
   │
   │  ┌─ STEP 1 ───────────────────────────────────────────────────────────────┐
   ├─ context.py  compact(messages)                  shrink old tool results (none yet)
   ├─ llm.py      LLM.chat(messages, tools)          🌐 HTTP to Gemini
   │                ← tool_calls=[run_command("wc -l README.md")]
   ├─ agent.py    assistant_to_dict(msg)             SDK object → dict (keeps thought_signature)
   ├─ on_event('llm_call')   ──► RunLog + show       latency, tokens, provider
   ├─ on_event('tool_call')  ──► RunLog + show
   ├─ agent.py  run_tool()                           PreToolUse hooks → permission check (allow / ask / deny)
   ├─ tools/__init__.py  Registry.run('run_command', '{"command": ...}')
   │    └─ tools/shell.py  run_command()             parse JSON → validate → subprocess
   │                         ← "exit=0\n14 README.md"
   ├─ on_event('tool_result') ──► RunLog + show
   ├─ agent.py    call_key(...)                      loop detection: count this call
   │              messages.append(tool result)
   │  └────────────────────────────────────────────────────────────────────────┘
   │
   │  ┌─ STEP 2 ───────────────────────────────────────────────────────────────┐
   ├─ compact(messages) → LLM.chat(messages, tools)  🌐 HTTP to Gemini
   │                ← text only, no tool_calls
   ├─ assistant_to_dict(msg)
   ├─ on_event('llm_call')  ──► RunLog + show
   ├─ on_event('final')     ──► RunLog + show        no tool calls = done
   │  └────────────────────────────────────────────────────────────────────────┘
   └─ return "README.md has 14 lines."
                                                     ── 3. OUTPUT ───────────────────
main(): close MCP clients, print log path + tokens, print the Answer panel
```

The same flow as a sequence:

```
 main        run_agent       compact    LLM.chat       Gemini    Registry.run   on_event
  │              │              │           │             │            │       (log+show)
  │──run_agent──►│              │           │             │            │           │
  │              │──'start'───────────────────────────────────────────────────────►│
  │              │──compact────►│           │             │            │           │
  │              │◄─messages────│           │             │            │           │
  │              │──chat───────────────────►│──HTTP POST─►│            │           │
  │              │◄─tool_calls──────────────│◄────────────│            │           │
  │              │──'llm_call','tool_call'────────────────────────────────────────►│
  │              │──run("run_command")────────────────────────────────►│           │
  │              │◄─"exit=0\n14 README.md"─────────────────────────────│           │
  │              │──'tool_result'─────────────────────────────────────────────────►│
  │              │   (append result, loop check)                                   │
  │              │──compact → chat ────────►│──HTTP POST─►│            │           │
  │              │◄─text, no tool_calls─────│◄────────────│            │           │
  │              │──'llm_call','final'────────────────────────────────────────────►│
  │◄─answer──────│
```

What to notice:

1. **One `on_event`, two listeners.** Each event goes to the `on_event` closure in
   `main.py`, which calls `RunLog` (file) and then `show` (terminal). The loop
   doesn't know either exists.
2. **The model is only reached through `LLM.chat`.** Everything else is plain
   Python. Each step is *compact → chat → run tools*.
3. **The model never runs a tool.** It only *names* one in its reply;
   `Registry.run` is the single place that name becomes a real function call.
4. **Setup runs once; the STEP block repeats** until the model answers without
   tool calls, `MAX_STEPS` is hit, or a loop is detected. `messages` grows every
   step, which is why `compact()` exists.
5. **A subagent is the same loop, nested.** With `spawn_agent`, a second
   `run_agent` runs inside `Registry.run('spawn_agent')` with its own `messages`;
   only its final answer comes back as the tool result.

To trace a flow yourself, run `main.py` under `sys.setprofile` (a hook called
on every function call/return) and print only calls whose file is in this project.

## Continue in Claude Code

Open this folder and run `claude`. `CLAUDE.md` has the roadmap, layout and
known gaps.
