"""Minimal MCP client over stdio, written by hand (no `mcp` SDK).

MCP over stdio = start the server as a subprocess, then exchange JSON-RPC 2.0
messages, one JSON object per line, on its stdin/stdout:

    client                              server
      | -- initialize ------------------> |
      | <------------- capabilities ----- |
      | -- notifications/initialized ---> |   (notification: no id, no reply)
      | -- tools/list ------------------> |
      | <------- [{name, inputSchema}] -- |
      | -- tools/call {name, arguments} > |
      | <------- {content: [...]} ------- |

Each server tool is registered as `mcp__<server>__<tool>`, the same naming
Claude Code uses, so tools from different servers can't collide.

Limits of this minimal client: no timeouts on reads, server stderr is
discarded, and server->client requests other than `ping` are refused.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

PROTOCOL_VERSION = "2025-06-18"


class MCPClient:
    def __init__(self, name: str, command: str, args: list[str] | None = None, env: dict | None = None):
        self.name = name
        # shutil.which finds e.g. npx.cmd on Windows, which Popen won't find by bare name
        exe = shutil.which(command) or command
        self.proc = subprocess.Popen(
            [exe, *(args or [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,  # servers log to stderr; keep the CLI readable
            text=True,
            encoding="utf-8",
            env={**os.environ, **(env or {})},
        )
        self._next_id = 0
        self.server_info = self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "mini-harness", "version": "0.1.0"},
            },
        )
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, msg: dict):
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict | None = None) -> dict:
        self._next_id += 1
        my_id = self._next_id
        self._send({"jsonrpc": "2.0", "id": my_id, "method": method, "params": params or {}})
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise ConnectionError(f"MCP server '{self.name}' closed the connection")
            msg = json.loads(line)
            if "method" in msg:  # a request/notification *from* the server
                if "id" in msg:
                    reply = {"result": {}} if msg["method"] == "ping" else {
                        "error": {"code": -32601, "message": "not supported by mini-harness"}
                    }
                    self._send({"jsonrpc": "2.0", "id": msg["id"], **reply})
                continue
            if msg.get("id") != my_id:
                continue
            if "error" in msg:
                raise RuntimeError(f"MCP {self.name} {method}: {msg['error'].get('message')}")
            return msg["result"]

    def list_tools(self) -> list[dict]:
        tools, cursor = [], None
        while True:  # results can be paginated
            result = self.request("tools/list", {"cursor": cursor} if cursor else {})
            tools += result.get("tools", [])
            cursor = result.get("nextCursor")
            if not cursor:
                return tools

    def call_tool(self, name: str, arguments: dict) -> str:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        parts = []
        for item in result.get("content", []):
            if item.get("type") == "text":
                parts.append(item["text"])
            else:  # images, audio, resources: the model can't use the bytes here
                parts.append(f"[{item.get('type')} content omitted]")
        text = "\n".join(parts) or "(no content)"
        return f"ERROR: {text}" if result.get("isError") else text

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def tool_name(server: str, tool: str) -> str:
    # OpenAI-style function names: [a-zA-Z0-9_-], max 64 chars
    return re.sub(r"[^a-zA-Z0-9_-]", "_", f"mcp__{server}__{tool}")[:64]


def register_mcp(reg, client: MCPClient) -> list[str]:
    """Add every tool of an MCP server to the registry. Returns the names added."""
    names = []
    for t in client.list_tools():
        name = tool_name(client.name, t["name"])
        fn = lambda _tool=t["name"], **kw: client.call_tool(_tool, kw)  # bind name now, not at call time
        reg.register_raw(name, t.get("description", ""), t.get("inputSchema", {}), fn)
        names.append(name)
    return names


def load_mcp(reg, config_path: Path) -> list[MCPClient]:
    """Start servers from a config shaped like Claude Code's .mcp.json:
    {"mcpServers": {"time": {"command": "uvx", "args": ["mcp-server-time"]}}}
    """
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    clients = []
    for name, spec in config.get("mcpServers", {}).items():
        client = MCPClient(name, spec["command"], spec.get("args"), spec.get("env"))
        register_mcp(reg, client)
        clients.append(client)
    return clients
