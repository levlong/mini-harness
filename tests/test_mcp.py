"""MCP client against a fake stdio server (a real subprocess, no network)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agent import run_agent
from mcp_client import MCPClient, load_mcp, register_mcp, tool_name
from tools import Registry

SERVER = str(Path(__file__).with_name("fake_mcp_server.py"))


@pytest.fixture
def client():
    c = MCPClient("calc", sys.executable, [SERVER])
    yield c
    c.close()


def test_handshake_and_list(client):
    assert client.server_info["serverInfo"]["name"] == "fake"
    assert [t["name"] for t in client.list_tools()] == ["add"]


def test_registered_tool_runs_through_registry(client):
    reg = Registry()
    assert register_mcp(reg, client) == ["mcp__calc__add"]
    params = reg.tools["mcp__calc__add"].schema()["function"]["parameters"]
    assert "$schema" not in params and params["required"] == ["a", "b"]

    assert reg.run("mcp__calc__add", json.dumps({"a": 2, "b": 3})) == "5"
    assert reg.run("mcp__calc__add", json.dumps({"a": 2})) == "ERROR: a and b are required"  # server-side isError
    assert "unknown argument 'c'" in reg.run("mcp__calc__add", json.dumps({"a": 1, "b": 2, "c": 3}))


def test_agent_uses_mcp_tool(client, tmp_path):
    cfg = tmp_path / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {"calc": {"command": sys.executable, "args": [SERVER]}}}))
    reg = Registry()
    clients = load_mcp(reg, cfg)
    script = [
        NS(content=None, tool_calls=[NS(id="c1", function=NS(name="mcp__calc__add", arguments='{"a": 40, "b": 2}'))]),
        NS(content="40 + 2 = 42", tool_calls=None),
    ]
    seen = []

    class Fake:
        def chat(self, messages, tools=None):
            seen.append(messages[-1])
            return script.pop(0)

    assert run_agent("add 40 and 2", Fake(), reg) == "40 + 2 = 42"
    assert seen[1]["content"] == "42"
    for c in clients:
        c.close()


def test_tool_name_is_sanitized():
    assert tool_name("my server", "get.time") == "mcp__my_server__get_time"
