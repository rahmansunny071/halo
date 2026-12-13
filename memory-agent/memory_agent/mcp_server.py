"""The memory tools as an MCP stdio server, for the Claude Code baseline and other MCP clients.

    python -m memory_agent.mcp_server --store /path/to/user.json [--date 2026-03-14]

The store is one JSON file, reloaded and saved on every call, so a harness can read or reset it
between sessions. `--date` (or `MEMORY_AGENT_DATE`) pins the clock for a replayed session; the
harness restarts the server with the next session's date.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from memory_agent.store import MemoryStore
from memory_agent.tools import TOOL_SPECS, ToolCall, call_tool


def build_server(store_path: Path, date: str) -> MCPServer:
    server = MCPServer("memory")
    descriptions = {s["function"]["name"]: s["function"]["description"] for s in TOOL_SPECS}

    def run(name: str, **arguments: str) -> str:
        store = MemoryStore.load_json(store_path)
        result = call_tool(store, ToolCall(name, arguments), date)
        store.save_json(store_path)
        return result.output

    @server.tool(description=descriptions["memory_save"])
    def memory_save(key: str, text: str) -> str:
        return run("memory_save", key=key, text=text)

    @server.tool(description=descriptions["memory_update"])
    def memory_update(key: str, text: str) -> str:
        return run("memory_update", key=key, text=text)

    @server.tool(description=descriptions["memory_forget"])
    def memory_forget(key: str) -> str:
        return run("memory_forget", key=key)

    @server.tool(description=descriptions["memory_search"])
    def memory_search(query: str) -> str:
        return run("memory_search", query=query)

    @server.tool(description=descriptions["profile_write"])
    def profile_write(text: str) -> str:
        return run("profile_write", text=text)

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, required=True, help="JSON file holding the store")
    parser.add_argument("--date", default=os.environ.get("MEMORY_AGENT_DATE"))
    args = parser.parse_args()
    date = args.date or dt.date.today().isoformat()
    build_server(args.store, date).run()


if __name__ == "__main__":
    main()
