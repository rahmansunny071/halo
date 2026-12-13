import asyncio

from memory_agent.mcp_server import build_server
from memory_agent.store import MemoryStore
from memory_agent.tools import TOOL_NAMES


def test_mcp_server_exposes_the_tools_and_persists_the_store(tmp_path):
    path = tmp_path / "user.json"
    server = build_server(path, "2026-05-01")

    async def scenario() -> list:
        tools = await server.list_tools()
        await server.call_tool("memory_save", {"key": "city", "text": "Austin"})
        await server.call_tool("memory_update", {"key": "city", "text": "Seattle"})
        return [t.name for t in tools]

    names = asyncio.run(scenario())
    assert sorted(names) == sorted(TOOL_NAMES)
    note = MemoryStore.load_json(path).notes["city"]
    assert [v.text for v in note.versions] == ["Austin", "Seattle"]
    assert note.versions[0].superseded_at == "2026-05-01"
