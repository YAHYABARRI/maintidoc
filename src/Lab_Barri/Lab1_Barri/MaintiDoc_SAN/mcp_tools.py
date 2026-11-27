"""Client MCP stdio strict et trace locale de MaintiDoc."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import anyio
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

APP_DIR = Path(__file__).resolve().parent
ALLOWED_TOOLS = frozenset(
    {"get_equipment_history", "get_open_tickets", "create_ticket"}
)
SERVER_PATH = APP_DIR / "mcp_demo_server.py"
DATA_DIR = Path(os.getenv("MAINTIDOC_MCP_DATA_DIR", APP_DIR / "data"))
TRACE_PATH = DATA_DIR / "mcp_tool_trace.jsonl"
SERVER_LOG_PATH = DATA_DIR / "mcp_server.log"


def record_trace(entry: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with TRACE_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


async def call_mcp_tool_async(tool_name: str, arguments: dict) -> dict:
    if tool_name not in ALLOWED_TOOLS:
        raise ValueError(f"Outil MCP non autorisé : {tool_name}")
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
        env={**os.environ, "MAINTIDOC_MCP_DATA_DIR": str(DATA_DIR)},
    )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Le flux stderr d'IPython ne fournit pas fileno() sous Windows. Un vrai
    # fichier garde les diagnostics et fonctionne dans terminal, notebook et Streamlit.
    with SERVER_LOG_PATH.open("a", encoding="utf-8") as server_log:
        transport = stdio_client(server, errlog=server_log)
        async with Client(transport) as client:
            listed = await client.list_tools()
            available = {tool.name for tool in listed.tools}
            if available != ALLOWED_TOOLS:
                raise RuntimeError(
                    f"Outils MCP inattendus : {sorted(available)}"
                )
            result = await client.call_tool(tool_name, arguments)
    structured = (
        result.structured_content
        if isinstance(result.structured_content, dict)
        else None
    )
    return {
        "structured_content": structured,
        "is_error": bool(result.is_error),
        "trace": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tool": tool_name,
            "arguments": arguments,
            "is_error": bool(result.is_error),
            "result": structured,
        },
    }


def call_mcp_tool(tool_name: str, arguments: dict) -> dict:
    return anyio.run(call_mcp_tool_async, tool_name, arguments)
