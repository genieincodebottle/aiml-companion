"""Skill 5, MCP. The same tools, offered to any app that supports the Model Context Protocol.

Start it with: uv run python -m shop.mcp_server
"""

import asyncio
import os

import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from .config import load
from .payments import Payments
from .search import HelpPages
from .tools import TOOLS, Tools
from .trace import Trace

# A real server gets the customer from the sign-in. Here it's an environment variable.
tools = Tools(os.environ.get("CUSTOMER", "raj"), load("orders.json"), Payments(), HelpPages(), Trace())


async def list_tools(context, params):
    return types.ListToolsResult(tools=[
        types.Tool(name=t["name"], description=t["description"], input_schema=t["parameters"]) for t in TOOLS])


async def call_tool(context, params):
    result = tools.run(params.name, params.arguments or {})
    return types.CallToolResult(content=[types.TextContent(type="text", text=result)])


server = Server("shop", on_list_tools=list_tools, on_call_tool=call_tool)


async def main():
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
