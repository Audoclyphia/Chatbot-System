# import asyncio
# import sys
# import os
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.sse import sse_client
from contextlib import AsyncExitStack
from typing import Any, Dict, List

class MCPClient:
    def __init__(self):
        self.session: ClientSession = None
        self.exit_stack = AsyncExitStack()

    # connect
    async def connect_stdio(self, command: str, args: List[str], env: Dict = None):
        """Connect to a local MCP server via Stdio"""
        server_params = StdioServerParameters(command=command, args=args, env=env)
        read, write = await self.exit_stack.enter_async_context(stdio_client(server_params))
        self.session = await self.exit_stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        print("✅ Connected via Stdio")

    async def connect_sse(self, url: str):
        """Connect to a remote MCP server via SSE"""
        read, write = await self.exit_stack.enter_async_context(sse_client(url))
        self.session = await self.exit_stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        print("✅ Connected via SSE")

    # tools
    async def list_tools(self):
        result = await self.session.list_tools()
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "args_schema": tool.args_schema
            }
            for tool in result.tools
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any] = {}):
        result = await self.session.call_tool(name=name, arguments=arguments)
        return result.content

    # prompts
    async def list_prompts(self):
        result = await self.session.list_prompts()
        return result.prompts

    async def get_prompt(self, name: str, arguments: dict[str, str] = {}):
        result = await self.session.get_prompt(name=name, arguments=arguments)
        return result.messages
    
    # disconnect
    async def disconnect(self):
        await self.exit_stack.aclose()
        print("🔴 Disconnected")


# testing mcp client
# async def main():
#     client = MCPClient()

#     await client.connect_stdio(
#         command=sys.executable, 
#         args=["-m", "app.mcp.server"],
#         env={**os.environ}
#     )
#     # or: await client.connect_sse("http://localhost:8000/sse")

#     try:
#         # Tools
#         tools = await client.list_tools()
#         print("🔧 Tools:", [t.name for t in tools])

#         # Prompts
#         prompts = await client.list_prompts()
#         print("💬 Prompts:", [p.name for p in prompts])
#     finally:
#         await client.disconnect()

# asyncio.run(main())