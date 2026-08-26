"""
MCP Visualizer Client
=====================
Connects to server.py and lets you chat to:
  • Read files (txt, pdf, docx, csv, xlsx, pptx)
  • Summarize text
  • Generate Word Cloud, LDA, Flowchart, Concept Map

Usage:
    python client.py server.py
"""

import asyncio
import os
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI

load_dotenv()

OPENAI_MODEL = "openai/gpt-oss-20b:free"

SYSTEM_PROMPT = """You are a smart document analysis and visualization assistant.

You have access to these tools:
  • read_file           – Read text from .txt .pdf .docx .csv .xlsx .pptx .md files
  • summarize_text      – Summarize extracted text using Claude AI
  • generate_wordcloud  – Create a word-cloud PNG from text
  • generate_lda        – Run LDA topic modelling → interactive HTML
  • generate_flowchart  – Build a flowchart from a list of steps → PNG
  • generate_concept_map – Build an interactive concept-map HTML from text

WORKFLOW GUIDANCE:
  1. When a user gives you a file path, use read_file first to extract its text.
  2. Then, based on what they ask, call the appropriate tool(s):
     - "summarize"       → summarize_text
     - "word cloud"      → generate_wordcloud
     - "topics" / "LDA"  → generate_lda
     - "flowchart"       → generate_flowchart (ask for steps if not provided)
     - "concept map"     → generate_concept_map
  3. You may chain multiple tools in one turn (e.g. read → summarize AND word cloud).
  4. Always report saved file paths to the user so they can open the output.

For flowcharts, ask the user to describe the process steps if they haven't already.
For generate_flowchart, pass steps as a JSON list of objects with "label" and "shape" keys.
Diamond (decision) nodes also need "yes" and "no" keys pointing to step labels.
"""


class VisualizerClient:
    def __init__(self):
        self.session: ClientSession | None = None
        self.exit_stack = AsyncExitStack()
        self.openai = AsyncOpenAI(
            api_key=os.environ.get("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
        )
        self._tools_cache = None

    async def connect(self, server_script: str):
        path = Path(server_script).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Server script not found: {server_script}")

        server_params = StdioServerParameters(
            command="uv",
            args=["--directory", str(path.parent), "run", path.name],
            env=None,
        )
        transport = await self.exit_stack.enter_async_context(stdio_client(server_params))
        self.stdio, self.write = transport
        self.session = await self.exit_stack.enter_async_context(
            ClientSession(self.stdio, self.write)
        )
        await self.session.initialize()

        tools = (await self.session.list_tools()).tools
        self._tools_cache = tools
        print("\n✅  Connected to Visualizer Server")
        print("     Tools:", [t.name for t in tools])
        print()

    def _openai_tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.inputSchema,
                },
            }
            for t in (self._tools_cache or [])
        ]

    async def process_query(self, query: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        openai_tools = self._openai_tools()

        while True:
            response = await self.openai.chat.completions.create(
                model=OPENAI_MODEL,
                messages=messages,
                tools=openai_tools,
            )
            message = response.choices[0].message

            if not message.tool_calls:
                return message.content or "(no response)"

            messages.append(message)

            for call in message.tool_calls:
                tool_name = call.function.name
                try:
                    tool_args = json.loads(call.function.arguments)
                except json.JSONDecodeError:
                    tool_args = {}

                print(f"  🔧 Calling tool: {tool_name}")
                if tool_args:
                    preview = str(tool_args)[:120]
                    print(f"     Args: {preview}{'...' if len(str(tool_args)) > 120 else ''}")

                result = await self.session.call_tool(tool_name, tool_args)

                # result.content is a list of content blocks
                result_text = ""
                for block in result.content:
                    if hasattr(block, "text"):
                        result_text += block.text
                    else:
                        result_text += str(block)

                print(f"  ✅ Result: {result_text[:200]}")

                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result_text,
                })

    async def chat_loop(self):
        print("=" * 60)
        print("  📊  MCP Visualizer Client")
        print("=" * 60)
        print("Commands:")
        print("  • Give a file path to read it")
        print("  • Ask for 'summary', 'word cloud', 'LDA', 'flowchart',")
        print("    or 'concept map' of any text or file")
        print("  • Type 'quit' to exit")
        print()

        while True:
            try:
                query = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                print("\nGoodbye! 👋")
                break

            print()
            try:
                reply = await self.process_query(query)
                print(f"Assistant: {reply}\n")
            except Exception as e:
                print(f"Error: {e}\n")

    async def cleanup(self):
        await self.exit_stack.aclose()


async def main():
    if len(sys.argv) < 2:
        print("Usage: python client.py <server.py>")
        print("Example: python client.py server.py")
        return

    client = VisualizerClient()
    try:
        await client.connect(sys.argv[1])
        await client.chat_loop()
    finally:
        await client.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
