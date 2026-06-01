"""
Basic parallel tool execution.
Two tools run in parallel.

Run: OPENAI_API_KEY=... PYTHONPATH=src python examples/basic_parallel.py
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

import agentcore
from openai import AsyncOpenAI

client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])


@agentcore.wrap(token_budget=8000, eviction="lru", parallel_tools=True)
async def research_agent(messages: list[dict[str, Any]]) -> Any:
	response = await client.chat.completions.create(
		model="gpt-4o",
		messages=messages,
		tools=[
			{
				"type": "function",
				"function": {
					"name": "search_web",
					"description": "Search the web for a query",
					"parameters": {
						"type": "object",
						"properties": {"query": {"type": "string"}},
						"required": ["query"],
					},
				},
			},
			{
				"type": "function",
				"function": {
					"name": "read_file",
					"description": "Read a file by path",
					"parameters": {
						"type": "object",
						"properties": {"path": {"type": "string"}},
						"required": ["path"],
					},
				},
			},
		],
	)
	return response


@research_agent.scheduler.tool
async def search_web(query: str) -> str:
	await asyncio.sleep(0.5)
	return f"[search results for: {query}]"


@research_agent.scheduler.tool
async def read_file(path: str) -> str:
	await asyncio.sleep(0.3)
	return f"[file contents of: {path}]"


async def main() -> None:
	messages = [
		{"role": "system", "content": "You are a research assistant."},
		{
			"role": "user",
			"content": "Search for 'AI trends 2026' and read 'notes.txt' at the same time.",
		},
	]
	response = await research_agent(messages)
	print("Agent response:", response.choices[0].message.content or "(tool calls)")
	print(research_agent.tracer.summary())


if __name__ == "__main__":
	asyncio.run(main())