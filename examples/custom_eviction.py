"""
Custom eviction strategy demo.
Drops only plain assistant messages (no tool calls) when under pressure.

Run: PYTHONPATH=src python examples/custom_eviction.py
"""

from __future__ import annotations

import asyncio
from typing import Any

from agentcore import ContextKernel, EvictionPolicy
from agentcore.context.buffer import TokenAwareBuffer


class DropPlainAssistantMessages(EvictionPolicy):
	"""Only evicts assistant messages that have no tool_calls."""

	def select_for_eviction(
		self,
		buffer: TokenAwareBuffer,
		tokens_to_free: int,
	) -> list[int]:
		freed = 0
		to_drop: list[int] = []
		for position, buffered_message in enumerate(buffer.buffered):
			if freed >= tokens_to_free:
				break
			message = buffered_message.message
			if (
				message.get("role") == "assistant"
				and not message.get("tool_calls")
				and position != 0
				and position != len(buffer.buffered) - 1
			):
				to_drop.append(position)
				freed += buffered_message.tokens
		return to_drop


async def main() -> None:
	kernel = ContextKernel(
		token_budget=150,
		eviction=DropPlainAssistantMessages(),
		on_evict=lambda message: print(f"  evicted: {message['role']} ({message.get('content', '')[:30]})"),
	)

	messages: list[dict[str, Any]] = [
		{"role": "system", "content": "You are an assistant."},
		{"role": "user", "content": "What is Python?"},
		{"role": "assistant", "content": "Python is a programming language. " * 10},
		{"role": "user", "content": "Write some code."},
		{
			"role": "assistant",
			"content": None,
			"tool_calls": [
				{
					"id": "tc1",
					"type": "function",
					"function": {"name": "run_code", "arguments": "{}"},
				}
			],
		},
		{"role": "tool", "tool_call_id": "tc1", "content": "Code executed."},
		{"role": "user", "content": "Now explain it."},
		{"role": "assistant", "content": "The code does the following: " * 10},
	]

	trimmed = await kernel.trim(messages)
	print(f"Original: {len(messages)} messages")
	print(f"Trimmed:  {len(trimmed)} messages")
	print(kernel.stats())


if __name__ == "__main__":
	asyncio.run(main())