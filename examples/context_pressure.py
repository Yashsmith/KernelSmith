"""
Standalone ContextKernel demo.
Simulates a long conversation that exceeds the budget and shows eviction.

Run: PYTHONPATH=src python examples/context_pressure.py
"""

from __future__ import annotations

import asyncio
from typing import Any

from agentcore import ContextKernel


def format_evicted_message(message: dict[str, Any]) -> str:
	return f"  [evicted] {message['role']}: {str(message['content'])[:40]}..."


async def main() -> None:
	kernel = ContextKernel(
		token_budget=600,
		eviction="recency",
		on_evict=lambda message: print(format_evicted_message(message)),
	)

	messages: list[dict[str, Any]] = [{"role": "system", "content": "You are a helpful assistant."}]

	trimmed: list[dict[str, Any]] = messages
	for index in range(30):
		messages.append({"role": "user", "content": f"Turn {index}: " + ("x" * 50)})
		messages.append({"role": "assistant", "content": f"Response {index}: " + ("y" * 50)})

		trimmed = await kernel.trim(messages)
		stats = kernel.stats()
		print(
			f"Turn {index:02d}: buffer={stats['message_count']} msgs, "
			f"tokens={stats['token_total']}/{stats['token_budget']} "
			f"({float(stats['utilization']) * 100:.0f}%)"
		)

	print(f"\nFinal: {len(trimmed)} messages in context out of {len(messages)} total")


if __name__ == "__main__":
	asyncio.run(main())