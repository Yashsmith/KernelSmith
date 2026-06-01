"""LRU eviction: drop oldest messages first, never touching the system prompt."""

from __future__ import annotations

from agentcore.context.buffer import TokenAwareBuffer


class LRUEviction:
	"""
	Drop the oldest messages until tokens_to_free is satisfied.
	Skips position 0 if it is a system message.
	Skips the last message (the current user turn) - never evict what we just added.
	"""

	def select_for_eviction(
		self,
		buffer: TokenAwareBuffer,
		tokens_to_free: int,
	) -> list[int]:
		freed = 0
		to_drop: list[int] = []
		buffered = buffer.buffered

		for position, buffered_message in enumerate(buffered):
			if freed >= tokens_to_free:
				break
			if position == 0 and buffered_message.message.get("role") == "system":
				continue
			if position == len(buffered) - 1:
				continue
			to_drop.append(position)
			freed += buffered_message.tokens

		return to_drop