"""Recency-weighted eviction: balances age and message importance."""

from __future__ import annotations

from typing import Any

from agentcore.context.buffer import BufferedMessage, TokenAwareBuffer


class RecencyWeightedEviction:
	"""
	Scores messages by: score = age_weight * (1 - importance).
	Higher score = more likely to be evicted.
	"""

	def _importance(self, message: dict[str, Any]) -> float:
		role = message.get("role", "")
		if role == "assistant" and message.get("tool_calls"):
			return 0.9
		if role == "tool":
			return 0.7
		if role == "user":
			return 0.5
		return 0.3

	def _score(self, buffer_position: int, total: int, buffered_message: BufferedMessage) -> float:
		age_weight = 1.0 - (buffer_position / max(total - 1, 1))
		return age_weight * (1.0 - self._importance(buffered_message.message))

	def select_for_eviction(
		self,
		buffer: TokenAwareBuffer,
		tokens_to_free: int,
	) -> list[int]:
		buffered = buffer.buffered
		scored: list[tuple[float, int]] = []

		for position, buffered_message in enumerate(buffered):
			if position == 0 and buffered_message.message.get("role") == "system":
				continue
			if position == len(buffered) - 1:
				continue
			score = self._score(position, len(buffered), buffered_message)
			scored.append((score, position))

		scored.sort(key=lambda item: item[0], reverse=True)

		freed = 0
		to_drop: list[int] = []
		for _, position in scored:
			if freed >= tokens_to_free:
				break
			to_drop.append(position)
			freed += buffer.token_count(position)

		return to_drop