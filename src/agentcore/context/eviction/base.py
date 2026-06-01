"""Base protocol for eviction strategies. Import this to write custom strategies."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from agentcore.context.buffer import TokenAwareBuffer


@runtime_checkable
class EvictionPolicy(Protocol):
	"""
	Protocol for context eviction strategies.

	Implement this to write a custom strategy.
	"""

	def select_for_eviction(
		self,
		buffer: TokenAwareBuffer,
		tokens_to_free: int,
	) -> list[int]:
		"""
		Return buffer positions to evict to free at least tokens_to_free tokens.
		Called by ContextKernel when buffer.token_total > budget.
		"""
		...