"""
ContextKernel - the main context window manager.

Usage:
	kernel = ContextKernel(token_budget=8000)
	trimmed = await kernel.trim(messages)
	response = await llm(trimmed)
	await kernel.ingest(response)
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Literal, cast

from agentcore.context.buffer import TokenAwareBuffer
from agentcore.context.compressor import Compressor
from agentcore.context.eviction.base import EvictionPolicy
from agentcore.context.eviction.lru import LRUEviction
from agentcore.context.eviction.recency import RecencyWeightedEviction


Message = dict[str, Any]

_EVICTION_MAP = {
	"lru": LRUEviction,
	"recency": RecencyWeightedEviction,
}


class ContextKernel:
	"""Manages context window pressure for any LLM agent."""

	def __init__(
		self,
		token_budget: int = 8000,
		eviction: EvictionPolicy | Literal["lru", "recency"] = "lru",
		model: str = "gpt-4o",
		compress: bool = False,
		compressor_fn: Callable[[list[Message]], Awaitable[str]] | None = None,
		on_evict: Callable[[Message], None] | None = None,
	) -> None:
		self._budget = token_budget
		self._model = model
		self._buffer = TokenAwareBuffer(model=model)
		self._synced_message_count = 0
		self._on_evict = on_evict

		if isinstance(eviction, str):
			if eviction not in _EVICTION_MAP:
				raise ValueError(
					f"Unknown eviction strategy: {eviction!r}. "
					f"Valid shortcuts: {list(_EVICTION_MAP.keys())}. "
					"For semantic eviction, pass SemanticEviction() directly."
				)
			self._eviction = cast(EvictionPolicy, _EVICTION_MAP[eviction]())
		else:
			self._eviction = eviction

		self._compressor = Compressor(compressor_fn) if compress and compressor_fn else None

	async def trim(self, messages: list[Message]) -> list[Message]:
		"""
		Add new messages to the buffer and return the trimmed list.

		Call this BEFORE every LLM API call.
		Pass the full messages list - agentcore tracks which are new.

		Returns the message list with enough old messages evicted to fit
		within token_budget.
		"""
		if len(messages) < self._synced_message_count:
			self._buffer = TokenAwareBuffer(model=self._model)
			self._synced_message_count = 0

		for message in messages[self._synced_message_count:]:
			self._buffer.append(message)
		self._synced_message_count = len(messages)

		await self._maybe_evict()

		return self._buffer.messages

	async def ingest(self, message: Message) -> None:
		"""
		Add a single message to the buffer (e.g. an assistant response).
		Call this AFTER receiving an LLM response to keep the buffer in sync.
		"""
		self._buffer.append(message)
		await self._maybe_evict()

	async def ingest_tool_result(self, tool_result: Message) -> None:
		"""
		Add a tool result message to the buffer.
		Called automatically by the event bus when ToolScheduler finishes.
		"""
		await self.ingest(tool_result)

	async def _maybe_evict(self) -> None:
		if self._buffer.token_total <= self._budget:
			return

		tokens_to_free = self._buffer.token_total - self._budget
		positions = self._eviction.select_for_eviction(self._buffer, tokens_to_free)

		if not positions:
			return

		if self._compressor:
			messages_to_compress = [self._buffer.buffered[position].message for position in positions]
			summary_message = await self._compressor.summarize(messages_to_compress)
			self._buffer.drop(positions)
			self._buffer.append(summary_message)
		else:
			evicted_messages = [self._buffer.buffered[position].message for position in positions]
			self._buffer.drop(positions)
			if self._on_evict:
				for message in evicted_messages:
					self._on_evict(message)

	@property
	def token_total(self) -> int:
		"""Current token count in the buffer."""
		return self._buffer.token_total

	@property
	def budget(self) -> int:
		"""Configured token budget."""
		return self._budget

	def stats(self) -> dict[str, int | float]:
		"""Return current buffer stats for debugging."""
		return {
			"token_total": self._buffer.token_total,
			"token_budget": self._budget,
			"message_count": len(self._buffer),
			"utilization": round(self._buffer.token_total / self._budget, 3),
		}