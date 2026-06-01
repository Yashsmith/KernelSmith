"""
Shared event bus. Connects ToolScheduler and ContextKernel without coupling them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable


@dataclass
class Event:
	kind: str
	payload: Any


class EventBus:
	"""
	Simple async pub/sub bus. All handlers are awaited in registration order.
	Not thread-safe - designed for use within a single asyncio event loop.
	"""

	def __init__(self) -> None:
		self._handlers: dict[str, list[Callable[[Any], Awaitable[None]]]] = {}

	def on(self, kind: str, handler: Callable[[Any], Awaitable[None]]) -> None:
		"""Register an async handler for an event kind."""
		self._handlers.setdefault(kind, []).append(handler)

	async def emit(self, event: Event) -> None:
		"""Emit an event. All handlers are called in sequence."""
		for handler in self._handlers.get(event.kind, []):
			await handler(event.payload)