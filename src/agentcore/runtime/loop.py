"""
AgentLoop and the wrap() decorator.

This is the highest-level API - it wires ContextKernel, ToolScheduler,
and EventBus together so users can add both in one decorator.
"""

from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Literal

from agentcore.context.eviction.base import EvictionPolicy
from agentcore.context.kernel import ContextKernel
from agentcore.runtime.bus import Event, EventBus
from agentcore.runtime.trace import Tracer
from agentcore.scheduler.parser import parse_tool_calls
from agentcore.scheduler.scheduler import ToolScheduler


Message = dict[str, Any]


class AgentLoop:
	"""Wires ContextKernel and ToolScheduler around an agent function."""

	def __init__(
		self,
		fn: Callable[..., Awaitable[Any]],
		kernel: ContextKernel,
		scheduler: ToolScheduler,
		bus: EventBus,
	) -> None:
		self._fn = fn
		self._kernel = kernel
		self._scheduler = scheduler
		self._bus = bus

		bus.on("tool_result", self._kernel.ingest_tool_result)

		functools.update_wrapper(self, fn)

	async def __call__(self, messages: list[Message], **kwargs: Any) -> Any:
		trimmed = await self._kernel.trim(messages)

		response = await self._fn(trimmed, **kwargs)

		calls = parse_tool_calls(response)
		if calls:
			results = await self._scheduler.run(response)
			for result in results:
				await self._bus.emit(
					Event(
						kind="tool_result",
						payload=result.to_message(),
					)
				)

		return response


def wrap(
	fn: Callable[..., Awaitable[Any]] | None = None,
	*,
	token_budget: int = 8000,
	eviction: EvictionPolicy | Literal["lru", "recency"] = "lru",
	model: str = "gpt-4o",
	parallel_tools: bool = True,
	compress: bool = False,
	compressor_fn: Callable[[list[Message]], Awaitable[str]] | None = None,
	on_evict: Callable[[Message], None] | None = None,
) -> AgentLoop | Callable[[Callable[..., Awaitable[Any]]], AgentLoop]:
	"""Decorator that adds ContextKernel and ToolScheduler to any agent function."""

	def make_loop(function: Callable[..., Awaitable[Any]]) -> AgentLoop:
		kernel = ContextKernel(
			token_budget=token_budget,
			eviction=eviction,
			model=model,
			compress=compress,
			compressor_fn=compressor_fn,
			on_evict=on_evict,
		)
		tracer = Tracer()
		scheduler = ToolScheduler(tracer=tracer)
		bus = EventBus()
		loop = AgentLoop(fn=function, kernel=kernel, scheduler=scheduler, bus=bus)

		loop.kernel = kernel  # type: ignore[attr-defined]
		loop.scheduler = scheduler  # type: ignore[attr-defined]
		loop.tracer = tracer  # type: ignore[attr-defined]
		loop.bus = bus  # type: ignore[attr-defined]

		return loop

	if fn is not None:
		return make_loop(fn)

	def decorator(function: Callable[..., Awaitable[Any]]) -> AgentLoop:
		return make_loop(function)

	return decorator