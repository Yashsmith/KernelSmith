"""
Tool registry. Maps tool names to async callables and their dependency metadata.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Awaitable, Callable


AsyncToolFn = Callable[..., Awaitable[Any]]
ToolFn = Callable[..., Any]


class ToolEntry:
	def __init__(
		self,
		name: str,
		fn: AsyncToolFn,
		depends_on: list[str],
	) -> None:
		self.name = name
		self.fn = fn
		self.depends_on = depends_on


class ToolRegistry:
	"""Registry of tool functions for ToolScheduler."""

	def __init__(self) -> None:
		self._tools: dict[str, ToolEntry] = {}

	def register(
		self,
		fn: ToolFn,
		name: str | None = None,
		depends_on: list[str] | None = None,
	) -> ToolFn:
		tool_name = name or fn.__name__
		if not inspect.iscoroutinefunction(fn):
			@functools.wraps(fn)
			async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
				return fn(*args, **kwargs)

			actual_fn: AsyncToolFn = async_wrapper
		else:
			actual_fn = fn

		self._tools[tool_name] = ToolEntry(
			name=tool_name,
			fn=actual_fn,
			depends_on=depends_on or [],
		)
		return fn

	def get(self, name: str) -> ToolEntry | None:
		return self._tools.get(name)

	def explicit_deps(self) -> dict[str, list[str]]:
		"""Return name -> depends_on map for DAG construction."""
		return {name: entry.depends_on for name, entry in self._tools.items()}

	def __contains__(self, name: str) -> bool:
		return name in self._tools