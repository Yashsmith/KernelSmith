"""
ToolScheduler - parse -> DAG -> parallel execute.
"""

from __future__ import annotations

from typing import Any, Callable

from agentcore.runtime.trace import Tracer
from agentcore.scheduler.dag import ToolCallDAG
from agentcore.scheduler.executor import DAGExecutor
from agentcore.scheduler.parser import parse_tool_calls
from agentcore.scheduler.registry import ToolRegistry
from agentcore.scheduler.result import ToolResult


class ToolScheduler:
	"""Parallel tool call executor with automatic dependency resolution."""

	def __init__(self, tracer: Tracer | None = None) -> None:
		self._registry = ToolRegistry()
		self._executor = DAGExecutor(registry=self._registry, tracer=tracer)

	def tool(
		self,
		fn: Callable[..., Any] | None = None,
		*,
		name: str | None = None,
		depends_on: list[str] | None = None,
	) -> Callable[..., Any]:
		"""
		Decorator to register a tool.

		Usage (no args):
			@scheduler.tool
			async def my_fn(...): ...

		Usage (with args):
			@scheduler.tool(depends_on=["other_tool"])
			async def my_fn(...): ...
		"""
		if fn is not None:
			return self._registry.register(fn, name=name, depends_on=depends_on)

		def decorator(function: Callable[..., Any]) -> Callable[..., Any]:
			return self._registry.register(function, name=name, depends_on=depends_on)

		return decorator

	async def run(self, llm_response: Any) -> list[ToolResult]:
		"""
		Parse tool calls from an LLM response, build a dependency DAG,
		execute in parallel waves, and return results.
		"""
		calls = parse_tool_calls(llm_response)
		if not calls:
			return []

		dag = ToolCallDAG(
			calls=calls,
			explicit_deps=self._registry.explicit_deps(),
		)
		waves = dag.execution_waves()
		return await self._executor.execute(waves)

	def to_messages(self, results: list[ToolResult]) -> list[dict[str, str]]:
		"""
		Convert a list of ToolResult objects to tool result message dicts
		suitable for appending to the message list before the next LLM call.
		"""
		return [result.to_message() for result in results]