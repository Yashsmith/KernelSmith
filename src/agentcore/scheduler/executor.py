"""
Async parallel executor for tool call DAGs.
Runs calls wave-by-wave. Within each wave, all calls run concurrently.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from agentcore.runtime.trace import Tracer
from agentcore.scheduler.registry import ToolRegistry
from agentcore.scheduler.result import ToolCall, ToolResult


class DAGExecutor:
	"""Executes a list of execution waves from ToolCallDAG."""

	def __init__(self, registry: ToolRegistry, tracer: Tracer | None = None) -> None:
		self._registry = registry
		self._tracer = tracer

	async def execute(
		self,
		waves: list[list[ToolCall]],
	) -> list[ToolResult]:
		"""
		Execute all waves and return a flat list of ToolResult objects.
		Order in the returned list matches the original call order, not execution order.
		"""
		all_results: list[ToolResult] = []
		results_by_call_id: dict[str, ToolResult] = {}

		for wave in waves:
			wave_results = await asyncio.gather(
				*[self._execute_one(_resolve_call(call, results_by_call_id)) for call in wave],
				return_exceptions=False,
			)
			all_results.extend(wave_results)
			for result in wave_results:
				results_by_call_id[result.call_id] = result

		return all_results

	async def _execute_one(self, call: ToolCall) -> ToolResult:
		entry = self._registry.get(call.name)
		start = time.monotonic()

		if entry is None:
			return ToolResult(
				call_id=call.id,
				name=call.name,
				output=None,
				error=f"Tool '{call.name}' is not registered in this scheduler.",
				duration_ms=0.0,
			)

		try:
			output = await entry.fn(**call.args)
			duration_ms = (time.monotonic() - start) * 1000
			result = ToolResult(
				call_id=call.id,
				name=call.name,
				output=output,
				duration_ms=duration_ms,
			)
		except Exception as exc:  # noqa: BLE001
			duration_ms = (time.monotonic() - start) * 1000
			result = ToolResult(
				call_id=call.id,
				name=call.name,
				output=None,
				error=f"{type(exc).__name__}: {exc}",
				duration_ms=duration_ms,
			)

		if self._tracer:
			self._tracer.record_tool(result)

		return result


def _resolve_call(call: ToolCall, results_by_call_id: dict[str, ToolResult]) -> ToolCall:
	"""Resolve `$call_id` references in args from previously completed tool outputs."""
	return ToolCall(
		id=call.id,
		name=call.name,
		args=_resolve_value(call.args, results_by_call_id),
		raw=call.raw,
	)


def _resolve_value(value: Any, results_by_call_id: dict[str, ToolResult]) -> Any:
	if isinstance(value, dict):
		return {
			key: _resolve_value(nested_value, results_by_call_id)
			for key, nested_value in value.items()
		}
	if isinstance(value, list):
		return [_resolve_value(item, results_by_call_id) for item in value]
	if isinstance(value, str):
		reference = value.lstrip("$").strip("{} ")
		if reference in results_by_call_id:
			return results_by_call_id[reference].output
	return value