"""
Dependency DAG for tool calls.

Two ways dependencies are detected:
1. Explicit: tool is registered with depends_on=["other_tool"]
2. Implicit: a tool's arg value matches another tool call's id in this batch
			 (e.g. args={"text": "$tc_abc123"} -> depends on call id tc_abc123)
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from agentcore.scheduler.result import ToolCall


class ToolCallDAG:
	"""Directed acyclic graph of tool calls."""

	def __init__(
		self,
		calls: list[ToolCall],
		explicit_deps: dict[str, list[str]] | None = None,
	) -> None:
		self._calls: dict[str, ToolCall] = {call.id: call for call in calls}
		self._deps: defaultdict[str, set[str]] = defaultdict(set)
		explicit_deps = explicit_deps or {}

		call_ids = set(self._calls.keys())
		for call in calls:
			for value in _flatten_values(call.args):
				if isinstance(value, str):
					reference = value.lstrip("$").strip("{} ")
					if reference in call_ids and reference != call.id:
						self._deps[call.id].add(reference)

		name_to_ids: defaultdict[str, list[str]] = defaultdict(list)
		for call in calls:
			name_to_ids[call.name].append(call.id)

		for call in calls:
			for dependency_name in explicit_deps.get(call.name, []):
				for dependency_id in name_to_ids.get(dependency_name, []):
					self._deps[call.id].add(dependency_id)

	def execution_waves(self) -> list[list[ToolCall]]:
		"""
		Return calls grouped into waves using Kahn's algorithm.

		Raises:
			ValueError: if the dependency graph contains a cycle.
		"""
		in_degree: dict[str, int] = {call_id: 0 for call_id in self._calls}
		dependents: defaultdict[str, list[str]] = defaultdict(list)

		for call_id, dependencies in self._deps.items():
			in_degree[call_id] += len(dependencies)
			for dependency in dependencies:
				dependents[dependency].append(call_id)

		queue: deque[str] = deque(call_id for call_id, degree in in_degree.items() if degree == 0)

		waves: list[list[ToolCall]] = []
		visited = 0

		while queue:
			wave_ids = list(queue)
			queue.clear()
			waves.append([self._calls[call_id] for call_id in wave_ids])
			visited += len(wave_ids)

			for call_id in wave_ids:
				for dependent_call_id in dependents[call_id]:
					in_degree[dependent_call_id] -= 1
					if in_degree[dependent_call_id] == 0:
						queue.append(dependent_call_id)

		if visited != len(self._calls):
			raise ValueError(
				"Cycle detected in tool call dependencies. "
				"Check your depends_on declarations."
			)

		return waves


def _flatten_values(obj: Any, depth: int = 0) -> list[Any]:
	"""Recursively extract all leaf values from a nested dict/list."""
	if depth > 5:
		return []
	if isinstance(obj, dict):
		result: list[Any] = []
		for value in obj.values():
			result.extend(_flatten_values(value, depth + 1))
		return result
	if isinstance(obj, list):
		result = []
		for item in obj:
			result.extend(_flatten_values(item, depth + 1))
		return result
	return [obj]