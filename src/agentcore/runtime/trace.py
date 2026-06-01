"""
Lightweight tracer. Records tool results and eviction events to an in-memory list.
Does not send data anywhere - users read it via Tracer.spans.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass
class Span:
	kind: str
	name: str
	timestamp: float
	duration_ms: float
	metadata: dict[str, Any]


class Tracer:
	"""Records execution events for post-run inspection."""

	def __init__(self) -> None:
		self._spans: list[Span] = []

	@property
	def spans(self) -> list[Span]:
		return list(self._spans)

	def record_tool(self, result: Any) -> None:
		"""Called by DAGExecutor after each tool call."""
		self._spans.append(
			Span(
				kind="tool",
				name=result.name,
				timestamp=time.time(),
				duration_ms=result.duration_ms,
				metadata={
					"call_id": result.call_id,
					"success": result.success,
					"error": result.error,
				},
			)
		)

	def record_eviction(self, message: dict[str, Any]) -> None:
		"""Called by ContextKernel when a message is evicted."""
		self._spans.append(
			Span(
				kind="eviction",
				name=str(message.get("role", "unknown")),
				timestamp=time.time(),
				duration_ms=0.0,
				metadata={"role": message.get("role")},
			)
		)

	def summary(self) -> str:
		"""Human-readable execution summary."""
		tool_spans = [span for span in self._spans if span.kind == "tool"]
		eviction_spans = [span for span in self._spans if span.kind == "eviction"]
		lines = [
			f"agentcore trace: {len(tool_spans)} tool calls, {len(eviction_spans)} evictions",
		]
		for span in tool_spans:
			status = "OK" if span.metadata["success"] else "ERR"
			lines.append(f"  {status} {span.name} ({span.duration_ms:.1f}ms)")
		return "\n".join(lines)