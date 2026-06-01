"""Data types for tool calls and results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
	"""A single tool invocation parsed from an LLM response."""

	id: str
	name: str
	args: dict[str, Any]
	raw: dict[str, Any] = field(repr=False)


@dataclass
class ToolResult:
	"""The result of executing a single tool call."""

	call_id: str
	name: str
	output: Any
	error: str | None = None
	duration_ms: float = 0.0

	@property
	def success(self) -> bool:
		return self.error is None

	def to_message(self) -> dict[str, str]:
		"""Convert to an OpenAI-compatible tool result message."""
		content = str(self.output) if self.success else f"Error: {self.error}"
		return {
			"role": "tool",
			"tool_call_id": self.call_id,
			"content": content,
		}