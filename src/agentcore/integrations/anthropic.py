"""
Anthropic integration helpers.
Parser.py already handles Anthropic Message objects. These are convenience only.
"""

from __future__ import annotations

from typing import Any


def extract_content(response: Any) -> str:
	"""Extract text content from an Anthropic Message response."""
	for block in response.content:
		if block.type == "text":
			return str(block.text)
	return ""


def has_tool_calls(response: Any) -> bool:
	"""Return True if the Anthropic response contains tool_use blocks."""
	return any(block.type == "tool_use" for block in response.content)


def to_assistant_message(response: Any) -> dict[str, Any]:
	"""Convert an Anthropic response to an assistant message dict for the buffer."""
	content: list[dict[str, Any]] = []
	for block in response.content:
		if block.type == "text":
			content.append({"type": "text", "text": block.text})
		elif block.type == "tool_use":
			content.append(
				{
					"type": "tool_use",
					"id": block.id,
					"name": block.name,
					"input": block.input,
				}
			)
	return {"role": "assistant", "content": content}