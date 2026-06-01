"""
OpenAI integration helpers.

These are convenience functions - agentcore works with OpenAI without them.
The parser in scheduler already handles OpenAI response objects natively.
"""

from __future__ import annotations

from typing import Any


def extract_content(response: Any) -> str:
	"""Extract text content from an OpenAI ChatCompletion response."""
	return response.choices[0].message.content or ""


def has_tool_calls(response: Any) -> bool:
	"""Return True if the OpenAI response contains tool calls."""
	message = response.choices[0].message
	return bool(message.tool_calls)


def to_assistant_message(response: Any) -> dict[str, Any]:
	"""Convert an OpenAI response to an assistant message dict for the buffer."""
	message = response.choices[0].message
	result: dict[str, Any] = {"role": "assistant"}
	if message.content:
		result["content"] = message.content
	if message.tool_calls:
		result["tool_calls"] = [
			{
				"id": tool_call.id,
				"type": "function",
				"function": {
					"name": tool_call.function.name,
					"arguments": tool_call.function.arguments,
				},
			}
			for tool_call in message.tool_calls
		]
	return result