"""
LiteLLM integration helpers.

LiteLLM chat completions are OpenAI-compatible, so these helpers reuse the
same extraction and message-conversion behavior as the OpenAI helper module.
"""

from __future__ import annotations

from typing import Any

from agentcore.integrations import openai as openai_helpers


def extract_content(response: Any) -> str:
	"""Extract text content from a LiteLLM response."""
	return openai_helpers.extract_content(response)


def has_tool_calls(response: Any) -> bool:
	"""Return True if the LiteLLM response contains tool calls."""
	return openai_helpers.has_tool_calls(response)


def to_assistant_message(response: Any) -> dict[str, Any]:
	"""Convert a LiteLLM response to an assistant message dict for the buffer."""
	return openai_helpers.to_assistant_message(response)