"""
Parse LLM responses into ToolCall lists.
Supports OpenAI chat completion response dicts and Anthropic message dicts.
"""

from __future__ import annotations

import json
from typing import Any

from agentcore.scheduler.result import ToolCall


def parse_tool_calls(response: Any) -> list[ToolCall]:
	"""
	Parse tool calls from an LLM response.

	Returns:
		List of ToolCall objects. Empty list if no tool calls found.
	"""
	if hasattr(response, "choices"):
		return _parse_openai_object(response)

	if hasattr(response, "content") and hasattr(response, "stop_reason"):
		return _parse_anthropic_object(response)

	if isinstance(response, dict):
		if "choices" in response:
			return _parse_openai_dict(response)
		if "content" in response and isinstance(response["content"], list):
			return _parse_anthropic_dict(response)

	if isinstance(response, list):
		tool_calls: list[ToolCall] = []
		for item in response:
			if isinstance(item, ToolCall):
				tool_calls.append(item)
			elif isinstance(item, dict):
				tool_calls.append(
					ToolCall(
						id=str(item["id"]),
						name=str(item["name"]),
						args=dict(item.get("args", {})),
						raw=dict(item.get("raw", item)),
					)
				)
		return tool_calls

	return []


def _parse_openai_object(response: Any) -> list[ToolCall]:
	tool_calls: list[ToolCall] = []
	for choice in response.choices:
		message = choice.message
		if not message.tool_calls:
			continue
		for tool_call in message.tool_calls:
			args = json.loads(tool_call.function.arguments) if tool_call.function.arguments else {}
			tool_calls.append(
				ToolCall(
					id=tool_call.id,
					name=tool_call.function.name,
					args=args,
					raw={
						"id": tool_call.id,
						"function": {
							"name": tool_call.function.name,
							"arguments": tool_call.function.arguments,
						},
					},
				)
			)
	return tool_calls


def _parse_openai_dict(response: dict[str, Any]) -> list[ToolCall]:
	tool_calls: list[ToolCall] = []
	for choice in response.get("choices", []):
		message = choice.get("message", {})
		for tool_call in message.get("tool_calls", []):
			function = tool_call.get("function", {})
			arguments = function.get("arguments", "{}")
			args = json.loads(arguments) if arguments else {}
			tool_calls.append(
				ToolCall(
					id=str(tool_call["id"]),
					name=str(function["name"]),
					args=args,
					raw=tool_call,
				)
			)
	return tool_calls


def _parse_anthropic_object(response: Any) -> list[ToolCall]:
	tool_calls: list[ToolCall] = []
	for block in response.content:
		if block.type != "tool_use":
			continue
		tool_calls.append(
			ToolCall(
				id=block.id,
				name=block.name,
				args=block.input,
				raw={"id": block.id, "name": block.name, "input": block.input},
			)
		)
	return tool_calls


def _parse_anthropic_dict(response: dict[str, Any]) -> list[ToolCall]:
	tool_calls: list[ToolCall] = []
	for block in response.get("content", []):
		if block.get("type") != "tool_use":
			continue
		tool_calls.append(
			ToolCall(
				id=str(block["id"]),
				name=str(block["name"]),
				args=dict(block.get("input", {})),
				raw=block,
			)
		)
	return tool_calls