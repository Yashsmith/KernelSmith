"""Runtime integration tests for the public agentcore surface."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import agentcore
from agentcore.integrations import anthropic as anthropic_helpers
from agentcore.integrations import litellm as litellm_helpers
from agentcore.integrations import openai as openai_helpers


@pytest.mark.asyncio
async def test_wrap_trims_messages_before_agent_call() -> None:
	captured_messages: list[list[dict[str, Any]]] = []

	@agentcore.wrap(token_budget=40, eviction="lru")
	async def fake_agent(messages: list[dict[str, Any]]) -> dict[str, Any]:
		captured_messages.append(messages)
		return {"choices": [{"message": {}}]}

	messages = [
		{"role": "system", "content": "You are helpful."},
		{"role": "user", "content": "Old turn " + ("x " * 200)},
		{"role": "user", "content": "Latest turn."},
	]

	await fake_agent(messages)

	assert len(captured_messages) == 1
	trimmed = captured_messages[0]
	assert len(trimmed) < len(messages)
	assert trimmed[0]["role"] == "system"
	assert trimmed[-1]["content"] == "Latest turn."


@pytest.mark.asyncio
async def test_wrap_executes_tool_calls_and_ingests_tool_result() -> None:
	@agentcore.wrap(token_budget=8000, eviction="lru")
	async def fake_agent(messages: list[dict[str, Any]]) -> dict[str, Any]:
		del messages
		return {
			"choices": [
				{
					"message": {
						"tool_calls": [
							{
								"id": "call_1",
								"function": {
									"name": "echo",
									"arguments": '{"text": "hello"}',
								},
							}
						]
					}
				}
			]
		}

	@fake_agent.scheduler.tool
	async def echo(text: str) -> str:
		return f"echo:{text}"

	await fake_agent(
		[
			{"role": "system", "content": "You are helpful."},
			{"role": "user", "content": "Run the echo tool."},
		]
	)

	assert fake_agent.kernel.stats()["message_count"] == 3
	tool_message = fake_agent.kernel._buffer.messages[-1]
	assert tool_message["role"] == "tool"
	assert tool_message["tool_call_id"] == "call_1"
	assert tool_message["content"] == "echo:hello"
	assert len(fake_agent.tracer.spans) == 1
	assert fake_agent.tracer.spans[0].metadata["success"] is True


def test_public_api_exports_expected_symbols() -> None:
	assert agentcore.__all__ == ["ContextKernel", "EvictionPolicy", "ToolScheduler", "wrap"]
	for name in agentcore.__all__:
		assert hasattr(agentcore, name)


def test_openai_helper_converts_response_shape() -> None:
	response = SimpleNamespace(
		choices=[
			SimpleNamespace(
				message=SimpleNamespace(
					content="hello",
					tool_calls=[
						SimpleNamespace(
							id="call_1",
							function=SimpleNamespace(name="echo", arguments='{"text": "hello"}'),
						)
					],
				)
			)
		]
	)

	assert openai_helpers.extract_content(response) == "hello"
	assert openai_helpers.has_tool_calls(response) is True
	assert openai_helpers.to_assistant_message(response) == {
		"role": "assistant",
		"content": "hello",
		"tool_calls": [
			{
				"id": "call_1",
				"type": "function",
				"function": {
					"name": "echo",
					"arguments": '{"text": "hello"}',
				},
			}
		],
	}


def test_anthropic_helper_converts_response_shape() -> None:
	response = SimpleNamespace(
		content=[
			SimpleNamespace(type="text", text="hello"),
			SimpleNamespace(type="tool_use", id="call_1", name="echo", input={"text": "hello"}),
		]
	)

	assert anthropic_helpers.extract_content(response) == "hello"
	assert anthropic_helpers.has_tool_calls(response) is True
	assert anthropic_helpers.to_assistant_message(response) == {
		"role": "assistant",
		"content": [
			{"type": "text", "text": "hello"},
			{
				"type": "tool_use",
				"id": "call_1",
				"name": "echo",
				"input": {"text": "hello"},
			},
		],
	}


def test_litellm_helper_converts_response_shape() -> None:
	response = SimpleNamespace(
		choices=[
			SimpleNamespace(
				message=SimpleNamespace(
					content="hello from litellm",
					tool_calls=[
						SimpleNamespace(
							id="call_1",
							function=SimpleNamespace(
								name="echo",
								arguments='{"text": "hello from litellm"}',
							),
						)
					],
				)
			)
		]
	)

	assert litellm_helpers.extract_content(response) == "hello from litellm"
	assert litellm_helpers.has_tool_calls(response) is True
	assert litellm_helpers.to_assistant_message(response) == {
		"role": "assistant",
		"content": "hello from litellm",
		"tool_calls": [
			{
				"id": "call_1",
				"type": "function",
				"function": {
					"name": "echo",
					"arguments": '{"text": "hello from litellm"}',
				},
			}
		],
	}


@pytest.mark.asyncio
async def test_context_kernel_does_not_reingest_evicted_messages() -> None:
	kernel = agentcore.ContextKernel(token_budget=250, eviction="lru")
	messages: list[dict[str, Any]] = [{"role": "system", "content": "You are helpful."}]

	for index in range(12):
		messages.append({"role": "user", "content": f"Turn {index}: " + ("x" * 80)})
		messages.append({"role": "assistant", "content": f"Response {index}: " + ("y" * 80)})
		trimmed = await kernel.trim(messages)
		assert len({id(message) for message in trimmed}) == len(trimmed)

	assert len(trimmed) < len(messages)