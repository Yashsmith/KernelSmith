"""Tests for DAGExecutor parallel execution and timing."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from agentcore.scheduler.executor import DAGExecutor
from agentcore.scheduler.registry import ToolRegistry
from agentcore.scheduler.result import ToolCall


@pytest.fixture
def registry() -> ToolRegistry:
	registry = ToolRegistry()

	async def slow_tool(ms: int = 100) -> str:
		await asyncio.sleep(ms / 1000)
		return f"done in {ms}ms"

	async def failing_tool() -> str:
		raise ValueError("tool intentionally failed")

	async def build_payload(value: str) -> dict[str, str]:
		return {"value": value}

	async def collect_payload(payload: dict[str, Any]) -> str:
		return str(payload["items"][0]["value"])

	registry.register(slow_tool, name="slow_tool")
	registry.register(failing_tool, name="failing_tool")
	registry.register(build_payload, name="build_payload")
	registry.register(collect_payload, name="collect_payload")
	return registry


@pytest.mark.asyncio
async def test_parallel_wave_is_faster(registry: ToolRegistry) -> None:
	executor = DAGExecutor(registry)

	calls = [
		ToolCall(id="t1", name="slow_tool", args={"ms": 200}, raw={}),
		ToolCall(id="t2", name="slow_tool", args={"ms": 200}, raw={}),
	]
	waves = [calls]

	start = time.monotonic()
	results = await executor.execute(waves)
	elapsed = time.monotonic() - start

	assert len(results) == 2
	assert all(result.success for result in results)
	assert elapsed < 0.35, f"Expected parallel execution, took {elapsed:.2f}s"


@pytest.mark.asyncio
async def test_error_captured_not_raised(registry: ToolRegistry) -> None:
	executor = DAGExecutor(registry)
	calls = [ToolCall(id="t1", name="failing_tool", args={}, raw={})]
	results = await executor.execute([calls])
	assert len(results) == 1
	assert not results[0].success
	assert results[0].error is not None
	assert "intentionally failed" in results[0].error


@pytest.mark.asyncio
async def test_unknown_tool_returns_error_result(registry: ToolRegistry) -> None:
	executor = DAGExecutor(registry)
	calls = [ToolCall(id="t1", name="nonexistent", args={}, raw={})]
	results = await executor.execute([calls])
	assert not results[0].success
	assert results[0].error is not None
	assert "not registered" in results[0].error


@pytest.mark.asyncio
async def test_execute_resolves_nested_dependency_arguments(registry: ToolRegistry) -> None:
	executor = DAGExecutor(registry)
	calls = [
		ToolCall(id="t1", name="build_payload", args={"value": "hello"}, raw={}),
		ToolCall(
			id="t2",
			name="collect_payload",
			args={"payload": {"items": ["$t1"]}},
			raw={},
		),
	]

	results = await executor.execute([[calls[0]], [calls[1]]])

	assert [result.success for result in results] == [True, True]
	assert results[1].output == "hello"