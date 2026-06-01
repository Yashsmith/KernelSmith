"""Tests for DAG construction and topological sort."""

from __future__ import annotations

from typing import Any

import pytest

from agentcore.scheduler.dag import ToolCallDAG
from agentcore.scheduler.result import ToolCall


def make_call(id: str, name: str, args: dict[str, Any] | None = None) -> ToolCall:
	return ToolCall(id=id, name=name, args=args or {}, raw={})


def test_no_deps_single_wave() -> None:
	calls = [make_call("t1", "search"), make_call("t2", "read")]
	dag = ToolCallDAG(calls)
	waves = dag.execution_waves()
	assert len(waves) == 1
	assert len(waves[0]) == 2


def test_linear_chain_three_waves() -> None:
	calls = [
		make_call("t1", "search"),
		make_call("t2", "parse", {"source": "$t1"}),
		make_call("t3", "summarize", {"text": "$t2"}),
	]
	dag = ToolCallDAG(calls)
	waves = dag.execution_waves()
	assert len(waves) == 3
	assert waves[0][0].id == "t1"
	assert waves[1][0].id == "t2"
	assert waves[2][0].id == "t3"


def test_diamond_dep_two_waves() -> None:
	calls = [
		make_call("t1", "search_a"),
		make_call("t2", "search_b"),
		make_call("t3", "merge", {"a": "$t1", "b": "$t2"}),
	]
	dag = ToolCallDAG(calls)
	waves = dag.execution_waves()
	assert len(waves) == 2
	assert len(waves[0]) == 2
	assert waves[1][0].id == "t3"


def test_explicit_deps() -> None:
	calls = [make_call("t1", "fetch"), make_call("t2", "parse")]
	dag = ToolCallDAG(calls, explicit_deps={"parse": ["fetch"]})
	waves = dag.execution_waves()
	assert len(waves) == 2
	assert waves[0][0].id == "t1"
	assert waves[1][0].id == "t2"


def test_cycle_raises() -> None:
	calls = [
		make_call("t1", "a", {"x": "$t2"}),
		make_call("t2", "b", {"x": "$t1"}),
	]
	dag = ToolCallDAG(calls)
	with pytest.raises(ValueError, match="Cycle detected"):
		dag.execution_waves()