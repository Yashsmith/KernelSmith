"""Tests for all eviction strategies."""

from __future__ import annotations

import builtins
from typing import Any

import pytest

from agentcore.context.buffer import TokenAwareBuffer
from agentcore.context.eviction.lru import LRUEviction
from agentcore.context.eviction.recency import RecencyWeightedEviction
from agentcore.context.eviction.semantic import SemanticEviction


def make_buffer(messages: list[dict[str, Any]]) -> TokenAwareBuffer:
	buffer = TokenAwareBuffer()
	for message in messages:
		buffer.append(message)
	return buffer


def test_lru_skips_system() -> None:
	messages = [
		{"role": "system", "content": "System prompt."},
		{"role": "user", "content": "Hello."},
		{"role": "assistant", "content": "Hi there."},
		{"role": "user", "content": "Latest message."},
	]
	buffer = make_buffer(messages)
	policy = LRUEviction()
	to_drop = policy.select_for_eviction(buffer, tokens_to_free=10)
	assert 0 not in to_drop
	assert len(buffer) - 1 not in to_drop


def test_lru_drops_oldest_first() -> None:
	messages = [
		{"role": "user", "content": "First."},
		{"role": "assistant", "content": "Second."},
		{"role": "user", "content": "Third."},
		{"role": "user", "content": "Fourth (last)."},
	]
	buffer = make_buffer(messages)
	policy = LRUEviction()
	to_drop = policy.select_for_eviction(buffer, tokens_to_free=5)
	assert 0 in to_drop


def test_recency_prefers_plain_assistant() -> None:
	messages = [
		{"role": "system", "content": "System."},
		{"role": "assistant", "content": "Just thinking out loud."},
		{"role": "assistant", "content": None, "tool_calls": [{"id": "x"}]},
		{"role": "user", "content": "Latest."},
	]
	buffer = make_buffer(messages)
	policy = RecencyWeightedEviction()
	to_drop = policy.select_for_eviction(buffer, tokens_to_free=5)
	assert 1 in to_drop
	assert 2 not in to_drop


def test_buffer_drop_updates_token_total() -> None:
	messages = [{"role": "user", "content": "Hello world."}] * 5
	buffer = make_buffer(messages)
	before = buffer.token_total
	buffer.drop([1, 2])
	assert buffer.token_total < before
	assert len(buffer) == 3


def test_semantic_eviction_requires_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
	original_import = builtins.__import__

	def fake_import(
		name: str,
		globals_obj: Any = None,
		locals_obj: Any = None,
		fromlist: Any = (),
		level: int = 0,
	) -> Any:
		if name == "sentence_transformers":
			raise ImportError("mock missing optional dependency")
		return original_import(name, globals_obj, locals_obj, fromlist, level)

	monkeypatch.setattr(builtins, "__import__", fake_import)

	with pytest.raises(ImportError, match="SemanticEviction requires sentence-transformers"):
		SemanticEviction(query="latest message")