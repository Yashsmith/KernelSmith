"""Token counting utilities. Wraps tiktoken with a simple interface."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import tiktoken


@lru_cache(maxsize=8)
def _get_encoding(model: str) -> tiktoken.Encoding:
	try:
		return tiktoken.encoding_for_model(model)
	except KeyError:
		return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, model: str = "gpt-4o") -> int:
	"""Return token count for a string."""
	return len(_get_encoding(model).encode(text))


def count_message_tokens(message: dict[str, Any], model: str = "gpt-4o") -> int:
	"""
	Return token count for a single message dict.
	Accounts for role, content, name, and tool_calls fields.
	Adds 4 tokens per message for OpenAI message overhead.
	"""
	total = 4  # per-message overhead
	for value in message.values():
		if isinstance(value, str):
			total += count_tokens(value, model)
		elif isinstance(value, list):
			for item in value:
				if isinstance(item, dict):
					for nested_value in item.values():
						if isinstance(nested_value, str):
							total += count_tokens(nested_value, model)
				elif isinstance(item, str):
					total += count_tokens(item, model)
	return total