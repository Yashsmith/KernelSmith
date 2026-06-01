"""Token-aware message buffer. The internal state of ContextKernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentcore.context.tokenizer import count_message_tokens


Message = dict[str, Any]


@dataclass
class BufferedMessage:
	index: int
	message: Message
	tokens: int


class TokenAwareBuffer:
	"""
	Ordered list of messages with O(1) token total tracking.

	Rules:
	- System message (role=system) at index 0 is NEVER evicted.
	- Messages are always returned in insertion order.
	- token_total is always kept in sync with the actual list.
	"""

	def __init__(self, model: str = "gpt-4o") -> None:
		self._model = model
		self._messages: list[BufferedMessage] = []
		self._token_total = 0
		self._next_index = 0

	@property
	def token_total(self) -> int:
		return self._token_total

	@property
	def messages(self) -> list[Message]:
		"""Return raw message dicts in order."""
		return [buffered_message.message for buffered_message in self._messages]

	@property
	def buffered(self) -> list[BufferedMessage]:
		"""Return BufferedMessage list (read-only use only)."""
		return list(self._messages)

	def append(self, message: Message) -> BufferedMessage:
		"""Add a message to the end of the buffer."""
		tokens = count_message_tokens(message, self._model)
		buffered_message = BufferedMessage(
			index=self._next_index,
			message=message,
			tokens=tokens,
		)
		self._messages.append(buffered_message)
		self._token_total += tokens
		self._next_index += 1
		return buffered_message

	def drop(self, indices: list[int]) -> int:
		"""
		Remove messages at the given buffer positions (not conversation indices).
		Returns total tokens freed.
		Never removes the first message if it is a system message.
		"""
		index_set = set(indices)
		freed = 0
		kept: list[BufferedMessage] = []
		for position, buffered_message in enumerate(self._messages):
			if position in index_set:
				if position == 0 and buffered_message.message.get("role") == "system":
					kept.append(buffered_message)
					continue
				freed += buffered_message.tokens
				self._token_total -= buffered_message.tokens
			else:
				kept.append(buffered_message)
		self._messages = kept
		return freed

	def token_count(self, buffer_position: int) -> int:
		"""Token count for a specific buffer position."""
		return self._messages[buffer_position].tokens

	def __len__(self) -> int:
		return len(self._messages)