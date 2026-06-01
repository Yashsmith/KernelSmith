"""Tests for TokenAwareBuffer."""

from agentcore.context.buffer import TokenAwareBuffer


def test_append_updates_token_total() -> None:
	buf = TokenAwareBuffer()
	buf.append({"role": "user", "content": "Hello."})
	assert buf.token_total > 0
	assert len(buf) == 1


def test_system_message_protected_from_drop() -> None:
	buf = TokenAwareBuffer()
	buf.append({"role": "system", "content": "System prompt."})
	buf.append({"role": "user", "content": "User message."})
	freed = buf.drop([0])
	assert freed == 0
	assert len(buf) == 2


def test_drop_returns_correct_token_count() -> None:
	buf = TokenAwareBuffer()
	buf.append({"role": "user", "content": "Hello world."})
	buf.append({"role": "assistant", "content": "Hi there."})
	tokens_before = buf.token_total
	freed = buf.drop([0])
	assert freed > 0
	assert buf.token_total == tokens_before - freed
	assert len(buf) == 1


def test_messages_preserves_order() -> None:
	buf = TokenAwareBuffer()
	messages = [{"role": "user", "content": str(index)} for index in range(5)]
	for message in messages:
		buf.append(message)
	result = buf.messages
	assert [message["content"] for message in result] == ["0", "1", "2", "3", "4"]