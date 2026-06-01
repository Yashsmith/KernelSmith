"""
Optional compressor: summarizes a batch of messages into one condensed message.
Uses a user-supplied LLM callable to avoid coupling to any specific provider.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable


Message = dict[str, Any]


class Compressor:
	"""Summarizes a list of messages into a single assistant message."""

	def __init__(self, llm_fn: Callable[[list[Message]], Awaitable[str]]) -> None:
		self._llm = llm_fn

	async def summarize(self, messages: list[Message]) -> Message:
		"""
		Summarize a list of messages into a single assistant message.
		Returns a message dict with role=assistant and a summary as content.
		"""
		prompt: list[Message] = [
			{
				"role": "system",
				"content": (
					"You are a lossless summarizer. Condense the following conversation "
					"turns into a single concise paragraph. Preserve all facts, decisions, "
					"tool results, and key information. Do not add opinions."
				),
			},
			*messages,
			{
				"role": "user",
				"content": "Summarize the above turns into one paragraph.",
			},
		]
		summary_text = await self._llm(prompt)
		return {
			"role": "assistant",
			"content": f"[Summary of previous turns]: {summary_text}",
		}