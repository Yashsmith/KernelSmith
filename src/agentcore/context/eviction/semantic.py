"""
Semantic eviction: drops messages least relevant to a query string.
Requires: pip install agentcore[semantic]
"""

from __future__ import annotations

from typing import Any

from agentcore.context.buffer import TokenAwareBuffer


class SemanticEviction:
	"""
	Drops messages with lowest cosine similarity to `query`.

	Raises:
		ImportError: if sentence-transformers is not installed.
	"""

	def __init__(
		self,
		query: str,
		model: str = "all-MiniLM-L6-v2",
	) -> None:
		try:
			from sentence_transformers import SentenceTransformer, util

			self._st = SentenceTransformer(model)
			self._util = util
		except ImportError as exc:
			raise ImportError(
				"SemanticEviction requires sentence-transformers. "
				"Install with: pip install agentcore[semantic]"
			) from exc
		self._query_embedding = self._st.encode(query, convert_to_tensor=True)

	def select_for_eviction(
		self,
		buffer: TokenAwareBuffer,
		tokens_to_free: int,
	) -> list[int]:
		buffered = buffer.buffered
		candidates: list[tuple[float, int]] = []

		for position, buffered_message in enumerate(buffered):
			if position == 0 and buffered_message.message.get("role") == "system":
				continue
			if position == len(buffered) - 1:
				continue
			content: Any = buffered_message.message.get("content") or ""
			if isinstance(content, list):
				content = " ".join(
					item.get("text", "") for item in content if isinstance(item, dict)
				)
			embedding = self._st.encode(content, convert_to_tensor=True)
			score = float(self._util.cos_sim(self._query_embedding, embedding))
			candidates.append((score, position))

		candidates.sort(key=lambda item: item[0])

		freed = 0
		to_drop: list[int] = []
		for _, position in candidates:
			if freed >= tokens_to_free:
				break
			to_drop.append(position)
			freed += buffer.token_count(position)

		return to_drop