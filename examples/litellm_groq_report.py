"""
Generate a Groq-backed LiteLLM report plus a deterministic before/after scheduler comparison.

Dry run without a live API call:
	PYTHONPATH=src python examples/litellm_groq_report.py --skip-live

Live run with Groq:
	set -a && source .env && set +a && PYTHONPATH=src python examples/litellm_groq_report.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from agentcore.integrations import litellm as litellm_helpers
from agentcore.scheduler.dag import ToolCallDAG
from agentcore.scheduler.parser import parse_tool_calls
from agentcore.scheduler.result import ToolCall, ToolResult
from agentcore.scheduler.scheduler import ToolScheduler


DEFAULT_MODEL = "groq/llama-3.1-8b-instant"


def _build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--skip-live",
		action="store_true",
		help="Skip the live Groq request and only run the deterministic scheduler comparison.",
	)
	parser.add_argument(
		"--report-prefix",
		default="artifacts/litellm_groq_report",
		help="Output path prefix for the JSON and Markdown reports.",
	)
	return parser


def _comparison_response() -> dict[str, Any]:
	return {
		"choices": [
			{
				"message": {
					"tool_calls": [
						{
							"id": "call_search",
							"type": "function",
							"function": {
								"name": "search_web",
								"arguments": json.dumps({"query": "AI trends 2026"}),
							},
						},
						{
							"id": "call_notes",
							"type": "function",
							"function": {
								"name": "read_notes",
								"arguments": json.dumps({"path": "notes.txt"}),
							},
						},
						{
							"id": "call_metrics",
							"type": "function",
							"function": {
								"name": "fetch_metrics",
								"arguments": json.dumps({"topic": "AI trends 2026"}),
							},
						},
						{
							"id": "call_compile",
							"type": "function",
							"function": {
								"name": "compile_brief",
								"arguments": json.dumps(
									{
										"sources": [
											"$call_search",
											"$call_notes",
											"$call_metrics",
										]
									}
								),
							},
						},
						{
							"id": "call_publish",
							"type": "function",
							"function": {
								"name": "publish_brief",
								"arguments": json.dumps({"brief": "$call_compile"}),
							},
						},
					],
				}
			}
		]
	}


def _serialize_result(result: ToolResult) -> dict[str, Any]:
	return {
		"call_id": result.call_id,
		"name": result.name,
		"success": result.success,
		"duration_ms": round(result.duration_ms, 2),
		"output": result.output,
		"error": result.error,
	}


def _normalize_reference(value: str) -> str:
	return value.lstrip("$").strip("{} ")


def _resolve_value(value: Any, results_by_call_id: dict[str, ToolResult]) -> Any:
	if isinstance(value, dict):
		return {
			key: _resolve_value(nested_value, results_by_call_id)
			for key, nested_value in value.items()
		}
	if isinstance(value, list):
		return [_resolve_value(item, results_by_call_id) for item in value]
	if isinstance(value, str):
		reference = _normalize_reference(value)
		if reference in results_by_call_id:
			return results_by_call_id[reference].output
	return value


def _make_scheduler() -> tuple[ToolScheduler, dict[str, Callable[..., Awaitable[Any]]]]:
	scheduler = ToolScheduler()
	tool_fns: dict[str, Callable[..., Awaitable[Any]]] = {}

	def register(fn: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
		scheduler.tool(fn)
		tool_fns[fn.__name__] = fn
		return fn

	@register
	async def search_web(query: str) -> dict[str, Any]:
		await asyncio.sleep(0.45)
		return {
			"source": "web",
			"query": query,
			"highlights": [
				"smaller local models improve latency",
				"tool orchestration is becoming a default agent feature",
			],
		}

	@register
	async def read_notes(path: str) -> dict[str, Any]:
		await asyncio.sleep(0.35)
		return {
			"source": "notes",
			"path": path,
			"highlights": [
				"customers want provider portability",
				"ops teams need stable output contracts",
			],
		}

	@register
	async def fetch_metrics(topic: str) -> dict[str, Any]:
		await asyncio.sleep(0.25)
		return {
			"source": "metrics",
			"topic": topic,
			"latency_ms": 180,
			"satisfaction_score": 91,
		}

	@register
	async def compile_brief(sources: list[dict[str, Any]]) -> str:
		await asyncio.sleep(0.15)
		labels = ", ".join(source["source"] for source in sources)
		return (
			f"Brief assembled from {labels}. "
			f"Key themes: {sources[0]['highlights'][0]}; {sources[1]['highlights'][0]}; "
			f"satisfaction={sources[2]['satisfaction_score']}"
		)

	@register
	async def publish_brief(brief: str) -> dict[str, Any]:
		await asyncio.sleep(0.05)
		return {
			"status": "published",
			"brief_preview": brief[:120],
			"characters": len(brief),
		}

	return scheduler, tool_fns


async def _run_sequential(
	tool_fns: dict[str, Callable[..., Awaitable[Any]]],
	calls: list[ToolCall],
	waves: list[list[ToolCall]],
) -> tuple[list[ToolResult], float]:
	results_by_call_id: dict[str, ToolResult] = {}
	results: list[ToolResult] = []
	start = time.monotonic()

	for wave in waves:
		for call in wave:
			resolved_args = _resolve_value(call.args, results_by_call_id)
			tool_start = time.monotonic()
			output = await tool_fns[call.name](**resolved_args)
			result = ToolResult(
				call_id=call.id,
				name=call.name,
				output=output,
				duration_ms=(time.monotonic() - tool_start) * 1000,
			)
			results.append(result)
			results_by_call_id[result.call_id] = result

	return results, (time.monotonic() - start) * 1000


async def _run_parallel(scheduler: ToolScheduler, response: dict[str, Any]) -> tuple[list[ToolResult], float]:
	start = time.monotonic()
	results = await scheduler.run(response)
	return results, (time.monotonic() - start) * 1000


async def _run_live_groq_check(model: str) -> dict[str, Any]:
	api_key = os.getenv("GROQ_API_KEY")
	if not api_key:
		raise RuntimeError("GROQ_API_KEY is required for the live Groq check.")

	try:
		from litellm import acompletion
	except ImportError as exc:  # pragma: no cover - depends on optional extra
		raise RuntimeError(
			"LiteLLM is not installed. Install the optional dependency with `agentcore[litellm]`."
		) from exc

	messages = [
		{
			"role": "system",
			"content": "You are concise and technical.",
		},
		{
			"role": "user",
			"content": (
				"In exactly three short bullet points, explain why a thin runtime layer "
				"benefits from being able to swap LLM providers behind one interface."
			),
		},
	]

	start = time.monotonic()
	response = await acompletion(
		model=model,
		api_key=api_key,
		messages=messages,
		temperature=0,
		max_tokens=120,
	)
	latency_ms = (time.monotonic() - start) * 1000
	assistant_message = litellm_helpers.to_assistant_message(response)

	return {
		"model": model,
		"latency_ms": round(latency_ms, 2),
		"response_type": type(response).__name__,
		"assistant_message_type": type(assistant_message).__name__,
		"content": litellm_helpers.extract_content(response),
		"has_tool_calls": litellm_helpers.has_tool_calls(response),
		"assistant_message": assistant_message,
	}


def _build_markdown(report: dict[str, Any]) -> str:
	live = report.get("live_groq")
	comparison = report["comparison"]
	lines = [
		"# LiteLLM + Groq comparison report",
		"",
		f"Generated at: {report['generated_at']}",
		"",
		"## Live Groq check",
	]

	if live is None:
		lines.extend([
			"",
			"Skipped via `--skip-live`.",
		])
	else:
		lines.extend(
			[
				"",
				f"- Model: {live['model']}",
				f"- Response type: {live['response_type']}",
				f"- Assistant message type: {live['assistant_message_type']}",
				f"- Latency ms: {live['latency_ms']}",
				f"- Tool calls present: {live['has_tool_calls']}",
				"",
				"Content preview:",
				"",
				live["content"],
			]
		)

	lines.extend(
		[
			"",
			"## Scheduler comparison",
			"",
			f"- Sequential elapsed ms: {comparison['sequential_elapsed_ms']}",
			f"- Parallel elapsed ms: {comparison['parallel_elapsed_ms']}",
			f"- Speedup x: {comparison['speedup_x']}",
			f"- Outputs match: {comparison['outputs_match']}",
			"",
			"Execution waves:",
		]
	)

	for index, wave in enumerate(comparison["waves"], start=1):
		lines.append(f"- Wave {index}: {', '.join(wave)}")

	lines.extend(
		[
			"",
			"Final parallel tool result:",
			"",
			json.dumps(comparison["parallel_results"][-1], indent=2),
		]
	)

	return "\n".join(lines) + "\n"


async def main() -> None:
	args = _build_parser().parse_args()
	base_path = Path(args.report_prefix)
	if base_path.suffix:
		base_path = base_path.with_suffix("")
	json_path = base_path.with_suffix(".json")
	markdown_path = base_path.with_suffix(".md")
	json_path.parent.mkdir(parents=True, exist_ok=True)

	response = _comparison_response()
	scheduler, tool_fns = _make_scheduler()
	calls = parse_tool_calls(response)
	dag = ToolCallDAG(calls)
	waves = dag.execution_waves()

	sequential_results, sequential_elapsed_ms = await _run_sequential(tool_fns, calls, waves)
	parallel_results, parallel_elapsed_ms = await _run_parallel(scheduler, response)

	report: dict[str, Any] = {
		"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
		"live_groq": None,
		"comparison": {
			"input_call_ids": [call.id for call in calls],
			"waves": [[call.id for call in wave] for wave in waves],
			"before_types": {
				"tool_call_type": type(calls[0]).__name__,
				"sequential_result_type": type(sequential_results[0]).__name__,
			},
			"after_types": {
				"parallel_result_type": type(parallel_results[0]).__name__,
				"tool_message_type": type(scheduler.to_messages(parallel_results)[0]).__name__,
			},
			"sequential_elapsed_ms": round(sequential_elapsed_ms, 2),
			"parallel_elapsed_ms": round(parallel_elapsed_ms, 2),
			"speedup_x": round(sequential_elapsed_ms / parallel_elapsed_ms, 2),
			"outputs_match": [result.output for result in sequential_results]
			== [result.output for result in parallel_results],
			"sequential_results": [_serialize_result(result) for result in sequential_results],
			"parallel_results": [_serialize_result(result) for result in parallel_results],
		},
	}

	if not args.skip_live:
		model = os.getenv("AGENTCORE_GROQ_MODEL", DEFAULT_MODEL)
		report["live_groq"] = await _run_live_groq_check(model)

	json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
	markdown_path.write_text(_build_markdown(report), encoding="utf-8")

	print(f"JSON report: {json_path}")
	print(f"Markdown report: {markdown_path}")
	print(
		"Sequential vs parallel: "
		f"{report['comparison']['sequential_elapsed_ms']}ms -> "
		f"{report['comparison']['parallel_elapsed_ms']}ms"
	)
	if report["live_groq"] is not None:
		print(
			"Live Groq latency: "
			f"{report['live_groq']['latency_ms']}ms using {report['live_groq']['model']}"
		)


if __name__ == "__main__":
	asyncio.run(main())