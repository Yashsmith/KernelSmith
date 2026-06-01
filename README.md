# agentcore

**Context management and parallel tool scheduling for LLM agents.**

`agentcore` is a thin, framework-agnostic Python runtime that adds two missing primitives to any LLM agent — no framework migration required.

```python
import agentcore

@agentcore.wrap(token_budget=8000, eviction="recency")
async def agent(messages):
    return await client.chat.completions.create(model="gpt-4o", messages=messages)

@agent.scheduler.tool
async def search_web(query: str) -> str:
    ...
```

## Features

- **ContextKernel** — automatically trims messages to fit a token budget before every LLM call, using pluggable eviction strategies (LRU, recency-weighted, semantic, or custom).
- **ToolScheduler** — parses tool calls from LLM responses, builds a dependency DAG, and executes independent calls in parallel. Supports implicit (argument-reference) and explicit (`depends_on`) dependencies.
- **One decorator** — `@agentcore.wrap` wires both kernels around your agent function in a single line.
- **Provider-agnostic** — works with OpenAI, Anthropic, LiteLLM, or any provider. Plugin helpers available for each.
- **Lightweight** — zero server, zero config by default. Core dependencies: `tiktoken` + `anyio`.

## Install

```bash
pip install agentcore
```

For provider helpers or semantic eviction, add extras:

```bash
pip install "agentcore[openai]"       # OpenAI helpers
pip install "agentcore[anthropic]"    # Anthropic helpers
pip install "agentcore[litellm]"      # LiteLLM helpers
pip install "agentcore[semantic]"     # semantic eviction (sentence-transformers)
pip install "agentcore[langchain]"    # LangChain integration
```

## Quick start

```python
import asyncio
import agentcore
from openai import AsyncOpenAI

client = AsyncOpenAI()

@agentcore.wrap
async def agent(messages):
    return await client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
    )

asyncio.run(agent([{"role": "user", "content": "Say hello!"}]))
```

## How it works

```
Your agent function
    │
    │  messages[ ]
    ▼
ContextKernel ── trims to fit token budget
    │
    │  trimmed messages
    ▼
LLM API (OpenAI / Anthropic / LiteLLM / ...)
    │
    │  response + tool_calls
    ▼
ToolScheduler ── parses → builds DAG → executes in parallel
    │                      │
    │  Tool A ─────────────┤  concurrent
    │  Tool B ─────────────┤  (no deps)
    │  Tool C ─────────────┘
    │
    ▼  tool results flow back into context via EventBus
```

## Examples

| Example | Description |
|---|---|
| `examples/basic_parallel.py` | Full `@agentcore.wrap` demo with OpenAI tool definitions and tracer output |
| `examples/context_pressure.py` | Standalone `ContextKernel` with recency eviction and stats |
| `examples/custom_eviction.py` | User-defined `EvictionPolicy` wired into a custom kernel |
| `examples/litellm_groq_report.py` | LiteLLM + Groq comparison harness (sequential vs parallel) |

## Public API

```python
import agentcore

# Decorator — adds both kernels to any agent function
agentcore.wrap

# Standalone context manager
agentcore.ContextKernel

# Standalone tool scheduler
agentcore.ToolScheduler

# Base protocol for custom eviction strategies
agentcore.EvictionPolicy
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT
