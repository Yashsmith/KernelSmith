# Contributing

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Validation

```bash
ruff check src tests examples
mypy src/agentcore
pytest tests --cov=agentcore --cov-report=term-missing -x
```

## Scope

- Keep the package small and explicit.
- Prefer extending the existing modules over adding parallel abstractions.
- Keep the public API surface stable and well-documented in the package source.