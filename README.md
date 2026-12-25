# krillion-finetuning-eval

Fine-tune a small Qwen model to play Krillion, a daily trivia game where rarer accepted answers score more, and evaluate it against a game simulator.

## Setup

```
uv sync
uv run pytest -q
```

## Design

See `docs/superpowers/specs/2026-12-25-krillion-qwen-training-design.md`.
