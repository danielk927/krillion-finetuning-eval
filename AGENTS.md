# AGENTS.md

`krillion` fine-tunes a small Qwen model with LoRA (rejection-sampling fine-tuning, then GRPO) on Apple silicon with MLX to play Krillion, a daily trivia game where rarer accepted answers score more.
Answers are scored exactly by a simulator (`src/krillion/game.py`), never by an LLM judge.
The chosen base model is in `configs/base_model.txt`.

## Setup

Run `uv sync` (Python 3.12). Tests need no data, model or network.

## Commands

- **Test:** `uv run pytest -q` (one file: `uv run pytest -q tests/test_game.py`)
- **Lint:** `uv run ruff check .`
- **Data:** `uv run python scripts/build_dataset.py`, then `uv run python scripts/make_splits.py`. The first needs cached wordanswer.today pages (default `~/Documents/krillion-model/data/raw`, override with `--wordanswer-src`) and crawls krillionanswersguide.com at one request per second for anything not cached.
- **Evaluate:** `uv run python scripts/evaluate.py --model "$(cat configs/base_model.txt)" --split val --out runs/<name>/val.jsonl` (optional `--adapter DIR`, `--temp T`; overwrites `--out`)
- **Training check:** `uv run python scripts/spike.py --model "$(cat configs/base_model.txt)"` (13.3 GB peak on a 24 GB M5; discards the weights)

## Traps

- **Sealed splits:** `test` (2026-12-01 to 2026-12-25) and `live` (2026-12-26 on) are sealed. `load_split` always refuses `live`, and refuses `test` unless called with `unseal=True`, which only `scripts/evaluate.py --split test` does. Test scores are for reporting only: never choose a model, setting or rule with them. Do not read them from the Parquet files to get around it.
- **Prompt parity:** Tokenize prompts for training and inference only through `encode_state` in `src/krillion/policy.py`, so they stay identical.
- **MLX version:** Training needs MLX 0.32.4 or later for the linear-attention gradient. `pyproject.toml` requires it; `uv.lock` has 0.33.0. `src/krillion/lora.py` patches mlx-lm on import, so import it before training.
- **Crawler cache:** It never expires, and that includes the archive index. Only `robots.txt` is not cached: it is requested once per run, before the first page that is not cached. Rerunning `build_dataset.py` finds no new dives or changed tiers until the relevant files under `data/raw/kag/` are removed. Tiers appear to keep moving for about two weeks after a dive (see `results/README.md`).
- **Worktrees:** Scripts resolve `data/` from the checkout they live in, so a new git worktree has no data and `load_split` fails with `FileNotFoundError`. Symlink `data` and `runs` from the main checkout.
- **Symlinks and `.gitignore`:** The patterns `/data/`, `runs/` and `.venv/` end in a slash, so they do not match symlinks. The main checkout ignores its symlinks only through `.git/info/exclude`; in a fresh clone, `git add -A` would stage them.
- **Formatting:** `ruff format --check .` already fails on `src/krillion/data/build.py` and `tests/test_data.py`. The gate is `ruff check`; do not reformat the whole repo.
- **Repo root:** The plan names `~/krillion-finetuning-eval`. That is an old clone; work in the checkout you were started in.
- **Commits:** Never commit scraped data, model outputs or weights, only small summaries in `results/`. Commit messages carry no co-author lines, and commits are pushed right away.

## Docs

- Design: `docs/superpowers/specs/2026-12-25-krillion-qwen-training-design.md` (sections 3 and 12 are hard constraints)
- Plan: `docs/superpowers/plans/2026-12-25-krillion-qwen-training.md`
- Stage 0 results: `results/stage0.md`
