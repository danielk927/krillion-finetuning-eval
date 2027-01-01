# krillion-finetuning-eval

Fine-tune a small Qwen model to play Krillion, a daily trivia game where rarer accepted answers score more, and evaluate it against a game simulator.

## Results so far

A dive is one day's Krillion game: 7 prompts of up to 100 points each, for a maximum of 700.
The table shows validation dive scores on 105 prompts, reported as the mean and standard deviation across three training seeds.

| Stage | Validation dive score, mean (standard deviation) |
| --- | --- |
| Base | 99.7 |
| Rejection-sampling fine-tuning (RFT) | 214.2 (19.7) |
| GRPO | 293.9 (11.4) |

The final model is GRPO seed 2 (304.3); validation was also used to choose it, so the test set gives the unbiased number.

**On the 25 test dives (2026-12-01 to 2026-12-25), the final model scores 270.4 and the base model 96.6** (gain +173.8, 95% interval +142.2 to +205.4; one run each, see [results/test.md](results/test.md)).

### Against frontier models

The same 175 test prompts, played once by each model at medium reasoning effort, without tools or web search.
Details are in [results/benchmark.md](results/benchmark.md).

| Model | Test dive score |
| --- | --- |
| GPT-6.3 Astra | 481.6 |
| Gemini Helium | 476.0 |
| Gemini 4 Carbon | 463.8 |
| Gemini 4 Neon | 459.2 |
| Claude Opus 5.6 | 443.2 |
| Claude Sonnet 5.6 | 440.2 |
| GPT-6.2 Sol | 433.6 |
| Claude Haiku 5.5 | 327.0 |
| GPT-6 Luna | 287.4 |
| **Fine-tuned Qwen3.5-4B** | **270.4** |
| Base Qwen3.5-4B | 96.6 |

Full results are in [results/final_selection.md](results/final_selection.md), [results/stage0.md](results/stage0.md), [results/rft.md](results/rft.md) and [results/grpo.md](results/grpo.md).

## Setup

```
uv sync
uv run pytest -q
```

## How to reproduce

Model weights, scraped data and model outputs are not in this repository, so [configs/final_model.json](configs/final_model.json) records the paths and checksums of the final model while the files themselves must be trained locally.
Timings below are on a 24 GB Apple M5, and `S` is the training seed (`0`, `1` or `2`; the final model is seed `2`).
Expect similar scores rather than identical ones: the RFT and GRPO models behind these results were trained under slightly different plural rules than the current one (see [results/rft.md](results/rft.md) and [results/grpo.md](results/grpo.md)).

Build the dataset tables from `krillionanswersguide.com` (crawled at one request per second for uncached pages) and cached `wordanswer.today` pages, then build the splits.
The `wordanswer.today` pages are not in the repo; `build_dataset.py` defaults to `~/Documents/krillion-model/data/raw` and accepts `--wordanswer-src` (see [AGENTS.md](AGENTS.md)).

```bash
uv run python scripts/build_dataset.py
uv run python scripts/make_splits.py
```

Run rejection-sampling fine-tuning for rounds 1 and 2 on the base model in `configs/base_model.txt` (about 55 minutes per round).

```bash
uv run python scripts/rft_round.py --round 1 --seed S
uv run python scripts/rft_round.py --round 2 --seed S
```

Fuse the round-2 RFT adapter into the base model to produce the starting weights for GRPO.

```bash
uv run python -m mlx_lm fuse --model "$(cat configs/base_model.txt)" --adapter-path runs/rft_sS_r2/adapter --save-path runs/fused_rft_sS
```

Run GRPO from the fused model and save the best validation adapter to `runs/grpo_sS/best_adapter` (1 to 2 hours; pass `--resume` to continue an interrupted run).

```bash
uv run python scripts/grpo_train.py --init runs/fused_rft_sS --seed S
```

Evaluate the fused model and GRPO adapter on validation and write the episode records (under a minute).

```bash
uv run python scripts/evaluate.py --model runs/fused_rft_sS --adapter runs/grpo_sS/best_adapter --split val --out runs/grpo_sS_eval/val.jsonl
```

Add `--no-repeat` to replace answers the game already rejected, which is how the final model is played (about a minute).

## Design

See `docs/superpowers/specs/2026-12-25-krillion-qwen-training-design.md`.
