# Benchmark: frontier models on the test set

**GPT-6.3 Astra is best with 481.6 out of 700, and the fine-tuned Qwen3.5-4B (270.4) is not clearly behind GPT-6 Luna (287.4).**
Every model played the same 175 test prompts (25 dives, 2026-12-01 to 2026-12-25) once, on 2026-12-31, under the same rules and scoring.
The three Gemini models are not finished yet: they reached the subscription's five-hour usage limit partway through.

| Model | Dive score (95% interval) | Against fine-tuned Qwen (95% interval) | Exact only | 60+ points | Nothing accepted | Mean tries |
|---|---|---|---|---|---|---|
| GPT-6.3 Astra | **481.6** (463.2 to 500.0) | +211.2 (+177.4 to +245.6) | 476.8 | 93.1% | 1.1% | 1.17 |
| Claude Opus 5.6 | 443.2 (426.2 to 459.6) | +172.8 (+139.2 to +206.4) | 443.2 | 90.3% | 0.6% | 1.10 |
| Claude Sonnet 5.6 | 440.2 (418.6 to 461.0) | +169.8 (+134.2 to +205.0) | 437.8 | 85.1% | 0.6% | 1.25 |
| GPT-6.2 Sol | 433.6 (414.4 to 453.0) | +163.2 (+129.6 to +197.4) | 432.4 | 85.7% | 1.1% | 1.10 |
| Claude Haiku 5.5 | 327.0 (301.4 to 353.6) | +56.6 (+20.2 to +93.4) | 327.0 | 61.1% | 0.6% | 1.13 |
| GPT-6 Luna | 287.4 (263.2 to 312.4) | +17.0 (-16.4 to +51.2) | 281.6 | 46.3% | 2.3% | 1.35 |
| **Fine-tuned Qwen3.5-4B** | 270.4 (240.8 to 300.2) | | 266.8 | 46.3% | 22.9% | 2.42 |
| Base Qwen3.5-4B | 96.6 (83.8 to 110.6) | -173.8 (-205.4 to -142.2) | 95.4 | 3.4% | 13.7% | 1.73 |

"60+ points" is the share of prompts that ended with a Rare answer or better.

## What it shows

- **Astra leads clearly:** it is 38.4 points ahead of Opus (95% interval +20.4 to +56.6).
  Opus, Sonnet and Sol are too close together to rank.
- **The fine-tuned Qwen loses mostly on misses:** it gets nothing accepted on 22.9% of prompts, against 0.6% to 2.3% for the frontier models.
  When an answer is accepted, it averages 50 points, against 47 for Haiku, 42 for Luna and 70 for Astra.
- **One in a Krillion is rare for everyone:** no model found more than two in 175 prompts.

## How to read it

- **Practice:** the fine-tuned Qwen trained on 628 older prompts of this game. The other models only get the rules in the message.
- **App text:** each company's app adds text of its own around the game message, and the amount differs (see the [design](../docs/superpowers/specs/2026-12-31-krillion-benchmark-design.md)).
- **Effort:** all frontier models ran at `medium`. At that setting Opus and Sonnet mostly answered without visible reasoning, with a median of 8 output tokens.
- **One run each:** frontier models are sampled, so another run would give slightly different scores. The intervals cover the choice of prompts, not this.
- **Tools:** no answer used a tool or web search.
- **Speed is not compared:** many calls ran at once and OpenAI's larger models were often waiting for the server. The real game allows 25 seconds per prompt, which this benchmark does not enforce.
- **Interruption:** the run was stopped once after about 600 of its calls, only to allow more calls at a time, and continued from the saved answers.
- **No decisions:** nothing about the fine-tuned model, the rules or the settings was changed because of these scores.

## Run it again

`uv run python scripts/benchmark.py --split test` plays every model in `configs/benchmark.json` that is not finished and prints this table.
To add a model, add a line to that file.
