# Benchmark: frontier models on the test set

**GPT-6.3 Astra (481.6 out of 700) and Gemini Helium (476.0) are at the top, too close to rank, and the fine-tuned Qwen3.5-4B (270.4) is not clearly behind GPT-6 Luna (287.4).**
Every model played the same 175 test prompts (25 dives, 2026-12-01 to 2026-12-25) once, on 2026-12-31, under the same rules and scoring.

| Model | Dive score (95% interval) | Against fine-tuned Qwen (95% interval) | Exact only | 60+ points | Nothing accepted | Mean tries |
|---|---|---|---|---|---|---|
| GPT-6.3 Astra | **481.6** (463.2 to 500.0) | +211.2 (+177.4 to +245.6) | 476.8 | 93.1% | 1.1% | 1.17 |
| Gemini Helium | 476.0 (461.0 to 491.0) | +205.6 (+173.2 to +238.4) | 476.0 | 97.1% | 0.6% | 1.08 |
| Gemini 4 Carbon | 463.8 (449.2 to 478.2) | +193.4 (+160.2 to +225.8) | 463.8 | 96.6% | 0.6% | 1.08 |
| Gemini 4 Neon | 459.2 (444.6 to 473.8) | +188.8 (+156.4 to +221.8) | 459.2 | 97.1% | 0.6% | 1.10 |
| Claude Opus 5.6 | 443.2 (426.2 to 459.6) | +172.8 (+139.2 to +206.4) | 443.2 | 90.3% | 0.6% | 1.10 |
| Claude Sonnet 5.6 | 440.2 (418.6 to 461.0) | +169.8 (+134.2 to +205.0) | 437.8 | 85.1% | 0.6% | 1.25 |
| GPT-6.2 Sol | 433.6 (414.4 to 453.0) | +163.2 (+129.6 to +197.4) | 432.4 | 85.7% | 1.1% | 1.10 |
| Claude Haiku 5.5 | 327.0 (301.4 to 353.6) | +56.6 (+20.2 to +93.4) | 327.0 | 61.1% | 0.6% | 1.13 |
| GPT-6 Luna | 287.4 (263.2 to 312.4) | +17.0 (-16.4 to +51.2) | 281.6 | 46.3% | 2.3% | 1.35 |
| **Fine-tuned Qwen3.5-4B** | 270.4 (240.8 to 300.2) | | 266.8 | 46.3% | 22.9% | 2.42 |
| Base Qwen3.5-4B | 96.6 (83.8 to 110.6) | -173.8 (-205.4 to -142.2) | 95.4 | 3.4% | 13.7% | 1.73 |

"60+ points" is the share of prompts that ended with a Rare answer or better.

## What it shows

- **Astra and Helium share the top:** Astra is 5.6 points ahead, which may be chance (95% interval -10.4 to +21.6).
  Astra is ahead of Carbon by 17.8 (+1.8 to +34.0), of Neon by 22.4 (+5.0 to +39.8) and of Opus by 38.4 (+20.4 to +56.6).
  These are many comparisons on one run, so the smaller gaps are weak evidence.
- **Google's cheapest model here is its best one:** Helium is 12.2 points ahead of Carbon (-1.0 to +25.8) and 16.8 ahead of Neon (+2.6 to +31.0).
- **Opus, Sonnet and Sol are too close together to rank.**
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
- **Interruptions:** the run was stopped once after about 600 of its calls, only to allow more calls at a time. The Gemini models then reached the subscription's five-hour limit and finished about four and a half hours later. Both times the run continued from the saved answers.
- **No decisions:** nothing about the fine-tuned model, the rules or the settings was changed because of these scores.

## Run it again

`uv run python scripts/benchmark.py --split test` plays every model in `configs/benchmark.json` that is not finished and prints this table.
To add a model, add a line to that file.
