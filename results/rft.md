# Stage 1: rejection-sampling fine-tuning (RFT)

Base model: `mlx-community/Qwen3.5-4B-MLX-bf16`.
Each round samples 16 episodes per training prompt at temperature 1.0, keeps up to 3 accepted answers worth 60+ points per prompt, and trains a fresh LoRA from the base model.
Settings: rank 16, scale 20, top 16 layers, Adam at 1e-5, batch 16, 2 epochs.
Validation is greedy with up to 5 tries on 105 prompts, and the dive score is out of 700.

## Seed 0

| | Base | Round 1 |
|---|---|---|
| Dive score | 99.7 | **201.3** |
| Gain over base (95% interval) | | +101.7 (+67.3 to +136.7) |
| Dive score without correction-based points | 99.0 | 195.7 |
| Score on try 1 only (per prompt) | 13.6 | 22.3 |
| Deep Cut or better | 1.0% | 7.6% |
| Rare | 1.9% | 17.1% |
| Low tier locked in | 86.7% | 62.9% |
| Nothing accepted | 10.5% | 12.4% |
| Mean tries | 1.49 | 1.73 |
| Accepts through a correction or plural variant | 2.1% | 1.1% |

Round 1 trained on 1,877 examples (646 first tries, 1,231 retries) from 341 of the 628 training prompts, in 236 steps.

## Spot check of indirect accepts (spec section 12)

The spec samples 50 answers accepted through a correction or plural variant, and fails the stage if more than 5 clearly name a different thing.
Round 1's sampled episodes had 5 of 50, so the check passes at its limit.

Because it was that close, every spelling correction among the 324 indirect accepts was read as well.
24 of them (7.4% of the 324) clearly name something else, for example "Trick or treat" matched to "Brick or Treat", or "Starship station" to "Airship station".
All of the bad matches found were corrections, not plural variants, and they are concentrated in high-value answers.
Of 741 distinct training answers worth 60+ points, 35 were reached only through a correction.

The matching cutoff stays at 90, as set in the spec before any results.
The table reports the dive score without correction-based points, so the result can be judged without them.
Whether to raise the cutoff should be decided before the benchmark phase, because it changes every score.
