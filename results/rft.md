# Stage 1: rejection-sampling fine-tuning (RFT)

Base model: `mlx-community/Qwen3.5-4B-MLX-bf16`.
Each round samples 16 episodes per training prompt at temperature 1.0, keeps up to 3 accepted answers worth 60+ points per prompt, and trains a fresh LoRA from the base model.
Settings: rank 16, scale 20, top 16 layers, Adam at 1e-5, batch 16, 2 epochs.
Validation is greedy with up to 5 tries on 105 prompts, and the dive score is out of 700.

## Seed 0

| | Base | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| Dive score | 99.7 | 201.3 | **230.3** | 222.3 |
| Gain over base (95% interval) | | +101.7 (+67.3 to +136.7) | +130.7 (+96.7 to +164.3) | +122.7 (+86.0 to +158.3) |
| Dive score without correction-based points | 99.0 | 195.7 | 224.7 | 211.0 |
| Score on try 1 only (per prompt) | 13.6 | 22.3 | 24.7 | 23.4 |
| Deep Cut or better | 1.0% | 7.6% | 4.8% | 6.7% |
| Rare | 1.9% | 17.1% | 27.6% | 22.9% |
| Low tier locked in | 86.7% | 62.9% | 56.2% | 59.0% |
| Nothing accepted | 10.5% | 12.4% | 11.4% | 11.4% |
| Mean tries | 1.49 | 1.73 | 1.75 | 1.79 |
| Accepts through a correction or plural variant | 2.1% | 1.1% | 2.2% | 3.2% |

Round 1 trained on 1,877 examples (646 first tries, 1,231 retries) from 341 of the 628 training prompts, in 236 steps.
Round 2 trained on 3,068 examples (1,048 first tries, 2,020 retries) from 529 prompts, in 384 steps.
Round 3 trained on 3,490 examples (1,181 first tries, 2,309 retries) from 565 prompts, in 438 steps.

Round 2 beats round 1 by 29.0 points, but the 95% interval (-6.7 to +64.7) includes zero, so the step from round 1 to round 2 is not established on its own.
Round 3 scores 8.0 points below round 2 (-40.7 to +25.7), so the rounds stop there, as planned.
**Round 2 is the chosen adapter** and the starting point for GRPO.
It was picked as the best of three rounds on the same 105 prompts, so its score is probably somewhat optimistic.

## Spot check of indirect accepts (spec section 12)

The spec samples 50 answers accepted through a correction or plural variant, and fails the stage if more than 5 clearly name a different thing.
Each round is checked on its own sampled episodes.

### Round 1: 5 of 50, passes at the limit

Because it was that close, every spelling correction among the 324 indirect accepts was read as well.
24 of them (7.4% of the 324) clearly name something else, for example "Trick or treat" matched to "Brick or Treat", or "Starship station" to "Airship station".
All of the bad matches found were corrections, not plural variants, and they are concentrated in high-value answers.
Of 741 distinct training answers worth 60+ points, 35 were reached only through a correction.

### Round 2: 1 of 50, passes

Only 24 accepts went through a spelling correction, and 9 of those clearly name something else: "Hangzhou" matched to "Changzhou" (6 times), "SpaghettiOs" to "Spaghetti" (twice) and "PlayStation 2" to "PlayStation 3" (once).
Of 1,104 distinct sampled answers worth 60+ points, 4 were reached only through a correction.
On validation, one accept used a correction: "Bourbonville" for "Bournville", worth 85 points, which is doubtful.

### Round 3: 1 or 2 of 50, passes

"Call of Duty 2" matched to "Call of Duty" is wrong and "fe" to "Fes" is doubtful.
None of the 1,205 distinct sampled answers worth 60+ points was reached only through a correction.
On validation, two accepts used a correction, each worth 85 points and doubtful: "Bourbonville" for "Bournville" and "Emmy Awards" for "Emma Awards".

### Matching rule

The matching cutoff stays at 90, as set in the spec before any results.
The table reports the dive score without correction-based points, so the result can be judged without them.
Whether to raise the cutoff should be decided before the benchmark phase, because it changes every score.
