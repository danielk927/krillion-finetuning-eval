# Stage 1: rejection-sampling fine-tuning (RFT)

Base model: `mlx-community/Qwen3.5-4B-MLX-bf16`.
Each round samples 16 episodes per training prompt at temperature 1.0, keeps up to 3 accepted answers worth 60+ points per prompt, and trains a fresh LoRA from the base model on the examples of all rounds so far.
Settings: rank 16, scale 20, top 16 layers, Adam at 1e-5, batch 16, 2 epochs.
Validation is greedy with up to 5 tries on 105 prompts, and the dive score is out of 700.

These results use a spelling-correction cutoff of 95 similarity.
An earlier run used 90 and failed the spot check (6 of 50 for seed 2, round 1), so the cutoff was raised and everything was rerun.
Its scores are in this file's git history and should not be compared with these.

## Seed 0: choosing the number of rounds

| | Base | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| Dive score | 99.0 | 229.7 | **233.0** | 209.7 |
| Gain over base (95% interval) | | +130.7 (+96.7 to +166.0) | +134.0 (+100.0 to +168.3) | +110.7 (+76.7 to +145.0) |
| Dive score without any indirect accepts | 93.3 | 229.7 | 226.7 | 204.0 |
| Score on try 1 only (per prompt) | 13.6 | 27.6 | 26.3 | 25.4 |
| Deep Cut or better | 1.0% | 6.7% | 6.7% | 6.7% |
| Rare | 1.9% | 26.7% | 24.8% | 21.9% |
| Low tier locked in | 85.7% | 54.3% | 57.1% | 52.4% |
| Nothing accepted | 11.4% | 12.4% | 11.4% | 19.0% |
| Mean tries | 1.51 | 1.74 | 1.74 | 1.93 |
| Accepts through a correction or plural variant | 1.1% | 0.0% | 2.2% | 1.2% |

No validation points came from spelling corrections in any round.
Round 3 did not improve on round 2, so **the recipe is two rounds**, and seeds 1 and 2 reuse it.
Rounds 1 and 2 are too close to separate, and round 2 is the best of three on the same prompts, so its score is probably somewhat optimistic.

## Seeds 1 and 2: the same recipe

| | Base | Seed 1, round 1 | Seed 1, round 2 | Seed 2, round 1 | Seed 2, round 2 |
|---|---|---|---|---|---|
| Dive score | 99.0 | 181.0 | **216.0** | 186.0 | **193.7** |
| Gain over base (95% interval) | | +82.0 (+49.3 to +115.7) | +117.0 (+79.7 to +154.3) | +87.0 (+54.0 to +121.0) | +94.7 (+61.7 to +128.3) |
| Dive score without any indirect accepts | 93.3 | 177.0 | 212.0 | 182.0 | 189.7 |
| Score on try 1 only (per prompt) | 13.6 | 22.0 | 24.7 | 22.6 | 23.0 |
| Deep Cut or better | 1.0% | 4.8% | 7.6% | 3.8% | 2.9% |
| Rare | 1.9% | 16.2% | 21.0% | 18.1% | 24.8% |
| Low tier locked in | 85.7% | 60.0% | 53.3% | 63.8% | 50.5% |
| Nothing accepted | 11.4% | 19.0% | 18.1% | 14.3% | 21.9% |
| Mean tries | 1.51 | 2.01 | 1.96 | 1.71 | 2.08 |
| Accepts through a correction or plural variant | 1.1% | 1.2% | 1.2% | 1.1% | 1.2% |

No validation points came from spelling corrections here either.
Round 2 beat round 1 by 35.0 points for seed 1 (+0.3 to +70.7) and by 7.7 for seed 2 (-26.3 to +42.7).

## Three seeds after round 2

| | Seed 0 | Seed 1 | Seed 2 | Mean | Standard deviation |
|---|---|---|---|---|---|
| Dive score | 233.0 | 216.0 | 193.7 | **214.2** | 19.7 |
| Gain over base | +134.0 | +117.0 | +94.7 | +115.2 | 19.7 |

Every seed beats the base model with an interval clear of zero, so **the RFT gate passes**.
The guardrail on indirect accepts did not trip: no round-2 model has more than double the base model's share.

## Spot check of indirect accepts (spec section 12)

The spec samples 50 answers accepted through a correction or plural variant from each round's training episodes, and fails the stage if more than 5 clearly name a different thing.

| Seed | Round | Bad of 50 | Which |
|---|---|---|---|
| 0 | 1 | 1 | "Cyclones" to "Cyclon" |
| 0 | 2 | 2 | "fe" to "Fes" (twice) |
| 0 | 3 | 5 | "Cyclones" to "Cyclon" (4 times), "fe" to "Fes" |
| 1 | 1 | 0 | |
| 1 | 2 | 0 | |
| 2 | 1 | 0 | |
| 2 | 2 | 2 | "Bad Bunny" to the song "Bad Bunnies" (twice) |

Known defect: "Cyclones" matches "Cyclon", and "miles" matches "Mil", because the plural rule strips "-es" where only "-s" belongs.
This accounts for 22 accepts in the training samples of this run, on two prompts, and none on validation.
It should be fixed before the benchmark phase.
