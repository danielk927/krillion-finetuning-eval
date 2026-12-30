# Stage 2: GRPO

GRPO trains a new LoRA on top of the round-2 RFT adapter, which is first fused into the base model.
Each step plays 8 training prompts with 8 episodes each, trained in micro-batches of 4 sequences (the plan said 16), and the reward is the episode's points divided by 100.
Settings: Adam at 1e-6, KL penalty 0.04 against the starting model, gradient clipping at 1.0, validation every 25 steps, at most 300 steps.
Validation is greedy with up to 5 tries on 105 prompts, and the dive score is out of 700.

These results use a spelling-correction cutoff of 95 similarity.
Scores from an earlier run at 90 are in this file's git history and should not be compared with these.

> **Superseded, rerun in progress.** Seed 2 failed the spot check: 9 of 50 indirect accepts were wrong, and the limit is 5.
> They came from the plural rule, for example "Trolls" accepted as the film "Troll", "King" as the card game "Kings", and "bonk" as a five-letter word.
> The rule was removed on 2026-12-30, and all three seeds are being trained again.
> Do not compare the numbers below with `rft.md`, which already uses the new rules.

## Seed 0

| | Base | RFT round 2 | RFT fused (step 0) | GRPO (step 125) |
|---|---|---|---|---|
| Dive score | 99.0 | 233.0 | 234.3 | **290.0** |
| Dive score without any indirect accepts | 93.3 | 226.7 | 228.0 | 284.3 |
| Score on try 1 only (per prompt) | 13.6 | 26.3 | 27.3 | 30.9 |
| Deep Cut or better | 1.0% | 6.7% | 6.7% | 11.4% |
| Rare | 1.9% | 24.8% | 25.7% | 39.0% |
| Low tier locked in | 85.7% | 57.1% | 55.2% | 37.1% |
| Nothing accepted | 11.4% | 11.4% | 12.4% | 12.4% |
| Mean tries | 1.51 | 1.74 | 1.73 | 1.93 |
| Accepts through a correction or plural variant | 1.1% | 2.2% | 2.2% | 1.1% |

GRPO's gain, with paired 95% intervals:

| Compared with | All points | Without any indirect accepts |
|---|---|---|
| Base | +191.0 (+155.7 to +226.7) | +191.0 (+155.0 to +226.7) |
| RFT round 2 | +57.0 (+23.0 to +91.7) | +57.7 (+23.7 to +92.3) |

No validation points came from spelling corrections, and GRPO passes its gate on seed 0.
The kept adapter is the best of 9 validation checks on the same 105 prompts, so its score is probably somewhat optimistic.

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| Dive score | 234.3 | 248.0 | 272.3 | 278.7 | 279.0 | **290.0** | 286.3 | 284.3 | 280.0 |

It took 59 minutes and stopped at step 200, after three checks without a new best.
The 8 episodes of a prompt averaged 2.7 distinct first answers over the first 25 steps and 2.2 over the last 25.

## Seed 1

| | Base | RFT round 2 | RFT fused (step 0) | GRPO (step 225) |
|---|---|---|---|---|
| Dive score | 99.0 | 216.0 | 214.7 | **277.0** |
| Dive score without any indirect accepts | 93.3 | 212.0 | 210.7 | 273.0 |
| Score on try 1 only (per prompt) | 13.6 | 24.7 | 24.1 | 27.5 |
| Deep Cut or better | 1.0% | 7.6% | 7.6% | 12.4% |
| Rare | 1.9% | 21.0% | 21.0% | 36.2% |
| Low tier locked in | 85.7% | 53.3% | 53.3% | 33.3% |
| Nothing accepted | 11.4% | 18.1% | 18.1% | 18.1% |
| Mean tries | 1.51 | 1.96 | 1.98 | 2.07 |
| Accepts through a correction or plural variant | 1.1% | 1.2% | 1.2% | 1.2% |

| Compared with | All points | Without any indirect accepts |
|---|---|---|
| Base | +178.0 (+137.3 to +218.3) | +179.7 (+138.3 to +220.0) |
| RFT round 2 | +61.0 (+26.7 to +96.7) | +61.0 (+26.7 to +96.7) |

No validation points came from spelling corrections, and GRPO passes its gate on seed 1.

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 265 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dive score | 214.7 | 236.0 | 222.0 | 254.3 | 248.0 | 267.3 | 276.3 | 259.7 | 262.3 | **277.0** | 271.7 | 274.0 |

It took 90 minutes and stopped at step 265, because the 8 episodes of a prompt averaged fewer than 2 distinct first answers over the last 25 steps.

## Seed 2

| | Base | RFT round 2 | RFT fused (step 0) | GRPO (step 200) |
|---|---|---|---|---|
| Dive score | 99.0 | 193.7 | 187.7 | **273.7** |
| Dive score without any indirect accepts | 93.3 | 189.7 | 183.7 | 269.7 |
| Score on try 1 only (per prompt) | 13.6 | 23.0 | 22.7 | 26.4 |
| Deep Cut or better | 1.0% | 2.9% | 2.9% | 14.3% |
| Rare | 1.9% | 24.8% | 22.9% | 34.3% |
| Low tier locked in | 85.7% | 50.5% | 51.4% | 27.6% |
| Nothing accepted | 11.4% | 21.9% | 22.9% | 23.8% |
| Mean tries | 1.51 | 2.08 | 2.10 | 2.43 |
| Accepts through a correction or plural variant | 1.1% | 1.2% | 1.2% | 1.2% |

| Compared with | All points | Without any indirect accepts |
|---|---|---|
| Base | +174.7 (+133.7 to +216.0) | +176.3 (+135.3 to +217.3) |
| RFT round 2 | +80.0 (+36.7 to +124.7) | +80.0 (+36.3 to +125.0) |

No validation points came from spelling corrections.

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 233 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dive score | 187.7 | 205.0 | 231.3 | 249.7 | 250.3 | 265.7 | 266.7 | 261.0 | **273.7** | 261.0 | 259.3 |

It took 77 minutes and stopped at step 233 for the same reason as seed 1.

## Guardrail on indirect accepts

The spec asks for an investigation when their share of validation accepts is more than double the base model's 1 of 93.
Two of the 32 validation checks cross that line, and neither is a kept adapter:

- Seed 0, step 0: 2 of 92. These are the same two plural matches as in RFT round 2 (2 of 93, exactly double), with one accept fewer in total after fusing.
- Seed 2, step 225: 2 of 80.

The kept adapters have 1 of 92, 1 of 86 and 1 of 80, and every seed's gain is about the same without any indirect accepts.

## Spot check of indirect accepts (spec section 12)

Each seed plays 4 episodes per training prompt with the kept adapter at temperature 1.0, and 50 of the indirect accepts are checked.
The stage fails if more than 5 clearly name a different thing.

| Seed | Bad of 50 | Which |
|---|---|---|
| 0 | 2 | "Cyclones" to "Cyclon" (twice) |
| 1 | 2 | "soft" to "softs", for a five-letter word (twice) |

None of the indirect accepts was a spelling correction (62 for seed 0, 61 for seed 1); all were plural variants.
The "Cyclones" match is the known plural-rule defect described in `rft.md`, and it accounts for 4 of seed 0's 2,462 accepts and none of seed 1's 2,449.
