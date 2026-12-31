# Stage 2: GRPO

GRPO trains a new LoRA on top of the round-2 RFT adapter, which is first fused into the base model.
Each step plays 8 training prompts with 8 episodes each, trained in micro-batches of 4 sequences (the plan said 16), and the reward is the episode's points divided by 100.
Settings: Adam at 1e-6, KL penalty 0.04 against the starting model, gradient clipping at 1.0, validation every 25 steps, at most 300 steps.
Validation is greedy with up to 5 tries on 105 prompts, and the dive score is out of 700.

## Which matching rules these numbers use

All scores use the current rules: an exact match, the plural of a listed singular, or a confirmed correction at 95 similarity or more.

- **First run (2026-12-30):** any singular or plural form was accepted, in both directions.
  Seed 2 failed the spot check, with 9 of 50 indirect accepts wrong against a limit of 5: "King" for the card game "Kings" (3), "bonk" for the five-letter word "bonks" (3), and "Trolls" for the film "Troll" (3).
- **Second run (these models):** the rule was removed and all three seeds were trained again, so plurals counted as misses during training.
- **Afterwards:** the user confirmed that the real game accepts a plural when the singular is listed, so that direction was restored.
  The second run's saved games were replayed under this rule, and no seed's score changed.
  Running seed 2 again on the GPU gave the same score as the replay.
  GRPO was not trained a third time, because the rule adds only about 1% of accepts (22 to 33 of about 2,450 per seed).

The scores at each step are the ones logged during training, except step 0 and the kept step.
Earlier results are in this file's git history and should not be compared with these.

## Three seeds

| | RFT round 2 | GRPO | GRPO minus RFT (95% interval) | GRPO minus base (95% interval) |
|---|---|---|---|---|
| Seed 0 | 233.0 | 295.7 | +62.7 (+28.3 to +98.3) | +202.3 (+166.3 to +238.3) |
| Seed 1 | 212.0 | 283.3 | +71.3 (+34.3 to +108.7) | +190.0 (+148.0 to +231.3) |
| Seed 2 | 193.7 | 298.7 | +105.0 (+64.0 to +146.7) | +205.3 (+165.3 to +244.7) |
| Mean (standard deviation) | 212.9 (19.7) | **292.6** (8.1) | +79.7 (+59.2 to +101.3) | +199.2 (+171.6 to +226.6) |

The base model scores 93.3.
The intervals in the last row average each prompt's score over the three seeds first, so they cover the choice of prompts but not the choice of seeds.
**The GRPO gate passes** on the three-seed mean, and on each seed alone.

Each kept adapter is the best of 9 to 13 validation checks on the same 105 prompts, so these scores are probably somewhat optimistic.

## Seed 0

| | Base | RFT round 2 | RFT fused (step 0) | GRPO (step 125) |
|---|---|---|---|---|
| Dive score | 93.3 | 233.0 | 234.3 | **295.7** |
| Score on try 1 only (per prompt) | 12.8 | 26.3 | 27.3 | 32.2 |
| Deep Cut or better | 0.0% | 6.7% | 6.7% | 10.5% |
| Rare | 1.9% | 24.8% | 25.7% | 41.0% |
| Low tier locked in | 85.7% | 57.1% | 55.2% | 38.1% |
| Nothing accepted | 12.4% | 11.4% | 12.4% | 10.5% |
| Mean tries | 1.55 | 1.74 | 1.73 | 1.80 |

| Compared with | GRPO's gain (paired 95% interval) |
|---|---|
| Base | +202.3 (+166.3 to +238.3) |
| RFT round 2 | +62.7 (+28.3 to +98.3) |

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| Dive score | 234.3 | 264.7 | 274.0 | 261.3 | 274.7 | **295.7** | 286.3 | 284.7 | 292.7 |

It took 71 minutes and stopped at step 200, after three checks without a new best.

## Seed 1

| | Base | RFT round 2 | RFT fused (step 0) | GRPO (step 225) |
|---|---|---|---|---|
| Dive score | 93.3 | 212.0 | 210.7 | **283.3** |
| Score on try 1 only (per prompt) | 12.8 | 24.1 | 23.5 | 27.2 |
| Deep Cut or better | 0.0% | 7.6% | 7.6% | 13.3% |
| Rare | 1.9% | 20.0% | 20.0% | 36.2% |
| Low tier locked in | 85.7% | 53.3% | 53.3% | 34.3% |
| Nothing accepted | 12.4% | 19.0% | 19.0% | 16.2% |
| Mean tries | 1.55 | 2.00 | 2.02 | 2.02 |

| Compared with | GRPO's gain (paired 95% interval) |
|---|---|
| Base | +190.0 (+148.0 to +231.3) |
| RFT round 2 | +71.3 (+34.3 to +108.7) |

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 263 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dive score | 210.7 | 220.3 | 243.0 | 248.7 | 276.7 | 258.7 | 281.3 | 273.3 | 274.7 | **283.3** | 278.7 | 270.0 |

It took 88 minutes and stopped at step 263, because the 8 episodes of a prompt averaged fewer than 2 distinct first answers over the last 25 steps.

## Seed 2

| | Base | RFT round 2 | RFT fused (step 0) | GRPO (step 275) |
|---|---|---|---|---|
| Dive score | 93.3 | 193.7 | 187.7 | **298.7** |
| Score on try 1 only (per prompt) | 12.8 | 23.0 | 22.7 | 25.0 |
| Deep Cut or better | 0.0% | 2.9% | 2.9% | 15.2% |
| Rare | 1.9% | 24.8% | 22.9% | 37.1% |
| Low tier locked in | 85.7% | 50.5% | 51.4% | 30.5% |
| Nothing accepted | 12.4% | 21.9% | 22.9% | 17.1% |
| Mean tries | 1.55 | 2.08 | 2.10 | 2.34 |

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dive score | 187.7 | 196.0 | 231.7 | 257.0 | 258.0 | 259.3 | 262.7 | 269.0 | 275.7 | 286.3 | 297.7 | **298.7** | 284.3 |

It took 114 minutes and used all 300 steps.
Validation was still rising until step 275, so a longer run might gain a little more on this seed.

## Indirect accepts

**Validation:** the three kept adapters have one between them, seed 2's "PDAs" for "PDA" (60 points), which is right.

**Spot check (spec section 12).** Each seed plays 4 episodes per training prompt with the kept adapter at temperature 1.0.
The stage fails if more than 5 of 50 sampled indirect accepts clearly name a different thing.
Each seed has fewer than 50, so all of them were read, by one reader.

| Seed | Plurals | Corrections | Wrong or arguable |
|---|---|---|---|
| 0 | 33 of 2,448 | 1 | 4: "Grand Tetons" (the range) for "Grand Teton" (the peak) |
| 1 | 22 of 2,447 | 5 | 0 |
| 2 | 26 of 2,442 | 11 | 2: "Trolls" for the film "Troll" |

Every seed passes, even counting both of those as wrong; the real game would probably accept them too.
