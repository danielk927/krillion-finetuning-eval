# Stage 2: GRPO

GRPO trains a new LoRA on top of the round-2 RFT adapter, which is first fused into the base model.
Each step plays 8 training prompts with 8 episodes each, trained in micro-batches of 4 sequences (the plan said 16), and the reward is the episode's points divided by 100.
Settings: Adam at 1e-6, KL penalty 0.04 against the starting model, gradient clipping at 1.0, validation every 25 steps, at most 300 steps.
Validation is greedy with up to 5 tries on 105 prompts, and the dive score is out of 700.

These results use the current matching rules: an exact match, or a confirmed correction at 95 similarity or more.

An earlier run on 2026-12-30 also accepted any singular or plural form.
Its seed 2 failed the spot check, with 9 of 50 indirect accepts wrong against a limit of 5: "Trolls" for the film "Troll", "King" for the card game "Kings", and "bonk" for the five-letter word "bonks".
All of the wrong matches came from the plural rule, so the rule was removed and all three seeds were trained again.
The earlier scores are in this file's git history and should not be compared with these.

## Three seeds

| | RFT round 2 | GRPO | GRPO minus RFT (95% interval) | GRPO minus base (95% interval) |
|---|---|---|---|---|
| Seed 0 | 227.3 | 295.7 | +68.3 (+33.3 to +105.3) | +202.3 (+166.3 to +238.3) |
| Seed 1 | 212.0 | 283.3 | +71.3 (+34.3 to +108.7) | +190.0 (+148.0 to +231.3) |
| Seed 2 | 191.7 | 298.7 | +107.0 (+65.3 to +149.0) | +205.3 (+165.3 to +244.7) |
| Mean (standard deviation) | 210.3 (17.9) | **292.6** (8.1) | +82.2 (+61.2 to +104.3) | +199.2 (+171.6 to +226.6) |

The base model scores 93.3.
The intervals in the last row average each prompt's score over the three seeds first, so they cover the choice of prompts but not the choice of seeds.
**The GRPO gate passes** on the three-seed mean, and on each seed alone.

Each kept adapter is the best of 9 to 13 validation checks on the same 105 prompts, so these scores are probably somewhat optimistic.

## Seed 0

| | Base | RFT round 2 | RFT fused (step 0) | GRPO (step 125) |
|---|---|---|---|---|
| Dive score | 93.3 | 227.3 | 228.7 | **295.7** |
| Score on try 1 only (per prompt) | 12.8 | 26.2 | 27.2 | 32.2 |
| Deep Cut or better | 0.0% | 5.7% | 5.7% | 10.5% |
| Rare | 1.9% | 24.8% | 25.7% | 41.0% |
| Low tier locked in | 85.7% | 57.1% | 55.2% | 38.1% |
| Nothing accepted | 12.4% | 12.4% | 13.3% | 10.5% |
| Mean tries | 1.55 | 1.75 | 1.76 | 1.80 |

| Compared with | GRPO's gain (paired 95% interval) |
|---|---|
| Base | +202.3 (+166.3 to +238.3) |
| RFT round 2 | +68.3 (+33.3 to +105.3) |

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| Dive score | 228.7 | 264.7 | 274.0 | 261.3 | 274.7 | **295.7** | 286.3 | 284.7 | 292.7 |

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
| Dive score | 93.3 | 191.7 | 185.7 | **298.7** |
| Score on try 1 only (per prompt) | 12.8 | 22.4 | 22.1 | 24.4 |
| Deep Cut or better | 0.0% | 2.9% | 2.9% | 15.2% |
| Rare | 1.9% | 23.8% | 21.9% | 37.1% |
| Low tier locked in | 85.7% | 51.4% | 52.4% | 30.5% |
| Nothing accepted | 12.4% | 21.9% | 22.9% | 17.1% |
| Mean tries | 1.55 | 2.10 | 2.12 | 2.35 |

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dive score | 185.7 | 196.0 | 231.7 | 257.0 | 258.0 | 259.3 | 262.7 | 269.0 | 275.7 | 286.3 | 297.7 | **298.7** | 284.3 |

It took 114 minutes and used all 300 steps.
Validation was still rising until step 275, so a longer run might gain a little more on this seed.

## Indirect accepts

**Validation:** the three kept adapters have none, so all of their points come from exact matches.
Across all 34 validation checks only two have any, seed 2 at steps 0 and 25, with one each.

**Spot check (spec section 12).** Each seed plays 4 episodes per training prompt with the kept adapter at temperature 1.0.
The stage fails if more than 5 of 50 sampled indirect accepts clearly name a different thing.
With the plural rule gone there are fewer than 50, so all of them are read.

| Seed | Indirect accepts | Matches |
|---|---|---|
| 0 | 9 of 2,441 | "Grand Tetons" to "Grand Teton" (4), "Garlic scapes" to "Garlic scape" (4), "Lamb's Quarter" to "Lamb's quarters" (1) |
| 1 | 5 of 2,447 | "Stuffed Mushroom" to "Stuffed mushrooms" (4), "adrenal gland" to "Adrenal glands" (1) |
| 2 | 15 of 2,441 | "Space westerns" to "Space Western" (4), "Stuffed shell" to "Stuffed shells" (4), "Voice Message" to "Voice messages" (2), and 5 single spelling fixes such as "Quake parrot" to "Quaker parrot" |

Only "Grand Tetons" is arguable, since it can mean the range rather than the peak, so every seed passes either way.
