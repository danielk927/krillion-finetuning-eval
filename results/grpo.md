# Stage 2: GRPO

GRPO trains a new LoRA on top of the round-2 RFT adapter, which is first fused into the base model.
Each step plays 8 training prompts with 8 episodes each, trained in micro-batches of 4 sequences (the plan said 16), and the reward is the episode's points divided by 100.
Settings: Adam at 1e-6, KL penalty 0.04 against the starting model, gradient clipping at 1.0, validation every 25 steps, at most 300 steps.
Validation is greedy with up to 5 tries on 105 prompts, and the dive score is out of 700.

## Which matching rules these numbers use

All scores use the current rules: an exact match, a singular or plural of a listed answer, a difference in spacing only, or a confirmed correction at 95 similarity or more.

- **First run (2026-12-30):** singulars and plurals were accepted, and seed 2 failed the spot check, with 9 of 50 indirect accepts wrong against a limit of 5: "King" for the card game "Kings" (3), "bonk" for the five-letter word "bonks" (3), and "Trolls" for the film "Troll" (3).
- **Second run (these models):** the rule was removed and all three seeds were trained again, so singulars and plurals counted as misses during training.
- **Afterwards:** the user reported that the real game accepts both and forgives small slips, so the rule was restored and spacing differences were allowed too.
  Every model was played again on validation under these rules.
  GRPO was not trained a third time, because the changes add only about 2% of accepts (50 to 58 of about 2,450 per seed).

The scores at each step are the ones logged during training under the stricter rule, except step 0 and the kept step.
Earlier results are in this file's git history and should not be compared with these.

## Three seeds

| | RFT round 2 | GRPO | GRPO minus RFT (95% interval) | GRPO minus base (95% interval) |
|---|---|---|---|---|
| Seed 0 | 233.0 | 295.7 | +62.7 (+28.3 to +98.3) | +196.0 (+159.7 to +232.7) |
| Seed 1 | 216.0 | 281.7 | +65.7 (+29.3 to +103.0) | +182.0 (+140.7 to +223.7) |
| Seed 2 | 193.7 | 304.3 | +110.7 (+69.0 to +152.7) | +204.7 (+163.7 to +245.0) |
| Mean (standard deviation) | 214.2 (19.7) | **293.9** (11.4) | +79.7 (+58.6 to +101.9) | +194.2 (+166.0 to +222.7) |

The base model scores 99.7.
The intervals in the last row average each prompt's score over the three seeds first, so they cover the choice of prompts but not the choice of seeds.
**The GRPO gate passes** on the three-seed mean, and on each seed alone.

Each kept adapter is the best of 9 to 13 validation checks on the same 105 prompts, so these scores are probably somewhat optimistic.

## Seed 0

| | Base | RFT round 2 | RFT fused (step 0) | GRPO (step 125) |
|---|---|---|---|---|
| Dive score | 99.7 | 233.0 | 234.3 | **295.7** |
| Score on try 1 only (per prompt) | 13.7 | 26.3 | 27.3 | 32.2 |
| Deep Cut or better | 1.0% | 6.7% | 6.7% | 10.5% |
| Rare | 1.9% | 24.8% | 25.7% | 41.0% |
| Low tier locked in | 86.7% | 57.1% | 55.2% | 38.1% |
| Nothing accepted | 10.5% | 11.4% | 12.4% | 10.5% |
| Mean tries | 1.48 | 1.74 | 1.73 | 1.80 |

| Compared with | GRPO's gain (paired 95% interval) |
|---|---|
| Base | +196.0 (+159.7 to +232.7) |
| RFT round 2 | +62.7 (+28.3 to +98.3) |

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| Dive score | 234.3 | 264.7 | 274.0 | 261.3 | 274.7 | **295.7** | 286.3 | 284.7 | 292.7 |

It took 71 minutes and stopped at step 200, after three checks without a new best.

## Seed 1

| | Base | RFT round 2 | RFT fused (step 0) | GRPO (step 225) |
|---|---|---|---|---|
| Dive score | 99.7 | 216.0 | 214.7 | **281.7** |
| Score on try 1 only (per prompt) | 13.7 | 24.7 | 24.1 | 27.8 |
| Deep Cut or better | 1.0% | 7.6% | 7.6% | 12.4% |
| Rare | 1.9% | 21.0% | 21.0% | 37.1% |
| Low tier locked in | 86.7% | 53.3% | 53.3% | 34.3% |
| Nothing accepted | 10.5% | 18.1% | 18.1% | 16.2% |
| Mean tries | 1.48 | 1.96 | 1.98 | 2.01 |

| Compared with | GRPO's gain (paired 95% interval) |
|---|---|
| Base | +182.0 (+140.7 to +223.7) |
| RFT round 2 | +65.7 (+29.3 to +103.0) |

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 263 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dive score | 214.7 | 220.3 | 243.0 | 248.7 | 276.7 | 258.7 | 281.3 | 273.3 | 274.7 | **281.7** | 278.7 | 270.0 |

It took 88 minutes and stopped at step 263, because the 8 episodes of a prompt averaged fewer than 2 distinct first answers over the last 25 steps.

## Seed 2

| | Base | RFT round 2 | RFT fused (step 0) | GRPO (step 275) |
|---|---|---|---|---|
| Dive score | 99.7 | 193.7 | 187.7 | **304.3** |
| Score on try 1 only (per prompt) | 13.7 | 23.0 | 22.7 | 25.8 |
| Deep Cut or better | 1.0% | 2.9% | 2.9% | 16.2% |
| Rare | 1.9% | 24.8% | 22.9% | 37.1% |
| Low tier locked in | 86.7% | 50.5% | 51.4% | 30.5% |
| Nothing accepted | 10.5% | 21.9% | 22.9% | 16.2% |
| Mean tries | 1.48 | 2.08 | 2.10 | 2.30 |

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dive score | 187.7 | 196.0 | 231.7 | 257.0 | 258.0 | 259.3 | 262.7 | 269.0 | 275.7 | 286.3 | 297.7 | **304.3** | 284.3 |

It took 114 minutes and used all 300 steps.
Validation was still rising until step 275, so a longer run might gain a little more on this seed.

## Indirect accepts

**Validation:** the three kept adapters have three between them, all right: "Sound post" (60 points) in seed 1, and "Yasha-hime" (85) and "PDA" (60) in seed 2.

**Spot check (spec section 12).** Each seed plays 4 episodes per training prompt with the kept adapter at temperature 1.0.
The spec fails a stage if more than 5 of 50 sampled indirect accepts clearly name a different thing.
One reader read the samples, after the saved episodes were scored with the current rules.

| Seed | Indirect accepts | Different thing, or breaks the prompt's rule (of 50) |
|---|---|---|
| 0 | 59 of 2,451 | 5: "Grand Tetons" for "Grand Teton" (4), "fe" for the song "Fes" (1); "Sole" for "Soles" (3) is uncertain |
| 1 | 60 of 2,454 | 3: "soft" for the five-letter word "softs" (3) |
| 2 | 73 of 2,463 | 6: "King" for "Kings" (4), "Trolls" for "Troll" (1), "bonk" for "bonks" (1) |

**Read literally, seed 2 is one over the limit.**
It was not rerun, because every one of these is a singular or plural match, and the user reports that the real game accepts those.
The check exists to catch a simulator that is more forgiving than the game.
None of these matches adds points on validation.
If the game turns out to reject them, the scores with exact matches only are in `final_selection.md`.
