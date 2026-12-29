# Stage 2: GRPO

GRPO trains a new LoRA on top of the chosen RFT adapter, which is first fused into the base model.
Each step plays 8 training prompts with 8 episodes each, and the reward is the episode's points divided by 100.
Settings: Adam at 1e-6, KL penalty 0.04 against the starting model, gradient clipping at 1.0, validation every 25 steps, at most 300 steps.
Validation is greedy with up to 5 tries on 105 prompts, and the dive score is out of 700.

## Seed 0

| | Base | RFT round 2 | RFT fused (step 0) | GRPO (step 100) |
|---|---|---|---|---|
| Dive score | 99.7 | 230.3 | 226.3 | **286.3** |
| Dive score without correction-based points | 99.0 | 224.7 | 220.7 | 275.0 |
| Score on try 1 only (per prompt) | 13.6 | 24.7 | 24.4 | 33.0 |
| Deep Cut or better | 1.0% | 4.8% | 4.8% | 10.5% |
| Rare | 1.9% | 27.6% | 26.7% | 39.0% |
| Low tier locked in | 86.7% | 56.2% | 56.2% | 38.1% |
| Nothing accepted | 10.5% | 11.4% | 12.4% | 12.4% |
| Mean tries | 1.49 | 1.75 | 1.77 | 1.84 |
| Accepts through a correction or plural variant | 2.1% | 2.2% | 2.2% | 2.2% |

GRPO's gain, with paired 95% intervals:

| Compared with | All points | Without correction-based points |
|---|---|---|
| Base | +186.7 (+149.7 to +222.7) | +176.0 (+140.0 to +211.3) |
| RFT round 2 | +56.0 (+23.0 to +89.0) | +50.3 (+18.3 to +82.7) |

GRPO passes its gate on seed 0.
The kept adapter is the best of 8 validation checks on the same 105 prompts, so its score is probably somewhat optimistic.

## The run

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 173 |
|---|---|---|---|---|---|---|---|---|
| Dive score | 226.3 | 235.3 | 262.3 | 279.3 | **286.3** | 278.0 | 275.0 | 280.3 |

It took 55 minutes and stopped at step 173, because the 8 episodes of a prompt averaged fewer than 2 distinct first answers over the last 25 steps.
That average was 3.0 over the first 25 steps and 2.5 when the best adapter was saved.
KL rose from 0.01 to 0.54 over the run.
After step 100 the training points kept rising but validation did not.

## Spot check of indirect accepts (spec section 12)

0 of 50 clearly name a different thing, so the check passes.
The sample comes from 2,512 training episodes played with the kept adapter (4 per prompt, temperature 1.0).
Only one accept in those episodes went through a spelling correction, "Whale milk" matched to "Whole milk" for 10 points; the other 68 indirect accepts were plural variants.
