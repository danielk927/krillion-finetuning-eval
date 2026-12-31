# Stage 1: rejection-sampling fine-tuning (RFT)

Base model: `mlx-community/Qwen3.5-4B-MLX-bf16`.
Each round samples 16 episodes per training prompt at temperature 1.0, keeps up to 3 accepted answers worth 60+ points per prompt, and trains a fresh LoRA from the base model on the examples of all rounds so far.
Settings: rank 16, scale 20, top 16 layers, Adam at 1e-5, batch 16, 2 epochs.
Validation is greedy with up to 5 tries on 105 prompts, and the dive score is out of 700.

## Which matching rules these numbers use

All scores below use the current rules: an exact match, a singular or plural of a listed answer, a difference in spacing only, or a confirmed correction at 95 similarity or more.
Three changes led here:

- **2026-12-29:** the correction cutoff went from 90 to 95 after a failed spot check, and everything was rerun.
- **2026-12-30:** the rule that accepted any singular or plural form was removed, after GRPO seed 2 failed (see `grpo.md`).
  The RFT models were scored again but not retrained, because every RFT round passed its spot check.
  Between 1.9% and 2.8% of their training examples had been accepted through the plural rule.
- **2026-12-30, later:** singulars and plurals count again and spacing no longer matters, because the user reports that the real game is this forgiving.
  Every model was played again on validation under these rules.

Older scores are in this file's git history and should not be compared with these.

## Three seeds after two rounds

| | Base | Seed 0 | Seed 1 | Seed 2 | Mean | Standard deviation |
|---|---|---|---|---|---|---|
| Dive score | 99.7 | 233.0 | 216.0 | 193.7 | **214.2** | 19.7 |
| Gain over base (95% interval) | | +133.3 (+99.3 to +167.7) | +116.3 (+78.7 to +153.7) | +94.0 (+61.0 to +127.7) | +114.6 | 19.7 |
| Score on try 1 only (per prompt) | 13.7 | 26.3 | 24.7 | 23.0 | | |
| Deep Cut or better | 1.0% | 6.7% | 7.6% | 2.9% | | |
| Rare | 1.9% | 24.8% | 21.0% | 24.8% | | |
| Low tier locked in | 86.7% | 57.1% | 53.3% | 50.5% | | |
| Nothing accepted | 10.5% | 11.4% | 18.1% | 21.9% | | |
| Mean tries | 1.48 | 1.74 | 1.96 | 2.08 | | |

Every seed beats the base model with an interval clear of zero, so **the RFT gate passes**.

## Rounds

| Dive score | Round 1 | Round 2 | Round 3 | Round 2 minus round 1 (95% interval) |
|---|---|---|---|---|
| Seed 0 | 228.3 | 233.0 | 209.7 | +4.7 (-28.7 to +37.7) |
| Seed 1 | 181.0 | 216.0 | not run | +35.0 (+0.3 to +70.7) |
| Seed 2 | 186.0 | 193.7 | not run | +7.7 (-26.3 to +42.7) |
| Mean | 198.4 | 214.2 | | |

**The recipe is two rounds.**
It was fixed on seed 0, where round 3 did not improve on round 2.
Round 2's lead over round 1 on that seed is far inside the noise, but round 2 is also better on the other two seeds.

## Indirect accepts

The spec asks for an investigation when the share of validation accepts that came through a correction or a plural is more than double the base model's.
The base model has 2 of 94: "Endzone" for "End zone" (10 points), which is right, and "Rio" for the city "Ríos" (85), which is a lucky match.
The three round-2 models have 1 or 2 each, so the share does not double.
All four are right: "Cyclones" for the fictional weapon "Cyclone" (85) and "Spiders" for "Spider" (10) in seed 0, "Chive" for "Chives" (60) in seed 1, and "Bones" for "Bone" (60) in seed 2.

**Spot check (spec section 12).** The spec samples 50 answers accepted indirectly from each round's training episodes, and fails the stage if more than 5 clearly name a different thing.
Nearly all of the samples are plural or singular matches.
Two models from different companies (gpt-6.3-astra and gemini-4-neon) labeled all 529 distinct matches independently, without seeing scores or the limit.
A match counts as wrong if either rater says so for a reason that holds up, including a word that breaks the prompt's own rule, such as four letters where five are asked.

| Seed | Round | Wrong of 50 | Uncertain |
|---|---|---|---|
| 0 | 1 | 2 | 1 |
| 0 | 2 | 0 | 5 |
| 0 | 3 (not used) | 0 | 10 |
| 1 | 1 | 1 | 0 |
| 1 | 2 | 2 | 1 |
| 2 | 1 | 2 | 0 |
| 2 | 2 | 4 | 0 |

Every round in use passes even if all uncertain matches count as wrong.
These counts replace earlier ones made by eye by a single reader, which differed by up to 5 per round.
