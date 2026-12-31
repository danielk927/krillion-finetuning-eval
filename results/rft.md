# Stage 1: rejection-sampling fine-tuning (RFT)

Base model: `mlx-community/Qwen3.5-4B-MLX-bf16`.
Each round samples 16 episodes per training prompt at temperature 1.0, keeps up to 3 accepted answers worth 60+ points per prompt, and trains a fresh LoRA from the base model on the examples of all rounds so far.
Settings: rank 16, scale 20, top 16 layers, Adam at 1e-5, batch 16, 2 epochs.
Validation is greedy with up to 5 tries on 105 prompts, and the dive score is out of 700.

## Which matching rules these numbers use

All scores below use the current rules: an exact match, the plural of a listed singular, or a confirmed correction at 95 similarity or more.
Three changes led here:

- **2026-12-29:** the correction cutoff went from 90 to 95 after a failed spot check, and everything was rerun.
- **2026-12-30:** the rule that accepted any singular or plural form was removed, after GRPO seed 2 failed (see `grpo.md`).
  The RFT models were scored again but not retrained, because every RFT round passed its spot check.
  Between 1.9% and 2.8% of their training examples had been accepted through the plural rule.
- **2026-12-30:** plurals of a listed singular count again, because the real game accepts them ("Spiders" for "Spider").
  The saved games were replayed under this rule, which is exact because an accept only ends an episode earlier.
  Running seed 0 again on the GPU gave the same score.

Older scores are in this file's git history and should not be compared with these.

## Three seeds after two rounds

| | Base | Seed 0 | Seed 1 | Seed 2 | Mean | Standard deviation |
|---|---|---|---|---|---|---|
| Dive score | 93.3 | 233.0 | 212.0 | 193.7 | **212.9** | 19.7 |
| Gain over base (95% interval) | | +139.7 (+105.7 to +173.7) | +118.7 (+81.3 to +156.0) | +100.3 (+67.3 to +134.7) | +119.6 | 19.7 |
| Score on try 1 only (per prompt) | 12.8 | 26.3 | 24.1 | 23.0 | | |
| Deep Cut or better | 0.0% | 6.7% | 7.6% | 2.9% | | |
| Rare | 1.9% | 24.8% | 20.0% | 24.8% | | |
| Low tier locked in | 85.7% | 57.1% | 53.3% | 50.5% | | |
| Nothing accepted | 12.4% | 11.4% | 19.0% | 21.9% | | |
| Mean tries | 1.55 | 1.74 | 2.00 | 2.08 | | |

Every seed beats the base model with an interval clear of zero, so **the RFT gate passes**.

## Rounds

| Dive score | Round 1 | Round 2 | Round 3 | Round 2 minus round 1 (95% interval) |
|---|---|---|---|---|
| Seed 0 | 229.7 | 233.0 | 209.7 | +3.3 (-29.7 to +36.3) |
| Seed 1 | 181.0 | 212.0 | not run | +31.0 (-2.3 to +65.7) |
| Seed 2 | 186.0 | 193.7 | not run | +7.7 (-26.3 to +42.7) |
| Mean | 198.9 | 212.9 | | |

**The recipe is two rounds.**
It was fixed on seed 0, where round 3 did not improve on round 2.
Round 2's lead over round 1 on that seed is far inside the noise, but round 2 is also better on the other two seeds.

## Indirect accepts

The spec asks for an investigation when the share of validation accepts that came through a correction or a plural is more than double the base model's.
The base model now has none, so every such accept was read instead.
In the round-2 models there are three, all right: "Cyclones" for the fictional weapon "Cyclone" (85 points) and "Spiders" for "Spider" (10) in seed 0, and "Bones" for "Bone" (60) in seed 2.

**Spot check (spec section 12).** The spec samples 50 answers accepted indirectly from each round's training episodes, and fails the stage if more than 5 clearly name a different thing.
The samples were taken under the earlier rule that also accepted singulars of listed plurals, so nearly all of them are plural or singular matches.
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
