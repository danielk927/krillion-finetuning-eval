# Stage 1: rejection-sampling fine-tuning (RFT)

Base model: `mlx-community/Qwen3.5-4B-MLX-bf16`.
Each round samples 16 episodes per training prompt at temperature 1.0, keeps up to 3 accepted answers worth 60+ points per prompt, and trains a fresh LoRA from the base model on the examples of all rounds so far.
Settings: rank 16, scale 20, top 16 layers, Adam at 1e-5, batch 16, 2 epochs.
Validation is greedy with up to 5 tries on 105 prompts, and the dive score is out of 700.

## Which matching rules these numbers use

All scores below use the current rules: an exact match, or a confirmed correction at 95 similarity or more.
Two stricter changes led here, each after a failed spot check:

- **2026-12-29:** the correction cutoff went from 90 to 95, and everything was rerun.
- **2026-12-30:** the rule that accepted any singular or plural form was removed, after GRPO seed 2 failed (see `grpo.md`).
  The RFT models were scored again but not retrained, because every RFT round passed its spot check.
  Between 1.9% and 2.8% of their training examples had been accepted through the plural rule.

Older scores are in this file's git history and should not be compared with these.

## Three seeds after two rounds

| | Base | Seed 0 | Seed 1 | Seed 2 | Mean | Standard deviation |
|---|---|---|---|---|---|---|
| Dive score | 93.3 | 227.3 | 212.0 | 191.7 | **210.3** | 17.9 |
| Gain over base (95% interval) | | +134.0 (+101.3 to +167.3) | +118.7 (+81.3 to +156.0) | +98.3 (+65.7 to +132.3) | +117.0 | 17.9 |
| Score on try 1 only (per prompt) | 12.8 | 26.2 | 24.1 | 22.4 | | |
| Deep Cut or better | 0.0% | 5.7% | 7.6% | 2.9% | | |
| Rare | 1.9% | 24.8% | 20.0% | 23.8% | | |
| Low tier locked in | 85.7% | 57.1% | 53.3% | 51.4% | | |
| Nothing accepted | 12.4% | 12.4% | 19.0% | 21.9% | | |
| Mean tries | 1.55 | 1.75 | 2.00 | 2.10 | | |

Every seed beats the base model with an interval clear of zero, so **the RFT gate passes**.

## Rounds

| Dive score | Round 1 | Round 2 | Round 3 | Round 2 minus round 1 (95% interval) |
|---|---|---|---|---|
| Seed 0 | 229.7 | 227.3 | 204.0 | -2.3 (-33.3 to +29.3) |
| Seed 1 | 177.0 | 212.0 | not run | +35.0 (+1.7 to +69.7) |
| Seed 2 | 184.0 | 191.7 | not run | +7.7 (-26.3 to +42.7) |
| Mean | 196.9 | 210.3 | | |

**The recipe is two rounds.**
It was fixed on seed 0 under the earlier rules, where round 2 scored 3.3 points above round 1.
Under the current rules round 1 is 2.3 points ahead on that seed, so following the original stopping rule again would give one round.
Two rounds were kept, because both gaps are far inside the noise and round 2 is better on the three-seed mean.

## Indirect accepts

The spec asks for an investigation when the share of validation accepts that came through a correction is more than double the base model's.
The base model now has none, so every such accept was read instead.
There is one: seed 2, round 2 wrote "Bones marrow", confirmed "Bone marrow", and got 30 points, which is right.

**Spot check (spec section 12).** The spec samples 50 answers accepted indirectly from each round's training episodes, and fails the stage if more than 5 clearly name a different thing.
The samples were taken under the earlier rules, so nearly all of them are plural matches.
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
