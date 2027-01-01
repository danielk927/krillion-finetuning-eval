# Final model selection

Date: 2026-12-30.

**The final model is GRPO, seed 2, at step 275.**
It scores 304.3 out of 700 on validation, against 99.7 for the base model.
Its files, checksums and settings are in `configs/final_model.json`.

## Gates

Each gate is decided on the mean of three training seeds.
Validation has 105 prompts (15 dives), played greedily with up to 5 tries.

| Stage | Seed 0 | Seed 1 | Seed 2 | Mean | Standard deviation | Gain over base (95% interval) | Gate |
|---|---|---|---|---|---|---|---|
| Base | 99.7 | 99.7 | 99.7 | 99.7 | | | |
| RFT, 2 rounds | 233.0 | 216.0 | 193.7 | 214.2 | 19.7 | +114.6 (+89.0 to +140.9) | beats base: pass |
| GRPO | 295.7 | 281.7 | 304.3 | **293.9** | 11.4 | +194.2 (+166.0 to +222.7) | beats RFT: pass |

GRPO's gain over RFT is +79.7 (+58.6 to +101.9).
The intervals come from a paired bootstrap over prompts, after averaging each prompt over the seeds.

Counting only exact matches, the base model scores 93.3, RFT's mean is 209.4 and GRPO's is 289.3.

## Why seed 2

The spec picks the best model on validation, and seed 2 has the highest score.
The choice between seeds is close to a coin flip: seed 2 is 8.7 points above seed 0 (-34.3 to +51.3) and 22.7 above seed 1 (-27.3 to +72.3).
The recipe's expected score is better described by the mean, 293.9, than by the best seed.

## Limits

- **Optimism:** the checkpoint, the seed and the number of RFT rounds were all chosen on the same 105 validation prompts.
  The test set gives the unbiased number, 270.4.
- **Nothing accepted:** the final model gets no answer accepted on 16.2% of prompts, against 10.5% for the base model.
  It aims for rarer answers and misses more often.
- **Matching rules:** the simulator accepts plurals and singulars of listed answers, and differences in spacing, because the user reports that the real game does.
  The real game's exact limit for other typos is not known; the simulator only corrects them at 95 similarity or more.
- **Training rule:** GRPO was trained while plurals counted as misses, and was scored again after the rule changed (see `grpo.md`).
- **Tries:** 5 tries stand in for the game's 25-second window.

## Blocking repeated answers (added 2027-01-01)

The model often resubmits an answer the game has just rejected: 43 of the final model's 241 validation tries.
With `--no-repeat`, `scripts/evaluate.py` replaces such an answer with the most common new one among 8 samples at temperature 1.0.
The weights are unchanged, and training does not use it.

| Validation | Without | With | Gain (95% interval) | Nothing accepted |
|---|---|---|---|---|
| Seed 0 | 295.7 | 296.0 | +0.3 (-15.0 to +14.0) | 10.5% to 9.5% |
| Seed 1 | 281.7 | 301.7 | +20.0 (+4.0 to +40.3) | 16.2% to 11.4% |
| Seed 2 (final model) | 304.3 | **319.0** | +14.7 (+4.0 to +28.7) | 16.2% to 11.4% |
| Mean | 293.9 | 305.6 | +11.7 (+5.2 to +19.2) | |

The final model is now played with it.
The idea came from reading validation misses, so these gains may be somewhat optimistic.
It has not been played on the test set: the results below and in `benchmark.md` are without it.

## Headroom left (measured 2027-01-01)

For each validation prompt, the final model wrote 16 first answers at temperature 1.0, and the answer key picked the best one.
This cannot be done in play; it separates choosing badly from not knowing.

| Validation | Final model, 5 tries | Best of 16 first answers |
|---|---|---|
| Dive score | 304.3 | 412.0 |
| 60 points or more | 53.3% | 80.0% |
| Nothing accepted | 16.2% | 14.3% |

## Test result

On the test set the final model scores 270.4, against 96.6 for the base model (see `test.md`).
