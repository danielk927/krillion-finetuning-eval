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
  The sealed test set gives the unbiased number.
- **Nothing accepted:** the final model gets no answer accepted on 16.2% of prompts, against 10.5% for the base model.
  It aims for rarer answers and misses more often.
- **Matching rules:** the simulator accepts plurals and singulars of listed answers, and differences in spacing, because the user reports that the real game does.
  The real game's exact limit for other typos is not known; the simulator only corrects them at 95 similarity or more.
- **Training rule:** GRPO was trained while plurals counted as misses, and was scored again after the rule changed (see `grpo.md`).
- **Tries:** 5 tries stand in for the game's 25-second window.

## Before the benchmark phase

Crawl the latest test dates again, because tiers seem to keep moving for about two weeks after a dive (see `README.md` in this folder).
