# Final model selection

Date: 2026-12-30.

**The final model is GRPO, seed 2, at step 275.**
It scores 298.7 out of 700 on validation, against 93.3 for the base model.
Its files, checksums and settings are in `configs/final_model.json`.

## Gates

Each gate is decided on the mean of three training seeds.
Validation has 105 prompts (15 dives), played greedily with up to 5 tries.

| Stage | Seed 0 | Seed 1 | Seed 2 | Mean | Standard deviation | Gain over base (95% interval) | Gate |
|---|---|---|---|---|---|---|---|
| Base | 93.3 | 93.3 | 93.3 | 93.3 | | | |
| RFT, 2 rounds | 233.0 | 212.0 | 193.7 | 212.9 | 19.7 | +119.6 (+93.7 to +145.6) | beats base: pass |
| GRPO | 295.7 | 283.3 | 298.7 | **292.6** | 8.1 | +199.2 (+171.6 to +226.6) | beats RFT: pass |

GRPO's gain over RFT is +79.7 (+59.2 to +101.3).
The intervals come from a paired bootstrap over prompts, after averaging each prompt over the seeds.

Counting only exact matches, RFT's mean is 209.4 and GRPO's is 291.2.

## Why seed 2

The spec picks the best model on validation, and seed 2 has the highest score.
The choice between seeds is close to a coin flip: seed 2 is 3.0 points above seed 0 (-41.0 to +46.3) and 15.3 above seed 1 (-34.3 to +64.7).
The recipe's expected score is better described by the mean, 292.6, than by the best seed.

## Limits

- **Optimism:** the checkpoint, the seed and the number of RFT rounds were all chosen on the same 105 validation prompts.
  The sealed test set gives the unbiased number.
- **Nothing accepted:** the final model gets no answer accepted on 17.1% of prompts, against 12.4% for the base model.
  It aims for rarer answers and misses more often.
- **Matching rules:** the simulator accepts a plural when the singular is listed ("Spiders" for "Spider"), as the real game does.
  It rejects a singular when only the plural is listed, unless it is at least 95 similar; how the real game treats that is not known.
- **Training rule:** GRPO was trained while plurals counted as misses, and was scored again after the rule changed (see `grpo.md`).
- **Tries:** 5 tries stand in for the game's 25-second window.

## Before the benchmark phase

Crawl the latest test dates again, because tiers seem to keep moving for about two weeks after a dive (see `README.md` in this folder).
