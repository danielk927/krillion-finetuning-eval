# Test set result

**The final model scores 270.4 out of 700 on the 25 test dives, against 96.6 for the base model.**
The gain is +173.8 (95% interval +142.2 to +205.4), and the final model scores higher on all 25 dives.
Both models were run once, on 2026-12-31, after the plan below was committed (`5c801d8`).

| | Base | Final model |
|---|---|---|
| Dive score (95% interval) | 96.6 (83.8 to 110.6) | **270.4** (240.8 to 300.2) |
| Dive score, exact matches only | 95.4 | 266.8 |
| Validation dive score, for comparison | 99.7 | 304.3 |
| Lowest and highest dive | 40 and 185 | 150 and 380 |
| Score on try 1 only (per prompt) | 11.7 | 23.3 |
| Deep Cut or better | 0.6% | 11.4% |
| Rare | 2.9% | 34.9% |
| Low tier locked in | 82.9% | 30.9% |
| Nothing accepted | 13.7% | 22.9% |
| Mean tries | 1.73 | 2.42 |

- **Lower than on validation:** 270.4 against 304.3.
  Some drop was expected, because the checkpoint and the seed were chosen on validation; the rest may be chance or harder prompts.
- **More misses:** the final model gets nothing accepted on 22.9% of prompts, against 13.7% for the base model.
  Neither model gave a One in a Krillion answer.
- **Indirect accepts:** the base model has one, "Gumdrop" for "Gumdrops" (30 points).
  The final model has two, "Bonnets" for "Bonnet" (30) and "Fisherman" for the game "Fisher Man" (60).
- **Answer data:** the crawl of 2026-12-31 returned the same test answers and tiers as the one of 2026-12-25, for every date.
  So the plan's reason for crawling again (tiers that keep moving) was not confirmed for this site.
  Either its tiers had settled or it does not update old dives; the real game's current tiers may differ.
- **One recipe, one seed:** this is the chosen model only.
  The other two seeds and the RFT models were not run on the test set.

## Plan, written before the test set was opened (2026-12-31)

- **Prompts:** the 175 test prompts (25 dives, 2026-12-01 to 2026-12-25), as listed in `splits.json` before any training.
- **Answers:** crawled again on 2026-12-31, because tiers seem to keep moving for about two weeks after a dive.
- **Models:** the final model in `configs/final_model.json` (GRPO seed 2, step 275) and the base model it started from.
- **Play:** one greedy run each with up to 5 tries, under the matching rules at commit `eb01bfb`, the same as on validation.
- **Main result:** the final model's mean dive score, and its gain over the base model with a 95% interval from the paired bootstrap over prompts used on validation.
- **Also reported:** the score with exact matches only, the share of prompts with nothing accepted, and every indirect accept.
- **No decisions:** nothing is chosen or changed because of these scores.
- **Known gap:** on 2026-12-31 the dives from 2026-12-18 on are less than two weeks old, so their tiers may still move.
  The models never see tiers before an answer is accepted, so their saved answers can be scored again later without another run.
