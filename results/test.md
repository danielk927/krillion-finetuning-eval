# Test set result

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
