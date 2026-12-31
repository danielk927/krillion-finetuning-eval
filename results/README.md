# Results

Small metric summaries, committed as each stage finishes.
Scraped data, model outputs and weights are never committed.

## `splits_summary.json`

Prompt and dive counts per split, written by `scripts/make_splits.py`.
The leakage filter removed 148 of 776 training prompts (146 by wording, 2 by answer overlap), leaving 628 train, 105 val and 175 test prompts.

## `crosscheck.json`

Answer and tier agreement between the two data sources on the 67 dives they share, written by `scripts/build_dataset.py`.
Overall agreement is 98.75%, below the 99% target, so it was investigated before any training.
Every train and val answer in the overlap agrees (100%), and every mismatch falls between 2026-12-03 and 2026-12-16, inside the sealed test split.
The wordanswer.today pages were cached on 2026-12-16, so the likely cause is that tiers keep moving for about two weeks after a dive.
Before the benchmark phase, the latest test dates should be crawled again, because they were also read within days of being played.

## `rft.md`

Validation results for rejection-sampling fine-tuning, plus the spot check of answers that were not exact matches.
After two rounds, three seeds average 210.3 out of 700 (standard deviation 17.9), against 93.3 for the base model.

## `grpo.md`

Validation results for GRPO, which starts from the round-2 RFT adapter.
The three seeds average 292.6 out of 700 (standard deviation 8.1), against 210.3 for RFT and 93.3 for the base model.

## `final_selection.md`

The stage gates, the chosen model and its limits.
The model's files and checksums are in `configs/final_model.json`.
