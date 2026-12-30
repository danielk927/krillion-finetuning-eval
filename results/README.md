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

Superseded, rerun in progress: see the note at the top of the file.

Validation results for rejection-sampling fine-tuning, plus the spot check of answers accepted through a correction or plural variant.
Seed 0 scores 201.3, 230.3 and 222.3 after rounds 1 to 3, out of 700, against 99.7 for the base model.

## `grpo.md`

Superseded, rerun in progress: see the note at the top of the file.

Validation results for GRPO, which starts from the best RFT round.
Out of 700, seed 0 scores 286.3 against 230.3 for RFT, and seed 1 scores 257.7 against 212.3; the base model scores 99.7.
