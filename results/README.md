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
The wordanswer.today pages were cached on 2026-12-16, so those tiers probably moved after that date.
The test dates were crawled again on 2026-12-31, and no answer or tier had changed since 2026-12-25.

## `rft.md`

Validation results for rejection-sampling fine-tuning, plus the spot check of answers that were not exact matches.
After two rounds, three seeds average 214.2 out of 700 (standard deviation 19.7), against 99.7 for the base model.

## `grpo.md`

Validation results for GRPO, which starts from the round-2 RFT adapter.
The three seeds average 293.9 out of 700 (standard deviation 11.4), against 214.2 for RFT and 99.7 for the base model.

## `final_selection.md`

The stage gates, the chosen model and its limits.
The model's files and checksums are in `configs/final_model.json`.

## `test.md`

The plan for the test set, written before it was opened, and the result: 270.4 for the final model, 96.6 for the base model.

## `benchmark.md`

Claude, GPT and Gemini models on the same test prompts, next to the base and the fine-tuned Qwen.
GPT-6.3 Astra (481.6) and Gemini Helium (476.0) are at the top; the fine-tuned Qwen scores 270.4.
