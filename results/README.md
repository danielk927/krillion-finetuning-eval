# Results

Small metric summaries, committed as each stage finishes.
Scraped data, model outputs and weights are never committed.

## `splits_summary.json`

Prompt and dive counts per split, written by `scripts/make_splits.py`.
The leakage filter removed 148 of 776 training prompts (146 by wording, 2 by answer overlap), leaving 628 train, 105 val and 175 test prompts.
