# Krillion Qwen training: design

Date: 2026-12-25.
Status: approved direction; this document covers the training phase only.

## 1. Intent

Fine-tune a small Qwen model locally on an Apple M5 laptop (24 GB) so it plays Krillion as well as possible.
The project is meant to stand up as ML research work, so the training and evaluation must be honest and hard to poke holes in.
A later phase will build a Krillion benchmark comparing frontier models, the fine-tuned Qwen and the base Qwen.
Everything in this phase is designed so that the later benchmark can reuse it unchanged.

This redoes an earlier attempt (run through Qualia, in `~/Documents/krillion-model`) whose flaws were:

- most test answers could not be checked against the database, so an LLM judge guessed, and that judge was lenient and also a contestant;
- training and validation prompts came from early months with small answer sets, while test prompts were recent and broad;
- only 26 test prompts could be scored exactly, too few to detect the effects that mattered;
- each prompt allowed one answer, which is not how the real game works;
- SFT on archived rare answers taught the model to invent obscure-sounding answers.

## 2. Scope

**Goals (this phase)**

- Build a complete, exactly scorable dataset of past Krillion prompts and answer sets.
- Build a game simulator that follows the real game's rules.
- Train Qwen with rejection-sampling fine-tuning (RFT), then GRPO, inside that simulator.
- Select the final model using a validation set that looks like the future test set.

**Non-goals (this phase)**

- Evaluating frontier models.
- Building the benchmark harness for frontier models.
- Running anything on the test split or the live split.
- The final writeup.

**Anti-goals (failure even if it "works")**

- Any use of an LLM judge for validity or rarity.
- Any training signal derived from test or live prompts.
- Training on answers the model did not generate itself (the cause of the earlier SFT failure).
- A model whose gains come from exploiting quirks of our matcher that the real game would not reward.

## 3. Constraints

- Hardware: Apple M5, 24 GB unified memory, MLX.
- The laptop is allowed to sleep with the lid closed, so long jobs must survive suspension and must checkpoint so they can resume after a crash or reboot.
- Do not prevent sleep (no `caffeinate`).
- Scraping: respect robots.txt, about one request per second, cache everything locally.
- Never call the official game's `/api/` (disallowed by its robots.txt) and never submit answers to the live game.
- Scraped data is never committed; the public repo contains only the code that rebuilds it.
- Commit and push to `github.com/danielk927/krillion-finetuning-eval` after each meaningful step, with lint and tests passing.

## 4. How the real game works

These facts come from krillion.io's own client code and FAQ, read on 2026-12-25.

- A Daily Dive has 7 prompts, played one at a time.
- Each prompt shows a 3-second preview, then a 25-second answer window (`PREVIEW_MS = 3000`, `ANSWER_MS = 25000`).
- The player types an answer and submits it (maximum length 256 characters).
- If the answer is in the prompt's curated answer set, it is accepted, its tier's points are locked in and the prompt ends.
- If the answer is a near-miss spelling, the game shows a correction ("X → Y, submit again to confirm, or edit"), and resubmitting confirms Y.
- Otherwise the game replies `"X": no echo. try again` and the player may keep guessing until time runs out.
- If time runs out with nothing accepted, the prompt scores 0.
- Tier points: One in a Krillion 100, Deep Cut 85, Rare 60, Schooler 30, Too Clever 15, Plankton 10.
- A dive scores 0 to 700.
- The game's autocorrect also checks aliases, which the fan archives do not publish.
- The game also has a "Check your spelling." reply and server-side rejection reasons whose triggers are unknown; the simulator does not model them.

The consequence for strategy: a miss costs only time, but an accepted common answer locks in low points.
A good player tries rare-but-plausible answers first and falls back to safer ones as time runs out.

## 5. Data

**Sources**

| Source | Dates | What it provides |
|---|---|---|
| krillionanswersguide.com | 2026-10-10 to 2026-12-25 (77 dives) | Complete answer lists with tiers, as static JSON files (`/answer-data/<date>/<version>/pN.json` plus chunk files). robots.txt allows these paths. |
| wordanswer.today | 2026-07-16 to 2026-12-16 | Complete lists only for smaller prompts; larger tier lists are cut off at 500 entries. The raw HTML is already cached in `~/Documents/krillion-model/data/raw`. |

- For dates from Oct 10 onward, krillionanswersguide.com is the source of truth.
- For dates before Oct 10, use wordanswer.today prompts whose tier lists are all complete (517 of 602), and drop the rest.
- Expected total: about 1,056 prompts with complete answer sets.

**Cross-check**

- The two sources overlap from Oct 10 to Dec 16 (about 476 prompts).
- Match prompts by date and position, and confirm the prompt text matches.
- For every answer wordanswer.today lists, check that krillionanswersguide.com has it with the same tier.
- Target: at least 99% agreement on answers and tiers.
- If agreement is lower, stop and investigate before any training, because the overlap period also supplies the older training data.

**Schema**

- `prompts`: `prompt_id` (`YYYY-MM-DD_pN`), `date`, `dive`, `position`, `text`, `n_answers`, `source`.
- `answers`: `prompt_id`, `answer`, `tier`, `points`.
- Stored as Parquet under `data/` (gitignored).

## 6. Game simulator

The simulator is the single source of truth for scoring, used for training rewards, validation and the later benchmark.

**Rules**

- Each prompt allows up to K = 5 submissions, a stand-in for the 25-second window (approved by the user).
- Every submission consumes one try, including a correction confirmation and a repeat of an earlier miss.
- The first accepted answer locks in its tier's points and ends the prompt.
- If no answer is accepted after K tries, the prompt scores 0.

**Matching**, applied to each submission in this order:

1. Clean the raw model output identically for every model: take the first non-empty line, strip wrapping quotes and markdown, strip trailing punctuation, cap at 256 characters.
2. Normalize: Unicode accent folding, lowercase, punctuation to spaces, collapse whitespace, drop a leading "the", "a" or "an".
3. Exact match against the normalized answer set: accept.
4. Singular/plural variant ("Spiders" for "Spider", "King" for "Kings", last word only) or a difference in spacing only ("KitKat" for "Kit Kat"): accept. The plural rule was removed for part of 2026-12-30 after a failed spot check (section 12) and restored when the user reported that the real game accepts both directions.
5. Fuzzy match (character similarity ≥ 95, raised from 90 on 2026-12-29 after a failed spot-check (section 12), answers of 6+ characters): return a correction to the best match, without accepting. A wider limit of one or two letters was tried on saved games on 2026-12-30 and rejected, because it turned real but unlisted answers into listed ones ("Javanese" into "Japanese", "Volleyball" into "Jollyball").
6. Otherwise: miss ("no echo").

After a correction, resubmitting either the suggested answer or the original text confirms the suggestion and accepts it.
If several answers normalize to the same key, the highest tier wins.

**What the model sees on each try**

- A single user message, with no system prompt, containing:
  - the rules, stated accurately: the tiers and their points, K tries, that the first accepted answer locks in, and "reply with only your answer";
  - the prompt text;
  - the history of this prompt's tries with their feedback (for example, `Try 1: "X" - no echo.` or `Try 2: "Wellhed Brewery" - did you mean "Wellhead Brewery"? Submit it again to confirm, or try something else.`);
  - the number of tries left.
- Each try is one fresh chat completion built from that state, so every backend (local Qwen now, frontier apps later) sees exactly the same text.
- There is no system prompt because the frontier apps used later (Claude Code, Codex) may add or keep their own system prompts; a user message is the one channel every backend carries unchanged, so the format Qwen is trained on is the format it is benchmarked on.

**Tests**

- Unit tests cover each rule, built from real answers: a listed answer scores its tier, a typo gets a correction, confirming the correction accepts it, an invented answer gets "no echo", five misses score 0, and a repeated miss consumes a try.

## 7. Splits

Splits are by date, which mirrors real use: learn from past dives, play future ones.

| Split | Dates | Prompts (approx.) | Use |
|---|---|---|---|
| train | 2026-07-16 to 2026-11-15 | ~776 before filtering | RFT and GRPO |
| val | 2026-11-16 to 2026-11-30 | 105 (15 dives) | every decision: checkpoints, stage gates, hyperparameters |
| test | 2026-12-01 to 2026-12-25 | 175 (25 dives) | sealed until the benchmark phase |
| live | 2026-12-26 onward | grows daily | later; dives no model has seen |

- Validation is the two weeks right before the test, so it has the same kind of recent, broad prompts.
- Leakage filter: drop any training prompt that nearly duplicates a val or test prompt, either by wording (token-set similarity ≥ 85) or by answer set (Jaccard ≥ 0.5). Val and test prompts are never dropped. Report how many were removed.
- The test seal is enforced in code: this phase's loaders refuse to return test or live prompts, and a test checks that.

## 8. Base model

- Candidates: **Qwen3.5-4B** (4.7B parameters) and **Qwen3.5-9B** (9.7B parameters), both released 2026-02 with the same architecture (32 layers, 24 linear-attention and 8 full-attention; 248k vocabulary).
- Both were released before Krillion launched on 2026-07-16, so neither can have memorized any answer set.
- Thinking mode off (direct answers), matching the 25-second game and keeping generation cheap.
- Selection (decided by the user: test both, pick by data): stage 0 plays the validation dives with both base models and runs the training spike on both.
  - Use 9B at 8-bit (about 10 GB) if it scores clearly higher on validation (paired bootstrap interval above zero) and its training step is at most about 2× slower than 4B's.
  - Otherwise use 4B, preferring bf16 (about 9 GB) and falling back to 8-bit only if bf16 training does not fit or is more than 3× slower than 8-bit.
  - Record both models' numbers and the choice in the repo.
- The chosen model is "base Qwen" for the later benchmark.
- Fallback model: if MLX cannot train Qwen3.5's linear-attention layers, use Qwen3-4B-Instruct-2507, which trained fine in the earlier attempt.

## 9. Approaches considered

All approaches use LoRA, because full fine-tuning of a 4B model needs roughly 50 GB once gradients and optimizer state are counted.
The choice is about what the model learns from.

| Approach | Verdict |
|---|---|
| SFT on archived rare answers | Rejected. The earlier attempt lowered validation points from 20.4 to about 15 and raised invalid answers from 49% to 63-68%. Training on facts the model does not know teaches it to make things up. |
| Distillation from a frontier model | Rejected. Same failure mode, and it copies the opponent. |
| DPO on answer pairs | Viable, but offline and awkward for multi-try episodes. |
| GRPO alone | Tried earlier: a small, non-significant gain, and answer diversity collapsed to 2-3 distinct answers per group. |
| **RFT, then GRPO, inside the simulator** | **Chosen.** |

Why the chosen approach should work: in the earlier attempt, the 4B model's best answer out of 16 samples averaged about 48 points per prompt, while its first answer averaged about 21.
The model often knows a high-scoring answer but does not say it first.
RFT teaches it to lead with good answers it already knows, and it never trains on an answer the model did not produce.
GRPO then optimizes the real game score, including the retry strategy, starting from a stronger policy than the base model.

## 10. Training pipeline

**Stage 0: spike and baseline**

- Spike: load each candidate in `mlx-lm` with thinking off, generate, and run a LoRA forward and backward pass. Measure peak memory and step time in bf16 and 8-bit. Gate: training works in at least one precision; otherwise switch to the fallback model.
- Baseline: play all validation dives with both candidate base models (greedy decoding), then choose the base model (section 8).
- Headroom and RFT data: play 16 episodes per training prompt at temperature 1.0. Report the best-of-16 episode score next to the greedy score.

**Stage 1: RFT (expert iteration)**

- From the sampled episodes, collect accepted answers worth at least 60 points (Rare or better).
- Keep up to 3 distinct such answers per prompt, highest points first, so the model does not collapse onto one answer.
- First-try examples: the state with no history, targeting a kept answer.
- Retry examples: states taken from sampled episodes after real misses, targeting a kept answer not already tried in that history.
- Target spelling: if the simulator accepted the answer directly (exact or plural variant), the target is the model's own text; if it was accepted through a correction, the target is the database spelling the model confirmed. The model produced the answer in both cases; the second just teaches it to spell an answer it already knows, saving the try a confirmation costs.
- Loss on answer tokens only.
- Repeat for up to 3 rounds: resample with the newest policy, merge the kept answers with earlier rounds, retrain from the base model.
- Stop when validation stops improving.
- Gate: keep RFT only if its validation dive score beats the base model's.

**Stage 2: GRPO**

- Start from the best RFT model, merged into the weights; train a fresh LoRA on top; the reference model for the KL penalty is the merged RFT model with the new adapter off.
- Each step: 8 training prompts × 8 episodes, up to 5 tries each, sampled at temperature 1.0 with no top-k or top-p truncation, so the log-probabilities match the sampling distribution.
- Reward: the episode's points divided by 100 (0 if nothing was accepted). No other shaping. Generation is capped at 32 tokens, and truncated output simply counts as whatever the simulator makes of it.
- Advantage: the reward minus the group mean, divided by the group standard deviation; groups with no variation are skipped.
- Loss: policy gradient over every generated token of every try in the episode, plus a KL penalty (k3 estimator, β = 0.04) against the reference.
- One optimizer step per batch.
- Learning rate: 1e-6 by default (stable in the earlier attempt); if time allows, a 50-step comparison with 3e-6 on validation.
- Memory: compute vocabulary log-probabilities only at answer-token positions, and accumulate gradients over micro-batches (both needed in the earlier attempt).
- Validation and checkpoints every 25 steps; the run is resumable from its last checkpoint.
- Stop at 300 steps, at a validation plateau, or when diversity collapses (on average fewer than 2 distinct first-try answers per group over 25 steps).
- Gate: keep GRPO only if its best validation dive score beats RFT's.

**Stage 3: selection**

- The final model is the best of base, RFT and GRPO on validation.
- Freeze its config and adapter; the benchmark phase evaluates it on test and live.

## 11. Validation metrics and decision rules

- Primary: mean dive score (0 to 700) over the 15 validation dives, with greedy decoding and K = 5.
- Secondary:
  - score using only the first try;
  - tier distribution of locked-in answers;
  - rate of prompts where nothing was accepted;
  - mean tries used;
  - rate of locking in a low tier (Plankton, Too Clever or Schooler);
  - share of points that came through a correction.
- Stage comparisons report paired bootstrap 95% confidence intervals over validation prompts.
- Gates use the point estimate; the interval is reported so a gain inside the noise is described as such.
- Training noise: exploratory decisions (RFT rounds, learning rate, checkpoints) use seed 0. The chosen recipe is then rerun with seeds 1 and 2, every stage gate is decided on the mean across the 3 seeds, and the spread across seeds is reported.

## 12. Guardrails

- The test and live splits stay sealed in code during this phase.
- No LLM judge anywhere.
- Every training target is an answer the model generated and the simulator accepted.
- Reward-hacking watch: track the share of accepted answers that came through a correction or a plural variant. If it more than doubles relative to the base model, investigate before continuing.
- Spot-check per stage, with a fixed criterion: sample 50 answers accepted through a correction or variant, and count one as bad if the model's text clearly names a different thing than the database answer it matched. If more than 5 of 50 are bad, raise the fuzzy threshold, rescore, and rerun the stage.
- The pipeline runs without pausing for the user. A hard stop (cross-check below 99%, a reward-hacking flag, a failed spot-check) is investigated and fixed by the builder, and reported at the next milestone with what was found and changed.

## 13. Engineering

- Repo: `~/krillion-finetuning-eval`, pushed to `github.com/danielk927/krillion-finetuning-eval` (public).
- Python 3.12, environment managed with `uv`, MLX and `mlx-lm`.
- Layout: a `krillion` package under `src/` (data, simulator, splits, policy, RFT, GRPO, evaluation, statistics), thin CLI scripts, `tests/`, `configs/`, `docs/`.
- `data/`, `runs/` (adapters, checkpoints, raw logs) and caches are gitignored. Small metric summaries are committed.
- Lint (`ruff`) and tests (`pytest`) pass before every commit. Commits are pushed immediately. Commit messages carry no co-author lines.
- Logs are JSONL, one line per step or evaluation.
- The simulator and prompt format sit behind a backend-agnostic "policy" interface (state in, answer text out), so the benchmark phase can plug in other models.
- Code and cached data from the earlier attempt may be reused where sound: the wordanswer.today HTML cache, answer normalization, and the MLX GRPO memory techniques.

## 14. Decisions and their owners

**Decided by the user**

- Fine-tune a small Qwen locally; benchmark frontier models later, on the user's own subscriptions.
- Score only against the database of past answers, with no LLM judge.
- Make training and evaluation as close to the real game as possible.
- Up to 5 tries per prompt as the stand-in for 25 seconds.
- Three-way split (train, validation, test), plus a later live test.
- RFT followed by GRPO, with LoRA.

**Calls made in this document** (open to correction)

- Base model selection rule between Qwen3.5-4B and 9B (the user chose "test both, pick by data"; the thresholds are mine).
- Greedy decoding for validation decisions.
- Validation dates (Nov 16 to 30) and test dates (Dec 1 to 25).
- Leakage thresholds (wording ≥ 85, answer-set Jaccard ≥ 0.5).
- RFT keeps answers worth 60+ points, up to 3 per prompt.
- GRPO hyperparameters and stopping rules above.
- A correction confirmation costs a try.
- Rules and state go in one user message, with no system prompt.
- RFT targets use the database spelling only when the answer was accepted through a correction.
- Seed 0 for exploration, then 3 seeds for the chosen recipe, with gates on the seed mean.
- The pipeline runs without pausing; hard stops are handled by the builder and reported.
- If RFT fails its gate, GRPO starts from the base model instead.

**Left to the builder**

- LoRA rank, scale and target layers (starting point: rank 16, scale 20, top 16 layers, as in the earlier attempt, so the 1e-6 learning rate carries over).
- Cross-check prompt matching (by text, not only by position).
- Batch and micro-batch sizes, and RFT epochs.
- File names, CLI shape and logging details.

## 15. Risks and fallbacks

- MLX may not support training through Qwen3.5's linear-attention layers: the stage 0 spike tests this first, and the fallback is Qwen3-4B-Instruct-2507.
- The two data sources may disagree: the cross-check runs before any training.
- GRPO may collapse answer diversity again: monitored, with an early stop; RFT remains as the fallback result.
- Validation has only 105 prompts, so small differences are noisy: confidence intervals are reported, and the sealed test set gives the final, unbiased number.
- Our matcher lacks the game's alias lists, so some answers the real game accepts count as misses here; this affects every model equally and costs a try rather than the prompt.
