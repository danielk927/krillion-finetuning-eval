# Krillion Qwen Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an exactly scorable Krillion dataset and a real-rules game simulator, then fine-tune a small Qwen with RFT and GRPO on an M5 laptop, selecting the final model on validation only.

**Architecture:** A `krillion` Python package: data scrapers and builders write Parquet; a pure-Python simulator scores every submission; a backend-agnostic policy interface plays batched multi-try episodes; RFT and GRPO trainers run on MLX with LoRA and resume from checkpoints.

**Tech Stack:** Python 3.12, uv, MLX, mlx-lm (latest), pandas + pyarrow, rapidfuzz, requests + beautifulsoup4 + lxml, numpy, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-25-krillion-qwen-training-design.md` (read it before any task).

## Global Constraints

- Repo root `~/krillion-finetuning-eval`; package at `src/krillion/`; tests in `tests/`; CLI scripts in `scripts/`.
- `uv run ruff check .` and `uv run pytest -q` pass before every commit; push right after every commit (`git push`); commit messages have no co-author lines.
- `data/`, `runs/`, `.venv/` are gitignored; small metric summaries go in `results/` and are committed.
- Scraping: only `https://krillionanswersguide.com` pages and `/answer-data/` files, ≥ 1.0 s between requests, gzip cache under `data/raw/kag/`, never any `/api/` path, never krillion.io.
- Tier points: `krillion` 100, `deepcut` 85, `rare` 60, `schooler` 30, `tooclever` 15, `plankton` 10; nothing accepted = 0.
- K = 5 tries per prompt. Fuzzy correction: `rapidfuzz.fuzz.ratio >= 95` (raised from 90 after a failed spot check) on normalized text, only when the normalized submission has ≥ 6 characters.
- Splits: train ≤ 2026-11-15, val 2026-11-16..2026-11-30, test 2026-12-01..2026-12-25, live ≥ 2026-12-26.
- Test and live prompts are never loaded by training or validation code.
- No LLM judge anywhere. No training target that the model did not generate.
- Long jobs never call `caffeinate`; they checkpoint and resume.

## Review Focus

1. Raw model output with `<think>…</think>`, several lines, a leading `Answer:`, quotes, markdown bold or a trailing period should reduce to the bare answer (tests in Task 1).
2. Non-ASCII and apostrophe-heavy answers (`‘Ōma‘o`, `¡Ajúa!`, `'t Hoefijzer`, `São Tomé and Príncipe`) should match their plain-typed forms (`Omao`, `Ajua`, `t Hoefijzer`, `Sao Tome and Principe`) (tests in Task 1).
3. A crash or reboot mid-run should resume from the last checkpoint with the same step counter, optimizer state and RNG state, without repeating or skipping steps (tests in Task 9).
4. Short answers (< 6 characters) must never be fuzzy-corrected, and when two archive answers normalize to the same key the higher tier wins (tests in Task 2).
5. The same prompt text reappearing on different dates must be caught by the leakage filter, and `prompt_id` must stay unique (tests in Task 4).

---

### Task 1: Project scaffold, normalization and output cleaning

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `README.md` (short: purpose, setup with `uv sync`, link to spec), `src/krillion/__init__.py`, `src/krillion/text.py`
- Test: `tests/test_text.py`

**Interfaces:**
- Produces: `normalize(text: str) -> str`, `variants(norm: str) -> list[str]` (first element is `norm`; replaced on 2026-12-30 by `singulars(norm: str) -> list[str]`, see spec section 6), `clean_output(raw: str) -> str`.

- [ ] **Step 1: Scaffold.** `uv init`-style `pyproject.toml` with the Tech Stack deps (dev group: pytest, ruff), `src` layout, ruff line length 100. `.gitignore`: `data/`, `runs/`, `.venv/`, `__pycache__/`, `*.egg-info`. Run `uv sync`. Expected: environment builds.
- [ ] **Step 2: Write failing tests** in `tests/test_text.py`:
  - `normalize("The Beatles") == "beatles"`, `normalize("São Tomé and Príncipe") == "sao tome and principe"`, `normalize("‘Ōma‘o") == normalize("Omao")`, `normalize("¡Ajúa!") == "ajua"`, `normalize("'t Hoefijzer") == normalize("t Hoefijzer")`, `normalize("Rock & Roll") == "rock and roll"`, `normalize("  7  Up ") == "7 up"`.
  - `variants("geysers")` contains `"geyser"`; `variants("boxes")` contains `"box"`; `variants("cat")` contains `"cats"`.
  - `clean_output("<think>hmm</think>\n\nSelters")` == `"Selters"`; `clean_output("Answer: **Selters**.")` == `"Selters"`; `clean_output('"Selters"\nIt is German.')` == `"Selters"`; `clean_output("")` == `""`; `len(clean_output("x" * 400)) == 256`.
- [ ] **Step 3: Run** `uv run pytest tests/test_text.py -q`. Expected: FAIL (module missing).
- [ ] **Step 4: Implement `src/krillion/text.py`.** Approach: NFKD + drop combining marks, lowercase, `&` → ` and `, every non-alphanumeric character → space (this makes `‘Ōma‘o` → `oma o`, so also remove spaces adjacent to former apostrophes: map apostrophe-like characters `'’‘ʻ` to empty before the general punctuation pass), collapse spaces, strip one leading article `the|a|an`. `clean_output`: remove `<think>…</think>`, first non-empty line, strip `Answer:`/`Final answer:` prefix, strip `*_\`"'“”` wrappers and trailing `.!`, cap 256.
- [ ] **Step 5: Run** `uv run pytest -q && uv run ruff check .`. Expected: PASS, no lint errors.
- [ ] **Step 6: Commit and push** `feat: scaffold package with answer normalization and output cleaning`.

### Task 2: Game simulator and prompt rendering

**Files:**
- Create: `src/krillion/game.py`, `src/krillion/prompts.py`
- Test: `tests/test_game.py`

**Interfaces:**
- Consumes: Task 1 `normalize`, `variants`, `clean_output`.
- Produces:
  - `TIER_POINTS: dict[str, int]`, `K: int = 5`.
  - `AnswerSet.from_rows(rows: Iterable[tuple[str, str]])` (answer, tier); `AnswerSet.match(text: str) -> Match`, where `Match(kind: Literal["accept", "correction", "miss"], answer: str | None, tier: str | None, points: int, how: Literal["exact", "variant", "fuzzy", "none"])`.
  - `Episode(prompt_text: str, answers: AnswerSet, k: int = K)` with `submit(raw: str) -> str` (returns the feedback line), properties `done: bool`, `points: int`, `tries: list[Try]` where `Try(raw: str, cleaned: str, kind: str, feedback: str, matched: str | None, how: str)`, `tries_left: int`, `locked: Match | None`.
  - `prompts.render_state(prompt_text: str, tries: list[Try], tries_left: int) -> str` (the single user message).

- [ ] **Step 1: Write failing tests** (build a fixture `AnswerSet` from rows `("Selters","krillion"), ("Wellhead Brewery","deepcut"), ("7 Up","schooler"), ("Coke","plankton"), ("coke","rare"), ("Geyser","deepcut")`):
  - `match("selters")` → accept, 100, exact; `match("geysers")` → accept, variant; `match("Wellhed Brewery")` → correction to `"Wellhead Brewery"`, points 0; `match("Cokes")` → accept via variant at the higher tier (60, because `Coke`/`coke` collide and the higher tier wins); `match("Coak")` → miss (shorter than 6, no fuzzy); `match("Zzzyx Soda")` → miss.
  - Episode: submit `"Zzzyx Soda"` → feedback `'Try 1: "Zzzyx Soda" - no echo.'`, not done, tries_left 4; submit `"Wellhed Brewery"` → feedback `'Try 2: "Wellhed Brewery" - did you mean "Wellhead Brewery"? Submit it again to confirm, or try something else.'`; submit `"Wellhed Brewery"` again → done, points 85 (resubmitting the original confirms); a fresh episode where the confirm is the suggested spelling also locks 85.
  - Five misses → done, points 0, tries_left 0; a repeated miss still consumes a try; `submit` after done raises `ValueError`.
  - Accepted feedback reads `'Try N: "X" - accepted: Deep Cut (85 points).'` using display names One in a Krillion, Deep Cut, Rare, Schooler, Too Clever, Plankton.
  - `render_state` output contains the rules block, the line `Prompt: <text>`, each try's feedback line in order, and `Tries left: 4`; with no tries it contains `Tries left: 5` and no `Try 1` line.
- [ ] **Step 2: Run** `uv run pytest tests/test_game.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `game.py`.** Index: normalized key → (answer, tier, points), keeping the higher points on collision; fuzzy uses `rapidfuzz.process.extractOne(norm, keys, scorer=fuzz.ratio, score_cutoff=95)`. A correction stores the pending suggestion; the next submission accepts it if its normalized text equals the normalized original or the suggestion, otherwise it is matched normally.
- [ ] **Step 4: Implement `prompts.py`** with this exact rules text (spec section 6), followed by `Prompt: …`, the try lines, and `Tries left: N`, then `Your answer:`:

```text
You are playing Krillion. Each prompt asks you to name something.
Your answer only counts if it is in the game's answer list. Rarer accepted answers score more:
One in a Krillion 100, Deep Cut 85, Rare 60, Schooler 30, Too Clever 15, Plankton 10.
You get 5 tries per prompt. The first accepted answer locks in its points and ends the prompt, even if it is common.
An answer that is not in the list ("no echo") costs a try but no points. If nothing is accepted after 5 tries, you score 0.
Reply with only your answer.
```

- [ ] **Step 5: Run** `uv run pytest -q && uv run ruff check .`. Expected: PASS.
- [ ] **Step 6: Commit and push** `feat: add game simulator with retries, corrections and lock-in`.

### Task 3: Data collection and cross-check

**Files:**
- Create: `src/krillion/data/__init__.py`, `src/krillion/data/kag.py`, `src/krillion/data/wordanswer.py`, `src/krillion/data/build.py`, `scripts/build_dataset.py`
- Test: `tests/test_data.py`, fixtures in `tests/fixtures/` (tiny hand-made KAG JSON index + chunk, and one trimmed wordanswer HTML snippet with a truncated and a complete tier)

**Interfaces:**
- Produces: `data/prompts.parquet` (`prompt_id`, `date`, `dive`, `position`, `text`, `n_answers`, `source`), `data/answers.parquet` (`prompt_id`, `answer`, `tier`, `points`), `results/crosscheck.json`.
- `kag.parse_index(obj: dict) -> tuple[str, list[str]]` (prompt text, chunk URLs); `kag.parse_chunk(obj: dict) -> list[tuple[str, str, int]]`; `wordanswer.parse_prompt(html: str) -> tuple[dict, list[dict]]` (port of `~/Documents/krillion-model/src/scrape_archive.py::parse_prompt`); `build.crosscheck(kag_answers, wa_answers, kag_prompts, wa_prompts) -> dict`.

- [ ] **Step 1: Write failing tests**: parsers on fixtures return the expected rows; wordanswer marks the truncated tier; `crosscheck` on two toy sources with one tier disagreement out of 100 shared answers reports `answer_agreement == 0.99`, and reports prompt-text mismatches; `build` keeps wordanswer prompts only when dated before 2026-10-10 and complete; `prompt_id` values are unique and shaped `YYYY-MM-DD_pN`.
- [ ] **Step 2: Run** tests. Expected: FAIL.
- [ ] **Step 3: Implement.** KAG crawl: `/archive/` → dive pages `/answers/<date>/` → prompt pages (`/answers/<date>/pN-…/`) → `data-answer-data` attribute → index JSON → chunk JSONs. Cache every response gzip-compressed by URL path; sleep 1.0 s after each network request; retry 4 times with backoff on non-200. Wordanswer: read the cached HTML copied from `~/Documents/krillion-model/data/raw/` into `data/raw/wordanswer/` (copy step in the script; no network). Cross-check matches prompts by date, then by normalized-text similarity (`fuzz.token_set_ratio >= 90`), and compares tiers for every answer wordanswer lists.
- [ ] **Step 4: Run** `uv run pytest -q && uv run ruff check .`. Expected: PASS. Commit and push `feat: add KAG and wordanswer data builders with cross-check`.
- [ ] **Step 5 (controller runs):** `uv run python scripts/build_dataset.py` in the background (about 30 minutes of polite crawling). Expected: about 1,056 prompts; `results/crosscheck.json` with `answer_agreement >= 0.99`. If lower, investigate before Task 4 (spec section 5). Commit and push `results/crosscheck.json` with a one-line note in `results/README.md`.

### Task 4: Splits and leakage filter

**Files:**
- Create: `src/krillion/splits.py`, `scripts/make_splits.py`
- Test: `tests/test_splits.py`

**Interfaces:**
- Produces: `data/splits.json` (`{"train": [...], "val": [...], "test": [...], "live": [...], "dropped_leakage": [...]}`); `load_split(name: Literal["train", "val"]) -> tuple[pd.DataFrame, dict[str, AnswerSet]]` which raises `PermissionError` for `"test"` or `"live"`; `results/splits_summary.json`.

- [ ] **Step 1: Write failing tests**: date boundaries put 2026-11-15 in train, 2026-11-16 and 2026-11-30 in val, 2026-12-01 in test, 2026-12-26 in live; a train prompt with the same text as a test prompt on another date is dropped; a train prompt with answer-set Jaccard 0.6 to a val prompt is dropped and one at 0.4 is kept; val and test are never dropped; `load_split("test")` raises `PermissionError`.
- [ ] **Step 2: Run** tests. Expected: FAIL.
- [ ] **Step 3: Implement.** Wording: `fuzz.token_set_ratio(normalize(a), normalize(b)) >= 85`. Answers: Jaccard of normalized answer keys `>= 0.5`. The filter reads test prompts through a private helper inside `splits.py` only.
- [ ] **Step 4: Run** tests and lint. Expected: PASS. **Step 5 (controller runs):** `uv run python scripts/make_splits.py`; commit and push code plus `results/splits_summary.json` (counts per split, number dropped) as `feat: add date splits with leakage filter and sealed test`.

### Task 5: Metrics and paired bootstrap

**Files:**
- Create: `src/krillion/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `EpisodeRecord` (Task 6).
- Produces: `summarize(records: list[EpisodeRecord]) -> dict` with keys `dive_score` (7 × mean points), `mean_points`, `score_at_1`, `tier_dist`, `none_accepted_rate`, `mean_tries`, `low_tier_rate` (Plankton, Too Clever, Schooler), `correction_point_share`, `variant_accept_share`; `paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float, float]` (mean of b − a, 2.5%, 97.5%).

- [ ] **Step 1: Write failing tests** with hand-built records: three prompts scoring 100, 0, 85 → `mean_points == 61.67` (2 dp), `dive_score == 431.67`; `score_at_1` counts only points locked on try 1; `paired_bootstrap` of identical arrays returns `(0.0, 0.0, 0.0)`; of `b = a + 5` returns `(5.0, 5.0, 5.0)`.
- [ ] **Step 2: Run** tests. Expected: FAIL. **Step 3: Implement.** **Step 4: Run** tests and lint. Expected: PASS. **Step 5: Commit and push** `feat: add validation metrics and paired bootstrap`.

### Task 6: Policy interface, batched play and evaluation script

**Files:**
- Create: `src/krillion/policy.py`, `src/krillion/play.py`, `scripts/evaluate.py`
- Test: `tests/test_play.py`

**Interfaces:**
- Consumes: Tasks 2, 4, 5.
- Produces:
  - `class Policy(Protocol): def answer(self, states: list[str]) -> list[str]` (raw text per state).
  - `MLXPolicy(model: str, adapter: str | None = None, temp: float = 0.0, max_tokens: int = 32, seed: int = 0)`: chat template with `enable_thinking=False`, batched generation via `mlx_lm` batch generation, greedy when `temp == 0`.
  - `play(policy: Policy, prompts: pd.DataFrame, answer_sets: dict[str, AnswerSet], n_episodes: int = 1) -> list[EpisodeRecord]`, where `EpisodeRecord(prompt_id: str, episode: int, points: int, tries: list[Try], states: list[str])` and `states[i]` is the exact user message shown before try `i`. Each round batches the next state of every unfinished episode.
  - `scripts/evaluate.py --model M [--adapter A] --split val [--temp 0] --out runs/<name>/val.jsonl` writes records and prints `summarize`.

- [ ] **Step 1: Write failing tests** with a `ScriptedPolicy` that returns scripted answers per prompt: an episode that misses twice then hits a Rare answer records 3 tries, 60 points and 3 states whose last contains `Tries left: 3`; finished episodes are not sent to the policy again; `n_episodes=4` yields 4 independent records per prompt.
- [ ] **Step 2: Run** tests. Expected: FAIL. **Step 3: Implement** (MLXPolicy is not unit-tested; it is exercised in Task 7). **Step 4: Run** tests and lint. Expected: PASS. **Step 5: Commit and push** `feat: add policy interface, batched multi-try play and evaluate script`.

### Task 7: Stage 0 spike, baselines and base-model choice

**Files:**
- Create: `scripts/spike.py`, `results/stage0.md`

**Interfaces:**
- Consumes: Tasks 4-6.
- Produces: the chosen base model id written to `configs/base_model.txt`, and `results/stage0.md`.

- [ ] **Step 1: Implement `scripts/spike.py --model M`**: load with `mlx_lm.load`, generate one answer for a val state, attach LoRA (rank 16, scale 20, top 16 layers), run 5 forward+backward steps on a batch of 16 states with answer-only loss, print peak memory (`mx.get_peak_memory()`) and mean step seconds. Commit and push.
- [ ] **Step 2 (controller runs)** the spike for `mlx-community/Qwen3.5-4B-MLX-bf16`, `mlx-community/Qwen3.5-4B-MLX-8bit` and `mlx-community/Qwen3.5-9B-MLX-8bit`. Expected: each prints memory and step time, or a clear failure. If none trains, switch candidates to `mlx-community/Qwen3-4B-Instruct-2507-bf16` and note it.
- [ ] **Step 3 (controller runs)** `scripts/evaluate.py --split val --temp 0` for each candidate that trained.
- [ ] **Step 4: Decide** with the spec section 8 rule: 9B-8bit if its paired-bootstrap interval vs the best 4B is above zero and its step time is ≤ 2× the 4B's; otherwise 4B bf16 unless bf16 failed or was > 3× slower than 8-bit. Write numbers, intervals and the decision to `results/stage0.md`; write the id to `configs/base_model.txt`. Commit and push `results: stage 0 spike, baselines and base-model choice`.

### Task 8: Sampling and RFT

**Files:**
- Create: `src/krillion/rft.py`, `scripts/sample_episodes.py`, `scripts/rft_round.py`
- Test: `tests/test_rft.py`

**Interfaces:**
- Consumes: `play`, `EpisodeRecord`, `MLXPolicy`.
- Produces: `build_rft_examples(records: list[EpisodeRecord], min_points: int = 60, per_prompt: int = 3, seed: int = 0) -> list[dict]` with items `{"messages": [{"role": "user", "content": state}, {"role": "assistant", "content": target}]}`; `scripts/rft_round.py --round R --seed S` that samples 16 episodes per train prompt at temp 1.0 with the current policy, merges kept answers with earlier rounds, trains a LoRA from the base with `mlx_lm` (answer-only loss, prompt masking), and evaluates on val into `runs/rft_s{S}_r{R}/`.

- [ ] **Step 1: Write failing tests** with hand-built records:
  - an answer accepted at 85 on try 3 yields one first-try example (state with no history, target the answer) and one retry example per real miss-history state that does not already contain that answer;
  - answers under 60 points are never targets;
  - at most 3 distinct targets per prompt, highest points first;
  - a correction-accepted answer targets the database spelling; a variant-accepted answer targets the model's own cleaned text;
  - no target ever comes from a record the model did not produce (every target equals a `Try.cleaned` or `Try.matched` of that prompt's records).
- [ ] **Step 2: Run** tests. Expected: FAIL. **Step 3: Implement.** **Step 4: Run** tests and lint. Expected: PASS. **Step 5: Commit and push** `feat: add RFT example builder and round script`.
- [ ] **Step 6 (controller runs)** rounds 1-3 with seed 0, stopping when val `dive_score` does not improve; spot-check 50 correction/variant accepts per the spec section 12 criterion; record each round's `summarize` output and bootstrap interval vs base in `results/rft.md`. Gate: keep RFT only if it beats base. Commit and push results.

### Task 9: GRPO trainer

**Files:**
- Create: `src/krillion/grpo.py`, `scripts/grpo_train.py`
- Test: `tests/test_grpo.py`

**Interfaces:**
- Consumes: `play`, `EpisodeRecord`, `MLXPolicy`, RFT adapter (merged into weights with `mlx_lm` fuse).
- Produces: `group_advantages(rewards: np.ndarray) -> np.ndarray` (shape `[P, G]`, zero for groups with zero std, eps 1e-4); `episode_sequences(record: EpisodeRecord) -> list[tuple[str, str]]` (state, raw answer) for every try; `save_checkpoint(dir, step, adapter, opt_state, rng)` / `load_checkpoint(dir) -> (step, adapter, opt_state, rng)`; `scripts/grpo_train.py --init <fused RFT model> --seed S [--resume]`.

- [ ] **Step 1: Write failing tests**: `group_advantages([[1,0,0,1],[0.5,0.5,0.5,0.5]])` gives ±1 (to 1e-3) in row 0 and zeros in row 1; `episode_sequences` returns one pair per try in order; checkpoint round-trip restores the step, optimizer state and RNG so the next sampled batch equals the one an uninterrupted run would draw.
- [ ] **Step 2: Run** tests. Expected: FAIL.
- [ ] **Step 3: Implement** with spec section 10 values: 8 prompts × 8 episodes, temp 1.0 with no top-k/top-p, max_tokens 32, reward = points / 100, policy-gradient loss over all answer tokens of all tries weighted by the episode advantage, k3 KL to the reference (the fused RFT model with the new adapter disabled), β = 0.04, Adam lr 1e-6, one step per batch, vocabulary log-probs only at answer positions, micro-batches of 16 sequences. Every 25 steps: val eval (greedy) and checkpoint. Stop at 300 steps, after 3 evals without val improvement, or when mean distinct first-try answers per group over the last 25 steps is below 2. Log JSONL to `runs/grpo_s{S}/log.jsonl`.
- [ ] **Step 4: Run** tests and lint. Expected: PASS. **Step 5: Commit and push** `feat: add multi-try GRPO trainer with resumable checkpoints`.
- [ ] **Step 6 (controller runs)** GRPO seed 0 (optionally a 50-step lr 3e-6 comparison on val); record in `results/grpo.md`. Gate: keep GRPO only if its best val beats RFT. Commit and push.

### Task 10: Seeds, final selection and summary

**Files:**
- Create: `results/final_selection.md`; Modify: `README.md` (results so far, how to reproduce)

- [ ] **Step 1 (controller runs)** the chosen recipe with seeds 1 and 2 (RFT rounds as chosen in Task 8, then GRPO if it passed its gate).
- [ ] **Step 2:** Decide each gate on the 3-seed mean; report mean ± spread and paired-bootstrap intervals vs base on val; name the final model and freeze its config path in `configs/final_model.json`.
- [ ] **Step 3: Run** `uv run pytest -q && uv run ruff check .`. Expected: PASS. **Step 4: Commit and push** `results: final model selection on validation`.
