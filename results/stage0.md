# Stage 0: training spike, baselines and base-model choice

Date: 2026-12-29.
Hardware: Apple M5, 24 GB.
Software: mlx 0.33.0, mlx-lm 0.32.2.

**Decision: `mlx-community/Qwen3.5-4B-MLX-bf16`**, stored in `configs/base_model.txt`.

## Validation baselines

Greedy decoding, up to 5 tries, 105 validation prompts (15 dives).
The dive score is out of 700.
All scores here were measured again on 2026-12-30 with the current matching rules (correction cutoff 95, plurals, singulars and spacing differences accepted).
The base model was chosen on 2026-12-29 under looser rules, where the three models scored 99.7, 105.7 and 113.7; the decision is the same with either.

| Model | Dive score | Score on try 1 only (per prompt) | Nothing accepted | Low tier locked in | Mean tries |
|---|---|---|---|---|---|
| Qwen3.5-4B bf16 | 99.7 | 13.7 | 10.5% | 86.7% | 1.48 |
| Qwen3.5-4B 8-bit | 105.7 | 14.7 | 10.5% | 85.7% | 1.46 |
| Qwen3.5-9B 8-bit | 108.0 | 14.4 | 3.8% | 95.2% | 1.25 |

Paired bootstrap over prompts, in dive-score points, with 95% intervals:

| Comparison | Difference | Interval |
|---|---|---|
| 9B 8-bit minus 4B bf16 | +8.3 | -8.7 to +23.3 |
| 9B 8-bit minus 4B 8-bit | +2.3 | -15.0 to +18.0 |
| 4B 8-bit minus 4B bf16 | +6.0 | -1.3 to +15.3 |

All three models mostly give the most common answer, which locks in 10 points.
After a miss, the 4B usually repeats the same wrong answer.

## Training spike

LoRA rank 16, scale 20, top 16 layers.
One step is 16 first-try states in micro-batches of 4.

| Model | Peak memory | Seconds per step |
|---|---|---|
| Qwen3.5-4B bf16 | 13.3 GB | 5.6 |
| Qwen3.5-4B 8-bit | 9.4 GB | 5.9 |
| Qwen3.5-9B 8-bit | 15.3 GB | 18.9 |

Step times moved by about 15% between sessions (a later bf16 run took 6.5 s), far less than the gap to the 9B.

Loss and gradients were finite in every run, and both attention types received gradients.
Training needs MLX's built-in gradient for the linear-attention layers (MLX 0.32.4 or later), because mlx-lm's own kernel has none.

## Decision rule (spec section 8)

- The 9B is chosen only if its interval against the best 4B is above zero and its step takes at most about 2 times as long.
  Neither holds: against the best 4B (8-bit) the interval includes zero, and its step takes 3.4 times as long as the 4B in bf16.
  The interval against the bf16 version includes zero too.
- Between the 4B versions, bf16 is preferred unless it fails or is more than 3 times slower than 8-bit.
  It trains slightly faster, so bf16 is chosen.
  The 8-bit version's 6-point lead on validation is within noise.

## Headroom on the training prompts

The base model played 16 episodes on each of the 628 training prompts at temperature 1.0 (10,048 episodes), and once greedily.
The 16 episodes were played under an earlier version of the matching rules and then scored with the current one.

| Measure | Value |
|---|---|
| Greedy points per prompt | 12.9 |
| Mean points per episode | 17.2 |
| Mean best-of-16 points per prompt | 49.0 |
| Prompts where some episode scored 60 or more | 53.8% |
| Prompts where some episode scored 85 or more | 19.6% |
| Accepted answers in the 16 episodes that came through a correction or a spacing difference | 0.9% |

The base model often knows a high-scoring answer but does not lead with it, which is the gap RFT targets.
