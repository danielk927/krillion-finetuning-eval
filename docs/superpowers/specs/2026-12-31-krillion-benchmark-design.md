# Krillion benchmark: design

Date: 2026-12-31.
Requested by the user: a benchmark that runs Opus 5.6, Astra 6.3, Gemini Neon and some smaller models on the test dives, next to the base Qwen and the fine-tuned Qwen.
Everything below is the builder's call unless marked as the user's.

## Goal

One command plays every configured model on the same prompts, under the same rules and scoring, and writes one leaderboard.
Adding a model means adding one line to `configs/benchmark.json`.

## What stays the same for every model

- **Prompts:** the 175 test prompts (25 dives, 2026-12-01 to 2026-12-25).
- **Message:** the exact text from `render_state`, as the user message of a fresh conversation for each try, with up to 5 tries.
- **Scoring:** the simulator in `src/krillion/game.py`. No LLM judge.
- **No help:** no web search, no tools, no personal instructions, and an empty working directory.
  A try in which a model used a tool is thrown away and asked again; if it happens three times the run stops.

## Models

The frontier models run through the user's own subscriptions (user's decision), using each company's command-line app.

| Company | Models |
|---|---|
| Anthropic (`claude`) | Opus 5.6, Sonnet 5.6, Haiku 5.5 |
| OpenAI (`codex`) | GPT-6.3 Astra, GPT-6.2 Sol, GPT-6 Luna |
| Google (`agy`) | Gemini 4 Neon and smaller Gemini models |
| Local (MLX) | base Qwen3.5-4B, fine-tuned Qwen3.5-4B (already run, see `results/test.md`) |

Reasoning effort is `medium` for every frontier model.

## Approaches considered

1. **Command-line apps, one process per try (chosen).** Uses the subscriptions and gives a fresh conversation each time. The apps add a short system prompt of their own, which cannot be removed completely.
2. **Paid APIs.** Cleaner, because there would be no app text, but it needs keys and costs money per call.
3. **Agents that play the whole benchmark in one conversation.** Fewest calls, but earlier prompts would influence later ones, and the message would differ from what Qwen sees.

## Results

- **Main number:** mean dive score out of 700, with a 95% bootstrap interval over prompts.
- **Comparison:** each model's difference from the fine-tuned Qwen, with a paired 95% interval.
- **Also shown:** score with exact matches only, share of prompts at 60 or more points, share with nothing accepted, mean tries, and median seconds per try.
- **One run per model.** Frontier models are sampled, so a rerun would give a slightly different score.
- Nothing about the fine-tuned model, the rules or the settings is changed because of these scores.

## Limits known in advance

- The fine-tuned Qwen practiced this game on 628 older prompts. The frontier models only get the rules in the message.
- Models may know something about December 2026 if their training data reaches that far.
- The real game allows 25 seconds per prompt. The simulator allows 5 tries instead, so slow models are not penalized.
