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
| Google (`agy`) | Gemini 4 Carbon, Gemini 4 Neon, Gemini Helium |
| Local (MLX) | base Qwen3.5-4B, fine-tuned Qwen3.5-4B (already run, see `results/test.md`) |

Reasoning effort is `medium` for every frontier model.

## Approaches considered

1. **Command-line apps, one process per try (chosen).** Uses the subscriptions and gives a fresh conversation each time. The apps add text of their own, which cannot be removed completely: a request is about 900 tokens with `claude`, 3,900 with `codex` and 11,000 with `agy`, of which under 200 are the game.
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

## How personal information and tools are kept out

- **`claude`:** `--safe-mode`, no tools, no MCP servers, and a one-line system prompt.
- **`codex`:** its own home folder in the run folder, which shares only the login through a link; tool features are switched off, and any call that still happens fails.
- **`agy`:** an agent without tools, inside the macOS sandbox, which hides the user's rules file and blocks writing to the user's chat history.

A tool or search event in the output of any app makes the harness throw that answer away.
