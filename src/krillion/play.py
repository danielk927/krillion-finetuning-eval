"""Batched multi-try play: each round sends the next state of every unfinished episode."""

from collections.abc import Callable

import pandas as pd

from krillion.game import AnswerSet, Episode
from krillion.policy import Policy
from krillion.prompts import render_state
from krillion.records import EpisodeRecord


def play(
    policy: Policy,
    prompts: pd.DataFrame,
    answer_sets: dict[str, AnswerSet],
    n_episodes: int = 1,
    log: Callable[[str], None] | None = None,
) -> list[EpisodeRecord]:
    """Play every prompt n_episodes times. Records are ordered by prompt, then episode."""
    runs = [
        (prompt_id, n, Episode(text, answer_sets[prompt_id]), [])
        for prompt_id, text in zip(prompts["prompt_id"], prompts["text"], strict=True)
        for n in range(n_episodes)
    ]
    live = runs
    round_no = 0
    while live:
        round_no += 1
        if log:
            log(f"round {round_no}: {len(live)} states")
        batch = []
        for _, _, episode, states in live:
            states.append(render_state(episode.prompt_text, episode.tries, episode.tries_left))
            batch.append(states[-1])
        for (_, _, episode, _), answer in zip(live, policy.answer(batch), strict=True):
            episode.submit(answer)
        live = [run for run in live if not run[2].done]
    return [
        EpisodeRecord(prompt_id, n, episode.points, episode.tries, states)
        for prompt_id, n, episode, states in runs
    ]
