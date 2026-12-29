"""Build RFT examples from model answers accepted during sampled play."""

from collections import defaultdict
from collections.abc import Iterator
from random import Random

from krillion.records import EpisodeRecord
from krillion.text import normalize

_ACCEPT_ORDER = {"exact": 0, "variant": 1, "fuzzy": 2}


def _example(state: str, target: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": state},
            {"role": "assistant", "content": target},
        ]
    }


def rft_examples_by_prompt(
    records: list[EpisodeRecord],
    min_points: int = 60,
    per_prompt: int = 3,
    retries_per_target: int = 2,
    seed: int = 0,
) -> Iterator[tuple[str, list[dict]]]:
    """Yield the real first-try state and examples for each prompt with kept targets."""
    rng = Random(seed)
    by_prompt = defaultdict(list)
    for record in records:
        by_prompt[record.prompt_id].append(record)

    for _, episodes in sorted(by_prompt.items()):
        points = {}
        spellings = {}
        for record in episodes:
            if record.points < min_points or not record.tries:
                continue
            attempt = record.tries[-1]
            if attempt.kind != "accept" or attempt.matched is None:
                continue
            key = normalize(attempt.matched)
            target = attempt.matched if attempt.how == "fuzzy" else attempt.cleaned
            spelling = (_ACCEPT_ORDER[attempt.how], target)
            points[key] = max(record.points, points.get(key, 0))
            spellings[key] = min(spelling, spellings.get(key, spelling))

        kept = sorted(points, key=lambda key: (-points[key], key))[:per_prompt]
        if not kept:
            continue
        first_state = min(r.states[0] for r in episodes if r.states)
        histories = {}
        for record in episodes:
            tried = set()
            for attempt, state in zip(record.tries, record.states[1:]):
                if attempt.kind != "miss":
                    break
                tried.add(normalize(attempt.cleaned))
                histories.setdefault(state, set()).update(tried)

        examples = []
        for key in kept:
            target = spellings[key][1]
            normalized_target = normalize(target)
            eligible = sorted(
                state for state, tried in histories.items() if normalized_target not in tried
            )
            retries = rng.sample(eligible, min(len(eligible), retries_per_target))
            examples.append(_example(first_state, target))
            examples.extend(_example(state, target) for state in retries)
        yield first_state, examples


def build_rft_examples(
    records: list[EpisodeRecord],
    min_points: int = 60,
    per_prompt: int = 3,
    retries_per_target: int = 2,
    seed: int = 0,
) -> list[dict]:
    return [
        example
        for _, examples in rft_examples_by_prompt(
            records, min_points, per_prompt, retries_per_target, seed
        )
        for example in examples
    ]
