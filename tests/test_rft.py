from krillion.game import AnswerSet, Episode, Try
from krillion.metrics import summarize
from krillion.records import EpisodeRecord
from krillion.rft import build_rft_examples


def miss(text):
    return Try(text, text, "miss", f"No echo for {text}", None, "none")


def accept(cleaned, matched, how="exact"):
    return Try(f"Answer: {cleaned}", cleaned, "accept", "Accepted", matched, how)


def record(prompt, *tries, points=85):
    states = [
        f"{prompt} with history " + ", ".join(t.cleaned for t in tries[:i])
        for i in range(len(tries))
    ]
    return EpisodeRecord(prompt, 0, points, list(tries), states)


def example(state, target):
    return {
        "messages": [
            {"role": "user", "content": state},
            {"role": "assistant", "content": target},
        ]
    }


def targets(examples):
    return [e["messages"][1]["content"] for e in examples]


def test_first_try_and_real_miss_history_from_try_three_accept():
    r = record("p", miss("Red"), miss("Blue"), accept("Green", "Green"))
    actual = build_rft_examples([r])
    assert actual[0] == example(r.states[0], "Green")
    assert len(actual) == 3
    assert all(example(state, "Green") in actual for state in r.states[1:])


def test_selects_top_distinct_accepted_answers_with_fixed_ties():
    records = [
        record("p", accept("Too common", "Too common"), points=30),
        record("p", accept("Rare", "Rare"), points=60),
        record("p", accept("Zulu", "Zulu"), points=85),
        record("p", accept("Alpha", "Alpha"), points=85),
        record("p", accept("Top", "Top"), points=100),
        record("p", accept("Tóp", "TÓP"), points=100),
        record("p", miss("Invented answer"), points=0),
        record("q", accept("Just rare", "Just rare"), points=60),
    ]
    actual = build_rft_examples(records)
    assert actual == build_rft_examples(records[::-1])
    assert targets(actual) == ["Top", "Alpha", "Zulu", "Just rare"]
    assert targets(build_rft_examples(records, min_points=85, per_prompt=1)) == ["Top"]


def test_target_spelling_precedence_and_provenance_per_prompt():
    correction = Try("Bannana", "Bannana", "correction", "Did you mean Banana?", "Banana", "fuzzy")
    records = [
        record("fuzzy", correction, accept("Bannana", "Banana", "fuzzy")),
        record("variant", accept("Pears", "Pear", "variant")),
        record(
            "variant",
            correction,
            accept("Pera", "Pear", "fuzzy"),
        ),
        record("exact", accept("Pears", "Pear", "variant")),
        record("exact", accept("PEAR", "Pear")),
        record("miss", correction, miss("Different"), points=0),
    ]
    actual = build_rft_examples(records)
    assert targets(actual) == ["PEAR", "Banana", "Pears"]
    assert build_rft_examples([records[-1]], min_points=0) == []
    for e in actual:
        prompt = e["messages"][0]["content"].split()[0]
        assert e["messages"][1]["content"] in {
            text
            for r in records
            if r.prompt_id == prompt
            for attempt in r.tries
            for text in (attempt.cleaned, attempt.matched)
        }


def test_retries_skip_corrections_and_normalized_repeats_and_deduplicate_states():
    correction = Try("Gren", "Gren", "correction", "Did you mean Green?", "Green", "fuzzy")
    accepted = record("p", accept("Green", "Green"))
    r1 = record("p", miss("Red"), correction, miss("Blue"), miss("Orange"), points=0)
    r2 = record("p", miss("The grèen!"), miss("Blue"), points=0)
    r3 = record("p", miss("Red"), miss("Blue"), points=0)
    actual = build_rft_examples([accepted, r1, r2, r3], retries_per_target=10)
    assert actual == [example(accepted.states[0], "Green"), example(r1.states[1], "Green")]


def test_retry_sampling_is_seeded_and_uses_other_episodes():
    accepted = record("p", accept("Green", "Green"))
    misses = [record("p", miss(str(i)), miss("Blue"), points=0) for i in range(10)]
    records = [accepted, *misses]
    actual = build_rft_examples(records, seed=1)
    assert actual == build_rft_examples(records[::-1], seed=1)
    assert actual != build_rft_examples(records, seed=2)
    assert len(actual) == 3
    assert len({e["messages"][0]["content"] for e in actual}) == 3
    assert actual[0] == example(accepted.states[0], "Green")
    assert all(e["messages"][0]["content"] in [r.states[1] for r in misses] for e in actual[1:])
    assert build_rft_examples(records, retries_per_target=0) == actual[:1]
    assert build_rft_examples([]) == []


def test_a_plural_accepted_by_the_game_is_counted_and_trained_on():
    episode = Episode("Name an arachnid", AnswerSet.from_rows([("Spider", "deepcut")]))
    episode.submit("Spiders")
    rec = EpisodeRecord("p", 0, episode.points, episode.tries, ["state"])
    assert targets(build_rft_examples([rec])) == ["Spiders"]
    assert summarize([rec])["variant_accept_share"] == 1.0
