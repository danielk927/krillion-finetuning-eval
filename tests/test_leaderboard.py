import pytest

from krillion.game import Try
from krillion.leaderboard import leaderboard
from krillion.records import EpisodeRecord


def run(*results):
    return [
        EpisodeRecord(f"p{i}", 0, points, [Try("x", "x", "accept", "", None, how)], ["s"])
        for i, (points, how) in enumerate(results)
    ]


def test_best_model_first_with_difference_from_the_reference():
    runs = {"ours": run((30, "exact"), (30, "exact")), "big": run((100, "exact"), (60, "fuzzy"))}
    big, ours = leaderboard(runs, {"big": 4.25}, "ours").splitlines()[2:]
    assert big.startswith("| big | 560.0 (")
    assert "| +350.0 (" in big
    assert "| 350.0 | 100.0% | 0.0% | 1.00 | 4.2 |" in big
    assert ours.startswith("| ours | 210.0 (210.0 to 210.0) |  | 210.0 | 0.0% |")


def test_different_prompts_are_refused():
    runs = {"ours": run((30, "exact"), (30, "exact")), "big": run((100, "exact"))}
    with pytest.raises(ValueError, match="same prompts"):
        leaderboard(runs, {}, "ours")
