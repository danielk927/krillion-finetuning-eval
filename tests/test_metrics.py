import numpy as np
import pytest

from krillion.game import TIER_POINTS, Try
from krillion.metrics import paired_bootstrap, per_prompt_points, summarize
from krillion.records import EpisodeRecord


def _try(kind: str, how: str = "exact") -> Try:
    return Try("x", "x", kind, "", None, how)


def rec(pid, tier, n_tries=1, how="exact", episode=0, accepted=True):
    points = TIER_POINTS[tier] if tier else 0
    tries = [_try("miss", "none") for _ in range(n_tries - 1)]
    tries.append(_try("accept", how) if accepted else _try("miss", "none"))
    return EpisodeRecord(pid, episode, points, tries, ["s"] * n_tries)


def three():
    return [
        rec("a", "krillion"),
        rec("b", None, n_tries=3, accepted=False),
        rec("c", "deepcut", n_tries=2),
    ]


def test_headline_scores():
    s = summarize(three())
    assert s["n_records"] == 3
    assert round(s["mean_points"], 2) == 61.67
    assert round(s["dive_score"], 2) == 431.67


def test_score_at_1_counts_first_try_only():
    assert summarize(three())["score_at_1"] == pytest.approx(100 / 3)


def test_tier_dist_has_every_key():
    d = summarize(three())["tier_dist"]
    assert set(d) == set(TIER_POINTS) | {"none"}
    assert d["krillion"] == pytest.approx(1 / 3)
    assert d["none"] == pytest.approx(1 / 3)
    assert d["plankton"] == 0.0
    assert sum(d.values()) == pytest.approx(1.0)


def test_rates_and_tries():
    recs = three() + [rec("d", "plankton"), rec("e", "schooler"), rec("f", "tooclever")]
    s = summarize(recs)
    assert s["none_accepted_rate"] == pytest.approx(1 / 6)
    assert s["low_tier_rate"] == pytest.approx(3 / 6)
    assert s["mean_tries"] == pytest.approx((1 + 3 + 2 + 1 + 1 + 1) / 6)


def test_correction_and_variant_shares():
    recs = [
        rec("a", "krillion", how="fuzzy"),
        rec("b", "rare", how="variant"),
        rec("c", "deepcut", how="exact"),
        rec("d", None, accepted=False),
    ]
    s = summarize(recs)
    assert s["correction_point_share"] == pytest.approx(100 / 245)
    assert s["variant_accept_share"] == pytest.approx(1 / 3)


def test_indirect_accept_share_counts_corrections_and_variants():
    corrected_then_exact = rec("e", "rare", n_tries=2)
    corrected_then_exact.tries[0] = _try("correction", "fuzzy")
    recs = [
        rec("a", "krillion", how="fuzzy"),
        rec("b", "plankton", how="variant"),
        rec("c", "rare", how="variant"),
        rec("d", "deepcut"),
        corrected_then_exact,
        rec("f", None, accepted=False),
    ]
    assert summarize(recs)["indirect_accept_share"] == pytest.approx(3 / 5)


def test_zero_denominators():
    s = summarize([rec("a", None, accepted=False)])
    assert s["correction_point_share"] == 0.0
    assert s["variant_accept_share"] == 0.0
    assert s["indirect_accept_share"] == 0.0
    assert s["tier_dist"]["none"] == 1.0


def test_multiple_episodes_count_individually():
    recs = [rec("a", "krillion", episode=0), rec("a", "plankton", episode=1)]
    assert summarize(recs)["n_records"] == 2
    assert summarize(recs)["mean_points"] == 55.0


def test_summarize_empty_raises():
    with pytest.raises(ValueError):
        summarize([])


def test_per_prompt_points_means_episodes():
    recs = [rec("a", "krillion", episode=0), rec("a", "plankton", episode=1), rec("b", "rare")]
    assert per_prompt_points(recs) == {"a": 55.0, "b": 60.0}


def test_bootstrap_identical_arrays():
    a = np.array([100.0, 0.0, 85.0])
    assert paired_bootstrap(a, a.copy()) == (0.0, 0.0, 0.0)


def test_bootstrap_constant_shift():
    a = np.array([100.0, 0.0, 85.0])
    assert paired_bootstrap(a, a + 5) == (5.0, 5.0, 5.0)


def test_bootstrap_interval_brackets_mean_and_returns_floats():
    rng = np.random.default_rng(1)
    a = rng.normal(50, 20, 200)
    b = a + rng.normal(3, 10, 200)
    mean, lo, hi = paired_bootstrap(a, b, n=2000)
    assert all(type(x) is float for x in (mean, lo, hi))
    assert lo < mean < hi
    assert paired_bootstrap(a, b, n=2000) == (mean, lo, hi)


def test_bootstrap_bad_input():
    with pytest.raises(ValueError):
        paired_bootstrap(np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        paired_bootstrap(np.array([]), np.array([]))
