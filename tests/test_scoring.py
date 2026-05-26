"""Hermetic tests for ranking + memo generation."""

from __future__ import annotations

from datetime import date

import pytest

from nordic_deal_graph.aggregation import SupplierSnapshot
from nordic_deal_graph.scoring import (
    RankedTarget,
    memo_for_target,
    rank_targets,
    targets_to_dataframe,
)


def _snap(
    name: str,
    *,
    count_12mo: int = 4,
    count_3mo: int = 1,
    total_value: float = 100_000.0,
    sector_diversity: int = 1,
    buyer_diversity: int = 1,
    cpv: str | None = "72",
    currency: str = "SEK",
) -> SupplierSnapshot:
    mean_val = total_value / count_12mo if count_12mo else 0.0
    return SupplierSnapshot(
        canonical_name=name.lower(),
        display_name=name,
        contract_count_12mo=count_12mo,
        contract_count_3mo=count_3mo,
        total_value=total_value,
        mean_value_per_contract=mean_val,
        sector_diversity=sector_diversity,
        buyer_diversity=buyer_diversity,
        primary_cpv_division=cpv,
        primary_currency=currency,
        first_seen=date(2025, 6, 1),
        last_seen=date(2026, 4, 1),
    )


# ---------------------------------------------------------------------------
# rank_targets — basic behavior
# ---------------------------------------------------------------------------


def test_rank_returns_targets_sorted_by_composite_descending():
    snaps = [
        _snap("Low",    count_12mo=2,  count_3mo=0,  total_value=10_000),
        _snap("High",   count_12mo=10, count_3mo=5,  total_value=1_000_000,
              sector_diversity=4, buyer_diversity=5),
        _snap("Medium", count_12mo=5,  count_3mo=2,  total_value=100_000,
              sector_diversity=2, buyer_diversity=2),
    ]
    targets = rank_targets(snaps)
    assert [t.display_name for t in targets] == ["High", "Medium", "Low"]
    assert [t.rank for t in targets] == [1, 2, 3]


def test_rank_drops_suppliers_below_min_contracts():
    """Single-contract winners are noise (always 100% momentum trivially)."""
    snaps = [
        _snap("OneShot", count_12mo=1, count_3mo=1),  # below default min=2
        _snap("Real",    count_12mo=3, count_3mo=1),
    ]
    targets = rank_targets(snaps)
    assert [t.display_name for t in targets] == ["Real"]


def test_rank_returns_empty_when_all_below_threshold():
    snaps = [_snap("X", count_12mo=1, count_3mo=1)]
    assert rank_targets(snaps) == []


def test_rank_returns_empty_on_empty_input():
    assert rank_targets([]) == []


def test_rank_rejects_unknown_profile():
    with pytest.raises(ValueError, match="Unknown profile"):
        rank_targets([_snap("X", count_12mo=3)], profile="bogus")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Sub-score normalization (percentile rank)
# ---------------------------------------------------------------------------


def test_sub_scores_are_in_unit_interval():
    snaps = [_snap(f"S{i}", count_12mo=2 + i, total_value=100_000 * (i + 1))
             for i in range(5)]
    targets = rank_targets(snaps)
    for t in targets:
        assert 0.0 <= t.momentum_pct <= 1.0
        assert 0.0 <= t.scale_pct <= 1.0
        assert 0.0 <= t.diversity_pct <= 1.0
        assert 0.0 <= t.composite_score <= 1.0


def test_top_supplier_gets_pct_rank_of_one_on_each_dimension_where_unique_max():
    """If one supplier strictly dominates all others on a signal, their
    percentile rank = 1.0."""
    snaps = [
        _snap("Hot",  count_12mo=10, count_3mo=8, total_value=10_000_000,
              sector_diversity=5, buyer_diversity=10),
        _snap("Cold", count_12mo=3,  count_3mo=0, total_value=10_000,
              sector_diversity=1, buyer_diversity=1),
    ]
    targets = rank_targets(snaps)
    hot = next(t for t in targets if t.display_name == "Hot")
    assert hot.momentum_pct == 1.0
    assert hot.scale_pct == 1.0
    assert hot.diversity_pct == 1.0
    assert hot.composite_score == 1.0  # weighted sum of three 1.0s


# ---------------------------------------------------------------------------
# Weight profiles
# ---------------------------------------------------------------------------


def test_momentum_led_profile_reorders_when_momentum_disagrees_with_scale():
    """A small supplier with high momentum should outrank a large supplier
    with low momentum under momentum_led, but the reverse under scale_led."""
    snaps = [
        # Small, fast-growing
        _snap("Rocket", count_12mo=4, count_3mo=4, total_value=50_000,
              sector_diversity=1, buyer_diversity=1),
        # Big, flat
        _snap("Whale",  count_12mo=12, count_3mo=1, total_value=10_000_000,
              sector_diversity=5, buyer_diversity=8),
    ]
    momentum_led = rank_targets(snaps, profile="momentum_led")
    scale_led = rank_targets(snaps, profile="scale_led")
    assert momentum_led[0].display_name == "Rocket"
    assert scale_led[0].display_name == "Whale"


def test_balanced_profile_weights_sum_to_one():
    """Sanity: every preset must sum to 1.0 or scores aren't in [0, 1]."""
    from nordic_deal_graph.scoring import _WEIGHTS
    for profile, w in _WEIGHTS.items():
        assert sum(w.values()) == pytest.approx(1.0), f"{profile} weights don't sum to 1.0"


# ---------------------------------------------------------------------------
# Memo generation
# ---------------------------------------------------------------------------


def test_memo_contains_key_supplier_fields():
    snap = _snap("Volvo AB", count_12mo=10, count_3mo=4, total_value=1_500_000,
                 sector_diversity=3, buyer_diversity=5, cpv="72")
    targets = rank_targets([snap, _snap("Other", count_12mo=2)])
    volvo = next(t for t in targets if t.display_name == "Volvo AB")
    memo = memo_for_target(volvo)
    assert "Volvo AB" in memo
    assert "Rank **#" in memo
    assert "12 months" in memo
    assert "CPV-72" in memo
    assert "score breakdown" in memo.lower()


def test_memo_pace_label_matches_momentum_ratio():
    # Accelerating
    fast = _snap("Fast", count_12mo=4, count_3mo=3)  # rate ratio = 3
    # Steady
    steady = _snap("Steady", count_12mo=4, count_3mo=1)  # rate ratio = 1
    # Cold
    cold = _snap("Cold", count_12mo=4, count_3mo=0)  # rate ratio = 0
    targets = rank_targets([fast, steady, cold])
    for t in targets:
        memo = memo_for_target(t)
        if t.display_name == "Fast":
            assert "accelerating" in memo
        elif t.display_name == "Steady":
            assert "steady" in memo
        elif t.display_name == "Cold":
            assert "decelerating" in memo


def test_explanation_string_contains_breakdown():
    snap = _snap("X", count_12mo=4)
    target = rank_targets([snap, _snap("Y", count_12mo=2)])[0]
    ex = target.explanation()
    assert "composite" in ex
    assert "momentum" in ex
    assert "scale" in ex
    assert "diversity" in ex


# ---------------------------------------------------------------------------
# DataFrame output
# ---------------------------------------------------------------------------


def test_targets_to_dataframe_preserves_rank_order():
    snaps = [
        _snap("A", count_12mo=10, count_3mo=5, total_value=1_000_000),
        _snap("B", count_12mo=5,  count_3mo=2, total_value=200_000),
        _snap("C", count_12mo=2,  count_3mo=0, total_value=5_000),
    ]
    df = targets_to_dataframe(rank_targets(snaps))
    assert list(df["rank"]) == [1, 2, 3]
    assert list(df["display_name"])[0] == "A"
