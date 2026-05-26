"""Hermetic tests for supplier-name normalization, aggregation, and momentum."""

from __future__ import annotations

from datetime import date
from typing import Optional

import pytest

from nordic_deal_graph.aggregation import (
    SupplierSnapshot,
    aggregate_suppliers,
    normalize_supplier_name,
)
from nordic_deal_graph.ted import Notice


# ---------------------------------------------------------------------------
# normalize_supplier_name
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Volvo AB", "volvo"),
        ("VOLVO AB", "volvo"),
        ("volvo ab", "volvo"),
        ("  Sandvik  AB ", "sandvik"),
        ("Sandvik Aktiebolag", "sandvik"),
        ("Spotify AB,", "spotify"),
        ("ABB AB", "abb"),  # ABB the company, AB the suffix
        ("Telenor ASA", "telenor"),
        ("Telia A/S", "telia"),
        ("Nokia Oyj", "nokia"),
        ("Maersk Aps", "maersk"),  # mixed-case A/S→aps lowercased
        ("Acme GmbH", "acme"),
        ("Foo Limited", "foo"),
        ("Bar Ltd.", "bar"),
        ("", ""),
    ],
)
def test_normalize_known_suffixes(raw: str, expected: str):
    assert normalize_supplier_name(raw) == expected


def test_normalize_does_not_strip_substring_in_middle_of_word():
    """'Labrador AB' should normalize to 'labrador' — but 'Lab' alone in
    'Lab Inc' should not be touched (no suffix match)."""
    assert normalize_supplier_name("Labrador AB") == "labrador"
    # No matching suffix → unchanged after lowercase
    assert normalize_supplier_name("Lab Inc") == "lab inc"


def test_normalize_strips_when_suffix_has_trailing_punctuation():
    assert normalize_supplier_name("Spotify AB.") == "spotify"
    assert normalize_supplier_name("Spotify AB, ") == "spotify"


def test_normalize_handles_no_suffix():
    """Names without a recognized suffix should just be lowercase+trim."""
    assert normalize_supplier_name("Wikimedia Foundation") == "wikimedia foundation"


def test_normalize_collapses_internal_whitespace():
    assert normalize_supplier_name("H   M    Hennes  &  Mauritz AB") == "h m hennes & mauritz"


# ---------------------------------------------------------------------------
# Helpers for building synthetic Notice objects
# ---------------------------------------------------------------------------


def _notice(
    pub_num: str,
    pub_date: date,
    winner: str | None,
    *,
    buyer: str = "Buyer X",
    cpv: tuple[str, ...] = ("72000000",),
    value: Optional[float] = 100_000.0,
    currency: str = "SEK",
) -> Notice:
    return Notice(
        publication_number=pub_num,
        publication_date=pub_date,
        notice_type="can-standard",
        cpv_codes=list(cpv),
        buyer_name=buyer,
        winner_name=winner,
        lot_values=[value] if value is not None else [],
        currency=currency,
    )


# ---------------------------------------------------------------------------
# aggregate_suppliers — grouping
# ---------------------------------------------------------------------------


def test_aggregate_groups_name_variants_as_one_supplier():
    """Volvo AB / VOLVO AB / Volvo Aktiebolag → one bucket."""
    notices = [
        _notice("1-2026", date(2026, 1, 15), "Volvo AB"),
        _notice("2-2026", date(2026, 2, 15), "VOLVO AB"),
        _notice("3-2026", date(2026, 3, 15), "Volvo Aktiebolag"),
    ]
    snaps = aggregate_suppliers(notices, as_of=date(2026, 5, 1))
    assert len(snaps) == 1
    assert snaps[0].canonical_name == "volvo"
    assert snaps[0].contract_count_12mo == 3


def test_aggregate_picks_most_frequent_display_name():
    """If 'Volvo AB' appears 3 times and 'VOLVO AB' once, display = 'Volvo AB'."""
    notices = [
        _notice("1-2026", date(2026, 1, 15), "Volvo AB"),
        _notice("2-2026", date(2026, 2, 15), "Volvo AB"),
        _notice("3-2026", date(2026, 3, 15), "Volvo AB"),
        _notice("4-2026", date(2026, 4, 15), "VOLVO AB"),
    ]
    snaps = aggregate_suppliers(notices, as_of=date(2026, 5, 1))
    assert snaps[0].display_name == "Volvo AB"


def test_aggregate_skips_anonymous_winners():
    notices = [
        _notice("1-2026", date(2026, 1, 15), "Real AB"),
        _notice("2-2026", date(2026, 2, 15), None),  # missing winner
        _notice("3-2026", date(2026, 3, 15), ""),  # empty winner
    ]
    snaps = aggregate_suppliers(notices, as_of=date(2026, 5, 1))
    assert len(snaps) == 1
    assert snaps[0].display_name == "Real AB"


# ---------------------------------------------------------------------------
# aggregate_suppliers — windowing
# ---------------------------------------------------------------------------


def test_aggregate_respects_12mo_window():
    """Notices older than 12 months should be excluded."""
    notices = [
        _notice("1-2025", date(2025, 1, 1), "Sandvik AB"),  # 16mo old — exclude
        _notice("2-2025", date(2025, 6, 1), "Sandvik AB"),  # 11mo old — include
        _notice("3-2026", date(2026, 4, 1), "Sandvik AB"),  # 1mo old — include
    ]
    snaps = aggregate_suppliers(notices, as_of=date(2026, 5, 1))
    assert snaps[0].contract_count_12mo == 2


def test_aggregate_respects_3mo_window_for_short_count():
    """Only notices within the trailing 3mo count toward count_3mo."""
    notices = [
        _notice("1-2026", date(2026, 1, 1), "Sandvik AB"),  # 4mo old — long only
        _notice("2-2026", date(2026, 3, 1), "Sandvik AB"),  # 2mo old — both
        _notice("3-2026", date(2026, 4, 1), "Sandvik AB"),  # 1mo old — both
    ]
    snaps = aggregate_suppliers(notices, as_of=date(2026, 5, 1))
    assert snaps[0].contract_count_12mo == 3
    assert snaps[0].contract_count_3mo == 2


def test_aggregate_excludes_future_dated_notices():
    """A notice published after as_of shouldn't count."""
    notices = [
        _notice("1-2026", date(2026, 5, 1), "Sandvik AB"),
        _notice("2-2026", date(2026, 6, 1), "Sandvik AB"),  # future
    ]
    snaps = aggregate_suppliers(notices, as_of=date(2026, 5, 15))
    assert snaps[0].contract_count_12mo == 1


# ---------------------------------------------------------------------------
# aggregate_suppliers — feature computation
# ---------------------------------------------------------------------------


def test_aggregate_sums_disclosed_values_only():
    """Notices with None lot values shouldn't deflate the mean."""
    notices = [
        _notice("1-2026", date(2026, 1, 1), "X AB", value=200_000.0),
        _notice("2-2026", date(2026, 2, 1), "X AB", value=None),  # undisclosed
        _notice("3-2026", date(2026, 3, 1), "X AB", value=400_000.0),
    ]
    snaps = aggregate_suppliers(notices, as_of=date(2026, 5, 1))
    assert snaps[0].total_value == 600_000.0
    # Mean over disclosed (2 contracts), not the full 3
    assert snaps[0].mean_value_per_contract == 300_000.0


def test_aggregate_counts_sector_diversity_by_cpv_division():
    """CPV division = first 2 digits. Two contracts with CPVs '72000000'
    and '72111000' both belong to division '72' → diversity = 1."""
    notices = [
        _notice("1-2026", date(2026, 1, 1), "X AB", cpv=("72000000",)),
        _notice("2-2026", date(2026, 2, 1), "X AB", cpv=("72111000",)),  # same div
        _notice("3-2026", date(2026, 3, 1), "X AB", cpv=("45000000",)),  # diff div
    ]
    snaps = aggregate_suppliers(notices, as_of=date(2026, 5, 1))
    assert snaps[0].sector_diversity == 2
    # Primary CPV division = most-frequent. '72' appears twice, '45' once.
    assert snaps[0].primary_cpv_division == "72"


def test_aggregate_counts_buyer_diversity():
    notices = [
        _notice("1-2026", date(2026, 1, 1), "X AB", buyer="FMV"),
        _notice("2-2026", date(2026, 2, 1), "X AB", buyer="FMV"),
        _notice("3-2026", date(2026, 3, 1), "X AB", buyer="Stockholms stad"),
    ]
    snaps = aggregate_suppliers(notices, as_of=date(2026, 5, 1))
    assert snaps[0].buyer_diversity == 2


def test_aggregate_tracks_first_and_last_seen():
    notices = [
        _notice("1-2026", date(2026, 1, 15), "X AB"),
        _notice("2-2026", date(2026, 3, 15), "X AB"),
        _notice("3-2026", date(2026, 4, 15), "X AB"),
    ]
    snaps = aggregate_suppliers(notices, as_of=date(2026, 5, 1))
    assert snaps[0].first_seen == date(2026, 1, 15)
    assert snaps[0].last_seen == date(2026, 4, 15)


# ---------------------------------------------------------------------------
# Momentum ratio — the core early-signal
# ---------------------------------------------------------------------------


def test_momentum_ratio_1_means_steady_pace():
    """4 contracts evenly spread across the 12mo window: 1 in last 3mo
    + 3 spread across the prior 9mo. Monthly rates equal → ratio = 1.0."""
    # Pattern: 1 per quarter, 4 contracts in 12 months
    notices = [
        _notice("1-2026", date(2025, 6, 1), "Steady AB"),    # 11mo ago
        _notice("2-2026", date(2025, 9, 1), "Steady AB"),    # 8mo ago
        _notice("3-2026", date(2025, 12, 1), "Steady AB"),   # 5mo ago
        _notice("4-2026", date(2026, 3, 1), "Steady AB"),    # 2mo ago (in 3mo window)
    ]
    snaps = aggregate_suppliers(notices, as_of=date(2026, 5, 1))
    s = snaps[0]
    assert s.contract_count_12mo == 4
    assert s.contract_count_3mo == 1
    # rate_3mo = 1/3, rate_12mo = 4/12 = 1/3 → ratio = 1.0
    assert s.monthly_rate_ratio == pytest.approx(1.0)


def test_momentum_ratio_2_means_doubling_pace():
    """6 contracts in 12mo, 3 of them in last 3mo → 3mo monthly rate is
    double the 12mo rate."""
    notices = [
        _notice(f"{i}-2026", date(2025, 6, 1), "Hot AB") for i in range(1, 4)  # 3 old
    ] + [
        _notice(f"{i+3}-2026", date(2026, 3, 1), "Hot AB") for i in range(1, 4)  # 3 recent
    ]
    snaps = aggregate_suppliers(notices, as_of=date(2026, 5, 1))
    s = snaps[0]
    assert s.contract_count_12mo == 6
    assert s.contract_count_3mo == 3
    # rate_3mo = 3/3 = 1, rate_12mo = 6/12 = 0.5 → ratio = 2.0
    assert s.monthly_rate_ratio == pytest.approx(2.0)


def test_momentum_ratio_zero_when_no_recent_activity():
    """All wins more than 3 months ago → ratio = 0 (cold supplier)."""
    notices = [
        _notice(f"{i}-2025", date(2025, 9, 1), "Cold AB") for i in range(1, 5)
    ]
    snaps = aggregate_suppliers(notices, as_of=date(2026, 5, 1))
    s = snaps[0]
    assert s.contract_count_3mo == 0
    assert s.monthly_rate_ratio == 0.0


def test_momentum_ratio_neutral_on_empty_supplier():
    """Guard: synthesized supplier with 0/0 shouldn't divide by zero."""
    snap = SupplierSnapshot(
        canonical_name="x",
        display_name="X",
        contract_count_12mo=0,
        contract_count_3mo=0,
        total_value=0.0,
        mean_value_per_contract=0.0,
        sector_diversity=0,
        buyer_diversity=0,
    )
    assert snap.monthly_rate_ratio == 1.0


# ---------------------------------------------------------------------------
# Sorting
# ---------------------------------------------------------------------------


def test_aggregate_sorts_by_12mo_count_descending():
    notices = (
        [_notice(f"a-{i}-2026", date(2026, i, 1), "Small AB") for i in range(1, 3)]
        + [_notice(f"b-{i}-2026", date(2026, i, 1), "Medium AB") for i in range(1, 5)]
        + [_notice(f"c-{i}-2026", date(2026, i, 1), "Big AB") for i in range(1, 6)]
    )
    snaps = aggregate_suppliers(notices, as_of=date(2026, 6, 1))
    counts = [s.contract_count_12mo for s in snaps]
    assert counts == sorted(counts, reverse=True)
    assert snaps[0].display_name == "Big AB"
