"""Composite target-priority score from per-supplier momentum + scale + diversity.

Three sub-scores, each normalized to [0, 1] within the universe (percentile
rank), then weighted. The weights are *defensible by construction*, not by
fit — there's no M&A label dataset to optimize against. Documented rationale
per weight so a reader of the README can argue with the choices.

  momentum (40%)  : (3mo-rate / 12mo-rate) — the *trajectory* signal that
                    leads financial filings. Highest weight because a
                    target's momentum is what makes them interesting to
                    a deal team in the first place.

  scale     (30%) : total disclosed value × log(contract_count_12mo + 1).
                    Pure count would over-weight tiny-value high-volume
                    suppliers (e.g. office-supplies framework agreements).
                    Pure value would under-weight the high-cadence small-
                    contract pattern that signals operational depth.

  diversity (30%) : (sector_diversity + buyer_diversity) — a supplier
                    serving 5 buyers in 3 CPV divisions has more
                    institutional depth than a 1-buyer 1-sector outlier
                    that's probably a captive vendor. Diversity guards
                    against the captive-vendor false positive.

After ranking, each row carries score_breakdown so the artifact / memo
can show "score 0.81 = momentum 0.95 + scale 0.72 + diversity 0.65."
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .aggregation import SupplierSnapshot


WeightProfile = Literal["balanced", "momentum_led", "scale_led"]


# Weight presets — argued in the docstring, not fit. Profiles let the
# CLI flag a different shop's preference.
_WEIGHTS: dict[WeightProfile, dict[str, float]] = {
    "balanced":     {"momentum": 0.40, "scale": 0.30, "diversity": 0.30},
    "momentum_led": {"momentum": 0.60, "scale": 0.25, "diversity": 0.15},
    "scale_led":    {"momentum": 0.25, "scale": 0.50, "diversity": 0.25},
}


class RankedTarget(BaseModel):
    """One row in the ranked-targets output."""

    rank: int
    display_name: str
    canonical_name: str
    contract_count_12mo: int
    contract_count_3mo: int
    monthly_rate_ratio: float
    total_value: float
    primary_currency: str | None
    sector_diversity: int
    buyer_diversity: int
    primary_cpv_division: str | None
    # Sub-scores (each [0, 1]) and the composite
    momentum_pct: float = Field(ge=0.0, le=1.0)
    scale_pct: float = Field(ge=0.0, le=1.0)
    diversity_pct: float = Field(ge=0.0, le=1.0)
    composite_score: float = Field(ge=0.0, le=1.0)
    profile: WeightProfile

    def explanation(self) -> str:
        """One-line human-readable score breakdown for the memo."""
        w = _WEIGHTS[self.profile]
        return (
            f"composite {self.composite_score:.2f} = "
            f"{w['momentum']:.0%} momentum {self.momentum_pct:.2f} + "
            f"{w['scale']:.0%} scale {self.scale_pct:.2f} + "
            f"{w['diversity']:.0%} diversity {self.diversity_pct:.2f}"
        )


def _percentile_rank(values: list[float]) -> list[float]:
    """Within-universe percentile rank in [0, 1] (1 = largest).

    Ties get the average rank. Uses scipy's interpretation: with N items,
    smallest gets 1/N, largest gets 1.0. Empty list → empty list.
    """
    if not values:
        return []
    s = pd.Series(values)
    # rank(pct=True, method='average') maps to [1/N, 1]
    return s.rank(pct=True, method="average").tolist()


def _scale_signal(snap: SupplierSnapshot) -> float:
    """Raw scale = total disclosed value × log1p(contract_count)."""
    return snap.total_value * math.log1p(snap.contract_count_12mo)


def _diversity_signal(snap: SupplierSnapshot) -> float:
    """Raw diversity = sector_diversity + buyer_diversity."""
    return float(snap.sector_diversity + snap.buyer_diversity)


def rank_targets(
    snapshots: list[SupplierSnapshot],
    profile: WeightProfile = "balanced",
    min_contracts: int = 2,
) -> list[RankedTarget]:
    """Score and rank a list of SupplierSnapshots.

    Args:
        snapshots: from aggregate_suppliers().
        profile: weight preset.
        min_contracts: drop suppliers with fewer than this many 12mo
            contracts before ranking. Default 2 excludes one-off winners
            (a single contract is *always* "100% recent" by momentum
            definition — a noise floor).

    Returns RankedTargets sorted by composite_score descending.
    """
    if profile not in _WEIGHTS:
        raise ValueError(
            f"Unknown profile {profile!r}. Valid: {list(_WEIGHTS)}"
        )

    filtered = [s for s in snapshots if s.contract_count_12mo >= min_contracts]
    if not filtered:
        return []

    weights = _WEIGHTS[profile]

    momentum_raw = [s.monthly_rate_ratio for s in filtered]
    scale_raw = [_scale_signal(s) for s in filtered]
    diversity_raw = [_diversity_signal(s) for s in filtered]

    momentum_pct = _percentile_rank(momentum_raw)
    scale_pct = _percentile_rank(scale_raw)
    diversity_pct = _percentile_rank(diversity_raw)

    targets: list[RankedTarget] = []
    for i, snap in enumerate(filtered):
        composite = (
            weights["momentum"] * momentum_pct[i]
            + weights["scale"] * scale_pct[i]
            + weights["diversity"] * diversity_pct[i]
        )
        targets.append(
            RankedTarget(
                rank=0,  # set after sorting
                display_name=snap.display_name,
                canonical_name=snap.canonical_name,
                contract_count_12mo=snap.contract_count_12mo,
                contract_count_3mo=snap.contract_count_3mo,
                monthly_rate_ratio=snap.monthly_rate_ratio,
                total_value=snap.total_value,
                primary_currency=snap.primary_currency,
                sector_diversity=snap.sector_diversity,
                buyer_diversity=snap.buyer_diversity,
                primary_cpv_division=snap.primary_cpv_division,
                momentum_pct=momentum_pct[i],
                scale_pct=scale_pct[i],
                diversity_pct=diversity_pct[i],
                composite_score=composite,
                profile=profile,
            )
        )

    targets.sort(key=lambda t: t.composite_score, reverse=True)
    for rank, t in enumerate(targets, start=1):
        t.rank = rank
    return targets


def targets_to_dataframe(targets: list[RankedTarget]) -> pd.DataFrame:
    """Render to a sortable DataFrame for CSV / chart artifacts."""
    return pd.DataFrame([t.model_dump() for t in targets])


def memo_for_target(target: RankedTarget) -> str:
    """One-page sourcing memo (Markdown) for a single ranked target.

    The MVP version is template-only — fields filled in from the
    RankedTarget. A v2 would layer an LLM-drafted "why interesting"
    section using a cited claim-audit gate (the pattern proven in
    Repo #1 ic-memo-copilot).
    """
    pace = (
        "accelerating" if target.monthly_rate_ratio > 1.2
        else "decelerating" if target.monthly_rate_ratio < 0.8
        else "steady"
    )
    cpv_div_label = (
        f"CPV-{target.primary_cpv_division}" if target.primary_cpv_division else "n/a"
    )
    cur = target.primary_currency or "—"
    return f"""# Sourcing memo — {target.display_name}

> Rank **#{target.rank}** of universe · composite **{target.composite_score:.2f}** · profile **{target.profile}**

## Summary

{target.display_name} ranks #{target.rank} in the Nordic Deal Sourcing Graph
based on its public-procurement activity over the last 12 months.

- **Pace**: {pace} ({target.monthly_rate_ratio:.2f}× monthly-rate ratio
  — 3-month win pace vs 12-month average).
- **Cadence**: {target.contract_count_12mo} contracts in the last 12 months,
  {target.contract_count_3mo} in the last 3.
- **Scale**: {target.total_value:,.0f} {cur} disclosed across those contracts.
- **Sector focus**: primary CPV division **{cpv_div_label}**;
  active across **{target.sector_diversity}** distinct CPV divisions overall.
- **Institutional depth**: serves **{target.buyer_diversity}** distinct public buyers.

## Score breakdown

{target.explanation()}

## What this signal says

Public-procurement contract awards leak weeks-to-months ahead of financial-
filing momentum. A supplier with **{pace}** pace and **{target.contract_count_12mo}**
contracts across **{target.buyer_diversity}** different buyers is more than a
one-off winner — they are a public-sector vendor with demonstrated
go-to-market motion. Whether that maps to a financial-sponsor opportunity
depends on ownership, leverage, and addressable-market sizing — none of
which TED data carries.

## What to validate next (manual)

1. **Ownership** — pull current cap-table / register of significant
   shareholders (Bolagsverket / private equity databases). A
   founder-owned or family-owned business with this contract trajectory
   is the highest-value sourcing target.
2. **Financials** — most recent statutory accounts (Bolagsverket bulk
   download). Public contract revenue is one customer segment, not the
   whole P&L.
3. **Sector context** — does this CPV-{target.primary_cpv_division or "n/a"} category
   carry secular tailwind (defence, energy transition, healthcare digitisation)
   or cyclical risk?
4. **Competitive position** — how many other suppliers won similar
   contracts from the same buyers? Concentration in this contract category
   = pricing power.

---

*Generated by [nordic-deal-sourcing-graph](https://github.com/alexanderpersson/nordic-deal-sourcing-graph).
Source data: TED (Tenders Electronic Daily) v3 Search API.*
"""


__all__ = [
    "RankedTarget",
    "WeightProfile",
    "memo_for_target",
    "rank_targets",
    "targets_to_dataframe",
]
