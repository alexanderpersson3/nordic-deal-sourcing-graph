"""Supplier aggregation + momentum signals from a stream of TED notices.

The CLI feeds parsed Notice objects in; this module produces one
SupplierSnapshot per unique supplier, carrying the features that scoring.py
combines into a target-priority score:

* contract_count_12mo, contract_count_3mo  — raw activity
* monthly_rate_ratio                        — momentum (3mo-rate / 12mo-rate)
* total_value, mean_value                   — financial scale
* sector_diversity                          — unique CPV-2 divisions touched
* buyer_diversity                           — unique buyer count

The momentum ratio is the headline signal: a supplier whose contract win-rate
in the last 3 months is 2x their 12-month average is *accelerating* — the
kind of trajectory that draws PE / corp-dev attention well before financial
filings catch up.

Entity-resolution caveat
------------------------
Supplier names in TED are free-text strings provided by the procuring buyer.
"Volvo AB" / "VOLVO AB" / "Volvo Ab" must aggregate as one entity. We do a
conservative lowercase + whitespace-normalize + suffix-strip
(AB / Aktiebolag / Oy / A/S / ApS / GmbH / Ltd / OÜ) — gets ~80% of the
obvious cases. The remaining 20% (typos, abbreviations, sub-entities) need
LEI lookup or fuzzy clustering — those are roadmap items, not MVP.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from datetime import date, timedelta
from typing import Iterable

from pydantic import BaseModel, Field

from .ted import Notice

logger = logging.getLogger(__name__)


# Legal-form suffixes commonly appended to Nordic / EU company names.
# Order matters — longer suffixes first so we don't trim "AB" when the
# actual suffix is "AKTIEBOLAG".
_LEGAL_SUFFIXES: tuple[str, ...] = (
    "aktiebolag",
    "aksjeselskap",
    "osakeyhtiö",
    "interessentskab",
    "gesellschaft mit beschränkter haftung",
    "private limited",
    "limited",
    "ltd",
    "ltd.",
    "gmbh",
    "a/s",
    "aps",
    "oy",
    "oyj",
    "ab",
    "asa",
    "ehf",
    "kb",
    "hb",
    "se",  # societas europaea
    "uab",
)

# Strip trailing punctuation/whitespace around the suffix.
_TRAIL_PUNCT_RE = re.compile(r"[,.;:\s]+$")
_LEAD_PUNCT_RE = re.compile(r"^[,.;:\s]+")
_WS_RE = re.compile(r"\s+")


def normalize_supplier_name(raw: str) -> str:
    """Canonicalize a TED supplier-name string for entity grouping.

    Steps:
        1. lowercase
        2. collapse runs of whitespace
        3. strip leading/trailing punctuation
        4. strip the longest matching legal-form suffix (AB / Oy / etc.)
        5. re-strip trailing punctuation after suffix removal

    >>> normalize_supplier_name("Volvo AB")
    'volvo'
    >>> normalize_supplier_name("VOLVO Aktiebolag")
    'volvo'
    >>> normalize_supplier_name("  Sandvik  AB ")
    'sandvik'
    >>> normalize_supplier_name("Spotify AB,")
    'spotify'
    """
    if not raw:
        return ""
    s = _WS_RE.sub(" ", raw.lower().strip())
    s = _LEAD_PUNCT_RE.sub("", s)
    s = _TRAIL_PUNCT_RE.sub("", s)
    # Try each suffix; first match wins. Use word-boundary match so
    # "lab" doesn't accidentally strip the trailing "ab".
    for suf in _LEGAL_SUFFIXES:
        if s.endswith(" " + suf):
            s = s[: -(len(suf) + 1)]
            break
    s = _TRAIL_PUNCT_RE.sub("", s)
    return s.strip()


class SupplierSnapshot(BaseModel):
    """One supplier's aggregated activity over the look-back window."""

    # Canonical (normalized) name used for grouping; primary display name
    # is the most-frequent variant we saw of the raw string.
    canonical_name: str
    display_name: str
    contract_count_12mo: int = Field(ge=0)
    contract_count_3mo: int = Field(ge=0)
    total_value: float = Field(ge=0.0, description="Sum of disclosed lot values, 12mo")
    mean_value_per_contract: float = Field(ge=0.0)
    sector_diversity: int = Field(
        ge=0, description="Unique CPV divisions (first 2 digits) touched in 12mo"
    )
    buyer_diversity: int = Field(
        ge=0, description="Unique distinct buyer-name strings in 12mo"
    )
    primary_cpv_division: str | None = Field(default=None)
    primary_currency: str | None = Field(default=None)
    first_seen: date | None = Field(default=None)
    last_seen: date | None = Field(default=None)

    @property
    def monthly_rate_ratio(self) -> float:
        """3mo monthly rate divided by 12mo monthly rate.

        - 1.0 = steady; supplier wins at the same monthly pace
        - >1.0 = accelerating
        - <1.0 = decelerating
        - 0.0 only if zero wins in the 3mo window
        Returns 1.0 (neutral) if the supplier has 0 12mo contracts (guarded).
        """
        if self.contract_count_12mo == 0:
            return 1.0
        rate_3mo = self.contract_count_3mo / 3.0
        rate_12mo = self.contract_count_12mo / 12.0
        if rate_12mo == 0.0:
            return 1.0
        return rate_3mo / rate_12mo


def aggregate_suppliers(
    notices: Iterable[Notice],
    as_of: date,
    window_months: int = 12,
    momentum_window_months: int = 3,
) -> list[SupplierSnapshot]:
    """Group notices by normalized supplier name and emit SupplierSnapshots.

    Args:
        notices: any iterable of parsed Notice objects.
        as_of: anchor date for the look-back window. The momentum window
            (default 3 months) ends here; the long window (default 12)
            also ends here.
        window_months: long look-back for total counts/value (default 12).
        momentum_window_months: short window for the momentum ratio (3).

    Returns a list sorted by 12mo contract count descending. Notices with
    no winner_name are skipped (we can't aggregate an anonymous supplier).
    """
    long_cutoff = as_of - timedelta(days=window_months * 30)
    short_cutoff = as_of - timedelta(days=momentum_window_months * 30)

    # Bucket raw notices by canonical name.
    buckets: dict[str, list[Notice]] = defaultdict(list)
    display_name_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )

    skipped_anon = 0
    for n in notices:
        if not n.winner_name:
            skipped_anon += 1
            continue
        if n.publication_date < long_cutoff or n.publication_date > as_of:
            continue
        canonical = normalize_supplier_name(n.winner_name)
        if not canonical:
            skipped_anon += 1
            continue
        buckets[canonical].append(n)
        display_name_counts[canonical][n.winner_name] += 1

    if skipped_anon:
        logger.info(
            "Skipped %d notices with no winner_name (anonymous or unfiled)",
            skipped_anon,
        )

    snapshots: list[SupplierSnapshot] = []
    for canonical, group in buckets.items():
        # Most-frequent original spelling = display name
        display = max(
            display_name_counts[canonical].items(), key=lambda kv: kv[1]
        )[0]

        in_short = [n for n in group if n.publication_date >= short_cutoff]
        disclosed_values = [n.total_value for n in group if n.total_value is not None]
        total_val = sum(disclosed_values) if disclosed_values else 0.0
        mean_val = total_val / len(disclosed_values) if disclosed_values else 0.0

        cpv_divs = {n.cpv_division for n in group if n.cpv_division}
        buyers = {n.buyer_name for n in group if n.buyer_name}
        currencies = [n.currency for n in group if n.currency]
        primary_currency = (
            max(set(currencies), key=currencies.count) if currencies else None
        )

        # Primary CPV division = most-frequent across the supplier's contracts
        primary_cpv: str | None = None
        if cpv_divs:
            div_counts: dict[str, int] = defaultdict(int)
            for n in group:
                if n.cpv_division:
                    div_counts[n.cpv_division] += 1
            primary_cpv = max(div_counts.items(), key=lambda kv: kv[1])[0]

        dates = [n.publication_date for n in group]
        snapshots.append(
            SupplierSnapshot(
                canonical_name=canonical,
                display_name=display,
                contract_count_12mo=len(group),
                contract_count_3mo=len(in_short),
                total_value=total_val,
                mean_value_per_contract=mean_val,
                sector_diversity=len(cpv_divs),
                buyer_diversity=len(buyers),
                primary_cpv_division=primary_cpv,
                primary_currency=primary_currency,
                first_seen=min(dates) if dates else None,
                last_seen=max(dates) if dates else None,
            )
        )

    snapshots.sort(key=lambda s: s.contract_count_12mo, reverse=True)
    return snapshots


__all__ = [
    "SupplierSnapshot",
    "aggregate_suppliers",
    "normalize_supplier_name",
]
