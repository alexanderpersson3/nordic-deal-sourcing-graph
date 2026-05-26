"""TED (Tenders Electronic Daily) v3 Search API client.

TED is the EU's public procurement notice publisher. The v3 Search API at
``https://api.ted.europa.eu/v3/notices/search`` is open (no API key) and
returns JSON. Its expert-search syntax filters by country
(``place-of-performance IN (SWE)``), notice type (``can-standard`` = Contract
Award Notice), CPV sector code, and publication date.

eForms field codes
------------------
TED's data dictionary has ~1830 BT-codes plus several hundred friendly
aliases. The Repo #4 MVP cares about only a handful:

* ``publication-number``     unique notice ID, e.g. "110738-2026"
* ``publication-date``       ISO date (carries +HH:MM timezone offset)
* ``notice-type``            e.g. "can-standard" for contract award
* ``classification-cpv``     list of CPV codes (sector taxonomy)
* ``buyer-name``             multilingual dict (often only "swe" populated)
* ``winner-name``            multilingual dict — the supplier we score
* ``tender-value``           list of strings (one per lot); may be missing
* ``tender-value-cur``       list of currencies matching tender-value

Multi-lot notices return ``tender-value`` as a list with one entry per lot,
which is why values come back as ``["489","0","0",...]`` for a notice with
9 lots where most aren't disclosed.

Pagination
----------
Use ``paginationMode=ITERATION`` and pass the ``iterationNextToken`` from
the previous response in the next request body. The server tracks the
cursor; the alternative OFFSET mode is rate-limited to 10k results total.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import date
from typing import Iterator, Optional

import requests
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

TED_SEARCH_URL = "https://api.ted.europa.eu/v3/notices/search"
DEFAULT_TIMEOUT_S = 30
DEFAULT_PAGE_SIZE = 100  # TED caps at 250
DEFAULT_FIELDS = (
    "publication-number",
    "publication-date",
    "notice-type",
    "classification-cpv",
    "buyer-name",
    "winner-name",
    "tender-value",
    "tender-value-cur",
)


class TEDError(Exception):
    """Raised on TED API errors, invalid responses, or pagination failures."""


# ---------------------------------------------------------------------------
# Pydantic model — one parsed Notice
# ---------------------------------------------------------------------------


def _flatten_lang_dict(raw: object, preferred: tuple[str, ...] = ("swe", "eng")) -> Optional[str]:
    """Flatten a TED multilingual dict like ``{"swe": ["FMV"]}`` to one string.

    Tries each preferred language in order, then falls back to any
    populated value. Returns None if nothing is populated.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list) and raw:
        # Sometimes the API returns a list directly
        return str(raw[0])
    if isinstance(raw, dict):
        for lang in preferred:
            v = raw.get(lang)
            if isinstance(v, list) and v:
                return str(v[0])
            if isinstance(v, str) and v:
                return v
        # Any language as fallback
        for v in raw.values():
            if isinstance(v, list) and v:
                return str(v[0])
            if isinstance(v, str) and v:
                return v
    return None


def _safe_float(s: object) -> Optional[float]:
    """Parse a TED tender-value string to float, returning None on garbage."""
    if s is None or s == "":
        return None
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    if v <= 0:  # TED uses "0" as a missing-value sentinel for some lots
        return None
    return v


class Notice(BaseModel):
    """One parsed TED contract-award notice."""

    publication_number: str = Field(description="Unique TED notice ID, e.g. '110738-2026'")
    publication_date: date
    notice_type: str
    cpv_codes: list[str] = Field(default_factory=list)
    buyer_name: Optional[str] = None
    winner_name: Optional[str] = None
    # Per-lot values. We keep the full array (multi-lot notices) plus an
    # aggregate `total_value` summing the disclosed positive lots.
    lot_values: list[float] = Field(default_factory=list)
    currency: Optional[str] = None

    @field_validator("publication_date", mode="before")
    @classmethod
    def _parse_date(cls, v: object) -> object:
        """TED returns dates as 'YYYY-MM-DD+HH:MM' (with TZ offset).
        date.fromisoformat doesn't accept the TZ on a date; strip it."""
        if isinstance(v, str):
            return v.split("+")[0].split("-T")[0][:10]
        return v

    @property
    def total_value(self) -> Optional[float]:
        """Sum of disclosed positive lot values. None if all lots missing."""
        if not self.lot_values:
            return None
        return sum(self.lot_values)

    @property
    def primary_cpv(self) -> Optional[str]:
        """The first CPV code (most-specific per TED convention)."""
        return self.cpv_codes[0] if self.cpv_codes else None

    @property
    def cpv_division(self) -> Optional[str]:
        """First two digits of primary CPV — the sector 'division' grouping.

        e.g. '72' = Information technology services,
             '45' = Construction work,
             '85' = Health and social work services.
        """
        primary = self.primary_cpv
        return primary[:2] if primary and len(primary) >= 2 else None


def parse_notice(raw: dict) -> Notice:
    """Convert one raw TED response row into a Notice model.

    Tolerant of missing fields — TED returns partial records when a notice
    was filed before a particular field became mandatory.
    """
    if "publication-number" not in raw:
        raise TEDError(f"Notice missing publication-number: {raw}")

    # tender-value parsing: filter out "0" / "" / non-numeric
    raw_values = raw.get("tender-value") or []
    lot_values = [v for v in (_safe_float(x) for x in raw_values) if v is not None]

    currency_list = raw.get("tender-value-cur") or []
    currency = currency_list[0] if currency_list else None

    cpv_raw = raw.get("classification-cpv") or []
    # Dedupe while preserving order (TED often repeats the same CPV twice
    # because the notice declared the same code at both 'main' and 'additional'
    # levels — they shouldn't be counted as two distinct sectors)
    seen: set[str] = set()
    cpv_codes: list[str] = []
    for c in cpv_raw:
        if c not in seen:
            seen.add(c)
            cpv_codes.append(str(c))

    return Notice(
        publication_number=str(raw["publication-number"]),
        publication_date=raw.get("publication-date") or "1970-01-01",
        notice_type=str(raw.get("notice-type") or "unknown"),
        cpv_codes=cpv_codes,
        buyer_name=_flatten_lang_dict(raw.get("buyer-name")),
        winner_name=_flatten_lang_dict(raw.get("winner-name")),
        lot_values=lot_values,
        currency=currency,
    )


# ---------------------------------------------------------------------------
# TEDClient
# ---------------------------------------------------------------------------


class TEDClient:
    """Thin client for TED v3 ``/notices/search``."""

    def __init__(
        self,
        session: Optional[requests.Session] = None,
        user_agent: Optional[str] = None,
        timeout_s: int = DEFAULT_TIMEOUT_S,
    ):
        self._session = session or requests.Session()
        ua = user_agent or os.environ.get("TED_USER_AGENT") or "nordic-deal-graph"
        # Always set a courtesy UA so the operator can identify our traffic.
        self._session.headers.setdefault("User-Agent", ua)
        self._session.headers.setdefault("Accept", "application/json")
        self._session.headers.setdefault("Content-Type", "application/json")
        self._timeout_s = timeout_s

    def search_award_notices(
        self,
        country: str,
        since: date,
        page_size: int = DEFAULT_PAGE_SIZE,
        max_notices: Optional[int] = None,
        fields: tuple[str, ...] = DEFAULT_FIELDS,
    ) -> Iterator[Notice]:
        """Iterate over Notice objects matching the query.

        Args:
            country: 3-letter ISO country code per TED convention ('SWE', 'NOR',
                'FIN', 'DNK', 'ISL'). NOTE: TED uses 3-letter codes here, not 2.
            since: only return notices with publication-date >= since.
            page_size: 1-250.
            max_notices: cap the iteration. None = no cap.
            fields: which fields to request. Defaults to DEFAULT_FIELDS.

        Yields parsed Notice objects. Raises TEDError on HTTP failures or
        unexpected response shapes.
        """
        if page_size < 1 or page_size > 250:
            raise TEDError(f"page_size must be in [1, 250], got {page_size}")

        # TED's expert query is a string with this composable grammar.
        since_str = since.strftime("%Y%m%d")
        query = (
            f"place-of-performance IN ({country}) AND "
            f"notice-type IN (can-standard) AND "
            f"publication-date >= {since_str}"
        )

        token: Optional[str] = None
        yielded = 0
        while True:
            body: dict = {
                "query": query,
                "fields": list(fields),
                "limit": page_size,
                "scope": "ACTIVE",
                "paginationMode": "ITERATION",
                "onlyLatestVersions": True,
            }
            if token:
                body["iterationNextToken"] = token

            # Retry-with-exponential-backoff on 429 (rate limit). TED's
            # nginx returns 429 without a Retry-After header, so we back
            # off geometrically: 4s, 8s, 16s, 32s, then give up.
            resp = self._session.post(
                TED_SEARCH_URL, json=body, timeout=self._timeout_s
            )
            for attempt in range(4):
                if resp.status_code != 429:
                    break
                delay = 4 * (2 ** attempt)
                logger.warning(
                    "TED returned 429; backing off %ds (attempt %d/4)", delay, attempt + 1
                )
                time.sleep(delay)
                resp = self._session.post(
                    TED_SEARCH_URL, json=body, timeout=self._timeout_s
                )
            if resp.status_code != 200:
                # Truncate response body in the error to keep logs sane
                snippet = resp.text[:400]
                raise TEDError(
                    f"TED API returned HTTP {resp.status_code}: {snippet}"
                )
            payload = resp.json()
            notices_raw = payload.get("notices") or []

            for raw in notices_raw:
                try:
                    yield parse_notice(raw)
                except TEDError as exc:
                    logger.warning("Skipping malformed notice: %s", exc)
                    continue
                yielded += 1
                if max_notices is not None and yielded >= max_notices:
                    return

            token = payload.get("iterationNextToken")
            # No more pages: token absent OR fewer results than asked for.
            if not token or len(notices_raw) < page_size:
                return


__all__ = [
    "DEFAULT_FIELDS",
    "Notice",
    "TEDClient",
    "TEDError",
    "TED_SEARCH_URL",
    "parse_notice",
]
