"""Hermetic tests for the TED v3 client + Notice parser.

Uses tests/fixtures/ted_se_award_sample.json (saved from a real API call,
links block stripped). All HTTP is mocked via Mock() — zero network calls
in default mode. One slow integration test hits live TED.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import pytest

from nordic_deal_graph.ted import (
    DEFAULT_FIELDS,
    Notice,
    TEDClient,
    TEDError,
    parse_notice,
)

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE = FIXTURES / "ted_se_award_sample.json"


# ---------------------------------------------------------------------------
# Lang-dict flattening + value parsing
# ---------------------------------------------------------------------------


def test_parse_notice_extracts_winner_from_swedish_dict():
    raw = {
        "publication-number": "110738-2026",
        "publication-date": "2026-02-17+01:00",
        "notice-type": "can-standard",
        "classification-cpv": ["44611500", "44611500"],
        "buyer-name": {"swe": ["FMV"]},
        "winner-name": {"swe": ["Elms Mekaniska AB"]},
    }
    n = parse_notice(raw)
    assert n.publication_number == "110738-2026"
    assert n.buyer_name == "FMV"
    assert n.winner_name == "Elms Mekaniska AB"
    # Duplicate CPVs deduped while preserving order
    assert n.cpv_codes == ["44611500"]
    assert n.cpv_division == "44"


def test_parse_notice_strips_timezone_from_publication_date():
    n = parse_notice(
        {"publication-number": "x-2026", "publication-date": "2026-05-26+02:00"}
    )
    assert n.publication_date == date(2026, 5, 26)


def test_parse_notice_handles_missing_optional_fields():
    """Real TED responses often omit fields when the filer didn't disclose."""
    n = parse_notice(
        {"publication-number": "x-2026", "publication-date": "2026-01-01"}
    )
    assert n.notice_type == "unknown"
    assert n.cpv_codes == []
    assert n.buyer_name is None
    assert n.winner_name is None
    assert n.lot_values == []
    assert n.currency is None
    assert n.total_value is None
    assert n.primary_cpv is None
    assert n.cpv_division is None


def test_parse_notice_filters_zero_lot_values():
    """Multi-lot notices return '0' for undisclosed lots — they're missing,
    not actually zero. We filter them out so total_value isn't artificially
    deflated by the zero count."""
    raw = {
        "publication-number": "x-2026",
        "publication-date": "2026-01-01",
        "tender-value": ["489", "0", "0", "0", "1200"],
        "tender-value-cur": ["SEK"],
    }
    n = parse_notice(raw)
    # 489 and 1200 kept; three "0"s filtered
    assert n.lot_values == [489.0, 1200.0]
    assert n.total_value == 1689.0
    assert n.currency == "SEK"


def test_parse_notice_filters_garbage_lot_values():
    raw = {
        "publication-number": "x-2026",
        "publication-date": "2026-01-01",
        "tender-value": ["", None, "n/a", "1500.50"],
    }
    n = parse_notice(raw)
    assert n.lot_values == [1500.50]


def test_parse_notice_raises_without_publication_number():
    with pytest.raises(TEDError, match="publication-number"):
        parse_notice({"publication-date": "2026-01-01"})


def test_lang_dict_falls_back_to_english_then_any():
    """When SWE is absent, prefer ENG, then anything."""
    n = parse_notice(
        {
            "publication-number": "x-2026",
            "publication-date": "2026-01-01",
            "buyer-name": {"eng": ["English Buyer"], "deu": ["German Buyer"]},
        }
    )
    assert n.buyer_name == "English Buyer"


def test_lang_dict_any_language_fallback():
    n = parse_notice(
        {
            "publication-number": "x-2026",
            "publication-date": "2026-01-01",
            "buyer-name": {"deu": ["Nur Deutsch"]},
        }
    )
    assert n.buyer_name == "Nur Deutsch"


# ---------------------------------------------------------------------------
# Real-fixture round-trip
# ---------------------------------------------------------------------------


def test_real_fixture_parses_three_notices():
    payload = json.loads(SAMPLE.read_text())
    notices = [parse_notice(n) for n in payload["notices"]]
    assert len(notices) == 3
    # Every notice has the basic fields
    for n in notices:
        assert n.publication_number
        assert n.publication_date
        assert n.notice_type == "can-standard"
    # The known winner from the real data
    winner_names = {n.winner_name for n in notices}
    assert "Elms Mekaniska AB" in winner_names


def test_real_fixture_handles_multilot_with_mostly_zeros():
    """The second notice in the real fixture has tender-value
    ['489','0','0','0','0','0','0','0','0'] — verify that's filtered correctly.
    """
    payload = json.loads(SAMPLE.read_text())
    # Find the notice with the 9-lot value array
    multilot = next(
        parse_notice(n)
        for n in payload["notices"]
        if n.get("tender-value") and len(n["tender-value"]) > 1
    )
    # 1 disclosed lot (489), 8 zeros filtered
    assert multilot.lot_values == [489.0]
    assert multilot.total_value == 489.0


# ---------------------------------------------------------------------------
# TEDClient.search_award_notices — mocked HTTP
# ---------------------------------------------------------------------------


def _mock_response(payload: dict, status: int = 200) -> Mock:
    m = Mock(status_code=status)
    m.json = Mock(return_value=payload)
    m.text = json.dumps(payload)
    return m


def test_search_returns_parsed_notices_single_page():
    session = Mock()
    payload = json.loads(SAMPLE.read_text())
    # No iterationNextToken on the response → only one page yielded
    payload.pop("iterationNextToken", None)
    session.post.return_value = _mock_response(payload)

    client = TEDClient(session=session)
    notices = list(client.search_award_notices("SWE", date(2025, 1, 1)))

    assert len(notices) == 3
    # POST'd to the right URL
    session.post.assert_called_once()
    url = session.post.call_args[0][0]
    assert "/v3/notices/search" in url


def test_search_respects_max_notices_cap():
    """Even if the response has more, max_notices truncates the iteration."""
    session = Mock()
    payload = json.loads(SAMPLE.read_text())
    payload.pop("iterationNextToken", None)
    session.post.return_value = _mock_response(payload)

    client = TEDClient(session=session)
    notices = list(
        client.search_award_notices("SWE", date(2025, 1, 1), max_notices=2)
    )
    assert len(notices) == 2


def test_search_follows_iteration_token_across_pages():
    """Two-page scenario: first page has token, second page does not.
    Verify second POST carries the iterationNextToken from first."""
    session = Mock()
    payload1 = json.loads(SAMPLE.read_text())
    payload1["iterationNextToken"] = "TOKEN-ABC"
    payload2 = {"notices": [], "totalNoticeCount": 3}  # empty → end
    session.post.side_effect = [
        _mock_response(payload1),
        _mock_response(payload2),
    ]
    # Force pagination to actually happen by using a small page_size
    # equal to the fixture size. Our fixture has 3 notices, so page_size=3
    # plus a token means "keep going."
    client = TEDClient(session=session)
    notices = list(
        client.search_award_notices("SWE", date(2025, 1, 1), page_size=3)
    )
    assert len(notices) == 3  # only first page has notices
    # Two POSTs total
    assert session.post.call_count == 2
    # Second POST carries the token
    second_call_body = session.post.call_args_list[1][1]["json"]
    assert second_call_body["iterationNextToken"] == "TOKEN-ABC"


def test_search_stops_when_partial_page_returned():
    """Fewer results than page_size = last page, even with no token logic."""
    session = Mock()
    payload = json.loads(SAMPLE.read_text())
    # 3 notices returned but page_size=10 means partial → stop
    session.post.return_value = _mock_response(payload)
    client = TEDClient(session=session)
    notices = list(
        client.search_award_notices("SWE", date(2025, 1, 1), page_size=10)
    )
    assert len(notices) == 3
    # Only one POST — we detected the partial page and stopped
    assert session.post.call_count == 1


def test_search_raises_on_http_error():
    session = Mock()
    session.post.return_value = _mock_response(
        {"message": "bad request", "status": 400}, status=400
    )
    client = TEDClient(session=session)
    with pytest.raises(TEDError, match="HTTP 400"):
        list(client.search_award_notices("SWE", date(2025, 1, 1)))


def test_search_skips_malformed_notice_in_otherwise_good_page():
    """A single bad notice shouldn't tank the whole iteration."""
    session = Mock()
    payload = {
        "notices": [
            {"publication-number": "good-1", "publication-date": "2026-01-01"},
            {"no-id-here": "bad"},  # missing publication-number
            {"publication-number": "good-2", "publication-date": "2026-01-02"},
        ],
    }
    session.post.return_value = _mock_response(payload)
    client = TEDClient(session=session)
    notices = list(client.search_award_notices("SWE", date(2025, 1, 1)))
    # Two valid notices yielded; bad one logged and skipped
    assert [n.publication_number for n in notices] == ["good-1", "good-2"]


def test_search_rejects_invalid_page_size():
    client = TEDClient(session=Mock())
    with pytest.raises(TEDError, match="page_size"):
        list(client.search_award_notices("SWE", date(2025, 1, 1), page_size=0))
    with pytest.raises(TEDError, match="page_size"):
        list(client.search_award_notices("SWE", date(2025, 1, 1), page_size=251))


def test_search_builds_expected_query_string():
    """The TED expert-query grammar is brittle; lock the canonical form."""
    session = Mock()
    session.post.return_value = _mock_response({"notices": []})
    client = TEDClient(session=session)
    list(client.search_award_notices("NOR", date(2025, 3, 15)))
    body = session.post.call_args[1]["json"]
    assert "place-of-performance IN (NOR)" in body["query"]
    assert "notice-type IN (can-standard)" in body["query"]
    assert "publication-date >= 20250315" in body["query"]
    assert body["scope"] == "ACTIVE"
    assert body["paginationMode"] == "ITERATION"
    assert body["onlyLatestVersions"] is True


def test_default_fields_includes_winner_and_value():
    """Regression guard: the field set is part of the public API contract.
    Forgetting winner-name would silently zero out the supplier signal."""
    assert "winner-name" in DEFAULT_FIELDS
    assert "tender-value" in DEFAULT_FIELDS
    assert "tender-value-cur" in DEFAULT_FIELDS
    assert "classification-cpv" in DEFAULT_FIELDS
    assert "buyer-name" in DEFAULT_FIELDS


# ---------------------------------------------------------------------------
# Slow live integration — only with `pytest -m slow`
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_live_ted_returns_recent_se_award_notices():
    """One live request to catch upstream schema drift."""
    client = TEDClient()
    notices = list(
        client.search_award_notices(
            "SWE",
            date(2025, 1, 1),
            page_size=5,
            max_notices=5,
        )
    )
    assert len(notices) == 5
    # At least one should have a parseable winner name
    assert any(n.winner_name for n in notices)
