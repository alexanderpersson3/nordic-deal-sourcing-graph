"""ndsg — Nordic Deal Sourcing Graph CLI.

Default command::

    ndsg scan --country SE --months 12 --top 20 --out data/sample/

Pipeline:
    1. Query TED v3 for can-standard notices in the selected country
       over the look-back window. Pagination via iteration token.
    2. Aggregate by supplier (normalize_supplier_name groups variants).
    3. Score + rank with the chosen weight profile.
    4. Write three artifacts:
         ranked_targets.csv      — top-K rows with all features + sub-scores
         ranked_targets.png      — horizontal bar chart of top-K composites
         supplier_memo_top1.md   — one-page sourcing memo for #1

The CLI also caches the raw TED response as JSON-Lines so re-runs against
the same window are instant and reproducible.
"""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import click
from dotenv import load_dotenv

from .aggregation import SupplierSnapshot, aggregate_suppliers
from .scoring import (
    RankedTarget,
    WeightProfile,
    memo_for_target,
    rank_targets,
    targets_to_dataframe,
)
from .ted import Notice, TEDClient, parse_notice


logger = logging.getLogger("ndsg")


# TED uses 3-letter ISO country codes. Common Nordic mappings:
_COUNTRY_ALIAS: dict[str, str] = {
    "SE": "SWE", "NO": "NOR", "FI": "FIN", "DK": "DNK", "IS": "ISL",
    "SWE": "SWE", "NOR": "NOR", "FIN": "FIN", "DNK": "DNK", "ISL": "ISL",
}


def _resolve_country(c: str) -> str:
    code = _COUNTRY_ALIAS.get(c.upper())
    if not code:
        raise click.ClickException(
            f"Unknown country code {c!r}. Use SE/NO/FI/DK/IS or 3-letter SWE/NOR/FIN/DNK/ISL."
        )
    return code


def _fetch_notices(
    country: str,
    since: date,
    max_notices: int,
    cache_path: Path,
    use_cache: bool,
) -> list[Notice]:
    """Fetch from TED or load from cache, returning parsed Notice objects."""
    if use_cache and cache_path.exists():
        logger.info("Loading cached notices from %s", cache_path)
        notices: list[Notice] = []
        with cache_path.open() as f:
            for line in f:
                raw = json.loads(line)
                try:
                    notices.append(parse_notice(raw))
                except Exception as exc:
                    logger.warning("Skipping cached row: %s", exc)
        logger.info("Loaded %d cached notices", len(notices))
        return notices

    # Live fetch
    client = TEDClient()
    notices = []
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Stream to cache as we go so a long fetch interrupted mid-way still
    # leaves a usable partial cache for `--offline`.
    with cache_path.open("w") as f:
        for n in client.search_award_notices(
            country=country, since=since, max_notices=max_notices
        ):
            notices.append(n)
            # Write the model dump back as JSON for re-load
            f.write(n.model_dump_json() + "\n")
            if len(notices) % 100 == 0:
                logger.info("Fetched %d notices...", len(notices))
    logger.info("Fetched %d notices total; cached to %s", len(notices), cache_path)
    return notices


def _write_bar_chart(
    targets: list[RankedTarget], out_path: Path, top_k: int = 20
) -> None:
    """Horizontal bar chart of top-K composite scores, colored by momentum."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = targets[:top_k]
    if not top:
        logger.warning("No targets to chart; skipping bar chart.")
        return

    names = [t.display_name[:40] for t in top]  # truncate long legal names
    scores = [t.composite_score for t in top]
    # Color by momentum: >1.2 green (accelerating), 0.8-1.2 amber, <0.8 red
    colors = [
        "#2ca02c" if t.monthly_rate_ratio > 1.2
        else "#d62728" if t.monthly_rate_ratio < 0.8
        else "#ff9f1c"
        for t in top
    ]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(top))))
    ax.barh(names, scores, color=colors)
    ax.set_xlabel("Composite target-priority score (0-1)")
    ax.set_title(
        f"Top {len(top)} ranked Nordic deal-sourcing targets "
        f"(profile: {top[0].profile})"
    )
    ax.invert_yaxis()  # highest at top
    # Legend for color coding
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(color="#2ca02c", label="accelerating (rate ratio > 1.2)"),
            Patch(color="#ff9f1c", label="steady (0.8-1.2)"),
            Patch(color="#d62728", label="decelerating (< 0.8)"),
        ],
        loc="lower right",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Wrote bar chart to %s", out_path)


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Verbose logging")
def main(verbose: bool) -> None:
    """ndsg — Nordic Deal Sourcing Graph CLI."""
    load_dotenv()
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


@main.command()
@click.option(
    "--country",
    default="SE",
    help="Country to scan (SE/NO/FI/DK/IS or 3-letter ISO).",
)
@click.option(
    "--months",
    default=6,
    type=int,
    help="Long look-back window in months (default 6). NOTE: TED v3 only "
    "carries notices from ~early 2026 due to eForms transition — older "
    "windows return sparse data.",
)
@click.option(
    "--momentum-months",
    default=1,
    type=int,
    help="Short momentum window in months (default 1). Momentum ratio = "
    "(rate over this window) / (rate over --months window).",
)
@click.option(
    "--max-notices",
    default=3000,
    type=int,
    help="Cap on TED notices fetched. Default 3000 covers full SE 6mo volume.",
)
@click.option(
    "--top",
    "top_k",
    default=20,
    type=int,
    help="How many ranked targets to write to artifacts.",
)
@click.option(
    "--profile",
    type=click.Choice(["balanced", "momentum_led", "scale_led"]),
    default="balanced",
    help="Scoring weight profile.",
)
@click.option(
    "--min-contracts",
    default=2,
    type=int,
    help="Drop suppliers with fewer than this many 12mo contracts.",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path("data/cache"),
    help="Where the raw TED response is cached (JSON Lines).",
)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path("data/sample"),
    help="Where to write artifacts.",
)
@click.option(
    "--offline",
    is_flag=True,
    help="Use cached TED notices instead of re-fetching from live API.",
)
def scan(
    country: str,
    months: int,
    momentum_months: int,
    max_notices: int,
    top_k: int,
    profile: str,
    min_contracts: int,
    cache_dir: Path,
    out_dir: Path,
    offline: bool,
) -> None:
    """Scan TED, score suppliers, and write ranked-target artifacts."""
    iso3 = _resolve_country(country)
    today = date.today()
    since = today - timedelta(days=months * 30)
    logger.info(
        "Scanning %s award notices since %s (look-back %d months, max %d)",
        iso3,
        since,
        months,
        max_notices,
    )

    cache_path = cache_dir / f"ted_{iso3.lower()}_since_{since.strftime('%Y%m%d')}.jsonl"
    notices = _fetch_notices(
        country=iso3,
        since=since,
        max_notices=max_notices,
        cache_path=cache_path,
        use_cache=offline,
    )
    if not notices:
        raise click.ClickException(
            "No notices returned. Check country/window or remove --offline."
        )

    snapshots: list[SupplierSnapshot] = aggregate_suppliers(
        notices,
        as_of=today,
        window_months=months,
        momentum_window_months=momentum_months,
    )
    logger.info(
        "Aggregated %d unique suppliers (window %dmo, momentum %dmo)",
        len(snapshots), months, momentum_months,
    )

    targets: list[RankedTarget] = rank_targets(
        snapshots, profile=profile, min_contracts=min_contracts  # type: ignore[arg-type]
    )
    logger.info(
        "Ranked %d suppliers (filtered to >= %d 12mo contracts)",
        len(targets),
        min_contracts,
    )
    if not targets:
        raise click.ClickException(
            f"No suppliers met min-contracts={min_contracts}. Lower threshold or widen window."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    df = targets_to_dataframe(targets[:top_k])
    csv_path = out_dir / "ranked_targets.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Wrote ranked-targets CSV (%d rows) to %s", len(df), csv_path)

    chart_path = out_dir / "ranked_targets.png"
    _write_bar_chart(targets, chart_path, top_k=top_k)

    memo_path = out_dir / "supplier_memo_top1.md"
    memo_path.write_text(memo_for_target(targets[0]))
    logger.info("Wrote sourcing memo for #1 (%s) to %s", targets[0].display_name, memo_path)

    # Console headline
    click.echo("\n=== Top-10 ranked targets ===")
    click.echo(
        df[
            [
                "rank",
                "display_name",
                "contract_count_12mo",
                "contract_count_3mo",
                "monthly_rate_ratio",
                "composite_score",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )
    click.echo(f"\nUniverse: {len(snapshots)} suppliers · {len(notices)} notices · "
               f"profile={profile} · written to {out_dir}/")


if __name__ == "__main__":  # pragma: no cover
    main()
