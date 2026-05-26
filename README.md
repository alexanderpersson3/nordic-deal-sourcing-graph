# Nordic Deal Sourcing Graph

> Ranks acquisition / investment targets from **public Nordic & EU data** —
> procurement contracts, ownership structure, legal identifiers, and change
> events — then drafts a first sourcing memo. A rifle scope, not a CSV dump.

![License](https://img.shields.io/badge/code-MIT-green)
![Status](https://img.shields.io/badge/status-planned-lightgrey)

## Why this matters

PE, corp dev, and private-credit teams all fight the same fight: find the target
before the market prices it. EQT built Motherbrain to do exactly this and treats
an 18–24 month tech lead as a moat. This repo is the Nordic angle that most
candidates never touch — it fuses *public* data sources few people use well into a
ranked, explainable target list. That's the differentiator between "another AI
builder with American CSVs" and someone who speaks the local market.

## Research basis

- **Cao et al. (EQT Motherbrain), "Beyond Gut Feel," ICANN 2024** — framing deal
  sourcing as multivariate time-series classification of company trajectories.
- **ML-in-M&A thesis (Aalto, surfaced):** *Predicting Merger and Acquisition
  Outcomes: A Machine Learning Approach* —
  [aaltodoc](https://aaltodoc.aalto.fi/bitstreams/07272e9c-f49d-4907-b866-9cc7f76d5a12/download)
- **Government-contract signal literature** — public procurement carries both a
  pricing signal and an information signal about firm health and momentum.
- **Master's thesis to reverse-engineer (surfaced — read & vet next):**
  Aalto, *Predicting venture-capital-backed start-up success with machine
  learning* —
  [aaltodoc](https://aaltodoc.aalto.fi/server/api/core/bitstreams/1341f502-9ed6-4ca1-b8a4-04c97b09a5fc/content)

  *Math we're stealing:* the trajectory features and classifier that score a
  company's odds of IPO/acquisition — Motherbrain's "Beyond Gut Feel" idea, made
  reproducible on public data.

- **Frontier to push beyond (2025–2026):** the LLM multi-agent investment-analysis
  wave (e.g. [arXiv 2602.00082](https://arxiv.org/abs/2602.00082)) applied to
  public-data target ranking. *(A dedicated 2025+ deal-sourcing thesis is the open
  gap — flagged for the direct-repository pull.)*

**Hypothesis:** ownership vacuums, contract-win momentum, and entity-graph
structure are leading, public, and underused signals for sourcing — legible long
before a banker's teaser lands in the inbox.

## Data

| Source | Provides | Cost | License caveat |
|---|---|---|---|
| TED (eForms / historical CSV) | EU public contracts | Free | Open |
| Upphandlingsmyndigheten | Swedish procurement stats | Free | Open data |
| Bolagsverket open data | Company / ownership data | Free | Open |
| GLEIF | LEI entity identifiers | Free | Open |

> **License watch:** OpenSanctions code is MIT but its *dataset* is non-commercial
> — fine for a hiring portfolio, swap before any commercial use.

## System design

```mermaid
flowchart LR
    A[TED contracts] --> G[Entity graph]
    B[Bolagsverket ownership] --> G
    C[GLEIF LEIs] --> G
    G --> D[Target scoring / ranking]
    D --> E[Interpretable sourcing memo]
```

## Results

*(MVP target)* A graph-ranked target priority list benchmarked against a naive
filter, with an interpretable score (why this target surfaced) and an
auto-drafted one-page memo per top candidate.

## Risks & limitations

Entity-resolution errors · data freshness · coverage gaps for private firms ·
correlation ≠ acquirability · dataset licensing. Stated up front.

## What I'd build next for a real firm

1. Sector-specific scoring models tuned to the firm's mandate.
2. Real-time change-event alerts (new contracts, ownership shifts, filings).
3. Integration with the CRM / pipeline so a flagged target becomes a task.

## Reproducibility

```bash
pip install -r requirements.txt
python -m nordic_deal_graph.build --country SE --sector software
pytest
```

---

*Built to the standards in [`PORTFOLIO_POLICY.md`](../PORTFOLIO_POLICY.md).*
