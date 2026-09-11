# NFL validation record — 2026-09-11

This records checks actually executed on `feature/nfl-version`. It is not evidence of betting profitability.

## Automated validation

`pytest -q`: **41 passed**. The suite exercises feature denominators and missingness, frozen prior-season EP, pre-decision availability and season reset, future/target-row mutation invariance, deterministic structural measurements, market timestamps/signs/odds, chronological model fits, future-data-invariant OOS predictions, reproducibility, annual evidence gates and A/B/C/PASS boundaries, spread/total/moneyline settlement, push accounting, CLV direction, snapshot adapter semantics, immutable ledger events and integrity checks.

The integration test runs source build → structural matchups → all three market backtests → board → paper-ledger settlement using explicitly synthetic fixtures. It also rebuilds the dataset and verifies byte-identical team-game parquet. Synthetic price/outcome patterns exercise software branches; their returns have no evidentiary meaning.

`ruff check src/neraium_sports/nfl tests`: passed. Python compilation and installed-dependency compatibility checks passed. An NFL-only GitHub Actions workflow runs the offline tests. NBA scripts, requirements and existing results were left unchanged.

## Real nflverse smoke run

Downloaded and cached schedule/PBP sources for **2021–2026**, then built and analyzed:

| Season | Completed team-game rows |
| --- | ---: |
| 2021 | 570 |
| 2022 | 568 |
| 2023 | 570 |
| 2024 | 570 |
| 2025 | 570 |
| 2026 | 2 |
| Total | **2,850** |

The schedule contains **1,696 games**, including future 2026 games and historical playoff rounds. Unfinished/canceled games do not become completed observations. The first requested season supplies EP warmup; its EPA is missing. Live season 2026 is not replaced by a historical default.

Workspace artifacts:

```text
data/raw/nfl/research-v1/
data/processed/nfl/build-2026-final/
data/processed/nfl/analysis-2026-final/
```

These large datasets are intentionally untracked. Retain the raw snapshots locally to reproduce this exact run. Source/output hashes and dependency versions are recorded in the checked-in [build manifest](../results/nfl/validation-2026-09-11/build-manifest.json) and [analysis manifest](../results/nfl/validation-2026-09-11/analysis-manifest.json). The code hash describes the working implementation; the accompanying git revision can precede the logical commits that recorded those files.

## Market evidence and 2026 board

No `ODDS_API_KEY` or verified historical quote archive was available. The paid-provider network path was therefore **not exercised**. Historical/live adapter behavior was tested offline against provider-shaped fixtures. No quote times or prices were invented to fill the gap.

The real-data [backtest report](../results/nfl/validation-2026-09-11/backtest/report.json) reports **NO_VALIDATED_EDGE**, zero eligible quote/model observations, and null ROI/hit rate. This means *market evidence is absent*, not that structural information has been proved useless or that a betting strategy broke even.

The [2026 board](../results/nfl/validation-2026-09-11/board/board.csv), reviewed as of **2026-09-11 02:00 UTC** with a seven-day horizon, contains **15 matchups / 45 market rows**. Every row is **PASS**. Lines are explicitly `REFERENCE_ONLY_UNTIMED`; no validated edge or evidence-backed recommendation is published. Both teams' early-season structural histories are insufficient. The empty recommendations file is intentional.

To obtain actual out-of-sample return evidence, supply an audited timestamped quote archive or run the configured odds backfill, then execute the documented backtest. Results would still inherit the reconstructed historical football-data vintage limitations described in the [methodology](nfl-methodology.md). Establish a prospective archive before treating conditional retrospective evidence as operational certainty.
