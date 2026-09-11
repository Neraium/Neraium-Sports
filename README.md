# Neraium Sports

Sports-specific applications of Neraium structural analysis. The NBA scripts and results are preserved. NFL research lives in `src/neraium_sports/nfl/`; the old `scripts/nfl/` entry points now delegate to the same CLI.

## NFL research status

**The live season is 2026. No betting edge has been established.** Earlier seasons supply training and chronological validation. The system distinguishes raw structural evidence, experimental model estimates, validated edge, and bet grade. Missing data or insufficient evidence produces **PASS**.

The pipeline builds historical team-game measurements, constructs pre-decision matchup snapshots, imports timestamped odds, runs weekly walk-forward comparisons, generates an upcoming-slate board, and tracks frozen recommendations and settlements in an append-only ledger. It does not place bets.

## Setup

Python 3.11+ is required. The tested dependency versions are pinned separately from the existing NBA requirements:

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements-nfl.lock
uv pip install --no-deps -e .
neraium-nfl --help
pytest -q
```

With standard Python tooling, use `python3 -m venv .venv`, activate it, then `python -m pip install -r requirements-nfl.lock` and `python -m pip install --no-deps -e .`. NBA setup remains `pip install -r requirements.txt`.

## Historical build and structural analysis

```bash
neraium-nfl build \
  --seasons 2021 2022 2023 2024 2025 2026 \
  --raw-dir data/raw/nfl/2026-09-11 \
  --out data/processed/nfl/build-2026-09-11

neraium-nfl analyze \
  --build data/processed/nfl/build-2026-09-11 \
  --decision-hours 24 \
  --out data/processed/nfl/analysis-2026-09-11
```

Use a **new raw directory when refreshing** live data. Existing source snapshots are checksum-verified and reused, never refreshed silently. Every output directory must be new. Repeating a build from the same cached inputs produces the same team-game data. Manifests record source hashes, source URLs/retrieval times in raw sidecars, code hash, dependency versions, configuration, and output hashes. Large data and personal ledgers are git-ignored.

The first requested season warms up the expected-points estimator: its EPA fields are missing, not zero. Use contiguous earlier seasons for a useful training history. REG and all playoff rounds are included; season 2026 includes its January/February 2027 playoffs when the source publishes them. Unknown kickoff times fail validation instead of receiving invented timestamps. Canceled/unfinished games have no outcome measurements.

Outputs:

- `games.parquet`: schedule, kickoff in UTC, outcome labels, neutral-site flag and availability boundary.
- `team_games.parquet`: completed offensive/defensive measurements; **post-game facts, not ready-made pregame predictors**.
- `market_references.csv`: untimed historical spread/total/moneyline references; unavailable prices stay missing.
- `quality.json`, `manifest.json`: missingness, temporal assumptions and provenance.
- Analysis `matchups.parquet`: per-game pre-decision team states, matchup features and separately named outcome labels. Models use an explicit predictor allowlist.

## Market data

nflverse schedules contain historical lines and prices, but do not supply reliable quote observation timestamps. Those lines are reference-only. They cannot be promoted to executable quotes by assuming that a close was available 24 hours before kickoff. [nflverse schedule dictionary](https://raw.githubusercontent.com/nflverse/nflreadr/main/data-raw/dictionary_schedules.csv)

Provide CSV/parquet with these columns:

```csv
game_id,market,side,line,price,observed_at,book,source,is_closing
2026_01_BUF_HOU,spread,home,-3,-110,2026-09-11T12:00:00Z,example,SYNTHETIC_EXAMPLE,false
2026_01_BUF_HOU,spread,away,3,-110,2026-09-11T12:00:00Z,example,SYNTHETIC_EXAMPLE,false
```

This example illustrates the schema and **is not a real quote**. `market` is `spread`, `total`, or `moneyline`; sides are `home/away` or `over/under`. Spread `line` is the handicap applied to the selected team, totals use the common points threshold, moneylines use `0`. Prices are American odds. All timestamps require timezones. Optional `quote_updated_at` preserves bookmaker update time and also participates in freshness checks.

A fixed book and complete simultaneous two-sided quote are required. Both sides must refer to the same threshold; stale quotes, unknown games, duplicate/conflicting snapshots and post-kickoff observations are rejected or excluded. No missing price defaults to -110. A closing flag does not override the decision cutoff. CLV requires a later, verified, same-book closing quote before kickoff; an arbitrary last observation is not automatically a close.

### The Odds API adapter

The built-in adapter supports live and historical v4 snapshots. Historical access requires an appropriate provider subscription; calls consume its quota. Set `ODDS_API_KEY` in your shell or secret manager. Keys are excluded from files and error messages. [Provider API documentation](https://the-odds-api.com/liveapi/guides/v4/)

```bash
# Fetch one live 2026 snapshot. No --at means a current request.
neraium-nfl odds \
  --games data/processed/nfl/build-2026-09-11/games.parquet \
  --book fanduel --out data/raw/nfl/odds-live-2026-09-11

# Fetch a historical snapshot at or before a specified decision time.
neraium-nfl odds \
  --games data/processed/nfl/build-2026-09-11/games.parquet \
  --book fanduel --at 2023-10-01T16:00:00Z \
  --out data/raw/nfl/odds-historical-example
```

For a full backfill, generate the requested decision timestamps and inspect the count before spending provider quota:

```bash
python - <<'PY'
import json
import pandas as pd
m = pd.read_parquet('data/processed/nfl/analysis-2026-09-11/matchups.parquet')
m = m[(m.season >= 2022) & (m.season <= 2025)]
dates = sorted({t.isoformat() for t in m.decision_at})
with open('data/raw/nfl/historical-dates.json', 'x') as f:
    json.dump(dates, f, indent=2)
print(len(dates), 'historical requests, each requesting three markets from one book')
PY

neraium-nfl odds \
  --games data/processed/nfl/build-2026-09-11/games.parquet \
  --book fanduel --dates data/raw/nfl/historical-dates.json \
  --out data/raw/nfl/odds-backfill-2026-09-11
```

The command saves raw responses, normalized `quotes.parquet`, a rejection/coverage report and a manifest. Historical observations use the provider snapshot timestamp. Live observations use actual retrieval time, never the earlier bookmaker update. No snapshots are automatically certified as closing lines. For offline imports use `--snapshots snapshot-0000.json snapshot-0001.json`; the expected envelope is `{ "retrieved_at": "…Z", "requested_at": "…Z", "payload": <provider response> }`. Remove `requested_at` for a live-response envelope. Saved raw responses can be reimported after an interrupted collection without calling the provider again.

## Walk-forward backtest

```bash
neraium-nfl backtest \
  --analysis data/processed/nfl/analysis-2026-09-11 \
  --quotes data/raw/nfl/odds-backfill-2026-09-11/quotes.parquet \
  --book fanduel --max-quote-age-hours 24 \
  --out results/nfl/runs/backtest-2026-09-11
```

Omitting `--quotes` is supported: it writes a clear **no eligible market evidence** report, with null ROI rather than fictional bets. It does not execute an untimed closing-line benchmark.

`predictions.parquet` retains OOS estimates, training cutoff/count, chosen quote, experimental edge, prior evidence, grade, outcome, units and available CLV. `report.json` compares market-implied probabilities, football features plus market, and football/market plus Neraium structure. It reports ATS, totals and moneyline samples, wins/losses/pushes, hit rate, net units, ROI, Brier score, log loss, calibration bins, CLV coverage, and breakdowns by market, season, edge bucket, structural bucket and grade. Diagnostic candidates include PASS; actual evidence-approved selections are reported separately. There is no random split or hyperparameter/ROI search.

## Current 2026 slate

Combine historical and newly fetched live quotes into one validated input if model evidence is available:

```bash
python - <<'PY'
import pandas as pd
old = pd.read_parquet('data/raw/nfl/odds-backfill-2026-09-11/quotes.parquet')
new = pd.read_parquet('data/raw/nfl/odds-live-2026-09-11/quotes.parquet')
pd.concat([old, new], ignore_index=True).drop_duplicates().to_parquet(
    'data/raw/nfl/quotes-through-2026-09-11.parquet', index=False)
PY

neraium-nfl board \
  --build data/processed/nfl/build-2026-09-11 \
  --analysis data/processed/nfl/analysis-2026-09-11 \
  --quotes data/raw/nfl/quotes-through-2026-09-11.parquet \
  --book fanduel --days 7 \
  --out results/nfl/runs/board-2026-09-11
```

`--as-of` defaults to the actual current UTC time. For reproducible review, pass an explicit time such as `--as-of 2026-09-11T12:00:00Z`. Choose a fresh output path each run. The board shows upcoming matchups, market/side/line/price, both structural states, matchup evidence, validated edge if supported, grade/PASS and evidence count/reason. Missing live quotes can display clearly labeled **REFERENCE_ONLY_UNTIMED** lines, never actionable recommendations. At the beginning of 2026 there is insufficient in-season structural history: the system intentionally passes rather than assuming roster continuity from 2025.

`board.csv` is the readable output. `recommendations.json` preserves model details for review/tracking; research estimates there remain explicitly experimental when the grade is PASS. Models and evidence are rebuilt from the historical inputs, not loaded from an unaudited model pickle.

## Bet tracking

Record a specific frozen board recommendation; use `--paper` for diagnostic observations or PASS:

```bash
neraium-nfl record \
  --ledger data/nfl/bets.sqlite \
  --recommendations results/nfl/runs/board-2026-09-11/recommendations.json \
  --game-id 2026_01_BUF_HOU --market spread --paper
```

The command returns a `bet_id`. If no model estimate exists, the board has no recordable recommendation. A graded selection can be tracked without `--paper`; this records the selection only and does not submit a wager. All evaluations risk one flat unit.

```bash
# Example scores only: replace with verified final scores and their source.
neraium-nfl settle \
  --ledger data/nfl/bets.sqlite --bet-id REPLACE_WITH_RETURNED_ID \
  --home-score 24 --away-score 20 --at 2026-09-14T02:00:00Z \
  --source 'verified final-score source'

neraium-nfl ledger --ledger data/nfl/bets.sqlite \
  --out results/nfl/runs/ledger-export-2026-09-14.json
```

For CLV settlement add `--quotes PATH --games data/processed/nfl/build-2026-09-11/games.parquet`. For cancellations add `--void`; returns are zero. Ties push a two-way moneyline; three-way tie markets are not supported. The ledger stores quote/decision/record timestamps, game, market, side, line, price, model probability, research/validated edge, grade, model/run identity, units, results and CLV. Recommendations are immutable; settlement is a separate event. Duplicate identical events are idempotent; conflicting rewrites fail. SQLite update/delete guards and an exported hash-chain check protect against accidental mutation. This is an audit trail, not a cryptographically signed third-party record.

## Scientific boundaries

See [NFL methodology](docs/nfl-methodology.md) for exact feature definitions, timing assumptions, models, grading thresholds and limitations, and [validation record](docs/nfl-validation.md) for what was actually exercised. All new tests are offline and synthetic unless identified as a real-data smoke run. Synthetic returns must never be cited as evidence of NFL edge.
