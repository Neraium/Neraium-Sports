# Neraium Sports

Sports-specific applications of Neraium structural analysis.

## NFL

The NFL pipeline is isolated under `scripts/nfl/` so the existing NBA work remains intact.

### What it does

1. Pulls season play-by-play data from nflverse.
2. Aggregates each game into team-level football features.
3. Builds 3-game and 5-game rolling form features.
4. Fits a Ledoit-Wolf covariance model on each team's early-season baseline.
5. Scores multivariate structural shift with Mahalanobis distance.
6. Produces a current NFL signal board.

Current football features include:

- EPA per play
- success rate
- yards per play
- turnover rate
- explosive-play rate
- early-down pass rate
- third-down conversion rate
- point differential
- rolling 3-game and 5-game form

Structural states are `BASELINE`, `ELEVATED`, `HIGH_SHIFT`, and `INSUFFICIENT_HISTORY`.

### Run it

```bash
pip install -r requirements.txt
python scripts/nfl/update_nfl_stats.py
```

The default season is 2026. Override it with:

```bash
NFL_SEASON=2025 python scripts/nfl/update_nfl_stats.py
```

Outputs are written to:

- `data/raw/nfl_<season>_pbp.parquet`
- `data/processed/nfl_<season>_team_features.csv`
- `data/processed/nfl_<season>_drift_results.csv`
- `results/nfl_<season>_signal_board.csv`

### Important boundary

The current NFL version is a structural team-state engine. It does not yet claim betting edge, expected value, calibrated win probability, spread-cover probability, or staking recommendations. Those require a separate market-validation layer with historical closing lines and out-of-sample testing.
