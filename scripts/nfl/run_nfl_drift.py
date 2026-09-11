from pathlib import Path
import os

import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis
from sklearn.covariance import LedoitWolf

SEASON = int(os.getenv("NFL_SEASON", "2026"))
INPUT = Path(f"data/processed/nfl_{SEASON}_team_features.csv")
OUTPUT = Path(f"data/processed/nfl_{SEASON}_drift_results.csv")

FEATURES = [
    "EPA_PER_PLAY",
    "SUCCESS_RATE",
    "YARDS_PER_PLAY",
    "TURNOVER_RATE",
    "EXPLOSIVE_RATE",
    "EARLY_DOWN_PASS_RATE",
    "THIRD_DOWN_CONV_RATE",
    "POINT_DIFF",
    "EPA_PER_PLAY_ROLL3",
    "SUCCESS_RATE_ROLL3",
    "YARDS_PER_PLAY_ROLL3",
    "POINT_DIFF_ROLL3",
]

BASELINE_GAMES = int(os.getenv("NFL_BASELINE_GAMES", "6"))
ELEVATED_THRESHOLD = float(os.getenv("NFL_ELEVATED_THRESHOLD", "2.0"))
HIGH_SHIFT_THRESHOLD = float(os.getenv("NFL_HIGH_SHIFT_THRESHOLD", "3.0"))


def score_team(team_df: pd.DataFrame) -> pd.DataFrame:
    team_df = team_df.sort_values(["WEEK", "GAME_ID"]).copy()
    x = team_df[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
    x = x.fillna(x.median(numeric_only=True)).fillna(0.0)

    if len(x) < BASELINE_GAMES:
        team_df["structural_drift_score"] = np.nan
        team_df["drift_velocity"] = np.nan
        team_df["drift_accum_3"] = np.nan
        team_df["state"] = "INSUFFICIENT_HISTORY"
        return team_df

    baseline = x.iloc[:BASELINE_GAMES]
    model = LedoitWolf().fit(baseline)
    mean = model.location_
    inv_cov = np.linalg.pinv(model.covariance_)

    scores = [float(mahalanobis(row.values, mean, inv_cov)) for _, row in x.iterrows()]
    states = []
    for score in scores:
        if score >= HIGH_SHIFT_THRESHOLD:
            states.append("HIGH_SHIFT")
        elif score >= ELEVATED_THRESHOLD:
            states.append("ELEVATED")
        else:
            states.append("BASELINE")

    team_df["structural_drift_score"] = scores
    team_df["drift_velocity"] = team_df["structural_drift_score"].diff().fillna(0.0)
    team_df["drift_accum_3"] = team_df["structural_drift_score"].rolling(
        3, min_periods=1
    ).sum()
    team_df["state"] = states
    return team_df


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Missing {INPUT}. Run scripts/nfl/pull_nfl_teams.py first."
        )

    df = pd.read_csv(INPUT)
    results = [score_team(group) for _, group in df.groupby("TEAM", sort=True)]
    out = pd.concat(results, ignore_index=True).sort_values(["TEAM", "WEEK", "GAME_ID"])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT, index=False)

    cols = [
        "TEAM",
        "WEEK",
        "OPPONENT",
        "POINT_DIFF",
        "EPA_PER_PLAY",
        "SUCCESS_RATE",
        "structural_drift_score",
        "drift_velocity",
        "drift_accum_3",
        "state",
    ]
    print(out[cols].groupby("TEAM", sort=True).tail(1).to_string(index=False))
    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
