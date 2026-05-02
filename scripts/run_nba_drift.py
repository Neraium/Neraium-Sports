import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from scipy.spatial.distance import mahalanobis

INPUT = "data/raw/nba_thunder_cavs_76ers.csv"
OUTPUT = "data/processed/nba_drift_results.csv"

FEATURES = [
    "PTS",
    "EFG_PCT",
    "TOV_RATE",
    "FT_RATE",
    "REB",
    "AST",
    "NET_MARGIN",
]

BASELINE_GAMES = 10
WATCH_THRESHOLD = 2.0
ALERT_THRESHOLD = 3.0


def score_team(team_df):
    team_df = team_df.sort_values("GAME_DATE").copy()
    x = team_df[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)
    x = x.fillna(x.median())

    baseline = x.iloc[:BASELINE_GAMES]
    model = LedoitWolf().fit(baseline)

    mean = model.location_
    inv_cov = np.linalg.pinv(model.covariance_)

    scores = []
    states = []

    for _, row in x.iterrows():
        vec = row.values
        drift = mahalanobis(vec, mean, inv_cov)

        if drift >= ALERT_THRESHOLD:
            state = "ALERT"
        elif drift >= WATCH_THRESHOLD:
            state = "WATCH"
        else:
            state = "STABLE"

        scores.append(float(drift))
        states.append(state)

    team_df["structural_drift_score"] = scores
    team_df["state"] = states
    team_df["drift_velocity"] = team_df["structural_drift_score"].diff().fillna(0)
    team_df["drift_accum_3"] = team_df["structural_drift_score"].rolling(3).sum().fillna(0)

    return team_df


def main():
    df = pd.read_csv(INPUT)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    results = []
    for team, team_df in df.groupby("TEAM_NAME"):
        scored = score_team(team_df)
        results.append(scored)

    out = pd.concat(results).sort_values(["TEAM_NAME", "GAME_DATE"])
    out.to_csv(OUTPUT, index=False)

    print(out[[
        "TEAM_NAME",
        "GAME_DATE",
        "MATCHUP",
        "WL",
        "PLUS_MINUS",
        "structural_drift_score",
        "drift_velocity",
        "state",
    ]].tail(30))

    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
