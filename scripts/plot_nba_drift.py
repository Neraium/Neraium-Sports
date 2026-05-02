import os
import pandas as pd
import matplotlib.pyplot as plt

INPUT = "data/processed/nba_drift_results.csv"
OUTDIR = "results/nba_drift_charts"

os.makedirs(OUTDIR, exist_ok=True)

df = pd.read_csv(INPUT)
df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

for team, team_df in df.groupby("TEAM_NAME"):
    team_df = team_df.sort_values("GAME_DATE").copy()
    team_df["game_number"] = range(1, len(team_df) + 1)

    plt.figure(figsize=(12, 6))
    plt.plot(team_df["game_number"], team_df["structural_drift_score"], marker="o")
    plt.axhline(2.0, linestyle="--", label="WATCH")
    plt.axhline(3.0, linestyle="--", label="ALERT")

    losses = team_df[team_df["WL"] == "L"]
    plt.scatter(losses["game_number"], losses["structural_drift_score"], marker="x", s=80, label="Loss")

    plt.title(f"{team} Structural Drift")
    plt.xlabel("Game Number")
    plt.ylabel("Structural Drift Score")
    plt.legend()
    plt.tight_layout()

    filename = team.lower().replace(" ", "_") + "_drift.png"
    path = os.path.join(OUTDIR, filename)
    plt.savefig(path, dpi=160)
    plt.close()

    print(f"Saved {path}")
