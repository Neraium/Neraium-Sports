import pandas as pd

INPUT = "data/processed/nba_drift_results.csv"
OUTPUT = "results/nba_signal_board.csv"

df = pd.read_csv(INPUT)
df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

latest = (
    df.sort_values("GAME_DATE")
    .groupby("TEAM_NAME")
    .tail(1)
    .copy()
)

cols = [
    "TEAM_NAME",
    "GAME_DATE",
    "MATCHUP",
    "WL",
    "PLUS_MINUS",
    "structural_drift_score",
    "drift_velocity",
    "drift_accum_3",
    "state",
]

board = latest[cols].sort_values("structural_drift_score", ascending=False)

print("\nNERAIUM NBA SIGNAL BOARD")
print(board.to_string(index=False))

board.to_csv(OUTPUT, index=False)
print(f"\nSaved: {OUTPUT}")
