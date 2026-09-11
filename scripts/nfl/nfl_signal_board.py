from pathlib import Path
import os

import pandas as pd

SEASON = int(os.getenv("NFL_SEASON", "2026"))
INPUT = Path(f"data/processed/nfl_{SEASON}_drift_results.csv")
OUTPUT = Path(f"results/nfl_{SEASON}_signal_board.csv")


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Missing {INPUT}. Run scripts/nfl/run_nfl_drift.py first."
        )

    df = pd.read_csv(INPUT)
    latest = (
        df.sort_values(["WEEK", "GAME_ID"])
        .groupby("TEAM", sort=True)
        .tail(1)
        .copy()
    )

    latest["form_score"] = (
        latest["EPA_PER_PLAY_ROLL3"].fillna(0) * 4.0
        + latest["SUCCESS_RATE_ROLL3"].fillna(0) * 2.0
        + latest["POINT_DIFF_ROLL3"].fillna(0) / 7.0
        - latest["TURNOVER_RATE_ROLL3"].fillna(0) * 3.0
    )

    cols = [
        "TEAM",
        "WEEK",
        "OPPONENT",
        "HOME",
        "POINT_DIFF",
        "EPA_PER_PLAY_ROLL3",
        "SUCCESS_RATE_ROLL3",
        "YARDS_PER_PLAY_ROLL3",
        "TURNOVER_RATE_ROLL3",
        "structural_drift_score",
        "drift_velocity",
        "drift_accum_3",
        "state",
        "form_score",
    ]

    board = latest[cols].sort_values(
        ["structural_drift_score", "form_score"], ascending=[False, False]
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    board.to_csv(OUTPUT, index=False)

    print("\nNERAIUM NFL SIGNAL BOARD")
    print(board.to_string(index=False))
    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
