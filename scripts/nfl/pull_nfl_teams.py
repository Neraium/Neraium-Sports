import os
from pathlib import Path

import pandas as pd

SEASON = int(os.getenv("NFL_SEASON", "2026"))
PBP_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    f"pbp/play_by_play_{SEASON}.parquet"
)
RAW_OUT = Path(f"data/raw/nfl_{SEASON}_pbp.parquet")
FEATURE_OUT = Path(f"data/processed/nfl_{SEASON}_team_features.csv")


def safe_mean(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce")
    return float(values.mean()) if values.notna().any() else 0.0


def safe_rate(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").fillna(0)
    return float(values.mean()) if len(values) else 0.0


def aggregate_team_game(game: pd.DataFrame, team: str) -> pd.Series:
    game = game.sort_values("play_id").copy()
    offense = game[game["posteam"] == team].copy()
    scrimmage = offense[offense["play_type"].isin(["run", "pass"])].copy()

    if scrimmage.empty:
        scrimmage = offense.copy()

    turnovers = (
        pd.to_numeric(scrimmage.get("interception", 0), errors="coerce").fillna(0)
        + pd.to_numeric(scrimmage.get("fumble_lost", 0), errors="coerce").fillna(0)
    )

    downs = pd.to_numeric(scrimmage.get("down"), errors="coerce")
    early = scrimmage[downs.isin([1, 2])]
    pass_early = pd.to_numeric(early.get("pass", 0), errors="coerce").fillna(0)

    third = scrimmage[downs == 3]
    third_converted = pd.to_numeric(
        third.get("third_down_converted", 0), errors="coerce"
    ).fillna(0)

    yards = pd.to_numeric(scrimmage.get("yards_gained"), errors="coerce")
    explosive = (yards >= 20).astype(float) if len(yards) else pd.Series(dtype=float)

    last = game.tail(1)
    home_team = str(last["home_team"].iloc[0])
    away_team = str(last["away_team"].iloc[0])
    home_score = pd.to_numeric(last["total_home_score"], errors="coerce").iloc[0]
    away_score = pd.to_numeric(last["total_away_score"], errors="coerce").iloc[0]

    if team == home_team:
        points_for, points_against = home_score, away_score
        opponent = away_team
        home_flag = 1
    else:
        points_for, points_against = away_score, home_score
        opponent = home_team
        home_flag = 0

    return pd.Series(
        {
            "TEAM": team,
            "OPPONENT": opponent,
            "HOME": home_flag,
            "POINTS_FOR": float(points_for),
            "POINTS_AGAINST": float(points_against),
            "POINT_DIFF": float(points_for - points_against),
            "EPA_PER_PLAY": safe_mean(scrimmage.get("epa", pd.Series(dtype=float))),
            "SUCCESS_RATE": safe_rate(scrimmage.get("success", pd.Series(dtype=float))),
            "YARDS_PER_PLAY": safe_mean(yards),
            "TURNOVER_RATE": float(turnovers.sum() / max(len(scrimmage), 1)),
            "EXPLOSIVE_RATE": safe_rate(explosive),
            "EARLY_DOWN_PASS_RATE": float(pass_early.mean()) if len(pass_early) else 0.0,
            "THIRD_DOWN_CONV_RATE": float(third_converted.mean()) if len(third) else 0.0,
            "PLAYS": int(len(scrimmage)),
        }
    )


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["TEAM", "WEEK", "GAME_ID"]).copy()
    roll_cols = [
        "POINT_DIFF",
        "EPA_PER_PLAY",
        "SUCCESS_RATE",
        "YARDS_PER_PLAY",
        "TURNOVER_RATE",
        "EXPLOSIVE_RATE",
        "EARLY_DOWN_PASS_RATE",
        "THIRD_DOWN_CONV_RATE",
    ]

    for col in roll_cols:
        for window in (3, 5):
            df[f"{col}_ROLL{window}"] = df.groupby("TEAM")[col].transform(
                lambda s: s.rolling(window, min_periods=1).mean()
            )

    return df


def main() -> None:
    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    FEATURE_OUT.parent.mkdir(parents=True, exist_ok=True)

    print(f"[NFL] Loading play-by-play for {SEASON} from nflverse")
    pbp = pd.read_parquet(PBP_URL)

    required = {
        "game_id",
        "season",
        "week",
        "play_id",
        "posteam",
        "home_team",
        "away_team",
        "total_home_score",
        "total_away_score",
        "play_type",
    }
    missing = required - set(pbp.columns)
    if missing:
        raise ValueError(f"nflverse PBP is missing required columns: {sorted(missing)}")

    pbp = pbp[pbp["season"] == SEASON].copy()
    pbp.to_parquet(RAW_OUT, index=False)

    grouped = []
    for (game_id, week), game in pbp.groupby(["game_id", "week"], sort=True):
        if game.empty:
            continue

        last = game.sort_values("play_id").tail(1)
        teams = [str(last["home_team"].iloc[0]), str(last["away_team"].iloc[0])]

        for team in teams:
            row = aggregate_team_game(game, team)
            row["GAME_ID"] = game_id
            row["WEEK"] = int(week)
            grouped.append(row)

    features = pd.DataFrame(grouped)
    features = add_rolling_features(features)
    features["WIN_FLAG"] = (features["POINT_DIFF"] > 0).astype(int)
    features["LOSS_FLAG"] = (features["POINT_DIFF"] < 0).astype(int)
    features.to_csv(FEATURE_OUT, index=False)

    print(f"Saved raw PBP: {RAW_OUT}")
    print(f"Saved NFL team features: {FEATURE_OUT}")
    print(f"Teams: {features['TEAM'].nunique()} | Team-games: {len(features)}")


if __name__ == "__main__":
    main()
