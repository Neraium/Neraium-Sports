import os
import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

SEASON = "2025-26"

TARGET_TEAMS = {
    "Oklahoma City Thunder",
    "Cleveland Cavaliers",
    "Philadelphia 76ers",
}

RAW_OUT = "data/raw/nba_thunder_cavs_76ers_ALL_STATS.csv"
FEATURE_OUT = "data/processed/nba_thunder_cavs_76ers_features.csv"

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

def safe_div(a, b):
    return a / b.replace(0, pd.NA)

def main():
    logs = leaguegamelog.LeagueGameLog(
        season=SEASON,
        season_type_all_star="Regular Season",
        player_or_team_abbreviation="T",
    )

    df = logs.get_data_frames()[0]
    df = df[df["TEAM_NAME"].isin(TARGET_TEAMS)].copy()

    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df = df.sort_values(["TEAM_NAME", "GAME_DATE"])

    # Save EVERYTHING from NBA API
    df.to_csv(RAW_OUT, index=False)

    # Derived useful features
    df["EFG_PCT"] = safe_div(df["FGM"] + 0.5 * df["FG3M"], df["FGA"])
    df["TOV_RATE"] = safe_div(df["TOV"], df["FGA"] + 0.44 * df["FTA"] + df["TOV"])
    df["FT_RATE"] = safe_div(df["FTA"], df["FGA"])
    df["AST_RATE_PROXY"] = safe_div(df["AST"], df["FGM"])
    df["REB_RATE_PROXY"] = safe_div(df["REB"], df["REB"].rolling(5, min_periods=1).mean())
    df["NET_MARGIN"] = df["PLUS_MINUS"]

    df["WIN_FLAG"] = (df["WL"] == "W").astype(int)
    df["LOSS_FLAG"] = (df["WL"] == "L").astype(int)

    # Rolling form stats
    for col in ["PTS", "PLUS_MINUS", "EFG_PCT", "TOV_RATE", "FT_RATE", "AST", "REB"]:
        df[f"{col}_ROLL3"] = df.groupby("TEAM_NAME")[col].transform(
            lambda x: x.rolling(3, min_periods=1).mean()
        )
        df[f"{col}_ROLL5"] = df.groupby("TEAM_NAME")[col].transform(
            lambda x: x.rolling(5, min_periods=1).mean()
        )

    df.to_csv(FEATURE_OUT, index=False)

    print("\nSaved all raw stats:")
    print(RAW_OUT)

    print("\nSaved derived feature stats:")
    print(FEATURE_OUT)

    print("\nColumns pulled:")
    for col in df.columns:
        print(col)

if __name__ == "__main__":
    main()
