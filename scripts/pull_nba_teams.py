import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

SEASON = "2025-26"

TARGET_TEAMS = {
    "Oklahoma City Thunder",
    "Cleveland Cavaliers",
    "Philadelphia 76ers",
}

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

    df["EFG_PCT"] = (df["FGM"] + 0.5 * df["FG3M"]) / df["FGA"]
    df["TOV_RATE"] = df["TOV"] / (df["FGA"] + 0.44 * df["FTA"] + df["TOV"])
    df["FT_RATE"] = df["FTA"] / df["FGA"]
    df["NET_MARGIN"] = df["PLUS_MINUS"]

    keep = [
        "TEAM_ID", "TEAM_NAME", "GAME_ID", "GAME_DATE", "MATCHUP", "WL",
        "PTS", "PLUS_MINUS", "FGM", "FGA", "FG3M", "FG3A",
        "FTM", "FTA", "OREB", "DREB", "REB", "AST", "STL",
        "BLK", "TOV", "PF", "EFG_PCT", "TOV_RATE", "FT_RATE", "NET_MARGIN",
    ]

    out = df[keep]
    out.to_csv("data/raw/nba_thunder_cavs_76ers.csv", index=False)

    print(out[["TEAM_NAME", "GAME_DATE", "MATCHUP", "WL", "PTS", "PLUS_MINUS"]].head(20))
    print("\nSaved: data/raw/nba_thunder_cavs_76ers.csv")

if __name__ == "__main__":
    main()
