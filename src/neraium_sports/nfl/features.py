"""Football measurements and as-of team snapshots; outcomes never enter snapshots."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import ALIASES
from .ep import numeric

METRICS = [
    "epa",
    "success",
    "yards",
    "explosive",
    "turnover",
    "early_pass",
    "third_down",
    "sack",
    "qb_hit",
    "rush_epa",
    "pass_epa",
]
FOOTBALL = [f"{side}_{metric}" for side in ("off", "def") for metric in METRICS] + [
    "point_diff",
    "adjusted_off_epa",
    "adjusted_def_epa",
]
# Small, nonduplicated core for covariance; rolling duplicates would overweight EPA.
STRUCTURAL = [
    "off_epa",
    "def_epa",
    "off_success",
    "def_success",
    "off_explosive",
    "def_explosive",
    "off_turnover",
    "def_sack",
    "off_early_pass",
    "point_diff",
]


def mean(s):
    return float(s.mean()) if s.notna().any() else np.nan


def efficiency(plays: pd.DataFrame) -> dict:
    p = plays[
        plays.play_type.isin(["run", "pass"])
        & numeric(plays, "down").isin([1, 2, 3, 4])
        & ~numeric(plays, "qb_kneel").eq(1)
        & ~numeric(plays, "qb_spike").eq(1)
    ].copy()
    epa = numeric(p, "epa_pit")
    yards = numeric(p, "yards_gained")
    dropback = numeric(p, "qb_dropback").eq(1)
    early = numeric(p, "down").isin([1, 2])
    third = numeric(p, "down").eq(3)
    turnovers = numeric(p, "interception") + numeric(p, "fumble_lost")
    # Explosive: pass gains >=20, rush gains >=10 yards, including scrambles as rush.
    explosive = (
        (yards >= np.where(p.play_type.eq("pass"), 20, 10))
        .astype(float)
        .where(yards.notna())
    )
    return {
        "epa": mean(epa),
        "success": mean((epa > 0).astype(float).where(epa.notna())),
        "yards": mean(yards),
        "explosive": mean(explosive),
        "turnover": mean(turnovers.clip(upper=1)),
        "early_pass": mean(numeric(p, "qb_dropback")[early]),
        "third_down": mean(numeric(p, "third_down_converted")[third]),
        "sack": mean(numeric(p, "sack")[dropback]),
        "qb_hit": mean(numeric(p, "qb_hit")[dropback]),
        "rush_epa": mean(epa[p.play_type.eq("run") & ~dropback]),
        "pass_epa": mean(epa[dropback]),
        "plays": len(p),
    }


def team_games(pbp: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    pbp = pbp.copy()
    for col in ("posteam", "defteam"):
        pbp[col] = pbp[col].replace(ALIASES)
    records = []
    indexed = games.set_index("game_id")
    for game_id, plays in pbp.groupby("game_id", sort=True):
        if game_id not in indexed.index:
            continue
        g = indexed.loc[game_id]
        if pd.isna(g.home_score) or pd.isna(g.away_score):
            continue  # Canceled, unfinished or future games have no outcome features.
        for team, opponent, home in [
            (g.home_team, g.away_team, 1),
            (g.away_team, g.home_team, 0),
        ]:
            off = efficiency(plays[plays.posteam.eq(team)])
            defense = efficiency(plays[plays.defteam.eq(team)])
            row = {
                "game_id": game_id,
                "season": int(g.season),
                "week": int(g.week),
                "team": team,
                "opponent": opponent,
                "home": home,
                "kickoff": g.kickoff,
                "available_at": g.available_at,
                "point_diff": (g.home_score - g.away_score) * (1 if home else -1),
            }
            row.update({f"off_{k}": v for k, v in off.items()})
            row.update({f"def_{k}": v for k, v in defense.items()})
            records.append(row)
    if not records:
        raise ValueError("No completed games with play-by-play")
    result = (
        pd.DataFrame(records)
        .sort_values(["kickoff", "game_id", "team"])
        .reset_index(drop=True)
    )
    # Opponent adjustment is an EPA residual against opponent's *pre-game* season mean.
    for i, row in result.iterrows():
        previous = result[
            (result.available_at < row.kickoff) & (result.season == row.season)
        ]
        opp = previous[previous.team.eq(row.opponent)]
        for own, opposing in [("off", "def"), ("def", "off")]:
            adjustment = opp[f"{opposing}_epa"].mean() if len(opp) >= 3 else np.nan
            result.loc[i, f"adjusted_{own}_epa"] = row[f"{own}_epa"] - adjustment
    return result


def history_at(data, team, season, decision_at):
    # Reset by season: no implicit assumptions about roster/coach continuity.
    return data[
        (data.team == team)
        & (data.season == season)
        & (data.available_at < decision_at)
        & (data.kickoff < decision_at)
    ].sort_values(["kickoff", "game_id"])


def snapshot(history: pd.DataFrame, kickoff) -> dict:
    output = {"history_n": len(history), "rest_days": np.nan}
    if len(history):
        output["rest_days"] = (
            kickoff - history.kickoff.iloc[-1]
        ).total_seconds() / 86400
    for col in FOOTBALL:
        values = history[col]
        for tag, window in [
            ("r3", values.tail(3)),
            ("r5", values.tail(5)),
            ("std", values),
        ]:
            output[f"{col}_{tag}"] = mean(window)
    return output
