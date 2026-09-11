"""Matchup snapshots at explicit decision times with an allowlist of predictors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FOOTBALL, history_at, snapshot
from .structure import structural_state

BASE_FEATURES = [f"diff_{c}_{w}" for c in FOOTBALL for w in ["r3", "r5", "std"]] + [
    "rest_diff",
    "neutral",
    "home_attack",
    "away_attack",
    "combined_attack",
    "history_min",
]
STATE_FEATURES = [
    f"{s}_{c}"
    for s in ["home", "away"]
    for c in ["shift", "velocity", "persistence", "relational_change"]
] + ["shift_asymmetry", "regime_difference", "relationship_asymmetry"]


def build_matchups(games, team_data, decision_hours=24, as_of=None):
    if decision_hours < 0:
        raise ValueError("decision_hours must be nonnegative")
    rows = []
    for g in games.sort_values(["kickoff", "game_id"]).itertuples():
        decision = (
            g.kickoff - pd.Timedelta(hours=decision_hours)
            if as_of is None
            else pd.Timestamp(as_of)
        )
        if decision.tzinfo is None:
            raise ValueError("as_of must include timezone")
        if decision >= g.kickoff:
            raise ValueError("Decision must precede kickoff")
        row = {
            "game_id": g.game_id,
            "season": int(g.season),
            "week": int(g.week),
            "kickoff": g.kickoff,
            "decision_at": decision,
            "available_at": g.available_at,
            "home_team": g.home_team,
            "away_team": g.away_team,
            "neutral": g.neutral,
        }
        for side in ["home", "away"]:
            history = history_at(
                team_data, getattr(g, f"{side}_team"), g.season, decision
            )
            values = snapshot(history, g.kickoff) | structural_state(history)
            row.update({f"{side}_{k}": v for k, v in values.items()})
        for col in FOOTBALL:
            for w in ["r3", "r5", "std"]:
                row[f"diff_{col}_{w}"] = row[f"home_{col}_{w}"] - row[f"away_{col}_{w}"]
        row["rest_diff"] = row["home_rest_days"] - row["away_rest_days"]
        row["history_min"] = min(row["home_history_n"], row["away_history_n"])
        # Defense EPA is EPA allowed: positive means an easier matchup for the offense.
        row["home_attack"] = (row["home_off_epa_r5"] + row["away_def_epa_r5"]) / 2
        row["away_attack"] = (row["away_off_epa_r5"] + row["home_def_epa_r5"]) / 2
        row["combined_attack"] = row["home_attack"] + row["away_attack"]
        row["shift_asymmetry"] = row["home_shift"] - row["away_shift"]
        row["relationship_asymmetry"] = (
            row["home_relational_change"] - row["away_relational_change"]
        )
        row["regime_difference"] = (
            float(row["home_state"] != row["away_state"])
            if "INSUFFICIENT_HISTORY" not in [row["home_state"], row["away_state"]]
            else np.nan
        )
        # Outcomes are explicitly separate and excluded from the model allowlists.
        row["home_score"], row["away_score"] = g.home_score, g.away_score
        rows.append(row)
    return pd.DataFrame(rows)
